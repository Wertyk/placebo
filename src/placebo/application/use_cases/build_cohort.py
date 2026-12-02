"""Build a historical PumpSwap cohort from finalized migrations and CoinGecko."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from placebo.application.ports import CohortMarketData
from placebo.application.ports_onchain import CohortMigrationSource, OnchainReadError
from placebo.application.use_cases.scan_migrations import MigrationScan, scan_migrations
from placebo.domain.cohort.builder import Candle, PoolBars, assemble_cohort, index_pool_candles
from placebo.domain.cohort.model import BAR_SECONDS, Cohort, Provenance
from placebo.domain.errors import (
    CallBudgetExceeded,
    FreshResponseUnavailableError,
    PlaceboError,
    PlanUnavailable,
    RateLimited,
)
from placebo.domain.market.models import Candle as MarketCandle
from placebo.domain.market.models import CandleCurrency, PoolRef
from placebo.domain.universe.migration import WSOL_MINT, Migration

NETWORK = "solana"
DEX = "pumpswap"
DEFAULT_MAX_CALLS = 400
# The example strategies allow age 288, hold 288 and latency 1. S8 needs one more bar.
DEFAULT_HORIZON = timedelta(seconds=(288 + 288 + 2 * 1 + 1) * BAR_SECONDS)
_DEAD_RESERVE_USD = 1
_OHLCV_PAGE_LIMIT = 1000
_MAX_CHART_SPAN = timedelta(days=150)
_TRADE_RANGE = timedelta(days=30)
_SNAPSHOT_BATCH = 50
_SNAPSHOT_MAX_AGE_SECONDS = timedelta(minutes=15).total_seconds()
# Megafilter returns 20 pools per page and PumpSwap lists roughly 150-300 pools per hour, mostly non-canonical. A
# one-hour slice with integer-hour age bounds can start up to an hour after the window end, so allow ~800 pools.
_LISTING_PAGE_CAP = 40
_BAR = timedelta(seconds=BAR_SECONDS)
_SECOND = timedelta(seconds=1)
_HOUR = timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class CohortWindow:
    start: datetime
    end: datetime
    cutoff: datetime | None = None

    @property
    def t0(self) -> datetime:
        return _floor_bar(self.start)

    @property
    def t_end(self) -> datetime:
        if self.cutoff is not None:
            return self.cutoff
        boundary = self.end + DEFAULT_HORIZON
        return _floor_bar(boundary + _BAR - timedelta(microseconds=1))

    def validate(self, now: datetime) -> None:
        if any(value.utcoffset() != timedelta(0) for value in (self.start, self.end, now)):
            raise ValueError("use timezone-aware UTC bounds")
        if self.start >= self.end:
            raise ValueError("--from must be earlier than --to")
        cutoff = self.t_end
        if cutoff.utcoffset() != timedelta(0) or cutoff != _floor_bar(cutoff) or cutoff < self.end:
            raise ValueError("--cutoff must be a five-minute UTC boundary at or after --to")
        if cutoff > now:
            raise ValueError("--cutoff must be closed at build time")
        if cutoff - self.start > _MAX_CHART_SPAN:
            raise ValueError("--cutoff must be at most 150 days after --from")


@dataclass(frozen=True, slots=True)
class PoolGap:
    pool_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ListingCoverage:
    coingecko_only: tuple[str, ...]
    chain_only: tuple[str, ...]
    unverified: tuple[str, ...]
    resolved_outside_window: tuple[str, ...]
    canonical_count: int
    rejected_noncanonical_count: int
    gaps: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CohortCoverage:
    scan: MigrationScan
    chain_gaps: tuple[PoolGap, ...]
    candle_pool_ids: tuple[str, ...]
    no_trade_pool_ids: tuple[str, ...]
    candle_gaps: tuple[PoolGap, ...]
    snapshot_missing_pool_ids: tuple[str, ...]
    listing: ListingCoverage
    api_calls: int
    rpc_calls: int
    acquired_at_unix: float | None

    @property
    def complete(self) -> bool:
        return self.scan.complete and not (
            self.chain_gaps or self.candle_gaps or self.listing.gaps or self.listing.coingecko_only
        )


@dataclass(frozen=True, slots=True)
class CohortBuild:
    cohort: Cohort | None
    report: CohortCoverage


class _CoverageError(ValueError):
    """The provider did not establish coverage for this pool."""


@dataclass(slots=True)
class _MarketRead:
    port: CohortMarketData
    oldest: float | None = None

    def observe(self) -> float:
        origin = _response_origin(self.port)
        self.oldest = origin if self.oldest is None else min(self.oldest, origin)
        return origin


def _response_origin(market: CohortMarketData) -> float:
    origin = market.last_receipt_unix
    if origin is None or not math.isfinite(origin) or origin < 0:
        raise _CoverageError("missing_receipt_time")
    return origin


def _floor_bar(time: datetime) -> datetime:
    return time.replace(minute=time.minute // 5 * 5, second=0, microsecond=0)


async def build_cohort(  # noqa: PLR0913
    source: CohortMigrationSource,
    market: CohortMarketData,
    window: CohortWindow,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
    clock: Callable[[], datetime],
    additional_authorities: tuple[str, ...] = (),
) -> CohortBuild:
    """Return a census even when required chain, chart or listing coverage is incomplete."""
    window.validate(clock())
    initial_attempts = market.attempts
    initial_rpc_calls = source.rpc_calls
    scan = scan_migrations(source, window.start, window.end, additional_authorities=additional_authorities)
    migrations = sorted(scan.pools, key=lambda pool: pool.pool_address)
    read = _MarketRead(market)
    candles, no_trades, gaps = await _collect_candles(read, migrations, window)
    reserve_statuses = await _snapshot_reserves(market, tuple(candles))
    listing_read = _MarketRead(market)
    listing, chain_gaps = await _cross_check(
        source, listing_read, window, clock, scan, is_canonical_pool=is_canonical_pool
    )
    acquired = read.oldest if migrations else listing_read.oldest
    built_at = clock().timestamp()
    snapshots = {}
    for pool_id, (alive, origin) in reserve_statuses.items():
        if 0 <= built_at - origin <= _SNAPSHOT_MAX_AGE_SECONDS:
            snapshots[pool_id] = alive
            acquired = origin if acquired is None else min(acquired, origin)
    report = CohortCoverage(
        scan=scan,
        chain_gaps=chain_gaps,
        candle_pool_ids=tuple(candles),
        no_trade_pool_ids=tuple(no_trades),
        candle_gaps=tuple(gaps),
        snapshot_missing_pool_ids=tuple(sorted(candles.keys() - snapshots.keys())),
        listing=listing,
        api_calls=market.attempts - initial_attempts,
        rpc_calls=source.rpc_calls - initial_rpc_calls,
        acquired_at_unix=acquired,
    )
    if not report.complete or acquired is None:
        return CohortBuild(None, report)
    provenance = _provenance(window, report, acquired)
    rows = tuple(
        PoolBars(pool, candles[pool.pool_address], snapshots.get(pool.pool_address, False))
        for pool in migrations
        if pool.pool_address in candles
    )
    cohort = assemble_cohort(
        rows, t0_unix=int(window.t0.timestamp()), cutoff_unix=int(window.t_end.timestamp()), provenance=provenance
    )
    return CohortBuild(cohort, report)


def _provenance(window: CohortWindow, report: CohortCoverage, acquired: float) -> Provenance:
    return Provenance(
        synthetic=False,
        source="solana-mainnet-pump-migrations+coingecko",
        seed=None,
        params={
            "migration_start_unix": window.start.timestamp(),
            "migration_end_unix": window.end.timestamp(),
            "cutoff_unix": int(window.t_end.timestamp()),
            "dead_reserve_usd": _DEAD_RESERVE_USD,
        },
        candle_provider="coingecko",
        acquired_at_unix=acquired,
        no_trade_pool_ids=report.no_trade_pool_ids,
        snapshot_missing_pool_ids=report.snapshot_missing_pool_ids,
    )


async def _collect_candles(
    read: _MarketRead, migrations: list[Migration], window: CohortWindow
) -> tuple[dict[str, dict[int, Candle]], list[str], list[PoolGap]]:
    candles: dict[str, dict[int, Candle]] = {}
    no_trades: list[str] = []
    gaps: list[PoolGap] = []
    for pool in migrations:
        try:
            indexed = await _pool_candles(read, pool, window)
        except (PlaceboError, _CoverageError) as exc:
            gaps.append(PoolGap(pool.pool_address, _reason(exc)))
            continue
        if indexed:
            candles[pool.pool_address] = indexed
        else:
            no_trades.append(pool.pool_address)
    return candles, no_trades, gaps


async def _pool_candles(read: _MarketRead, pool: Migration, window: CohortWindow) -> dict[int, Candle]:
    launch = _floor_bar(pool.block_time)
    cutoff = window.t_end
    native = await _candle_pages(read, pool, (launch, cutoff), "token")
    usd = await _candle_pages(read, pool, (launch, cutoff), "usd")
    if native.keys() != usd.keys():
        raise _CoverageError("usd_volume_coverage")
    first = min(native, default=cutoff)
    if first > launch:
        await _confirm_no_trades(read, pool.pool_address, (launch, first))
    candles = tuple(_usd_volume_candle(candle, usd[ts]) for ts, candle in sorted(native.items()))
    if any(current.open != prior.close for prior, current in pairwise(candles)):
        raise _CoverageError("discontinuous_native_open")
    return index_pool_candles(
        candles, t0_unix=int(window.t0.timestamp()), cutoff_unix=int(cutoff.timestamp()), currency="token"
    )


def _usd_volume_candle(native: MarketCandle, usd: MarketCandle) -> Candle:
    volume = usd.volume_usd
    if volume is None or not math.isfinite(volume) or volume < 0:
        raise _CoverageError("invalid_usd_volume")
    opening, high, low, close = native.o, native.h, native.l, native.c
    if not all(map(math.isfinite, (opening, high, low, close))) or not (
        0 < low <= min(opening, close) <= max(opening, close) <= high
    ):
        raise _CoverageError("invalid_native_prices")
    return Candle(int(native.ts.timestamp()), opening, high, low, close, volume)


async def _candle_pages(
    read: _MarketRead, pool: Migration, bounds: tuple[datetime, datetime], currency: CandleCurrency
) -> dict[datetime, MarketCandle]:
    launch, cutoff = bounds
    before = cutoff - _SECOND
    result: dict[datetime, MarketCandle] = {}
    while before >= launch:
        required_close = _floor_bar(before) + _BAR
        page = await read.port.pool_ohlcv(
            NETWORK,
            pool.pool_address,
            "minute",
            aggregate=5,
            before_timestamp=before,
            limit=_OHLCV_PAGE_LIMIT,
            currency=currency,
            expected_pair=(pool.base_mint, WSOL_MINT),
            required_close=required_close,
        )
        if read.observe() < required_close.timestamp():
            raise _CoverageError("candles_acquired_before_close")
        if not page:
            break
        if len(page) > _OHLCV_PAGE_LIMIT or any(candle.ts > before for candle in page):
            raise _CoverageError("invalid_candle_pagination")
        for candle in page:
            if candle.ts < launch:
                continue
            if candle.currency != currency:
                raise _CoverageError("non_native_prices" if currency == "token" else "invalid_usd_volume")
            if candle.ts != _floor_bar(candle.ts) or candle.ts in result:
                raise _CoverageError("invalid_candle_grid")
            result[candle.ts] = candle
        before = min(candle.ts for candle in page) - _SECOND
    return result


async def _confirm_no_trades(read: _MarketRead, pool: str, bounds: tuple[datetime, datetime]) -> None:
    start, cutoff = bounds
    while start < cutoff:
        end = min(start + _TRADE_RANGE, cutoff)
        page = await read.port.pool_trades_range(
            NETWORK, pool, start=start, end=end - _SECOND, include_anomalous=True, required_close=end
        )
        received = read.observe()
        if page.items:
            raise _CoverageError("trades_without_candles")
        if received < end.timestamp() or not page.cursor_known or page.next_cursor is not None:
            raise _CoverageError("incomplete_trade_coverage")
        start = end


async def _snapshot_reserves(market: CohortMarketData, addresses: tuple[str, ...]) -> dict[str, tuple[bool, float]]:
    statuses: dict[str, tuple[bool, float]] = {}
    for offset in range(0, len(addresses), _SNAPSHOT_BATCH):
        batch = addresses[offset : offset + _SNAPSHOT_BATCH]
        try:
            snapshots = await market.pools_multi(NETWORK, batch)
            origin = _response_origin(market)
        except PlaceboError, _CoverageError:
            continue
        reserves: dict[str, set[float]] = {}
        for snapshot in snapshots:
            reserve = snapshot.reserve_usd
            if snapshot.ref.address in batch and reserve is not None and math.isfinite(reserve) and reserve >= 0:
                reserves.setdefault(snapshot.ref.address, set()).add(reserve)
        statuses.update(
            (pool_id, (next(iter(values)) > _DEAD_RESERVE_USD, origin))
            for pool_id, values in reserves.items()
            if len(values) == 1
        )
    return statuses


@dataclass(slots=True)
class _ListedPools:
    canonical: set[str] = field(default_factory=set)
    rejected: set[str] = field(default_factory=set)

    def add(self, pools: tuple[PoolRef, ...], window: CohortWindow, is_canonical: Callable[[PoolRef], bool]) -> None:
        for pool in pools:
            if pool.network == NETWORK and pool.dex_id == DEX and window.start <= pool.created_at < window.end:
                accepted = is_canonical(pool)
                (self.canonical if accepted else self.rejected).add(pool.address)


async def _cross_check(  # noqa: PLR0913
    source: CohortMigrationSource,
    read: _MarketRead,
    window: CohortWindow,
    clock: Callable[[], datetime],
    scan: MigrationScan,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
) -> tuple[ListingCoverage, tuple[PoolGap, ...]]:
    listed = _ListedPools()
    gaps: list[str] = []
    start = window.start
    while start < window.end:
        end = min(start + _HOUR, window.end)
        try:
            await _list_slice(read, window, (start, end), clock, listed, is_canonical_pool=is_canonical_pool)
        except (PlaceboError, _CoverageError) as exc:
            terminal = isinstance(
                exc, (CallBudgetExceeded, FreshResponseUnavailableError, PlanUnavailable, RateLimited)
            )
            uncovered_end = window.end if terminal else end
            gaps.append(f"[{start.isoformat()}, {uncovered_end.isoformat()}): {_reason(exc)}")
            if terminal:
                break
        start = end

    chain_ids = {pool.pool_address for pool in scan.pools}
    extra = listed.canonical - chain_ids
    absent = chain_ids - listed.canonical
    resolved, chain_gaps = _resolve_listing_discrepancies(source, window, extra)
    extra -= set(resolved)
    chain_complete = scan.complete
    unverified = (set() if chain_complete else extra) | (absent if gaps else set())
    listing = ListingCoverage(
        coingecko_only=tuple(sorted(extra)) if chain_complete else (),
        chain_only=tuple(sorted(absent)) if not gaps else (),
        unverified=tuple(sorted(unverified)),
        resolved_outside_window=resolved,
        canonical_count=len(listed.canonical),
        rejected_noncanonical_count=len(listed.rejected),
        gaps=tuple(gaps),
    )
    return listing, chain_gaps


def _resolve_listing_discrepancies(
    source: CohortMigrationSource, window: CohortWindow, extra: set[str]
) -> tuple[tuple[str, ...], tuple[PoolGap, ...]]:
    resolved: list[str] = []
    gaps: list[PoolGap] = []
    for pool in sorted(extra):
        try:
            created = source.pool_creation_time(pool)
        except OnchainReadError:
            created = None
        if created is None or created.utcoffset() != timedelta(0):
            gaps.append(PoolGap(pool, "creation_unverified"))
        elif window.start <= created < window.end:
            gaps.append(PoolGap(pool, "migration_missing_from_scan"))
        else:
            resolved.append(pool)
    return tuple(resolved), tuple(gaps)


async def _list_slice(  # noqa: PLR0913
    read: _MarketRead,
    window: CohortWindow,
    bounds: tuple[datetime, datetime],
    clock: Callable[[], datetime],
    listed: _ListedPools,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
) -> None:
    start, end = bounds
    seen: set[str] = set()
    previous_ages: tuple[int, int] | None = None
    previous_origin: datetime | None = None
    previous_creation: datetime | None = None
    for page in range(1, _LISTING_PAGE_CAP + 1):
        sent = clock()
        # Round outward. The extra hour on the old side allows time to fetch pages.
        ages = (max(0, (sent - end) // _HOUR), max(1, (sent - start) // _HOUR + 2))
        pools = await read.port.megafilter_pool_refs(
            NETWORK, age_min_hours=ages[0], age_max_hours=ages[1], dex_id=DEX, page=page
        )
        origin = datetime.fromtimestamp(read.observe(), UTC)
        listed.add(pools, window, is_canonical_pool)
        if (
            not all(_covers_listing_bounds(time, ages, bounds) for time in (origin, clock()))
            or (previous_ages is not None and ages != previous_ages)
            or (previous_origin is not None and origin < previous_origin)
        ):
            raise _CoverageError("listing_age_drift")
        if not pools:
            return
        ids = {pool.address for pool in pools}
        if seen & ids or len(ids) != len(pools):
            raise _CoverageError("listing_page_overlap")
        created = tuple(pool.created_at for pool in pools)
        if (previous_creation is not None and created[0] > previous_creation) or any(
            newer < older for newer, older in pairwise(created)
        ):
            raise _CoverageError("listing_order_changed")
        if created[-1] < start:
            return
        seen.update(ids)
        previous_ages, previous_origin, previous_creation = ages, origin, created[-1]
    raise _CoverageError("listing_pagination_incomplete")


def _covers_listing_bounds(time: datetime, ages: tuple[int, int], bounds: tuple[datetime, datetime]) -> bool:
    return time - ages[1] * _HOUR <= bounds[0] and time - ages[0] * _HOUR >= bounds[1]


def _reason(exc: PlaceboError | _CoverageError) -> str:
    if isinstance(exc, _CoverageError):
        return str(exc)
    if isinstance(exc, CallBudgetExceeded):
        return "call_budget_exhausted"
    if isinstance(exc, FreshResponseUnavailableError):
        return "fresh_listing_unavailable_in_replay"
    if isinstance(exc, PlanUnavailable):
        return "plan_unavailable"
    if isinstance(exc, RateLimited):
        return "rate_limited"
    return "upstream_error"
