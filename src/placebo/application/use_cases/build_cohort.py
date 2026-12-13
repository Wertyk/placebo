"""Build a PumpSwap cohort from finalized migrations and CoinGecko."""

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from typing import Literal, Protocol

from placebo.application.market_origin import valid_response_origin
from placebo.application.ports import CohortMarketData
from placebo.application.ports_onchain import CohortMigrationSource, OnchainReadError
from placebo.application.use_cases.scan_migrations import MigrationScan, ScanProgress, scan_migrations
from placebo.domain.cohort.builder import (
    Candle,
    PoolBars,
    assemble_cohort,
    forward_grid_start,
    index_forward_pool_candles,
    index_pool_candles,
)
from placebo.domain.cohort.model import BAR_SECONDS, Cohort, Provenance, exceeds_unindexed_limit
from placebo.domain.errors import (
    CallBudgetExceeded,
    FreshResponseUnavailableError,
    InvalidUpstreamPayloadError,
    PlaceboError,
    PlanUnavailable,
    RateLimited,
    ReplayMissError,
    UpstreamNotFound,
)
from placebo.domain.market.models import Candle as MarketCandle
from placebo.domain.market.models import CandleCurrency, PoolRef
from placebo.domain.universe.migration import WSOL_MINT, Migration

NETWORK = "solana"
DEX = "pumpswap"
DEFAULT_MAX_CALLS = 400
COINGECKO_LISTING_ENDPOINT = "/onchain/pools/megafilter"
COINGECKO_POOL_LOOKUP_ENDPOINT = "/onchain/networks/solana/pools/{pool}"
COINGECKO_CANDLE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/ohlcv/minute"
COINGECKO_TRADE_RANGE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/trades/range"
_SNAPSHOT_ENDPOINT = "/onchain/networks/solana/pools/multi/{addresses}"
COINGECKO_COHORT_ENDPOINTS = frozenset(
    (
        COINGECKO_LISTING_ENDPOINT,
        COINGECKO_POOL_LOOKUP_ENDPOINT,
        COINGECKO_CANDLE_ENDPOINT,
        COINGECKO_TRADE_RANGE_ENDPOINT,
        _SNAPSHOT_ENDPOINT,
    )
)
# The example strategies allow age 288, hold 288 and latency 1. S8 needs one more bar.
DEFAULT_HORIZON = timedelta(seconds=(288 + 288 + 2 * 1 + 1) * BAR_SECONDS)
_SURVIVOR_VOLUME_24H_USD = 1_000
_OHLCV_PAGE_LIMIT = 1000
_MAX_CHART_SPAN = timedelta(days=150)
_TRADE_RANGE = timedelta(days=30)
_SNAPSHOT_BATCH = 50
_SNAPSHOT_MAX_AGE_SECONDS = timedelta(minutes=15).total_seconds()
# Megafilter returns 20 pools per page and PumpSwap lists roughly 150-300 pools per hour, mostly non-canonical. A
# one-hour slice with integer-hour age bounds can start up to an hour after the window end, so allow ~800 pools.
_LISTING_PAGE_CAP = 40
# Allow up to 400 additional pools for each hour added to shift the page boundaries.
_LISTING_EXTRA_PAGES_PER_HOUR = 20
_LISTING_ATTEMPTS = 5
_LISTING_RETRY_DELAY = timedelta(seconds=65)
_LISTING_UPSTREAM_RETRY_SECONDS = 30
_TERMINAL_LISTING_ERRORS = (
    CallBudgetExceeded,
    FreshResponseUnavailableError,
    PlanUnavailable,
    RateLimited,
    ReplayMissError,
)
_BAR = timedelta(seconds=BAR_SECONDS)
_SECOND = timedelta(seconds=1)
_HOUR = timedelta(hours=1)
_CANDLE_PROGRESS_INTERVAL = 100

type CandleProgress = Callable[[int, int, int], None]


@dataclass(frozen=True, slots=True)
class CohortBuilder:
    git_sha: str
    dirty: bool
    source_sha256: str


@dataclass(frozen=True, slots=True)
class ForwardCohortContext:
    payload_sha256: str
    signature: str
    builder: CohortBuilder


@dataclass(frozen=True, slots=True)
class CohortWindow:
    start: datetime
    end: datetime
    cutoff: datetime | None = None
    forward: bool = False
    registration: ForwardCohortContext | None = None

    @property
    def scan_start(self) -> datetime:
        # Finalized block times have whole-second precision. Move the inclusive bound strictly past registration.
        return self.start + timedelta(microseconds=1) if self.forward else self.start

    def forward_params(self) -> dict[str, int | str]:
        start = int(self.start.timestamp())
        cutoff = int(self.t_end.timestamp())
        identity = (
            {"payload_sha256": self.registration.payload_sha256, "signature": self.registration.signature}
            if self.registration is not None
            else {}
        )
        return {
            **identity,
            "forward": 1,
            "registration_block_time": start,
            "migration_start_unix": start,
            "migration_end_unix": cutoff,
            "cutoff_unix": cutoff,
        }

    @property
    def t0(self) -> datetime:
        if self.forward:
            return datetime.fromtimestamp(forward_grid_start(int(self.start.timestamp())), UTC)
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
        if self.forward and (self.start.microsecond or self.cutoff != self.end):
            raise ValueError("forward cohorts require a whole-second registration time and cutoff at the migration end")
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
    slice_retries: int = 0
    tolerated_boundary_ties: int = 0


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
    coingecko_endpoint_calls: tuple[tuple[str, int], ...] = ()
    coingecko_unindexed_pool_ids: tuple[str, ...] = ()
    candle_retried: int = 0
    candle_recovered: int = 0

    @property
    def exclusion_gap(self) -> str | None:
        if exceeds_unindexed_limit(len(self.coingecko_unindexed_pool_ids), len(self.scan.pools)):
            return "too_many_unindexed"
        return None

    @property
    def complete(self) -> bool:
        return self.scan.complete and not (
            self.chain_gaps
            or self.candle_gaps
            or self.listing.gaps
            or self.listing.coingecko_only
            or self.exclusion_gap is not None
        )


@dataclass(frozen=True, slots=True)
class CohortBuild:
    cohort: Cohort | None
    report: CohortCoverage


class _CoverageError(ValueError):
    """The provider did not establish coverage for this pool."""


class _ListingInstabilityError(_CoverageError):
    """Listing pages could not establish a stable view of the slice."""

    def __init__(self, reason: str, latest_receipt: datetime, *, in_slice_tie: bool = False) -> None:
        super().__init__(reason)
        self.latest_receipt = latest_receipt
        self.in_slice_tie = in_slice_tie


class _ChartNotFound(UpstreamNotFound):
    """The OHLCV endpoint specifically returned 404."""


class _TimedCohortMarketData(CohortMarketData, Protocol):
    async def pool_survivor_volumes(
        self, network: str, addresses: Sequence[str]
    ) -> tuple[tuple[str, Decimal | None], ...]:
        """Read fresh 24-hour USD volumes for the requested pools."""

    @property
    def last_received_at_unix(self) -> float | None:
        """Time the last accepted response arrived, absent for local cache hits."""

    @property
    def last_response_date_unix(self) -> float | None:
        """Timestamp from the last accepted response's HTTP Date header, if present."""


@dataclass(slots=True)
class _MarketRead:
    port: _TimedCohortMarketData
    attempt_counter: Callable[[], int] | None = None
    oldest: float | None = None
    endpoints: set[str] = field(default_factory=set)
    endpoint_calls: dict[str, int] = field(default_factory=dict)

    async def request[T](self, endpoint: str, response: Awaitable[T]) -> T:
        counter = self.attempt_counter or (lambda: self.port.attempts)
        attempts_before = counter()
        try:
            return await response
        finally:
            if calls := counter() - attempts_before:
                self.endpoint_calls[endpoint] = self.endpoint_calls.get(endpoint, 0) + calls

    def observe(self, endpoint: str) -> float:
        origin = _response_origin(self.port)
        self.record(endpoint, origin)
        return origin

    def record(self, endpoint: str, origin: float) -> None:
        self.oldest = origin if self.oldest is None else min(self.oldest, origin)
        self.endpoints.add(endpoint)


def _response_origin(market: CohortMarketData) -> float:
    origin = valid_response_origin(market.last_receipt_unix)
    if origin is None:
        raise _CoverageError("missing_receipt_time")
    return origin


def _floor_bar(time: datetime) -> datetime:
    return time.replace(minute=time.minute // 5 * 5, second=0, microsecond=0)


async def build_cohort(  # noqa: PLR0913
    source: CohortMigrationSource,
    market: _TimedCohortMarketData,
    window: CohortWindow,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
    clock: Callable[[], datetime],
    sleep: Callable[[float], Awaitable[None]],
    additional_authorities: tuple[str, ...] = (),
    check_archive_size: Callable[[int, int], None] | None = None,
    candle_concurrency: int = 1,
    progress: CandleProgress | None = None,
    scan_progress: ScanProgress | None = None,
    attempt_counter: Callable[[], int] | None = None,
    endpoint_attempts: dict[str, int] | None = None,
    include_wallet_mints: bool = False,
) -> CohortBuild:
    """Return a census even when required chain, chart or listing coverage is incomplete."""
    window.validate(clock())
    if candle_concurrency < 1:
        raise ValueError("candle concurrency must be positive")
    if candle_concurrency > 1 and attempt_counter is None:
        raise ValueError("parallel candle reads require task-local attempt counts")
    initial_attempts = market.attempts
    initial_rpc_calls = source.rpc_calls
    scan = scan_migrations(
        source, window.scan_start, window.end, additional_authorities=additional_authorities, progress=scan_progress
    )
    migrations = sorted(scan.pools, key=lambda pool: pool.pool_address)
    if check_archive_size is not None:
        check_archive_size(len(migrations), int((window.t_end - window.t0).total_seconds()) // BAR_SECONDS)
    read = _MarketRead(market, attempt_counter, endpoint_calls={} if endpoint_attempts is None else endpoint_attempts)
    collected = await _collect_candles(read, migrations, window, candle_concurrency, progress, sleep=sleep)
    candles = collected.candles
    listing, chain_gaps, exclusion_conflicts = await _cross_check(
        source,
        read,
        window,
        clock,
        scan,
        is_canonical_pool=is_canonical_pool,
        sleep=sleep,
        unindexed=collected.unindexed,
    )
    survivor_statuses = {} if window.forward else await _snapshot_survivors(read, tuple(candles))
    built_at = clock().timestamp()
    snapshots = {}
    for pool_id, (survives, origin) in survivor_statuses.items():
        if 0 <= built_at - origin <= _SNAPSHOT_MAX_AGE_SECONDS:
            snapshots[pool_id] = survives
            read.record(_SNAPSHOT_ENDPOINT, origin)
    acquired = read.oldest
    report = CohortCoverage(
        scan=scan,
        chain_gaps=chain_gaps,
        candle_pool_ids=tuple(candles),
        no_trade_pool_ids=collected.no_trades,
        candle_gaps=(*collected.gaps, *exclusion_conflicts),
        snapshot_missing_pool_ids=() if window.forward else tuple(sorted(candles.keys() - snapshots.keys())),
        listing=listing,
        api_calls=market.attempts - initial_attempts,
        rpc_calls=source.rpc_calls - initial_rpc_calls,
        acquired_at_unix=acquired,
        coingecko_endpoint_calls=tuple(sorted(read.endpoint_calls.items())),
        coingecko_unindexed_pool_ids=collected.unindexed,
        candle_retried=collected.retried,
        candle_recovered=collected.recovered,
    )
    if not report.complete or acquired is None:
        return CohortBuild(None, report)
    provenance = _provenance(window, report, acquired, read)
    if include_wallet_mints:
        included = candles.keys() | set(collected.no_trades)
        mints = {pool.pool_address: pool.base_mint for pool in migrations if pool.pool_address in included}
        provenance = replace(
            provenance,
            params={**provenance.params, "wallet_pool_mints": json.dumps(mints, sort_keys=True, separators=(",", ":"))},
        )
    rows = tuple(
        PoolBars(pool, candles[pool.pool_address], snapshots.get(pool.pool_address, False))
        for pool in migrations
        if pool.pool_address in candles
    )
    cohort = assemble_cohort(
        rows, t0_unix=int(window.t0.timestamp()), cutoff_unix=int(window.t_end.timestamp()), provenance=provenance
    )
    return CohortBuild(cohort, report)


def _encode_strings(values: Iterable[str]) -> str:
    return json.dumps(sorted(values), separators=(",", ":"))


def _provenance(window: CohortWindow, report: CohortCoverage, acquired: float, read: _MarketRead) -> Provenance:
    forward_params: dict[str, int | str] = {}
    if window.forward:
        forward_params.update(window.forward_params())
        forward_params["uncovered_authorities"] = _encode_strings(report.scan.uncovered_authorities)
        if window.registration is not None:
            builder = window.registration.builder
            forward_params.update(
                builder_git_sha=builder.git_sha,
                builder_dirty=int(builder.dirty),
                builder_source_sha256=builder.source_sha256,
            )
    else:
        forward_params["survivor_volume_24h_usd"] = _SURVIVOR_VOLUME_24H_USD
    return Provenance(
        synthetic=False,
        source="solana-mainnet-pump-migrations+coingecko",
        seed=None,
        params={
            "migration_start_unix": window.start.timestamp(),
            "migration_end_unix": window.end.timestamp(),
            "cutoff_unix": int(window.t_end.timestamp()),
            "trade_range_checked": int(COINGECKO_TRADE_RANGE_ENDPOINT in read.endpoints),
            "withdraw_authorities": _encode_strings(report.scan.authorities),
            "authority_history_verified": int(report.scan.authority_history_verified),
            "coingecko_endpoints": _encode_strings(read.endpoints),
            "coingecko_dispatched_endpoints": _encode_strings(read.endpoint_calls),
            **forward_params,
        },
        candle_provider="coingecko",
        acquired_at_unix=acquired,
        no_trade_pool_ids=report.no_trade_pool_ids,
        snapshot_missing_pool_ids=None if window.forward else report.snapshot_missing_pool_ids,
        coingecko_unindexed_pool_ids=report.coingecko_unindexed_pool_ids,
    )


@dataclass(frozen=True, slots=True)
class _CandleCollection:
    candles: dict[str, dict[int, Candle]]
    no_trades: tuple[str, ...]
    gaps: tuple[PoolGap, ...]
    unindexed: tuple[str, ...]
    retried: int
    recovered: int


type _PoolCandleResult = dict[int, Candle] | PoolGap | Literal["coingecko_unindexed"]


@dataclass(slots=True)
class _PoolCandleEvidence:
    page_succeeded: bool = False
    data_seen: bool = False
    pool_known: bool = False
    observed_bars: set[datetime] = field(default_factory=set)
    trade_observed: bool = False


def _negative_origin(read: _MarketRead, window: CohortWindow) -> float | None:
    origin = valid_response_origin(read.port.last_receipt_unix)
    return origin if origin is not None and origin >= window.t_end.timestamp() else None


async def _collect_pool_candles(
    read: _MarketRead, pool: Migration, window: CohortWindow, evidence: _PoolCandleEvidence, *, fresh: bool = False
) -> _PoolCandleResult:
    address = pool.pool_address
    try:
        return await _pool_candles(read, pool, window, evidence, fresh=fresh)
    except _ChartNotFound:
        if evidence.page_succeeded or evidence.trade_observed:
            return PoolGap(address, "chart_not_found_after_data")
        if not evidence.pool_known and (chart_origin := _negative_origin(read, window)) is not None:
            try:
                await read.request(COINGECKO_POOL_LOOKUP_ENDPOINT, read.port.fresh_pool(NETWORK, address))
            except UpstreamNotFound:
                if (pool_origin := _negative_origin(read, window)) is not None:
                    read.record(COINGECKO_CANDLE_ENDPOINT, chart_origin)
                    read.record(COINGECKO_POOL_LOOKUP_ENDPOINT, pool_origin)
                    return "coingecko_unindexed"
            except PlaceboError as exc:
                return PoolGap(address, _reason(exc))
            else:
                evidence.pool_known = True
        return PoolGap(address, "upstream_error")
    except (PlaceboError, _CoverageError) as exc:
        return PoolGap(address, _reason(exc))


async def _collect_candles(  # noqa: PLR0913
    read: _MarketRead,
    migrations: list[Migration],
    window: CohortWindow,
    concurrency: int,
    progress: CandleProgress | None,
    *,
    sleep: Callable[[float], Awaitable[None]],
) -> _CandleCollection:
    remaining = iter(migrations)
    results: dict[str, _PoolCandleResult] = {}
    failed_evidence: dict[str, _PoolCandleEvidence] = {}
    initial_attempts = read.port.attempts

    async def collect() -> None:
        for pool in remaining:
            address = pool.pool_address
            evidence = _PoolCandleEvidence()
            result = await _collect_pool_candles(read, pool, window, evidence)
            results[address] = result
            if isinstance(result, PoolGap):
                failed_evidence[address] = evidence
            done = len(results)
            if progress is not None and (done % _CANDLE_PROGRESS_INTERVAL == 0 or done == len(migrations)):
                progress(done, len(migrations), read.port.attempts - initial_attempts)

    if concurrency == 1:
        await collect()
    else:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(concurrency, len(migrations))):
                group.create_task(collect())

    retried, recovered = await _retry_candle_gaps(read, migrations, window, results, failed_evidence, sleep=sleep)
    candles: dict[str, dict[int, Candle]] = {}
    no_trades: list[str] = []
    gaps: list[PoolGap] = []
    unindexed: list[str] = []
    for address in sorted(results):
        entry = results[address]
        if isinstance(entry, PoolGap):
            gaps.append(entry)
        elif entry == "coingecko_unindexed":
            unindexed.append(address)
        elif entry:
            candles[address] = entry
        else:
            no_trades.append(address)
    return _CandleCollection(candles, tuple(no_trades), tuple(gaps), tuple(unindexed), retried, recovered)


async def _retry_candle_gaps(  # noqa: PLR0913
    read: _MarketRead,
    migrations: list[Migration],
    window: CohortWindow,
    results: dict[str, _PoolCandleResult],
    failed_evidence: dict[str, _PoolCandleEvidence],
    *,
    sleep: Callable[[float], Awaitable[None]],
) -> tuple[int, int]:
    retried = recovered = 0
    waited = False
    for pool in migrations:
        address = pool.pool_address
        gap = results[address]
        if not isinstance(gap, PoolGap) or (
            gap.reason not in {"upstream_error", "chart_not_found_after_data"} and not gap.reason.startswith("invalid_")
        ):
            continue
        if not read.port.has_data_budget:
            break
        if not waited:
            await sleep(60)
            waited = True
        evidence = failed_evidence.pop(address)
        earlier_bars = evidence.observed_bars.copy()
        result = await _collect_pool_candles(read, pool, window, evidence, fresh=True)
        if isinstance(result, dict):
            # The retry reads one fresh snapshot. Late-indexed trades can legitimately change earlier bar values.
            recovered_bars = (datetime.fromtimestamp(candle.start_unix, UTC) for candle in result.values())
            if not earlier_bars.issubset(recovered_bars) or (not result and evidence.trade_observed):
                result = PoolGap(address, "retry_lost_bars")
        results[address] = result
        if isinstance(result, PoolGap) and result.reason == "replay_miss":
            continue
        retried += 1
        recovered += not isinstance(result, PoolGap)
    return retried, recovered


async def _pool_candles(
    read: _MarketRead, pool: Migration, window: CohortWindow, evidence: _PoolCandleEvidence, *, fresh: bool
) -> dict[int, Candle]:
    launch = _floor_bar(pool.block_time)
    cutoff = window.t_end
    try:
        native = await _candle_pages(read, pool, (launch, cutoff), "token", evidence, fresh=fresh)
        usd = await _candle_pages(read, pool, (launch, cutoff), "usd", evidence, fresh=fresh)
    except UpstreamNotFound:
        raise _ChartNotFound from None
    except InvalidUpstreamPayloadError:
        evidence.page_succeeded = evidence.data_seen = True
        raise
    if native.keys() != usd.keys():
        raise _CoverageError("usd_volume_coverage")
    if not native and evidence.data_seen:
        raise _CoverageError("retry_lost_bars" if fresh else "invalid_empty_chart")
    first = min(native, default=cutoff)
    if first > launch:
        await _confirm_no_trades(read, pool.pool_address, (launch, first), evidence)
    candles = tuple(_usd_volume_candle(candle, usd[ts]) for ts, candle in sorted(native.items()))
    if any(current.open != prior.close for prior, current in pairwise(candles)):
        raise _CoverageError("discontinuous_native_open")
    if window.forward:
        return index_forward_pool_candles(
            candles,
            registration_block_time=int(window.start.timestamp()),
            migration_time=int(pool.block_time.timestamp()),
            cutoff_unix=int(cutoff.timestamp()),
            currency="token",
        )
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


async def _candle_pages(  # noqa: PLR0913
    read: _MarketRead,
    pool: Migration,
    bounds: tuple[datetime, datetime],
    currency: CandleCurrency,
    evidence: _PoolCandleEvidence,
    *,
    fresh: bool,
) -> dict[datetime, MarketCandle]:
    launch, cutoff = bounds
    before = cutoff - _SECOND
    result: dict[datetime, MarketCandle] = {}
    while before >= launch:
        required_close = _floor_bar(before) + _BAR
        page = await read.request(
            COINGECKO_CANDLE_ENDPOINT,
            read.port.pool_ohlcv(
                NETWORK,
                pool.pool_address,
                "minute",
                aggregate=5,
                before_timestamp=before,
                limit=_OHLCV_PAGE_LIMIT,
                currency=currency,
                expected_pair=(pool.base_mint, WSOL_MINT),
                required_close=required_close,
                fresh=fresh,
            ),
        )
        evidence.page_succeeded = True
        if page:
            evidence.data_seen = True
        origin = read.observe(COINGECKO_CANDLE_ENDPOINT)
        if origin < required_close.timestamp():
            raise _CoverageError("candles_acquired_before_close")
        page_candles: dict[datetime, MarketCandle] = {}
        invalid_grid = wrong_currency = False
        in_window = (candle for candle in page if launch <= candle.ts < cutoff)
        for candle in in_window:
            if candle.currency != currency:
                wrong_currency = True
                continue
            if candle.ts != _floor_bar(candle.ts):
                invalid_grid = True
                continue
            invalid_grid |= candle.ts in page_candles
            page_candles[candle.ts] = candle
        # A mispaginated page can still contain closed bars that the retry must preserve.
        evidence.observed_bars.update(ts for ts in page_candles if ts.timestamp() + BAR_SECONDS <= origin)
        if len(page) > _OHLCV_PAGE_LIMIT or any(candle.ts > before for candle in page):
            raise _CoverageError("invalid_candle_pagination")
        if wrong_currency:
            raise _CoverageError("non_native_prices" if currency == "token" else "invalid_usd_volume")
        if invalid_grid:
            raise _CoverageError("invalid_candle_grid")
        if (previous := result.get(before)) is not None:
            overlap = page_candles.get(before)
            predecessor = max(
                (candle for ts, candle in page_candles.items() if ts < before),
                key=lambda candle: candle.ts,
                default=None,
            )
            if overlap is None or not _same_boundary_bar(previous, overlap, currency, predecessor):
                raise _CoverageError("inconsistent_chart_pages")
        result.update(page_candles)
        oldest = min((candle.ts for candle in page), default=before)
        if oldest <= launch or oldest == before:
            break
        # Two 1,000-row pages with an inclusive overlap cover 1,999 distinct bars, enough for the usual ~1,440-bar
        # horizon. A dense 2,000-bar chart needs a third page. Sparse charts may also need a boundary-only request.
        before = oldest
    return result


def _same_boundary_bar(
    newer: MarketCandle, older: MarketCandle, currency: CandleCurrency, predecessor: MarketCandle | None
) -> bool:
    """Match both copies of a boundary bar and verify the older copy's open."""
    if older.c != newer.c or (currency == "usd" and older.volume_usd != newer.volume_usd):
        return False
    if predecessor is None:
        # Both copies open at the first trade when there is no preceding in-scope candle.
        return (older.o, older.h, older.l) == (newer.o, newer.h, newer.l)
    return older.o == predecessor.c and older.h == max(newer.h, older.o) and older.l == min(newer.l, older.o)


async def _confirm_no_trades(
    read: _MarketRead, pool: str, bounds: tuple[datetime, datetime], evidence: _PoolCandleEvidence
) -> None:
    start, cutoff = bounds
    while start < cutoff:
        end = min(start + _TRADE_RANGE, cutoff)
        page = await read.request(
            COINGECKO_TRADE_RANGE_ENDPOINT,
            read.port.pool_trades_range(
                NETWORK, pool, start=start, end=end - _SECOND, include_anomalous=True, required_close=end
            ),
        )
        received = read.observe(COINGECKO_TRADE_RANGE_ENDPOINT)
        if page.items:
            evidence.trade_observed = True
            raise _CoverageError("trades_without_candles")
        if received < end.timestamp() or not page.cursor_known or page.next_cursor is not None:
            raise _CoverageError("incomplete_trade_coverage")
        start = end


async def _snapshot_survivors(read: _MarketRead, addresses: tuple[str, ...]) -> dict[str, tuple[bool, float]]:
    statuses: dict[str, tuple[bool, float]] = {}
    for offset in range(0, len(addresses), _SNAPSHOT_BATCH):
        batch = addresses[offset : offset + _SNAPSHOT_BATCH]
        try:
            observations = await read.request(_SNAPSHOT_ENDPOINT, read.port.pool_survivor_volumes(NETWORK, batch))
            origin = _response_origin(read.port)
        except PlaceboError, _CoverageError:
            continue
        volumes: dict[str, set[Decimal | None]] = {}
        for pool_id, reported_volume in observations:
            if pool_id not in batch:
                continue
            volume = reported_volume
            if reported_volume is not None and (not reported_volume.is_finite() or reported_volume < 0):
                volume = None
            volumes.setdefault(pool_id, set()).add(volume)
        statuses.update(
            (pool_id, (volume >= _SURVIVOR_VOLUME_24H_USD, origin))
            for pool_id, values in volumes.items()
            if len(values) == 1 and (volume := next(iter(values))) is not None
        )
    return statuses


@dataclass(slots=True)
class _ListedPools:
    canonical: set[str] = field(default_factory=set)
    seen_canonical: set[str] = field(default_factory=set)
    rejected: set[str] = field(default_factory=set)

    def add(
        self,
        pools: tuple[PoolRef, ...],
        window: CohortWindow,
        is_canonical: Callable[[PoolRef], bool],
        slice_bounds: tuple[datetime, datetime],
    ) -> set[str]:
        in_slice: set[str] = set()
        for pool in pools:
            if pool.network != NETWORK or pool.dex_id != DEX:
                continue
            canonical = is_canonical(pool)
            if canonical:
                self.seen_canonical.add(pool.address)
            created = _listing_creation(pool.created_at, window)
            if window.scan_start <= created < window.end:
                if canonical:
                    self.canonical.add(pool.address)
                    if slice_bounds[0] <= created < slice_bounds[1]:
                        in_slice.add(pool.address)
                else:
                    self.rejected.add(pool.address)
        return in_slice


def _listing_creation(created_at: datetime, window: CohortWindow) -> datetime:
    return created_at.replace(microsecond=0) if window.forward else created_at


async def _cross_check(  # noqa: PLR0913
    source: CohortMigrationSource,
    read: _MarketRead,
    window: CohortWindow,
    clock: Callable[[], datetime],
    scan: MigrationScan,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
    sleep: Callable[[float], Awaitable[None]],
    unindexed: Collection[str],
) -> tuple[ListingCoverage, tuple[PoolGap, ...], tuple[PoolGap, ...]]:
    listed = _ListedPools()
    gaps: list[str] = []
    slice_retries = 0
    tolerated_boundary_ties = 0
    start = window.start
    while start < window.end:
        end = min(start + _HOUR, window.end)
        young_hours = 0
        try:
            for attempt in range(_LISTING_ATTEMPTS):
                try:
                    tolerated_boundary_ties += await _list_slice(
                        read,
                        window,
                        (start, end),
                        clock,
                        listed,
                        is_canonical_pool=is_canonical_pool,
                        young_hours=young_hours,
                    )
                    break
                except _ListingInstabilityError as exc:
                    if attempt + 1 == _LISTING_ATTEMPTS:
                        raise
                    slice_retries += 1
                    if exc.in_slice_tie or young_hours:
                        young_hours += 1
                    delay = (exc.latest_receipt + _LISTING_RETRY_DELAY - clock()).total_seconds()
                    if delay > 0:
                        await sleep(delay)
                except PlaceboError as exc:
                    if isinstance(exc, _TERMINAL_LISTING_ERRORS) or attempt + 1 == _LISTING_ATTEMPTS:
                        raise
                    slice_retries += 1
                    await sleep(_LISTING_UPSTREAM_RETRY_SECONDS * 2**attempt)
        except (PlaceboError, _CoverageError) as exc:
            terminal = isinstance(exc, _TERMINAL_LISTING_ERRORS)
            uncovered_end = window.end if terminal else end
            reason = (
                "fresh_listing_unavailable_in_replay"
                if isinstance(exc, FreshResponseUnavailableError)
                else _reason(exc)
            )
            gaps.append(f"[{start.isoformat()}, {uncovered_end.isoformat()}): {reason}")
            if terminal:
                break
        start = end

    chain_ids = {pool.pool_address for pool in scan.pools}
    extra = listed.canonical - chain_ids
    absent = chain_ids.difference(listed.canonical, unindexed)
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
        slice_retries=slice_retries,
        tolerated_boundary_ties=tolerated_boundary_ties,
    )
    exclusion_conflicts = tuple(
        PoolGap(pool, "listed_but_unindexed") for pool in sorted(listed.seen_canonical.intersection(unindexed))
    )
    return listing, chain_gaps, exclusion_conflicts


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
        elif window.scan_start <= created < window.end:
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
    young_hours: int,
) -> int:
    first = await _list_slice_pass(
        read, window, bounds, clock, listed, is_canonical_pool=is_canonical_pool, young_hours=young_hours
    )
    if first.boundary_ties:
        # A shifted snapshot can skip an in-slice row even when the overlapping tie is outside the slice.
        # With newest-first sorting, the extra old hour only appends rows. Confirmation (a, b+1) uses a separate
        # CDN URL from (a, b) and the plain neighbouring slices (a±1, b±1), even within the same second.
        # It can match the previous slice widened on the young side (a+1-1, b+1). A nonzero Age on any
        # confirmation page triggers the 65-second retry wait for the CDN copy to expire.
        # The on-chain scan remains the authoritative census and the listing is a secondary cross-check.
        # Compare server dates when available so a local clock ahead of CoinGecko cannot reject fresh pages.
        confirm_after = first.latest_date if first.latest_date is not None else first.latest_receipt.timestamp()
        confirmation = await _list_slice_pass(
            read,
            window,
            bounds,
            clock,
            listed,
            is_canonical_pool=is_canonical_pool,
            young_hours=young_hours,
            confirm_after=confirm_after,
        )
        if first.canonical != confirmation.canonical or set(first.boundary_ties) != set(confirmation.boundary_ties):
            raise _ListingInstabilityError(
                "listing_unconfirmed_tie", max(first.latest_receipt, confirmation.latest_receipt)
            )
    return len(first.boundary_ties)


@dataclass(frozen=True, slots=True)
class _ListingPass:
    canonical: set[str]
    boundary_ties: list[datetime]
    latest_receipt: datetime
    latest_date: float | None


async def _list_slice_pass(  # noqa: PLR0913
    read: _MarketRead,
    window: CohortWindow,
    bounds: tuple[datetime, datetime],
    clock: Callable[[], datetime],
    listed: _ListedPools,
    *,
    is_canonical_pool: Callable[[PoolRef], bool],
    young_hours: int,
    confirm_after: float | None = None,
) -> _ListingPass:
    start, end = bounds
    lower = max(start, window.scan_start)
    canonical: set[str] = set()
    seen: dict[str, datetime] = {}
    boundary_ties: list[datetime] = []
    previous_ages: tuple[int, int] | None = None
    previous_origin: datetime | None = None
    previous_receipt: datetime | None = None
    previous_date: float | None = None
    latest_receipt: datetime | None = None
    previous_creation: datetime | None = None
    widened = min(young_hours, max(0, (clock() - end) // _HOUR)) if young_hours else 0
    page_cap = _LISTING_PAGE_CAP + widened * _LISTING_EXTRA_PAGES_PER_HOUR
    age_pad = int(confirm_after is not None)
    for page in range(1, page_cap + 1):
        sent = clock()
        # Round outward. The extra hour on the old side allows time to fetch pages.
        ages = (max(0, (sent - end) // _HOUR - young_hours), max(1, (sent - start) // _HOUR + 2) + age_pad)
        pools = await read.request(
            COINGECKO_LISTING_ENDPOINT,
            read.port.megafilter_pool_refs(
                NETWORK, age_min_hours=ages[0], age_max_hours=ages[1], dex_id=DEX, page=page
            ),
        )
        origin = datetime.fromtimestamp(read.observe(COINGECKO_LISTING_ENDPOINT), UTC)
        arrival = read.port.last_received_at_unix
        receipt = datetime.fromtimestamp(arrival, UTC) if arrival is not None else clock()
        latest_receipt = max(latest_receipt, receipt) if latest_receipt is not None else receipt
        # Keep observed listings across retries. The canonical filter and chain cross-check still apply.
        canonical.update(listed.add(pools, window, is_canonical_pool, (lower, end)))
        date = read.port.last_response_date_unix
        cached = (age_pad > 0 or previous_receipt is not None) and read.port.last_response_age_seconds != 0
        before_confirmation = (
            confirm_after is not None and date is not None and date + _SECOND.total_seconds() < confirm_after
        )
        # Compare server dates directly. Allow one second of precision only when comparing with local receipt time.
        if (
            cached
            or before_confirmation
            or (
                previous_receipt is not None
                and date is not None
                and (
                    (previous_date is not None and date < previous_date)
                    or date + _SECOND.total_seconds() < previous_receipt.timestamp()
                )
            )
        ):
            raise _ListingInstabilityError("listing_cached_page", latest_receipt)
        if (
            not all(_covers_listing_bounds(time, ages, bounds) for time in (origin, clock()))
            or (previous_ages is not None and ages != previous_ages)
            or (previous_origin is not None and origin < previous_origin)
        ):
            raise _ListingInstabilityError("listing_age_drift", latest_receipt)
        if date is not None:
            previous_date = date
        if not pools:
            return _ListingPass(canonical, boundary_ties, latest_receipt, previous_date)
        page_times = {pool.address: pool.created_at for pool in pools}
        if len(page_times) != len(pools):
            raise _ListingInstabilityError("listing_page_overlap", latest_receipt)
        created = tuple(pool.created_at for pool in pools)
        if overlaps := seen.keys() & page_times.keys():
            boundary = created[0]
            if boundary != previous_creation or any(
                seen[pool] != boundary or page_times[pool] != boundary for pool in overlaps
            ):
                raise _ListingInstabilityError("listing_page_overlap", latest_receipt)
            normalized_boundary = _listing_creation(boundary, window)
            if lower <= normalized_boundary < end:
                raise _ListingInstabilityError("listing_page_overlap", latest_receipt, in_slice_tie=True)
            # With descending creation time and arbitrary tie order, offset pagination can only duplicate or
            # skip members of the tie at the page boundary. That tie lies outside the slice.
            boundary_ties.append(normalized_boundary)
        if (previous_creation is not None and created[0] > previous_creation) or any(
            newer < older for newer, older in pairwise(created)
        ):
            raise _ListingInstabilityError("listing_order_changed", latest_receipt)
        if created[-1] < start:
            return _ListingPass(canonical, boundary_ties, latest_receipt, previous_date)
        seen.update(page_times)
        previous_ages, previous_origin, previous_receipt, previous_creation = ages, origin, receipt, created[-1]
    raise _CoverageError("listing_pagination_incomplete")


def _covers_listing_bounds(time: datetime, ages: tuple[int, int], bounds: tuple[datetime, datetime]) -> bool:
    return time - ages[1] * _HOUR <= bounds[0] and time - ages[0] * _HOUR >= bounds[1]


def _reason(exc: PlaceboError | _CoverageError) -> str:
    if isinstance(exc, _CoverageError):
        return str(exc)
    if isinstance(exc, CallBudgetExceeded):
        return "call_budget_exhausted"
    if isinstance(exc, (FreshResponseUnavailableError, ReplayMissError)):
        return "replay_miss"
    if isinstance(exc, PlanUnavailable):
        return "plan_unavailable"
    if isinstance(exc, RateLimited):
        return "rate_limited"
    return "upstream_error"
