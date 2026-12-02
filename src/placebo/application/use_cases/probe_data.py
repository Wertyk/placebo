"""Measure CoinGecko coverage with bounded, reproducible requests."""

import time
from calendar import monthrange
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from math import isclose
from typing import Literal

from placebo.application.ports import ApiUsage, MarketData, PoolDiscovery
from placebo.domain.errors import PlaceboError, PlanUnavailable, RateLimited, UpstreamError
from placebo.domain.market.models import (
    ApiUsageSnapshot,
    Candle,
    CursorPage,
    PoolSnapshot,
    Trade,
    WalletTrade,
    new_trades,
)

NETWORK = "solana"
PUMPSWAP = "pumpswap"
DEAD_RESERVE_USD = 1.0
INTERVAL = timedelta(minutes=5)
SECOND = timedelta(seconds=1)
DAY = timedelta(days=1)
DEFAULT_PAGE_CAP = 5
CATEGORY_PAGE_SIZE = 50
TRADE_PAGE_CAP = 2
TRADE_PAGE_SIZE = 300
MIN_CALLS = 2
AGE_SLICES_HOURS = ((720, 2161), (2160, 4321), (4320, 8760))
MONTHS_IN_YEAR = 12
OHLCV_LOOKBACK_MONTHS = 6

type ReserveObservations = dict[tuple[str, str], set[float]]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _span(times: Iterable[datetime]) -> str:
    values = tuple(times)
    if not values:
        return "no timestamps"
    return f"{min(values).isoformat()} to {max(values).isoformat()}"


def _dead(pool: PoolSnapshot) -> bool:
    return pool.reserve_usd is not None and 0 <= pool.reserve_usd <= DEAD_RESERVE_USD


def _unique(pools: Iterable[PoolSnapshot], observations: ReserveObservations | None = None) -> tuple[PoolSnapshot, ...]:
    merged: dict[tuple[str, str], PoolSnapshot] = {}
    for pool in pools:
        key = (pool.ref.network, pool.ref.address)
        reserve = pool.reserve_usd
        if observations is not None and reserve is not None:
            observations.setdefault(key, set()).add(reserve)
        previous = merged.get(key)
        if previous is not None and previous.reserve_usd is not None and (reserve is None or _dead(previous)):
            # Keep positive evidence of a dead observation when current snapshots disagree.
            merged[key] = replace(pool, reserve_usd=previous.reserve_usd)
        else:
            merged[key] = pool
    return tuple(merged.values())


def _ohlcv_start(end: datetime) -> datetime:
    year, month = divmod(end.year * MONTHS_IN_YEAR + end.month - 1 - OHLCV_LOOKBACK_MONTHS, MONTHS_IN_YEAR)
    return end.replace(year=year, month=month + 1, day=min(end.day, monthrange(year, month + 1)[1]))


def _overlapping_candles(candles: tuple[Candle, ...], pool: PoolSnapshot, before: datetime) -> tuple[Candle, ...]:
    lower = max(pool.ref.created_at, _ohlcv_start(before))
    # A launch bucket can begin before pool creation and still overlap it.
    return tuple(bar for bar in candles if lower <= before and bar.ts <= before and bar.ts + INTERVAL > lower)


def _pool_counts(pools: tuple[PoolSnapshot, ...]) -> str:
    dead = [pool.ref.address for pool in pools if _dead(pool)]
    missing = sum(pool.reserve_usd is None for pool in pools)
    times = _span(pool.ref.created_at for pool in pools)
    examples = f". Dead examples: {', '.join(dead[:3])}" if dead else ""
    return f"{len(pools)} unique pools, {len(dead)} dead, {missing} missing reserve. Created {times}{examples}."


@dataclass(slots=True)
class _Sample:
    pools: tuple[PoolSnapshot, ...]
    nonempty_pages: int
    requested_pages: int
    stop: str

    def summary(self) -> str:
        return (
            f"{self.nonempty_pages} distinct nonempty pages from {self.requested_pages} requests ({self.stop}). "
            f"{_pool_counts(self.pools)}"
        )


@dataclass(slots=True)
class _Probe:
    discovery: PoolDiscovery
    market: MarketData
    max_calls: int
    now: datetime
    page_cap: int
    http_attempts: Callable[[], int] | None = None
    requests: int = 0
    last_issue: str = ""
    warnings: list[str] = field(default_factory=list)
    reserve_observations: ReserveObservations = field(default_factory=dict)

    def reserve_conflicts(self) -> list[str]:
        conflicts = [
            f"- {address} ({network}): " + ", ".join(f"${reserve}" for reserve in sorted(reserves))
            for (network, address), reserves in sorted(self.reserve_observations.items())
            if len(reserves) > 1
        ]
        if not conflicts:
            return []
        return [
            "",
            "## Conflicting current reserve observations",
            "",
            "The dead-pool sample retains addresses with any dead reserve observation.",
            *conflicts,
        ]

    async def ask[T](self, label: str, operation: Callable[[], Awaitable[T]], *, reserve: int = 1) -> T | None:
        self.last_issue = ""
        spent = max(self.requests, self.http_attempts()) if self.http_attempts is not None else self.requests
        if spent >= self.max_calls - reserve:
            self.last_issue = "call budget"
            return None
        self.requests += 1
        try:
            return await operation()
        except PlaceboError as exc:
            if isinstance(exc, PlanUnavailable):
                self.last_issue = "plan unavailable"
            elif isinstance(exc, RateLimited):
                self.last_issue = "rate limited"
            else:
                self.last_issue = "upstream request failed"
            self.warnings.append(f"{label} ({self.last_issue})")
            return None

    async def pool_pages(
        self, label: str, fetch: Callable[[int], Awaitable[tuple[PoolSnapshot, ...]]], *, reserve: int
    ) -> _Sample:
        found: list[PoolSnapshot] = []
        seen: set[frozenset[tuple[str, str]]] = set()
        stop = f"page cap {self.page_cap}"
        start = self.requests
        for number in range(1, self.page_cap + 1):
            pools = await self.ask(label, partial(fetch, number), reserve=reserve)
            if pools is None:
                stop = self.last_issue
                break
            identities = frozenset((pool.ref.network, pool.ref.address) for pool in pools)
            found.extend(pools)
            if not identities or identities in seen:
                stop = f"{'empty' if not identities else 'repeated'} page {number}"
                break
            seen.add(identities)
        return _Sample(
            _unique((pool for pool in found if pool.ref.network == NETWORK), self.reserve_observations),
            len(seen),
            self.requests - start,
            stop,
        )

    async def megafilter(self) -> tuple[list[str], tuple[PoolSnapshot, ...]]:
        lines = [
            "## Megafilter",
            "",
            "PumpSwap on Solana, lowest current reserve first. Age bounds are hours before each request.",
            "",
        ]
        found: list[PoolSnapshot] = []
        reserve = min(16, max(1, self.max_calls // 2))
        for i, (lo, hi) in enumerate(AGE_SLICES_HOURS, start=1):

            async def fetch(page: int, lo: int = lo, hi: int = hi) -> tuple[PoolSnapshot, ...]:
                return await self.discovery.megafilter_slice(
                    NETWORK,
                    age_min_hours=lo,
                    age_max_hours=hi,
                    page=page,
                    dex_id=PUMPSWAP,
                    sort="reserve_in_usd_asc",
                )

            other_slices = len(AGE_SLICES_HOURS) - i if self.max_calls >= 2 * len(AGE_SLICES_HOURS) else 0
            sample = await self.pool_pages(f"Megafilter {lo}-{hi} h", fetch, reserve=reserve + other_slices)
            found.extend(sample.pools)
            lines.append(f"- {lo}-{hi} h: {sample.summary()}")
        pools = _unique(found)
        lines.append(f"- Across overlapping slices: {_pool_counts(pools)}")
        return lines, pools

    async def category(self) -> tuple[list[str], tuple[PoolSnapshot, ...]]:
        lines = ["## Categories", ""]
        names: dict[str, str] = {}
        pages_read = 0
        reserve = min(12, max(1, self.max_calls // 3))
        reached_cap = False
        for page in range(1, self.page_cap + 1):
            rows = await self.ask(
                "List GeckoTerminal categories", partial(self.discovery.categories, page=page), reserve=reserve
            )
            if rows is None or not rows:
                break
            pages_read += 1
            reached_cap = page == self.page_cap
            names.update({row.id: row.name for row in rows})
            if any(_pumpswap_category(value) for row in rows for value in (row.id, row.name)):
                break
            if len(rows) < CATEGORY_PAGE_SIZE:
                break
        matches = sorted(key for key, name in names.items() if _pumpswap_category(key) or _pumpswap_category(name))
        category = matches[0] if matches else "pump-fun" if "pump-fun" in names else None
        cap_note = f" (page cap {self.page_cap} reached)" if reached_cap else ""
        lines.append(f"Read {pages_read} nonempty category-list pages with {len(names)} unique IDs{cap_note}.")
        if category is None:
            reason = f" ({self.last_issue})" if self.last_issue else ""
            lines.append(f"PumpSwap and pump-fun categories were absent from the returned pages{reason}.")
            return lines, ()

        async def fetch(page: int) -> tuple[PoolSnapshot, ...]:
            return await self.discovery.category_pools(category, page=page, sort="pool_created_at_desc")

        sample = await self.pool_pages("Category pools", fetch, reserve=reserve)
        cutoff = self.now - timedelta(days=30)
        old = tuple(pool for pool in sample.pools if pool.ref.created_at <= cutoff)
        swap = tuple(pool for pool in old if pool.ref.dex_id == PUMPSWAP)
        lines.extend(
            (
                f"- {category}, newest first. Pool counts cover Solana: {sample.summary()}",
                f"- Pools aged at least 30 days: {_pool_counts(old)}",
                f"- PumpSwap subset aged at least 30 days: {_pool_counts(swap)}",
            )
        )
        return lines, sample.pools

    async def ohlcv(self, pools: tuple[PoolSnapshot, ...]) -> tuple[list[str], list[tuple[PoolSnapshot, Candle]]]:
        lines = ["## OHLCV for dead PumpSwap pools", ""]
        windows: list[tuple[PoolSnapshot, Candle]] = []
        dead = sorted(
            (pool for pool in pools if pool.ref.dex_id == PUMPSWAP and _dead(pool)),
            key=lambda pool: pool.ref.created_at,
        )
        if not dead:
            lines.append("No dead PumpSwap pool was observed in the discovery samples.")
        tested = covered = undetermined = empty_queries = failed_queries = censored_queries = invalid_queries = 0
        for pool in dead[:3]:
            ref = pool.ref
            # Query near launch as well: a recent window can be empty for a pool that died long ago.
            launch_end = min(self.now, ref.created_at + 7 * DAY)
            bounds = [("near launch", launch_end)]
            if launch_end < self.now:
                bounds.append(("recent", self.now))
            found = False
            inconclusive = False
            for label, before in bounds:
                candles = await self.ask(
                    "Dead-pool OHLCV",
                    partial(
                        self.market.pool_ohlcv,
                        ref.network,
                        ref.address,
                        "minute",
                        aggregate=5,
                        before_timestamp=before,
                        limit=24,
                    ),
                    reserve=min(9, max(1, self.max_calls // 3)),
                )
                if candles is None:
                    censored_queries += self.last_issue == "call budget"
                    failed_queries += self.last_issue != "call budget"
                    lines.append(f"- {ref.address} {label}: {self.last_issue}.")
                    inconclusive = True
                    break
                overlapping = _overlapping_candles(candles, pool, before)
                lines.append(
                    f"- {ref.address} {label}: {len(overlapping)} overlapping five-minute candles "
                    f"from {len(candles)} returned, {_span(c.ts for c in overlapping)}."
                )
                if overlapping:
                    found = True
                    windows.extend((pool, bar) for bar in overlapping if bar.ts + INTERVAL <= self.now)
                    break
                if candles:
                    invalid_queries += 1
                    inconclusive = True
                else:
                    empty_queries += 1
            if found:
                covered += 1
                tested += 1
            elif inconclusive or launch_end < _ohlcv_start(self.now):
                undetermined += 1
                reason = (
                    "incomplete or non-overlapping responses"
                    if inconclusive
                    else "lifetime gap between six-month windows"
                )
                lines.append(f"- {ref.address}: OHLCV coverage undetermined ({reason}).")
            else:
                tested += 1
        lines.append(f"PumpSwap dead pools tested: {tested}. Covered by five-minute candles: {covered}.")
        lines.append(f"Pools with undetermined coverage: {undetermined}.")
        lines.append(
            f"OHLCV queries: {empty_queries} successful empty, {failed_queries} failed, "
            f"{censored_queries} budget-censored. Queries with only non-overlapping candles: {invalid_queries}."
        )
        return lines, windows

    async def trade_window(
        self, pool: PoolSnapshot, start: datetime, end: datetime, *, reserve: int, page_cap: int = TRADE_PAGE_CAP
    ) -> tuple[tuple[Trade, ...], str]:
        ref = pool.ref

        async def fetch(cursor: str | None) -> CursorPage[Trade]:
            page = await self.market.pool_trades_range(
                ref.network, ref.address, start=start, end=end, cursor=cursor, per_page=TRADE_PAGE_SIZE
            )
            if any(not start <= trade.block_timestamp <= end for trade in page.items):
                raise UpstreamError("Trade timestamp is outside the requested range")
            return page

        return await self.cursor_window("Pool trades range", fetch, reserve=reserve, page_cap=page_cap)

    async def cursor_window[T: Trade](
        self, label: str, fetch: Callable[[str | None], Awaitable[CursorPage[T]]], *, reserve: int, page_cap: int
    ) -> tuple[tuple[T, ...], str]:
        cursor = None
        seen: set[str] = set()
        seen_trades: set[str | Trade] = set()
        items: list[T] = []
        for _ in range(page_cap):
            page = await self.ask(label, partial(fetch, cursor), reserve=reserve)
            if page is None:
                return tuple(items), self.last_issue
            items.extend(new_trades(page.items, seen_trades))
            if not page.cursor_known:
                return tuple(items), "indeterminate cursor"
            if page.next_cursor in seen:
                return tuple(items), "repeated cursor"
            cursor = page.next_cursor
            if cursor is None or cursor == "":
                return tuple(items), "complete"
            seen.add(cursor)
        return tuple(items), f"cursor page cap {page_cap}"

    async def candle_timestamp(
        self, windows: list[tuple[PoolSnapshot, Candle]], *, reserve: int
    ) -> tuple[list[str], Trade | None, Literal["open", "close"] | None]:
        lines: list[str] = []
        trade_choice = None
        volumes = {(pool.ref.address, bar.ts): bar.volume_usd or 0 for pool, bar in windows}
        # A quieter pair of intervals is more likely to fit within the cursor cap.
        candidates = sorted(
            ((pool, bar) for pool, bar in windows if (bar.volume_usd or 0) > 0),
            key=lambda row: (
                volumes[row[0].ref.address, row[1].ts] + volumes.get((row[0].ref.address, row[1].ts - INTERVAL), 0)
            ),
        )
        for pool, bar in candidates[:3]:
            trades, outcome = await self.trade_window(
                pool, bar.ts - INTERVAL, bar.ts + INTERVAL - SECOND, reserve=reserve
            )
            trade_choice = next((trade for trade in trades if trade.tx_from_address), trade_choice)
            before = tuple(trade for trade in trades if trade.block_timestamp < bar.ts)
            after = tuple(trade for trade in trades if trade.block_timestamp >= bar.ts)
            following = _compare_candle(pool, bar, after) if outcome == "complete" else "unassessed"
            preceding = _compare_candle(pool, bar, before) if outcome == "complete" else "unassessed"
            lines.append(
                f"- {pool.ref.address}, UTC candle {bar.ts.isoformat()}, {outcome}: "
                f"preceding interval {len(before)} trades ({_span(t.block_timestamp for t in before)}), "
                f"following interval {len(after)} trades ({_span(t.block_timestamp for t in after)}). "
                f"OHLC and volume against fetched trades: preceding {preceding}, following {following}."
            )
            if outcome == "complete" and {preceding, following} == {"match", "mismatch"}:
                return lines, trade_choice, "open" if following == "match" else "close"
            if outcome in {"call budget", "plan unavailable"}:
                break
        return lines, trade_choice, None

    async def active_windows(self, pools: tuple[PoolSnapshot, ...]) -> AsyncIterator[list[tuple[PoolSnapshot, Candle]]]:
        sampled: set[str] = set()
        async for windows in self.comparison_candles(pools, sampled):
            yield windows
        recent = await self.ask(
            "Recent PumpSwap comparison pools",
            lambda: self.discovery.megafilter_slice(
                NETWORK, age_min_hours=0, age_max_hours=168, page=1, dex_id=PUMPSWAP, sort="h24_volume_usd_desc"
            ),
            reserve=min(7, max(1, self.max_calls // 3)),
        )
        async for windows in self.comparison_candles(recent or (), sampled):
            yield windows

    async def comparison_candles(
        self, pools: tuple[PoolSnapshot, ...], sampled: set[str]
    ) -> AsyncIterator[list[tuple[PoolSnapshot, Candle]]]:
        candidates = sorted(
            (
                pool
                for pool in pools
                if pool.ref.network == NETWORK
                and pool.ref.dex_id == PUMPSWAP
                and not _dead(pool)
                and pool.ref.address not in sampled
            ),
            key=lambda pool: pool.volume_24h or 0,
            reverse=True,
        )
        before = self.now - 2 * INTERVAL
        for pool in candidates[:3]:
            sampled.add(pool.ref.address)
            candles = await self.ask(
                "Comparison OHLCV",
                partial(
                    self.market.pool_ohlcv,
                    NETWORK,
                    pool.ref.address,
                    "minute",
                    aggregate=5,
                    before_timestamp=before,
                    limit=8,
                ),
                reserve=min(6, max(1, self.max_calls // 3)),
            )
            if candles is None and self.last_issue == "call budget":
                break
            windows = [
                (pool, bar)
                for bar in _overlapping_candles(candles or (), pool, before)
                if bar.ts + INTERVAL <= self.now and (bar.volume_usd or 0) > 0
            ]
            if windows:
                yield windows

    async def trades_depth(self, pools: tuple[PoolSnapshot, ...]) -> tuple[list[str], Trade | None]:
        lines = ["## Trades range depth", ""]
        old = [
            pool
            for pool in pools
            if pool.ref.network == NETWORK
            and pool.ref.dex_id == PUMPSWAP
            and pool.ref.created_at <= self.now - 30 * DAY
        ]
        if not old:
            return [*lines, "No PumpSwap pool aged at least 30 days was available."], None
        pool = min(old, key=lambda candidate: candidate.ref.created_at)
        born = pool.ref.created_at
        lines.append(f"Oldest discovered pool sampled: {pool.ref.address}, created {born.isoformat()}.")
        observed: list[Trade] = []
        for start, duration in (
            (born, INTERVAL),
            (born, timedelta(hours=1)),
            (born, 30 * DAY),
            (born + 30 * DAY, 30 * DAY),
            (max(born, self.now - 30 * DAY), 30 * DAY),
        ):
            end = min(start + duration, self.now)
            trades, outcome = await self.trade_window(pool, start, end, reserve=min(3, max(1, self.max_calls // 4)))
            lines.append(
                f"- {start.isoformat()} to {end.isoformat()}: {len(trades)} trades ({outcome}), "
                f"{_span(t.block_timestamp for t in trades)}."
            )
            observed.extend(trades)
            if observed or outcome in {"call budget", "plan unavailable"}:
                break
        if not observed:
            return [*lines, "Earliest observed trade: unavailable in the sampled windows."], None
        earliest = min(observed, key=lambda trade: trade.block_timestamp)
        lines.append(f"Earliest observed trade: {earliest.block_timestamp.isoformat()} within the sampled windows.")
        return lines, next((trade for trade in observed if trade.tx_from_address), None)

    async def wallet(self, trade: Trade | None, pools: tuple[PoolSnapshot, ...]) -> list[str]:
        lines = ["## Wallet trades", ""]
        if trade is None and pools:
            ref = max(pools, key=lambda pool: pool.ref.created_at).ref
            recent = await self.ask(
                "Recent pool trades for wallet sample",
                lambda: self.market.pool_trades(ref.network, ref.address, per_page=5, trading_period="30d"),
                reserve=2,
            )
            if recent is not None:
                trade = next((row for row in recent.items if row.tx_from_address), None)
        if trade is None:
            return [*lines, "No trade sender was available for a Solana wallet coverage check."]
        start = trade.block_timestamp - timedelta(minutes=15)
        end = min(trade.block_timestamp + timedelta(minutes=15), self.now)

        async def fetch(cursor: str | None) -> CursorPage[WalletTrade]:
            return await self.market.wallet_trades(trade.tx_from_address, start=start, end=end, cursor=cursor)

        rows, status = await self.cursor_window("Solana wallet trades", fetch, reserve=1, page_cap=TRADE_PAGE_CAP)
        matched = sum(bool(trade.tx_hash) and row.tx_hash == trade.tx_hash for row in rows)
        lines.append(
            f"Solana sender from a sampled pool trade, {start.isoformat()} to {end.isoformat()}: "
            f"{len(rows)} wallet trades ({status}), {matched} with the source transaction signature, "
            f"{_span(row.block_timestamp for row in rows)}."
        )
        return lines


def _pumpswap_category(value: str) -> bool:
    return value.lower().replace("-", "").replace("_", "").replace(" ", "") == PUMPSWAP


def _trade_base_price(pool: PoolSnapshot, trade: Trade) -> float | None:
    base = pool.ref.base_token_address
    if trade.from_token_address == base:
        return trade.price_from_usd
    if trade.to_token_address == base:
        return trade.price_to_usd
    if trade.from_token_address is not None and trade.to_token_address is not None:
        return None
    return trade.price_to_usd if trade.kind == "buy" else trade.price_from_usd


def _compare_candle(
    pool: PoolSnapshot, candle: Candle, trades: tuple[Trade, ...]
) -> Literal["match", "mismatch", "ambiguous"]:
    if not trades:
        return "mismatch"
    prices: dict[tuple[datetime, int], set[float]] = {}
    for trade in trades:
        price = _trade_base_price(pool, trade)
        if price is None:
            return "ambiguous"
        prices.setdefault((trade.block_timestamp, trade.block_number), set()).add(price)
    all_prices = [price for group in prices.values() for price in group]
    volume = sum(trade.volume_usd for trade in trades)
    if not (
        candle.volume_usd is not None
        and isclose(candle.h, max(all_prices), rel_tol=0.01)
        and isclose(candle.l, min(all_prices), rel_tol=0.01)
        and isclose(candle.volume_usd, volume, rel_tol=0.05)
    ):
        return "mismatch"
    first, last = prices[min(prices)], prices[max(prices)]
    # The API's trade ID and response row order do not establish order within a block.
    if len(first) != 1 or len(last) != 1:
        return "ambiguous"
    if isclose(candle.o, next(iter(first)), rel_tol=0.01) and isclose(candle.c, next(iter(last)), rel_tol=0.01):
        return "match"
    return "mismatch"


def _counter(before: int | None, after: int | None) -> str:
    if before is None or after is None:
        return "unavailable"
    delta = after - before
    return f"{before} → {after} (delta {delta:+d})" if delta >= 0 else f"{before} → {after} (counter reset)"


def _usage_lines(before: ApiUsageSnapshot | None, after: ApiUsageSnapshot | None) -> list[str]:
    first, last = before or ApiUsageSnapshot(), after or ApiUsageSnapshot()
    return [
        f"- Account monthly calls: {_counter(first.current_total_monthly_calls, last.current_total_monthly_calls)}",
        "- Key monthly calls: "
        + _counter(first.api_key_current_total_monthly_calls, last.api_key_current_total_monthly_calls),
    ]


async def probe_data(  # noqa: PLR0913
    discovery: PoolDiscovery,
    market: MarketData,
    usage: ApiUsage,
    *,
    max_calls: int = 60,
    page_cap: int = DEFAULT_PAGE_CAP,
    now: Callable[[], datetime] = _utcnow,
    monotonic: Callable[[], float] = time.monotonic,
    http_attempts: Callable[[], int] | None = None,
) -> str:
    """Return a Markdown evidence report with room for both usage readings."""
    if max_calls < MIN_CALLS:
        raise ValueError("The probe requires at least two calls for the usage readings")
    if page_cap < 1:
        raise ValueError("The probe requires a positive pool page cap")
    started = monotonic()
    probe = _Probe(discovery, market, max_calls, now(), page_cap, http_attempts)
    before = await probe.ask("Initial usage reading", usage.api_usage)
    meta, mega_pools = await probe.megafilter()
    category, category_pools = await probe.category()
    pools = _unique((*mega_pools, *category_pools))
    ohlcv, windows = await probe.ohlcv(pools)
    convention = ["## Candle timestamp convention", ""]
    evidence, convention_trade, inferred = await probe.candle_timestamp(windows, reserve=min(9, max(1, max_calls // 3)))
    convention.extend(evidence)
    if inferred is None:
        async for active in probe.active_windows(pools):
            windows.extend(active)
            convention.append(f"Active PumpSwap comparison: {active[0][0].ref.address}.")
            evidence, active_trade, inferred = await probe.candle_timestamp(
                active, reserve=min(5, max(1, max_calls // 4))
            )
            convention.extend(evidence)
            convention_trade = active_trade or convention_trade
            if inferred is not None:
                break
    if inferred is None:
        convention.append("Inconclusive. A complete, unambiguous tape must match one candidate interval alone.")
    else:
        convention.append(f"Interval {inferred} matched in the sampled candle (1% OHLC and 5% volume tolerances).")
    depth, depth_trade = await probe.trades_depth(pools)
    wallet = await probe.wallet(convention_trade or depth_trade, _unique((*pools, *(pool for pool, _ in windows))))
    after = await probe.ask("Final usage reading", usage.api_usage, reserve=0)
    lines = [
        "# CoinGecko data probe",
        "",
        f"Run UTC: {probe.now.isoformat()}",
        f"Dead means current reported reserve from $0 through ${DEAD_RESERVE_USD:g}, inclusive.",
        "Powered by [CoinGecko API](https://www.coingecko.com/en/api). "
        "On-chain data provided by [GeckoTerminal](https://www.geckoterminal.com/).",
        "",
        *meta,
        "",
        *category,
        *probe.reserve_conflicts(),
        "",
        *ohlcv,
        "",
        *convention,
        "",
        *depth,
        "",
        *wallet,
        "",
        "## Calls spent",
        "",
        f"- Port requests: {probe.requests}/{max_calls} (including both usage readings).",
        *_usage_lines(before, after),
        f"- Wall time: {monotonic() - started:.2f} s.",
    ]
    if http_attempts is not None:
        lines.append(f"- Local HTTP attempts, including retries: {http_attempts()}/{max_calls}.")
    if probe.warnings:
        lines.extend(("", "## Probe request failures", "", *(f"- {error}" for error in probe.warnings)))
    return "\n".join(lines) + "\n"
