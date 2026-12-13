import asyncio
import json
from collections import deque
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from placebo.application.ports import CohortMarketData
from placebo.application.ports_onchain import FinalizedHead, SignatureHit, TransactionMigrations
from placebo.application.use_cases import build_cohort as cohort_use_case
from placebo.application.use_cases.build_cohort import (
    DEFAULT_HORIZON,
    CohortBuild,
    CohortBuilder,
    CohortWindow,
    ForwardCohortContext,
    build_cohort,
)
from placebo.domain.errors import (
    CallBudgetExceeded,
    FreshResponseUnavailableError,
    PlanUnavailable,
    RateLimited,
    UpstreamError,
    UpstreamNotFound,
)
from placebo.domain.market.models import Candle, CandleCurrency, CursorPage, PoolRef, PoolSnapshot, Trade
from placebo.domain.universe.migration import WSOL_MINT, Migration

NOW = datetime(2026, 12, 2, 14, tzinfo=UTC)
GRID = NOW - timedelta(hours=25)
START = GRID + timedelta(seconds=20)
END = GRID + timedelta(minutes=10)
CUTOFF = GRID + timedelta(minutes=25)
NON_WSOL_QUOTE = "USDC"
WINDOW = CohortWindow(START, END, CUTOFF)


def migration(address: str, slot: int = 1) -> Migration:
    return Migration(
        address, f"mint-{address}", WSOL_MINT, address, slot, START, 123, 456, 7, 9, "mayhem", "migrate_v2", "a"
    )


class Transaction:
    failed = False
    block_time = START

    def __init__(self, opening: Migration) -> None:
        self.opening = opening

    def decode(self, block_time: datetime | None) -> TransactionMigrations:
        return TransactionMigrations(block_time, (self.opening,))


class Source:
    rpc_calls = 0

    def __init__(self, pools: tuple[str, ...]) -> None:
        self.pools = {address: migration(address, i) for i, address in enumerate(pools, start=2)}
        self.creation_times: dict[str, datetime] = {}
        self.reached_boundary = True
        self.attempt_cost = 1
        self.index_time = START

    def withdraw_authority(self) -> str:
        return "a"

    def finalized_head(self) -> FinalizedHead:
        return FinalizedHead(100, NOW)

    def signature_page(
        self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
    ) -> tuple[SignatureHit, ...]:
        self.rpc_calls += self.attempt_cost
        if before is not None:
            return ()
        return (
            *(SignatureHit(p.pool_address, p.slot, self.index_time) for p in reversed(self.pools.values())),
            *((SignatureHit("old", 0, GRID),) if self.reached_boundary else ()),
        )

    def discard_signature_pages(self, authority: str) -> None:
        assert not self.reached_boundary or self.index_time != START

    def discard_transaction_evidence(self, hit: SignatureHit) -> None:
        assert hit.block_time != START

    def pool_creation_time(self, pool: str) -> datetime | None:
        self.rpc_calls += self.attempt_cost
        return self.creation_times.get(pool)

    def block_time(self, slot: int) -> datetime | None:
        # Finalized slot times are the truth the scanner confirms out-of-window index times against.
        if slot == 0:
            return GRID
        assert slot in {pool.slot for pool in self.pools.values()}
        return START

    def transaction(self, hit: SignatureHit) -> Transaction:
        self.rpc_calls += self.attempt_cost
        return Transaction(self.pools[hit.signature])


def ref(pool: str) -> PoolRef:
    return PoolRef("solana", pool, "pumpswap", f"mint-{pool}", WSOL_MINT, START)


def candle(minute: int, *, opening: float = 1, close: float = 2) -> Candle:
    return Candle(GRID + timedelta(minutes=minute), opening, 3, 0.5, close, volume_quote=1, currency="token")


class Market(CohortMarketData):
    attempts = 0
    last_receipt_unix: float | None = None
    last_response_age_seconds: int | None = None
    last_received_at_unix: float | None = None
    last_response_date_unix: float | None = None

    def __init__(self) -> None:
        self.candles: dict[str, tuple[Candle, ...] | Exception] = {}
        self.fresh_candles: dict[str, tuple[Candle, ...] | Exception] = {}
        self.fresh_chart_requests: list[str] = []
        self.pool_responses: dict[str, PoolSnapshot | Exception] = {}
        self.pool_requests: list[str] = []
        self.data_budget: int | None = None
        self.snapshot_addresses: Sequence[str] = ()
        self.snapshots: tuple[PoolSnapshot, ...] = ()
        self.listed: tuple[PoolRef, ...] = ()
        self.pages: dict[tuple[str, datetime], tuple[Candle, ...] | Exception] = {}
        self.trades: dict[str, CursorPage[Trade] | Exception] = {}
        self.used_currencies: list[tuple[str, CandleCurrency]] = []
        self.chart_requests: list[tuple[CandleCurrency, datetime]] = []
        self.usd_only: dict[str, tuple[Candle, ...]] = {}
        self.usd_pages: dict[tuple[str, datetime], tuple[Candle, ...] | Exception] = {}
        self.tape_bounds: list[tuple[datetime, datetime]] = []
        self.listing_pages: dict[int, tuple[PoolRef, ...] | Exception] = {}
        self.listing_responses: deque[tuple[PoolRef, ...] | Exception] = deque()
        self.listing_requests: list[int] = []
        self.listing_sent_at: list[datetime] = []
        self.listing_ages: list[tuple[int, int]] = []
        self.listing_origin_ages: deque[timedelta] = deque()
        self.listing_response_ages: deque[int | None] = deque()
        self.listing_date_ages: deque[timedelta | None] = deque()
        self.listing_delays: deque[timedelta] = deque()
        self.sleeps: list[float] = []
        self.now = NOW
        self.attempt_cost = 1
        self.reads = 0
        self.origin: datetime | None = None

    def _receipt(self) -> None:
        self.attempts += self.attempt_cost
        self.reads += 1
        self.last_receipt_unix = (self.origin or NOW - timedelta(seconds=30 - self.reads)).timestamp()
        self.last_response_age_seconds = 0

    @property
    def has_data_budget(self) -> bool:
        return self.data_budget is None or self.attempts < self.data_budget

    async def fresh_pool(self, network: str, address: str) -> PoolSnapshot:
        assert network == "solana"
        self._receipt()
        self.pool_requests.append(address)
        response = self.pool_responses[address]
        if isinstance(response, Exception):
            raise response
        return response

    async def pool_ohlcv(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        timeframe: str,
        *,
        aggregate: int = 1,
        before_timestamp: datetime | None = None,
        limit: int = 100,
        include_empty_intervals: bool = False,
        currency: CandleCurrency = "usd",
        expected_pair: tuple[str, str] | None = None,
        required_close: datetime | None = None,
        fresh: bool = False,
    ) -> tuple[Candle, ...]:
        self._receipt()
        self.used_currencies.append((pool, currency))
        assert (network, timeframe, aggregate, include_empty_intervals) == ("solana", "minute", 5, False)
        assert before_timestamp is not None
        assert expected_pair == (f"mint-{pool}", WSOL_MINT)
        bar = timedelta(minutes=5)
        assert required_close == before_timestamp - (before_timestamp - GRID) % bar + bar
        self.chart_requests.append((currency, before_timestamp))
        response = self.pages.get((pool, before_timestamp), self.candles.get(pool, ()))
        if fresh:
            self.fresh_chart_requests.append(pool)
            response = self.fresh_candles.get(pool, response)
        if isinstance(response, Exception):
            raise response
        response = tuple(c for c in response if c.ts <= before_timestamp)[:limit]
        if currency == "usd":
            if (usd_page := self.usd_pages.get((pool, before_timestamp))) is not None:
                if isinstance(usd_page, Exception):
                    raise usd_page
                return usd_page
            response = tuple(c for c in self.usd_only.get(pool, response) if c.ts <= before_timestamp)[:limit]
            return tuple(
                replace(
                    c, o=99, h=100, l=90, c=99, currency="usd", volume_usd=80 if c.volume_usd is None else c.volume_usd
                )
                for c in response
            )
        return response

    async def pool_trades_range(
        self, network: str, pool: str, *, start: datetime, end: datetime, **kwargs: object
    ) -> CursorPage[Trade]:
        self._receipt()
        assert (network, start) == ("solana", GRID)
        assert end < CUTOFF
        assert kwargs["required_close"] == end + timedelta(seconds=1)
        self.tape_bounds.append((start, end))
        response = self.trades.get(pool, CursorPage(()))
        if isinstance(response, Exception):
            raise response
        return response

    async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
        self._receipt()
        assert network == "solana"
        self.last_receipt_unix = self.now.timestamp()
        self.snapshot_addresses = tuple(addresses)
        return self.snapshots

    async def pool_survivor_volumes(
        self, network: str, addresses: Sequence[str]
    ) -> tuple[tuple[str, Decimal | None], ...]:
        snapshots = await self.pools_multi(network, addresses)
        return tuple(
            (snapshot.ref.address, Decimal(str(volume)) if (volume := snapshot.volume_24h) is not None else None)
            for snapshot in snapshots
        )

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        self._receipt()
        assert (network, dex_id) == ("solana", "pumpswap")
        assert age_min_hours < age_max_hours
        self.listing_requests.append(page)
        self.listing_sent_at.append(self.now)
        self.listing_ages.append((age_min_hours, age_max_hours))
        if self.listing_delays:
            self.now += self.listing_delays.popleft()
            self.last_receipt_unix = self.now.timestamp()
        self.last_received_at_unix = self.now.timestamp()
        date_age = self.listing_date_ages.popleft() if self.listing_date_ages else None
        self.last_response_date_unix = (self.now - date_age).timestamp() if date_age is not None else None
        if self.listing_origin_ages:
            self.last_receipt_unix = (self.now - self.listing_origin_ages.popleft()).timestamp()
        if self.listing_response_ages:
            self.last_response_age_seconds = self.listing_response_ages.popleft()
            if self.last_response_age_seconds is None:
                self.last_received_at_unix = None
        response = (
            self.listing_responses.popleft()
            if self.listing_responses
            else self.listing_pages.get(page, self.listed if page == 1 else ())
        )
        if isinstance(response, Exception):
            raise response
        return response

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)


def run(  # noqa: PLR0913
    source: Source,
    market: Market,
    window: CohortWindow = WINDOW,
    *,
    additional_authorities: tuple[str, ...] = (),
    check_archive_size: Callable[[int, int], None] | None = None,
    candle_concurrency: int = 1,
    progress: Callable[[int, int, int], None] | None = None,
    attempt_counter: Callable[[], int] | None = None,
) -> CohortBuild:
    return asyncio.run(
        build_cohort(
            source,
            market,
            window,
            is_canonical_pool=lambda p: (
                p.address != "impostor"
                and WSOL_MINT
                in (
                    p.base_token_address,
                    p.quote_token_address,
                )
            ),
            clock=lambda: market.now,
            sleep=market.sleep,
            additional_authorities=additional_authorities,
            check_archive_size=check_archive_size,
            candle_concurrency=candle_concurrency,
            progress=progress,
            attempt_counter=attempt_counter,
        )
    )


def test_authority_history_params_are_canonical() -> None:
    for authorities in (("former-z", "former-b", "a"), ("former-b", "former-z", "former-b")):
        result = run(Source(()), Market(), additional_authorities=authorities)
        assert result.cohort is not None
        params = result.cohort.provenance.params
        assert params["authority_history_verified"] == 0
        assert params["withdraw_authorities"] == '["a","former-b","former-z"]'


def test_native_grid_dead_tail_and_snapshots_cannot_change_eligibility() -> None:
    market = Market()
    market.candles = {"dead": (candle(0), candle(10, opening=2, close=3), candle(25)), "young": (candle(5),)}
    market.snapshots = (
        PoolSnapshot(ref("dead"), reserve_usd=0.50, volume_24h=1_000),
        PoolSnapshot(ref("young"), reserve_usd=9e18, volume_24h=0),
        PoolSnapshot(ref("cg-only"), volume_24h=1_000),
    )
    market.listed = (
        ref("dead"),
        ref("cg-only"),
        ref("impostor"),
        replace(ref("wrong-quote"), quote_token_address=NON_WSOL_QUOTE),
    )
    source = Source(("young", "dead"))
    source.creation_times["cg-only"] = START - timedelta(seconds=1)
    result = run(source, market)
    cohort = result.cohort
    assert cohort is not None
    assert cohort.t0_unix == int(GRID.timestamp())
    assert cohort.t_end_unix == int(CUTOFF.timestamp())
    assert cohort.pool_ids == ("dead", "young")
    assert cohort.g0.tolist() == [0, 1]
    assert cohort.n_bars.tolist() == [5, 4]
    assert cohort.tradeable[0].tolist() == [True, False, True, False, False]
    assert cohort.open[0].tolist() == [1, 2, 2, 3, 3]
    assert cohort.volume_usd[0].tolist() == [80, 0, 80, 0, 0]
    assert cohort.alive_now.tolist() == [True, False]
    assert cohort.mayhem.tolist() == [True, True]
    assert cohort.open_q0_lamports.tolist() == [123, 123]
    assert cohort.open_b0_raw.tolist() == [456, 456]
    assert cohort.base_decimals.tolist() == [7, 7]
    assert cohort.provenance.candle_provider == "coingecko"
    endpoints = [
        "/onchain/networks/solana/pools/multi/{addresses}",
        "/onchain/networks/solana/pools/{pool}/ohlcv/minute",
        "/onchain/networks/solana/pools/{pool}/trades/range",
        "/onchain/pools/megafilter",
    ]
    assert cohort.provenance.params == {
        "migration_start_unix": START.timestamp(),
        "migration_end_unix": END.timestamp(),
        "cutoff_unix": int(CUTOFF.timestamp()),
        "survivor_volume_24h_usd": 1_000,
        "trade_range_checked": 1,
        "withdraw_authorities": '["a"]',
        "authority_history_verified": 0,
        "coingecko_endpoints": json.dumps(endpoints, separators=(",", ":")),
        "coingecko_dispatched_endpoints": json.dumps(endpoints, separators=(",", ":")),
    }
    assert cohort.provenance.acquired_at_unix == (NOW - timedelta(seconds=29)).timestamp()
    assert market.snapshot_addresses == ("dead", "young")
    assert result.report.listing.resolved_outside_window == ("cg-only",)
    assert result.report.listing.chain_only == ("young",)
    assert result.report.api_calls == market.attempts
    expected_calls = (1, len(market.chart_requests), len(market.tape_bounds), len(market.listing_requests))
    assert result.report.coingecko_endpoint_calls == tuple(zip(endpoints, expected_calls, strict=True))
    assert result.report.scan.rpc_calls == len(cohort.pool_ids) + 2
    assert result.report.rpc_calls == result.report.scan.rpc_calls + 1


def test_empty_trade_confirmation_is_distinct_from_failed_or_limited_coverage() -> None:
    market = Market()
    market.candles = {
        "failed": UpstreamError("fake"),
        "budget": CallBudgetExceeded("fake"),
        "usd": (replace(candle(0), currency="usd"),),
        "traded": (candle(5),),
    }
    market.trades = {"limited": CursorPage((), cursor_known=False), "failed-tape": UpstreamError("fake")}
    result = run(Source(("no-trade", "failed", "limited", "usd", "traded", "failed-tape", "budget")), market)
    assert result.report.no_trade_pool_ids == ("no-trade",)
    assert result.report.candle_pool_ids == ("traded",)
    assert {gap.pool_id: gap.reason for gap in result.report.candle_gaps} == {
        "failed": "upstream_error",
        "budget": "call_budget_exhausted",
        "limited": "incomplete_trade_coverage",
        "usd": "non_native_prices",
        "failed-tape": "upstream_error",
    }
    assert result.cohort is None


def test_no_trade_ids_are_preserved_in_an_empty_cohort() -> None:
    result = run(Source(("no-trade",)), Market())
    assert result.cohort is not None
    assert result.cohort.pool_ids == ()
    assert result.cohort.provenance.no_trade_pool_ids == ("no-trade",)
    assert result.cohort.provenance.params["trade_range_checked"] == 1
    assert result.cohort.t_end_unix == int(CUTOFF.timestamp())


@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("census_size", [100, 99])
def test_double_404_excludes_an_unindexed_migration_with_a_one_percent_limit(forward: bool, census_size: int) -> None:
    market = Market()
    unindexed = "unindexed"
    indexed = tuple(f"pool-{i:03d}" for i in range(census_size - 1))
    market.candles = {address: (candle(0), candle(25)) for address in indexed}
    market.candles[unindexed] = UpstreamNotFound("chart")
    market.pool_responses[unindexed] = UpstreamNotFound("pool")
    market.listed = tuple(map(ref, indexed))
    window = CohortWindow(START - timedelta(seconds=1), CUTOFF, CUTOFF, forward=True) if forward else WINDOW

    built = run(Source((unindexed, *indexed)), market, window)

    assert market.pool_requests == [unindexed]
    assert built.report.coingecko_unindexed_pool_ids == (unindexed,)
    assert built.report.candle_pool_ids == indexed
    assert built.report.no_trade_pool_ids == built.report.candle_gaps == ()
    assert built.report.listing.chain_only == built.report.listing.unverified == ()
    assert ("/onchain/networks/solana/pools/{pool}", 1) in built.report.coingecko_endpoint_calls
    minimum_census = 100
    if census_size == minimum_census:
        assert built.report.complete
        assert built.report.exclusion_gap is None
        assert built.cohort is not None
        assert built.cohort.pool_ids == indexed
        assert built.cohort.provenance.coingecko_unindexed_pool_ids == (unindexed,)
        assert built.cohort.provenance.coingecko_unindexed_pool_count == 1
    else:
        assert not built.report.complete
        assert built.report.exclusion_gap == "too_many_unindexed"
        assert built.cohort is None


@pytest.mark.parametrize("oldest", ["chart", "pool", "pre_cutoff_chart", "pre_cutoff_pool"])
def test_exclusion_requires_post_cutoff_evidence_and_records_its_oldest_origin(oldest: str) -> None:
    pre_cutoff = oldest.startswith("pre_cutoff")

    class NegativeReceipts(Market):
        def _receipt(self) -> None:
            super()._receipt()
            if self.reads in (1, 2):
                endpoint = "chart" if self.reads == 1 else "pool"
                if oldest == f"pre_cutoff_{endpoint}":
                    date = CUTOFF - timedelta(seconds=1)
                else:
                    date = NOW - timedelta(seconds=90 if oldest == endpoint else 60)
                self.last_response_date_unix = self.last_receipt_unix = date.timestamp()

    market = NegativeReceipts()
    indexed = tuple(f"indexed-{i:02d}" for i in range(99))
    market.candles = {address: (candle(0),) for address in indexed}
    market.candles["excluded"] = UpstreamNotFound("chart")
    market.pool_responses["excluded"] = UpstreamNotFound("pool")
    if pre_cutoff:
        market.data_budget = 1

    built = run(Source(("excluded", *indexed)), market)

    if pre_cutoff:
        assert not built.report.complete
        assert built.report.coingecko_unindexed_pool_ids == ()
        assert market.pool_requests == (["excluded"] if oldest == "pre_cutoff_pool" else [])
    else:
        assert built.cohort is not None
        assert built.cohort.provenance.acquired_at_unix == (NOW - timedelta(seconds=90)).timestamp()
        encoded = built.cohort.provenance.params["coingecko_endpoints"]
        assert isinstance(encoded, str)
        endpoints = json.loads(encoded)
        assert "/onchain/networks/solana/pools/{pool}" in endpoints
        assert "/onchain/networks/solana/pools/{pool}/ohlcv/minute" in endpoints


@pytest.mark.parametrize(
    ("chart", "pool", "reason", "lookups"),
    [
        # A pool CoinGecko confirmed to know is not looked up again in the retry pass.
        (UpstreamNotFound("chart"), PoolSnapshot(ref("pool")), "upstream_error", 1),
        # A failed lookup proves nothing, so the retry pass looks the pool up again.
        (UpstreamNotFound("chart"), UpstreamError("GET pool (503)"), "upstream_error", 2),
        (UpstreamNotFound("chart"), UpstreamError("transport error"), "upstream_error", 2),
        (UpstreamNotFound("chart"), CallBudgetExceeded("pool"), "call_budget_exhausted", 1),
        (UpstreamError("GET chart (503)"), UpstreamNotFound("pool"), "upstream_error", 0),
    ],
)
def test_unconfirmed_404_and_other_candle_failures_block_coverage(
    chart: Exception, pool: PoolSnapshot | Exception, reason: str, lookups: int
) -> None:
    market = Market()
    market.candles["pool"] = chart
    market.pool_responses["pool"] = pool

    built = run(Source(("pool",)), market)

    assert built.cohort is None
    assert built.report.coingecko_unindexed_pool_ids == ()
    assert built.report.candle_gaps == (cohort_use_case.PoolGap("pool", reason),)
    assert market.pool_requests == ["pool"] * lookups
    assert built.report.listing.chain_only == ("pool",)


def test_a_failed_pool_lookup_is_retried_before_the_migration_is_classified() -> None:
    class FlakyLookup(Market):
        async def fresh_pool(self, network: str, address: str) -> PoolSnapshot:
            self.pool_responses[address] = (
                UpstreamError("transport error") if not self.pool_requests else UpstreamNotFound("pool")
            )
            return await super().fresh_pool(network, address)

    market = FlakyLookup()
    market.candles = {"unindexed": UpstreamNotFound("chart"), "indexed": (candle(0),)}

    built = run(Source(("unindexed", "indexed")), market)

    assert market.pool_requests == ["unindexed", "unindexed"]
    assert built.report.candle_gaps == ()
    assert built.report.coingecko_unindexed_pool_ids == ("unindexed",)
    assert (built.report.candle_retried, built.report.candle_recovered) == (1, 1)


def test_successful_pool_lookup_is_only_dispatched_provenance() -> None:
    market = Market()
    market.candles["pool"] = UpstreamNotFound("chart")
    market.pool_responses["pool"] = PoolSnapshot(ref("pool"))
    market.fresh_candles["pool"] = (candle(0),)
    window = CohortWindow(START - timedelta(seconds=1), END, END, forward=True)

    built = run(Source(("pool",)), market, window)

    assert built.cohort is not None
    assert built.report.coingecko_unindexed_pool_ids == ()
    endpoint = "/onchain/networks/solana/pools/{pool}"
    params = built.cohort.provenance.params
    assert endpoint in json.loads(str(params["coingecko_dispatched_endpoints"]))
    assert endpoint not in json.loads(str(params["coingecko_endpoints"]))


@pytest.mark.parametrize("after", ["older_page", "other_currency", "retry", "empty_page"])
def test_chart_404_after_a_successful_page_blocks_exclusion(after: str) -> None:
    market = Market()
    pool = "pool"
    indexed = tuple(f"indexed-{i:02d}" for i in range(99))
    market.candles = {address: (candle(0),) for address in indexed}
    market.pool_responses[pool] = UpstreamNotFound("pool")
    not_found = UpstreamNotFound("chart")
    if after in {"older_page", "retry"}:
        market.candles[pool] = (candle(5),)
        market.pages[pool, candle(5).ts] = not_found if after == "older_page" else UpstreamError("503")
        market.fresh_candles[pool] = not_found
    else:
        market.candles[pool] = () if after == "empty_page" else (candle(0),)
        market.usd_pages[pool, CUTOFF - timedelta(seconds=1)] = not_found

    built = run(Source((pool, *indexed)), market)

    assert built.cohort is None
    assert built.report.candle_gaps == (cohort_use_case.PoolGap(pool, "chart_not_found_after_data"),)
    assert built.report.coingecko_unindexed_pool_ids == ()
    assert market.pool_requests == []


def test_chart_404_after_data_recovers_with_complete_fresh_snapshot() -> None:
    market = Market()
    market.candles["pool"] = (candle(5),)
    market.pages["pool", candle(5).ts] = UpstreamNotFound("older chart page")
    market.fresh_candles["pool"] = (candle(5, opening=2), candle(0))
    window = CohortWindow(START - timedelta(seconds=1), END, END, forward=True)

    built = run(Source(("pool",)), market, window)

    assert built.cohort is not None
    assert built.cohort.pool_ids == ("pool",)
    assert (built.report.candle_retried, built.report.candle_recovered) == (1, 1)
    assert built.report.coingecko_unindexed_pool_ids == ()
    assert market.pool_requests == []


@pytest.mark.parametrize(
    ("retry_bars", "recovered"),
    [((), False), ((5,), False), ((0, 5), False), ((0, 5, 10), True)],
)
def test_candle_retry_preserves_observed_bars(retry_bars: tuple[int, ...], recovered: bool) -> None:
    market = Market()
    market.candles["pool"] = (candle(10), candle(5))
    market.pages["pool", candle(5).ts] = UpstreamError("503")
    market.fresh_candles["pool"] = tuple(candle(minute, opening=2 if minute else 1) for minute in retry_bars)

    built = run(Source(("pool",)), market)

    assert built.report.no_trade_pool_ids == ()
    assert built.report.coingecko_unindexed_pool_ids == ()
    assert built.report.candle_retried == 1
    assert built.report.candle_recovered == int(recovered)
    assert (built.cohort is not None) == recovered
    assert built.report.candle_gaps == (() if recovered else (cohort_use_case.PoolGap("pool", "retry_lost_bars"),))


@pytest.mark.parametrize(("retry_bars", "recovered"), [((), False), ((0,), False), ((0, 5, 10), True)])
@pytest.mark.parametrize(
    "first_bars", [(10, 5, 5, 0), (10, 5, 3, 0), (10, 5, 5, 3, 0)], ids=["duplicate", "off-grid", "both"]
)
def test_invalid_candle_page_preserves_observed_bars(
    first_bars: tuple[int, ...], retry_bars: tuple[int, ...], recovered: bool
) -> None:
    market = Market()
    market.candles["pool"] = tuple(candle(minute) for minute in first_bars)
    market.fresh_candles["pool"] = tuple(candle(minute, opening=2 if minute else 1) for minute in retry_bars)

    built = run(Source(("pool",)), market)

    assert (built.cohort is not None) == recovered
    assert built.report.candle_gaps == (() if recovered else (cohort_use_case.PoolGap("pool", "retry_lost_bars"),))
    assert built.report.no_trade_pool_ids == built.report.coingecko_unindexed_pool_ids == ()
    assert (built.report.candle_retried, built.report.candle_recovered) == (1, int(recovered))


def test_candle_retry_accepts_updated_closed_bar_values() -> None:
    market = Market()
    market.candles["pool"] = (candle(10, close=3),)
    market.pages["pool", candle(10).ts] = UpstreamError("503")
    market.fresh_candles["pool"] = (candle(10, close=1), candle(0, close=1))

    built = run(Source(("pool",)), market)

    assert built.cohort is not None
    assert built.cohort.close[0, 2] == 1
    assert (built.report.candle_retried, built.report.candle_recovered) == (1, 1)


def test_candle_retry_reports_its_terminal_reason() -> None:
    market = Market()
    market.candles["pool"] = UpstreamError("503")
    market.fresh_candles["pool"] = CallBudgetExceeded("chart")

    report = run(Source(("pool",)), market).report

    assert report.candle_gaps == (cohort_use_case.PoolGap("pool", "call_budget_exhausted"),)
    assert (report.candle_retried, report.candle_recovered) == (1, 0)


@pytest.mark.parametrize("listed_at_registration", [False, True])
def test_canonical_listing_blocks_double_404_exclusion(listed_at_registration: bool) -> None:
    market = Market()
    indexed = tuple(f"indexed-{i:02d}" for i in range(99))
    market.candles = {pool: (candle(0),) for pool in indexed}
    market.candles["excluded"] = UpstreamNotFound("chart")
    market.pool_responses["excluded"] = UpstreamNotFound("pool")
    registered = START - timedelta(seconds=1)
    market.listed = (replace(ref("excluded"), created_at=registered if listed_at_registration else START),)
    window = CohortWindow(registered, CUTOFF, CUTOFF, forward=True)

    built = run(Source((*indexed, "excluded")), market, window)

    assert built.report.listing.canonical_count == int(not listed_at_registration)
    assert built.report.coingecko_unindexed_pool_ids == ("excluded",)
    assert built.report.candle_gaps == (cohort_use_case.PoolGap("excluded", "listed_but_unindexed"),)
    assert not built.report.complete
    assert built.cohort is None


def test_unindexed_migration_is_omitted_from_unverified_listing_discrepancies() -> None:
    market = Market()
    market.candles = {"unindexed": UpstreamNotFound("chart"), "indexed": (candle(0),)}
    market.pool_responses["unindexed"] = UpstreamNotFound("pool")
    market.listing_pages[1] = UpstreamError("listing failed")

    listing = run(Source(("unindexed", "indexed")), market).report.listing

    assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): upstream_error",)
    assert listing.unverified == ("indexed",)


def test_candle_retry_pass_recovers_transient_and_invalid_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    market = Market()
    malformed = (candle(0), replace(candle(0), ts=GRID + timedelta(seconds=1)), candle(25))
    market.candles = {
        "malformed": malformed,
        "transient": UpstreamError("transport"),
        "terminal": PlanUnavailable("plan"),
    }
    market.fresh_candles = {address: (candle(0), candle(25)) for address in market.candles}
    attempted: list[tuple[int, int, int]] = []
    monkeypatch.setattr(cohort_use_case, "_CANDLE_PROGRESS_INTERVAL", 1)

    def progress(done: int, total: int, calls: int) -> None:
        assert not market.fresh_chart_requests
        attempted.append((done, total, calls))

    report = run(Source(tuple(market.candles)), market, progress=progress).report

    assert attempted == [(1, 3, 1), (2, 3, 2), (3, 3, 3)]
    assert market.fresh_chart_requests == ["malformed", "malformed", "transient", "transient"]
    assert report.candle_pool_ids == ("malformed", "transient")
    assert report.candle_gaps == (cohort_use_case.PoolGap("terminal", "plan_unavailable"),)
    assert (report.candle_retried, report.candle_recovered) == (2, 2)


@pytest.mark.parametrize("eligible", [True, False], ids=["eligible", "ineligible"])
def test_candle_retry_pass_waits_once_before_eligible_gaps(monkeypatch: pytest.MonkeyPatch, eligible: bool) -> None:
    market = Market()
    error = UpstreamError("transient") if eligible else PlanUnavailable("terminal")
    market.candles = {"first": error, "second": error}
    market.fresh_candles = {address: (candle(0),) for address in market.candles}
    record_sleep = market.sleep

    async def sleep(seconds: float) -> None:
        assert market.fresh_chart_requests == []
        await record_sleep(seconds)

    monkeypatch.setattr(market, "sleep", sleep)

    report = run(Source(tuple(market.candles)), market).report

    expected_retries = len(market.candles) if eligible else 0
    assert (report.candle_retried, report.candle_recovered) == (expected_retries, expected_retries)
    assert market.sleeps == ([60.0] if eligible else [])


def test_candle_retry_pass_stops_at_budget() -> None:
    market = Market()
    market.data_budget = 2
    market.candles = dict.fromkeys(("first", "second"), UpstreamError("transport"))

    report = run(Source(tuple(market.candles)), market).report

    assert not market.fresh_chart_requests
    assert market.sleeps == []
    assert report.candle_gaps == (
        cohort_use_case.PoolGap("first", "upstream_error"),
        cohort_use_case.PoolGap("second", "upstream_error"),
    )
    assert (report.candle_retried, report.candle_recovered) == (0, 0)


def test_future_cutoff_is_rejected_without_fetching() -> None:
    with pytest.raises(ValueError, match="closed"):
        CohortWindow(START, END, NOW + timedelta(minutes=5)).validate(NOW)


def test_chart_span_limit_is_inclusive_and_checked_before_fetching() -> None:
    start = CUTOFF - timedelta(days=150)
    CohortWindow(start, END, CUTOFF).validate(NOW)
    source, market = Source(()), Market()
    with pytest.raises(ValueError, match="150 days"):
        run(source, market, CohortWindow(start - timedelta(microseconds=1), END, CUTOFF))
    assert source.rpc_calls == market.attempts == 0


@pytest.mark.parametrize("limit", [2, 3])
def test_full_or_short_candle_page_overlaps_and_uses_older_open(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(cohort_use_case, "_OHLCV_PAGE_LIMIT", limit)
    market = Market()
    before = CUTOFF - timedelta(seconds=1)
    boundary = candle(10)
    market.pages["paged", before] = (candle(15, opening=2), boundary)
    market.candles["paged"] = (replace(boundary, o=2), candle(0))
    result = run(Source(("paged",)), market)
    cohort = result.cohort
    assert cohort is not None
    assert cohort.tradeable[0].tolist() == [True, False, True, True, False]
    assert cohort.open[0].tolist() == [1, 2, 2, 2, 2]
    assert cohort.alive_now.tolist() == [False]
    assert result.report.snapshot_missing_pool_ids == ("paged",)
    assert market.chart_requests == [("token", before), ("token", boundary.ts), ("usd", before), ("usd", boundary.ts)]


def test_dense_candle_history_needs_a_third_page_with_inclusive_overlap() -> None:
    market = Market()
    total = 2000
    market.candles["paged"] = tuple(candle(i * 5, opening=2) for i in reversed(range(total)))
    cutoff = GRID + timedelta(minutes=total * 5)
    market.now = cutoff + timedelta(seconds=30)
    market.origin = cutoff

    result = run(Source(("paged",)), market, CohortWindow(START, END, cutoff))

    assert result.cohort is not None
    assert result.cohort.tradeable.sum() == total
    before = cutoff - timedelta(seconds=1)
    first_boundary = GRID + timedelta(minutes=1000 * 5)
    second_boundary = GRID + timedelta(minutes=5)
    assert market.chart_requests == [
        ("token", before),
        ("token", first_boundary),
        ("token", second_boundary),
        ("usd", before),
        ("usd", first_boundary),
        ("usd", second_boundary),
    ]


@pytest.mark.parametrize("older_low", [1.2, 1.1], ids=["widened_to_open", "low_not_widened_to_open"])
def test_candle_overlap_requires_low_widened_to_the_preceding_close(older_low: float) -> None:
    # Observed live: the older copy opens at the preceding close below the bar's trades and lowers its low to it.
    market = Market()
    market.pages["paged", CUTOFF - timedelta(seconds=1)] = (
        candle(15, opening=2),
        replace(candle(10, opening=2), l=1.5),
    )
    predecessor_close = 1.2
    market.candles["paged"] = (
        replace(candle(10, opening=predecessor_close), l=older_low),
        candle(5, opening=1, close=predecessor_close),
        candle(0, close=1),
    )

    result = run(Source(("paged",)), market)

    if older_low == predecessor_close:
        assert result.cohort is not None
        assert result.report.candle_gaps == ()
        assert result.cohort.open[0].tolist()[2] == pytest.approx(predecessor_close)
    else:
        assert result.cohort is None
        assert result.report.candle_gaps == (cohort_use_case.PoolGap("paged", "inconsistent_chart_pages"),)


@pytest.mark.parametrize("prelaunch", [(), (replace(candle(-5, close=9), h=9),)], ids=["boundary_only", "prelaunch"])
def test_candle_overlap_with_no_in_scope_predecessor_requires_identical_prices(prelaunch: tuple[Candle, ...]) -> None:
    market = Market()
    boundary = candle(10)
    market.pages["paged", CUTOFF - timedelta(seconds=1)] = (candle(15, opening=2), boundary)
    market.candles["paged"] = (replace(boundary, o=9, h=9), *prelaunch)

    result = run(Source(("paged",)), market)

    assert result.cohort is None
    assert result.report.candle_gaps == (cohort_use_case.PoolGap("paged", "inconsistent_chart_pages"),)


@pytest.mark.parametrize("currency", ["token", "usd"])
def test_candle_overlap_requires_predecessor_close(currency: CandleCurrency) -> None:
    market = Market()
    before = CUTOFF - timedelta(seconds=1)
    boundary = candle(10)
    market.pages["paged", before] = (candle(15, opening=2), boundary)
    older_boundary = replace(boundary, o=9, h=9) if currency == "token" else replace(boundary, o=2)
    market.candles["paged"] = (older_boundary, candle(0))
    usd_boundary = replace(boundary, o=95, h=100, l=90, c=99, currency="usd", volume_usd=80)
    market.usd_pages["paged", before] = (replace(usd_boundary, ts=candle(15).ts, o=99), usd_boundary)
    market.usd_pages["paged", boundary.ts] = (
        replace(usd_boundary, o=900, h=900),
        replace(usd_boundary, ts=GRID),
    )

    result = run(Source(("paged",)), market)

    assert result.cohort is None
    assert result.report.candle_gaps == (cohort_use_case.PoolGap("paged", "inconsistent_chart_pages"),)


@pytest.mark.parametrize(
    "older_page",
    [
        (replace(candle(10, opening=2), h=4), candle(0)),
        (replace(candle(10, opening=2), l=0.25), candle(0)),
        (replace(candle(10, opening=2), c=2.5), candle(0)),
        (replace(candle(10, opening=2), volume_usd=81), candle(0)),
        (candle(0),),
        (),
    ],
    ids=["high", "low", "close", "usd_volume", "missing_overlap", "empty_page"],
)
def test_inconsistent_candle_overlap_is_a_gap(older_page: tuple[Candle, ...]) -> None:
    market = Market()
    market.pages["paged", CUTOFF - timedelta(seconds=1)] = (candle(15, opening=2), candle(10, opening=2))
    market.candles["paged"] = older_page

    result = run(Source(("paged",)), market)

    assert result.cohort is None
    assert result.report.candle_gaps == (cohort_use_case.PoolGap("paged", "inconsistent_chart_pages"),)


@pytest.mark.parametrize("trade_evidence", ["trade", "unknown", "empty"])
def test_late_chart_requires_terminal_empty_launch_tape(trade_evidence: str) -> None:
    market = Market()
    market.candles = {"late": (candle(10),)}
    if trade_evidence == "trade":
        market.trades["late"] = CursorPage((Trade(1, START, "sig", "wallet", "buy", 1.0),))
    elif trade_evidence == "unknown":
        market.trades["late"] = CursorPage((), next_cursor="next")
    result = run(Source(("late",)), market)
    if trade_evidence == "empty":
        assert result.cohort is not None
        assert result.cohort.g0.tolist() == [2]
        assert result.cohort.provenance.params["trade_range_checked"] == 1
    else:
        assert result.cohort is None
        assert result.report.candle_gaps[0].reason == (
            "trades_without_candles" if trade_evidence == "trade" else "incomplete_trade_coverage"
        )
    assert market.tape_bounds == [(GRID, GRID + timedelta(minutes=10, seconds=-1))]
    before = CUTOFF - timedelta(seconds=1)
    boundary = GRID + timedelta(minutes=10)
    assert market.chart_requests == [("token", before), ("token", boundary), ("usd", before), ("usd", boundary)]


@pytest.mark.parametrize("empty_currency", ["token", "usd"])
def test_either_empty_chart_with_other_candles_is_a_gap(empty_currency: str) -> None:
    market = Market()
    market.candles["one"] = () if empty_currency == "token" else (candle(0),)
    market.usd_only["one"] = (candle(0),) if empty_currency == "token" else ()
    result = run(Source(("one",)), market)
    assert result.cohort is None
    assert result.report.candle_gaps[0].reason == "usd_volume_coverage"
    assert result.report.no_trade_pool_ids == ()
    assert market.tape_bounds == []


@pytest.mark.parametrize("creation", [START - timedelta(seconds=1), START, None])
def test_listing_discrepancy_requires_finalized_creation_evidence(creation: datetime | None) -> None:
    source, market = Source(()), Market()
    market.listed = (ref("unmatched"),)
    if creation is not None:
        source.creation_times["unmatched"] = creation
    result = run(source, market)
    if creation is not None and creation < START:
        assert result.cohort is not None
        assert result.report.listing.resolved_outside_window == ("unmatched",)
    else:
        assert result.cohort is None
        assert result.report.chain_gaps[0].pool_id == "unmatched"


def test_reversed_wsol_listing_still_requires_finalized_creation_evidence() -> None:
    source, market = Source(()), Market()
    listed = ref("reversed")
    market.listed = (
        replace(listed, base_token_address=listed.quote_token_address, quote_token_address=listed.base_token_address),
    )
    source.creation_times["reversed"] = START
    result = run(source, market)
    assert result.report.listing.coingecko_only == ("reversed",)
    assert result.report.listing.rejected_noncanonical_count == 0
    assert result.report.chain_gaps == (cohort_use_case.PoolGap("reversed", "migration_missing_from_scan"),)
    assert result.cohort is None


def test_replay_printable_census_cannot_publish_after_a_live_discrepancy() -> None:
    source, market = Source(("chain",)), Market()
    market.candles["chain"] = (candle(0),)
    market.listed = (ref("chain"), ref("extra"))
    source.creation_times["extra"] = START
    live = run(source, market)
    assert live.report.listing.coingecko_only == ("extra",)
    assert live.cohort is None

    market.attempt_cost = 0
    market.listing_pages[1] = FreshResponseUnavailableError("fresh response unavailable in replay")
    replay = run(source, market)
    assert replay.report.candle_pool_ids == ("chain",)
    assert replay.report.listing.gaps
    assert replay.report.api_calls == 0
    assert not replay.report.complete
    assert replay.cohort is None


def test_scanner_time_conflict_blocks_publication() -> None:
    source, market = Source(("chain",)), Market()
    source.index_time = START + timedelta(seconds=1)
    result = run(source, market)
    assert result.report.scan.conflicting_block_times == 1
    assert not result.report.complete
    assert result.cohort is None


@pytest.mark.parametrize(
    ("volumes", "expected"),
    [
        pytest.param((1_000.0,), True, id="at-threshold"),
        pytest.param((999.99,), False, id="below-threshold"),
        pytest.param((), None, id="missing-row"),
        pytest.param((None,), None, id="missing-volume"),
        pytest.param((float("nan"),), None, id="nan"),
        pytest.param((float("inf"),), None, id="infinite"),
        pytest.param((-1.0,), None, id="negative"),
        pytest.param((1_000.0, 1_000.0), True, id="identical-duplicates"),
        pytest.param((1_000.0, 1_100.0, 1_000.0), None, id="conflicting-duplicates"),
        pytest.param((None, 1_000.0), None, id="missing-and-valid-duplicates"),
    ],
)
def test_survivor_snapshot_uses_only_an_unambiguous_volume(
    volumes: tuple[float | None, ...], expected: bool | None
) -> None:
    market = Market()
    market.candles["pool"] = (candle(0),)
    market.snapshots = tuple(PoolSnapshot(ref("pool"), reserve_usd=10_000, volume_24h=volume) for volume in volumes)

    result = run(Source(("pool",)), market)

    assert result.cohort is not None
    assert result.cohort.alive_now.tolist() == [expected is True]
    missing = ("pool",) if expected is None else ()
    assert result.report.snapshot_missing_pool_ids == missing
    assert result.cohort.provenance.snapshot_missing_pool_ids == missing


@pytest.mark.parametrize("stale", [False, True])
def test_snapshot_origin_has_fifteen_minutes_of_freshness(stale: bool) -> None:
    snapshot_origin = NOW - timedelta(minutes=15, seconds=int(stale))

    class SnapshotMarket(Market):
        async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
            snapshots = await super().pools_multi(network, addresses)
            self.last_receipt_unix = snapshot_origin.timestamp()
            return snapshots

    market = SnapshotMarket()
    market.candles["pool"] = (candle(0),)
    market.snapshots = (PoolSnapshot(ref("pool"), volume_24h=1_000),)
    result = run(Source(("pool",)), market)
    assert result.cohort is not None
    assert result.cohort.alive_now.tolist() == [not stale]
    assert result.report.snapshot_missing_pool_ids == (("pool",) if stale else ())
    origin = NOW - timedelta(seconds=29) if stale else snapshot_origin
    assert result.cohort.provenance.acquired_at_unix == origin.timestamp()


def test_oldest_listing_origin_sets_archive_acquisition_time() -> None:
    market = Market()
    market.candles["pool"] = (candle(0),)
    market.listing_origin_ages.append(timedelta(seconds=60))
    market.snapshots = (PoolSnapshot(ref("pool"), volume_24h=1_500),)

    result = run(Source(("pool",)), market)

    assert result.cohort is not None
    oldest = (NOW - timedelta(seconds=60)).timestamp()
    assert result.report.acquired_at_unix == result.cohort.provenance.acquired_at_unix == oldest


@pytest.mark.parametrize("dispatched", [False, True])
def test_failed_snapshot_is_never_used_as_endpoint_evidence(dispatched: bool) -> None:
    class SnapshotFailure(Market):
        async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
            if dispatched:
                self.attempts += 1
                raise UpstreamError("fake snapshot failure")
            raise CallBudgetExceeded("fake pre-dispatch failure")

    market = SnapshotFailure()
    market.candles["pool"] = (candle(0),)
    result = run(Source(("pool",)), market)

    assert result.cohort is not None
    assert result.report.snapshot_missing_pool_ids == ("pool",)
    params = result.cohort.provenance.params
    snapshot = "/onchain/networks/solana/pools/multi/{addresses}"
    assert snapshot not in json.loads(str(params["coingecko_endpoints"]))
    assert (snapshot in json.loads(str(params["coingecko_dispatched_endpoints"]))) == dispatched


def test_listing_retries_do_not_age_survivor_snapshots() -> None:
    market = Market()
    market.candles["pool"] = (candle(0),)
    market.snapshots = (PoolSnapshot(ref("pool"), volume_24h=1_000),)
    slices = 15
    end = START + timedelta(hours=slices)
    window = CohortWindow(START, end, GRID + timedelta(hours=slices, minutes=5))
    for hour in range(slices):
        duplicate = replace(ref("impostor"), created_at=START + timedelta(hours=hour))
        market.listing_responses.extend([(duplicate, duplicate), ()])
    market.listing_origin_ages.extend([timedelta()] * (2 * slices))

    result = run(Source(("pool",)), market, window)

    assert result.report.listing.slice_retries == slices
    expected_wait = 975
    assert sum(market.sleeps) == expected_wait
    assert result.cohort is not None
    assert result.cohort.alive_now.tolist() == [True]
    assert result.report.snapshot_missing_pool_ids == ()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (CallBudgetExceeded("fake"), "call_budget_exhausted"),
        (FreshResponseUnavailableError("fake"), "fresh_listing_unavailable_in_replay"),
        (PlanUnavailable("fake"), "plan_unavailable"),
        (RateLimited("fake"), "rate_limited"),
    ],
)
def test_terminal_listing_error_covers_all_remaining_slices(error: Exception, reason: str) -> None:
    market = Market()
    market.listing_pages[1] = error
    end = START + timedelta(hours=3)
    window = CohortWindow(START, end, end.replace(second=0) + timedelta(minutes=5))
    result = run(Source(()), market, window)
    assert result.report.listing.gaps == (f"[{START.isoformat()}, {end.isoformat()}): {reason}",)
    assert market.listing_requests == [1]
    assert result.report.listing.slice_retries == 0
    assert market.sleeps == []


def test_listing_retries_transient_upstream_errors_without_widening() -> None:
    market = Market()
    market.listing_responses.extend([UpstreamError("503"), UpstreamError("503"), (ref("recovered"),), ()])

    listing = run(Source(()), market).report.listing

    assert listing.gaps == ()
    assert listing.coingecko_only == ("recovered",)
    expected_sleeps = [30.0, 60.0]
    assert listing.slice_retries == len(expected_sleeps)
    assert market.sleeps == expected_sleeps
    assert market.listing_requests == [1, 1, 1, 2]
    assert {age_min for age_min, _ in market.listing_ages} == {24}


def test_listing_exhausts_upstream_retries_and_lists_the_next_slice() -> None:
    market = Market()
    next_start = START + timedelta(hours=1)
    end = next_start + timedelta(hours=1)
    window = CohortWindow(START, end, GRID + timedelta(hours=2, minutes=5))
    later = replace(ref("later"), created_at=next_start)
    older = replace(ref("older"), created_at=START - timedelta(seconds=1))
    market.listing_responses.extend([UpstreamError("503")] * 5)
    market.listing_responses.append((later, older))
    market.listing_origin_ages.extend([timedelta()] * len(market.listing_responses))

    listing = run(Source(()), market, window).report.listing

    assert listing.gaps == (f"[{START.isoformat()}, {next_start.isoformat()}): upstream_error",)
    assert listing.coingecko_only == ("later",)
    assert market.listing_requests == [1] * 6
    expected_sleeps = [30.0, 60.0, 120.0, 240.0]
    assert market.sleeps == expected_sleeps
    assert listing.slice_retries == len(expected_sleeps)


def test_run_attempts_are_excluded_from_identical_fingerprints() -> None:
    market = Market()
    market.attempt_cost = 2
    market.candles["pool"] = (candle(0),)
    first = run(Source(("pool",)), market)
    market.attempt_cost = 1
    market.reads = 0
    source = Source(("pool",))
    source.attempt_cost = 0
    second = run(source, market)
    assert first.report.api_calls > second.report.api_calls > 0
    assert first.report.rpc_calls > second.report.rpc_calls == 0
    assert first.cohort is not None
    assert second.cohort is not None
    assert first.cohort.provenance.fingerprint == second.cohort.provenance.fingerprint


def test_current_receipt_cannot_override_a_preclose_chart_origin() -> None:
    market = Market()
    market.origin = CUTOFF - timedelta(seconds=1)
    market.candles["pool"] = (candle(0), candle(20, opening=2))
    result = run(Source(("pool",)), market)
    assert result.cohort is None
    assert result.report.candle_gaps[0].reason == "candles_acquired_before_close"


def test_listing_budget_and_incomplete_chain_report_unverified() -> None:
    source, market = Source(("chain",)), Market()
    market.candles["chain"] = (candle(0),)
    market.listing_pages = {1: CallBudgetExceeded("fake")}
    listing = run(source, market).report.listing
    assert listing.gaps
    assert listing.chain_only == ()
    assert listing.unverified == ("chain",)
    source.reached_boundary = False
    market.listing_pages = {1: (ref("provider"),)}
    listing = run(source, market).report.listing
    assert listing.coingecko_only == ()
    assert listing.unverified == ("provider",)


def test_delayed_empty_listing_cannot_establish_slice_coverage() -> None:
    market = Market()
    market.candles["chain"] = (candle(0),)
    market.listing_delays.extend([timedelta(hours=2)] * 5)
    listing = run(Source(("chain",)), market).report.listing
    expected_retries = 4
    assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_age_drift",)
    assert listing.slice_retries == expected_retries
    assert market.listing_requests == [1] * 5
    assert listing.chain_only == ()
    assert listing.unverified == ("chain",)


@pytest.mark.parametrize(
    "unstable_page",
    [(ref("first"),), (replace(ref("newer"), created_at=END),)],
    ids=["page_overlap", "order_changed"],
)
def test_unstable_listing_recovers_with_fresh_pages(unstable_page: tuple[PoolRef, ...]) -> None:
    market = Market()
    market.candles.update({"first": (candle(0),), "abandoned": (candle(0),)})
    market.listing_responses.extend([(ref("first"), ref("abandoned")), unstable_page, (ref("first"),), ()])
    newest_origin = NOW - timedelta(seconds=4)
    market.listing_origin_ages.extend([timedelta(seconds=10), NOW - newest_origin, timedelta(), timedelta()])

    result = run(Source(("first", "abandoned")), market)

    assert result.cohort is not None
    assert result.report.listing.gaps == ()
    assert result.report.listing.chain_only == ()
    assert result.report.listing.slice_retries == 1
    assert market.listing_requests == [1, 2, 1, 2]
    assert len(market.sleeps) == 1
    assert market.listing_sent_at[2] == NOW + timedelta(seconds=65)


@pytest.mark.parametrize("cached_age", [3, None], ids=["shared_cache", "local_cache"])
@pytest.mark.parametrize("recovers", [False, True], ids=["persistent", "recovers"])
def test_cached_later_listing_page_can_hide_a_pool(cached_age: int | None, recovers: bool) -> None:
    market = Market()
    market.candles["hidden"] = (candle(0),)
    hidden = ref("hidden")
    older = replace(ref("outside"), created_at=START - timedelta(seconds=1))
    preceding = tuple(
        replace(ref(f"row-{i}"), quote_token_address=NON_WSOL_QUOTE, created_at=START + timedelta(seconds=i))
        for i in reversed(range(1, 20))
    )
    # A pool entering at the head shifts the old row 20 onto the new page 2.
    first_page = (replace(ref("entrant"), created_at=END), *preceding)
    stale_attempts = 1 if recovers else 5
    for _ in range(stale_attempts):
        market.listing_responses.extend([first_page, (older,)])
        # Fresh page 1 is sent at t=0 and generated at t=3. Page 2 is served at t=4 from t=1.
        # The lower-bound origins move forward from t=0 to t=1 despite the reversed snapshot times.
        market.listing_delays.extend([timedelta(seconds=3), timedelta(seconds=1)])
        market.listing_origin_ages.extend([timedelta(seconds=3)] * 2)
        market.listing_response_ages.extend([0, cached_age])
    if recovers:
        market.listing_responses.extend([first_page, (hidden, older)])
        market.listing_origin_ages.extend([timedelta()] * 2)

    result = run(Source(("hidden",)), market)

    listing = result.report.listing
    assert listing.chain_only == ()
    attempts = stale_attempts + recovers
    assert listing.slice_retries == attempts - 1
    assert market.listing_requests == [1, 2] * attempts
    assert market.sleeps == [65.0] * (attempts - 1)
    if recovers:
        assert result.cohort is not None
        assert listing.gaps == ()
        assert listing.canonical_count == 1
    else:
        assert result.cohort is None
        assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_cached_page",)
        assert listing.unverified == ("hidden",)


def test_cached_first_listing_page_is_allowed_when_later_pages_are_fresh() -> None:
    market = Market()
    market.candles["first"] = (candle(0),)
    market.listing_pages[1] = (ref("first"),)
    market.listing_response_ages.extend([3, 0])
    market.listing_origin_ages.extend([timedelta(seconds=3), timedelta()])

    result = run(Source(("first",)), market)

    assert result.cohort is not None
    assert result.report.listing.gaps == ()
    assert market.listing_requests == [1, 2]
    assert market.sleeps == []


@pytest.mark.parametrize("page_date", [1, 5], ids=["older_than_receipt", "older_than_previous_date"])
def test_listing_date_detects_stale_page_without_age(page_date: int) -> None:
    market = Market()
    market.candles["hidden"] = (candle(0),)
    older = replace(ref("outside"), created_at=START - timedelta(seconds=1))
    entrant = replace(ref("entrant"), created_at=END)
    market.listing_responses.extend([(entrant,), (older,), (entrant,), (ref("hidden"), older)])
    market.listing_delays.extend([timedelta(seconds=6), timedelta()])
    market.listing_date_ages.extend([timedelta(), timedelta(seconds=6 - page_date), timedelta(), timedelta()])
    market.listing_origin_ages.extend(
        [timedelta(seconds=6), timedelta(seconds=6 - page_date), timedelta(), timedelta()]
    )
    market.listing_response_ages.extend([0, 0, 0, 0])

    result = run(Source(("hidden",)), market)

    assert result.cohort is not None
    assert result.report.listing.slice_retries == 1
    assert result.report.listing.chain_only == ()
    assert market.listing_requests == [1, 2, 1, 2]


def test_undated_listing_page_does_not_hide_an_older_server_date() -> None:
    market = Market()
    market.candles["hidden"] = (candle(0),)
    newer = replace(ref("newer"), created_at=END + timedelta(seconds=1))
    entrant = replace(ref("entrant"), created_at=END)
    older = replace(ref("outside"), created_at=START - timedelta(seconds=1))
    market.listing_responses.extend([(newer,), (entrant,), (older,), (newer,), (ref("hidden"), older)])
    market.listing_delays.extend([timedelta(milliseconds=100)] * 3)
    # The server dates are t+2s, absent, and t+1s. Each dated response is newer than the local receipts.
    market.listing_date_ages.extend([timedelta(seconds=-1.9), None, timedelta(seconds=-0.7), None, None])
    market.listing_response_ages.extend([0, 0, 0, 0, 0])

    result = run(Source(("hidden",)), market)

    assert result.cohort is not None
    assert result.report.listing.slice_retries == 1
    assert result.report.listing.chain_only == ()
    assert market.listing_requests == [1, 2, 3, 1, 2]


def test_listing_retry_uses_the_receipt_of_the_response_generated_at_t17() -> None:
    market = Market()
    market.now = NOW + timedelta(seconds=7)
    duplicate = ref("impostor")
    market.listing_responses.extend([(duplicate, duplicate), ()])
    market.listing_delays.extend([timedelta(seconds=10), timedelta()])
    market.listing_date_ages.extend([timedelta(), timedelta()])
    market.listing_origin_ages.extend([timedelta(seconds=10), timedelta()])

    result = run(Source(()), market)

    assert result.cohort is not None
    assert result.report.listing.slice_retries == 1
    assert market.listing_sent_at == [NOW + timedelta(seconds=7), NOW + timedelta(seconds=17 + 65)]


def test_listing_retries_until_the_fifth_attempt_after_origins_go_backwards() -> None:
    market = Market()
    market.listing_pages = {1: (ref("first"),)}
    newest_origin_age = timedelta(seconds=2)
    market.listing_origin_ages.extend([newest_origin_age, timedelta(seconds=6)] * 5)

    listing = run(Source(("first",)), market).report.listing

    attempts = 5
    assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_age_drift",)
    assert listing.slice_retries == attempts - 1
    assert market.listing_requests == [1, 2] * attempts
    delay = timedelta(seconds=65)
    assert market.sleeps == [delay.total_seconds()] * (attempts - 1)
    assert market.listing_sent_at[::2] == [NOW + i * delay for i in range(attempts)]


def test_partial_listing_page_overlap_and_deduplicated_rejections() -> None:
    market = Market()
    market.candles.update({"first": (candle(0),), "missing": (candle(0),)})
    market.listing_pages = {1: (ref("first"), ref("impostor")), 2: (ref("impostor"),)}
    listing = run(Source(("first", "missing")), market).report.listing
    expected_retries = 4
    assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_page_overlap",)
    assert listing.slice_retries == expected_retries
    assert market.listing_requests == [1, 2] * 5
    assert listing.chain_only == ()
    assert listing.unverified == ("missing",)
    assert listing.rejected_noncanonical_count == 1
    assert listing.tolerated_boundary_ties == 0
    assert [age_min for age_min, _ in market.listing_ages[::2]] == [24, 23, 22, 21, 20]


def listing_rows(prefix: str, count: int, created: datetime, *, step_seconds: int = 0) -> tuple[PoolRef, ...]:
    return tuple(
        replace(ref(f"{prefix}-{i:02d}"), created_at=created + timedelta(seconds=i * step_seconds))
        for i in range(count)
    )


class OffsetMarket(Market):
    def __init__(self, rows: tuple[PoolRef, ...]) -> None:
        super().__init__()
        self.rows = rows
        self.pre_insertion: tuple[PoolRef, ...] | None = None
        self.unstable_confirmation = False
        self.passes = 0

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        await super().megafilter_pool_refs(
            network, age_min_hours=age_min_hours, age_max_hours=age_max_hours, page=page, dex_id=dex_id
        )
        self.last_receipt_unix = self.last_response_date_unix = self.now.timestamp()
        if page == 1:
            self.passes += 1
        stale_page, overlap_page = 3, 2
        rows = self.rows
        if page == stale_page and self.passes % 2 and self.pre_insertion is not None:
            rows = self.pre_insertion
        hour = timedelta(hours=1)
        filtered = (row for row in rows if age_min_hours <= (self.now - row.created_at) // hour <= age_max_hours)
        tie_order = sorted(filtered, key=lambda row: row.address, reverse=page % 2 == 0)
        ordered = sorted(tie_order, key=lambda row: row.created_at, reverse=True)
        offset = (page - 1) * 20
        chunk = tuple(ordered[offset : offset + 20])
        if self.unstable_confirmation and self.passes % 2 == 0 and page == overlap_page:
            return (chunk[0], *chunk[:-1])
        return chunk


class CachedOffsetMarket(OffsetMarket):
    def __init__(self, rows: tuple[PoolRef, ...]) -> None:
        super().__init__(rows)
        self.cache: dict[tuple[int, int, int], tuple[datetime, tuple[PoolRef, ...]]] = {}

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        self.now += timedelta(seconds=1)
        rows = await super().megafilter_pool_refs(
            network, age_min_hours=age_min_hours, age_max_hours=age_max_hours, page=page, dex_id=dex_id
        )
        key = (age_min_hours, age_max_hours, page)
        if key in self.cache:
            stored_at, stored_rows = self.cache[key]
            age = self.now - stored_at
            if age < timedelta(seconds=60):
                self.last_response_age_seconds = int(age.total_seconds())
                self.last_response_date_unix = self.last_receipt_unix = stored_at.timestamp()
                return stored_rows
        self.cache[key] = (self.now, rows)
        return rows


@pytest.mark.parametrize(
    ("side", "tie_size", "pages", "overlaps"),
    [("inside", 3, 2, 0), ("outside", 3, 2, 1), ("outside", 25, 4, 1)],
)
def test_listing_boundary_ties_use_real_offsets(side: str, tie_size: int, pages: int, overlaps: int) -> None:
    boundary = END + timedelta(minutes=3) if side == "outside" else END - timedelta(minutes=3)
    tied = listing_rows("tie", tie_size, boundary)
    younger = listing_rows("young", 18, END + timedelta(minutes=5), step_seconds=1)
    inside = listing_rows("inside", 17, START + timedelta(seconds=1), step_seconds=1)
    old = listing_rows("old", 2, START - timedelta(seconds=2), step_seconds=1)
    market = OffsetMarket((*younger, *tied, *inside, *old))
    expected = {row.address for row in inside}
    if side == "inside":
        expected.update(row.address for row in tied)
    source = Source(tuple(sorted(expected)))

    built = run(source, market)
    listing = built.report.listing

    assert listing.tolerated_boundary_ties == overlaps
    if side == "inside":
        assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_page_overlap",)
        assert market.listing_requests == [1, 2] * 5
        assert built.cohort is None
    else:
        assert built.cohort is not None
        assert listing.gaps == ()
        assert market.listing_requests == list(range(1, pages + 1)) * 2
        # Inspect the listing independently of the chain census to check the exact canonical ID set.
        check = OffsetMarket(market.rows)
        assert set(run(Source(()), check).report.listing.coingecko_only) == expected


def test_listing_confirmation_uses_fresh_urls_with_a_url_keyed_cdn() -> None:
    younger = listing_rows("young", 18, END + timedelta(minutes=5), step_seconds=1)
    tied = listing_rows("tie", 3, END + timedelta(minutes=3))
    inside = listing_rows("inside", 2, START)
    old = listing_rows("old", 1, START - timedelta(seconds=1))
    padding = listing_rows("padding", 1, NOW - timedelta(hours=27, minutes=1))
    market = CachedOffsetMarket((*younger, *tied, *inside, *old, *padding))

    listing = run(Source(()), market).report.listing

    assert listing.gaps == ()
    assert listing.slice_retries == 0
    assert listing.tolerated_boundary_ties > 0
    assert listing.coingecko_only == tuple(row.address for row in inside)
    assert market.listing_ages == [(24, 26)] * 2 + [(24, 27)] * 2
    assert market.listing_requests == [1, 2, 1, 2]
    assert market.sleeps == []


@pytest.mark.parametrize("recovers", [True, False], ids=["recovers", "persistent"])
def test_listing_confirmation_retries_cached_first_page(recovers: bool) -> None:
    market = Market()
    tie = replace(ref("tie"), created_at=END + timedelta(minutes=3))
    older = replace(ref("older"), created_at=START - timedelta(seconds=1))
    market.listing_pages = {1: (tie,), 2: (tie, ref("inside"), older)}
    cached_attempts = 1 if recovers else 5
    market.listing_response_ages.extend([0, 0, 4] * cached_attempts)

    listing = run(Source(()), market).report.listing

    if recovers:
        assert listing.gaps == ()
        assert listing.tolerated_boundary_ties == 1
        assert market.listing_requests == [1, 2, 1, 1, 2, 1, 2]
        assert market.sleeps == [65.0]
        assert listing.slice_retries == 1
    else:
        assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_cached_page",)
        assert market.listing_requests == [1, 2, 1] * cached_attempts
        assert market.sleeps == [65.0] * (cached_attempts - 1)
        assert listing.slice_retries == cached_attempts - 1


@pytest.mark.parametrize(
    ("first_pass_date_age", "confirmation_date_age", "retries"),
    [(0, 45, 1), (0, 1, 0), (0, 0, 0), (-4, 0, 1)],
    ids=["stale", "http-date-precision", "fresh", "older-than-first-pass-date"],
)
def test_listing_confirmation_checks_date_against_first_pass(
    first_pass_date_age: int, confirmation_date_age: int, retries: int
) -> None:
    market = Market()
    tie = replace(ref("tie"), created_at=END + timedelta(minutes=3))
    older = replace(ref("older"), created_at=START - timedelta(seconds=1))
    market.listing_pages = {1: (tie,), 2: (tie, ref("inside"), older)}
    market.listing_delays.extend([timedelta(), timedelta(seconds=10)])
    market.listing_date_ages.extend(
        timedelta(seconds=seconds) for seconds in (0, first_pass_date_age, confirmation_date_age, 0)
    )

    listing = run(Source(()), market).report.listing

    assert listing.gaps == ()
    assert listing.tolerated_boundary_ties == 1
    assert listing.slice_retries == retries
    assert market.sleeps == [65.0] * retries


def test_listing_confirmation_catches_page_three_from_before_insertion() -> None:
    younger = listing_rows("young", 17, END + timedelta(minutes=5), step_seconds=1)
    tied = listing_rows("tie", 3, END + timedelta(minutes=3))
    inside = listing_rows("inside", 20, START + timedelta(minutes=1), step_seconds=-1)
    old = listing_rows("old", 1, START - timedelta(seconds=1))
    insertion = listing_rows("inserted", 1, END + timedelta(minutes=6))
    before = (*younger, *tied, *inside, *old)
    market = OffsetMarket((*insertion, *before))
    market.pre_insertion = before
    missing = inside[-1].address
    source = Source(tuple(row.address for row in inside[:-1]))
    source.creation_times[missing] = inside[-1].created_at

    built = run(source, market)

    assert built.cohort is None
    assert not built.report.complete
    assert built.report.listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_unconfirmed_tie",)
    attempts = 5
    assert built.report.listing.slice_retries == attempts - 1
    assert built.report.listing.coingecko_only == (missing,)
    assert market.listing_requests == [1, 2, 3] * (2 * attempts)


@pytest.mark.parametrize("confirmation", ["no_tie", "different_second", "same_second", "one_off"])
def test_listing_confirmation_requires_same_normalized_boundary_timestamps(confirmation: str) -> None:
    boundary = END + timedelta(minutes=3, milliseconds=250)
    younger = listing_rows("young", 18, END + timedelta(minutes=5), step_seconds=-1)
    tied = listing_rows("tie", 3, boundary)
    inside = listing_rows("inside", 20, START + timedelta(minutes=1), step_seconds=-1)
    old = listing_rows("old", 1, START - timedelta(seconds=1))
    first = ((*younger, *tied[:2]), (tied[0], *inside[:-1]), old)
    if confirmation in {"no_tie", "one_off"}:
        confirmed = (first[0], (tied[-1], *inside[:-1]), old)
    else:
        shift = timedelta(milliseconds=500) if confirmation == "same_second" else timedelta(seconds=1)
        shifted = tuple(replace(row, created_at=boundary + shift) for row in tied)
        confirmed = ((*younger, *shifted[:2]), (shifted[0], *inside[:-1]), old)
    market = Market()
    attempts = 5
    market.listing_responses.extend((*first, *confirmed) * (1 if confirmation == "one_off" else attempts))
    if confirmation == "one_off":
        market.listing_responses.extend((*confirmed[:2], (inside[-1], *old)))
    market.listing_date_ages.extend([timedelta()] * len(market.listing_responses))
    window = CohortWindow(START, END, END, forward=True)

    built = run(Source(()), market, window)

    listing = built.report.listing
    if confirmation == "same_second":
        assert listing.gaps == ()
        assert listing.tolerated_boundary_ties == 1
        assert market.listing_requests == [1, 2, 3] * 2
        assert market.sleeps == []
    elif confirmation == "one_off":
        assert listing.gaps == ()
        assert set(listing.coingecko_only) == {row.address for row in inside}
        assert market.listing_requests == [1, 2, 3] * 3
        assert market.sleeps == [65.0]
    else:
        assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_unconfirmed_tie",)
        assert listing.slice_retries == attempts - 1
        assert market.listing_requests == [1, 2, 3] * (2 * attempts)


def test_listing_confirmation_rejects_non_tolerated_overlap() -> None:
    market = OffsetMarket(
        (
            *listing_rows("young", 18, END + timedelta(minutes=5, seconds=1), step_seconds=1),
            *listing_rows("tie", 3, END + timedelta(minutes=3)),
            *listing_rows("old", 1, START - timedelta(seconds=1)),
        )
    )
    market.unstable_confirmation = True

    built = run(Source(()), market)

    assert built.cohort is None
    assert built.report.listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_page_overlap",)
    assert market.listing_requests == [1, 2, 1, 2] * 5


def test_listing_registration_second_tie_is_outside_forward_slice_at_age_min_zero() -> None:
    # Put the out-of-window registration second at offset 20, below the in-window rows.
    inside = listing_rows("inside", 18, START + timedelta(seconds=1), step_seconds=1)
    tied = listing_rows("tie", 3, START + timedelta(milliseconds=500))
    old = listing_rows("old", 1, START - timedelta(seconds=1))
    market = OffsetMarket((*inside, *tied, *old))
    market.now = END + timedelta(minutes=1)
    window = CohortWindow(START, END, END, forward=True)

    built = run(Source(()), market, window)

    assert built.report.listing.gaps == ()
    assert built.report.listing.tolerated_boundary_ties == 1
    assert set(built.report.listing.coingecko_only) == {row.address for row in inside}
    assert market.listing_requests == [1, 2] * 2
    assert {age_min for age_min, _ in market.listing_ages} == {0}


def test_listing_retries_in_slice_tie_with_a_wider_young_side() -> None:
    market = Market()
    first, second = ref("first"), ref("second")
    market.listing_responses.extend([(first,), (first, second), (first, second), ()])

    built = run(Source(("first", "second")), market)

    assert built.cohort is not None
    assert built.report.listing.gaps == built.report.listing.chain_only == ()
    assert built.report.listing.slice_retries == 1
    assert built.report.listing.tolerated_boundary_ties == 0
    assert market.listing_requests == [1, 2, 1, 2]
    # The retry delay crosses 25 hours since START, so the existing old-side bound also advances.
    assert market.listing_ages == [(24, 26), (24, 26), (23, 27), (23, 27)]


@pytest.mark.parametrize("overlap", ["within_page", "off_boundary", "changed_timestamp"])
def test_other_overhang_duplicates_still_block_listing_coverage(overlap: str) -> None:
    market = Market()
    overhang = END + timedelta(minutes=3)
    repeated = replace(ref("repeat"), created_at=overhang)
    older = replace(ref("older"), created_at=overhang - timedelta(seconds=1))
    if overlap == "within_page":
        market.listing_pages = {1: (repeated, repeated)}
    elif overlap == "off_boundary":
        market.listing_pages = {1: (repeated, older), 2: (repeated,)}
    else:
        market.listing_pages = {1: (repeated, older), 2: (replace(repeated, created_at=older.created_at),)}

    built = run(Source(()), market)

    assert built.cohort is None
    assert built.report.listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_page_overlap",)
    assert built.report.listing.tolerated_boundary_ties == 0
    assert {age for age, _ in market.listing_ages} == {24}


def test_listing_page_cap_is_a_gap_without_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cohort_use_case, "_LISTING_PAGE_CAP", 2)
    market = Market()
    market.listing_pages = {1: (ref("impostor"),), 2: (replace(ref("other"), quote_token_address=NON_WSOL_QUOTE),)}

    listing = run(Source(()), market).report.listing

    assert listing.gaps == (f"[{START.isoformat()}, {END.isoformat()}): listing_pagination_incomplete",)
    assert listing.slice_retries == 0
    assert market.listing_requests == [1, 2]
    assert market.sleeps == []


def test_rejected_pool_is_counted_once_across_overlapping_slices() -> None:
    market = Market()
    market.listed = (ref("impostor"),)
    window = CohortWindow(START, START + timedelta(minutes=70), START.replace(hour=15, second=0))
    listing = run(Source(()), market, window).report.listing
    assert listing.gaps == ()
    assert listing.rejected_noncanonical_count == 1
    assert len(set(market.listing_ages)) == len(("first slice", "second slice"))
    assert market.sleeps == []


def test_cutoff_default_is_window_relative_and_aligned() -> None:
    end = END + timedelta(seconds=1)
    assert CohortWindow(START, end).t_end == END + DEFAULT_HORIZON + timedelta(minutes=5)


def test_forward_excludes_same_second_and_keeps_launch_interval() -> None:
    class ForwardSource(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            return tuple(
                SignatureHit(pool.pool_address, pool.slot, pool.block_time) for pool in reversed(self.pools.values())
            )

        def block_time(self, slot: int) -> datetime:
            return next(pool.block_time for pool in self.pools.values() if pool.slot == slot)

        def transaction(self, hit: SignatureHit) -> Transaction:
            tx = super().transaction(hit)
            tx.block_time = tx.opening.block_time
            return tx

    source = ForwardSource(("before", "same", "after", "cutoff"))
    times = (START - timedelta(seconds=1), START, START + timedelta(seconds=1), CUTOFF)
    source.pools = {
        pool.pool_address: replace(pool, block_time=block_time)
        for pool, block_time in zip(source.pools.values(), times, strict=True)
    }
    # The independent listing includes the same boundary candidates.
    market = Market()
    market.listed = tuple(
        replace(ref(pool.pool_address), created_at=pool.block_time) for pool in reversed(source.pools.values())
    )
    fractional = replace(ref("fractional"), created_at=START + timedelta(microseconds=500_000))
    market.listed = tuple(sorted((*market.listed, fractional), key=lambda pool: pool.created_at, reverse=True))
    market.candles["after"] = (candle(0), candle(25))
    context = ForwardCohortContext("a" * 64, "registration", CohortBuilder("c" * 40, True, "d" * 64))
    window = CohortWindow(START, CUTOFF, CUTOFF, forward=True, registration=context)
    result = run(source, market, window, additional_authorities=("former",))
    assert result.cohort is not None
    assert result.cohort.pool_ids == ("after",)
    assert result.cohort.t0_unix == int(GRID.timestamp())
    assert result.cohort.tradeable[0, 0]
    assert result.cohort.t_end_unix == int(CUTOFF.timestamp())
    assert {pool for pool, _ in market.used_currencies} == {"after"}
    params = result.cohort.provenance.params
    assert params["payload_sha256"] == context.payload_sha256
    assert params["signature"] == context.signature
    assert params["builder_git_sha"] == context.builder.git_sha
    assert params["builder_source_sha256"] == context.builder.source_sha256
    assert params["builder_dirty"] == int(context.builder.dirty)
    assert params["withdraw_authorities"] == '["a","former"]'
    assert market.snapshot_addresses == ()
    assert "survivor_volume_24h_usd" not in params
    assert result.report.listing.canonical_count == len(result.cohort.pool_ids)
    assert {
        k: result.cohort.provenance.params[k]
        for k in ("forward", "registration_block_time", "migration_start_unix", "migration_end_unix", "cutoff_unix")
    } == {
        "forward": 1,
        "registration_block_time": int(START.timestamp()),
        "migration_start_unix": int(START.timestamp()),
        "migration_end_unix": int(CUTOFF.timestamp()),
        "cutoff_unix": int(CUTOFF.timestamp()),
    }


def test_forward_checks_projected_archive_before_funding_market() -> None:
    source = Source(())
    market = Market()

    def reject_size(pools: int, bars: int) -> None:
        assert (pools, bars) == (0, 5)
        assert not market.attempts
        assert source.rpc_calls > 0
        raise ValueError("projected archive is too large")

    with pytest.raises(ValueError, match="projected archive"):
        run(source, market, CohortWindow(START, CUTOFF, CUTOFF, forward=True), check_archive_size=reject_size)


def test_concurrent_candles_keep_fingerprint_and_report_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    names = ("p0", "p1", "p2")
    progress: list[tuple[int, int, int]] = []
    task_attempts: ContextVar[int] = ContextVar("test_market_attempts", default=0)
    concurrency = 2
    monkeypatch.setattr(cohort_use_case, "_CANDLE_PROGRESS_INTERVAL", 2)

    class DelayedMarket(Market):
        def __init__(self) -> None:
            super().__init__()
            self.origin = NOW
            self.active = self.peak = 0

        async def pool_ohlcv(  # noqa: PLR0913
            self,
            network: str,
            pool: str,
            timeframe: str,
            *,
            aggregate: int = 1,
            before_timestamp: datetime | None = None,
            limit: int = 100,
            include_empty_intervals: bool = False,
            currency: CandleCurrency = "usd",
            expected_pair: tuple[str, str] | None = None,
            required_close: datetime | None = None,
            fresh: bool = False,
        ) -> tuple[Candle, ...]:
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                for _ in range(3 - int(pool[-1])):
                    await asyncio.sleep(0)
                return await super().pool_ohlcv(
                    network,
                    pool,
                    timeframe,
                    aggregate=aggregate,
                    before_timestamp=before_timestamp,
                    limit=limit,
                    include_empty_intervals=include_empty_intervals,
                    currency=currency,
                    expected_pair=expected_pair,
                    required_close=required_close,
                    fresh=fresh,
                )
            finally:
                self.active -= 1

        def _receipt(self) -> None:
            super()._receipt()
            task_attempts.set(task_attempts.get() + self.attempt_cost)

    def market() -> DelayedMarket:
        instance = DelayedMarket()
        instance.candles = {name: (candle(0), candle(25)) for name in names}
        return instance

    serial = run(Source(names), market())
    concurrent_market = market()
    parallel = run(
        Source(names),
        concurrent_market,
        candle_concurrency=concurrency,
        progress=lambda done, total, calls: progress.append((done, total, calls)),
        attempt_counter=task_attempts.get,
    )
    assert concurrent_market.peak == concurrency
    assert serial.cohort is not None
    assert parallel.cohort is not None
    assert serial.report.coingecko_endpoint_calls == parallel.report.coingecko_endpoint_calls
    assert serial.cohort.provenance.fingerprint == parallel.cohort.provenance.fingerprint
    assert [(done, total) for done, total, _ in progress] == [(2, 3), (3, 3)]
