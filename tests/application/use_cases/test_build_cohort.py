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
        self.snapshot_addresses: Sequence[str] = ()
        self.snapshots: tuple[PoolSnapshot, ...] = ()
        self.listed: tuple[PoolRef, ...] = ()
        self.pages: dict[tuple[str, datetime], tuple[Candle, ...] | Exception] = {}
        self.trades: dict[str, CursorPage[Trade] | Exception] = {}
        self.used_currencies: list[tuple[str, CandleCurrency]] = []
        self.chart_requests: list[tuple[CandleCurrency, datetime]] = []
        self.usd_only: dict[str, tuple[Candle, ...]] = {}
        self.usd_pages: dict[tuple[str, datetime], tuple[Candle, ...]] = {}
        self.tape_bounds: list[tuple[datetime, datetime]] = []
        self.listing_pages: dict[int, tuple[PoolRef, ...] | Exception] = {}
        self.listing_responses: deque[tuple[PoolRef, ...]] = deque()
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
        if isinstance(response, Exception):
            raise response
        response = tuple(c for c in response if c.ts <= before_timestamp)[:limit]
        if currency == "usd":
            if (pool, before_timestamp) in self.usd_pages:
                return self.usd_pages[pool, before_timestamp]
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
        if self.listing_responses:
            return self.listing_responses.popleft()
        response = self.listing_pages.get(page, self.listed if page == 1 else ())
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
