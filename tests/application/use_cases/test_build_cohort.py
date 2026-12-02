import asyncio
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from placebo.application.ports import CohortMarketData
from placebo.application.ports_onchain import FinalizedHead, SignatureHit, TransactionMigrations
from placebo.application.use_cases import build_cohort as cohort_use_case
from placebo.application.use_cases.build_cohort import DEFAULT_HORIZON, CohortBuild, CohortWindow, build_cohort
from placebo.domain.errors import CallBudgetExceeded, FreshResponseUnavailableError, UpstreamError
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

    def __init__(self) -> None:
        self.candles: dict[str, tuple[Candle, ...] | Exception] = {}
        self.snapshot_addresses: Sequence[str] = ()
        self.snapshots: tuple[PoolSnapshot, ...] = ()
        self.listed: tuple[PoolRef, ...] = ()
        self.pages: dict[tuple[str, datetime], tuple[Candle, ...] | Exception] = {}
        self.trades: dict[str, CursorPage[Trade] | Exception] = {}
        self.used_currencies: list[tuple[str, CandleCurrency]] = []
        self.native_before: list[datetime] = []
        self.usd_only: dict[str, tuple[Candle, ...]] = {}
        self.tape_bounds: list[tuple[datetime, datetime]] = []
        self.listing_pages: dict[int, tuple[PoolRef, ...] | Exception] = {}
        self.listing_ages: list[tuple[int, int]] = []
        self.listing_delay = timedelta()
        self.now = NOW
        self.attempt_cost = 1
        self.reads = 0
        self.origin: datetime | None = None

    def _receipt(self) -> None:
        self.attempts += self.attempt_cost
        self.reads += 1
        self.last_receipt_unix = (self.origin or NOW - timedelta(seconds=30 - self.reads)).timestamp()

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
        assert required_close == before_timestamp + timedelta(seconds=1)
        if currency == "token":
            self.native_before.append(before_timestamp)
        response = self.pages.get((pool, before_timestamp), self.candles.get(pool, ()))
        if isinstance(response, Exception):
            raise response
        response = tuple(c for c in response if c.ts <= before_timestamp)
        if currency == "usd":
            response = tuple(c for c in self.usd_only.get(pool, response) if c.ts <= before_timestamp)
            return tuple(replace(c, o=99, h=100, l=90, c=99, currency="usd", volume_usd=80) for c in response)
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
        self.snapshot_addresses = tuple(addresses)
        return self.snapshots

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        self._receipt()
        assert (network, dex_id) == ("solana", "pumpswap")
        assert age_min_hours < age_max_hours
        self.listing_ages.append((age_min_hours, age_max_hours))
        if self.listing_delay:
            self.now += self.listing_delay
            self.last_receipt_unix = self.now.timestamp()
        response = self.listing_pages.get(page, self.listed if page == 1 else ())
        if isinstance(response, Exception):
            raise response
        return response


def run(source: Source, market: Market, window: CohortWindow = WINDOW) -> CohortBuild:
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
        )
    )


def test_native_grid_dead_tail_and_snapshots_cannot_change_eligibility() -> None:
    market = Market()
    market.candles = {"dead": (candle(0), candle(10, opening=2, close=3), candle(25)), "young": (candle(5),)}
    market.snapshots = (
        PoolSnapshot(ref("dead"), reserve_usd=1, volume_24h=9e20),
        PoolSnapshot(ref("young"), reserve_usd=2, volume_24h=0),
        PoolSnapshot(ref("cg-only"), reserve_usd=9e18),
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
    assert cohort.alive_now.tolist() == [False, True]
    assert cohort.mayhem.tolist() == [True, True]
    assert cohort.open_q0_lamports.tolist() == [123, 123]
    assert cohort.open_b0_raw.tolist() == [456, 456]
    assert cohort.base_decimals.tolist() == [7, 7]
    assert cohort.provenance.candle_provider == "coingecko"
    assert cohort.provenance.acquired_at_unix == (NOW - timedelta(seconds=29)).timestamp()
    assert market.snapshot_addresses == ("dead", "young")
    assert result.report.listing.resolved_outside_window == ("cg-only",)
    assert result.report.listing.chain_only == ("young",)
    assert result.report.api_calls == market.attempts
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
def test_full_or_short_candle_page_is_followed_to_launch(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(cohort_use_case, "_OHLCV_PAGE_LIMIT", limit)
    market = Market()
    market.pages = {
        ("paged", CUTOFF - timedelta(seconds=1)): (candle(15, opening=2), candle(10, opening=2)),
        ("paged", GRID + timedelta(minutes=10, seconds=-1)): (candle(0),),
    }
    result = run(Source(("paged",)), market)
    cohort = result.cohort
    assert cohort is not None
    assert cohort.tradeable[0].tolist() == [True, False, True, True, False]
    assert cohort.alive_now.tolist() == [False]
    assert result.report.snapshot_missing_pool_ids == ("paged",)
    assert market.native_before == [CUTOFF - timedelta(seconds=1), GRID + timedelta(minutes=10, seconds=-1)]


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
    else:
        assert result.cohort is None
        assert result.report.candle_gaps[0].reason == (
            "trades_without_candles" if trade_evidence == "trade" else "incomplete_trade_coverage"
        )
    assert market.tape_bounds == [(GRID, GRID + timedelta(minutes=10, seconds=-1))]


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


@pytest.mark.parametrize("stale", [False, True])
def test_snapshot_origin_has_fifteen_minutes_of_freshness(stale: bool) -> None:
    snapshot_origin = NOW - timedelta(minutes=15)

    class SnapshotMarket(Market):
        async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
            snapshots = await super().pools_multi(network, addresses)
            self.last_receipt_unix = snapshot_origin.timestamp()
            return snapshots

    market = SnapshotMarket()
    market.listing_delay = timedelta(seconds=int(stale))
    market.candles["pool"] = (candle(0),)
    market.snapshots = (PoolSnapshot(ref("pool"), reserve_usd=100),)
    result = run(Source(("pool",)), market)
    assert result.cohort is not None
    assert result.cohort.alive_now.tolist() == [not stale]
    assert result.report.snapshot_missing_pool_ids == (("pool",) if stale else ())
    origin = NOW - timedelta(seconds=29) if stale else snapshot_origin
    assert result.cohort.provenance.acquired_at_unix == origin.timestamp()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (CallBudgetExceeded("fake"), "call_budget_exhausted"),
        (FreshResponseUnavailableError("fake"), "fresh_listing_unavailable_in_replay"),
    ],
)
def test_terminal_listing_error_covers_all_remaining_slices(error: Exception, reason: str) -> None:
    market = Market()
    market.listing_pages[1] = error
    end = START + timedelta(hours=3)
    window = CohortWindow(START, end, end.replace(second=0) + timedelta(minutes=5))
    result = run(Source(()), market, window)
    assert result.report.listing.gaps == (f"[{START.isoformat()}, {end.isoformat()}): {reason}",)
    assert len(market.listing_ages) == 1


def test_run_attempts_are_excluded_from_identical_fingerprints() -> None:
    market = Market()
    market.candles["pool"] = (candle(0),)
    first = run(Source(("pool",)), market)
    market.attempt_cost = 0
    market.reads = 0
    source = Source(("pool",))
    source.attempt_cost = 0
    second = run(source, market)
    assert first.report.api_calls > second.report.api_calls == 0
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
    market.listing_delay = timedelta(minutes=75)
    listing = run(Source(("chain",)), market).report.listing
    assert any("drift" in gap for gap in listing.gaps)
    assert listing.chain_only == ()
    assert listing.unverified == ("chain",)


def test_partial_listing_page_overlap_and_deduplicated_rejections() -> None:
    market = Market()
    market.candles.update({"first": (candle(0),), "missing": (candle(0),)})
    market.listing_pages = {1: (ref("first"), ref("impostor")), 2: (ref("impostor"),)}
    listing = run(Source(("first", "missing")), market).report.listing
    assert any("overlap" in gap for gap in listing.gaps)
    assert listing.chain_only == ()
    assert listing.unverified == ("missing",)
    assert listing.rejected_noncanonical_count == 1


def test_rejected_pool_is_counted_once_across_overlapping_slices() -> None:
    market = Market()
    market.listed = (ref("impostor"),)
    window = CohortWindow(START, START + timedelta(minutes=70), START.replace(hour=15, second=0))
    listing = run(Source(()), market, window).report.listing
    assert listing.gaps == ()
    assert listing.rejected_noncanonical_count == 1
    assert len(set(market.listing_ages)) == len(("first slice", "second slice"))


def test_cutoff_default_is_window_relative_and_aligned() -> None:
    end = END + timedelta(seconds=1)
    assert CohortWindow(START, end).t_end == END + DEFAULT_HORIZON + timedelta(minutes=5)
