import asyncio
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from placebo.application.use_cases.probe_data import probe_data
from placebo.domain.errors import RateLimited
from placebo.domain.market.models import (
    ApiUsageSnapshot,
    Candle,
    Category,
    CursorPage,
    PoolRef,
    PoolSnapshot,
    TokenInfo,
    Trade,
    WalletTrade,
)


class Market:
    def __init__(self, *, close_timestamp: bool = False) -> None:
        self.now = datetime(2026, 12, 2, tzinfo=UTC)
        self.old = self.now - timedelta(days=180)
        self.candle_ts = self.old + timedelta(minutes=10)
        self.calls: list[str] = []
        self.dead = PoolSnapshot(PoolRef("solana", "dead-pool", "pumpswap", "base", "quote", self.old), 0.1)
        self.trade = Trade(
            block_number=1,
            block_timestamp=self.candle_ts + timedelta(seconds=-30 if close_timestamp else 30),
            tx_hash="signature",
            tx_from_address="wallet",
            kind="buy",
            volume_usd=5,
            price_to_usd=2,
        )

    async def api_usage(self) -> ApiUsageSnapshot:
        self.calls.append("key")
        return ApiUsageSnapshot(current_total_monthly_calls=len(self.calls))

    async def pool(self, network: str, address: str) -> PoolSnapshot:
        assert network == self.dead.ref.network
        assert address == self.dead.ref.address
        return self.dead

    async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
        return tuple([await self.pool(network, address) for address in addresses])

    async def pool_trades(self, network: str, pool: str, **_options: object) -> CursorPage[Trade]:
        await self.pool(network, pool)
        return CursorPage((self.trade,))

    async def token_info(self, network: str, address: str) -> TokenInfo:
        raise AssertionError(f"Unexpected token lookup for {network}/{address}")

    async def megafilter_slice(  # noqa: PLR0913
        self,
        network: str,
        *,
        age_min_hours: int,
        age_max_hours: int,
        page: int = 1,
        dex_id: str | None = None,
        sort: str = "pool_created_at_desc",
    ) -> tuple[PoolSnapshot, ...]:
        self.calls.append("megafilter")
        assert network == "solana"
        assert dex_id == "pumpswap"
        assert age_min_hours < age_max_hours
        assert sort
        return (self.dead,) if page == 1 else ()

    async def categories(self, *, page: int = 1) -> tuple[Category, ...]:
        self.calls.append("categories")
        return (Category("pump-fun", "Pump.fun"), Category("pumpswap", "PumpSwap")) if page == 1 else ()

    async def category_pools(
        self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
    ) -> tuple[PoolSnapshot, ...]:
        self.calls.append("category")
        assert category_id in {"pumpswap", "pump-fun"}
        assert sort
        return (self.dead,) if page == 1 else ()

    async def pool_ohlcv(
        self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **_options: object
    ) -> tuple[Candle, ...]:
        self.calls.append("ohlcv")
        assert (timeframe, aggregate) == ("minute", 5)
        return (Candle(self.candle_ts, 2, 2, 2, 2, volume_usd=5),)

    async def pool_trades_range(
        self, network: str, pool: str, *, start: datetime, end: datetime, **_options: object
    ) -> CursorPage[Trade]:
        self.calls.append("range")
        assert end - start <= timedelta(days=30)
        return CursorPage((self.trade,) if start <= self.trade.block_timestamp <= end else ())

    async def wallet_trades(
        self, address: str, *, start: datetime | None = None, end: datetime | None = None, **_options: object
    ) -> CursorPage[WalletTrade]:
        self.calls.append("wallet")
        assert address == self.trade.tx_from_address
        assert start is not None
        assert end is not None
        assert end - start <= timedelta(days=30)
        return CursorPage(
            (
                WalletTrade(
                    block_number=self.trade.block_number,
                    block_timestamp=self.trade.block_timestamp,
                    tx_hash=self.trade.tx_hash,
                    tx_from_address=self.trade.tx_from_address,
                    kind=self.trade.kind,
                    volume_usd=self.trade.volume_usd,
                    pool_address=self.dead.ref.address,
                ),
            )
        )


def test_probe_answers_every_question() -> None:
    fake = Market()
    budget = 32
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=budget, now=lambda: fake.now))
    for evidence in (
        "Megafilter",
        "Categories",
        "dead-pool",
        "OHLCV",
        "Interval open",
        "Earliest observed trade",
        "Wallet trades",
        "Account monthly calls",
        "Wall time",
    ):
        assert evidence in report
    assert len(fake.calls) <= budget
    assert fake.calls[0] == fake.calls[-1] == "key"
    assert "wallet" in fake.calls


def test_probe_keeps_before_and_after_usage_inside_budget() -> None:
    fake = Market()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=3, now=lambda: fake.now))
    assert fake.calls == ["key", "megafilter", "key"]
    assert "call budget" in report


def test_probe_distinguishes_close_and_inconclusive() -> None:
    fake = Market(close_timestamp=True)
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "Interval close matched" in report
    fake.trade = replace(fake.trade, volume_usd=500)
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "Inconclusive" in report


def test_probe_rejects_reversed_ohlc_and_ambiguous_trade_order() -> None:
    class Tape(Market):
        def __init__(self, *, tied: bool) -> None:
            super().__init__(close_timestamp=True)
            self.rows = (
                self.trade,
                replace(
                    self.trade,
                    tx_hash="second",
                    block_timestamp=self.trade.block_timestamp + timedelta(seconds=0 if tied else 1),
                    price_to_usd=1,
                ),
            )

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **_options: object
        ) -> tuple[Candle, ...]:
            return (Candle(self.candle_ts, 1, 2, 1, 2, volume_usd=10),)

        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **_options: object
        ) -> CursorPage[Trade]:
            return CursorPage(tuple(trade for trade in self.rows if start <= trade.block_timestamp <= end))

        async def megafilter_slice(self, network: str, **options: object) -> tuple[PoolSnapshot, ...]:
            return () if options.get("age_min_hours") == 0 else (self.dead,)

    for tied in (False, True):
        fake = Tape(tied=tied)
        report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda fake=fake: fake.now))
        assert "Inconclusive" in report
        assert "Interval close matched" not in report
        if tied:
            assert "ambiguous" in report


def test_probe_samples_dead_pumpswap_pools_separately() -> None:
    class MixedDex(Market):
        def __init__(self) -> None:
            super().__init__()
            self.queries: list[str] = []

        async def category_pools(
            self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
        ) -> tuple[PoolSnapshot, ...]:
            other_dex = tuple(
                replace(
                    self.dead,
                    ref=replace(
                        self.dead.ref, address=f"other-{index}", dex_id="orca", created_at=self.old - timedelta(days=1)
                    ),
                )
                for index in range(3)
            )
            return other_dex if page == 1 else ()

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **options: object
        ) -> tuple[Candle, ...]:
            self.queries.append(pool)
            return await super().pool_ohlcv(network, pool, timeframe, aggregate=aggregate, **options)

    fake = MixedDex()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert fake.queries == ["dead-pool"]
    assert "PumpSwap dead pools tested: 1. Covered by five-minute candles: 1." in report


def test_probe_falls_back_to_active_tape_when_dead_tape_is_empty() -> None:
    class RecentTape(Market):
        def __init__(self) -> None:
            super().__init__()
            self.active = replace(self.dead, ref=replace(self.dead.ref, address="active"), reserve_usd=1000)
            self.tape_pools: list[str] = []

        async def category_pools(
            self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
        ) -> tuple[PoolSnapshot, ...]:
            return (self.active,) if page == 1 else ()

        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **options: object
        ) -> CursorPage[Trade]:
            self.tape_pools.append(pool)
            if pool != "active":
                return CursorPage(())
            return await super().pool_trades_range(network, pool, start=start, end=end, **options)

    fake = RecentTape()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert fake.tape_pools[:2] == ["dead-pool", "active"]
    assert "Interval open matched" in report


def test_probe_honors_a_page_cap_greater_than_five() -> None:
    last_available_page = 6

    class SixPages(Market):
        async def megafilter_slice(self, network: str, **options: object) -> tuple[PoolSnapshot, ...]:
            page = options.get("page")
            assert isinstance(page, int)
            self.calls.append(f"megafilter-{page}")
            return (
                (replace(self.dead, ref=replace(self.dead.ref, address=f"pool-{page}")),)
                if page <= last_available_page
                else ()
            )

    fake = SixPages()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=100, page_cap=8, now=lambda: fake.now))
    assert "6 distinct nonempty pages from 7 requests (empty page 7)" in report
    assert "megafilter-7" in fake.calls
    assert "wallet" in fake.calls
    assert fake.calls[-1] == "key"


def test_probe_counts_distinct_trades_on_repeated_outgoing_cursor() -> None:
    class PagedTape(Market):
        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **options: object
        ) -> CursorPage[Trade]:
            if not start <= self.trade.block_timestamp <= end:
                return CursorPage(())
            first = replace(self.trade, upstream_id="swap-1")
            if options.get("cursor") is not None:
                # The two swaps share a signature, time, price, and amount.
                return CursorPage((first, replace(first, upstream_id="swap-2")), "cursor")
            return CursorPage((first,), "cursor")

    fake = PagedTape()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "following interval 2 trades" in report
    assert "2 trades (repeated cursor)" in report
    assert "Inconclusive" in report


def test_unknown_signatures_do_not_count_as_wallet_coverage() -> None:
    fake = Market()
    fake.trade = replace(fake.trade, tx_hash="")
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "1 wallet trades (complete), 0 with the source transaction signature" in report


def test_dead_pool_ohlcv_separates_empty_failed_and_budget_censored_queries() -> None:
    class NoBars(Market):
        def __init__(self, *, fail: bool) -> None:
            super().__init__()
            self.fail = fail

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **_options: object
        ) -> tuple[Candle, ...]:
            self.calls.append("ohlcv")
            if self.fail:
                raise RateLimited("limited")
            return ()

    empty = NoBars(fail=False)
    report = asyncio.run(probe_data(empty, empty, empty, max_calls=32, now=lambda: empty.now))
    assert "PumpSwap dead pools tested: 1. Covered by five-minute candles: 0." in report
    assert "2 successful empty, 0 failed, 0 budget-censored." in report

    failed = NoBars(fail=True)
    report = asyncio.run(probe_data(failed, failed, failed, max_calls=32, now=lambda: failed.now))
    assert "PumpSwap dead pools tested: 0. Covered by five-minute candles: 0." in report
    assert "0 successful empty, 1 failed, 0 budget-censored." in report

    censored = NoBars(fail=False)
    report = asyncio.run(probe_data(censored, censored, censored, max_calls=4, now=lambda: censored.now))
    assert "PumpSwap dead pools tested: 0. Covered by five-minute candles: 0." in report
    assert "0 successful empty, 0 failed, 1 budget-censored." in report
    assert "ohlcv" not in censored.calls


@pytest.mark.parametrize("returns_flat_bar", [False, True])
def test_unusable_sampled_candles_trigger_recent_pool_discovery(*, returns_flat_bar: bool) -> None:
    class RecentPool(Market):
        def __init__(self) -> None:
            super().__init__()
            self.dead = replace(self.dead, reserve_usd=100, volume_24h=0)
            self.recent = replace(
                self.dead,
                ref=replace(self.dead.ref, address="recent", created_at=self.now - timedelta(days=2)),
                volume_24h=30,
            )
            self.candle_ts = self.now - timedelta(minutes=30)
            self.trade = replace(self.trade, block_timestamp=self.candle_ts + timedelta(seconds=30))

        async def megafilter_slice(self, network: str, **options: object) -> tuple[PoolSnapshot, ...]:
            if options.get("age_min_hours") == 0:
                self.calls.append("recent-discovery")
                return (self.recent,)
            return (self.dead,) if options.get("page") == 1 else ()

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **options: object
        ) -> tuple[Candle, ...]:
            self.calls.append(f"candles:{pool}")
            if pool == self.dead.ref.address:
                return (Candle(self.candle_ts, 2, 2, 2, 2, volume_usd=0),) if returns_flat_bar else ()
            return await super().pool_ohlcv(network, pool, timeframe, aggregate=aggregate, **options)

    fake = RecentPool()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert [call for call in fake.calls if call.startswith(("candles:", "recent-"))] == [
        "candles:dead-pool",
        "recent-discovery",
        "candles:recent",
    ]
    assert "Interval open matched" in report


def test_trades_depth_samples_oldest_eligible_pool_from_both_sources() -> None:
    class OlderCategory(Market):
        async def category_pools(
            self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
        ) -> tuple[PoolSnapshot, ...]:
            older = replace(
                self.dead,
                ref=replace(self.dead.ref, address="oldest-category", created_at=self.old - timedelta(days=100)),
            )
            other_dex = replace(
                older,
                ref=replace(older.ref, address="other-dex", dex_id="orca", created_at=self.old - timedelta(days=120)),
            )
            return (self.dead, older, other_dex) if page == 1 else ()

    fake = OlderCategory()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "Oldest discovered pool sampled: oldest-category" in report


def test_category_list_paging_finds_page_four_and_reports_the_cap() -> None:
    target_page = 4

    class LaterCategories(Market):
        async def categories(self, *, page: int = 1) -> tuple[Category, ...]:
            self.calls.append(f"categories-{page}")
            if page == target_page:
                return (Category("pumpswap", "PumpSwap"),)
            return tuple(Category(f"{page}-category-{i}", "Other") for i in range(50))

    fake = LaterCategories()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=80, page_cap=8, now=lambda: fake.now))
    assert "categories-4" in fake.calls
    assert "category" in fake.calls
    assert "Read 4 nonempty category-list pages" in report

    capped = LaterCategories()
    report = asyncio.run(probe_data(capped, capped, capped, max_calls=80, page_cap=3, now=lambda: capped.now))
    assert "categories-4" not in capped.calls
    assert "page cap 3 reached" in report


def test_out_of_window_trade_cannot_establish_a_close_label() -> None:
    class InvalidTape(Market):
        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **options: object
        ) -> CursorPage[Trade]:
            return CursorPage((replace(self.trade, block_timestamp=self.candle_ts - timedelta(days=1)),))

    fake = InvalidTape(close_timestamp=True)
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "Inconclusive" in report
    assert "Interval close matched" not in report
    assert "Pool trades range (upstream request failed)" in report


@pytest.mark.parametrize("category_reserve", [None, 42.0])
def test_pool_merge_preserves_dead_observation_and_reports_conflict(category_reserve: float | None) -> None:
    class DuplicatePool(Market):
        async def category_pools(
            self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
        ) -> tuple[PoolSnapshot, ...]:
            return (replace(self.dead, reserve_usd=category_reserve),) if page == 1 else ()

    fake = DuplicatePool()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "Covered by five-minute candles: 1." in report
    if category_reserve is not None:
        assert "Conflicting current reserve observations" in report
        assert "dead-pool (solana): $0.1, $42.0" in report


def test_empty_launch_and_recent_windows_leave_unexamined_lifetime_undetermined() -> None:
    class CoverageGap(Market):
        def __init__(self) -> None:
            super().__init__()
            born = self.now - timedelta(days=340)
            self.dead = replace(self.dead, ref=replace(self.dead.ref, created_at=born))
            self.candle_ts = born + timedelta(days=30)

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **options: object
        ) -> tuple[Candle, ...]:
            before = options["before_timestamp"]
            assert isinstance(before, datetime)
            if before - timedelta(days=180) <= self.candle_ts <= before:
                return await super().pool_ohlcv(network, pool, timeframe, aggregate=aggregate, **options)
            return ()

    fake = CoverageGap()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "undetermined" in report.lower()
    assert "lifetime gap" in report
    assert "Covered by five-minute candles: 0." in report
    assert "not covered" not in report.lower()


@pytest.mark.parametrize(("offset_s", "covers"), [(-365 * 86400, False), (-120, True), (8 * 86400, False)])
def test_dead_pool_coverage_requires_lifetime_and_query_overlap(offset_s: int, *, covers: bool) -> None:
    class CoverageBar(Market):
        def __init__(self) -> None:
            super().__init__()
            self.candle_ts = self.old + timedelta(seconds=offset_s)

        async def pool_ohlcv(
            self, network: str, pool: str, timeframe: str, *, aggregate: int = 1, **options: object
        ) -> tuple[Candle, ...]:
            if options["before_timestamp"] == self.now:
                return ()
            return await super().pool_ohlcv(network, pool, timeframe, aggregate=aggregate, **options)

    fake = CoverageBar()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert f"Covered by five-minute candles: {int(covers)}." in report


def test_indeterminate_cursor_page_cannot_establish_a_label() -> None:
    class FullPage(Market):
        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **options: object
        ) -> CursorPage[Trade]:
            if not start <= self.trade.block_timestamp <= end:
                return CursorPage(())
            return CursorPage(
                tuple(replace(self.trade, volume_usd=5 / 300, upstream_id=f"trade-{i}") for i in range(300)),
                cursor_known=False,
            )

    fake = FullPage()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=32, now=lambda: fake.now))
    assert "indeterminate cursor" in report
    assert "300 trades" in report
    assert "Inconclusive" in report
    assert "Interval open matched" not in report


def test_empty_tape_for_first_active_pool_triggers_recent_discovery() -> None:
    class RecentTape(Market):
        def __init__(self) -> None:
            super().__init__()
            self.dead = replace(self.dead, reserve_usd=100, volume_24h=20)
            self.recent = replace(
                self.dead,
                ref=replace(self.dead.ref, address="recent-tape", created_at=self.now - timedelta(days=2)),
            )
            self.candle_ts = self.now - timedelta(minutes=30)
            self.trade = replace(self.trade, block_timestamp=self.candle_ts + timedelta(seconds=30))

        async def megafilter_slice(self, network: str, **options: object) -> tuple[PoolSnapshot, ...]:
            if options.get("age_min_hours") == 0:
                self.calls.append("recent-discovery")
                return (self.recent,)
            return (self.dead,) if options.get("page") == 1 else ()

        async def pool_trades_range(
            self, network: str, pool: str, *, start: datetime, end: datetime, **options: object
        ) -> CursorPage[Trade]:
            self.calls.append(f"tape:{pool}")
            if pool != self.recent.ref.address:
                return CursorPage(())
            return await super().pool_trades_range(network, pool, start=start, end=end, **options)

    fake = RecentTape()
    report = asyncio.run(probe_data(fake, fake, fake, max_calls=60, now=lambda: fake.now))
    tape = [call for call in fake.calls if call == "recent-discovery" or call.startswith("tape:")]
    assert tape[:3] == ["tape:dead-pool", "recent-discovery", "tape:recent-tape"]
    assert "Interval open matched" in report
