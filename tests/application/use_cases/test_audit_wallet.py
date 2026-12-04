import asyncio
import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np

from placebo.application.use_cases.audit_wallet import audit_wallet
from placebo.domain.cohort.model import Cohort, Provenance
from placebo.domain.market.models import CursorPage, PoolRef, PoolSnapshot, WalletTrade
from placebo.domain.universe.migration import WSOL_MINT
from tests.unit.domain.wallet.test_audit import swap, wallet_cohort

ADDRESS = "1" * 32
WINDOW = timedelta(days=30)


class Tape:
    def __init__(
        self, pages: dict[str | None, CursorPage[WalletTrade]], snapshots: tuple[PoolSnapshot, ...] = ()
    ) -> None:
        self.pages = pages
        self.snapshots = snapshots
        self.attempts = 0

    @property
    def task_attempts(self) -> int:
        return self.attempts

    def limit_attempts(self, budget: int) -> nullcontext[None]:
        return nullcontext()

    async def wallet_trades(  # noqa: PLR0913
        self,
        address: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        cursor: str | None = None,
        per_page: int | None = None,
        include_anomalous: bool = False,
    ) -> CursorPage[WalletTrade]:
        assert address == ADDRESS
        assert start is not None
        assert end is not None
        assert end - start == WINDOW
        assert per_page == 300  # noqa: PLR2004
        assert include_anomalous
        self.attempts += 1
        return self.pages[cursor]

    async def pools_multi(self, network: str, addresses: Sequence[str], /) -> tuple[PoolSnapshot, ...]:
        assert network == "solana"
        self.attempts += 1
        return tuple(snapshot for snapshot in self.snapshots if snapshot.ref.address in addresses)


def real_cohort() -> Cohort:
    return replace(
        wallet_cohort([[1] * 10]),
        provenance=Provenance(
            False, "coingecko", None, {"wallet_pool_mints": '{"pool-0":"base"}'}, "coingecko", acquired_at_unix=3000
        ),
    )


def test_cursor_budget_reports_partial_tape_and_deduplicates() -> None:
    buy = swap(301, 1)
    sell = swap(901, 1, buy=False)
    tape = Tape({None: CursorPage((buy,), "first"), "first": CursorPage((buy, sell), "last")})
    cap = 2
    report = asyncio.run(audit_wallet(ADDRESS, 2, real_cohort(), tape, cap, lambda: 3100))
    assert tape.attempts == report.coingecko_http_attempts == cap
    assert (report.coverage.total_swaps, report.evidence.used) == (2, 1)
    assert report.incomplete
    assert "incomplete" in (report.statistics.verdict.reason or "").lower()


def test_explicit_last_cursor_at_cap_is_complete() -> None:
    tape = Tape({None: CursorPage((swap(301, 1),), None)})
    report = asyncio.run(audit_wallet(ADDRESS, 1, real_cohort(), tape, 1, lambda: 3100))
    assert not report.incomplete
    assert report.censored == 1


def test_legacy_cohort_uses_budgeted_mint_lookup() -> None:
    current = real_cohort()
    cohort = replace(current, provenance=replace(current.provenance, fingerprint="", params={}))
    pages = {None: CursorPage((swap(901, 1, buy=False), swap(301, 1)))}
    pool = PoolRef("solana", "pool-0", "pumpswap", WSOL_MINT, "base", datetime.fromtimestamp(300, UTC))
    report = asyncio.run(audit_wallet(ADDRESS, 1, cohort, Tape(pages, (PoolSnapshot(pool),)), 2, lambda: 3100))
    assert not report.incomplete
    assert (report.coingecko_http_attempts, report.coverage.cohort_swaps, report.evidence.used) == (2, 2, 1)
    limited = asyncio.run(audit_wallet(ADDRESS, 1, cohort, Tape(pages, (PoolSnapshot(pool),)), 1, lambda: 3100))
    assert limited.incomplete
    assert limited.coingecko_http_attempts == 1
    assert limited.coverage.cohort_swaps == 0


def test_unresolved_swap_contributes_known_sol_to_flagged_coverage() -> None:
    trades = [swap(301, 1, sol=10), swap(901, 1, buy=False, sol=10)]
    trades.append(replace(swap(1201, 1, pool="outside", sol=100), to_token_address=None))
    report = asyncio.run(
        audit_wallet(ADDRESS, 1, real_cohort(), Tape({None: CursorPage(tuple(trades))}), 2, lambda: 3100)
    )
    assert (report.coverage.cohort_sol, report.coverage.total_sol) == (20, 120)
    assert report.coverage.share == 1 / 6
    assert report.coverage.unresolved_swaps == 1
    assert report.incomplete


def test_disposition_effect_requires_the_cutoff_settlement_to_confirm_the_edge() -> None:
    fixture = wallet_cohort([[1, 1, 1.5, 1.5]] * 16 + [[1, 1, 0.5, 0.5]] * 16)
    opens = fixture.close[:, [0, 0, 1, 2]]
    mints = json.dumps(dict.fromkeys(fixture.pool_ids, "base"))
    cohort = replace(
        fixture,
        open=opens,
        low=np.minimum(opens, fixture.close),
        high=np.maximum(opens, fixture.close),
        provenance=replace(real_cohort().provenance, fingerprint="", params={"wallet_pool_mints": mints}),
    )
    tape = Tape(
        {
            None: CursorPage(
                tuple(swap(10, 1, pool=pool) for pool in fixture.pool_ids)
                + tuple(swap(610, 1, buy=False, pool=pool) for pool in fixture.pool_ids[:16])
            )
        }
    )
    report = asyncio.run(audit_wallet(ADDRESS, 1, cohort, tape, 2, lambda: 3100))
    assert (report.evidence.used, report.censored, report.settled_evidence.used) == (16, 16, 32)
    alpha = 0.05
    assert report.statistics.adjusted_p_value is not None
    assert report.statistics.adjusted_p_value <= alpha
    assert report.settled_statistics.adjusted_p_value is not None
    assert report.settled_statistics.adjusted_p_value > alpha
    assert report.settled_evidence.t_obs is not None
    assert report.settled_evidence.t_obs < 0
    assert report.statistics.verdict.status == "inconclusive"
    assert report.statistics.verdict.reason == "conclusion depends on unrealized positions"
    k = 2
    assert report.for_k(k).settled_statistics.k == k
