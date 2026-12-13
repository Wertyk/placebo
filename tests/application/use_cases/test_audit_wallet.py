import asyncio
import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import numpy as np
import pytest

from placebo.application.use_cases import audit_wallet as wallet_use_case
from placebo.application.use_cases.audit_wallet import NO_DAILY_COHORT, audit_wallet
from placebo.domain.cohort.model import COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort, Provenance
from placebo.domain.market.models import CursorPage, PoolRef, PoolSnapshot, WalletTrade
from placebo.domain.universe.migration import WSOL_MINT
from placebo.domain.wallet import audit as wallet_model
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


@pytest.mark.parametrize("final_bar_sales", [False, True], ids=["open", "sold-at-910"])
def test_disposition_effect_requires_the_cutoff_settlement_to_confirm_the_edge(final_bar_sales: bool) -> None:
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
    trades = [swap(10, 1, pool=pool) for pool in fixture.pool_ids]
    trades.extend(swap(610, 1, buy=False, pool=pool) for pool in fixture.pool_ids[:16])
    if final_bar_sales:
        trades.extend(swap(910, 1, buy=False, pool=pool) for pool in fixture.pool_ids[16:])
    tape = Tape({None: CursorPage(tuple(trades))})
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


@pytest.mark.parametrize("delayed_attempt", [1, 2], ids=["trade-page", "pool-metadata"])
def test_wallet_audit_rechecks_expiry_after_network_wait(delayed_attempt: int) -> None:
    current = real_cohort()
    acquired = 3000
    cohort = replace(current, provenance=replace(current.provenance, fingerprint="", params={}))
    pool = PoolRef("solana", "pool-0", "pumpswap", WSOL_MINT, "base", datetime.fromtimestamp(300, UTC))
    tape = Tape({None: CursorPage((swap(301, 1), swap(901, 1, buy=False)))}, (PoolSnapshot(pool),))
    deadline = acquired + COINGECKO_COHORT_MAX_AGE_SECONDS

    def clock() -> float:
        return deadline + 1 if tape.task_attempts >= delayed_attempt else deadline - 1

    with pytest.raises(ValueError, match=NO_DAILY_COHORT):
        asyncio.run(audit_wallet(ADDRESS, 1, cohort, tape, 2, clock))


@pytest.mark.parametrize("expire_during", ["pricing", "statistics"])
def test_wallet_audit_rejects_archive_expiring_before_report(
    expire_during: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = real_cohort()
    tape = Tape({None: CursorPage((swap(301, 1), swap(901, 1, buy=False), swap(1201, 1), swap(1801, 1, buy=False)))})
    group = Mock(wraps=wallet_model._group)
    statistics = Mock(wraps=wallet_use_case.confirmed_wallet_statistics)
    monkeypatch.setattr(wallet_model, "_group", group)
    monkeypatch.setattr(wallet_use_case, "confirmed_wallet_statistics", statistics)
    deadline = 3000 + COINGECKO_COHORT_MAX_AGE_SECONDS

    def clock() -> float:
        trigger = group if expire_during == "pricing" else statistics
        return deadline + 1 if trigger.called else deadline - 1

    with pytest.raises(ValueError, match=NO_DAILY_COHORT):
        asyncio.run(audit_wallet(ADDRESS, 1, cohort, tape, 2, clock))
    assert group.call_count == (1 if expire_during == "pricing" else 2)
