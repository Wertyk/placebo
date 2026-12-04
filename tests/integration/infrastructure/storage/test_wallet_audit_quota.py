from datetime import UTC, datetime
from pathlib import Path

import pytest

from placebo.application.use_cases.refresh_cohort import RefreshBudget
from placebo.infrastructure.storage.cohort_refresh_state import CohortRefreshStorage
from placebo.infrastructure.storage.wallet_audit_quota import WalletAuditQuota, WalletQuotaError

NOW = datetime(2026, 12, 4, tzinfo=UTC).timestamp()
RESERVE = 60_000


def test_daily_attempts_and_audits_survive_restarts(tmp_path: Path) -> None:
    now = NOW

    def quota() -> WalletAuditQuota:
        return WalletAuditQuota(tmp_path, lambda: now, daily_calls=2, reserve=RESERVE)

    CohortRefreshStorage(tmp_path).save_budget(RefreshBudget(1, NOW, False, 120_000, NOW))
    quota().charge_attempt()
    quota().charge_attempt()
    with pytest.raises(WalletQuotaError, match="daily CoinGecko"):
        quota().admit(cached=False)
    for _ in range(100):
        quota().admit(cached=True)
    with pytest.raises(WalletQuotaError, match="daily wallet audit"):
        quota().admit(cached=True)
    now += 86_400
    quota().admit(cached=False)
    quota().charge_attempt()


def test_monthly_gate_refuses_cache_too_and_debits_post_checkpoint_attempts(tmp_path: Path) -> None:
    storage = CohortRefreshStorage(tmp_path)
    quota = WalletAuditQuota(tmp_path, lambda: NOW, daily_calls=1_000, reserve=RESERVE)
    with pytest.raises(WalletQuotaError, match="monthly"):
        quota.admit(cached=True)
    storage.save_budget(RefreshBudget(1, NOW, False, RESERVE + 19_999, NOW))
    with pytest.raises(WalletQuotaError, match="monthly"):
        quota.admit(cached=False)
    storage.save_budget(RefreshBudget(1, NOW, False, RESERVE + 20_000, NOW))
    quota.admit(cached=False)
    quota.charge_attempt()
    with pytest.raises(WalletQuotaError, match="monthly"):
        quota.admit(cached=True)


def test_outstanding_attempt_survives_80001_balance_snapshot(tmp_path: Path) -> None:
    storage = CohortRefreshStorage(tmp_path)
    now = [NOW + 1]
    quota = WalletAuditQuota(tmp_path, lambda: now[0], daily_calls=1_000, reserve=RESERVE)
    storage.save_budget(RefreshBudget(1, NOW, False, 80_001, NOW))
    confirm = quota.charge_attempt()
    now[0] += 1
    storage.save_budget(RefreshBudget(1, now[0], False, 80_000, now[0]))
    now[0] += 1
    with pytest.raises(WalletQuotaError, match="monthly"):
        quota.admit(cached=False)
    confirm()
    with pytest.raises(WalletQuotaError, match="monthly"):
        quota.charge_attempt()
    now[0] += 1
    storage.save_budget(RefreshBudget(1, now[0], False, 80_000, now[0]))
    quota.admit(cached=False)
