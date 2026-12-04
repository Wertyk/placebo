import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Event
from typing import Never

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import CohortWindow
from placebo.application.use_cases.refresh_cohort import PURGE_INTERVAL_SECONDS, RefreshPolicy
from placebo.domain.market.models import ApiUsageSnapshot
from placebo.interfaces.cli.main import app

POLICY = RefreshPolicy()


@pytest.mark.parametrize("setting", ["PLACEBO_COHORT_REFRESH_AFTER_SECONDS", "COINGECKO_RPM"])
def test_invalid_build_settings_keep_hourly_housekeeping(
    setting: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv(setting, "0" if setting == "COINGECKO_RPM" else "86400")
    purges: list[Path] = []
    waits: list[float] = []

    class FastStop(Event):
        def wait(self, timeout: float | None = None) -> bool:
            if timeout is None:
                assert super().wait(timeout=5)
                return True
            waits.append(timeout)
            return self.is_set()

    stop = FastStop()

    def purge(directory: Path) -> tuple[int, int]:
        purges.append(directory)
        if len(purges) == 2:  # noqa: PLR2004
            stop.set()
        return (0, 0)

    monkeypatch.setattr(bootstrap, "purge_market_cache", purge)
    monkeypatch.setattr(bootstrap, "monotonic", lambda: 0.0)
    monkeypatch.setattr(bootstrap, "Event", lambda: stop)
    assert bootstrap.run_cohort_refresh(once=False)
    assert purges == [tmp_path, tmp_path]
    assert waits == [PURGE_INTERVAL_SECONDS, PURGE_INTERVAL_SECONDS]
    assert "Cohort builds disabled" in caplog.text
    status = json.loads((tmp_path / "cohort-refresh-status.json").read_text())
    assert status["status"] == "disabled"
    assert setting in status["reason"]


class SimulatedCrash(BaseException):
    pass


class Quota:
    def __init__(self) -> None:
        self.remaining = 60_501
        self.probes = 0
        self.budgets: list[int] = []
        self.now = datetime(2026, 12, 4, tzinfo=UTC).timestamp()
        self.entered = Event()
        self.release = Event()

    async def probe(self) -> ApiUsageSnapshot:
        balance = self.remaining
        self.remaining -= 1
        self.probes += 1
        return ApiUsageSnapshot(current_remaining_monthly_calls=balance)

    async def crash(self, _window: CohortWindow, *, max_calls: int) -> Never:
        self.budgets.append(max_calls)
        self.remaining -= max_calls
        self.entered.set()
        assert self.release.wait(timeout=5)
        raise SimulatedCrash


@pytest.fixture
def quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Quota:
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("COINGECKO_API_KEY", "synthetic-test-value")
    monkeypatch.setenv("COINGECKO_CACHE_MODE", "live")
    monkeypatch.setenv("PLACEBO_COHORT_RESERVE_CALLS", "60000")
    quota = Quota()
    monkeypatch.setattr(bootstrap, "time", lambda: quota.now)
    monkeypatch.setattr(bootstrap._DailyCohortPorts, "api_usage", quota.probe)
    monkeypatch.setattr(bootstrap._DailyCohortPorts, "build", quota.crash)
    return quota


def test_two_refreshers_cannot_spend_the_same_500_499_headroom(quota: Quota, tmp_path: Path) -> None:
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(bootstrap.run_cohort_refresh, once=True)
        try:
            assert quota.entered.wait(timeout=5)
            with (tmp_path / ".cohort-refresh.lock").open("rb") as lock, pytest.raises(BlockingIOError):
                flock(lock, LOCK_EX | LOCK_NB)
            second = workers.submit(bootstrap.run_cohort_refresh, once=True)
        finally:
            quota.release.set()
        with pytest.raises(SimulatedCrash):
            first.result(timeout=5)
        assert second.result(timeout=5)
    assert quota.budgets == [500]
    assert quota.probes == 1
    assert quota.remaining == POLICY.reserve_calls


def test_crash_reuses_persisted_allowance_deadline_until_operator_reset(quota: Quota, tmp_path: Path) -> None:
    quota.remaining = 80_000
    quota.release.set()
    with pytest.raises(SimulatedCrash):
        bootstrap.run_cohort_refresh(once=True)
    checkpoint = json.loads((tmp_path / "cohort-refresh-budget.json").read_text())
    assert checkpoint["allowance"] == POLICY.max_calls
    assert checkpoint["next_eligible_at"] == quota.now + POLICY.retry_seconds
    state = tmp_path / "cohort-refresh-status.json"
    assert json.loads(state.read_text()) == {"status": "building", "updated_at": quota.now, "reason": None}
    quota.now += 61
    assert bootstrap.run_cohort_refresh(once=True)
    assert json.loads(state.read_text())["reason"] == "interrupted build"
    assert quota.probes == 1
    assert quota.budgets == [POLICY.max_calls - 1]

    reset = CliRunner().invoke(app, ["cohort", "refresh", "--reset-budget"])
    assert reset.exit_code == 0, reset.output
    assert quota.probes == 1
    with pytest.raises(SimulatedCrash):
        bootstrap.run_cohort_refresh(once=True)
    assert quota.probes == 2  # noqa: PLR2004


def test_reset_does_not_change_disabled_refresher_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("COINGECKO_CACHE_MODE", "replay")
    assert bootstrap.run_cohort_refresh(once=True)
    state = tmp_path / "cohort-refresh-status.json"
    disabled = state.read_bytes()
    result = CliRunner().invoke(app, ["cohort", "refresh", "--reset-budget"])
    assert result.exit_code == 0, result.output
    assert state.read_bytes() == disabled
