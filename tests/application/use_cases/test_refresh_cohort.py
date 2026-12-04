import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from placebo.application.use_cases.build_cohort import (
    DEFAULT_HORIZON,
    CohortBuild,
    CohortCoverage,
    CohortWindow,
    ListingCoverage,
)
from placebo.application.use_cases.refresh_cohort import (
    PURGE_INTERVAL_SECONDS,
    RefreshBudget,
    RefreshPolicy,
    RefreshStatus,
    purge_hourly,
    refresh_cohort,
)
from placebo.application.use_cases.scan_migrations import MigrationScan
from placebo.domain.cohort.builder import assemble_cohort
from placebo.domain.cohort.model import Cohort, Provenance
from placebo.domain.errors import UpstreamError
from placebo.domain.market.models import ApiUsageSnapshot

NOW = datetime(2026, 12, 4, 12, 17, 47, tzinfo=UTC)
POLICY = RefreshPolicy()


class Ports:
    def __init__(self) -> None:
        self.origins: list[float] = []
        self.now = NOW.timestamp()
        self.remaining: int | None = 80_000
        self.usage_reads = 0
        self.builds: list[tuple[CohortWindow, int]] = []
        self.failure = ""
        self.build_seconds = 0
        self.budget: RefreshBudget | None = None
        self.states: list[tuple[RefreshStatus, float, str | None]] = []

    def read_budget(self) -> RefreshBudget | None:
        return self.budget

    def save_budget(self, budget: RefreshBudget) -> None:
        self.budget = budget

    def set_state(self, status: RefreshStatus, now: float, reason: str | None = None) -> None:
        self.states.append((status, now, reason))

    def clock(self) -> float:
        return self.now

    def newest_origin(self) -> float | None:
        return max(self.origins, default=None)

    async def api_usage(self) -> ApiUsageSnapshot:
        self.usage_reads += 1
        reported = self.remaining
        if self.remaining is not None:
            self.remaining -= 1
        return ApiUsageSnapshot(current_remaining_monthly_calls=reported)

    async def build(self, window: CohortWindow, *, max_calls: int) -> CohortBuild:
        self.builds.append((window, max_calls))
        acquired = self.now
        self.now += self.build_seconds
        spent = min(max_calls, 2)
        assert self.remaining is not None
        self.remaining -= spent
        if self.failure == "upstream":
            raise UpstreamError("fake API failure")
        scan = MigrationScan((), 0, 0, 0, 0, 0, 0, self.failure != "incomplete", (), None, ())
        listing = ListingCoverage((), (), (), (), 0, 0, ())
        report = CohortCoverage(scan, (), (), (), (), (), listing, spent, 1, acquired)
        if not report.complete:
            return CohortBuild(None, report)
        return CohortBuild(
            assemble_cohort(
                (),
                t0_unix=int(window.t0.timestamp()),
                cutoff_unix=int(window.t_end.timestamp()),
                provenance=Provenance(False, "test-fixture", None, {}, "coingecko", acquired_at_unix=acquired),
            ),
            report,
        )

    def publish(self, cohort: Cohort) -> None:
        if self.failure == "save":
            raise OSError("fake disk failure")
        assert cohort.provenance.acquired_at_unix is not None
        self.origins.append(cohort.provenance.acquired_at_unix)


def test_window_leaves_the_full_horizon_at_the_exclusive_bound() -> None:
    for now, expected_cutoff in [
        (NOW, datetime(2026, 12, 4, 12, tzinfo=UTC)),
        (NOW - timedelta(minutes=3), datetime(2026, 12, 4, 11, 55, tzinfo=UTC)),
    ]:
        window = POLICY.window(now.timestamp())
        assert window.t_end == expected_cutoff
        assert window.end == expected_cutoff - DEFAULT_HORIZON
        assert window.start == window.end - timedelta(days=3)


def test_checks_at_twenty_hours_and_keeps_both_archives() -> None:
    ports = Ports()
    old = ports.now - POLICY.refresh_after_seconds + 1
    ports.origins.append(old)
    outcome = asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    assert outcome.check_again_in == 1
    assert not ports.usage_reads
    ports.now += 1
    outcome = asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    assert outcome.check_again_in == POLICY.refresh_after_seconds
    assert ports.usage_reads == 1
    assert ports.builds == [(POLICY.window(ports.now), POLICY.max_calls - 1)]
    assert ports.origins == [old, ports.now]


@pytest.mark.parametrize("remaining", [None, 59_999, 60_000])
def test_skips_when_the_reserve_would_be_spent(remaining: int | None, caplog: pytest.LogCaptureFixture) -> None:
    ports = Ports()
    ports.remaining = remaining
    with caplog.at_level("INFO"):
        outcome = asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    next_month = datetime(2027, 1, 1, tzinfo=UTC).timestamp()
    expected = POLICY.retry_seconds if remaining is None else next_month - ports.now
    assert outcome.check_again_in == expected
    assert not outcome.failed
    assert ports.usage_reads == 1
    assert not ports.builds
    assert "Cohort refresh skipped" in caplog.text
    if remaining is not None:
        ports.now += POLICY.retry_seconds
        assert asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock)).check_again_in == next_month - ports.now
        assert ports.usage_reads == 1
        assert ports.remaining == remaining - 1
        ports.now = next_month
        ports.remaining = 80_000
        asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
        assert ports.usage_reads == 2  # noqa: PLR2004
        assert ports.origins


def test_empty_store_builds_immediately_within_budget() -> None:
    ports = Ports()
    spare_calls = 500
    ports.remaining = POLICY.reserve_calls + spare_calls
    asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    assert ports.builds == [(POLICY.window(ports.now), spare_calls - 1)]
    assert ports.origins == [ports.now]


@pytest.mark.parametrize("failure", ["upstream", "incomplete", "save"])
def test_failed_build_preserves_previous_archive(failure: str) -> None:
    ports = Ports()
    ports.failure = failure
    old = ports.now - POLICY.refresh_after_seconds
    ports.origins.append(old)
    outcome = asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    assert outcome.failed
    assert outcome.check_again_in == POLICY.retry_seconds
    assert ports.origins == [old]


def test_a_successful_23_hour_50_minute_build_checks_again_immediately() -> None:
    ports = Ports()
    ports.build_seconds = 23 * 3600 + 50 * 60
    outcome = asyncio.run(refresh_cohort(ports, POLICY, clock=ports.clock))
    assert outcome.check_again_in == 0
    assert not outcome.failed
    assert ports.origins == [NOW.timestamp()]


def test_purge_runs_at_startup_and_hourly_even_after_a_failure() -> None:
    now = 0.0
    purges: list[float] = []

    def clock() -> float:
        return now

    def purge() -> tuple[int, int]:
        nonlocal now
        purges.append(now)
        now += 45
        if len(purges) == 1:
            raise OSError("fake purge failure")
        return (1, 0)

    def wait(seconds: float) -> bool:
        nonlocal now
        now_at_stop = 3 * PURGE_INTERVAL_SECONDS
        now += seconds
        return now >= now_at_stop

    purge_hourly(purge, wait, clock=clock)
    assert purges == [0, PURGE_INTERVAL_SECONDS, 2 * PURGE_INTERVAL_SECONDS]
