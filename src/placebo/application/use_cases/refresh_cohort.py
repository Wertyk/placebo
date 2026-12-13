"""Schedule publication of fresh CoinGecko cohorts and purge expired data."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol

from placebo.application.ports import ApiUsage
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.build_cohort import DEFAULT_HORIZON, CohortBuild, CohortWindow
from placebo.domain.cohort.model import BAR_SECONDS, COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort
from placebo.domain.errors import PlaceboError

_LOG = logging.getLogger(__name__)
PURGE_INTERVAL_SECONDS = 300


@dataclass(frozen=True, slots=True)
class RefreshPolicy:
    start_days: int | None = None
    end_days: int | None = None
    cutoff_lag_seconds: int = 900
    refresh_after_seconds: int = 20 * 3600
    retry_seconds: int = 30 * 60
    reserve_calls: int = 60_000
    max_calls: int = 12_000

    def window(self, now: float) -> CohortWindow:
        cutoff = datetime.fromtimestamp((now - self.cutoff_lag_seconds) // BAR_SECONDS * BAR_SECONDS, UTC)
        end = cutoff - (DEFAULT_HORIZON if self.end_days is None else timedelta(days=self.end_days))
        start = end - timedelta(days=3) if self.start_days is None else cutoff - timedelta(days=self.start_days)
        return CohortWindow(start, end, cutoff)


type RefreshStatus = Literal["building", "idle", "skipped", "disabled", "failed"]


@dataclass(frozen=True, slots=True)
class RefreshState:
    status: RefreshStatus
    updated_at: float
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RefreshBudget:
    allowance: int
    next_eligible_at: float
    reserve_reached: bool = False
    remaining_monthly_calls: int | None = None
    balance_checked_at: float | None = None


class RefreshPorts(ApiUsage, Protocol):
    def newest_origin(self) -> float | None: ...
    async def build(self, window: CohortWindow, *, max_calls: int) -> CohortBuild: ...
    def publish(self, cohort: Cohort) -> None: ...
    def read_budget(self) -> RefreshBudget | None: ...
    def save_budget(self, budget: RefreshBudget) -> None: ...
    def set_state(self, status: RefreshStatus, now: float, reason: str | None = None) -> None: ...


@dataclass(frozen=True, slots=True)
class RefreshOutcome:
    check_again_in: float
    failed: bool = False
    budget_paused: bool = False


def _next_month(now: float) -> float:
    month = datetime.fromtimestamp(now, UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (month + timedelta(days=32)).replace(day=1).timestamp()


async def refresh_cohort(ports: RefreshPorts, policy: RefreshPolicy, *, clock: Callable[[], float]) -> RefreshOutcome:
    """Run one scheduled check while the caller holds the shared refresh lock."""
    try:
        origin = ports.newest_origin()
        now = clock()
        if origin is not None and (delay := origin + policy.refresh_after_seconds - now) > 0:
            ports.set_state("idle", now)
            return RefreshOutcome(delay)

        checkpoint = ports.read_budget()
        if checkpoint is not None and (delay := checkpoint.next_eligible_at - now) > 0:
            if checkpoint.reserve_reached:
                ports.set_state("skipped", now, "reserve")
            return RefreshOutcome(delay, budget_paused=checkpoint.reserve_reached)

        return await _attempt_refresh(ports, policy, clock, origin)
    except _REFRESH_ERRORS as error:
        reason = str(error) if isinstance(error, _RejectedCohortError) else type(error).__name__
        ports.set_state("failed", clock(), reason)
        _LOG.warning("Cohort refresh failed (%s): retry in %d seconds", reason, policy.retry_seconds)
        return RefreshOutcome(policy.retry_seconds, failed=True)


class _RejectedCohortError(ValueError):
    """A fixed diagnostic safe for the status file."""


_REFRESH_ERRORS = (PlaceboError, OnchainReadError, OSError, ValueError)


async def _attempt_refresh(
    ports: RefreshPorts, policy: RefreshPolicy, clock: Callable[[], float], origin: float | None
) -> RefreshOutcome:
    # An interrupted check has already spent up to one call before it can record the balance.
    started_at = clock()
    checkpoint = RefreshBudget(1, started_at + policy.retry_seconds)
    ports.save_budget(checkpoint)
    try:
        remaining = (await ports.api_usage()).current_remaining_monthly_calls
        checked_at = clock()
        # Charge /key even if the returned snapshot was taken before the probe was debited.
        headroom = remaining - 1 - policy.reserve_calls if remaining is not None else None
        renewal = _next_month(started_at)
        if headroom is not None and headroom <= 0:
            checkpoint = RefreshBudget(1, renewal, True, max(0, headroom + policy.reserve_calls), started_at)
            ports.save_budget(checkpoint)
            ports.set_state("skipped", checked_at, "reserve")
            _LOG.info("Cohort refresh skipped: monthly reserve reached")
            return RefreshOutcome(max(0, renewal - checked_at), budget_paused=True)
        if headroom is None or policy.max_calls == 1:
            reason = "balance unavailable" if headroom is None else "attempt cap"
            ports.save_budget(
                RefreshBudget(
                    1,
                    checked_at + policy.retry_seconds,
                    remaining_monthly_calls=None if remaining is None else remaining - 1,
                    balance_checked_at=started_at,
                )
            )
            ports.set_state("skipped", checked_at, reason)
            _LOG.info("Cohort refresh skipped: %s", reason)
            return RefreshOutcome(policy.retry_seconds)

        max_calls = min(policy.max_calls - 1, headroom)
        # If this grant could reach the reserve, assume it did until actual spending is known.
        exhausting = max_calls == headroom
        checkpoint = RefreshBudget(
            max_calls + 1,
            renewal if exhausting else checked_at + policy.retry_seconds,
            exhausting,
            headroom + policy.reserve_calls - max_calls,
            started_at,
        )
        ports.save_budget(checkpoint)
        ports.set_state("building", checked_at)
        _LOG.info("Cohort build starting: remaining monthly calls=%d, max build calls=%d", remaining, max_calls)
        result = await ports.build(policy.window(checked_at), max_calls=max_calls)
        used = result.report.api_calls
        exhausted = used >= headroom
        checkpoint = replace(
            checkpoint,
            reserve_reached=exhausted,
            remaining_monthly_calls=max(0, headroom + policy.reserve_calls - used),
        )
        _LOG.info("Cohort build estimated remaining monthly calls=%d", max(0, headroom + policy.reserve_calls - used))
        acquired = _publish(ports, result, origin, now=clock())
        finished_at = clock()
        ports.save_budget(replace(checkpoint, next_eligible_at=renewal if exhausted else finished_at))
        ports.set_state("idle", finished_at)
        _LOG.info("Cohort build published")
        return RefreshOutcome(max(0, acquired + policy.refresh_after_seconds - finished_at))
    except _REFRESH_ERRORS:
        if not checkpoint.reserve_reached:
            checkpoint = replace(checkpoint, next_eligible_at=clock() + policy.retry_seconds)
        ports.save_budget(checkpoint)
        raise


def _publish(ports: RefreshPorts, result: CohortBuild, origin: float | None, *, now: float) -> float:
    if result.report.exclusion_gap is not None:
        raise _RejectedCohortError(result.report.exclusion_gap)
    if result.cohort is None or not result.report.complete:
        raise _RejectedCohortError("incomplete cohort")
    acquired = result.cohort.provenance.acquired_at_unix
    if not result.cohort.provenance.is_coingecko or acquired is None:
        raise _RejectedCohortError("missing CoinGecko acquisition origin")
    fresh = 0 <= now - acquired < COINGECKO_COHORT_MAX_AGE_SECONDS
    if not fresh or (origin is not None and acquired <= origin):
        raise _RejectedCohortError("cohort has no fresher usable data")
    ports.publish(result.cohort)
    return acquired


def purge_expired(purge: Callable[[], tuple[int, int]]) -> bool:
    try:
        archives, responses = purge()
    except (OSError, ValueError) as error:
        _LOG.warning("Expired market-data purge failed (%s)", type(error).__name__)
        return False
    level = logging.INFO if archives or responses else logging.DEBUG
    _LOG.log(level, "Expired market-data purge: archives=%d, responses=%d", archives, responses)
    return True


def purge_periodically(
    purge: Callable[[], tuple[int, int]], wait_until_stopped: Callable[[float], bool], *, clock: Callable[[], float]
) -> None:
    """Run on startup and every five minutes, even during a build."""
    while True:
        next_purge = clock() + PURGE_INTERVAL_SECONDS
        purge_expired(purge)
        if wait_until_stopped(max(0, next_purge - clock())):
            return
