"""Bar-open prediction errors against the first in-bar buy, in basis points."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal

type TapeConvention = Literal["gross_wallet_spend", "curve_input"]
type SampleStatus = Literal["verified", "no_tape", "ambiguous", "incomplete", "unverified"]

CALIBRATION_FAILED = "not verified: tape fee convention could not be reconciled"
NO_VERIFIED_TAPE = "Bar-open prediction error against the first in-bar buy was not verified for this window"


@dataclass(frozen=True, slots=True)
class Calibration:
    convention: TapeConvention | None
    n_matched: int
    n_read: int


@dataclass(frozen=True, slots=True)
class ErrorStatistics:
    median_abs_bp: float
    p90_abs_bp: float
    bias_bp: float


@dataclass(frozen=True, slots=True)
class ExecutionSummary:
    status: Literal["verified", "not_verified"]
    message: str | None
    n_sampled: int
    n_verified: int
    n_slippage_rejected: int
    n_ambiguous: int
    n_incomplete: int
    coverage: float
    denominator: str
    bar_open_vs_first_in_bar_buy_error_bp: ErrorStatistics | None
    one_sol_bar_open_vs_first_in_bar_buy_error_bp: ErrorStatistics | None


def price_error_bp(model: float, actual: float) -> float:
    if not (isfinite(model) and model > 0.0 and isfinite(actual) and actual > 0.0):
        raise ValueError("execution prices must be finite and positive")
    result = 10_000 * (model - actual) / actual
    if not isfinite(result):
        raise ValueError("execution error must be finite")
    return result


def error_statistics(errors_bp: Sequence[float]) -> ErrorStatistics | None:
    """Use the ordinary median, and select P90 at rank ceil(0.90*n) of the sorted absolute errors."""
    if not errors_bp:
        return None
    absolute = sorted(map(abs, errors_bp))
    rank = (9 * len(absolute) + 9) // 10
    return ErrorStatistics(median(absolute), absolute[rank - 1], median(errors_bp))


def summarize_errors(
    statuses: Sequence[SampleStatus], errors: Sequence[tuple[float, float]], n_slippage_rejected: int
) -> ExecutionSummary:
    n_sampled, n_verified = len(statuses), len(errors)
    message = None
    if not n_verified:
        message = CALIBRATION_FAILED if "unverified" in statuses else NO_VERIFIED_TAPE
    denominator = (
        f"{n_verified} verified of {n_sampled} sampled model-accepted entries "
        f"({n_slippage_rejected} entries rejected by the slippage limit were not sampled)"
    )
    return ExecutionSummary(
        status="verified" if n_verified else "not_verified",
        message=message,
        n_sampled=n_sampled,
        n_verified=n_verified,
        n_slippage_rejected=n_slippage_rejected,
        n_ambiguous=statuses.count("ambiguous"),
        n_incomplete=statuses.count("incomplete"),
        coverage=n_verified / n_sampled if n_sampled else 0.0,
        denominator=denominator,
        bar_open_vs_first_in_bar_buy_error_bp=error_statistics([error for error, _ in errors]),
        one_sol_bar_open_vs_first_in_bar_buy_error_bp=error_statistics([naive for _, naive in errors]),
    )
