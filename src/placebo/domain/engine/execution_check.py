"""Bar-open prediction errors against the first in-bar buy, in basis points."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal

type SampleStatus = Literal[
    "verified",
    "no_tape",
    "ambiguous",
    "incomplete",
    "unreadable",
    "undecodable",
    "token_mismatch",
    "rpc_budget_exhausted",
]

NO_VERIFIED_BUYS = "No samples verified on-chain for this window"


@dataclass(frozen=True, slots=True)
class TapeSolMatches:
    gross: int
    curve: int
    curve_plus_lp_fee: int
    none: int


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
    n_no_tape: int
    n_ambiguous: int
    n_incomplete: int
    n_unreadable: int
    n_undecodable: int
    n_token_mismatch: int
    n_rpc_budget_exhausted: int
    coverage: float
    denominator: str
    gross_price_error_bp: ErrorStatistics | None
    curve_price_error_bp: ErrorStatistics | None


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
    denominator = (
        f"{n_verified} verified on-chain of {n_sampled} sampled model-accepted entries "
        f"({n_slippage_rejected} entries rejected by the slippage limit were not sampled)"
    )
    return ExecutionSummary(
        status="verified" if n_verified else "not_verified",
        message=None if n_verified else NO_VERIFIED_BUYS,
        n_sampled=n_sampled,
        n_verified=n_verified,
        n_slippage_rejected=n_slippage_rejected,
        n_no_tape=statuses.count("no_tape"),
        n_ambiguous=statuses.count("ambiguous"),
        n_incomplete=statuses.count("incomplete"),
        n_unreadable=statuses.count("unreadable"),
        n_undecodable=statuses.count("undecodable"),
        n_token_mismatch=statuses.count("token_mismatch"),
        n_rpc_budget_exhausted=statuses.count("rpc_budget_exhausted"),
        coverage=n_verified / n_sampled if n_sampled else 0.0,
        denominator=denominator,
        gross_price_error_bp=error_statistics([gross for gross, _ in errors]),
        curve_price_error_bp=error_statistics([curve for _, curve in errors]),
    )
