"""Per-period Sharpe estimates and probabilistic and deflated Sharpe ratios."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import variance
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr, ndtri

from placebo.domain.stats._arrays import centered_pnl, finite_pnl

_MAX_ABS_SKEWNESS = 5.0
_MAX_RAW_KURTOSIS = 20.0
_MIN_PERIODS = 2
type SharpeStatus = Literal[
    "ok", "undefined_sharpe", "undefined_variance", "insufficient_trial_sharpes", "incomplete_trial_panel"
]


@dataclass(frozen=True, slots=True)
class SharpeMoments:
    """Sample Sharpe and standardized central moments, including raw kurtosis."""

    n_periods: int
    sharpe: float
    skewness: float
    kurtosis: float
    degenerate: bool = False


@dataclass(frozen=True, slots=True)
class SharpeResult:
    probability: float | None
    benchmark: float | None
    moments_unstable: bool
    status: SharpeStatus = "ok"


def sample_moments(pnl: ArrayLike) -> SharpeMoments:
    """Summarize one finite 1-D PnL series on its original period grid."""
    values = finite_pnl(pnl, ndim=1)
    n_periods = values.size
    if n_periods < _MIN_PERIODS or np.all(values == values[0]):
        return SharpeMoments(n_periods, 0.0, 0.0, 3.0, degenerate=True)

    centered, mean = centered_pnl(values)
    sum_squares = math.fsum(centered**2)
    population_std = math.sqrt(sum_squares / n_periods)
    standardized = centered / population_std
    sharpe = mean / math.sqrt(sum_squares / (n_periods - 1))
    skewness = math.fsum(standardized**3) / n_periods
    kurtosis = max(math.fsum(standardized**4) / n_periods, 1.0 + skewness**2)
    return SharpeMoments(n_periods, sharpe, skewness, kurtosis)


def probabilistic_sharpe_ratio(moments: SharpeMoments, *, benchmark: float = 0.0) -> SharpeResult:
    """Estimate the probability of exceeding the supplied per-period Sharpe benchmark."""
    if not math.isfinite(benchmark):
        raise ValueError("benchmark must be finite")

    sharpe, skewness, kurtosis = moments.sharpe, moments.skewness, moments.kurtosis
    if not _has_sharpe(moments):
        return SharpeResult(None, benchmark, moments_unstable=True, status="undefined_sharpe")
    if not math.isfinite(skewness) or not math.isfinite(kurtosis):
        return SharpeResult(None, benchmark, moments_unstable=True, status="undefined_variance")

    # Bailey & López de Prado (2014), Eq. (2), completed to a square using Pearson's moment bound.
    lower_bound = 1.0 + skewness * skewness
    excess_above_bound = max(kurtosis - lower_bound, 0.0)
    half_sharpe = sharpe / 2.0
    denominator = math.hypot(1.0 - skewness * half_sharpe, math.sqrt(excess_above_bound) * half_sharpe)
    if denominator == 0.0 or not math.isfinite(denominator):
        return SharpeResult(None, benchmark, moments_unstable=True, status="undefined_variance")

    unstable = abs(skewness) > _MAX_ABS_SKEWNESS or kurtosis > _MAX_RAW_KURTOSIS or kurtosis < lower_bound
    z = ((sharpe - benchmark) / denominator) * math.sqrt(moments.n_periods - 1)
    return SharpeResult(float(ndtr(z)), benchmark, moments_unstable=unstable)


def deflated_sharpe_ratio(
    moments: SharpeMoments,
    *,
    n_trials: int,
    trial_moments: Iterable[SharpeMoments | None] | None = None,
    trial_sharpe_variance: float | None = None,
) -> SharpeResult:
    """Use the sample variance of defined per-period trial Sharpes or a published variance.

    In trial_moments, None represents a failed trial. n_trials includes failed
    trials and trials with undefined Sharpe. A singleton uses a zero benchmark.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least one")
    if n_trials == 1:
        return probabilistic_sharpe_ratio(moments)
    if trial_moments is not None:
        if trial_sharpe_variance is not None:
            raise ValueError("supply either trial_moments or trial_sharpe_variance")
        sharpes = [trial.sharpe for trial in trial_moments if trial is not None and _has_sharpe(trial)]
        if len(sharpes) >= _MIN_PERIODS:
            trial_sharpe_variance = variance(sharpes)
    if trial_sharpe_variance is None:
        psr = probabilistic_sharpe_ratio(moments)
        status = "insufficient_trial_sharpes" if psr.status == "ok" else psr.status
        return SharpeResult(None, None, psr.moments_unstable, status)
    if not math.isfinite(trial_sharpe_variance) or trial_sharpe_variance < 0.0:
        raise ValueError("trial_sharpe_variance must be finite and nonnegative")

    # Bailey & López de Prado (2014), SSRN 2460551, Eqs. (1) and (2) under a zero-mean null.
    # Use symmetry of the normal quantile to evaluate the upper tail accurately.
    tail = 1.0 / n_trials
    expected_max = -(1.0 - np.euler_gamma) * ndtri(tail) - np.euler_gamma * ndtri(tail / math.e)
    benchmark = math.sqrt(trial_sharpe_variance) * float(expected_max)
    return probabilistic_sharpe_ratio(moments, benchmark=benchmark)


def _has_sharpe(moments: SharpeMoments) -> bool:
    return not moments.degenerate and moments.n_periods >= _MIN_PERIODS and math.isfinite(moments.sharpe)
