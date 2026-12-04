"""Common-calendar trial series and the evidence computed from them."""

from dataclasses import dataclass, replace
from math import fsum
from typing import Literal

import numpy as np

from placebo.domain.semantics.reference_v1 import ReferenceResult, Trade
from placebo.domain.stats.neff import effective_trial_count
from placebo.domain.stats.pbo import PBOResult, SettledFill, purged_probability_of_backtest_overfitting
from placebo.domain.stats.sharpe import (
    SharpeMoments,
    SharpeResult,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    sample_moments,
)

BUCKET_BARS = 48


@dataclass(frozen=True, slots=True)
class TrialSeries:
    pnl_sol: tuple[float, ...]
    filled_counts: tuple[int, ...]
    fills: tuple[SettledFill, ...]
    excluded_partial_bars: int


@dataclass(frozen=True, slots=True)
class Evidence:
    moments: SharpeMoments
    psr: SharpeResult
    dsr: SharpeResult
    n_trials: int
    n_recomputed: int
    n_eff: float | None
    n_eff_status: Literal["ok", "insufficient_series", "insufficient_periods"]
    pbo: PBOResult
    excluded_partial_bars: int
    subset_estimate: bool
    covered_digests: int
    missing_digests: int


def calendar_series(result: ReferenceResult, n_global: int) -> TrialSeries:
    """Book filled PnL at global entry fill and retain the dependency interval for PBO.

    The first signal depends on all bars since the pool's first traded bar. The interval
    ends at the exit fill, or at the last cohort bar for a write-off.
    """
    complete, partial = divmod(n_global, BUCKET_BARS)
    buckets: list[list[float]] = [[] for _ in range(complete + bool(partial))]
    fills = []
    for attempt in result.attempts:
        trade = attempt.settlement
        if not isinstance(trade, Trade):
            continue
        launch = attempt.global_decision_bar - attempt.decision_bar
        entry = launch + trade.entry_fill_bar
        settlement = launch + trade.exit_fill_bar if trade.exit_fill_bar is not None else n_global - 1
        buckets[entry // BUCKET_BARS].append(trade.net_pnl_sol)
        fills.append(SettledFill(launch, entry, settlement, trade.net_pnl_sol))
    return TrialSeries(tuple(map(fsum, buckets)), tuple(map(len, buckets)), tuple(fills), partial)


def summarize_evidence(
    current: TrialSeries, trials: tuple[TrialSeries, ...], *, n_trials: int, missing_digests: int = 0
) -> Evidence:
    """Use complete periods and a fully covered comparable panel for definitive DSR."""
    partial = current.excluded_partial_bars
    n_periods = len(current.pnl_sol) - bool(partial)
    complete_pnl = [trial.pnl_sol[:n_periods] for trial in trials]
    pnl = np.asarray(complete_pnl, dtype=np.float64).reshape(len(trials), n_periods).T
    moments = sample_moments(current.pnl_sol[:n_periods])
    psr = probabilistic_sharpe_ratio(moments)
    dsr = (
        SharpeResult(None, None, psr.moments_unstable, "incomplete_trial_panel")
        if missing_digests
        else deflated_sharpe_ratio(moments, n_trials=n_trials, trial_moments=(sample_moments(row) for row in pnl.T))
    )
    n_eff = effective_trial_count(pnl) if pnl.size else None
    if not trials:
        n_eff_status = "insufficient_series"
    elif not n_periods:
        n_eff_status = "insufficient_periods"
    else:
        n_eff_status = "ok"
    pbo = purged_probability_of_backtest_overfitting(tuple(trial.fills for trial in trials), n_periods, BUCKET_BARS)
    pbo = replace(
        pbo, subset_estimate=bool(missing_digests), covered_digests=len(trials), missing_digests=missing_digests
    )
    return Evidence(
        moments,
        psr,
        dsr,
        n_trials,
        len(trials),
        n_eff,
        n_eff_status,
        pbo,
        partial,
        bool(missing_digests),
        len(trials),
        missing_digests,
    )
