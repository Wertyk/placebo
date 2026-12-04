"""The non-frozen honesty ladder and realistic execution cost sensitivity."""

from dataclasses import dataclass
from math import fsum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine.evaluation import _evaluate_signals
from placebo.domain.engine.features import entry_mask, first_signals
from placebo.domain.engine.outcomes import OutcomeTable, _build_cells, _exit_decisions, _Pricing
from placebo.domain.semantics.reference_v1 import ReferenceResult
from placebo.domain.semantics.version import BASE_FEE_LAMPORTS
from placebo.domain.spec.model import StrategySpec

_BREAK_EVEN_CAP = 1024.0
_BREAK_EVEN_TOLERANCE = 1e-6

type Assumption = tuple[str, str | int, str]
type StepLabel = Literal["naive_survivors", "with_dead_pools", "realistic_execution"]
type BreakEvenStatus = Literal[
    "crossing bracketed", "no edge at actual or zero costs", "no crossing bracketed at sampled costs", "no attempts"
]


@dataclass(frozen=True, slots=True)
class LadderStep:
    label: StepLabel
    mean_pnl_sol: float | None
    total_pnl_sol: float
    attempts: int
    decisions: int
    filled: int
    unfilled: int
    slippage_rejected: int
    written_off: int
    censored: int
    pools_excluded: int
    assumptions: tuple[Assumption, ...]


@dataclass(frozen=True, slots=True)
class CostSensitivity:
    """Mean net SOL per uncensored attempt at each multiple of modeled fees.

    The report includes costs at multiples 0, 1 and 2. A positive mean at
    actual costs (1) starts a doubling search through 1024 for the first
    nonpositive sample. Otherwise a positive mean at zero gives the bracket
    [0, 1]. Each bracket is bisected to a width of 1e-6 in the cost multiplier
    and the midpoint is reported.

    With no positive mean at 1 or 0, break-even is undefined. Higher pool fees
    can shrink the curve input and admit trades through the slippage cap,
    creating apparent profits only at higher multiples. Changing fills and
    exit triggers can make the mean nonmonotone. Crossings can be discontinuous
    or occur between samples.
    """

    mean_at_zero: float | None
    mean_at_one: float | None
    mean_at_two: float | None
    break_even_multiple: float | None
    break_even_status: BreakEvenStatus


@dataclass(frozen=True, slots=True)
class HonestyLadder:
    steps: tuple[LadderStep, LadderStep, LadderStep]
    cost_sensitivity: CostSensitivity
    no_trade_pool_count: int


def honesty_ladder(spec: StrategySpec, cohort: Cohort, *, outcomes: OutcomeTable | None = None) -> HonestyLadder:
    """Report the three steps in fixed order at the same fixed SOL notional."""
    signals = first_signals(entry_mask(spec, cohort))
    result = _evaluate_signals(spec, cohort, signals, outcomes)
    naive = _naive_pnls(spec, cohort, signals)
    survivors = _naive_step("naive_survivors", spec, signals[cohort.alive_now], naive[cohort.alive_now], cohort)
    full = _naive_step("with_dead_pools", spec, signals, naive, cohort)
    realistic = _realistic_step(spec, result)
    sensitivity = _cost_sensitivity(spec, cohort, signals, result)
    return HonestyLadder((survivors, full, realistic), sensitivity, len(cohort.provenance.no_trade_pool_ids))


def _naive_pnls(spec: StrategySpec, cohort: Cohort, signals: NDArray[np.int64]) -> NDArray[np.float64]:
    """Non-frozen close-to-close model using the same signals and S8 censoring.

    Buy at the decision close and check closes from t+1 through t+H, with
    stop loss before take profit before time. Sell at the triggering close.
    Ignore latency for fills, fees, impact and slippage. Use NaN for rows
    with no uncensored decision.
    """
    pricing = _Pricing.from_spec(spec, 1.0)
    eligible = (signals >= 0) & (signals < cohort.n_bars - pricing.censoring_horizon)
    rows = np.flatnonzero(eligible)
    ages = signals[rows]
    entry_price = cohort.close[rows, ages]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exit_bars, _ = _exit_decisions(cohort, (rows, ages), entry_price, spec.exit, include_entry_close=False)
        pnl = pricing.notional * (cohort.close[rows, exit_bars] / entry_price) - pricing.notional
    if not np.all(np.isfinite(pnl)):
        raise ValueError("naive trade PnL must be finite")
    result = np.full(signals.shape, np.nan)
    result[rows] = pnl
    return result


def _naive_step(
    label: StepLabel, spec: StrategySpec, signals: NDArray[np.int64], pnls: NDArray[np.float64], cohort: Cohort
) -> LadderStep:
    survivors = label == "naive_survivors"
    valid = pnls[np.isfinite(pnls)]
    attempts = len(valid)
    decisions = int(np.count_nonzero(signals >= 0))
    total = fsum(valid)
    return LadderStep(
        label=label,
        mean_pnl_sol=total / attempts if attempts else None,
        total_pnl_sol=total,
        attempts=attempts,
        decisions=decisions,
        filled=attempts,
        unfilled=0,
        slippage_rejected=0,
        written_off=0,
        censored=decisions - attempts,
        pools_excluded=len(cohort.pool_ids) - len(signals),
        assumptions=(
            ("universe", "alive_now survivors" if survivors else "all cohort candle rows", "cohort"),
            ("snapshot_look_ahead", "intentional survivorship bias" if survivors else "none", "cohort.alive_now"),
            ("execution_model", "decision close to exit close", "honesty ladder naive model"),
            ("censoring", "spec latency and maximum hold", "SEMANTICS v1 S8"),
            ("latency_bars", 0, "honesty ladder naive model"),
            ("pool_fee_bp", 0, "honesty ladder naive model"),
            ("base_fee_lamports", 0, "honesty ladder naive model"),
            ("priority_fee_lamports", 0, "honesty ladder naive model"),
            ("impact", "none", "honesty ladder naive model"),
            ("max_entry_slippage_bp", "unlimited", "honesty ladder naive model"),
            ("notional_lamports", spec.size.notional_lamports, "spec.size"),
            ("MEV", "not modelled", "honesty ladder naive model"),
        ),
    )


def _realistic_step(spec: StrategySpec, result: ReferenceResult) -> LadderStep:
    return LadderStep(
        label="realistic_execution",
        mean_pnl_sol=result.mean_pnl_sol,
        total_pnl_sol=fsum(attempt.net_pnl_sol for attempt in result.attempts),
        attempts=len(result.attempts),
        decisions=result.decisions,
        filled=result.filled,
        unfilled=result.unfilled,
        slippage_rejected=result.slippage_rejected,
        written_off=result.written_off,
        censored=result.censored,
        pools_excluded=0,
        assumptions=(
            ("universe", "all cohort candle rows", "cohort"),
            ("snapshot_look_ahead", "none", "cohort.alive_now"),
            ("execution_model", "candle-open fills and close-based exits", "SEMANTICS v1 S8-S13"),
            ("censoring", "spec latency and maximum hold", "SEMANTICS v1 S8"),
            ("latency_bars", spec.exec.latency_bars, "spec.exec"),
            ("pool_fee_bp", spec.exec.pool_fee_bp, "spec.exec"),
            ("base_fee_lamports", BASE_FEE_LAMPORTS, "Solana fee schedule, SEMANTICS v1 S11"),
            ("priority_fee_lamports", spec.exec.priority_fee_lamports, "spec.exec"),
            ("impact", spec.exec.impact.model, "SEMANTICS v1 S9"),
            ("max_entry_slippage_bp", spec.exec.max_entry_slippage_bp, "spec.exec"),
            ("notional_lamports", spec.size.notional_lamports, "spec.size"),
            ("MEV", "not modelled", "SEMANTICS v1 S9"),
        ),
    )


def _cost_sensitivity(
    spec: StrategySpec, cohort: Cohort, signals: NDArray[np.int64], result: ReferenceResult
) -> CostSensitivity:
    one = result.mean_pnl_sol
    if one is None:
        return CostSensitivity(None, None, None, None, "no attempts")

    pool_index = {pool_id: row for row, pool_id in enumerate(cohort.pool_ids)}
    rows = np.array([pool_index[attempt.pool_id] for attempt in result.attempts], dtype=np.int64)
    grid = signals[:, None]

    def mean_at(multiplier: float) -> float:
        # Only the uncensored first-signal cells contribute at any cost multiple.
        cells = _build_cells(cohort, grid, _Pricing.from_spec(spec, multiplier))
        return fsum(cells["net_pnl_sol"][rows, 0]) / len(rows)

    zero = mean_at(0.0)
    two = mean_at(2.0)
    if one > 0.0:
        lo, hi, upper = 1.0, 2.0, two
        while upper > 0.0 and hi < _BREAK_EVEN_CAP:
            lo, hi = hi, hi * 2.0
            upper = mean_at(hi)
        if upper > 0.0:
            return CostSensitivity(zero, one, two, None, "no crossing bracketed at sampled costs")
    elif zero > 0.0:
        lo, hi = 0.0, 1.0
    else:
        return CostSensitivity(zero, one, two, None, "no edge at actual or zero costs")

    while hi - lo > _BREAK_EVEN_TOLERANCE:
        mid = (lo + hi) / 2.0
        if mean_at(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return CostSensitivity(zero, one, two, (lo + hi) / 2.0, "crossing bracketed")
