"""Evaluate S7's first signals using the shared settlement table."""

import numpy as np
from numpy.typing import NDArray

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine.features import decision_width, entry_mask, first_signals
from placebo.domain.engine.outcomes import OutcomeTable, _build_cells, _Pricing, _settlement
from placebo.domain.semantics.reference_v1 import Attempt, ReferenceResult, Trade
from placebo.domain.spec.model import StrategySpec


def evaluate(spec: StrategySpec, cohort: Cohort, *, outcomes: OutcomeTable | None = None) -> ReferenceResult:
    """Evaluate the first signal per pool, optionally from a prebuilt unit-cost R.

    Without a supplied R, settle a single column containing the first signal ages.
    This keeps strategy evaluation independent of arithmetic at unselected ages.
    """
    return _evaluate_signals(spec, cohort, first_signals(entry_mask(spec, cohort)), outcomes)


def _evaluate_signals(
    spec: StrategySpec, cohort: Cohort, signals: NDArray[np.int64], outcomes: OutcomeTable | None
) -> ReferenceResult:
    rows = np.flatnonzero(signals >= 0)
    ages = signals[rows]
    if outcomes is None:
        pricing = _Pricing.from_spec(spec, 1.0)
        cells = _build_cells(cohort, signals[:, None], pricing)[rows, 0]
    else:
        _check_compatibility(spec, cohort, outcomes)
        pricing = outcomes._pricing
        cells = outcomes._cells[rows, ages]

    trades: list[Trade] = []
    attempts: list[Attempt] = []
    censored = unfilled = rejected = written_off = 0
    for index, (row, age) in enumerate(zip(rows, ages, strict=True)):
        pool_id = cohort.pool_ids[row]
        settlement = _settlement(cells[index], pool_id, int(age), pricing)
        if settlement == "censored":
            censored += 1
            continue
        if isinstance(settlement, Trade):
            written_off += settlement.outcome == "written_off"
            trades.append(settlement)
        else:
            unfilled += settlement == "unfilled"
            rejected += settlement == "slippage_rejected"
        attempts.append(Attempt(pool_id, int(age), int(cohort.g0[row]) + int(age), settlement))

    attempts.sort(key=lambda attempt: (attempt.global_decision_bar, attempt.pool_id))
    return ReferenceResult(
        tuple(trades), len(rows), len(trades), unfilled, rejected, written_off, censored, tuple(attempts)
    )


def _check_compatibility(spec: StrategySpec, cohort: Cohort, outcomes: OutcomeTable) -> None:
    if outcomes.cohort_fingerprint != cohort.provenance.fingerprint:
        raise ValueError("outcome table belongs to a different cohort")
    if (outcomes.exit, outcomes.size, outcomes.execution) != (spec.exit, spec.size, spec.exec):
        raise ValueError("outcome table execution, exit and size must match the spec")
    if outcomes.cost_multiplier != 1.0:
        raise ValueError("strategy evaluation requires a unit-cost outcome table")
    if outcomes.status.shape[1] < decision_width(spec, cohort):
        raise ValueError("outcome table does not cover the spec's decision ages")
