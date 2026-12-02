"""Probability of backtest overfitting via combinatorially symmetric cross-validation."""

from dataclasses import dataclass
from itertools import batched, combinations
from math import comb
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from placebo.domain.stats._arrays import dyadic_integers, finite_pnl

_N_BLOCKS = 16
_HALF_BLOCKS = _N_BLOCKS // 2
_N_SPLITS = comb(_N_BLOCKS, _HALF_BLOCKS)
_MIN_TRIALS = 10
_BATCH_SIZE = 256

type PBOStatus = Literal["ok", "insufficient_trials", "insufficient_periods", "insufficient_activity"]


@dataclass(frozen=True, slots=True)
class PBOResult:
    status: PBOStatus
    probability: float | None = None
    logits: tuple[float | None, ...] = ()
    dropped_periods: int = 0
    inactive_is_splits: int = 0


@dataclass(frozen=True, slots=True)
class _HalfScores:
    numerator: NDArray[np.object_]
    denominator: NDArray[np.object_]
    active: NDArray[np.bool_]


def probability_of_backtest_overfitting(pnl: ArrayLike, activity: ArrayLike) -> PBOResult:
    """Exhaustive 16-block CSCV on common-grid PnL and boolean activity or integer trade counts.

    Rows are periods and columns are trials in both arrays. A half is inactive
    for a trial if it contains no active bucket. Leading remainder rows are
    dropped. A split with no active IS trial has a None logit.
    """
    values = finite_pnl(pnl, ndim=2)
    activity_array = np.asarray(activity)
    if activity_array.shape != values.shape or activity_array.dtype.kind not in "biu" or (activity_array < 0).any():
        raise ValueError("activity must match the pnl shape and contain booleans or nonnegative integer trade counts")
    n_periods, n_trials = values.shape
    if n_trials < _MIN_TRIALS:
        return PBOResult("insufficient_trials")
    if n_periods < _N_BLOCKS:
        return PBOResult("insufficient_periods")

    # Bailey et al., SSRN 2326253, Algorithm 2.3 and Eq. (2.3).
    block_size, dropped_periods = divmod(n_periods, _N_BLOCKS)
    active = np.ascontiguousarray(activity_array[dropped_periods:] > 0)
    if not active.any():
        return PBOResult(
            "insufficient_activity",
            logits=(None,) * _N_SPLITS,
            dropped_periods=dropped_periods,
            inactive_is_splits=_N_SPLITS,
        )

    # Python integers preserve every float64 observation in binary units, including subnormal PnL.
    exact = np.array([dyadic_integers(trial) for trial in values[dropped_periods:].T], dtype=object)
    blocks = exact.reshape(n_trials, _N_BLOCKS, block_size)
    block_sums = blocks.sum(axis=2).T
    block_squares = (blocks**2).sum(axis=2).T
    block_activity = active.reshape(_N_BLOCKS, block_size, n_trials).any(axis=1)
    logits = _cscv_logits(block_sums, block_squares, block_activity)

    # Eq. (2.4) and section 3.1. Integrate the empirical logit distribution through zero.
    active_logits = [value for value in logits if value is not None]
    probability = sum(value <= 0.0 for value in active_logits) / len(active_logits)
    return PBOResult("ok", probability, tuple(logits), dropped_periods, _N_SPLITS - len(active_logits))


def _cscv_logits(
    block_sums: NDArray[np.object_], block_squares: NDArray[np.object_], block_activity: NDArray[np.bool_]
) -> list[float | None]:
    totals = block_sums.sum(axis=0)
    total_squares = block_squares.sum(axis=0)
    total_active = block_activity.sum(axis=0)
    logits: list[float | None] = []
    for batch in batched(combinations(range(_N_BLOCKS), _HALF_BLOCKS), _BATCH_SIZE, strict=False):
        indices = np.asarray(batch, dtype=np.intp)
        sums = block_sums[indices].sum(axis=1)
        squares = block_squares[indices].sum(axis=1)
        active = block_activity[indices].sum(axis=1)
        in_sample = _half_scores(sums, squares, active > 0)
        out_of_sample = _half_scores(totals - sums, total_squares - squares, total_active > active)
        logits.extend(_split_logits(in_sample, out_of_sample))
    return logits


def _half_scores(sums: NDArray[np.object_], squares: NDArray[np.object_], active: NDArray[np.bool_]) -> _HalfScores:
    # With equal sample lengths, Sharpe increases monotonically with signed sum(PnL)**2 / sum(PnL**2).
    # This includes the signed limits for nonzero constant PnL. An active all-zero half scores zero.
    return _HalfScores(sums * np.abs(sums), np.where(squares == 0, 1, squares), active)


def _split_logits(in_sample: _HalfScores, out_of_sample: _HalfScores) -> list[float | None]:
    has_winner = in_sample.active.any(axis=1)
    rows = np.flatnonzero(has_winner)
    if not rows.size:
        return [None] * len(has_winner)

    # Start with the first active column and replace it only when another Sharpe is strictly better.
    winners = in_sample.active[rows].argmax(axis=1)
    n_trials = in_sample.active.shape[1]
    for trial in range(1, n_trials):
        better = (
            in_sample.numerator[rows, trial] * in_sample.denominator[rows, winners]
            > in_sample.numerator[rows, winners] * in_sample.denominator[rows, trial]
        )
        winners[in_sample.active[rows, trial] & better] = trial

    # Compare exact fractions by cross multiplication. Active ties share their midrank.
    numerators = out_of_sample.numerator[rows] * out_of_sample.denominator[rows, winners, None]
    benchmarks = out_of_sample.numerator[rows, winners, None] * out_of_sample.denominator[rows]
    active = out_of_sample.active[rows]
    below = np.count_nonzero(~active | (numerators < benchmarks), axis=1)
    tied = np.count_nonzero(active & (numerators == benchmarks), axis=1)
    ranks = np.where(out_of_sample.active[rows, winners], below + (tied + 1) / 2.0, 1.0)
    # Algorithm 2.3(f-g). Write the logit as a ratio to retain exact zero at the median.
    values = iter(np.log(ranks / (n_trials + 1 - ranks)).tolist())
    return [next(values) if valid else None for valid in has_winner]
