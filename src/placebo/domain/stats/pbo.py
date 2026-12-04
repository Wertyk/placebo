"""Probability of backtest overfitting via combinatorially symmetric cross-validation."""

from dataclasses import dataclass
from itertools import batched, combinations, pairwise
from math import comb, fsum
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from placebo.domain.stats._arrays import dyadic_integers, finite_pnl

_N_BLOCKS = 16
_HALF_BLOCKS = _N_BLOCKS // 2
_N_SPLITS = comb(_N_BLOCKS, _HALF_BLOCKS)
_MIN_TRIALS = 10
_BATCH_SIZE = 256
_PURGE_QUALIFICATION = "purge dependency starts at the pool's first traded bar; data-dependent (see methodology)"

type PBOStatus = Literal["ok", "insufficient_trials", "insufficient_periods", "insufficient_activity"]


@dataclass(frozen=True, slots=True)
class PBOResult:
    status: PBOStatus
    probability: float | None = None
    logits: tuple[float | None, ...] = ()
    dropped_periods: int = 0
    inactive_is_splits: int = 0
    subset_estimate: bool = False
    covered_digests: int = 0
    missing_digests: int = 0
    qualification: str | None = None


@dataclass(frozen=True, slots=True)
class SettledFill:
    dependency_start_bar: int
    entry_bar: int
    settlement_bar: int
    pnl_sol: float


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
        return _pbo_result([None] * _N_SPLITS, dropped_periods)

    # Python integers preserve every float64 observation in binary units, including subnormal PnL.
    exact = np.array([dyadic_integers(trial) for trial in values[dropped_periods:].T], dtype=object)
    blocks = exact.reshape(n_trials, _N_BLOCKS, block_size)
    block_sums = blocks.sum(axis=2).T
    block_squares = (blocks**2).sum(axis=2).T
    block_activity = active.reshape(_N_BLOCKS, block_size, n_trials).any(axis=1)
    logits = _cscv_logits(block_sums, block_squares, block_activity)

    return _pbo_result(logits, dropped_periods)


def purged_probability_of_backtest_overfitting(
    trials: tuple[tuple[SettledFill, ...], ...], n_periods: int, bucket_bars: int
) -> PBOResult:
    """Run 16-block CSCV with interval purging (López de Prado).

    Include a fill only if the entire interval from the pool's first traded bar
    through settlement belongs to the half being scored. Establishing the first
    signal uses the pool's history up to that decision. Settlement is the
    exit fill or the last cohort bar for a write-off. Book PnL at the entry
    fill and keep empty buckets for equal sample lengths. Dependencies touching
    dropped leading periods or an excluded partial period fall outside the grid.
    """
    if len(trials) < _MIN_TRIALS:
        return PBOResult("insufficient_trials", qualification=_PURGE_QUALIFICATION)
    if n_periods < _N_BLOCKS:
        return PBOResult("insufficient_periods", qualification=_PURGE_QUALIFICATION)
    block_size, dropped_periods = divmod(n_periods, _N_BLOCKS)
    first_bar = dropped_periods * bucket_bars
    stop_bar = n_periods * bucket_bars
    spans = tuple(
        (start, stop)
        for start in range(_N_BLOCKS)
        for stop in range(start + 1, min(start + _HALF_BLOCKS, _N_BLOCKS) + 1)
    )
    shape = (_N_BLOCKS, _N_BLOCKS + 1, len(trials))
    sums, squares = np.zeros(shape, dtype=object), np.zeros(shape, dtype=object)
    activity = np.zeros(shape, dtype=np.bool_)

    # Every interval contained in a half belongs to one contiguous run of
    # blocks. Precompute that run's bucket moments once for all splits using it.
    for index, fills in enumerate(trials):
        buckets: dict[int, list[tuple[int, int, float]]] = {}
        for fill in fills:
            if first_bar <= fill.dependency_start_bar <= fill.entry_bar <= fill.settlement_bar < stop_bar:
                entry_period = fill.entry_bar // bucket_bars - dropped_periods
                dependency_block = (fill.dependency_start_bar // bucket_bars - dropped_periods) // block_size
                settlement_block = (fill.settlement_bar // bucket_bars - dropped_periods) // block_size
                buckets.setdefault(entry_period, []).append((dependency_block, settlement_block, fill.pnl_sol))
        by_span = [_span_pnl(buckets, start, stop, block_size) for start, stop in spans]
        values = np.asarray([pnl for series in by_span for pnl in series], dtype=np.float64)
        if not values.size:
            continue
        exact = iter(dyadic_integers(values))
        for (start, stop), series in zip(spans, by_span, strict=True):
            integers = [next(exact) for _ in series]
            sums[start, stop, index] = sum(integers)
            squares[start, stop, index] = sum(value * value for value in integers)
            activity[start, stop, index] = bool(series)

    if not activity.any():
        return _pbo_result([None] * _N_SPLITS, dropped_periods, qualification=_PURGE_QUALIFICATION)
    logits = []
    blocks = set(range(_N_BLOCKS))
    for batch in batched(combinations(range(_N_BLOCKS), _HALF_BLOCKS), _BATCH_SIZE, strict=False):
        halves = (batch, [tuple(sorted(blocks.difference(half))) for half in batch])
        scores = []
        for half in halves:
            indices = np.asarray([_contiguous_runs(split) for split in half], dtype=np.intp)
            starts, stops = indices[..., 0], indices[..., 1]
            scores.append(
                _half_scores(
                    sums[starts, stops].sum(axis=1),
                    squares[starts, stops].sum(axis=1),
                    activity[starts, stops].any(axis=1),
                )
            )
        logits.extend(_split_logits(*scores))
    return _pbo_result(logits, dropped_periods, qualification=_PURGE_QUALIFICATION)


def _span_pnl(buckets: dict[int, list[tuple[int, int, float]]], start: int, stop: int, block_size: int) -> list[float]:
    pnl = []
    for period, fills in buckets.items():
        if start * block_size <= period < stop * block_size:
            eligible = [value for dependency, settlement, value in fills if start <= dependency and settlement < stop]
            if eligible:
                pnl.append(fsum(eligible))
    return pnl


def _contiguous_runs(blocks: tuple[int, ...]) -> list[tuple[int, int]]:
    boundaries = [(a + 1, b) for a, b in pairwise(blocks) if a + 1 != b]
    starts = [blocks[0], *(b for _, b in boundaries)]
    stops = [*(a for a, _ in boundaries), blocks[-1] + 1]
    return [*zip(starts, stops, strict=True), *([(0, 0)] * (_HALF_BLOCKS - len(starts)))]


def _pbo_result(logits: list[float | None], dropped_periods: int, *, qualification: str | None = None) -> PBOResult:
    # Eq. (2.4) and section 3.1. Integrate the empirical logit distribution through zero.
    active_logits = [value for value in logits if value is not None]
    probability = sum(value <= 0.0 for value in active_logits) / len(active_logits) if active_logits else None
    status = "ok" if active_logits else "insufficient_activity"
    return PBOResult(
        status, probability, tuple(logits), dropped_periods, _N_SPLITS - len(active_logits), qualification=qualification
    )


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
