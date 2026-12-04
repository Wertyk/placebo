"""Vectorized entry features with the S4-S7 binary64 evaluation order."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from placebo.domain.cohort.model import Cohort
from placebo.domain.spec.model import Condition, StrategySpec

_BP = 10_000


def decision_width(spec: StrategySpec, cohort: Cohort) -> int:
    """Number of age columns needed to cover the cohort and the inclusive age limit."""
    return min(spec.universe.max_age_bars + 1, int(cohort.n_bars.max(initial=0)))


def _volume(volume: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    result = np.full(volume.shape, np.nan)
    if window <= volume.shape[1]:
        complete = result[:, window - 1 :]
        complete.fill(0.0)
        for offset in range(window):
            complete += volume[:, offset : offset + complete.shape[1]]
    return result


def _feature_values(
    condition: Condition,
    cohort: Cohort,
    width: int,
    volumes: dict[int, NDArray[np.float64]],
) -> NDArray[np.float64]:
    feature, n, m = condition.f, condition.n, condition.m
    close = cohort.close[:, :width]
    if feature == "age":
        return np.broadcast_to(np.arange(width, dtype=np.float64), close.shape)
    if feature == "since_launch":
        return _BP * (close / cohort.open[:, :1] - 1.0)

    if n is None:
        raise ValueError("missing feature window")
    if feature == "vol":
        return volumes[n]
    if feature == "vol_ratio":
        if m is None:
            raise ValueError("missing volume ratio denominator window")
        denominator = volumes[m] / m
        denominator[~np.isfinite(denominator) | (denominator == 0.0)] = np.nan
        return _BP * ((volumes[n] / n) / denominator)

    values = np.full(close.shape, np.nan)
    if feature == "ret" and n < width:
        values[:, n:] = _BP * (close[:, n:] / close[:, :-n] - 1.0)
    if feature == "dd" and n <= width:
        peaks = sliding_window_view(cohort.high[:, :width], n, axis=1).max(axis=-1)
        values[:, n - 1 :] = _BP * (close[:, n - 1 :] / peaks - 1.0)
    return values


def entry_mask(spec: StrategySpec, cohort: Cohort) -> NDArray[np.bool_]:
    """Return all matching observed ages, with False in any padding cells."""
    width = decision_width(spec, cohort)
    mask = np.arange(width) < cohort.n_bars[:, None]
    windows = {
        window
        for cond in spec.entry.all
        if cond.f in ("vol", "vol_ratio")
        for window in (cond.n, cond.m)
        if window is not None
    }
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        volumes = {window: _volume(cohort.volume_usd[:, :width], window) for window in windows}
        for cond in spec.entry.all:
            values = _feature_values(cond, cohort, width, volumes)
            threshold = float(cond.v)
            matches = values >= threshold if cond.op == "gte" else values <= threshold
            mask &= np.isfinite(values) & matches
    return mask


def first_signals(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Return the earliest matching local age for each row, or -1."""
    if not mask.shape[1]:
        return np.full(mask.shape[0], -1, dtype=np.int64)
    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1).astype(np.int64, copy=False)
