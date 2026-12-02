from itertools import combinations
from math import comb, log

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from placebo.domain.stats.pbo import probability_of_backtest_overfitting

CSCV_SPLITS = comb(16, 8)


def test_pure_noise_is_close_to_half() -> None:
    # Overlapping splits on one panel are dependent. Average independent noise panels with a fixed seed.
    rng = np.random.default_rng(42)
    probabilities = []
    for _ in range(32):
        sample = rng.normal(size=(512, 20))
        result = probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool))
        assert result.status == "ok"
        assert len(result.logits) == CSCV_SPLITS
        assert result.probability is not None
        probabilities.append(result.probability)
    assert np.mean(probabilities) == pytest.approx(0.5, abs=0.06)


def test_dominant_trial_wins_in_and_out_of_sample() -> None:
    sample = np.random.default_rng(42).normal(size=(512, 20))
    sample[:, -1] += 5.0
    result = probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool))
    assert result.probability == 0.0
    assert len(set(result.logits)) == 1
    assert result.logits[0] == pytest.approx(log(20))


def test_no_trades_ranks_last() -> None:
    # The first IS winner trades only in its IS half. Its OOS rank is 1 even with another inactive trial.
    sample = np.random.default_rng(42).normal(loc=-2.0, size=(32, 12))
    sample[:16, 0] += 8.0
    sample[16:, 0] = 0.0
    sample[:, 1] = 0.0
    activity = np.ones_like(sample, dtype=bool)
    activity[16:, 0] = False
    activity[:, 1] = False
    result = probability_of_backtest_overfitting(sample, activity)
    assert result.logits[0] == pytest.approx(-log(12))
    assert all(value is not None and np.isfinite(value) for value in result.logits)


def test_a_constant_losing_trial_still_beats_inactive_trials() -> None:
    sample = np.zeros((32, 10))
    sample[:, -1] = -1.0
    activity = np.zeros_like(sample, dtype=bool)
    activity[:, -1] = True
    assert probability_of_backtest_overfitting(sample, activity).probability == 0.0


def test_l1_extreme_oos_scale_does_not_erase_the_is_winner() -> None:
    sample = np.zeros((32, 10))
    sample[:16, 0] = 1e-250
    sample[16:, 0] = 1e250
    sample[:16, 1] = [1, 2] * 8
    activity = sample != 0
    assert probability_of_backtest_overfitting(sample, activity).logits[0] == pytest.approx(log(10))
    scales = np.abs(sample).max(axis=0)
    full_panel_scaled = sample / np.where(scales > 0, scales, 1)
    assert probability_of_backtest_overfitting(full_panel_scaled, activity).logits[0] == pytest.approx(-log(10))


def test_tied_active_trials_use_median_oos_rank() -> None:
    sample = np.broadcast_to(np.arange(32)[:, None], (32, 11))
    result = probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool))
    assert set(result.logits) == {0.0}
    assert result.probability == 1.0


def test_insufficient_trials_and_periods_are_explicit() -> None:
    few_trials = probability_of_backtest_overfitting(np.zeros((32, 9)), np.zeros((32, 9), dtype=bool))
    few_periods = probability_of_backtest_overfitting(np.zeros((15, 10)), np.zeros((15, 10), dtype=bool))
    assert (few_trials.status, few_trials.probability, few_trials.logits) == ("insufficient_trials", None, ())
    assert (few_periods.status, few_periods.probability, few_periods.logits) == ("insufficient_periods", None, ())


def test_remainder_is_dropped_from_the_start() -> None:
    sample = np.random.default_rng(42).normal(size=(32, 10))
    prefix = np.full((3, 10), 1e5)
    padded = np.vstack([prefix, sample])
    result = probability_of_backtest_overfitting(padded, np.ones_like(padded, dtype=bool))
    assert result.dropped_periods == len(prefix)
    assert result.logits == probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool)).logits


def test_sharpe_rank_matches_direct_computation_on_selected_splits() -> None:
    sample = np.random.default_rng(42).normal(size=(48, 10))
    result = probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool))
    all_blocks = list(combinations(range(16), 8))
    for index in (0, 1, 123, CSCV_SPLITS - 1):
        in_sample = np.repeat(np.isin(np.arange(16), all_blocks[index]), 3)
        train, test = sample[in_sample], sample[~in_sample]
        winner = (train.mean(axis=0) / train.std(axis=0, ddof=1)).argmax()
        test_sharpe = test.mean(axis=0) / test.std(axis=0, ddof=1)
        rank = 1 + np.count_nonzero(test_sharpe < test_sharpe[winner])
        assert result.logits[index] == pytest.approx(log(rank / (11 - rank)))


@given(seed=st.integers(min_value=0, max_value=2**32 - 1), n_trials=st.integers(min_value=10, max_value=18))
@settings(max_examples=10, deadline=None)
def test_pbo_is_bounded(seed: int, n_trials: int) -> None:
    sample = np.random.default_rng(seed).normal(size=(32, n_trials))
    result = probability_of_backtest_overfitting(sample, np.ones_like(sample, dtype=bool))
    assert result.probability is not None
    assert 0.0 <= result.probability <= 1.0
    assert result.probability == sum(value is not None and value <= 0.0 for value in result.logits) / CSCV_SPLITS


def test_h1_equal_exact_sharpes_tie_in_both_memory_layouts() -> None:
    ordered = np.arange(1, 25)
    rotated = np.roll(ordered, -2)
    panel = np.tile(np.column_stack([ordered] * 5 + [rotated] * 5), (16, 1))
    activity = np.ones_like(panel, dtype=bool)
    contiguous = probability_of_backtest_overfitting(np.ascontiguousarray(panel), activity)
    fortran = probability_of_backtest_overfitting(np.asfortranarray(panel), np.asfortranarray(activity))
    assert contiguous == fortran
    assert contiguous.logits == (0.0,) * CSCV_SPLITS
    assert contiguous.probability == 1.0


def test_h2_small_positive_block_sum_selects_the_tenth_trial() -> None:
    panel = np.tile(np.column_stack([[1, -1, 0]] * 9 + [[1, -1, 2**-54]]), (16, 1))
    result = probability_of_backtest_overfitting(panel, np.ones_like(panel, dtype=bool))
    assert result.probability == 0.0
    assert result.logits == pytest.approx([log(10)] * CSCV_SPLITS)


def test_h5_zero_net_pnl_from_offsetting_trades_still_ranks_as_active() -> None:
    panel = np.zeros((16, 10))
    panel[:8, 0] = 1
    trades = np.zeros((16, 10), dtype=np.int64)
    trades[:8, 0] = 1
    trades[8:, 0] = 2
    assert probability_of_backtest_overfitting(panel, trades).logits[0] == pytest.approx(log(10))


def test_h6_pbo_rejects_lossy_integer_pnl() -> None:
    pair = np.array([2**53, 2**53 + 1], dtype=np.int64)
    panel = np.tile(pair[:, None], (8, 10))
    with pytest.raises(ValueError, match=r"2\*\*53"):
        probability_of_backtest_overfitting(panel, np.ones_like(panel, dtype=bool))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_h6_pbo_rejects_nonfinite_pnl(invalid: float) -> None:
    panel = np.zeros((16, 10))
    panel[0, 0] = invalid
    with pytest.raises(ValueError, match="finite"):
        probability_of_backtest_overfitting(panel, np.ones_like(panel, dtype=bool))


def test_m1_splits_without_is_activity_are_flagged_and_excluded() -> None:
    panel = np.zeros((16, 10))
    panel[0, 0] = 1
    first = probability_of_backtest_overfitting(panel, panel != 0)
    panel = np.roll(panel, -1, axis=1)
    last = probability_of_backtest_overfitting(panel, panel != 0)
    assert first == last
    assert first.status == "ok"
    assert first.inactive_is_splits == CSCV_SPLITS // 2
    assert first.logits[: CSCV_SPLITS // 2] == pytest.approx([-log(10)] * (CSCV_SPLITS // 2))
    assert first.logits[CSCV_SPLITS // 2 :] == (None,) * (CSCV_SPLITS // 2)
    assert first.probability == 1.0


def test_m1_wholly_inactive_panel_has_no_pbo() -> None:
    panel = np.zeros((16, 10))
    result = probability_of_backtest_overfitting(panel, np.zeros_like(panel, dtype=bool))
    assert result.status == "insufficient_activity"
    assert result.inactive_is_splits == CSCV_SPLITS
    assert result.logits == (None,) * CSCV_SPLITS
    assert result.probability is None
