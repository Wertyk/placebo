from math import sqrt

import numpy as np
import pytest

from placebo.domain.stats.sharpe import SharpeMoments, deflated_sharpe_ratio, probabilistic_sharpe_ratio, sample_moments

NEUTRAL_PROBABILITY = 0.5


@pytest.mark.parametrize(
    ("n_trials", "skewness", "kurtosis", "expected_benchmark", "expected_dsr"),
    [(100, -3.0, 10.0, 0.1132, 0.9004), (46, -3.0, 10.0, 0.1004, 0.9505), (88, 0.0, 3.0, 0.1111, 0.9505)],
)
def test_treasury_example(
    n_trials: int, skewness: float, kurtosis: float, expected_benchmark: float, expected_dsr: float
) -> None:
    # Bailey & López de Prado (2014), numerical example pp. 9-10 of the SSRN version, Eq. (2).
    # https://ssrn.com/abstract=2460551
    # Convert the annualized SR of 2.5 and variance of 1/2 to daily units. The two variant benchmarks follow Eq. (2).
    moments = SharpeMoments(n_periods=1250, sharpe=2.5 / sqrt(250), skewness=skewness, kurtosis=kurtosis)
    dsr = deflated_sharpe_ratio(moments, n_trials=n_trials, trial_sharpe_variance=0.5 / 250)
    assert dsr.benchmark is not None
    assert dsr.probability is not None
    assert round(dsr.benchmark, 4) == expected_benchmark
    assert round(dsr.probability, 4) == expected_dsr
    assert probabilistic_sharpe_ratio(moments, benchmark=dsr.benchmark) == dsr
    assert dsr.moments_unstable is False


def test_treasury_example_zero_benchmark_psr() -> None:
    # Same published inputs, with SR* = 0 in Eq. (2) of Bailey & López de Prado (2014), SSRN 2460551.
    moments = SharpeMoments(n_periods=1250, sharpe=2.5 / sqrt(250), skewness=-3.0, kurtosis=10.0)
    assert probabilistic_sharpe_ratio(moments).probability == pytest.approx(0.9999968595, abs=1e-10)


@pytest.mark.parametrize("trial_sharpe_variance", [0.0, float("nan")])
def test_single_trial_uses_exact_psr(trial_sharpe_variance: float) -> None:
    moments = sample_moments([-1.0, 1.0, 2.0, 4.0])
    dsr = deflated_sharpe_ratio(moments, n_trials=1, trial_sharpe_variance=trial_sharpe_variance)
    assert dsr == probabilistic_sharpe_ratio(moments)


def test_sample_sharpe_uses_period_units_and_sample_standard_deviation() -> None:
    sample = [0.0, 1.0, 2.0]
    moments = sample_moments(sample)
    assert moments.n_periods == len(sample)
    assert moments.sharpe == pytest.approx(1.0)
    assert moments.skewness == pytest.approx(0.0)
    assert moments.kurtosis == pytest.approx(1.5)


def test_normal_sample_has_raw_kurtosis_near_three() -> None:
    moments = sample_moments(np.random.default_rng(42).normal(size=100_000))
    assert moments.kurtosis == pytest.approx(3.0, abs=0.06)


def test_heavy_tails_flag_both_significance_estimates() -> None:
    sample = np.zeros(200)
    sample[:2] = [-10.0, 10.0]
    moments = sample_moments(sample)
    assert moments.kurtosis == pytest.approx(100.0)
    assert moments.skewness == pytest.approx(0.0)
    assert probabilistic_sharpe_ratio(moments).moments_unstable
    dsr = deflated_sharpe_ratio(moments, n_trials=20, trial_sharpe_variance=0.1)
    assert dsr.moments_unstable
    assert dsr.probability is not None
    assert 0.0 <= dsr.probability <= 1.0


def test_h3_exactly_zero_psr_variance_is_undefined() -> None:
    moments = SharpeMoments(n_periods=50, sharpe=1.0, skewness=2.0, kurtosis=5.0)
    result = probabilistic_sharpe_ratio(moments)
    assert result.moments_unstable
    assert result.status == "undefined_variance"
    assert result.probability is None


def test_h3_supplied_moments_below_the_pearson_bound_are_corrected() -> None:
    moments = SharpeMoments(n_periods=50, sharpe=1.0, skewness=3.0, kurtosis=5.0)
    result = probabilistic_sharpe_ratio(moments)
    assert result.moments_unstable
    assert result.probability == 1.0


def test_h3_near_constant_two_point_sample_has_valid_psr_and_dsr() -> None:
    moments = sample_moments([1, 1 + 1e-8] * 10)
    assert moments.skewness == 0.0
    assert moments.kurtosis == 1.0
    psr = probabilistic_sharpe_ratio(moments)
    assert psr.status == "ok"
    assert psr.probability == 1.0
    assert psr.moments_unstable is False
    assert deflated_sharpe_ratio(moments, n_trials=1) == psr


@pytest.mark.parametrize("sample", [[], [0.0], [1.0] * 5])
def test_degenerate_sharpe_is_flagged(sample: list[float]) -> None:
    result = probabilistic_sharpe_ratio(sample_moments(sample))
    assert result.moments_unstable
    assert result.status == "undefined_sharpe"
    assert result.probability is None


def test_h4_near_constant_symmetric_pnl_has_zero_skewness() -> None:
    u = 2**-52
    sample = 1.5 + u * np.array([0, 1, 1, 2])
    assert sample_moments(sample).skewness == 0.0


def test_h6_sharpe_rejects_lossy_integer_pnl() -> None:
    with pytest.raises(ValueError, match=r"2\*\*53"):
        sample_moments([2**53, 2**53 + 1])
    with pytest.raises(ValueError, match=r"2\*\*53"):
        sample_moments([-(2**53 + 1), 0.0])


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_h6_sharpe_rejects_nonfinite_pnl(invalid: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        sample_moments([0.0, invalid])


def test_m2_undefined_probability_differs_from_calculated_half() -> None:
    constant = probabilistic_sharpe_ratio(sample_moments([0] * 200))
    heavy_tails = probabilistic_sharpe_ratio(sample_moments([0] * 198 + [-10, 10]))
    assert constant.status == "undefined_sharpe"
    assert constant.probability is None
    assert heavy_tails.status == "ok"
    assert heavy_tails.moments_unstable
    assert heavy_tails.probability == NEUTRAL_PROBABILITY


def test_m3_dsr_uses_sample_cross_trial_variance() -> None:
    trials = [sample_moments(pnl) for pnl in ([-1, 0, 1] * 2, [0, 1, 2] * 2)]
    result = deflated_sharpe_ratio(trials[1], n_trials=2, trial_moments=trials)
    assert result.probability == pytest.approx(0.929284, abs=5e-7)


def test_m3_failed_and_constant_trials_leave_variance_but_still_count_toward_n() -> None:
    trials = [sample_moments(pnl) for pnl in ([-1, 0, 1] * 2, [0, 1, 2] * 2)]
    constant = sample_moments([0] * 6)
    result = deflated_sharpe_ratio(trials[1], n_trials=4, trial_moments=[*trials, None, constant])
    assert result == deflated_sharpe_ratio(trials[1], n_trials=4, trial_sharpe_variance=0.625)

    insufficient = deflated_sharpe_ratio(trials[1], n_trials=3, trial_moments=[trials[1], None, constant])
    assert insufficient.status == "insufficient_trial_sharpes"
    assert insufficient.probability is None
