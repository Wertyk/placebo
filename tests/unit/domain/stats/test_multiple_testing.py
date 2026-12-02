from fractions import Fraction

import pytest

from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value


def test_s18_adjustment_vector() -> None:
    raw = Fraction(126, 10001)
    exact = 1 - (1 - raw) ** 4
    assert exact == Fraction(494703480899376, 10004000600040001)
    adjusted = sidak_adjusted_p_value(float(raw), 4)
    assert adjusted == pytest.approx(float(exact), rel=0, abs=1e-16)
    assert f"{adjusted:.5f}" == "0.04945"
    alpha = 0.05
    assert adjusted <= alpha < 4 * raw


@pytest.mark.parametrize(("p_value", "n_trials", "expected"), [(0.0, 4, 0.0), (1.0, 4, 1.0), (0.05, 1, 0.05)])
def test_sidak_preserves_boundaries_and_single_trial(p_value: float, n_trials: int, expected: float) -> None:
    assert sidak_adjusted_p_value(p_value, n_trials) == expected


@pytest.mark.parametrize(("p_value", "n_trials"), [(-0.1, 4), (1.1, 4), (float("nan"), 4), (0.05, 0), (0.05, True)])
def test_sidak_rejects_invalid_inputs(p_value: float, n_trials: int) -> None:
    with pytest.raises(ValueError, match=r"p_value|n_trials"):
        sidak_adjusted_p_value(p_value, n_trials)
