import numpy as np
import pytest

from placebo.domain.stats.neff import effective_trial_count


def test_identical_trials_have_one_effective_trial() -> None:
    sample = np.random.default_rng(42).normal(size=(200, 1))
    assert effective_trial_count(np.repeat(sample, 10, axis=1)) == pytest.approx(1.0)


def test_independent_trials_have_nearly_full_effective_count() -> None:
    sample = np.random.default_rng(42).normal(size=(20_000, 10))
    assert effective_trial_count(sample) == pytest.approx(10.0, abs=0.02)


def test_participation_ratio_uses_the_correlation_spectrum() -> None:
    sample = np.array([[-1.0, -1.0, -10.0], [1.0, 1.0, -10.0], [-1.0, -1.0, 10.0], [1.0, 1.0, 10.0]])
    # Correlation eigenvalues are 2, 1 and 0.
    assert effective_trial_count(sample) == pytest.approx(9 / 5)


def test_constant_trials_do_not_add_independent_information() -> None:
    sample = [[-1.0, 0.1, 0.0], [0.0, 0.1, 0.0], [1.0, 0.1, 0.0]]
    assert effective_trial_count(sample) == 1.0
    assert effective_trial_count(np.full((20, 4), 0.1)) == 1.0
    assert effective_trial_count([[-1.0], [1.0]]) == 1.0


def test_h4_near_constant_orthogonal_trials_keep_two_effective_dimensions() -> None:
    u = 2**-52
    panel = 1.5 + u * np.array([[0, 1, 1, 2], [0, 1, 1, 0]]).T
    assert effective_trial_count(panel) == pytest.approx(2.0)


def test_h6_neff_rejects_lossy_integer_pnl() -> None:
    panel = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], dtype=np.int64)
    assert effective_trial_count(panel) == pytest.approx(2.0)
    with pytest.raises(ValueError, match=r"2\*\*53"):
        effective_trial_count(panel + 2**53)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_h6_neff_rejects_nonfinite_pnl(invalid: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        effective_trial_count([[0.0], [invalid]])
