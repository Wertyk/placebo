"""Multiple-testing adjustments for reported p-values."""

from math import expm1, log1p


def sidak_adjusted_p_value(p_value: float, n_trials: int) -> float:
    """Apply 1 - (1 - p)^n without cancellation for small raw p-values."""
    if not 0.0 <= p_value <= 1.0:
        raise ValueError("p_value must be between zero and one")
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if n_trials == 1 or p_value in (0.0, 1.0):
        return p_value
    return -expm1(n_trials * log1p(-p_value))
