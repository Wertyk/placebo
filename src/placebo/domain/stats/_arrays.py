"""Validated PnL arrays and exact binary arithmetic shared by trial statistics."""

from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MAX_EXACT_INTEGER = 2**53


def finite_pnl(pnl: ArrayLike, *, ndim: int) -> NDArray[np.float64]:
    # Inspect Python sequences without NumPy promoting mixed integers and floats first.
    raw = pnl if isinstance(pnl, np.ndarray) else np.asarray(pnl, dtype=object)
    if raw.ndim != ndim:
        raise ValueError(f"pnl must be a {ndim}-dimensional array")
    if (
        raw.dtype.kind in "iu"
        and raw.size
        and (int(raw.min()) < -_MAX_EXACT_INTEGER or int(raw.max()) > _MAX_EXACT_INTEGER)
    ):
        raise ValueError("integer pnl magnitude must not exceed 2**53")
    if raw.dtype.kind == "O":
        for value in raw.flat:
            if isinstance(value, (int, np.integer)) and abs(int(value)) > _MAX_EXACT_INTEGER:
                raise ValueError("integer pnl magnitude must not exceed 2**53")
            if not isinstance(value, (Real, np.bool_)):
                raise ValueError("pnl must contain finite real numbers")
    elif raw.dtype.kind not in "biuf":
        raise ValueError("pnl must contain finite real numbers")

    with np.errstate(over="ignore"):
        values = np.asarray(raw, dtype=np.float64, order="C")
    if not np.isfinite(values).all():
        raise ValueError("pnl must contain finite float64 values")
    return values


def dyadic_integers(values: NDArray[np.float64]) -> list[int]:
    """Represent a nonempty series in a common power-of-two unit, exactly."""
    ratios = [float(value).as_integer_ratio() for value in values]
    denominator_bits = max(denominator.bit_length() for _, denominator in ratios)
    return [numerator << (denominator_bits - denominator.bit_length()) for numerator, denominator in ratios]


def centered_pnl(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Center exactly and return residuals and mean scaled by the same power of two."""
    integers = dyadic_integers(values)
    total = sum(integers)
    # Use n * (x - mean(x)) so even a fractional mean is subtracted exactly.
    residuals = [len(integers) * value - total for value in integers]
    scale = 1 << max(abs(value).bit_length() for value in residuals)
    return np.fromiter((value / scale for value in residuals), dtype=np.float64, count=values.size), total / scale
