"""Validate the response origin used to establish market-data coverage."""

from math import isfinite


def valid_response_origin(origin: float | None) -> float | None:
    return origin if origin is not None and isfinite(origin) and origin >= 0 else None
