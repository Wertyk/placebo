"""Configuration shared by the test suite."""

import os

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip live tests when the CoinGecko key is absent or empty."""
    if os.getenv("COINGECKO_API_KEY"):
        return

    skip_live = pytest.mark.skip(reason="COINGECKO_API_KEY is required for live tests")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip_live)
