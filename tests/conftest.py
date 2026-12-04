"""Configuration shared by the test suite."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from placebo.interfaces.http.routers import registry_browser


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip live tests when the CoinGecko key is absent or empty."""
    if os.getenv("COINGECKO_API_KEY"):
        return

    skip_live = pytest.mark.skip(reason="COINGECKO_API_KEY is required for live tests")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip_live)


_CHECKOUT = Path(__file__).resolve().parents[1]


def _cache_metadata(root: Path) -> dict[Path, tuple[int, int, int, int]]:
    if not root.exists() and not root.is_symlink():
        return {}
    paths = [root]
    if not root.is_symlink():
        paths.extend(root.rglob("*"))
    result = {}
    for path in paths:
        info = path.lstat()
        result[path.relative_to(root)] = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return result


@pytest.fixture(scope="session", autouse=True)
def checkout_cache_unchanged() -> Iterator[None]:
    """Fail the run if any test creates, removes or changes checkout cache entries."""
    root = _CHECKOUT / ".cache"
    before = _cache_metadata(root)
    yield
    after = _cache_metadata(root)
    assert before == after, f"Tests changed the checkout cache at {root}"


@pytest.fixture(autouse=True)
def isolated_working_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def isolated_forward_publications(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep the checkout's published forward results out of tests that mock registrations."""
    monkeypatch.setattr(registry_browser, "_FORWARD", tmp_path_factory.mktemp("forward"))
