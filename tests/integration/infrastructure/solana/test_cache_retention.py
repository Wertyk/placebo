from dataclasses import replace
from os import utime
from pathlib import Path
from time import time

import pytest

from placebo import bootstrap
from placebo.domain.cohort.model import Provenance
from placebo.infrastructure.solana.cache import SolanaCache
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort


def test_housekeeping_prunes_old_and_excess_solana_entries_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = SolanaCache(tmp_path / "solana", "test-chain")
    keys = ("expired", "older", "newest")
    for key in keys:
        cache.put("x" * 48, "transactions", key)
    now = time()
    for key, age in zip(keys, (10_001, 750, 10), strict=True):
        stamp = now - age
        utime(cache._path("transactions", key), (stamp, stamp))
    unrelated = cache._path("transactions", "other").with_name("notes.json")
    unrelated.write_text("keep")
    archive = tmp_path / "cohorts" / "real.npz"
    archive.parent.mkdir()
    synthetic, _ = generate_cohort(SyntheticParams(n_pools=1, n_global=96, min_pool_bars=64, max_pool_bars=96), seed=12)
    real = replace(
        synthetic, provenance=Provenance(False, "test-fixture", None, {}, "coingecko", acquired_at_unix=now - 1)
    )
    bootstrap.save_cohort(archive, real)
    prior = archive.read_bytes()
    escaped = tmp_path / "solana" / "chains" / "outside"
    escaped.symlink_to(archive.parent, target_is_directory=True)
    newest = cache._path("transactions", "newest").stat()
    one_entry_bytes = max(newest.st_size, getattr(newest, "st_blocks", 0) * 512)
    monkeypatch.setattr(bootstrap, "time", lambda: now)
    monkeypatch.setenv("PLACEBO_SOLANA_CACHE_MAX_AGE_SECONDS", "10000")
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("COINGECKO_CACHE_MODE", "replay")
    monkeypatch.setenv("PLACEBO_SOLANA_CACHE_MAX_BYTES", "300000000")
    assert bootstrap.run_cohort_refresh(once=True)
    assert cache.get("transactions", "expired") is None
    assert cache.get("transactions", "older") == "x" * 48

    monkeypatch.setenv("PLACEBO_SOLANA_CACHE_MAX_BYTES", str(one_entry_bytes))
    assert bootstrap.run_cohort_refresh(once=True)
    assert cache.get("transactions", "older") is None
    assert cache.get("transactions", "newest") == "x" * 48
    assert unrelated.exists()
    assert archive.read_bytes() == prior
