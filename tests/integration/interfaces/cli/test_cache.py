"""Exercise the cache maintenance command with an on-disk Placebo response cache."""

import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo.domain.cohort.model import Provenance
from placebo.infrastructure.cache.sqlite_ttl import MAX_AGE_SECONDS, SQLiteTTLCache
from placebo.infrastructure.storage import npz_cohort_store
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.cli.main import app


def test_cache_purge_removes_expired_coingecko_responses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache/coingecko.sqlite3"
    now = time.time()
    cache = SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=lambda: now - MAX_AGE_SECONDS)
    cache.put("expired", {"data": []})
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("INSERT INTO origin_responses VALUES (?, ?, ?)", ("fresh", now - 60, "{}"))
    unrelated = path.with_name("unrelated.sqlite3")
    unrelated.write_bytes(path.read_bytes())
    original = unrelated.read_bytes()

    result = CliRunner().invoke(app, ["cache", "purge"])
    assert result.exit_code == 0, result.output
    assert "1 expired CoinGecko response" in result.output
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT key FROM origin_responses").fetchall() == [("fresh",)]
    assert unrelated.read_bytes() == original


def test_cache_purge_all_removes_fresh_and_expired_coingecko_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache/coingecko.sqlite3"
    now = time.time()
    cache = SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=lambda: now)
    cache.put("fresh", {"data": []})
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("INSERT INTO origin_responses VALUES (?, ?, ?)", ("expired", now - MAX_AGE_SECONDS, "{}"))
        database.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, stored_at REAL, payload TEXT)")
        database.execute("INSERT INTO responses VALUES (?, ?, ?)", ("legacy", now, "{}"))
        database.execute("CREATE TABLE unrelated (value TEXT)")
        database.execute("INSERT INTO unrelated VALUES ('keep')")
    unrelated = path.with_name("unrelated.sqlite3")
    unrelated.write_bytes(path.read_bytes())
    original = unrelated.read_bytes()

    directory = path.parent / "cohorts/nested"
    directory.mkdir(parents=True)
    synthetic = directory / "synthetic.npz"
    unrecognized = directory / "unrelated.npz"
    unrecognized.write_bytes(b"keep")
    cohort, _ = generate_cohort(SyntheticParams(n_pools=5, n_global=12, min_pool_bars=8, max_pool_bars=12), seed=123)
    npz_cohort_store.save_cohort(synthetic, cohort)
    archives = directory / "fresh.npz", directory / "expired.npz"
    for archive, acquired in zip(archives, (now, now - MAX_AGE_SECONDS - 1), strict=True):
        monkeypatch.setattr(npz_cohort_store, "time", lambda acquired=acquired: acquired)
        provenance = Provenance(False, "coingecko", None, {}, "coingecko", acquired_at_unix=acquired)
        npz_cohort_store.save_cohort(archive, replace(cohort, provenance=provenance))
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    archives[0].rename(archives[0].with_suffix(""))

    result = CliRunner().invoke(app, ["cache", "purge", "--all"])
    assert result.exit_code == 0, result.output
    assert "2 CoinGecko cohort archives" in result.output
    assert "3 CoinGecko responses" in result.output
    assert not archives[0].with_suffix("").exists()
    assert not archives[1].exists()
    assert npz_cohort_store.load_cohort(synthetic).provenance.synthetic
    assert unrecognized.read_bytes() == b"keep"
    assert unrelated.read_bytes() == original
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT key FROM origin_responses").fetchall() == []
        assert database.execute("SELECT key FROM responses").fetchall() == []
        assert database.execute("SELECT value FROM unrelated").fetchall() == [("keep",)]
