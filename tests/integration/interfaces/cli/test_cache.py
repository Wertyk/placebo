"""Exercise the cache maintenance command with an on-disk Placebo response cache."""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo.infrastructure.cache.sqlite_ttl import MAX_AGE_SECONDS, SQLiteTTLCache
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
