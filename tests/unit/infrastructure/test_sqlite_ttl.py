import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from placebo.infrastructure.cache.sqlite_ttl import (
    MAX_AGE_SECONDS,
    MAX_EFFECTIVE_AGE_SECONDS,
    SQLiteTTLCache,
    request_key,
)


def test_hard_max_age_cleanup_and_canonical_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache" / "cache.sqlite3"
    seconds = 100.0

    def now() -> float:
        return seconds

    with pytest.raises(ValueError, match="24 hours"):
        SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS + 1)
    cache = SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=now)
    key = request_key("GET", "/pools", {"page": 2, "a": True})
    cache.put(key, {"data": []})
    assert key == request_key("GET", "/pools", {"a": True, "page": 2})
    assert cache.get(key) == {"data": []}
    seconds += MAX_AGE_SECONDS
    assert cache.get(key) is None
    with sqlite3.connect(path) as database:
        assert database.execute("SELECT COUNT(*) FROM origin_responses").fetchone() == (0,)


def test_configured_shorter_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seconds = 100.0

    def now() -> float:
        return seconds

    cache = SQLiteTTLCache(tmp_path / ".cache" / "cache.sqlite3", ttl_seconds=10, now=now)
    cache.put("entry", {"data": []})
    seconds += 11
    assert cache.get("entry") is None


def test_legacy_receipt_only_cache_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache" / "old.sqlite3"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, stored_at REAL NOT NULL, payload TEXT NOT NULL)")
        db.execute("INSERT INTO responses VALUES (?, ?, ?)", ("old", 100, '{"data": []}'))
    replay = SQLiteTTLCache(path, ttl_seconds=60, now=lambda: 101, read_only=True)
    assert replay.get("old") is None
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone() == (1,)
    live = SQLiteTTLCache(path, ttl_seconds=60, now=lambda: 101)
    assert live.get("old") is None
    live.put("new", {"data": []})
    assert replay.get("new") == {"data": []}


@pytest.mark.parametrize("prior_version", [0, 1])
def test_legacy_writer_cannot_seed_origin_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior_version: int
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache" / "old.sqlite3"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as legacy:
        with legacy:
            legacy.execute(f"PRAGMA user_version = {prior_version}")
            legacy.execute(
                "CREATE TABLE responses (key TEXT PRIMARY KEY, stored_at REAL NOT NULL, payload TEXT NOT NULL)"
            )
            legacy.execute("INSERT INTO responses VALUES (?, ?, ?)", ("old", 100, '{"data": []}'))
        replay = SQLiteTTLCache(path, ttl_seconds=60, now=lambda: 101, read_only=True)
        assert replay.get("old") is None
        live = SQLiteTTLCache(path, ttl_seconds=60, now=lambda: 101)
        with legacy:
            legacy.execute("INSERT INTO responses VALUES (?, ?, ?)", ("legacy", 101, '{"data": []}'))
        assert live.get("legacy") is None
        assert replay.get("legacy") is None
        live.put("legacy", {"data": [1]}, origin_at=100)
        assert replay.get("legacy") == {"data": [1]}


def test_read_rechecks_age_after_decoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    clock = 100.0

    def now() -> float:
        return clock

    path = tmp_path / ".cache" / "clock.sqlite3"
    cache = SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=now)
    cache.put("entry", {"data": [1]})
    clock += MAX_EFFECTIVE_AGE_SECONDS - 0.05
    decode = json.loads

    def delayed_decode(text: str) -> object:
        nonlocal clock
        clock += 0.125
        return decode(text)

    monkeypatch.setattr(json, "loads", delayed_decode)
    assert cache.get("entry") is None
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM origin_responses").fetchone() == (0,)


def test_replay_opens_sqlite_read_only_and_leaves_expired_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache" / "replay.sqlite3"
    clock = 100.0

    def now() -> float:
        return clock

    cache = SQLiteTTLCache(path, ttl_seconds=10, now=now)
    cache.put("entry", {"data": []})
    replay = SQLiteTTLCache(path, ttl_seconds=10, now=now, read_only=True)
    path.chmod(0o400)
    assert replay.get("entry") == {"data": []}
    clock += 11
    assert replay.get("entry") is None
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        assert db.execute("SELECT COUNT(*) FROM origin_responses").fetchone() == (1,)


def test_cache_rejects_paths_outside_cache_root_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    fixtures = tmp_path / "tests" / "fixtures"
    fixtures.mkdir(parents=True)
    with pytest.raises(ValueError, match="local to"):
        SQLiteTTLCache(fixtures / "raw.sqlite3", ttl_seconds=60)
    root = tmp_path / ".cache"
    root.symlink_to(fixtures, target_is_directory=True)
    with pytest.raises(ValueError, match="local to"):
        SQLiteTTLCache(root / "raw.sqlite3", ttl_seconds=60)
    assert not (fixtures / "raw.sqlite3").exists()
