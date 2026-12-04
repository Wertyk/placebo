"""A local, bounded-age store for successful JSON responses."""

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from contextlib import closing, suppress
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from typing import Any

MAX_AGE_SECONDS = 24 * 60 * 60
MAX_EFFECTIVE_AGE_SECONDS = 23 * 60 * 60
_ORIGIN_CACHE_VERSION = 2

type QueryValue = str | int | float | bool
type Payload = dict[str, Any]


@dataclass(frozen=True, slots=True)
class CachedResponse:
    payload: Payload
    stored_at: float
    raw: str = field(repr=False)


def request_key(method: str, path: str, params: Mapping[str, QueryValue]) -> str:
    """Hash the same scalar query values that are put on the wire."""
    query = [(name, str(value).lower() if isinstance(value, bool) else str(value)) for name, value in params.items()]
    canonical = json.dumps([method.upper(), path, sorted(query)], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def cache_directory() -> Path:
    return Path(getenv("PLACEBO_CACHE_DIR") or ".cache")


def local_cache_path(path: Path) -> Path:
    directory = cache_directory()
    root = directory.resolve()
    resolved = path.resolve()
    if directory.is_symlink() or not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("The CoinGecko cache must be local to the configured cache directory")
    return resolved


def purge_responses(path: Path, *, all_ages: bool = False) -> int:
    """Remove expired or all responses from an existing Placebo cache."""
    if not path.is_file() or path.is_symlink():
        return 0
    now = time.time()
    try:
        with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=rw", uri=True)) as database, database:
            (version,) = database.execute("PRAGMA user_version").fetchone()
            if version not in (0, 1, _ORIGIN_CACHE_VERSION):
                return 0
            database.execute("BEGIN IMMEDIATE")
            database.execute("PRAGMA secure_delete = ON")
            removed = 0
            for table, age_column in (("origin_responses", "origin_at"), ("responses", "stored_at")):
                if table == "origin_responses" and version != _ORIGIN_CACHE_VERSION:
                    continue
                columns = {row[1] for row in database.execute(f"PRAGMA table_info({table})")}
                if columns == {"key", age_column, "payload"}:
                    if all_ages:
                        removed += database.execute(f"DELETE FROM {table}").rowcount  # noqa: S608
                    else:
                        removed += database.execute(
                            f"DELETE FROM {table} WHERE {age_column} <= ? OR {age_column} > ?",  # noqa: S608
                            (now - MAX_AGE_SECONDS, now),
                        ).rowcount
            return removed
    except sqlite3.DatabaseError as error:
        if error.sqlite_errorcode == sqlite3.SQLITE_NOTADB:
            return 0
        raise OSError(f"Could not purge the CoinGecko response cache: {error}") from error


class SQLiteTTLCache:
    def __init__(
        self, path: Path, *, ttl_seconds: int, now: Callable[[], float] = time.time, read_only: bool = False
    ) -> None:
        if not 0 < ttl_seconds <= MAX_AGE_SECONDS:
            raise ValueError("Cache TTL must be positive and no greater than 24 hours")
        self._path = local_cache_path(path)
        self._ttl_seconds = min(ttl_seconds, MAX_EFFECTIVE_AGE_SECONDS)
        self._now = now
        self._read_only = read_only
        if not read_only:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self._path)) as database, database:
                database.execute("BEGIN IMMEDIATE")
                (version,) = database.execute("PRAGMA user_version").fetchone()
                if version in (0, 1):
                    # The old table may still receive writes from an older process.
                    if database.execute(
                        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='responses'"
                    ).fetchone():
                        database.execute("PRAGMA secure_delete = ON")
                        database.execute("DELETE FROM responses")
                    database.execute(f"PRAGMA user_version = {_ORIGIN_CACHE_VERSION}")
                elif version != _ORIGIN_CACHE_VERSION:
                    raise ValueError("Unsupported CoinGecko cache version")
                database.execute(
                    "CREATE TABLE IF NOT EXISTS origin_responses (key TEXT PRIMARY KEY, origin_at REAL NOT NULL, "
                    "payload TEXT NOT NULL)"
                )
                database.execute("CREATE INDEX IF NOT EXISTS origin_responses_age ON origin_responses (origin_at)")
                self._purge(database, self._now())

    @property
    def read_only(self) -> bool:
        return self._read_only

    def _purge(self, database: sqlite3.Connection, now: float) -> None:
        database.execute("PRAGMA secure_delete = ON")
        database.execute(
            "DELETE FROM origin_responses WHERE origin_at <= ? OR origin_at > ?",
            (now - self._ttl_seconds, now),
        )

    def get(self, key: str) -> Payload | None:
        hit = self.lookup(key)
        return hit.payload if hit is not None and self.is_fresh(hit.stored_at) else None

    def lookup(self, key: str) -> CachedResponse | None:
        mode = "ro" if self._read_only else "rw"
        try:
            with closing(sqlite3.connect(f"{self._path.as_uri()}?mode={mode}", uri=True)) as database:
                if database.execute("PRAGMA user_version").fetchone() != (_ORIGIN_CACHE_VERSION,):
                    return None
                row = database.execute(
                    "SELECT origin_at, payload FROM origin_responses WHERE key = ?", (key,)
                ).fetchone()
        except sqlite3.OperationalError:
            if self._path.exists():
                raise
            return None
        if row is None:
            return None
        stored_at, raw = row
        payload = None
        if self.is_fresh(stored_at):
            with suppress(ValueError, RecursionError):
                payload = json.loads(raw)
        if isinstance(payload, dict) and self.is_fresh(stored_at):
            return CachedResponse(payload, stored_at, raw)
        if not self._read_only:
            with closing(sqlite3.connect(f"{self._path.as_uri()}?mode=rw", uri=True)) as database, database:
                self._purge(database, self._now())
                self._delete(database, key, stored_at, raw)
        return None

    def is_fresh(self, stored_at: float) -> bool:
        return 0 <= self._now() - stored_at < self._ttl_seconds

    @staticmethod
    def _delete(database: sqlite3.Connection, key: str, stored_at: float, raw: str) -> None:
        database.execute("PRAGMA secure_delete = ON")
        database.execute(
            "DELETE FROM origin_responses WHERE key = ? AND origin_at = ? AND payload = ?", (key, stored_at, raw)
        )

    def discard(self, key: str, hit: CachedResponse) -> None:
        """Remove an invalid row if it has not been replaced by a newer response."""
        if self._read_only:
            return
        with closing(sqlite3.connect(f"{self._path.as_uri()}?mode=rw", uri=True)) as database, database:
            self._delete(database, key, hit.stored_at, hit.raw)

    def put(self, key: str, payload: Payload, *, origin_at: float | None = None) -> None:
        if self._read_only:
            raise ValueError("Replay cannot record responses")
        with closing(sqlite3.connect(self._path)) as database, database:
            now = self._now()
            stored_at = now if origin_at is None else origin_at
            self._purge(database, now)
            if not self.is_fresh(stored_at):
                return
            database.execute(
                "INSERT INTO origin_responses (key, origin_at, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET origin_at=excluded.origin_at, payload=excluded.payload "
                "WHERE excluded.origin_at >= origin_responses.origin_at",
                (key, stored_at, json.dumps(payload, ensure_ascii=True)),
            )
