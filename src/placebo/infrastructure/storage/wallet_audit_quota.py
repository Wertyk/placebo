"""Durable UTC-day wallet limits. Only counts and attempt timestamps go to disk."""

import sqlite3
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from math import ceil, isfinite
from pathlib import Path
from typing import Literal

from placebo.domain.errors import CallBudgetExceeded
from placebo.infrastructure.storage.cohort_refresh_state import CohortRefreshStorage

DAILY_AUDITS = 100
MONTHLY_HEADROOM = 20_000
_DAY = 86_400


class WalletQuotaError(CallBudgetExceeded):
    def __init__(self, kind: Literal["audits", "attempts", "monthly"], *, retry_after: int | None = None) -> None:
        super().__init__(
            {
                "audits": "The daily wallet audit limit has been reached.",
                "attempts": "The daily CoinGecko wallet audit attempt budget has been reached.",
                "monthly": "Wallet audits are paused to protect the monthly CoinGecko budget.",
            }[kind]
        )
        self.kind = kind
        self.retry_after = retry_after


class WalletAuditQuota:
    def __init__(self, directory: Path, clock: Callable[[], float], *, daily_calls: int, reserve: int) -> None:
        self._directory = directory
        self._path = directory / "wallet-audit-quota.sqlite3"
        self._refresh = CohortRefreshStorage(directory)
        self._clock = clock
        self._daily_calls = daily_calls
        self._reserve = reserve

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        self._directory.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS audits (day INTEGER PRIMARY KEY, count INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS attempts (sent_at REAL NOT NULL, settled_at REAL)")
            columns = {row[1] for row in db.execute("PRAGMA table_info(attempts)")}
            if "settled_at" not in columns:
                db.execute("ALTER TABLE attempts ADD COLUMN settled_at REAL")
                db.execute("UPDATE attempts SET settled_at = sent_at")
            db.execute("CREATE INDEX IF NOT EXISTS attempts_time ON attempts (sent_at)")
            yield db

    def _guard(self, db: sqlite3.Connection, now: float) -> float:
        checkpoint = self._refresh.read_budget()
        if checkpoint is None or checkpoint.remaining_monthly_calls is None or checkpoint.balance_checked_at is None:
            raise WalletQuotaError("monthly")
        checked = checkpoint.balance_checked_at
        month = datetime.fromtimestamp(now, UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if not isfinite(checked) or not month.timestamp() <= checked <= now:
            raise WalletQuotaError("monthly")
        # A request without a provider response can cross a balance probe. A request
        # settled after probe start could be absent from that snapshot as well.
        (spent,) = db.execute(
            "SELECT COUNT(*) FROM attempts WHERE settled_at IS NULL OR settled_at >= ? OR sent_at >= ?",
            (checked, checked),
        ).fetchone()
        if checkpoint.reserve_reached or checkpoint.remaining_monthly_calls - spent < self._reserve + MONTHLY_HEADROOM:
            raise WalletQuotaError("monthly")
        return month.timestamp()

    def admit(self, *, cached: bool) -> None:
        now = self._clock()
        day = int(now // _DAY)
        retry = ceil((day + 1) * _DAY - now)
        with self._transaction() as db:
            month_start = self._guard(db, now)
            count = db.execute("SELECT count FROM audits WHERE day = ?", (day,)).fetchone()
            if count is not None and count[0] >= DAILY_AUDITS:
                raise WalletQuotaError("audits", retry_after=retry)
            if not cached:
                self._guard_daily_attempts(db, day, retry)
            db.execute("DELETE FROM audits WHERE day < ?", (day,))
            db.execute("DELETE FROM attempts WHERE settled_at < ?", (month_start,))
            db.execute("INSERT INTO audits VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET count = count + 1", (day,))

    def _guard_daily_attempts(self, db: sqlite3.Connection, day: int, retry: int) -> None:
        (count,) = db.execute("SELECT COUNT(*) FROM attempts WHERE sent_at >= ?", (day * _DAY,)).fetchone()
        if count >= self._daily_calls:
            raise WalletQuotaError("attempts", retry_after=retry)

    def charge_attempt(self) -> Callable[[], None]:
        """Reserve credit before dispatch and return a callback to acknowledge a provider response."""
        now = self._clock()
        day = int(now // _DAY)
        with self._transaction() as db:
            self._guard(db, now)
            self._guard_daily_attempts(db, day, ceil((day + 1) * _DAY - now))
            identifier = db.execute("INSERT INTO attempts (sent_at) VALUES (?)", (now,)).lastrowid

        def settle() -> None:
            with self._transaction() as db:
                db.execute("UPDATE attempts SET settled_at = ? WHERE rowid = ?", (self._clock(), identifier))

        return settle
