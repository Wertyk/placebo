"""Bounded in-process cache for the public, derived trade ledger."""

from collections import OrderedDict
from collections.abc import Callable
from threading import Lock

from placebo.interfaces.http.schemas import TradeLedger

RUN_STORE_CAPACITY = 64
RUN_STORE_TTL_SECONDS = 3600


class RunStore:
    def __init__(
        self, clock: Callable[[], float], *, capacity: int = RUN_STORE_CAPACITY, ttl: float = RUN_STORE_TTL_SECONDS
    ) -> None:
        self._clock = clock
        self._capacity = capacity
        self._ttl = ttl
        self._runs: OrderedDict[str, tuple[float, TradeLedger]] = OrderedDict()
        self._lock = Lock()

    def put(self, run_id: str, ledger: TradeLedger, *, cohort_expires_at: float | None = None) -> bool:
        with self._lock:
            now = self._clock()
            expired = [key for key, (deadline, _) in self._runs.items() if now >= deadline]
            for key in expired:
                del self._runs[key]
            deadline = now + self._ttl
            if cohort_expires_at is not None:
                deadline = min(deadline, cohort_expires_at)
            if deadline <= now:
                return False
            self._runs[run_id] = (deadline, ledger)
            self._runs.move_to_end(run_id)
            if len(self._runs) > self._capacity:
                self._runs.popitem(last=False)
            return True

    def get(self, run_id: str) -> TradeLedger | None:
        with self._lock:
            stored = self._runs.get(run_id)
            if stored is None:
                return None
            expires_at, ledger = stored
            if self._clock() >= expires_at:
                del self._runs[run_id]
                return None
            self._runs.move_to_end(run_id)
            return ledger
