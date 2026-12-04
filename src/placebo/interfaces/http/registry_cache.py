"""A per-app finalized index shared by readers and wallet preparation."""

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import Lock, Thread

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.read_registry import RegistryRead, read_registry

REGISTRY_TTL_SECONDS = 60
REGISTRY_STALE_SECONDS = 600
REGISTRY_RETRY_SECONDS = 10
_PENDING_FINALITY_LIMIT = 1024


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    index: RegistryRead
    fetched_at: float
    stale: bool = False
    refreshing: bool = False
    waited_for_scan: bool = False

    def complete(self, digest: str | None = None) -> bool:
        return (
            not self.stale
            and self.index.has_activation_history
            and not any(
                issue.unresolved_slot is not None and (digest is None or issue.unresolved_hash in (None, digest))
                for issue in self.index.issues
            )
        )


class RegistryCache:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._lock = Lock()
        self._last: RegistrySnapshot | None = None
        self._flight: Future[RegistrySnapshot] | None = None
        self._retry_at = float("-inf")
        self._force_at = float("-inf")
        self._pending_finality: OrderedDict[str, float] = OrderedDict()

    def note_finalized(self, digest: str) -> None:
        """Coalesce notifications while the address index catches up with transaction lookup."""
        with self._lock:
            now = self._clock()
            last = self._last
            if now < self._pending_finality.get(digest, float("-inf")) or (
                last is not None and any(record.memo_hash == digest for record in last.index.records)
            ):
                return
            self._pending_finality[digest] = now + REGISTRY_TTL_SECONDS
            self._pending_finality.move_to_end(digest)
            if len(self._pending_finality) > _PENDING_FINALITY_LIMIT:
                self._pending_finality.popitem(last=False)
            if last is not None and self._flight is None and now >= max(self._force_at, self._retry_at):
                self._force_at = now + REGISTRY_RETRY_SECONDS
                self._start_background()

    def has_unindexed_finality(self, digest: str) -> bool:
        with self._lock:
            return digest in self._pending_finality

    def _start_background(self) -> None:
        flight: Future[RegistrySnapshot] = Future()
        self._flight = flight
        worker = Thread(target=self._refresh, args=(flight,), name="placebo-registry-refresh", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            self._flight = None
            raise

    def get(self) -> RegistrySnapshot:
        with self._lock:
            now = self._clock()
            last = self._last
            if last is not None and now - last.fetched_at <= REGISTRY_STALE_SECONDS:
                needs_refresh = last.stale or now - last.fetched_at >= REGISTRY_TTL_SECONDS
                if needs_refresh and self._flight is None and now >= self._retry_at:
                    self._start_background()
                return replace(last, stale=False, refreshing=True) if self._flight is not None else last

            flight = self._flight
            start_scan = flight is None
            if flight is None:
                flight = Future()
                self._flight = flight

        if start_scan:
            self._refresh(flight)
        return replace(flight.result(), waited_for_scan=True)

    def _refresh(self, flight: Future[RegistrySnapshot]) -> None:
        try:
            with bootstrap.solana_registry_chain() as chain:
                index = read_registry(chain, raise_rpc_errors=True)
            with self._lock:
                snapshot = RegistrySnapshot(index, self._clock())
                self._last = snapshot
                self._retry_at = float("-inf")
                for record in index.records:
                    self._pending_finality.pop(record.memo_hash, None)
                flight.set_result(snapshot)
                self._flight = None
        except OnchainReadError as error:
            with self._lock:
                now = self._clock()
                self._retry_at = now + REGISTRY_RETRY_SECONDS
                if self._last is not None and now - self._last.fetched_at <= REGISTRY_STALE_SECONDS:
                    self._last = replace(self._last, stale=True)
                    flight.set_result(self._last)
                else:
                    flight.set_exception(error)
                self._flight = None
        except BaseException as error:
            with self._lock:
                flight.set_exception(error)
                self._flight = None
