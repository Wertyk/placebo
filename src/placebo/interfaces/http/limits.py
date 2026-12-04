"""Public request limits and the process-wide evaluation gate."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from threading import BoundedSemaphore

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool

from placebo.application.use_cases.run_strategy import MAX_CALENDAR_BARS, MAX_JOURNAL_ENTRIES, MAX_RECOMPUTED_TRIALS
from placebo.interfaces.http.rate_limit import DEFAULT_RATES, Rate, RouteGroup
from placebo.interfaces.http.registry_cache import REGISTRY_STALE_SECONDS, REGISTRY_TTL_SECONDS
from placebo.interfaces.http.run_store import RUN_STORE_CAPACITY, RUN_STORE_TTL_SECONDS
from placebo.interfaces.http.schemas import LimitsResponse, RateResponse
from placebo.interfaces.journal_input import MAX_JOURNAL_BYTES
from placebo.interfaces.spec_input import MAX_SPEC_BYTES

MAX_REGISTRY_BYTES = 16 * 1024
MAX_REGISTRATION_SPECS = 16
# Leave room for the largest journal, individually bounded specs, and request metadata.
MAX_REGISTRY_PAYLOAD_BYTES = MAX_JOURNAL_BYTES + MAX_REGISTRATION_SPECS * MAX_SPEC_BYTES + MAX_REGISTRY_BYTES
MAX_RUN_BYTES = 384 * 1024
MAX_DEMO_BYTES = 1024**2
MAX_TRADES_PAGE_SIZE = 200
RUN_SLOTS = 2
RUN_WAIT_SECONDS = 15
_RUN_GATE = BoundedSemaphore(RUN_SLOTS)


@dataclass(frozen=True, slots=True)
class Limits:
    rates: dict[RouteGroup, Rate] = field(default_factory=DEFAULT_RATES.copy)
    run_wait_seconds: float = RUN_WAIT_SECONDS
    run_store_capacity: int = RUN_STORE_CAPACITY
    run_store_ttl_seconds: float = RUN_STORE_TTL_SECONDS

    def describe(self) -> LimitsResponse:
        return LimitsResponse(
            rates={group: RateResponse.model_validate(rate) for group, rate in (DEFAULT_RATES | self.rates).items()},
            run_slots=RUN_SLOTS,
            run_wait_seconds=self.run_wait_seconds,
            max_spec_bytes=MAX_SPEC_BYTES,
            max_run_bytes=MAX_RUN_BYTES,
            max_journal_bytes=MAX_JOURNAL_BYTES,
            max_journal_entries=MAX_JOURNAL_ENTRIES,
            max_recomputed_trials=MAX_RECOMPUTED_TRIALS,
            max_calendar_bars=MAX_CALENDAR_BARS,
            max_demo_bytes=MAX_DEMO_BYTES,
            max_registry_bytes=MAX_REGISTRY_BYTES,
            max_registry_payload_bytes=MAX_REGISTRY_PAYLOAD_BYTES,
            max_registry_verify_bytes=MAX_REGISTRY_PAYLOAD_BYTES,
            max_registration_specs=MAX_REGISTRATION_SPECS,
            registry_ttl_seconds=REGISTRY_TTL_SECONDS,
            registry_stale_seconds=REGISTRY_STALE_SECONDS,
            max_trades_page_size=MAX_TRADES_PAGE_SIZE,
            run_store_capacity=self.run_store_capacity,
            run_store_ttl_seconds=self.run_store_ttl_seconds,
        )


async def evaluate_in_slot[T](evaluate: Callable[[], T], wait_seconds: float) -> T:
    try:
        async with asyncio.timeout(wait_seconds):
            while not _RUN_GATE.acquire(blocking=False):
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise HTTPException(
            503, "All run slots are busy.", headers={"Retry-After": str(max(1, ceil(wait_seconds)))}
        ) from None

    # A disconnected client cannot release a slot while its worker is still evaluating.
    worker = asyncio.create_task(run_in_threadpool(evaluate))

    def release(completed: asyncio.Task[T]) -> None:
        _RUN_GATE.release()
        if not completed.cancelled():
            completed.exception()

    worker.add_done_callback(release)
    return await asyncio.shield(worker)
