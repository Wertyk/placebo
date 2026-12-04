"""Asynchronous wallet audits with bounded in-memory jobs and a cohort-expiring cache."""

import asyncio
import logging
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import blake2b
from pathlib import Path
from secrets import token_bytes, token_urlsafe
from typing import Literal, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from placebo import bootstrap
from placebo.application.use_cases.audit_wallet import NO_DAILY_COHORT, WalletAudit, validate_wallet_inputs
from placebo.domain.errors import CallBudgetExceeded
from placebo.interfaces.http.envelope import api_provenance
from placebo.interfaces.http.rate_limit import rate_limit, wallet_audit_rate_limit
from placebo.interfaces.http.request_body import read_json
from placebo.interfaces.http.schemas import MARKET_ATTRIBUTION, Attribution, Provenance

_LOG = logging.getLogger(__name__)
_QUEUE_MAX = 5
_JOB_TTL = 3600
type _Status = Literal["queued", "running", "done", "failed", "refused"]
type _CacheKey = tuple[bytes, str]


class _Quota(Protocol):
    def admit(self, *, cached: bool) -> None: ...
    def charge_attempt(self) -> Callable[[], None]: ...


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    address: str
    k: int = 1


class _Accepted(BaseModel):
    id: str
    provenance: Provenance
    attribution: tuple[Attribution, ...] = MARKET_ATTRIBUTION


class _JobResponse(_Accepted):
    status: _Status
    result: WalletAudit | None = None
    detail: str | None = None
    cache_hit: bool = False


@dataclass(slots=True)
class _Job:
    expires: float
    status: _Status = "queued"
    result: WalletAudit | None = None
    detail: str | None = None
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class _Work:
    id: str
    address: str
    k: int
    key: _CacheKey
    cohort_expires: float
    quota: _Quota


@dataclass(frozen=True, slots=True)
class _Cached:
    report: WalletAudit
    expires: float


class WalletAuditJobs:
    def __init__(self, directory: Path, clock: Callable[[], float]) -> None:
        self.directory = directory
        self.clock = clock
        self._jobs: dict[str, _Job] = {}
        self._cache: dict[_CacheKey, _Cached] = {}
        self._queue: deque[_Work] = deque()
        self._worker: asyncio.Task[None] | None = None
        self._salt = token_bytes(32)
        self._active = False

    def _cache_key(self, address: str, fingerprint: str) -> _CacheKey:
        digest = blake2b(address.encode("ascii"), key=self._salt).digest()
        return digest, fingerprint

    def _cached(self, key: _CacheKey) -> _Cached | None:
        saved = self._cache.get(key)
        if saved is not None and saved.expires <= self.clock():
            self._cache.pop(key, None)
            return None
        return saved

    def get(self, identifier: str) -> _Job | None:
        job = self._jobs.get(identifier)
        if job is not None and job.expires <= self.clock():
            self._jobs.pop(identifier, None)
            return None
        return job

    def submit(self, body: _Input, cohort: bootstrap.CohortSummary, quota: _Quota) -> str:
        identifier = token_urlsafe(24)
        if cohort.expires_at is None or cohort.expires_at <= self.clock():
            raise HTTPException(503, NO_DAILY_COHORT)
        key = self._cache_key(body.address, cohort.fingerprint)
        cached = self._cached(key)
        running = self._worker is not None and not self._worker.done()
        self._queue = deque(work for work in self._queue if self.get(work.id) is not None)
        # When the worker has been scheduled but has yet to start, its first item holds the active slot.
        if cached is None and running and len(self._queue) >= _QUEUE_MAX + (not self._active):
            raise HTTPException(429, "The wallet audit queue is full.")
        quota.admit(cached=cached is not None)
        expires = min(self.clock() + _JOB_TTL, cohort.expires_at)
        job = _Job(expires)
        self._jobs[identifier] = job
        asyncio.get_running_loop().call_later(expires - self.clock(), self._expire_job, identifier)
        if cached is not None:
            self._use_cache(job, cached, body.k)
        else:
            self._queue.append(_Work(identifier, body.address, body.k, key, cohort.expires_at, quota))
            if not running:
                self._worker = asyncio.create_task(self._run())
        return identifier

    def _expire_job(self, identifier: str) -> None:
        self._jobs.pop(identifier, None)
        self._queue = deque(work for work in self._queue if work.id != identifier)

    @staticmethod
    def _use_cache(job: _Job, cached: _Cached, k: int) -> None:
        job.result = replace(cached.report.for_k(k), coingecko_http_attempts=0)
        job.cache_hit = True
        job.status = "done"

    async def _run(self) -> None:
        while self._queue:
            work = self._queue.popleft()
            job = self.get(work.id)
            if job is None:
                continue
            self._active = True
            try:
                await self._process(work, job)
            finally:
                self._active = False

    async def _process(self, work: _Work, job: _Job) -> None:
        cached = self._cached(work.key)
        if cached is not None:
            self._use_cache(job, cached, work.k)
            return
        job.status = "running"
        try:
            _, fingerprint = work.key
            async with asyncio.timeout(job.expires - self.clock()):
                report = await bootstrap.run_wallet_audit(
                    work.address,
                    work.k,
                    fingerprint,
                    self.directory,
                    self.clock,
                    before_attempt=work.quota.charge_attempt,
                )
            if self.get(work.id) is None:
                return
            if self.clock() < work.cohort_expires:
                self._cache[work.key] = _Cached(report, work.cohort_expires)
                asyncio.get_running_loop().call_later(
                    work.cohort_expires - self.clock(), self._cache.pop, work.key, None
                )
            job.result = report
            job.status = "done"
        except bootstrap.AuditQuotaExceeded as error:
            job.status = "refused"
            job.detail = str(error)
        except CallBudgetExceeded:
            job.status = "refused"
            job.detail = "The CoinGecko wallet audit attempt budget has been reached."
        except TimeoutError:
            self._expire_job(work.id)
        except Exception as error:
            _LOG.warning("Wallet audit failed (%s)", type(error).__name__)
            job.status = "failed"
            job.detail = "The wallet audit could not be completed. Try again later."

    async def close(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self._jobs.clear()
        self._cache.clear()
        self._queue.clear()


def wallet_audit_router(jobs: WalletAuditJobs) -> APIRouter:
    router = APIRouter()

    @router.post("/wallet-audit", status_code=202, dependencies=[Depends(wallet_audit_rate_limit)])
    async def submit(request: Request) -> _Accepted:
        data = await read_json(request, limit=1024, too_large="Wallet audit request is too large.")
        try:
            body = _Input.model_validate(data)
        except ValidationError:
            raise HTTPException(422, "Expected a wallet address and an optional positive integer K.") from None
        try:
            validate_wallet_inputs(body.address, body.k)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        try:
            cohort = await asyncio.to_thread(bootstrap.select_wallet_cohort, jobs.directory, jobs.clock)
            quota = bootstrap.wallet_audit_quota(jobs.directory.parent, jobs.clock)
            identifier = jobs.submit(body, cohort, quota)
        except bootstrap.WalletQuotaError as error:
            headers = {"Retry-After": str(error.retry_after)} if error.retry_after is not None else None
            raise HTTPException(503 if error.kind == "monthly" else 429, str(error), headers=headers) from None
        except ValueError as error:
            raise HTTPException(503, str(error)) from None
        return _Accepted(id=identifier, provenance=api_provenance(request))

    @router.get("/wallet-audit/{identifier}", dependencies=[Depends(rate_limit("read"))])
    async def status(identifier: str, request: Request) -> _JobResponse:
        job = jobs.get(identifier)
        if job is None:
            raise HTTPException(404, "Wallet audit job is unknown or has expired.")
        return _JobResponse(
            id=identifier,
            provenance=api_provenance(request),
            status=job.status,
            result=job.result,
            detail=job.detail,
            cache_hit=job.cache_hit,
        )

    return router
