"""Authenticated, rate-limited JSON transport for the CoinGecko Pro API."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from email.utils import format_datetime, parsedate_to_datetime
from http import HTTPStatus
from http.cookiejar import CookieJar, DefaultCookiePolicy
from random import random
from threading import Lock
from typing import Literal, Self, overload

import httpx
from aiolimiter import AsyncLimiter
from pydantic import SecretStr

from placebo.domain.errors import (
    CallBudgetExceeded,
    FreshResponseUnavailableError,
    InvalidUpstreamPayloadError,
    PlanUnavailable,
    RateLimited,
    ReplayMissError,
    UpstreamError,
    UpstreamNotFound,
)
from placebo.infrastructure.cache.sqlite_ttl import MAX_AGE_SECONDS, Payload, QueryValue, SQLiteTTLCache, request_key
from placebo.infrastructure.coingecko.credentials import KEY_HEADER, CredentialGuard
from placebo.infrastructure.coingecko.mappers import nonnegative_integer, normalize_json_numbers

BASE_URL = "https://pro-api.coingecko.com/api/v3"
PLAN_UNAVAILABLE = 10005
NOT_FOUND = 404
THROTTLED = 429
SERVER_ERROR = 500
SERVICE_UNAVAILABLE = 503
type CacheMode = Literal["live", "record", "replay"]

logger = logging.getLogger(__name__)
_in_request: ContextVar[bool] = ContextVar("coingecko_request", default=False)


def _safe_path(path: str) -> str:
    if path.startswith("/onchain/networks/solana/wallets/"):
        return "/onchain/networks/solana/wallets/{address}/trades"
    return path


class RedactWireLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Wire records can include response headers or exceptions containing reflected credentials.
        return not _in_request.get()


_wire_filter = RedactWireLogs()
for _name in (
    "http.cookiejar",
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
):
    logging.getLogger(_name).addFilter(_wire_filter)


class _ProcessRateLimit:
    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._lock = Lock()
        self._cooldown_until = float("-inf")
        self._limiters: dict[tuple[asyncio.AbstractEventLoop, int], AsyncLimiter] = {}
        self._last_send = float("-inf")
        self._last_spacing = 0.0

    def defer(self, seconds: float) -> None:
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, self._monotonic() + seconds)

    async def acquire(self, rpm: int) -> None:
        # AsyncLimiter is loop-bound. A shared gate also accounts for requests on other loops.
        loop = asyncio.get_running_loop()
        spacing = 60 / rpm
        with self._lock:
            for entry in tuple(self._limiters):
                if entry[0].is_closed():
                    del self._limiters[entry]
            key = (loop, rpm)
            if key not in self._limiters:
                self._limiters[key] = AsyncLimiter(1, spacing)
            limiter = self._limiters[key]
        await limiter.acquire()
        while True:
            with self._lock:
                now = self._monotonic()
                next_send = self._last_send + max(self._last_spacing, spacing)
                delay = max(next_send, self._cooldown_until) - now
                if delay <= 0:
                    self._last_send = now
                    self._last_spacing = spacing
                    return
            await self._sleep(delay)


_rate_limit = _ProcessRateLimit()


class _AuthHeaders(httpx.Headers):
    def __repr__(self) -> str:
        return repr(
            httpx.Headers([(key, "[secure]" if key == KEY_HEADER else value) for key, value in self.multi_items()])
        )

    def copy(self) -> Self:
        return type(self)(self)


class _CoinGeckoTransport(httpx.AsyncBaseTransport):
    def __init__(self, transport: httpx.AsyncBaseTransport, credential: CredentialGuard) -> None:
        self._transport = transport
        self._credential = credential

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.scheme != "https" or url.host != "pro-api.coingecko.com" or url.port not in (443, None):
            raise httpx.UnsupportedProtocol("Invalid CoinGecko transport destination")
        # HTTPX keeps its original request for caller diagnostics and redirect construction.
        wire = httpx.Request(
            request.method,
            url,
            headers=request.headers,
            stream=request.stream,
            extensions=request.extensions,
        )
        wire.headers = _AuthHeaders(wire.headers)
        wire.headers[KEY_HEADER] = self._credential.value()
        try:
            response = await self._transport.handle_async_request(wire)
            response.request = request
            return response
        finally:
            del wire.headers[KEY_HEADER]

    async def aclose(self) -> None:
        await self._transport.aclose()


@dataclass(frozen=True, slots=True)
class _Result:
    status: int
    retry_wait: float
    plan_unavailable: bool
    payload: Payload | None
    origin_at: float
    received_at: float
    age_seconds: int = 0
    date_at: float | None = None


def _validated[T](mapper: Callable[[Payload], T], payload: Payload, *, status: int | None = None) -> T | None:
    try:
        return mapper(payload)
    except InvalidUpstreamPayloadError:
        if status == HTTPStatus.OK:
            raise
        return None
    except ValueError, KeyError, TypeError, OverflowError, AttributeError, OSError:
        return None


@dataclass(frozen=True, slots=True)
class _Receipt:
    origin: float | None = None
    received: float | None = None
    age: int | None = None
    date: float | None = None


_EMPTY_RECEIPT = _Receipt()


class CoinGeckoClient:
    def __init__(  # noqa: PLR0913
        self,
        api_key: str | SecretStr | None,
        *,
        rpm: int = 450,
        timeout_seconds: float = 15,
        max_attempts: int = 3,
        cache: SQLiteTTLCache | None = None,
        mode: CacheMode = "live",
        fresh: bool = False,
        max_calls: int | None = None,
        reserve_usage: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        before_attempt: Callable[[], Callable[[], None] | None] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], float] = time.time,
        jitter: Callable[[], float] = random,
    ) -> None:
        if rpm < 1 or max_attempts < 1 or timeout_seconds <= 0 or (max_calls is not None and max_calls < 1):
            raise ValueError("Invalid CoinGecko client limits")
        if not api_key and mode != "replay":
            raise ValueError("COINGECKO_API_KEY is required")
        if mode == "replay" and cache is not None and not cache.read_only:
            raise ValueError("Replay requires a read-only cache")
        self._credential = CredentialGuard(SecretStr(api_key) if isinstance(api_key, str) else api_key)
        self._rpm = rpm
        self._max_attempts = max_attempts
        self._cache = cache
        self._mode = mode
        self._fresh = fresh
        self._max_calls = max_calls
        self._reserve_usage = reserve_usage
        self._before_attempt = before_attempt
        self._sleep = sleep
        self._now = now
        self._jitter = jitter
        self._attempts = 0
        self._task_attempts: ContextVar[int] = ContextVar("coingecko_task_attempts", default=0)
        self._task_limit: ContextVar[int | None] = ContextVar("coingecko_task_limit", default=None)
        self._receipt: ContextVar[_Receipt] = ContextVar("coingecko_receipt", default=_EMPTY_RECEIPT)
        self._http = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=timeout_seconds,
            transport=_CoinGeckoTransport(
                transport if transport is not None else httpx.AsyncHTTPTransport(trust_env=False), self._credential
            ),
            follow_redirects=False,
            trust_env=False,
            cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
        )

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def task_attempts(self) -> int:
        return self._task_attempts.get()

    @property
    def has_data_budget(self) -> bool:
        return self._has_budget("/onchain")

    @property
    def last_receipt_unix(self) -> float | None:
        return self._receipt.get().origin

    @property
    def last_received_at_unix(self) -> float | None:
        return self._receipt.get().received

    @property
    def last_response_age_seconds(self) -> int | None:
        return self._receipt.get().age

    @property
    def last_response_date_unix(self) -> float | None:
        return self._receipt.get().date

    async def __aenter__(self) -> CoinGeckoClient:
        await self._http.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._http.aclose()

    @contextmanager
    def limit_attempts(self, budget: int) -> Generator[None]:
        limit = self.task_attempts + budget
        outer = self._task_limit.get()
        token = self._task_limit.set(limit if outer is None else min(limit, outer))
        try:
            yield
        finally:
            self._task_limit.reset(token)

    def _has_budget(self, path: str) -> bool:
        limit = self._task_limit.get()
        if limit is not None and self.task_attempts >= limit:
            return False
        if self._max_calls is None:
            return True
        reserve = int(self._reserve_usage and path != "/key")
        return self._attempts < self._max_calls - reserve

    def _check_request(self, path: str, params: Mapping[str, QueryValue]) -> None:
        if not path.startswith("/") or path.startswith("//") or any(char in path for char in "?#\\"):
            raise UpstreamError("Invalid CoinGecko request path")
        values = (path, *params.keys(), *map(str, params.values()))
        if self._credential.contains(values):
            raise UpstreamError("Invalid CoinGecko request value")

    def now_unix(self) -> float:
        return self._now()

    async def _send(self, path: str, params: Mapping[str, QueryValue], backoff: float) -> _Result | None:
        await _rate_limit.acquire(self._rpm)
        if not self._has_budget(path):
            raise CallBudgetExceeded(f"GET {_safe_path(path)} (call budget exhausted)")
        token = _in_request.set(True)
        try:
            request = self._http.build_request("GET", path, params=params)
            settle = self._before_attempt() if self._before_attempt is not None else None
            sent_at = self._now()
            self._attempts += 1
            self._task_attempts.set(self.task_attempts + 1)
            response = await self._http.send(request, stream=True)
            received_at = self._now()
            status = response.status_code
            retry_after = self._retry_after(response, received_at)
            retry_wait = max(backoff, retry_after or 0) if status == THROTTLED or status >= SERVER_ERROR else 0
            if status == THROTTLED or (status == SERVICE_UNAVAILABLE and retry_after is not None):
                _rate_limit.defer(retry_wait)
            try:
                if settle is not None:
                    settle()
                try:
                    await response.aread()
                except httpx.HTTPError:
                    if response.is_success:
                        return None
                    return _Result(status, retry_wait, False, None, sent_at, received_at)
                return self._inspect_response(response, retry_wait, sent_at, self._now())
            finally:
                await response.aclose()
        except httpx.HTTPError, OSError:
            return None
        except httpx.InvalidURL, ValueError, OverflowError:
            raise UpstreamError(f"GET {_safe_path(path)} (invalid request or response)") from None
        finally:
            _in_request.reset(token)

    @staticmethod
    def _retry_after(response: httpx.Response, received_at: float) -> float | None:
        value = response.headers.get("Retry-After")
        if value is None:
            return None
        try:
            if value.isascii() and value.isdecimal():
                return float(int(value))
            when = parsedate_to_datetime(value)
            return max(0, when.timestamp() - received_at) if when.tzinfo is not None else None
        except ValueError, TypeError, OverflowError, OSError:
            return None

    @staticmethod
    def _json(response: httpx.Response) -> Payload | None:
        try:
            payload = normalize_json_numbers(response.json(parse_float=Decimal))
        except ValueError, InvalidOperation, RecursionError:
            return None
        return payload if isinstance(payload, dict) else None

    def _inspect_response(
        self, response: httpx.Response, retry_wait: float, sent_at: float, received_at: float
    ) -> _Result:
        status = response.status_code
        payload = self._json(response)
        error_status = payload.get("status") if payload is not None else None
        error_fields = error_status if isinstance(error_status, dict) else payload or {}
        unavailable = nonnegative_integer(error_fields.get("error_code")) == PLAN_UNAVAILABLE
        failure = _Result(status, retry_wait, unavailable, None, sent_at, received_at)
        if unavailable:
            return failure
        safe = payload if response.is_success and not self._credential.contains(payload) else None
        if safe is None and status != NOT_FOUND:
            return failure
        try:
            age_seconds = self._response_age(response)
            date_at = self._response_date(response)
        except ValueError, TypeError, OverflowError, OSError:
            if status == NOT_FOUND:
                return failure
            raise
        # Use 404s as evidence only with fresh response headers. HTTP Date has one-second precision.
        if status == NOT_FOUND and (
            age_seconds
            or "," in response.headers.get("Age", "")
            or date_at is None
            or not sent_at - 1 <= date_at <= received_at + 1
        ):
            return failure
        # RFC 9111 corrected initial age adds the time spent waiting for the response.
        origin = sent_at - age_seconds
        if date_at is not None:
            origin = min(origin, date_at)
        return _Result(status, retry_wait, unavailable, safe, origin, received_at, age_seconds, date_at)

    @staticmethod
    def _response_age(response: httpx.Response) -> int:
        ages = [age.strip() for age in response.headers.get("Age", "0").split(",")]
        if any(not age.isascii() or not age.isdecimal() for age in ages):
            raise ValueError("invalid Age header")
        return max(map(int, ages))

    @staticmethod
    def _response_date(response: httpx.Response) -> float | None:
        date = response.headers.get("Date")
        if date is None:
            return None
        when = parsedate_to_datetime(date)
        if when.tzinfo is None or (response.status_code == NOT_FOUND and format_datetime(when, usegmt=True) != date):
            raise ValueError("invalid Date header")
        return when.timestamp()

    @overload
    async def get(
        self, path: str, params: Mapping[str, QueryValue] | None = None, *, fresh: bool = False
    ) -> Payload: ...

    @overload
    async def get[T](
        self,
        path: str,
        params: Mapping[str, QueryValue] | None = None,
        *,
        mapper: Callable[[Payload], T],
        fresh: bool = False,
        cache_min_origin_unix: float | None = None,
    ) -> T: ...

    async def get[T](
        self,
        path: str,
        params: Mapping[str, QueryValue] | None = None,
        *,
        mapper: Callable[[Payload], T] | None = None,
        fresh: bool = False,
        cache_min_origin_unix: float | None = None,
    ) -> Payload | T:
        query = dict(params) if params is not None else {}
        self._check_request(path, query)
        # Usage counters and unvalidated transport calls are never persisted.
        cache = self._cache if mapper is not None and path != "/key" else None
        key = request_key("GET", path, query)
        if fresh and self._mode == "replay":
            raise FreshResponseUnavailableError(f"GET {_safe_path(path)} (fresh response unavailable in replay)")
        if cache is not None and mapper is not None and not fresh:
            cached = await self._get_cached(key, cache, mapper, cache_min_origin_unix)
            if cached is not None:
                return cached
        if self._mode == "replay":
            raise ReplayMissError(f"GET {_safe_path(path)} (replay miss)")

        payload, result = await self._fetch(path, query)
        mapped = payload if mapper is None else _validated(mapper, payload, status=result.status)
        if mapped is None:
            raise UpstreamError(f"GET {_safe_path(path)} (invalid response, {result.status})")
        origin = result.origin_at
        if origin < 0 or not 0 <= self._now() - origin <= MAX_AGE_SECONDS:
            raise UpstreamError(f"GET {_safe_path(path)} (response origin outside 24 hours)")
        if cache is not None and (cache_min_origin_unix is None or origin >= cache_min_origin_unix):
            await asyncio.to_thread(cache.put, key, payload, origin_at=origin)
        self._receipt.set(_Receipt(origin, result.received_at, result.age_seconds, result.date_at))
        return mapped

    async def _fetch(self, path: str, query: Mapping[str, QueryValue]) -> tuple[Payload, _Result]:
        attempts = 1 if path == "/key" and self._reserve_usage else self._max_attempts
        for attempt in range(attempts):
            if not self._has_budget(path):
                raise CallBudgetExceeded(f"GET {_safe_path(path)} (call budget exhausted)")
            backoff = 2**attempt + self._jitter()
            result = await self._send(path, query, backoff)
            can_retry = attempt + 1 < attempts and self._has_budget(path)
            if result is None:
                if not can_retry:
                    raise UpstreamError(f"GET {_safe_path(path)} (transport error)")
                await self._sleep(backoff)
                continue
            logger.debug("GET %s (%d)", _safe_path(path), result.status)
            if result.plan_unavailable:
                raise PlanUnavailable(f"GET {_safe_path(path)} ({result.status})")
            if result.status == NOT_FOUND and result.date_at is not None:
                self._receipt.set(_Receipt(result.origin_at, result.received_at, result.age_seconds, result.date_at))
                raise UpstreamNotFound(f"GET {_safe_path(path)} ({result.status})")
            if result.payload is not None:
                return result.payload, result
            retryable = result.status in (NOT_FOUND, THROTTLED) or result.status >= SERVER_ERROR
            if not retryable or not can_retry:
                error = RateLimited if result.status == THROTTLED else UpstreamError
                raise error(f"GET {_safe_path(path)} ({result.status})")
            await self._sleep(backoff if result.status == NOT_FOUND else result.retry_wait)
        raise AssertionError("CoinGecko request loop exhausted")

    async def _get_cached[T](
        self, query_key: str, cache: SQLiteTTLCache, mapper: Callable[[Payload], T], min_origin_unix: float | None
    ) -> T | None:
        if self._mode == "record" or (self._mode == "live" and self._fresh):
            return None
        hit = await asyncio.to_thread(cache.lookup, query_key)
        if hit is None or (min_origin_unix is not None and hit.stored_at < min_origin_unix):
            return None
        mapped = _validated(mapper, hit.payload) if not self._credential.contains(hit.payload) else None
        if mapped is not None and cache.is_fresh(hit.stored_at):
            self._receipt.set(_Receipt(origin=hit.stored_at))
            return mapped
        await asyncio.to_thread(cache.discard, query_key, hit)
        return None
