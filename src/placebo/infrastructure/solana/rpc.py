"""Sequential, paced Solana JSON-RPC over HTTP."""

import logging
import threading
import time
from collections.abc import Callable, Container, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.cookiejar import CookieJar, DefaultCookiePolicy
from random import SystemRandom
from typing import cast

import httpx

from placebo.application.ports_onchain import OnchainReadError
from placebo.infrastructure.solana.settings import DEFAULT_MIN_INTERVAL_SECONDS

_SERVER_ERROR = 500
_HTTP_RATE_LIMIT = 429
_SEND_PREFLIGHT_FAILURE = -32002
# Agave codes: -32005 NodeUnhealthy, -32014 BlockStatusNotAvailableYet, -32016 MinContextSlotNotReached,
# -32019 LongTermStorageUnreachable (observed live on the public endpoint while paging history).
_TRANSIENT_RPC_ERRORS = {-32005, -32014, -32016, -32019}
_TRANSIENT_TRANSPORT_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError, httpx.ProxyError)
_RANDOM = SystemRandom()


class RpcResponseError(OnchainReadError):
    """A JSON-RPC error with a provider-supplied code."""

    def __init__(self, method: str, code: int) -> None:
        super().__init__(f"{method} returned JSON-RPC error {code}")
        self.code = code


class RpcBlockhashNotFoundError(RpcResponseError):
    """Send preflight reported the BlockhashNotFound transaction error."""


class RpcCallBudgetError(OnchainReadError):
    """The client has no remaining HTTP attempts."""


class SolanaRpc:
    def __init__(  # noqa: PLR0913
        self,
        client: httpx.Client,
        url: str,
        *,
        min_interval: float = DEFAULT_MIN_INTERVAL_SECONDS,
        max_retries: int = 5,
        max_calls: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        utcnow: Callable[[], datetime] = lambda: datetime.now(UTC),
        jitter: Callable[[], float] = _RANDOM.random,
    ) -> None:
        # JSON-RPC is stateless. Disable both Set-Cookie formats before the jar can process paths.
        client.cookies = CookieJar(DefaultCookiePolicy(netscape=False, rfc2965=False))
        self._client = client
        self._url = url
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._max_calls = max_calls
        self._monotonic = monotonic
        self._sleep = sleep
        self._utcnow = utcnow
        self._jitter = jitter
        self._last_request: float | None = None
        self.calls = 0

    def sleep(self, seconds: float) -> None:
        """Use the same sleeper as RPC pacing and transport retries."""
        self._sleep(seconds)

    def call(self, method: str, params: list[object], *, raise_on_codes: Container[int] = ()) -> object:
        remaining = self._max_retries + 1
        if self._max_calls is not None:
            remaining = min(remaining, self._max_calls - self.calls)
            if remaining <= 0:
                raise RpcCallBudgetError("Solana RPC call budget exhausted")
        for attempt in range(remaining):
            last_attempt = attempt == remaining - 1
            try:
                result = self._attempt(method, params)
            except _TRANSIENT_TRANSPORT_ERRORS as exc:
                if last_attempt:
                    raise OnchainReadError(f"{method} request failed ({type(exc).__name__})") from None
                retry_delay = 0.0
            except (httpx.RequestError, httpx.InvalidURL) as exc:
                raise OnchainReadError(f"{method} request failed ({type(exc).__name__})") from None
            except RpcResponseError as exc:
                if last_attempt or exc.code not in _TRANSIENT_RPC_ERRORS or exc.code in raise_on_codes:
                    raise
                retry_delay = 0.0
            else:
                if not isinstance(result, httpx.Response):
                    return result
                if last_attempt:
                    raise OnchainReadError(f"{method} returned HTTP {result.status_code} after {attempt + 1} attempts")
                retry_delay = self._retry_after(result)
            backoff = 2**attempt * (1 + self._jitter())
            self._sleep(max(backoff, retry_delay, self._min_interval))
        raise OnchainReadError(f"{method} retry limit exhausted")

    def _attempt(self, method: str, params: list[object]) -> object:
        response = self._send(method, params)
        if response.status_code == _HTTP_RATE_LIMIT or response.status_code >= _SERVER_ERROR:
            return response
        return self._result(method, response)

    def _send(self, method: str, params: list[object]) -> httpx.Response:
        if self._last_request is not None:
            remaining = self._last_request + self._min_interval - self._monotonic()
            if remaining > 0:
                self._sleep(remaining)
        self._last_request = self._monotonic()
        self.calls += 1
        with _redact_transport_logs():
            return self._client.post(
                self._url, json={"jsonrpc": "2.0", "id": self.calls, "method": method, "params": params}
            )

    @staticmethod
    def _result(method: str, response: httpx.Response) -> object:
        if not response.is_success:
            raise OnchainReadError(f"{method} returned HTTP {response.status_code}")
        try:
            payload = cast("dict[str, object]", response.json())
            error = payload.get("error")
            if isinstance(error, dict) and type(code := error.get("code")) is int:
                data = error.get("data")
                if (
                    method == "sendTransaction"
                    and code == _SEND_PREFLIGHT_FAILURE
                    and isinstance(data, dict)
                    and data.get("err") == "BlockhashNotFound"
                ):
                    raise RpcBlockhashNotFoundError(method, code)
                raise RpcResponseError(method, code)
            return payload["result"]
        except AttributeError, KeyError, TypeError, ValueError:
            raise OnchainReadError(f"{method} returned an invalid JSON-RPC response") from None

    def _retry_after(self, response: httpx.Response) -> float:
        value = response.headers.get("Retry-After")
        if not value:
            return 0
        if value.isascii() and value.isdecimal():
            return int(value)
        try:
            return (parsedate_to_datetime(value) - self._utcnow()).total_seconds()
        except TypeError, ValueError, OverflowError:
            return 0


class _RedactTransportLogs(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._thread = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        if threading.get_ident() == self._thread and (
            record.name.split(".")[0] in ("httpx", "httpcore") or record.name == "http.cookiejar"
        ):
            record.msg = "Solana RPC transport details redacted"
            record.args = ()
            record.exc_info = record.exc_text = record.stack_info = None
        return True


@contextmanager
def _redact_transport_logs() -> Generator[None]:
    # HTTP Core traces are emitted on child loggers. Root handlers also cover
    # children first created during the request.
    logger_names = ("httpx", "httpcore", "http.cookiejar")
    loggers = [logging.getLogger(name) for name in logger_names]
    loggers.extend(
        logger
        for name, logger in logging.Logger.manager.loggerDict.copy().items()
        if isinstance(logger, logging.Logger) and name.startswith(("httpx.", "httpcore."))
    )
    targets = [*loggers, *logging.getLogger().handlers]
    redaction = _RedactTransportLogs()
    for target in targets:
        target.addFilter(redaction)
    try:
        yield
    finally:
        for target in targets:
            target.removeFilter(redaction)
