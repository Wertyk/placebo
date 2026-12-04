"""Per-client token buckets."""

from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from ipaddress import ip_address
from math import ceil
from threading import Lock
from typing import Literal

from fastapi import HTTPException, Request

type RouteGroup = Literal[
    "run",
    "normalize",
    "read",
    "registry_unsigned",
    "registry_status",
    "registry_payload",
    "registry_read",
    "registry_verify",
]


@dataclass(frozen=True, slots=True)
class Rate:
    per_minute: int
    burst: int

    def __post_init__(self) -> None:
        if self.per_minute <= 0 or self.burst <= 0:
            raise ValueError("rate and burst must be positive")


DEFAULT_RATES: dict[RouteGroup, Rate] = {
    "run": Rate(10, 3),
    "normalize": Rate(60, 60),
    "read": Rate(120, 120),
    "registry_unsigned": Rate(10, 10),
    "registry_status": Rate(60, 60),
    "registry_payload": Rate(10, 3),
    "registry_read": Rate(30, 30),
    "registry_verify": Rate(30, 30),
}
MAX_CLIENT_KEYS = 10_000
WALLET_AUDITS_PER_HOUR = 3
_HOUR = 3600


class TokenBuckets:
    def __init__(
        self, rates: dict[RouteGroup, Rate], clock: Callable[[], float], *, capacity: int = MAX_CLIENT_KEYS
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._rates = rates
        self._clock = clock
        self._capacity = capacity
        self._buckets: OrderedDict[tuple[str, RouteGroup], tuple[Fraction, Fraction]] = OrderedDict()
        self._wallet_requests: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()

    def retry_after(self, host: str, group: RouteGroup) -> int | None:
        key = (host, group)
        rate = self._rates[group]
        refill = Fraction(rate.per_minute, 60)
        with self._lock:
            # Use the clock's decimal readings so fractional seconds and refill rates stay exact.
            now = Fraction(str(self._clock()))
            burst = Fraction(rate.burst)
            tokens, last = self._buckets.pop(key, (burst, now))
            available = min(burst, tokens + max(Fraction(0), now - last) * refill)
            allowed = available >= 1
            self._buckets[key] = (available - 1 if allowed else available, max(now, last))
            if len(self._buckets) > self._capacity:
                self._buckets.popitem(last=False)
            return None if allowed else ceil((1 - available) / refill)

    def wallet_retry_after(self, host: str) -> int | None:
        with self._lock:
            now = self._clock()
            cutoff = now - _HOUR
            # Keys are ordered by the last admission, which is when their last
            # unexpired record can be reclaimed. Refusals leave that order intact.
            while self._wallet_requests:
                oldest = next(iter(self._wallet_requests.values()))
                if oldest[-1] > cutoff:
                    break
                self._wallet_requests.popitem(last=False)
            recent = self._wallet_requests.get(host)
            if recent is None:
                if len(self._wallet_requests) == self._capacity:
                    oldest = next(iter(self._wallet_requests.values()))
                    return ceil(oldest[-1] + _HOUR - now)
                recent = deque()
            while recent and recent[0] <= cutoff:
                recent.popleft()
            if len(recent) >= WALLET_AUDITS_PER_HOUR:
                return ceil(recent[0] + _HOUR - now)
            recent.append(now)
            self._wallet_requests[host] = recent
            self._wallet_requests.move_to_end(host)
            return None


def _client_ip(request: Request) -> str:
    host = request.client.host if request.client else ""
    if request.app.state.trust_fly_proxy:
        # Fly Proxy sets this header to the IP of its client.
        # https://fly.io/docs/networking/request-headers/#fly-client-ip
        forwarded = request.headers.getlist("fly-client-ip")
        if len(forwarded) == 1 and "%" not in forwarded[0]:
            with suppress(ValueError):
                host = str(ip_address(forwarded[0]))
    return host


def _require_rate(retry: int | None) -> None:
    if retry is not None:
        raise HTTPException(429, "Request limit exceeded.", headers={"Retry-After": str(retry)})


def wallet_audit_rate_limit(request: Request) -> None:
    _require_rate(request.app.state.rate_limiter.wallet_retry_after(_client_ip(request)))


def rate_limit(group: RouteGroup) -> Callable[[Request], None]:
    def check(request: Request) -> None:
        _require_rate(request.app.state.rate_limiter.retry_after(_client_ip(request), group))

    return check
