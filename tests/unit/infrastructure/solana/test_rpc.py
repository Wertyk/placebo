import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from http import cookiejar

import httpx
import pytest

from placebo.application.ports_onchain import OnchainReadError
from placebo.infrastructure.solana.rpc import RpcCallBudgetError, SolanaRpc


@dataclass
class Clock:
    ticks: float = 0

    def monotonic(self) -> float:
        return self.ticks

    def sleep(self, seconds: float) -> None:
        self.ticks += seconds

    def utcnow(self) -> datetime:
        return datetime.fromtimestamp(self.ticks, UTC)


def test_spacing_retries_and_retry_after() -> None:
    clock = Clock()
    calls: list[float] = []
    block_time = 7
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.Response(503),
            httpx.Response(503, headers={"Retry-After": "Thu, 01 Jan 1970 00:00:15 GMT"}),
            httpx.Response(200, json={"result": block_time}),
            httpx.Response(200, json={"result": None}),
        ]
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["method"] == "getBlockTime"
        calls.append(clock.ticks)
        return next(responses)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(
            client,
            "https://rpc.example",
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            utcnow=clock.utcnow,
            jitter=lambda: 0.25,
        )
        assert rpc.call("getBlockTime", [1]) == block_time
        assert rpc.call("getBlockTime", [1]) is None
        assert rpc.calls == len(calls)
    assert calls == pytest.approx([0, 3, 5.5, 15, 15.55])


def test_retry_limit_is_reported() -> None:
    clock = Clock()
    max_retries = 1
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429))) as client:
        rpc = SolanaRpc(
            client,
            "https://rpc.example",
            max_retries=max_retries,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            jitter=lambda: 0,
        )
        with pytest.raises(OnchainReadError, match=r"getBlockTime.*429"):
            rpc.call("getBlockTime", [1])
        assert rpc.calls == 1 + max_retries


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError, httpx.ProxyError])
def test_transient_transport_failure_retries(error: type[httpx.RequestError]) -> None:
    clock = Clock()
    attempts: list[float] = []

    def handle(_request: httpx.Request) -> httpx.Response:
        attempts.append(clock.ticks)
        if len(attempts) == 1:
            raise error("test transport failure")
        return httpx.Response(200, json={"result": {}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(client, "https://rpc.example", sleep=clock.sleep, monotonic=clock.monotonic, jitter=lambda: 0)
        assert rpc.call("getTransaction", []) == {}
        assert rpc.calls == len(attempts)
    assert attempts == [0, 1]


@pytest.mark.parametrize(
    ("error", "budget", "attempts"),
    [
        (httpx.RemoteProtocolError, None, 3),
        (httpx.RemoteProtocolError, 2, 2),
        (httpx.LocalProtocolError, None, 1),
        (httpx.UnsupportedProtocol, None, 1),
        (httpx.InvalidURL, None, 1),
    ],
)
def test_transport_errors_stop_at_retry_or_budget_limit(
    error: type[Exception], budget: int | None, attempts: int
) -> None:
    clock = Clock()

    def handle(_request: httpx.Request) -> httpx.Response:
        raise error("https://rpc.example/secret")

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(
            client,
            "https://rpc.example",
            max_retries=2,
            max_calls=budget,
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            jitter=lambda: 0,
        )
        with pytest.raises(OnchainReadError, match=rf"^getTransaction request failed \({error.__name__}\)$"):
            rpc.call("getTransaction", [])
        assert rpc.calls == attempts
        if budget is not None:
            with pytest.raises(RpcCallBudgetError):
                rpc.call("getTransaction", [])
            assert rpc.calls == attempts


def test_successful_request_redacts_path_and_query_in_transport_logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cookiejar, "debug", True)

    def handle(request: httpx.Request) -> httpx.Response:
        logging.getLogger("httpcore.connection").info("Request transport URL is %s", request.url)
        assert "cookie" not in request.headers
        return httpx.Response(200, json={"result": None}, headers={"Set-Cookie": "routing=1; path=/health"})

    with caplog.at_level(logging.DEBUG), httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(client, "https://rpc.example/path-AUDIT_SENTINEL?api-key=QUERY_SENTINEL", min_interval=0)
        assert rpc.call("getBlockTime", [1]) is None
        assert rpc.call("getBlockTime", [2]) is None
        assert not client.cookies

    assert {"httpx", "httpcore.connection"} <= {record.name for record in caplog.records}
    assert "AUDIT_SENTINEL" not in caplog.text
    assert "QUERY_SENTINEL" not in caplog.text


@pytest.mark.parametrize("method", ["getSlot", "getBlockTime"])
@pytest.mark.parametrize("recovers", [False, True])
def test_block_status_not_available_has_bounded_backoff(method: str, recovers: bool) -> None:
    clock = Clock()
    calls: list[float] = []

    def handle(_: httpx.Request) -> httpx.Response:
        calls.append(clock.ticks)
        if recovers and len(calls) > 1:
            return httpx.Response(200, json={"result": 42})
        return httpx.Response(200, json={"error": {"code": -32014}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(
            client, "https://rpc.example", max_retries=1, monotonic=clock.monotonic, sleep=clock.sleep, jitter=lambda: 0
        )
        if recovers:
            assert rpc.call(method, []) == 42  # noqa: PLR2004
        else:
            with pytest.raises(OnchainReadError, match="-32014"):
                rpc.call(method, [])
    assert calls == [0, 1]


@pytest.mark.parametrize("code", [-32005, -32019])
def test_unhealthy_node_and_unreachable_long_term_storage_are_retried(code: int) -> None:
    clock = Clock()
    calls: list[float] = []

    def handle(_: httpx.Request) -> httpx.Response:
        calls.append(clock.ticks)
        if len(calls) > 1:
            return httpx.Response(200, json={"result": []})
        return httpx.Response(200, json={"error": {"code": code}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(
            client, "https://rpc.example", max_retries=1, monotonic=clock.monotonic, sleep=clock.sleep, jitter=lambda: 0
        )
        assert rpc.call("getSignaturesForAddress", ["addr", {"limit": 1}]) == []
    assert calls == [0, 1]


def test_timeout_is_retried_with_backoff() -> None:
    clock = Clock()
    calls: list[float] = []

    def handle(_: httpx.Request) -> httpx.Response:
        calls.append(clock.ticks)
        if len(calls) == 1:
            raise httpx.ReadTimeout("transient")
        return httpx.Response(200, json={"result": None})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        rpc = SolanaRpc(
            client, "https://rpc.example", max_retries=1, monotonic=clock.monotonic, sleep=clock.sleep, jitter=lambda: 0
        )
        assert rpc.call("getBlockTime", [1]) is None
    assert calls == [0, 1]
