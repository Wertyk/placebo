import asyncio
import logging
import re
import traceback
from base64 import b64encode, urlsafe_b64encode
from collections.abc import AsyncIterator
from datetime import timedelta
from email.utils import formatdate
from http import HTTPStatus, cookiejar
from pathlib import Path

import httpx
import pytest

from placebo.application.use_cases.build_cohort import CohortWindow, build_cohort
from placebo.domain.errors import CallBudgetExceeded, PlanUnavailable, RateLimited, UpstreamError, UpstreamNotFound
from placebo.domain.universe.migration import WSOL_MINT
from placebo.infrastructure.cache.sqlite_ttl import (
    MAX_AGE_SECONDS,
    MAX_EFFECTIVE_AGE_SECONDS,
    CachedResponse,
    Payload,
    QueryValue,
    SQLiteTTLCache,
    request_key,
)
from placebo.infrastructure.coingecko import client as client_module
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.endpoints import CoinGecko
from tests.application.use_cases.test_build_cohort import END, GRID, NOW, START, WINDOW, Source

SENTINEL = "private-test-value"


@pytest.fixture(autouse=True)
def fake_process_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0

    async def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        client_module, "_rate_limit", client_module._ProcessRateLimit(monotonic=lambda: now, sleep=advance)
    )


@pytest.mark.parametrize("status", [401, 429, 500, None, 200])
def test_authentication_failures_and_echoes_are_safe(
    status: int | None, tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.DEBUG)
    path = "/onchain/categories"
    clean = {"data": [{"id": "test-category", "attributes": {"name": "Clean response"}}]}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-cg-pro-api-key"] == SENTINEL
        assert SENTINEL not in str(request.url)
        logging.getLogger("httpcore.http11").debug("header %s", request.headers)
        if request.url.params["page"] == "1":
            return httpx.Response(200, json=clean)
        if status is None:
            raise httpx.ReadTimeout(SENTINEL, request=request)
        return httpx.Response(status, json={**clean, "message": SENTINEL}, headers={"x-echo": SENTINEL})

    async def run() -> None:
        cache_path = tmp_path / ".cache" / "cache.sqlite3"
        cache = SQLiteTTLCache(cache_path, ttl_seconds=3600)
        async with CoinGeckoClient(
            SENTINEL, transport=httpx.MockTransport(respond), cache=cache, max_attempts=1
        ) as client:
            adapter = CoinGecko(client)
            assert await adapter.categories(page=1)
            assert cache.get(request_key("GET", path, {"page": 1})) == clean
            with pytest.raises(RateLimited if status == HTTPStatus.TOO_MANY_REQUESTS else UpstreamError) as error:
                await adapter.categories(page=2)
            assert cache.get(request_key("GET", path, {"page": 2})) is None
            assert error.value.__context__ is None
            assert SENTINEL not in repr(client)
            assert SENTINEL not in str(error.value)
            assert SENTINEL not in repr(error.value)
        assert SENTINEL.encode() not in cache_path.read_bytes()
        assert all(SENTINEL not in repr(record.__dict__) for record in caplog.records)

    asyncio.run(run())


@pytest.mark.parametrize("retry_after", ["9", "Thu, 01 Jan 1970 00:01:49 GMT"])
def test_retry_and_plan_mapping(retry_after: str) -> None:
    statuses = iter([429, 503, 200, 403])
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def respond(_request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status == HTTPStatus.TOO_MANY_REQUESTS:
            return httpx.Response(status, headers={"Retry-After": retry_after})
        if status == HTTPStatus.FORBIDDEN:
            return httpx.Response(status, json={"status": {"error_code": 10005}})
        return httpx.Response(status, json={"ok": True})

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL, transport=httpx.MockTransport(respond), sleep=sleep, jitter=lambda: 0.25, now=lambda: 100.0
        ) as client:
            assert await client.get("/test") == {"ok": True}
            assert sleeps == [9, 2.25]
            with pytest.raises(PlanUnavailable, match=re.escape("GET /test (403)")):
                await client.get("/test")

    asyncio.run(run())


@pytest.mark.parametrize(
    "headers",
    [
        {"Age": "172800", "Date": formatdate(100, usegmt=True)},
        {"Age": "1", "Date": formatdate(100, usegmt=True)},
        {"Age": "0, 172800", "Date": formatdate(100, usegmt=True)},
        {"Age": "0", "Date": formatdate(98, usegmt=True)},
        {"Age": "0", "Date": formatdate(102, usegmt=True)},
        {"Age": "0", "Date": "invalid"},
        {"Age": "0", "Date": formatdate(100, usegmt=True) + " +0800"},
        {"Age": "0", "Date": formatdate(100, usegmt=True).replace("Thu,", "Sun,")},
        {"Age": "0", "Date": formatdate(100, usegmt=True).replace("GMT", "+0000")},
        {"Age": "0"},
        {"Age": "invalid", "Date": formatdate(100, usegmt=True)},
    ],
)
def test_stale_or_unverifiable_404s_are_retried_without_becoming_not_found(headers: dict[str, str]) -> None:
    sleeps: list[float] = []
    max_attempts = 2

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            transport=httpx.MockTransport(lambda _: httpx.Response(404, headers=headers)),
            now=lambda: 100.5,
            max_attempts=max_attempts,
            sleep=sleep,
            jitter=lambda: 0,
        ) as client:
            with pytest.raises(UpstreamError) as error:
                await client.get("/test")
            assert type(error.value) is UpstreamError
            assert client.last_receipt_unix is None
            assert client.attempts == max_attempts
            assert sleeps == [1]

    asyncio.run(run())


def test_fresh_404_keeps_server_date_as_origin() -> None:
    server_date, received = 100, 100.5
    headers = {"Age": "0", "Date": formatdate(server_date, usegmt=True)}

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            transport=httpx.MockTransport(lambda _: httpx.Response(404, headers=headers)),
            now=lambda: received,
        ) as client:
            with pytest.raises(UpstreamNotFound):
                await client.get("/test", fresh=True)
            assert client.last_receipt_unix == client.last_response_date_unix == server_date
            assert client.last_received_at_unix == received
            assert client.attempts == 1

    asyncio.run(run())


@pytest.mark.parametrize("received", [100, 100.75])
def test_fresh_404_accepts_clock_skew_and_caps_origin_at_send(received: float) -> None:
    sent, server_date = 100, 101
    times = iter((sent, received, received))

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(404, headers={"Date": formatdate(server_date, usegmt=True)})
            ),
            now=lambda: next(times, received),
            max_attempts=1,
        ) as client:
            with pytest.raises(UpstreamNotFound):
                await client.get("/test", fresh=True)
            assert client.last_receipt_unix == sent
            assert client.last_response_date_unix == server_date
            assert client.last_received_at_unix == received
            assert client.attempts == 1

    asyncio.run(run())


@pytest.mark.parametrize("pair_matches", [True, False])
def test_malformed_http_200_chart_blocks_exclusion_only_for_the_matched_pair(pair_matches: bool) -> None:
    pool, chart_calls = "pool", 0
    pool_path = f"/api/v3/onchain/networks/solana/pools/{pool}"
    pool_lookups: list[str] = []
    date = {"Date": formatdate(NOW.timestamp(), usegmt=True)}

    async def sleep(_seconds: float) -> None:
        assert chart_calls == 1

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal chart_calls
        path = request.url.path
        if path == f"{pool_path}/ohlcv/minute":
            chart_calls += 1
            if chart_calls == 1:
                launch = int(GRID.timestamp())
                malformed = {
                    "meta": {
                        "base": {"address": f"mint-{pool}" if pair_matches else "other"},
                        "quote": {"address": WSOL_MINT},
                    },
                    "data": {"attributes": {"ohlcv_list": [[launch, 1, 2, 1, 2, 1], [launch + 300, 2, 1, 1, 2, 1]]}},
                }
                return httpx.Response(200, json=malformed, headers=date)
        elif path == pool_path:
            pool_lookups.append(path)
        else:
            assert path == "/api/v3/onchain/pools/megafilter"
            return httpx.Response(200, json={"data": []}, headers=date)
        return httpx.Response(404, headers=date)

    async def run() -> None:
        window = CohortWindow(START - timedelta(seconds=1), END, END, forward=True)
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(respond), now=NOW.timestamp) as client:
            built = await build_cohort(
                Source((pool,)),
                CoinGecko(client),
                window,
                is_canonical_pool=lambda _: True,
                clock=lambda: NOW,
                sleep=sleep,
            )

        assert (built.report.candle_retried, chart_calls) == (1, 2)
        assert built.report.no_trade_pool_ids == ()
        if pair_matches:
            assert [gap.reason for gap in built.report.candle_gaps] == ["chart_not_found_after_data"]
            assert built.report.coingecko_unindexed_pool_ids == ()
            assert pool_lookups == []
        else:
            assert built.report.candle_gaps == ()
            assert built.report.coingecko_unindexed_pool_ids == (pool,)
            assert pool_lookups == [pool_path]

    asyncio.run(run())


@pytest.mark.parametrize("retains_bar", [False, True], ids=["drops-bar", "retains-bar"])
def test_paginated_candle_retry_preserves_bar_beyond_cursor(retains_bar: bool) -> None:
    launch = int(GRID.timestamp())
    cutoff = GRID + timedelta(minutes=75)
    first_cursor = int(cutoff.timestamp()) - 1
    retry_bars = (65, 60, 0) if retains_bar else (60, 0)
    pages = iter(
        [
            ("token", first_cursor, (60,)),
            ("token", launch + 60 * 60, (65, 60, 3, 0)),
            ("token", first_cursor, retry_bars),
            ("usd", first_cursor, retry_bars),
        ]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v3/onchain/pools/megafilter":
            return httpx.Response(200, json={"data": []})
        assert request.url.path == "/api/v3/onchain/networks/solana/pools/pool/ohlcv/minute"
        currency, cursor, bars = next(pages)
        assert (request.url.params["currency"], request.url.params["before_timestamp"]) == (currency, str(cursor))
        return httpx.Response(
            200,
            json={
                "meta": {"base": {"address": "mint-pool"}, "quote": {"address": WSOL_MINT}},
                "data": {"attributes": {"ohlcv_list": [[launch + minute * 60, 1, 1, 1, 1, 1] for minute in bars]}},
            },
        )

    async def sleep(_seconds: float) -> None:
        pass

    async def run() -> None:
        window = CohortWindow(START - timedelta(seconds=1), cutoff, cutoff, forward=True)
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(respond), now=NOW.timestamp) as client:
            built = await build_cohort(
                Source(("pool",)),
                CoinGecko(client),
                window,
                is_canonical_pool=lambda _: True,
                clock=lambda: NOW,
                sleep=sleep,
            )

        assert next(pages, None) is None
        assert (built.cohort is not None) == retains_bar
        assert (built.report.candle_retried, built.report.candle_recovered) == (1, int(retains_bar))
        assert [gap.reason for gap in built.report.candle_gaps] == ([] if retains_bar else ["retry_lost_bars"])

    asyncio.run(run())


@pytest.mark.parametrize("status", [200, 404, 503])
def test_plan_error_takes_precedence_over_http_status_and_freshness(status: int) -> None:
    response = httpx.Response(status, json={"status": {"error_code": 10005}}, headers={"Age": "invalid"})

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(lambda _: response)) as client:
            with pytest.raises(PlanUnavailable):
                await client.get("/test")
            assert client.attempts == 1

    asyncio.run(run())


def test_empty_replay_cache_does_not_count_a_candle_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cache = SQLiteTTLCache(tmp_path / ".cache" / "empty.sqlite3", ttl_seconds=60, now=NOW.timestamp, read_only=True)

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            cache=cache,
            mode="replay",
            transport=httpx.MockTransport(lambda _: pytest.fail("Replay dispatched an HTTP request")),
            now=NOW.timestamp,
        ) as client:
            built = await build_cohort(
                Source(("pool",)),
                CoinGecko(client),
                WINDOW,
                is_canonical_pool=lambda _: True,
                clock=lambda: NOW,
                sleep=asyncio.sleep,
            )
            assert built.report.api_calls == 0
            assert built.report.candle_retried == built.report.candle_recovered == 0
            assert [gap.reason for gap in built.report.candle_gaps] == ["replay_miss"]

    asyncio.run(run())


def test_physical_budget_reserves_final_usage_call() -> None:
    paths: list[str] = []
    budget = 4

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path.removeprefix("/api/v3"))
        return httpx.Response(200, json={}) if paths[-1] == "/key" else httpx.Response(503)

    async def run() -> None:
        async def sleep(_seconds: float) -> None:
            pass

        async with CoinGeckoClient(
            SENTINEL, transport=httpx.MockTransport(respond), sleep=sleep, max_calls=budget, reserve_usage=True
        ) as client:
            await client.get("/key")
            with pytest.raises(UpstreamError):
                await client.get("/test")
            await client.get("/key")
            assert client.attempts == budget
        assert paths == ["/key", "/test", "/test", "/key"]

    asyncio.run(run())


class _BrokenBody(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"ok":'
        raise httpx.ReadError("broken body")


@pytest.mark.parametrize(("path", "budget", "expected"), [("/test", 4, 3), ("/test", 3, 2), ("/key", 4, 1)])
def test_transport_and_body_read_failures_use_backoff_and_budget(path: str, budget: int, expected: int) -> None:
    sent = 0
    sleeps: list[float] = []
    body_failure_attempt = 2
    successful_attempt = 3

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        if sent == 1:
            raise httpx.RemoteProtocolError(SENTINEL)
        if sent == body_failure_attempt:
            return httpx.Response(200, stream=_BrokenBody())
        return httpx.Response(200, json={"ok": True})

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            transport=httpx.MockTransport(respond),
            sleep=sleep,
            jitter=lambda: 0.25,
            max_calls=budget,
            reserve_usage=True,
        ) as client:
            if expected == successful_attempt:
                assert await client.get(path) == {"ok": True}
            else:
                with pytest.raises(UpstreamError, match=r"\(transport error\)$") as error:
                    await client.get(path)
                assert error.value.__context__ is None
            assert sleeps == [1.25, 2.25][: expected - 1]
            assert client.attempts == client.task_attempts == sent == expected
            if path != "/key":
                with pytest.raises(CallBudgetExceeded, match="call budget exhausted"):
                    await client.get(path)
                assert client.attempts == sent == expected

    asyncio.run(run())


def test_record_fresh_and_replay_only_unexpired_responses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    requests = 0
    clock = 100.0
    path = tmp_path / ".cache" / "coingecko.sqlite3"

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"page": int(request.url.params["page"]), "requests": requests})

    def now() -> float:
        return clock

    async def run() -> None:
        nonlocal clock
        cache = SQLiteTTLCache(path, ttl_seconds=60, now=now)
        transport = httpx.MockTransport(respond)
        query = {"page": 2, "flag": True}
        async with CoinGeckoClient(SENTINEL, transport=transport, cache=cache, mode="record", now=now) as client:
            await client.get("/pools", query, mapper=dict)
            saved = await client.get("/pools", query, mapper=dict)
        replay = SQLiteTTLCache(path, ttl_seconds=60, now=now, read_only=True)
        async with CoinGeckoClient(None, transport=transport, cache=replay, mode="replay") as client:
            assert await client.get("/pools", {"flag": True, "page": 2}, mapper=dict) == saved
            with pytest.raises(UpstreamError, match="fresh response unavailable in replay"):
                await client.get("/pools", query, mapper=dict, fresh=True)
            clock += 61
            with pytest.raises(UpstreamError, match="replay miss"):
                await client.get("/pools", query, mapper=dict)
            assert client.attempts == 0
        assert SENTINEL.encode() not in path.read_bytes()

    asyncio.run(run())
    assert requests == len(("first capture", "fresh capture"))


@pytest.mark.parametrize(
    ("age", "date", "origin"),
    [("3", None, 97), ("3", 98, 97), ("1", 96, 96), (None, 99, 99), ("0, 45", 98, 55), ("45, 0", 98, 55)],
)
def test_origin_is_preserved_in_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: str | None, date: int | None, origin: int
) -> None:
    monkeypatch.chdir(tmp_path)
    headers = {} if date is None else {"Date": f"Thu, 01 Jan 1970 00:01:{date - 60:02} GMT"}
    if age is not None:
        headers["Age"] = age
    path = "/pools"
    clock = 100

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal clock
        clock += 4
        return httpx.Response(200, json={"data": []}, headers=headers)

    async def run() -> None:
        cache = SQLiteTTLCache(tmp_path / ".cache" / "origin.sqlite3", ttl_seconds=60, now=lambda: clock)
        async with CoinGeckoClient(
            SENTINEL, transport=httpx.MockTransport(respond), cache=cache, now=lambda: clock
        ) as client:
            await client.get(path, mapper=dict)
            assert client.last_receipt_unix == origin
            assert client.last_received_at_unix == clock
            assert client.last_response_date_unix == date
            assert client.last_response_age_seconds == max(map(int, (age or "0").split(",")))
            cached = cache.lookup(request_key("GET", path, {}))
            assert cached is not None
            assert cached.stored_at == origin
            await client.get(path, mapper=dict)
            assert client.last_receipt_unix == origin
            assert client.last_received_at_unix is None
            assert client.last_response_date_unix is None
            assert client.attempts == 1

    asyncio.run(run())


def test_live_response_past_absolute_origin_age_is_unavailable() -> None:
    clock = 2 * MAX_AGE_SECONDS

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal clock
        clock += 2
        return httpx.Response(200, json={"data": []}, headers={"Age": str(MAX_AGE_SECONDS - 1)})

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(respond), now=lambda: clock) as client:
            with pytest.raises(UpstreamError, match="response origin"):
                await client.get("/pools", mapper=dict)

    asyncio.run(run())


def test_auth_headers_repr_and_cookie_debugging_are_safe(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(cookiejar, "debug", True)

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-cg-pro-api-key"] == SENTINEL
        assert SENTINEL not in repr(request.headers)
        assert "cookie" not in request.headers
        return httpx.Response(400, headers={"set-cookie": f"reflected={SENTINEL}"})

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve)) as client:
            for _ in range(2):
                with pytest.raises(UpstreamError):
                    await client.get("/test")

    asyncio.run(run())
    assert all(SENTINEL not in repr(record.__dict__) for record in caplog.records)


def test_reflected_credential_is_absent_from_traceback_locals() -> None:
    def serve(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"message": SENTINEL})

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve), max_attempts=1) as client:
            await client.get("/test")

    with pytest.raises(RateLimited) as error:
        asyncio.run(run())
    formatted = "".join(traceback.TracebackException.from_exception(error.value, capture_locals=True).format())
    assert SENTINEL not in formatted


def test_query_snapshot_is_used_for_validation_cache_and_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    query: dict[str, QueryValue] = {"page": 1}
    expected = {"page": 1}

    class MutatingCache(SQLiteTTLCache):
        def lookup(self, key: str) -> CachedResponse | None:
            query["page"] = 2
            query["other"] = SENTINEL
            return super().lookup(key)

    def serve(request: httpx.Request) -> httpx.Response:
        assert dict(request.url.params) == {"page": "1"}
        return httpx.Response(200, json=expected)

    async def run() -> None:
        cache = MutatingCache(tmp_path / ".cache" / "query.sqlite3", ttl_seconds=3600)
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve), cache=cache) as client:
            assert await client.get("/test", query, mapper=dict) == expected
        assert cache.get(request_key("GET", "/test", expected)) == expected

    asyncio.run(run())


@pytest.mark.parametrize("as_key", [False, True])
@pytest.mark.parametrize("encoding", ["percent", "base64", "base64url", "hex", "HEX"])
def test_encoded_credential_reflections_are_rejected_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, *, as_key: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    encoded = {
        "hex": SENTINEL.encode().hex(),
        "HEX": SENTINEL.encode().hex().upper(),
        "percent": "".join(f"%{ord(char):02x}" for char in SENTINEL),
        "base64": b64encode(SENTINEL.encode()).decode(),
        "base64url": urlsafe_b64encode(f"prefix:{SENTINEL}".encode()).decode().rstrip("="),
    }[encoding]

    def serve(_request: httpx.Request) -> httpx.Response:
        reflected = {encoded: None} if as_key else {"value": encoded}
        return httpx.Response(200, json={"data": [reflected]})

    async def run() -> None:
        path = tmp_path / ".cache" / "echo.sqlite3"
        cache = SQLiteTTLCache(path, ttl_seconds=3600)
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve), cache=cache) as client:
            with pytest.raises(UpstreamError):
                await client.get("/test", mapper=dict)
        assert cache.get(request_key("GET", "/test", {})) is None
        assert encoded.encode() not in path.read_bytes()

    asyncio.run(run())


def test_terminal_usage_429_defers_every_client_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    sends: list[float] = []
    retry_after = 60

    async def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        client_module, "_rate_limit", client_module._ProcessRateLimit(monotonic=lambda: now, sleep=advance)
    )

    def serve(request: httpx.Request) -> httpx.Response:
        sends.append(now)
        if request.url.path.endswith("/key"):
            return httpx.Response(429, headers={"retry-after": str(retry_after)})
        return httpx.Response(200, json={"ok": True})

    async def run() -> None:
        async with (
            CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve), max_calls=2, reserve_usage=True) as first,
            CoinGeckoClient("unrelated", transport=httpx.MockTransport(serve)) as second,
        ):
            with pytest.raises(RateLimited):
                await first.get("/key")
            assert await second.get("/other") == {"ok": True}
            assert sends == [100.0, 100.0 + retry_after]

    asyncio.run(run())


@pytest.mark.parametrize("status", [HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE])
def test_cooldown_starts_before_error_body_finishes(monkeypatch: pytest.MonkeyPatch, status: HTTPStatus) -> None:
    now = 100.0
    retry_after = 60.0

    async def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        client_module, "_rate_limit", client_module._ProcessRateLimit(monotonic=lambda: now, sleep=advance)
    )

    async def run() -> None:
        body_started, finish_body = asyncio.Event(), asyncio.Event()

        class SlowErrorBody(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                body_started.set()
                await finish_body.wait()
                yield b""
                raise httpx.ReadTimeout("incomplete error body")

        def serve(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/key"):
                return httpx.Response(status, headers={"retry-after": "60"}, stream=SlowErrorBody())
            return httpx.Response(200, json={"ok": True})

        async with (
            CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve), max_attempts=1) as first,
            CoinGeckoClient("unrelated", transport=httpx.MockTransport(serve)) as second,
        ):
            pending = asyncio.create_task(first.get("/key"))
            try:
                await body_started.wait()
                assert await second.get("/other") == {"ok": True}
                assert now == 100.0 + retry_after
            finally:
                finish_body.set()
                error = RateLimited if status == HTTPStatus.TOO_MANY_REQUESTS else UpstreamError
                with pytest.raises(error):
                    await pending

    asyncio.run(run())


def test_authentication_header_is_only_visible_during_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    send = httpx.AsyncClient.send
    requests: list[httpx.Request] = []

    async def inspect(client: httpx.AsyncClient, request: httpx.Request, *, stream: bool = False) -> httpx.Response:
        assert client.follow_redirects is False
        assert "x-cg-pro-api-key" not in request.headers
        response = await send(client, request, stream=stream)
        assert response.request is request
        next_request = response.next_request
        assert next_request is not None
        assert "x-cg-pro-api-key" not in next_request.headers
        assert SENTINEL not in repr(request.headers)
        assert SENTINEL not in repr(next_request.headers)
        assert SENTINEL not in repr(next_request)
        return response

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.host == "pro-api.coingecko.com"
        assert request.headers["x-cg-pro-api-key"] == SENTINEL
        return httpx.Response(302, headers={"location": "https://example.com/escape"})

    monkeypatch.setattr(httpx.AsyncClient, "send", inspect)

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(serve)) as client:
            with pytest.raises(UpstreamError, match="302"):
                await client.get("/ping")

    asyncio.run(run())
    assert len(requests) == 1
    assert "x-cg-pro-api-key" not in requests[0].headers


def test_cache_lifetime_starts_when_request_is_sent_even_without_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sent = clock = 100.0
    body = {"gecko_says": "healthy"}
    key = request_key("GET", "/ping", {})

    def now() -> float:
        return clock

    def map_after_delay(payload: Payload) -> bool:
        nonlocal clock
        clock += 2
        return payload == body

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal clock
        clock += 1
        return httpx.Response(200, json=body)

    async def run() -> None:
        nonlocal clock
        cache = SQLiteTTLCache(tmp_path / ".cache" / "receipt.sqlite3", ttl_seconds=MAX_AGE_SECONDS, now=now)
        transport = httpx.MockTransport(respond)
        async with CoinGeckoClient(SENTINEL, transport=transport, cache=cache, now=now) as client:
            assert await client.get("/ping", mapper=map_after_delay)
            assert client.last_receipt_unix == sent
            assert await client.get("/ping", mapper=map_after_delay)
            assert client.last_receipt_unix == sent
            assert client.attempts == 1
        hit = cache.lookup(key)
        assert hit is not None
        assert hit.stored_at == sent
        clock = sent + MAX_EFFECTIVE_AGE_SECONDS
        assert cache.lookup(key) is None
        clock = sent + MAX_AGE_SECONDS + 1
        assert cache.lookup(key) is None

    asyncio.run(run())


def test_replay_rechecks_age_after_slow_mapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    received = clock = 100.0
    key = request_key("GET", "/ping", {})
    path = tmp_path / ".cache" / "slow-mapper.sqlite3"

    def now() -> float:
        return clock

    def map_after_delay(payload: Payload) -> bool:
        nonlocal clock
        clock += 0.02
        return bool(payload)

    SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=now).put(key, {"gecko_says": "healthy"})
    replay = SQLiteTTLCache(path, ttl_seconds=MAX_AGE_SECONDS, now=now, read_only=True)

    async def run() -> None:
        nonlocal clock
        clock = received + MAX_EFFECTIVE_AGE_SECONDS - 0.01
        assert replay.lookup(key) is not None
        async with CoinGeckoClient(None, cache=replay, mode="replay", now=now) as client:
            with pytest.raises(UpstreamError, match="replay miss"):
                await client.get("/ping", mapper=map_after_delay)
            assert client.attempts == 0

    asyncio.run(run())


def test_expired_reader_does_not_discard_identical_newer_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    clock = 100.0
    payload = {"gecko_says": "healthy"}
    key = request_key("GET", "/ping", {})

    def now() -> float:
        return clock

    cache = SQLiteTTLCache(tmp_path / ".cache" / "refresh.sqlite3", ttl_seconds=10, now=now)
    cache.put(key, payload)

    def refresh_during_mapping(body: Payload) -> bool:
        nonlocal clock
        clock += 11
        cache.put(key, body)
        return True

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(500))
        async with CoinGeckoClient(SENTINEL, cache=cache, transport=transport, max_attempts=1, now=now) as client:
            with pytest.raises(UpstreamError, match="500"):
                await client.get("/ping", mapper=refresh_during_mapping)
        hit = cache.lookup(key)
        assert hit is not None
        assert hit.payload == payload
        assert hit.stored_at == clock

    asyncio.run(run())


def test_parallel_requests_keep_accounting_and_receipts_task_local() -> None:
    async def run() -> None:
        slow_started = asyncio.Event()
        fast_finished = asyncio.Event()
        slow_finished = asyncio.Event()

        async def respond(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/slow"):
                slow_started.set()
                await fast_finished.wait()
                return httpx.Response(200, json={}, headers={"Age": "20"})
            await slow_started.wait()
            return httpx.Response(200, json={}, headers={"Age": "10"})

        async with CoinGeckoClient(
            SENTINEL, transport=httpx.MockTransport(respond), now=lambda: 100, max_calls=2
        ) as client:

            async def fast() -> tuple[int, float | None]:
                await client.get("/fast")
                fast_finished.set()
                await slow_finished.wait()
                return client.task_attempts, client.last_receipt_unix

            async def slow() -> tuple[int, float | None]:
                await client.get("/slow")
                slow_finished.set()
                return client.task_attempts, client.last_receipt_unix

            assert await asyncio.gather(fast(), slow()) == [(1, 90), (1, 80)]
            assert client.attempts == client._max_calls
            assert client.task_attempts == 0

    asyncio.run(run())


def test_wallet_retry_attempts_are_charged_and_address_is_redacted(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    address = "1" * 32
    charged = []
    sent = []
    cap = 2

    def before_attempt() -> None:
        charged.append("attempt")

    def respond(request: httpx.Request) -> httpx.Response:
        assert address in request.url.path
        logging.getLogger("httpcore.http11").debug("sent %s", request.url)
        sent.append(request.url)
        return httpx.Response(503, json={"address": address})

    async def no_wait(_seconds: float) -> None:
        pass

    async def run() -> None:
        async with CoinGeckoClient(
            SENTINEL,
            transport=httpx.MockTransport(respond),
            max_calls=cap,
            before_attempt=before_attempt,
            sleep=no_wait,
        ) as client:
            with pytest.raises(UpstreamError) as error:
                await CoinGecko(client).wallet_trades(address)
            assert address not in str(error.value)
            assert client.attempts == len(charged) == len(sent) == cap

    asyncio.run(run())
    assert address not in caplog.text


def test_wallet_use_case_budget_prevents_retry_dispatch() -> None:
    from placebo.application.use_cases.audit_wallet import audit_wallet  # noqa: PLC0415
    from tests.application.use_cases.test_audit_wallet import ADDRESS, real_cohort  # noqa: PLC0415

    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(500)

    async def run() -> None:
        async with CoinGeckoClient(SENTINEL, transport=httpx.MockTransport(respond), max_attempts=3) as client:
            with pytest.raises(UpstreamError):
                await audit_wallet(ADDRESS, 1, real_cohort(), CoinGecko(client), 1, lambda: 3100)

    asyncio.run(run())
    assert len(sent) == 1
