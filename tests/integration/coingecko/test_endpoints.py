import asyncio
import json
from base64 import b64encode, urlsafe_b64encode
from datetime import UTC, datetime, timedelta
from email.utils import formatdate
from pathlib import Path
from typing import Any

import httpx
import pytest

from placebo.application.use_cases.build_cohort import _MarketRead, _snapshot_survivors
from placebo.domain.errors import PlaceboError, PlanUnavailable, UpstreamError, UpstreamNotFound
from placebo.domain.market.models import CursorPage, Trade
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, request_key
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.endpoints import CoinGecko, iter_cursor_pages, iter_pool_pages

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "coingecko"


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def test_fresh_pool_bypasses_the_cache_and_retries_transient_failures(tmp_path: Path) -> None:
    payload = fixture("pool")
    address = payload["data"]["attributes"]["address"]
    path = f"/onchain/networks/solana/pools/{address}"
    clock = 100.0
    cache = SQLiteTTLCache(tmp_path / ".cache" / "pool.sqlite3", ttl_seconds=60, now=lambda: clock)
    cache.put(request_key("GET", path, {}), payload)
    requests: list[str] = []
    fresh_headers = {"Date": formatdate(clock, usegmt=True)}
    responses = iter(
        [
            httpx.Response(404, headers=fresh_headers),
            httpx.Response(503),
            httpx.Response(200, json=payload),
            httpx.Response(404, headers=fresh_headers),
        ]
    )
    sleeps: list[float] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path.removeprefix("/api/v3"))
        return next(responses)

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def run() -> None:
        async with CoinGeckoClient(
            "test-key",
            transport=httpx.MockTransport(respond),
            cache=cache,
            now=lambda: clock,
            rpm=10000,
            sleep=no_sleep,
        ) as client:
            adapter = CoinGecko(client)
            assert (await adapter.pool("solana", address)).ref.address == address
            assert requests == []
            with pytest.raises(UpstreamNotFound):
                await adapter.fresh_pool("solana", address)
            # A 503 is retried, so a transient failure cannot pass for a missing pool.
            assert (await adapter.fresh_pool("solana", address)).ref.address == address
            assert len(sleeps) == 1
            with pytest.raises(UpstreamNotFound):
                await adapter.pool_ohlcv("solana", address, "minute")
            assert requests == [path, path, path, f"{path}/ohlcv/minute"]
            assert client.attempts == len(requests)

    asyncio.run(run())


@pytest.mark.parametrize("meta_shape", ["correct", "reversed", "wrong_quote", "missing"])
def test_cohort_chart_requests_mint_and_validates_orientation(meta_shape: str) -> None:
    payload = fixture("ohlcv")
    meta = payload["meta"]
    expected_pair = (meta["base"]["address"], meta["quote"]["address"])
    if meta_shape == "reversed":
        meta["base"], meta["quote"] = meta["quote"], meta["base"]
    elif meta_shape == "wrong_quote":
        meta["quote"]["address"] = "wrong"
    elif meta_shape == "missing":
        del payload["meta"]

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["token"] == expected_pair[0]
        return httpx.Response(200, json=payload)

    async def run() -> None:
        async with CoinGeckoClient("test-key", transport=httpx.MockTransport(respond), rpm=10000) as client:
            adapter = CoinGecko(client)
            if meta_shape == "correct":
                assert await adapter.pool_ohlcv("solana", "pool", "minute", expected_pair=expected_pair)
            else:
                with pytest.raises(UpstreamError, match="invalid response"):
                    await adapter.pool_ohlcv("solana", "pool", "minute", expected_pair=expected_pair)

    asyncio.run(run())


def test_closed_chart_refetches_cached_preclose_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("ohlcv")
    received, age = 100, 2
    cache = SQLiteTTLCache(tmp_path / ".cache" / "chart.sqlite3", ttl_seconds=60, now=lambda: received)
    close = datetime.fromtimestamp(received - 1, UTC)
    requests = 0

    def respond(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json=payload, headers={"Age": str(age if requests == 1 else 0)})

    async def run() -> None:
        async with CoinGeckoClient(
            "test-key", transport=httpx.MockTransport(respond), cache=cache, now=lambda: received, rpm=10000
        ) as client:
            adapter = CoinGecko(client)
            await adapter.pool_ohlcv("solana", "pool", "minute")
            assert client.last_receipt_unix == received - age
            for _ in range(2):
                await adapter.pool_ohlcv("solana", "pool", "minute", required_close=close)
                assert client.last_receipt_unix == received
        assert requests == len(("early page", "closed page"))

    asyncio.run(run())


@pytest.mark.parametrize(
    ("timeframe", "aggregate", "width"),
    [
        ("second", 15, 15),
        ("minute", 5, 300),
        ("hour", 4, 14400),
        ("day", 1, 86400),
    ],
)
def test_bounded_chart_derives_cache_close_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeframe: str, aggregate: int, width: int
) -> None:
    monkeypatch.chdir(tmp_path)
    close = 6 * width
    clock = close - 1
    before = datetime.fromtimestamp(close - 2, UTC)
    payload = fixture("ohlcv")
    cache = SQLiteTTLCache(tmp_path / ".cache" / "bounded.sqlite3", ttl_seconds=60, now=lambda: clock)
    reads = ("open", "closed")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["before_timestamp"] == str(close - 2)
        return httpx.Response(200, json=payload)

    async def run() -> None:
        nonlocal clock
        async with CoinGeckoClient(
            "test-key", transport=httpx.MockTransport(respond), cache=cache, now=lambda: clock, rpm=10000
        ) as client:
            adapter = CoinGecko(client)
            for _ in range(2):
                await adapter.pool_ohlcv("solana", "pool", timeframe, aggregate=aggregate, before_timestamp=before)
            assert client.attempts == 1
            clock = close
            for _ in range(2):
                await adapter.pool_ohlcv("solana", "pool", timeframe, aggregate=aggregate, before_timestamp=before)
                assert client.last_receipt_unix == close
            assert client.attempts == len(reads)

    asyncio.run(run())


def test_trade_range_refetches_cached_preclose_tape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    close = datetime.fromtimestamp(1800, UTC)
    start, end = close - timedelta(minutes=5), close - timedelta(seconds=1)
    clock = end.timestamp()
    refreshed_at = (close + timedelta(seconds=200)).timestamp()
    reads = ("early", "closed")
    cache = SQLiteTTLCache(tmp_path / ".cache" / "tape.sqlite3", ttl_seconds=600, now=lambda: clock)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"data": [], "meta": {"next_cursor": None}}))

    async def run() -> None:
        nonlocal clock
        async with CoinGeckoClient(
            "test-key", transport=transport, cache=cache, now=lambda: clock, rpm=10000
        ) as client:
            adapter = CoinGecko(client)
            await adapter.pool_trades_range("solana", "pool", start=start, end=end)
            assert client.last_receipt_unix == end.timestamp()
            clock = refreshed_at
            for _ in range(2):
                page = await adapter.pool_trades_range("solana", "pool", start=start, end=end, required_close=close)
                assert page.items == ()
                assert page.cursor_known
                assert client.last_receipt_unix == refreshed_at
            assert client.attempts == len(reads)

    asyncio.run(run())


def test_invalid_snapshot_metrics_do_not_discard_other_volumes_in_the_batch() -> None:
    payload = fixture("pools_multi")
    first, second = (row["attributes"] for row in payload["data"])
    first["volume_usd"]["h24"] = "NaN"
    second["reserve_in_usd"] = "Infinity"
    second["volume_usd"]["h24"] = "1000.00"
    addresses = (first["address"], second["address"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("test-key", transport=transport) as client:
            snapshots = await CoinGecko(client, fresh_snapshots=True).pools_multi("solana", addresses)
        assert {snapshot.ref.address: snapshot.volume_24h for snapshot in snapshots} == {
            addresses[0]: None,
            addresses[1]: 1_000.0,
        }

    asyncio.run(run())


@pytest.mark.parametrize("conflict", [False, True])
def test_survivor_volumes_are_independent_per_row(conflict: bool) -> None:
    payload = fixture("pools_multi")
    first, second = (row["attributes"] for row in payload["data"])
    first["volume_usd"]["h24"] = second["volume_usd"]["h24"] = "1500"
    if conflict:
        first["h24_volume_usd"] = "1"
    else:
        first["reserve_in_usd"] = {"unrecognized": "value"}
    addresses = (first["address"], second["address"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("test-key", transport=transport) as client:
            snapshots = await CoinGecko(client, fresh_snapshots=True).pools_multi("solana", addresses)
        assert {snapshot.ref.address: snapshot.volume_24h for snapshot in snapshots} == {
            addresses[0]: None if conflict else 1_500.0,
            addresses[1]: 1_500.0,
        }

    asyncio.run(run())


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        ("below-threshold", False),
        ("rounded-alias-conflict", None),
        ("rounded-row-conflict", None),
        ("equal-aliases", True),
        ("missing-creation", True),
        ("invalid-creation", True),
        ("missing-listing-relations", True),
        ("wrong-network", None),
    ],
)
def test_survivor_classification_uses_exact_volume_and_requested_identity_only(
    defect: str, expected: bool | None
) -> None:
    payload = fixture("pools_multi")
    first, second = (row["attributes"] for row in payload["data"])
    first["volume_usd"]["h24"] = second["volume_usd"]["h24"] = "1500"
    if defect in {"below-threshold", "rounded-alias-conflict", "rounded-row-conflict"}:
        first["volume_usd"]["h24"] = "999.99999999999999"
    if defect == "rounded-alias-conflict":
        first["h24_volume_usd"] = "1000"
    elif defect == "rounded-row-conflict":
        row = payload["data"][0]
        payload["data"].append({**row, "attributes": {**first, "volume_usd": {"h24": "1000"}}})
    elif defect == "equal-aliases":
        first["volume_usd"]["h24"], first["h24_volume_usd"] = "1000.000", "1e3"
    elif defect == "missing-creation":
        del first["pool_created_at"]
    elif defect == "invalid-creation":
        first["pool_created_at"] = {"unrecognized": "value"}
    elif defect == "missing-listing-relations":
        del payload["data"][0]["relationships"]
    elif defect == "wrong-network":
        payload["data"][0]["id"] = f"eth_{first['address']}"
    addresses = (first["address"], second["address"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("test-key", transport=transport) as client:
            market = CoinGecko(client, fresh_snapshots=True)
            survivors = await _snapshot_survivors(_MarketRead(market), addresses)
        assert survivors[addresses[1]][0] is True
        assert (survivors[addresses[0]][0] if addresses[0] in survivors else None) is expected

    asyncio.run(run())


@pytest.mark.parametrize(("flat_alias", "expected"), [(None, False), ("1000", None)])
def test_survivor_classification_preserves_unquoted_decimal_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flat_alias: str | None, expected: bool | None
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("pools_multi")
    first, second = (row["attributes"] for row in payload["data"])
    first["volume_usd"]["h24"] = "numeric-volume-placeholder"
    if flat_alias is not None:
        first["h24_volume_usd"] = flat_alias
    second["volume_usd"]["h24"] = "1000"
    body = json.dumps(payload).replace('"numeric-volume-placeholder"', "999.99999999999999").encode()
    addresses = (first["address"], second["address"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=body))
        cache = SQLiteTTLCache(tmp_path / ".cache" / "snapshots.sqlite3", ttl_seconds=3600)
        async with CoinGeckoClient("test-key", transport=transport, cache=cache) as client:
            survivors = await _snapshot_survivors(_MarketRead(CoinGecko(client)), addresses)
        assert survivors[addresses[1]][0] is True
        assert (survivors[addresses[0]][0] if addresses[0] in survivors else None) is expected

    asyncio.run(run())


def test_pools_multi_preserves_numeric_types_and_exact_counts_on_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("pools_multi")
    first, second = (row["attributes"] for row in payload["data"])
    first["transactions"]["h24"].update(buys=2.0, sells=3)
    second["transactions"]["h24"].update(buys="fractional-count", sells=1.5)
    first["reserve_in_usd"] = 42.5
    first["volume_usd"]["h24"] = "numeric-volume"
    first["h24_volume_usd"] = 1000.0
    body = (
        json.dumps(payload)
        .replace('"fractional-count"', "2.00000000000000001")
        .replace('"numeric-volume"', "999.99999999999999")
        .encode()
    )
    addresses = (first["address"], second["address"])
    path = f"/onchain/networks/solana/pools/multi/{','.join(addresses)}"
    cache_path = tmp_path / ".cache" / "snapshots.sqlite3"

    async def run() -> None:
        cache = SQLiteTTLCache(cache_path, ttl_seconds=3600)
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=body))
        async with CoinGeckoClient("test-key", transport=transport, cache=cache, rpm=10000) as client:
            live = await CoinGecko(client).pools_multi("solana", addresses)
        assert [(row.buys_24h, row.sells_24h) for row in live] == [(2, 3), (None, None)]
        assert live[0].volume_24h is None
        cached = cache.get(request_key("GET", path, {}))
        assert cached is not None
        attributes = cached["data"][0]["attributes"]
        assert attributes["reserve_in_usd"] == 42.5  # noqa: PLR2004 - Numeric snapshot metric survives cache.
        assert attributes["transactions"]["h24"]["buys"] == 2  # noqa: PLR2004 - Numeric count survives cache.
        replay = SQLiteTTLCache(cache_path, ttl_seconds=3600, read_only=True)
        async with CoinGeckoClient(None, cache=replay, mode="replay") as client:
            replayed = await CoinGecko(client).pools_multi("solana", addresses)
        assert replayed == live

    asyncio.run(run())


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    ("buy", "sell", "expected"),
    [
        ("2.00000000000000001", "-1.0", (None, None)),
        ('"-1.0"', "true", (None, None)),
        ("0", "3.0", (0, 3)),
        ("9007199254740993.0", '"2.0"', (9007199254740993, 2)),
    ],
)
def test_pool_endpoints_parse_exact_nonnegative_counts(
    buy: str, sell: str, expected: tuple[int | None, int | None], *, multi: bool
) -> None:
    row = fixture("pools_multi")["data"][0]
    address = row["attributes"]["address"]
    row["attributes"]["transactions"]["h24"].update(buys="buy-count", sells="sell-count")
    body = json.dumps({"data": [row] if multi else row}).replace('"buy-count"', buy).replace('"sell-count"', sell)

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=body))
        async with CoinGeckoClient("test-key", transport=transport, rpm=10000) as client:
            market = CoinGecko(client)
            snapshot = (
                (await market.pools_multi("solana", [address]))[0] if multi else await market.pool("solana", address)
            )
        assert (snapshot.buys_24h, snapshot.sells_24h) == expected

    asyncio.run(run())


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("10005.0", PlanUnavailable),
        ('"10005.0"', PlanUnavailable),
        ("10005.0000000000001", UpstreamError),
        ("-1.0", UpstreamError),
        ("true", UpstreamError),
    ],
)
def test_pool_endpoints_classify_exact_plan_unavailable_code(
    code: str, error: type[PlaceboError], *, multi: bool
) -> None:
    address = fixture("pools_multi")["data"][0]["attributes"]["address"]
    body = f'{{"status":{{"error_code":{code}}}}}'.encode()

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(403, content=body))
        async with CoinGeckoClient("test-key", transport=transport, rpm=10000) as client:
            market = CoinGecko(client)
            lookup = market.pools_multi("solana", [address]) if multi else market.pool("solana", address)
            with pytest.raises(error) as raised:
                await lookup
        assert type(raised.value) is error

    asyncio.run(run())


def test_replay_cannot_serve_recorded_fresh_reserves_or_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".cache" / "snapshots.sqlite3"
    snapshots = fixture("pools_multi")
    addresses = tuple(row["attributes"]["address"] for row in snapshots["data"])
    refs = fixture("megafilter")

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=refs if request.url.path.endswith("/megafilter") else snapshots)

    async def run() -> None:
        listing = {"age_min_hours": 24, "age_max_hours": 26, "page": 1}
        transport = httpx.MockTransport(respond)
        cache = SQLiteTTLCache(path, ttl_seconds=3600)
        async with CoinGeckoClient("test-key", transport=transport, cache=cache, rpm=10000) as client:
            adapter = CoinGecko(client, fresh_snapshots=True)
            assert await adapter.pools_multi("solana", addresses)
            assert await adapter.megafilter_pool_refs("solana", dex_id="pumpswap", **listing)
        replay = SQLiteTTLCache(path, ttl_seconds=3600, read_only=True)
        async with CoinGeckoClient(None, transport=transport, cache=replay, mode="replay") as client:
            adapter = CoinGecko(client, fresh_snapshots=True)
            with pytest.raises(UpstreamError, match="fresh response unavailable in replay"):
                await adapter.pools_multi("solana", addresses)
            with pytest.raises(UpstreamError, match="fresh response unavailable in replay"):
                await adapter.megafilter_pool_refs("solana", dex_id="pumpswap", **listing)
            assert client.attempts == 0

    asyncio.run(run())


def test_adapter_exposes_listing_response_age_and_local_cache_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    now = 100.0
    cache = SQLiteTTLCache(tmp_path / ".cache" / "listing.sqlite3", ttl_seconds=60, now=lambda: now)
    pools = fixture("megafilter")
    shared_age = 3

    def respond(request: httpx.Request) -> httpx.Response:
        headers = {"Age": str(shared_age)} if request.url.params["page"] == "1" else {}
        return httpx.Response(200, json=pools, headers=headers)

    async def run() -> None:
        async with CoinGeckoClient(
            "test-key", transport=httpx.MockTransport(respond), cache=cache, now=lambda: now, rpm=10000
        ) as client:
            adapter = CoinGecko(client)
            bounds = {"age_min_hours": 24, "age_max_hours": 26}
            await adapter.megafilter_pool_refs("solana", page=1, dex_id="pumpswap", **bounds)
            assert adapter.last_response_age_seconds == shared_age
            await adapter.megafilter_pool_refs("solana", page=2, dex_id="pumpswap", **bounds)
            assert adapter.last_response_age_seconds == 0
            await adapter.megafilter_slice("solana", page=2, dex_id="pumpswap", **bounds)
            assert adapter.last_response_age_seconds is None
            upstream_reads = 2
            assert client.attempts == upstream_reads

    asyncio.run(run())


def test_wire_contracts_from_scrubbed_recordings() -> None:
    address = fixture("pool")["data"]["attributes"]["address"]
    addresses = [row["attributes"]["address"] for row in fixture("pools_multi")["data"]]
    mint = fixture("token_info")["data"]["attributes"]["address"]
    routes = {
        "/onchain/categories": "categories",
        "/onchain/categories/pump-fun/pools": "category_pools",
        "/onchain/pools/megafilter": "megafilter",
        f"/onchain/networks/solana/pools/{address}": "pool",
        f"/onchain/networks/solana/pools/multi/{','.join(addresses)}": "pools_multi",
        "/onchain/networks/solana/pools/pool/ohlcv/minute": "ohlcv",
        "/onchain/networks/solana/pools/pool/trades": "pool_trades",
        "/onchain/networks/solana/pools/pool/trades/range": "trades_range",
        "/onchain/networks/solana/wallets/wallet/trades": "wallet_trades",
        f"/onchain/networks/solana/tokens/{mint}/info": "token_info",
        "/key": "key",
        "/ping": "ping",
    }
    trade_times = [
        datetime.fromisoformat(row["attributes"]["block_timestamp"])
        for endpoint in ("trades_range", "wallet_trades")
        for row in fixture(endpoint)["data"]
    ]
    since = {
        endpoint: ts - timedelta(hours=1)
        for endpoint, ts in zip(("trades_range", "wallet_trades"), trade_times, strict=True)
    }

    def serve(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/v3")
        if routes[path] == "megafilter":
            assert request.url.params["networks"] == "solana"
            assert request.url.params["dexes"] == "pumpswap"
            assert request.url.params["pool_created_hour_min"] == "150"
            assert request.url.params["pool_created_hour_max"] == "300"
        if routes[path] == "ohlcv":
            assert request.url.params["aggregate"] == "5"
            assert request.url.params["include_empty_intervals"] == "false"
            assert request.url.params["currency"] == "usd"
        if routes[path] in {"trades_range", "wallet_trades"}:
            assert request.url.params["from"] == str(int(since[routes[path]].timestamp()))
        return httpx.Response(200, json=fixture(routes[path]))

    async def run() -> None:
        async with CoinGeckoClient("sentinel", transport=httpx.MockTransport(serve)) as client:
            adapter = CoinGecko(client)
            assert await adapter.categories()
            category = await adapter.category_pools("pump-fun")
            assert category[0].volume_24h == float(fixture("category_pools")["data"][0]["attributes"]["h24_volume_usd"])
            pools = await adapter.megafilter_slice("solana", age_min_hours=150, age_max_hours=300, dex_id="pumpswap")
            assert pools
            assert pools[0].ref.created_at.tzinfo is UTC
            assert isinstance(pools[0].reserve_usd, float)
            assert (await adapter.pool("solana", address)).ref.network == "solana"
            assert await adapter.pools_multi("solana", addresses)
            candles = await adapter.pool_ohlcv("solana", "pool", "minute", aggregate=5)
            assert candles
            assert candles[0].ts.tzinfo is UTC
            assert isinstance(candles[0].volume_usd, float)
            assert all(bar.l <= bar.o <= bar.h and bar.l <= bar.c <= bar.h for bar in candles)
            assert (await adapter.pool_trades("solana", "pool")).items[0].kind in {"buy", "sell"}
            start = since["trades_range"]
            range_trades = await adapter.pool_trades_range("solana", "pool", start=start, end=start + timedelta(days=1))
            assert range_trades.items[0].block_timestamp.tzinfo is UTC
            start = since["wallet_trades"]
            wallets = await adapter.wallet_trades("wallet", start=start, end=start + timedelta(days=1))
            assert wallets.items[0].pool_address
            info = await adapter.token_info("solana", mint)
            assert info.address
            assert info.snapshot.holders_count is not None
            assert not hasattr(info, "websites")
            assert (await adapter.api_usage()).current_total_monthly_calls is not None
            assert await adapter.ping()

    asyncio.run(run())


def test_paging_and_cursor_loop_guards() -> None:
    raw = fixture("megafilter")
    trades = fixture("trades_range")
    cursor = trades["meta"]["next_cursor"]
    assert cursor
    pages: list[str] = []
    cursors: list[str | None] = []

    def serve(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.path.endswith("megafilter"):
            pages.append(params["page"])
            return httpx.Response(200, json=raw if len(pages) == 1 else {"data": []})
        cursors.append(params.get("cursor"))
        if params.get("cursor"):
            old = trades["data"][0]
            updated = {**old, "id": old["id"] + "-another-swap"}
            return httpx.Response(200, json={**trades, "data": [old, updated]})
        return httpx.Response(200, json=trades)

    async def run() -> None:
        async with CoinGeckoClient("sentinel", transport=httpx.MockTransport(serve)) as client:
            adapter = CoinGecko(client)
            seen = [
                page
                async for page in iter_pool_pages(
                    lambda page: adapter.megafilter_slice("solana", age_min_hours=1, age_max_hours=2, page=page),
                    page_cap=5,
                )
            ]
            assert len(seen) == 1
            with pytest.raises(ValueError, match="both start and end"):
                await adapter.wallet_trades("wallet", start=datetime.now(UTC))

            async def fetch(cursor: str | None) -> CursorPage[Trade]:
                return await adapter.pool_trades("solana", "pool", cursor=cursor)

            pages_seen = [page async for page in iter_cursor_pages(fetch, page_cap=5)]
            assert [tuple(row.upstream_id for row in page.items) for page in pages_seen] == [
                (trades["data"][0]["id"],),
                (trades["data"][0]["id"] + "-another-swap",),
            ]

    asyncio.run(run())
    assert pages == ["1", "2"]
    assert cursors == [None, cursor]


@pytest.mark.parametrize("older_bad_row", [False, True])
def test_bad_successes_are_evicted_and_never_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, older_bad_row: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    key = request_key("GET", "/onchain/categories", {"page": 1})
    malformed = {"data": None}
    cache = SQLiteTTLCache(tmp_path / ".cache" / "cache.sqlite3", ttl_seconds=60)
    if older_bad_row:
        cache.put(key, malformed)
    statuses = iter([fixture("categories")] if older_bad_row else [malformed, fixture("categories")])

    def serve(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(statuses))

    async def run() -> None:
        async with CoinGeckoClient("sentinel", cache=cache, transport=httpx.MockTransport(serve)) as client:
            adapter = CoinGecko(client)
            if not older_bad_row:
                with pytest.raises(UpstreamError, match="invalid response"):
                    await adapter.categories()
                assert cache.get(key) is None
            assert await adapter.categories()
            assert cache.get(key) == fixture("categories")

    asyncio.run(run())


@pytest.mark.parametrize("surface", ["pool-address", "category-id"])
def test_report_identifiers_reject_upstream_content(surface: str) -> None:
    if surface == "pool-address":
        payload = fixture("megafilter")
        payload["data"][0]["attributes"]["address"] = '{"secretish": [1, 2, 3]}'
    else:
        payload = fixture("categories")
        payload["data"][0]["id"] = "# upstream [bad](https://example.com)"

    async def run() -> None:
        async with CoinGeckoClient(
            "sentinel", transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        ) as client:
            adapter = CoinGecko(client)
            operation = (
                adapter.megafilter_slice("solana", age_min_hours=30, age_max_hours=50)
                if surface == "pool-address"
                else adapter.categories()
            )
            with pytest.raises(UpstreamError, match="invalid response"):
                await operation

    asyncio.run(run())


@pytest.mark.parametrize("value", ["NaN", "Infinity", None])
@pytest.mark.parametrize("surface", ["bar", "trade"])
def test_nonfinite_or_missing_required_market_values_are_rejected(surface: str, value: str | None) -> None:
    if surface == "bar":
        payload = fixture("ohlcv")
        payload["data"]["attributes"]["ohlcv_list"][0][1] = value
    else:
        payload = fixture("pool_trades")
        payload["data"][0]["attributes"]["volume_in_usd"] = value

    async def run() -> None:
        async with CoinGeckoClient(
            "sentinel", transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        ) as client:
            adapter = CoinGecko(client)
            operation = (
                adapter.pool_ohlcv("solana", "pool", "minute")
                if surface == "bar"
                else adapter.pool_trades("solana", "pool")
            )
            with pytest.raises(UpstreamError, match="invalid response"):
                await operation

    asyncio.run(run())


@pytest.mark.parametrize("mismatch", ["relationship-network", "resource-network", "address", "multi-address"])
def test_pool_identity_mismatches_are_rejected_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("pool")
    row = payload["data"]
    actual = row["attributes"]["address"]
    wrong = "1" * 32
    requested = wrong if mismatch in {"address", "multi-address"} else actual
    if mismatch == "relationship-network":
        row["relationships"]["network"] = {"data": {"id": "ethereum"}}
    if mismatch == "resource-network":
        row["id"] = f"ethereum_{actual}"
    if mismatch == "multi-address":
        payload["data"] = [row]
    subpath = f"/multi/{requested}" if mismatch == "multi-address" else f"/{requested}"
    key = request_key("GET", f"/onchain/networks/solana/pools{subpath}", {})
    cache = SQLiteTTLCache(tmp_path / ".cache" / "identity.sqlite3", ttl_seconds=60)

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", cache=cache, transport=transport) as client:
            adapter = CoinGecko(client)
            operation = (
                adapter.pools_multi("solana", [requested])
                if mismatch == "multi-address"
                else adapter.pool("solana", requested)
            )
            with pytest.raises(UpstreamError, match="invalid response"):
                await operation
        assert cache.get(key) is None

    asyncio.run(run())


@pytest.mark.parametrize("ohlcv", [(10, 9, 8, 11, 3), (10, 12, 0, 11, 3), (10, 12, 8, 11, -3), (10, 12, 11, 11, 3)])
def test_invalid_ohlcv_is_rejected_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ohlcv: tuple[int, ...]
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("ohlcv")
    payload["data"]["attributes"]["ohlcv_list"][0][1:] = ohlcv
    cache = SQLiteTTLCache(tmp_path / ".cache" / "candle.sqlite3", ttl_seconds=60)
    key = request_key(
        "GET",
        "/onchain/networks/solana/pools/pool/ohlcv/minute",
        {"aggregate": 1, "limit": 100, "include_empty_intervals": False, "currency": "usd"},
    )

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", cache=cache, transport=transport) as client:
            with pytest.raises(UpstreamError, match="invalid response"):
                await CoinGecko(client).pool_ohlcv("solana", "pool", "minute")
        assert cache.get(key) is None

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["pool_trades", "wallet_trades"])
@pytest.mark.parametrize("signature", [None, "", "invalid-encoding", "A" * 44])
def test_trades_reject_missing_or_invalid_signatures(endpoint: str, signature: str | None) -> None:
    payload = fixture(endpoint)
    payload["data"][0]["attributes"]["tx_hash"] = signature

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", transport=transport) as client:
            adapter = CoinGecko(client)
            operation = (
                adapter.wallet_trades("wallet")
                if endpoint == "wallet_trades"
                else adapter.pool_trades("solana", "pool")
            )
            with pytest.raises(UpstreamError, match="invalid response"):
                await operation

    asyncio.run(run())


@pytest.mark.parametrize("alignment", range(3))
@pytest.mark.parametrize("urlsafe", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_base64_credential_in_token_image_url_is_rejected_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alignment: int, *, urlsafe: bool, padded: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    credential = "synthetic-reflection-key"
    plaintext = json.dumps({"prefix": "x" * alignment, "value": credential, "extra": "tail"})
    prefix_size = plaintext.index(credential)
    # Adjust the prefix to exercise every actual byte alignment.
    plaintext = " " * ((alignment - prefix_size) % 3) + plaintext
    assert plaintext.index(credential) % 3 == alignment
    encode = urlsafe_b64encode if urlsafe else b64encode
    segment = encode(plaintext.encode()).decode()
    if not padded:
        segment = segment.rstrip("=")
    payload = fixture("token_info")
    fields = payload["data"]["attributes"]
    mint = fields["address"]
    fields["image_url"] = f"https://assets.example.com/data/{segment}"
    path = f"/onchain/networks/solana/tokens/{mint}/info"
    db = tmp_path / ".cache" / "reflection.sqlite3"
    cache = SQLiteTTLCache(db, ttl_seconds=60)

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient(credential, transport=transport, cache=cache) as client:
            with pytest.raises(UpstreamError):
                await CoinGecko(client).token_info("solana", mint)
        assert cache.get(request_key("GET", path, {})) is None
        assert segment.encode() not in db.read_bytes()

    asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["trades_range", "wallet_trades"])
def test_any_out_of_range_trade_rejects_the_whole_page_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.chdir(tmp_path)
    start = datetime(2026, 12, 1, tzinfo=UTC)
    end = start + timedelta(days=1)
    payload = fixture(endpoint)
    outside = payload["data"][0]
    inside = {
        **outside,
        "id": outside["id"] + "-inside",
        "attributes": {**outside["attributes"], "block_timestamp": start.isoformat()},
    }
    payload["data"].insert(0, inside)
    relative = "wallets/wallet/trades" if endpoint == "wallet_trades" else "pools/pool/trades/range"
    path = f"/onchain/networks/solana/{relative}"
    calls = 0

    def serve(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=payload if calls == 1 else {**payload, "data": [inside]})

    async def run() -> None:
        cache = SQLiteTTLCache(tmp_path / ".cache" / "range.sqlite3", ttl_seconds=60)
        async with CoinGeckoClient("sentinel", transport=httpx.MockTransport(serve), cache=cache) as client:
            adapter = CoinGecko(client)

            async def fetch() -> tuple[Trade, ...]:
                if endpoint == "wallet_trades":
                    return (await adapter.wallet_trades("wallet", start=start, end=end)).items
                return (await adapter.pool_trades_range("solana", "pool", start=start, end=end)).items

            with pytest.raises(UpstreamError, match="invalid response"):
                await fetch()
            key = request_key(
                "GET",
                path,
                {
                    "from": int(start.timestamp()),
                    "to": int(end.timestamp()),
                    "include_anomalous": False,
                },
            )
            assert cache.get(key) is None
            assert tuple(trade.block_timestamp for trade in await fetch()) == (start,)
            assert cache.get(key) is not None

    asyncio.run(run())


@pytest.mark.parametrize("explicit_null", [False, True])
@pytest.mark.parametrize("item_count", [0, 1, 300])
def test_range_trade_page_requires_explicit_pagination_metadata(*, explicit_null: bool, item_count: int) -> None:
    payload = fixture("trades_range")
    example = payload["data"][0]
    page_size = 300
    payload["data"] = [{**example, "id": f"trade-{index}"} for index in range(item_count)]
    payload["meta"] = {"next_cursor": None} if explicit_null else {}
    start = datetime.fromisoformat(example["attributes"]["block_timestamp"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", transport=transport) as client:
            page = await CoinGecko(client).pool_trades_range(
                "solana", "pool", start=start, end=start + timedelta(minutes=5), per_page=page_size
            )
            assert len(page.items) == item_count
            assert page.next_cursor is None
            assert page.cursor_known is explicit_null

    asyncio.run(run())


@pytest.mark.parametrize("mismatch", ["mint", "network"])
def test_token_metadata_checks_response_mint_and_network_before_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    monkeypatch.chdir(tmp_path)
    payload = fixture("token_info")
    actual = payload["data"]["attributes"]["address"]
    mint = "1" * 32 if mismatch == "mint" else actual
    if mismatch == "network":
        payload["data"]["id"] = f"ethereum_{actual}"
    cache = SQLiteTTLCache(tmp_path / ".cache" / "mint.sqlite3", ttl_seconds=60)
    key = request_key("GET", f"/onchain/networks/solana/tokens/{mint}/info", {})

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", cache=cache, transport=transport) as client:
            with pytest.raises(UpstreamError, match="invalid response"):
                await CoinGecko(client).token_info("solana", mint)
        assert cache.get(key) is None

    asyncio.run(run())


def test_wallet_wire_precision_survives_fifo_at_mint_decimals() -> None:
    from dataclasses import replace  # noqa: PLC0415
    from decimal import Decimal  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from placebo.domain.universe.migration import WSOL_MINT  # noqa: PLC0415
    from placebo.domain.wallet.audit import match_rounds  # noqa: PLC0415
    from tests.unit.domain.wallet.test_audit import swap, wallet_cohort  # noqa: PLC0415

    payload = fixture("wallet_trades")
    row = payload["data"][0]
    row["attributes"]["from_token_amount"] = "1"  # noqa: S105
    row["attributes"]["to_token_amount"] = "10000000.000000001"  # noqa: S105

    async def run() -> None:
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        async with CoinGeckoClient("fake-key", transport=transport) as client:
            (buy, *_) = (await CoinGecko(client).wallet_trades("wallet")).items
        assert buy.to_token_amount == Decimal("10000000.000000001")
        cohort = wallet_cohort([[1] * 5])
        cohort = replace(cohort, base_decimals=np.array([9]), provenance=replace(cohort.provenance, fingerprint=""))
        buy = replace(
            buy,
            pool_address="pool-0",
            from_token_address=WSOL_MINT,
            to_token_address="base",  # noqa: S106
            block_timestamp=datetime.fromtimestamp(10, UTC),
        )
        sells = [
            replace(swap(310, 10_000_000, buy=False), from_token_amount=Decimal("10000000")),
            replace(swap(610, 1, buy=False), from_token_amount=Decimal("0.000000001")),
        ]
        matched = match_rounds(cohort, [buy, *sells], {"pool-0": "base"})
        assert [r.tokens for r in matched.rounds] == [Decimal("10000000"), Decimal("0.000000001")]
        assert matched.censored == matched.unmatched_sells == 0

    asyncio.run(run())
