import asyncio
import json
from base64 import b64encode, urlsafe_b64encode
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from placebo.domain.errors import UpstreamError
from placebo.domain.market.models import CursorPage, Trade
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, request_key
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.endpoints import CoinGecko, iter_cursor_pages, iter_pool_pages

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "coingecko"


def fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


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
def test_full_trade_page_requires_explicit_pagination_metadata(*, explicit_null: bool) -> None:
    payload = fixture("trades_range")
    example = payload["data"][0]
    page_size = 300
    payload["data"] = [{**example, "id": f"trade-{index}"} for index in range(page_size)]
    payload["meta"] = {"next_cursor": None} if explicit_null else {}
    start = datetime.fromisoformat(example["attributes"]["block_timestamp"])

    async def run() -> None:
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
        async with CoinGeckoClient("sentinel", transport=transport) as client:
            page = await CoinGecko(client).pool_trades_range(
                "solana", "pool", start=start, end=start + timedelta(minutes=5), per_page=page_size
            )
            assert len(page.items) == page_size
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
