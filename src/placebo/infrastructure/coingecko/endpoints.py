"""CoinGecko implementations of the market-data ports."""

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from decimal import Decimal
from urllib.parse import quote

from placebo.domain.market.models import (
    ApiUsageSnapshot,
    Candle,
    CandleCurrency,
    Category,
    CursorPage,
    PoolRef,
    PoolSnapshot,
    TokenInfo,
    Trade,
    WalletTrade,
    new_trades,
)
from placebo.infrastructure.cache.sqlite_ttl import Payload, QueryValue
from placebo.infrastructure.coingecko import mappers
from placebo.infrastructure.coingecko.client import CoinGeckoClient

MAX_WINDOW = timedelta(days=30)
MAX_MULTI_POOLS = 50
POOL_TRADE_PAGE_SIZE = 300
RANGE_TRADE_PAGE_SIZE = 100
_TIMEFRAME_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}


def _segment(value: str) -> str:
    if value in ("", ".", ".."):
        raise ValueError("Invalid CoinGecko path segment")
    return quote(value, safe="")


def _pool_path(network: str, pool: str) -> str:
    return f"/onchain/networks/{_segment(network)}/pools/{_segment(pool)}"


def _multi_pool_path(network: str, addresses: Sequence[str]) -> str:
    if len(addresses) > MAX_MULTI_POOLS:
        raise ValueError("CoinGecko multi pool requests accept at most 50 addresses")
    ids = ",".join(_segment(address) for address in addresses)
    return f"{_pool_path(network, 'multi')}/{ids}"


def _epoch(ts: datetime) -> int:
    if ts.utcoffset() is None:
        raise ValueError("CoinGecko timestamps must have a timezone")
    return int(ts.timestamp())


def _megafilter_params(
    network: str, age_min_hours: int, age_max_hours: int, page: int, dex_id: str | None
) -> dict[str, QueryValue]:
    if not 0 <= age_min_hours <= age_max_hours or page < 1:
        raise ValueError("Invalid megafilter slice")
    params: dict[str, QueryValue] = {
        "networks": network,
        "pool_created_hour_min": age_min_hours,
        "pool_created_hour_max": age_max_hours,
        "page": page,
    }
    if dex_id:
        params["dexes"] = dex_id
    return params


def _window(start: datetime, end: datetime) -> dict[str, QueryValue]:
    first, last = _epoch(start), _epoch(end)
    if start > end or last - first > MAX_WINDOW.total_seconds():
        raise ValueError("CoinGecko date windows must be ordered and no longer than 30 days")
    return {"from": first, "to": last}


def _trade_params(cursor: str | None, per_page: int | None, *, include_anomalous: bool) -> dict[str, QueryValue]:
    params: dict[str, QueryValue] = {"include_anomalous": include_anomalous}
    if cursor is not None:
        params["cursor"] = cursor
    if per_page is not None:
        if not 1 <= per_page <= POOL_TRADE_PAGE_SIZE:
            raise ValueError("Invalid trade page size")
        params["per_page"] = per_page
    return params


async def iter_pool_pages(
    fetch: Callable[[int], Awaitable[tuple[PoolSnapshot, ...]]], *, page_cap: int
) -> AsyncIterator[tuple[PoolSnapshot, ...]]:
    """Stop at the first empty/repeated page or at the caller's cap."""
    seen: set[frozenset[tuple[str, str]]] = set()
    for number in range(1, page_cap + 1):
        pools = await fetch(number)
        identities = frozenset((pool.ref.network, pool.ref.address) for pool in pools)
        if not identities or identities in seen:
            break
        seen.add(identities)
        yield pools


async def iter_cursor_pages[T: Trade](
    fetch: Callable[[str | None], Awaitable[CursorPage[T]]], *, page_cap: int
) -> AsyncIterator[CursorPage[T]]:
    """Follow opaque cursors unchanged, with a bound and cycle detection."""
    cursor = None
    seen: set[str] = set()
    seen_trades: set[str | Trade] = set()
    for _ in range(page_cap):
        page = await fetch(cursor)
        items = new_trades(page.items, seen_trades)
        if items or not seen or not page.cursor_known:
            yield CursorPage(items, page.next_cursor, cursor_known=page.cursor_known)
        if not page.cursor_known:
            break
        if page.next_cursor in seen:
            break
        cursor = page.next_cursor
        if not cursor:
            break
        seen.add(cursor)


class CoinGecko:
    def __init__(self, client: CoinGeckoClient, *, fresh_snapshots: bool = False) -> None:
        self._client = client
        self._fresh_snapshots = fresh_snapshots

    @property
    def attempts(self) -> int:
        return self._client.attempts

    @property
    def task_attempts(self) -> int:
        return self._client.task_attempts

    @property
    def has_data_budget(self) -> bool:
        return self._client.has_data_budget

    def limit_attempts(self, budget: int) -> AbstractContextManager[None]:
        return self._client.limit_attempts(budget)

    @property
    def last_receipt_unix(self) -> float | None:
        return self._client.last_receipt_unix

    @property
    def last_received_at_unix(self) -> float | None:
        return self._client.last_received_at_unix

    @property
    def last_response_age_seconds(self) -> int | None:
        return self._client.last_response_age_seconds

    @property
    def last_response_date_unix(self) -> float | None:
        return self._client.last_response_date_unix

    async def _get[T](
        self, path: str, mapper: Callable[[Payload], T], params: dict[str, QueryValue] | None = None
    ) -> T:
        return await self._client.get(path, params, mapper=mapper)

    async def megafilter_slice(  # noqa: PLR0913
        self,
        network: str,
        *,
        age_min_hours: int,
        age_max_hours: int,
        page: int = 1,
        dex_id: str | None = None,
        sort: str = "pool_created_at_desc",
    ) -> tuple[PoolSnapshot, ...]:
        params = _megafilter_params(network, age_min_hours, age_max_hours, page, dex_id) | {"sort": sort}
        return await self._get("/onchain/pools/megafilter", lambda body: mappers.pools(body, network), params)

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        params = _megafilter_params(network, age_min_hours, age_max_hours, page, dex_id)
        params["sort"] = "pool_created_at_desc"
        return await self._client.get(
            "/onchain/pools/megafilter", params, mapper=lambda body: mappers.pool_refs(body, network), fresh=True
        )

    async def categories(self, *, page: int = 1) -> tuple[Category, ...]:
        return await self._get("/onchain/categories", mappers.categories, {"page": page})

    async def category_pools(
        self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
    ) -> tuple[PoolSnapshot, ...]:
        path = f"/onchain/categories/{_segment(category_id)}/pools"
        return await self._get(path, mappers.pools, {"page": page, "sort": sort})

    async def pool(self, network: str, address: str, *, fresh: bool = False) -> PoolSnapshot:
        return await self._client.get(
            _pool_path(network, address), mapper=lambda body: mappers.pool(body, network, address), fresh=fresh
        )

    async def fresh_pool(self, network: str, address: str) -> PoolSnapshot:
        return await self.pool(network, address, fresh=True)

    async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]:
        if not addresses:
            return ()
        requested = tuple(addresses)
        return await self._client.get(
            _multi_pool_path(network, requested),
            mapper=lambda body: mappers.pools(body, network, requested),
            fresh=self._fresh_snapshots,
        )

    async def pool_survivor_volumes(
        self, network: str, addresses: Sequence[str]
    ) -> tuple[tuple[str, Decimal | None], ...]:
        if not addresses:
            return ()
        requested = tuple(addresses)
        return await self._client.get(
            _multi_pool_path(network, requested),
            mapper=lambda body: mappers.survivor_volumes(body, network, requested),
            fresh=True,
        )

    async def pool_ohlcv(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        timeframe: str,
        *,
        aggregate: int = 1,
        before_timestamp: datetime | None = None,
        limit: int = 100,
        include_empty_intervals: bool = False,
        currency: CandleCurrency = "usd",
        expected_pair: tuple[str, str] | None = None,
        required_close: datetime | None = None,
        fresh: bool = False,
    ) -> tuple[Candle, ...]:
        path = f"{_pool_path(network, pool)}/ohlcv/{_segment(timeframe)}"
        params: dict[str, QueryValue] = {
            "aggregate": aggregate,
            "limit": limit,
            "include_empty_intervals": include_empty_intervals,
            "currency": currency,
        }
        min_origin = required_close.timestamp() if required_close is not None else None
        if before_timestamp is not None:
            before = _epoch(before_timestamp)
            params["before_timestamp"] = before
            width = _TIMEFRAME_SECONDS.get(timeframe, 0) * aggregate
            if min_origin is None and width > 0:
                close = (before // width + 1) * width
                if close <= self._client.now_unix():
                    min_origin = close
        if expected_pair is not None:
            params["token"] = expected_pair[0]
        return await self._client.get(
            path,
            params,
            mapper=lambda body: mappers.candles(body, currency, expected_pair=expected_pair),
            cache_min_origin_unix=min_origin,
            fresh=fresh,
        )

    async def pool_trades(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        *,
        cursor: str | None = None,
        per_page: int | None = None,
        trading_period: str | None = None,
        include_anomalous: bool = False,
    ) -> CursorPage[Trade]:
        params = _trade_params(cursor, per_page, include_anomalous=include_anomalous)
        if trading_period is not None:
            params["trading_period"] = trading_period
        return await self._get(
            f"{_pool_path(network, pool)}/trades",
            lambda body: mappers.trades(body, network, page_size=per_page or POOL_TRADE_PAGE_SIZE),
            params,
        )

    async def pool_trades_range(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        *,
        start: datetime,
        end: datetime,
        cursor: str | None = None,
        per_page: int | None = None,
        include_anomalous: bool = False,
        required_close: datetime | None = None,
    ) -> CursorPage[Trade]:
        params = _window(start, end) | _trade_params(cursor, per_page, include_anomalous=include_anomalous)
        return await self._client.get(
            f"{_pool_path(network, pool)}/trades/range",
            params,
            mapper=lambda body: mappers.trades(
                body, network, page_size=per_page or RANGE_TRADE_PAGE_SIZE, window=(start, end)
            ),
            cache_min_origin_unix=required_close.timestamp() if required_close is not None else None,
        )

    async def wallet_trades(  # noqa: PLR0913
        self,
        address: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        cursor: str | None = None,
        per_page: int | None = None,
        include_anomalous: bool = False,
    ) -> CursorPage[WalletTrade]:
        if (start is None) != (end is None):
            raise ValueError("Wallet trades require both start and end or neither")
        params = _trade_params(cursor, per_page, include_anomalous=include_anomalous)
        window = None
        if start is not None and end is not None:
            params.update(_window(start, end))
            window = (start, end)
        return await self._get(
            f"/onchain/networks/solana/wallets/{_segment(address)}/trades",
            lambda body: mappers.wallet_trades(body, page_size=per_page or RANGE_TRADE_PAGE_SIZE, window=window),
            params,
        )

    async def token_info(self, network: str, address: str) -> TokenInfo:
        path = f"/onchain/networks/{_segment(network)}/tokens/{_segment(address)}/info"
        return await self._get(path, lambda body: mappers.token_info(body, network, address))

    async def api_usage(self) -> ApiUsageSnapshot:
        return await self._get("/key", mappers.api_usage)

    async def ping(self) -> bool:
        return await self._get("/ping", mappers.ping)
