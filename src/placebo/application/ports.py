"""External capabilities required by market-data use cases."""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, override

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
)


class PoolDiscovery(Protocol):
    async def megafilter_slice(  # noqa: PLR0913
        self,
        network: str,
        *,
        age_min_hours: int,
        age_max_hours: int,
        page: int = 1,
        dex_id: str | None = None,
        sort: str = "pool_created_at_desc",
    ) -> tuple[PoolSnapshot, ...]: ...

    async def categories(self, *, page: int = 1) -> tuple[Category, ...]: ...

    async def category_pools(
        self, category_id: str, *, page: int = 1, sort: str = "pool_created_at_desc"
    ) -> tuple[PoolSnapshot, ...]: ...


class PoolMarketData(Protocol):
    async def pools_multi(self, network: str, addresses: Sequence[str]) -> tuple[PoolSnapshot, ...]: ...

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
    ) -> tuple[Candle, ...]: ...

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
    ) -> CursorPage[Trade]: ...


@dataclass(frozen=True, slots=True)
class BuyRequest:
    pool_id: str
    base_mint: str
    base_decimals: int
    trade: Trade


@dataclass(frozen=True, slots=True)
class BuyAmounts:
    gross_lamports: int
    curve_lamports: int
    tokens_raw: int
    lp_lamports: int


type BuyRead = BuyAmounts | Literal["unreadable", "undecodable", "rpc_budget_exhausted"]


class BuyEvidenceSource(Protocol):
    @property
    def rpc_attempts(self) -> int:
        """Number of upstream RPC attempts, including retries."""

    def read_buy(self, request: BuyRequest) -> BuyRead:
        """Read a finalized swap and reconcile its transfers in memory."""


class ExecutionTradeTape(Protocol):
    async def pools_multi(self, network: str, addresses: Sequence[str], /) -> tuple[PoolSnapshot, ...]: ...

    @property
    def last_receipt_unix(self) -> float | None:
        """Origin of the last successful response."""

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
    ) -> CursorPage[Trade]: ...

    @property
    def attempts(self) -> int:
        """Number of upstream HTTP attempts, including retries."""


class WalletTrades(Protocol):
    async def wallet_trades(  # noqa: PLR0913
        self,
        address: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        cursor: str | None = None,
        per_page: int | None = None,
        include_anomalous: bool = False,
    ) -> CursorPage[WalletTrade]: ...


class WalletAuditTape(WalletTrades, Protocol):
    async def pools_multi(self, network: str, addresses: Sequence[str], /) -> tuple[PoolSnapshot, ...]: ...

    def limit_attempts(self, budget: int) -> AbstractContextManager[None]:
        """Apply a pre-dispatch limit to all attempts in the current audit, including retries."""

    @property
    def task_attempts(self) -> int:
        """Upstream HTTP attempts in the current task, including retries."""


class MarketData(PoolMarketData, WalletTrades, Protocol):
    async def pool(self, network: str, address: str) -> PoolSnapshot: ...

    async def pool_trades(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        *,
        cursor: str | None = None,
        per_page: int | None = None,
        trading_period: str | None = None,
        include_anomalous: bool = False,
    ) -> CursorPage[Trade]: ...

    async def token_info(self, network: str, address: str) -> TokenInfo: ...


class ApiUsage(Protocol):
    async def api_usage(self) -> ApiUsageSnapshot: ...


class CohortMarketData(PoolMarketData, Protocol):
    async def fresh_pool(self, network: str, address: str) -> PoolSnapshot:
        """Check the pool, bypassing the local cache. Transient failures are retried within the call budget."""

    @override
    async def pool_ohlcv(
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
        """Verify the requested mint pair and bypass cache entries that predate the required close."""

    @override
    async def pool_trades_range(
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
        """Check historical trade coverage with a cache origin at or after the interval close."""

    async def megafilter_pool_refs(
        self, network: str, *, age_min_hours: int, age_max_hours: int, page: int, dex_id: str
    ) -> tuple[PoolRef, ...]:
        """List pool creation facts in descending creation time, bypassing the local cache."""

    @property
    def attempts(self) -> int:
        """Number of upstream HTTP attempts, including retries."""

    @property
    def has_data_budget(self) -> bool:
        """Whether the current caller can dispatch a data request."""

    @property
    def last_receipt_unix(self) -> float | None:
        """Origin of the last accepted response, including cache hits and fresh 404s."""

    @property
    def last_response_age_seconds(self) -> int | None:
        """HTTP Age of the last accepted response, zero if absent, or None for a local cache hit."""
