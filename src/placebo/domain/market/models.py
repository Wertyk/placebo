"""Historical market observations and explicitly current snapshots."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

type TradeKind = Literal["buy", "sell"]
type CandleCurrency = Literal["usd", "token"]


@dataclass(frozen=True, slots=True)
class PoolRef:
    network: str
    address: str
    dex_id: str
    base_token_address: str
    quote_token_address: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """Current API values, which must not determine historical eligibility."""

    ref: PoolRef
    reserve_usd: float | None = None
    volume_24h: float | None = None
    base_price_usd: float | None = None
    buys_24h: int | None = None
    sells_24h: int | None = None


@dataclass(frozen=True, slots=True)
class Candle:
    ts: datetime
    o: float
    h: float
    l: float  # noqa: E741
    c: float
    volume_usd: float | None = None
    volume_quote: float | None = None
    currency: CandleCurrency = "usd"


@dataclass(frozen=True, slots=True)
class Trade:
    block_number: int
    block_timestamp: datetime
    tx_hash: str
    tx_from_address: str
    kind: TradeKind
    volume_usd: float
    price_from_usd: float | None = None
    price_to_usd: float | None = None
    price_from_quote: float | None = None
    price_to_quote: float | None = None
    from_token_address: str | None = None
    to_token_address: str | None = None
    from_token_amount: Decimal | None = None
    to_token_amount: Decimal | None = None
    is_anomalous: bool | None = None
    upstream_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WalletTrade(Trade):
    pool_address: str
    pool_dex: str | None = None


@dataclass(frozen=True, slots=True)
class CursorPage[T]:
    items: tuple[T, ...]
    next_cursor: str | None = None
    cursor_known: bool = True


def new_trades[T: Trade](items: Iterable[T], seen: set[str | Trade]) -> tuple[T, ...]:
    """Keep distinct swaps even when a transaction contains otherwise identical trades."""
    result: list[T] = []
    for trade in items:
        identity = trade.upstream_id if trade.upstream_id is not None else trade
        if identity not in seen:
            seen.add(identity)
            result.append(trade)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Category:
    id: str
    name: str


@dataclass(frozen=True, slots=True)
class TokenInfoSnapshot:
    """Latest token estimates and labels, for display/diagnostics only."""

    name: str | None = None
    symbol: str | None = None
    gt_score: float | None = None
    holders_count: int | None = None
    top_10_holders_pct: float | None = None
    holders_updated_at: datetime | None = None
    is_honeypot: bool | None = None
    is_nsfw: bool | None = None
    gt_verified: bool | None = None
    mint_authority: str | None = None
    freeze_authority: str | None = None


@dataclass(frozen=True, slots=True)
class TokenInfo:
    network: str
    address: str
    decimals: int | None
    graduation_at: datetime | None
    migrated_pool_address: str | None
    snapshot: TokenInfoSnapshot


@dataclass(frozen=True, slots=True)
class ApiUsageSnapshot:
    plan: str | None = None
    rate_limit_request_per_minute: int | None = None
    monthly_call_credit: int | None = None
    current_total_monthly_calls: int | None = None
    current_remaining_monthly_calls: int | None = None
    api_key_rate_limit_request_per_minute: int | None = None
    api_key_monthly_call_credit: int | None = None
    api_key_current_total_monthly_calls: int | None = None
