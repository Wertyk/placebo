"""CoinGecko response allowlists and wire-type conversions."""

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from math import isfinite
from typing import Any

from placebo.domain.errors import InvalidUpstreamPayloadError
from placebo.domain.market.models import (
    ApiUsageSnapshot,
    Candle,
    CandleCurrency,
    Category,
    CursorPage,
    PoolRef,
    PoolSnapshot,
    TokenInfo,
    TokenInfoSnapshot,
    Trade,
    WalletTrade,
)
from placebo.infrastructure.cache.sqlite_ttl import Payload
from placebo.infrastructure.coingecko.identifiers import slug, solana_address, transaction_signature

type WireObject = dict[str, Any]


def utc_timestamp(value: int | str) -> datetime:
    if isinstance(value, int):
        return datetime.fromtimestamp(value, tz=UTC)
    ts = datetime.fromisoformat(value)
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _required_float(value: str | int | float | Decimal) -> float:
    if isinstance(value, bool):
        raise ValueError("Invalid market value")
    number = float(value)
    if not isfinite(number):
        raise ValueError("Non-finite market value")
    return number


def _float(value: str | int | float | Decimal | None) -> float | None:
    return None if value is None else _required_float(value)


def _snapshot_metric(value: str | int | float | Decimal | None) -> float | None:
    try:
        return _float(value)
    except ValueError, OverflowError, TypeError:
        return None


def _int(value: str | int | None) -> int | None:
    return int(value) if value is not None else None


def nonnegative_integer(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if not isinstance(value, (str, float, Decimal)):
        return None
    try:
        # Older cache entries may represent transaction counts as decimal strings or floats.
        number = Decimal(value)
    except InvalidOperation:
        return None
    # Avoid expanding a huge exponent into an integer that cannot be a market count or error code.
    if not number.is_finite() or not isfinite(number) or number < 0 or number != number.to_integral_value():
        return None
    return int(number)


_VOLUME_PARENT = "volume_usd"
_FLAT_VOLUME_FIELD = "h24_volume_usd"


def _is_volume_field(parent: str, name: str) -> bool:
    """Volume values live under volume_usd or in the flat h24 alias."""
    return parent == _VOLUME_PARENT or name == _FLAT_VOLUME_FIELD


def normalize_json_numbers(value: object, field: str = "", *, volume: bool = False) -> object:
    """Keep exact volume and trade amounts in the JSON cache."""
    if isinstance(value, dict):
        return {
            name: normalize_json_numbers(item, name, volume=_is_volume_field(field, name))
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [normalize_json_numbers(item) for item in value]
    if isinstance(value, Decimal):
        if volume or field in {"from_token_amount", "to_token_amount"}:
            return str(value)
        if field in {"buys", "sells", "error_code"}:
            return nonnegative_integer(value)
        return float(value)
    return value


def _bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _relation(row: WireObject, name: str) -> str:
    return row["relationships"][name]["data"]["id"]


def _token_address(composite: str, network: str) -> str:
    return composite.removeprefix(f"{network}_")


def _rows(payload: Payload) -> list[WireObject]:
    data = payload["data"]
    if not isinstance(data, list):
        raise ValueError("Expected a CoinGecko data array")
    return data


def _address(value: object, network: str) -> str:
    if network == "solana":
        return solana_address(value)
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid contract address")
    return value


def _resource_network(row: WireObject, address: str, requested: str | None) -> str:
    suffix = f"_{address}"
    resource_id = row["id"]
    if not isinstance(resource_id, str) or not resource_id.endswith(suffix):
        raise ValueError("Resource ID does not match the response address")
    actual = slug(resource_id.removesuffix(suffix))
    related = ((row.get("relationships") or {}).get("network", {}).get("data") or {}).get("id")
    if (related is not None and related != actual) or (requested is not None and requested != actual):
        raise ValueError("Response network does not match")
    return actual


def _pool_ref(row: WireObject, network: str | None) -> PoolRef:
    fields = row["attributes"]
    wire_address = fields["address"]
    network = _resource_network(row, wire_address, network)
    return PoolRef(
        network=network,
        address=_address(wire_address, network),
        dex_id=slug(_relation(row, "dex")),
        base_token_address=_address(_token_address(_relation(row, "base_token"), network), network),
        quote_token_address=_address(_token_address(_relation(row, "quote_token"), network), network),
        created_at=utc_timestamp(fields["pool_created_at"]),
    )


def pool_refs(payload: Payload, network: str) -> tuple[PoolRef, ...]:
    return tuple(_pool_ref(row, network) for row in _rows(payload))


def _volume_decimal(value: object) -> Decimal | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() and number >= 0 else None


def _volume_24h(fields: WireObject) -> Decimal | None:
    volume = fields.get("volume_usd")
    if volume is not None and not isinstance(volume, dict):
        return None
    nested = (volume or {}).get("h24")
    flat = fields.get("h24_volume_usd")
    value = _volume_decimal(flat if nested is None else nested)
    if nested is not None and flat is not None and _volume_decimal(flat) != value:
        return None
    return value


def _pool(row: WireObject, network: str | None) -> PoolSnapshot:
    ref = _pool_ref(row, network)
    fields = row["attributes"]
    counts = fields.get("transactions")
    transactions = counts.get("h24") if isinstance(counts, dict) else None
    if not isinstance(transactions, dict):
        transactions = {}
    return PoolSnapshot(
        ref=ref,
        reserve_usd=_snapshot_metric(fields.get("reserve_in_usd")),
        volume_24h=_snapshot_metric(_volume_24h(fields)),
        base_price_usd=_snapshot_metric(fields.get("base_token_price_usd")),
        buys_24h=nonnegative_integer(transactions.get("buys")),
        sells_24h=nonnegative_integer(transactions.get("sells")),
    )


def _address_key(address: str) -> str:
    return address.lower() if address[:2].lower() == "0x" else address


def survivor_volumes(
    payload: Payload, network: str, addresses: Sequence[str]
) -> tuple[tuple[str, Decimal | None], ...]:
    rows = _rows(payload)
    requested = {_address_key(address): address for address in addresses}
    result: list[tuple[str, Decimal | None]] = []
    for row in rows:
        try:
            fields = row["attributes"]
            address = _address(fields["address"], network)
            _resource_network(row, address, network)
        except ValueError, KeyError, TypeError, AttributeError:
            continue
        if (matched := requested.get(_address_key(address))) is not None:
            result.append((matched, _volume_24h(fields)))
    if rows and not result:
        raise ValueError("Multi-pool response contains no valid requested rows")
    return tuple(result)


def pool(payload: Payload, network: str, address: str) -> PoolSnapshot:
    result = _pool(payload["data"], network)
    if _address_key(result.ref.address) != _address_key(address):
        raise ValueError("Pool response address does not match the request")
    return result


def pools(
    payload: Payload, network: str | None = None, addresses: Sequence[str] | None = None
) -> tuple[PoolSnapshot, ...]:
    rows = _rows(payload)
    if addresses is None:
        return tuple(_pool(row, network) for row in rows)

    requested = {_address_key(address) for address in addresses}
    result: list[PoolSnapshot] = []
    for row in rows:
        try:
            snapshot = _pool(row, network)
        except ValueError, KeyError, TypeError, OverflowError, AttributeError, OSError:
            continue
        if _address_key(snapshot.ref.address) in requested:
            result.append(snapshot)
    if rows and not result:
        raise ValueError("Multi-pool response contains no valid requested rows")
    return tuple(result)


def categories(payload: Payload) -> tuple[Category, ...]:
    result: list[Category] = []
    for row in _rows(payload):
        name = row["attributes"]["name"]
        if not isinstance(name, str):
            raise ValueError("Invalid category name")
        result.append(Category(slug(row["id"]), name))
    return tuple(result)


def candles(
    payload: Payload, currency: CandleCurrency, *, expected_pair: tuple[str, str] | None = None
) -> tuple[Candle, ...]:
    if expected_pair is not None:
        meta = payload["meta"]
        if (meta["base"]["address"], meta["quote"]["address"]) != expected_pair:
            raise ValueError("Unexpected candle base or quote mint")
    try:
        return _candle_rows(payload, currency)
    except ValueError, KeyError, TypeError, OverflowError, AttributeError, OSError:
        if expected_pair is None:
            raise
    raise InvalidUpstreamPayloadError("Invalid response for the requested candle pair")


def _candle_rows(payload: Payload, currency: CandleCurrency) -> tuple[Candle, ...]:
    rows = payload["data"]["attributes"]["ohlcv_list"]
    if not isinstance(rows, list):
        raise ValueError("Expected a candle array")
    result: list[Candle] = []
    for ts, open_price, high, low, close, quantity in rows:
        o, h, low_price, c, volume = map(_required_float, (open_price, high, low, close, quantity))
        if not (0 < low_price <= min(o, c) <= max(o, c) <= h) or volume < 0:
            raise ValueError("Invalid candle price bounds or volume")
        result.append(
            Candle(
                ts=utc_timestamp(ts),
                o=o,
                h=h,
                l=low_price,
                c=c,
                volume_usd=volume if currency == "usd" else None,
                volume_quote=volume if currency == "token" else None,
                currency=currency,
            )
        )
    return tuple(result)


def _trade_amount(value: str | int | float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    try:
        # Legacy cache blobs may contain JSON floats. New wire values keep every digit.
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def _trade_fields(row: WireObject, network: str) -> WireObject:
    fields = row["attributes"]
    kind = fields["kind"]
    if kind not in ("buy", "sell"):
        raise ValueError("Unknown trade kind")
    upstream_id = row["id"]
    if not isinstance(upstream_id, str) or not upstream_id:
        raise ValueError("Invalid trade ID")
    return {
        "upstream_id": upstream_id,
        "block_number": int(fields["block_number"]),
        "block_timestamp": utc_timestamp(fields["block_timestamp"]),
        "tx_hash": transaction_signature(fields["tx_hash"], network),
        "tx_from_address": _address(fields["tx_from_address"], network),
        "kind": kind,
        "volume_usd": _required_float(fields["volume_in_usd"]),
        "price_from_usd": _float(fields.get("price_from_in_usd")),
        "price_to_usd": _float(fields.get("price_to_in_usd")),
        "price_from_quote": _float(fields.get("price_from_in_currency_token")),
        "price_to_quote": _float(fields.get("price_to_in_currency_token")),
        "from_token_address": fields.get("from_token_address"),
        "to_token_address": fields.get("to_token_address"),
        "from_token_amount": _trade_amount(fields.get("from_token_amount")),
        "to_token_amount": _trade_amount(fields.get("to_token_amount")),
        "is_anomalous": _bool(fields.get("is_anomalous")),
    }


def _trade_page[T: Trade](
    payload: Payload, items: tuple[T, ...], page_size: int, window: tuple[datetime, datetime] | None
) -> CursorPage[T]:
    if window is not None:
        start, end = window
        if any(not start <= trade.block_timestamp <= end for trade in items):
            raise ValueError("Trade timestamp is outside the requested range")
    meta = payload.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError("Invalid pagination metadata")
    cursor = meta.get("next_cursor")
    if cursor is not None and (not isinstance(cursor, str) or not cursor):
        raise ValueError("Invalid next cursor")
    # A range needs explicit pagination metadata regardless of the number of rows.
    short_page = window is None and len(items) < page_size
    return CursorPage(items, cursor, cursor_known="next_cursor" in meta or short_page)


def trades(
    payload: Payload, network: str, *, page_size: int, window: tuple[datetime, datetime] | None = None
) -> CursorPage[Trade]:
    items = tuple(Trade(**_trade_fields(row, network)) for row in _rows(payload))
    return _trade_page(payload, items, page_size, window)


def wallet_trades(
    payload: Payload, *, page_size: int, window: tuple[datetime, datetime] | None = None
) -> CursorPage[WalletTrade]:
    items = tuple(
        WalletTrade(
            **_trade_fields(row, "solana"),
            pool_address=solana_address(row["attributes"]["pool_address"]),
            pool_dex=row["attributes"].get("pool_dex"),
        )
        for row in _rows(payload)
    )
    return _trade_page(payload, items, page_size, window)


def token_info(payload: Payload, network: str, address: str) -> TokenInfo:
    row = payload["data"]
    fields = row["attributes"]
    actual = _address(fields["address"], network)
    if _address_key(actual) != _address_key(address):
        raise ValueError("Token response address does not match the request")
    _resource_network(row, actual, network)
    holders = fields.get("holders") or {}
    launch = fields.get("launchpad_details") or {}
    return TokenInfo(
        network=network,
        address=actual,
        decimals=_int(fields.get("decimals")),
        graduation_at=utc_timestamp(launch["completed_at"]) if launch.get("completed_at") else None,
        migrated_pool_address=launch.get("migrated_destination_pool_address"),
        snapshot=TokenInfoSnapshot(
            name=fields.get("name"),
            symbol=fields.get("symbol"),
            gt_score=_float(fields.get("gt_score")),
            holders_count=_int(holders.get("count")),
            top_10_holders_pct=_float((holders.get("distribution_percentage") or {}).get("top_10")),
            holders_updated_at=utc_timestamp(holders["last_updated"]) if holders.get("last_updated") else None,
            is_honeypot=_bool(fields.get("is_honeypot")),
            is_nsfw=_bool(fields.get("is_nsfw")),
            gt_verified=_bool(fields.get("gt_verified")),
            mint_authority=fields.get("mint_authority"),
            freeze_authority=fields.get("freeze_authority"),
        ),
    )


def api_usage(payload: Payload) -> ApiUsageSnapshot:
    return ApiUsageSnapshot(
        plan=payload.get("plan"),
        rate_limit_request_per_minute=_int(payload.get("rate_limit_request_per_minute")),
        monthly_call_credit=_int(payload.get("monthly_call_credit")),
        current_total_monthly_calls=_int(payload.get("current_total_monthly_calls")),
        current_remaining_monthly_calls=_int(payload.get("current_remaining_monthly_calls")),
        api_key_rate_limit_request_per_minute=_int(payload.get("api_key_rate_limit_request_per_minute")),
        api_key_monthly_call_credit=_int(payload.get("api_key_monthly_call_credit")),
        api_key_current_total_monthly_calls=_int(payload.get("api_key_current_total_monthly_calls")),
    )


def ping(payload: Payload) -> bool:
    if not isinstance(payload.get("gecko_says"), str):
        raise ValueError("Invalid ping response")
    return True
