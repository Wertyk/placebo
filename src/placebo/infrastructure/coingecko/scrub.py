"""Generate synthetic fixtures from recorded JSON shapes."""

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from placebo.infrastructure.cache.sqlite_ttl import Payload
from placebo.infrastructure.coingecko.credentials import CredentialGuard
from placebo.infrastructure.coingecko.identifiers import (
    BASE58,
    SOLANA_ADDRESS_BYTES,
    SOLANA_SIGNATURE_BYTES,
    b58encode,
)

_ADDRESS = re.compile(r"(?<![A-Za-z0-9])(?:0x[0-9a-fA-F]{40,64}|[1-9A-HJ-NP-Za-km-z]{32,90})(?![A-Za-z0-9])")
_COMPOSITE = re.compile(r"([a-zA-Z0-9-]+)_(" + _ADDRESS.pattern + r")")
_ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_EPOCH = datetime(2002, 1, 1, tzinfo=UTC)
_BAR_SECONDS = 300
_BAR_FIELDS = 6
_DISTRIBUTION = "data.attributes.holders.distribution_percentage"
# Only documented members at these exact paths are structural. Unknown containers are dynamic maps.
_PERIODS = "m5 m15 m30 h1 h6 h24"
_RELATIONS = "base_token quote_token dex network"
_SCHEMA = {
    "": """data included meta status plan gecko_says rate_limit_request_per_minute monthly_call_credit
           current_total_monthly_calls current_remaining_monthly_calls api_key_rate_limit_request_per_minute
           api_key_monthly_call_credit api_key_current_total_monthly_calls api_key_current_remaining_monthly_calls""",
    "status": "error_code error_message",
    "data": "id type attributes relationships",
    "included": "id type attributes",
    "included.attributes": "address name symbol decimals image_url coingecko_coin_id",
    "data.relationships": _RELATIONS,
    "data.attributes": """
        address banner_image_url base_token_price_native_currency base_token_price_quote_token
        base_token_price_usd block_number block_timestamp categories coingecko_coin_id community_sus_report
        decimals description developer_address developer_holding_percentage discord_url farcaster_url fdv_usd
        freeze_authority from_token_address from_token_amount gt_category_ids gt_score gt_score_details gt_verified
        h24_tx_count h24_volume_usd holders image image_url is_anomalous is_honeypot is_nsfw kind launchpad_details
        locked_liquidity_percentage market_cap_usd mint_authority name ohlcv_list pool_address pool_created_at
        pool_dex pool_fee_percentage pool_name price_change_percentage price_from_in_currency_token
        price_from_in_usd price_to_in_currency_token price_to_in_usd quote_token_price_base_token
        quote_token_price_native_currency quote_token_price_usd reserve_in_usd sentiment_vote_negative_percentage
        sentiment_vote_positive_percentage symbol telegram_handle to_token_address to_token_amount token_price_usd
        transactions twitter_handle tx_from_address tx_hash volume_change_percentage volume_in_usd volume_usd
        websites zora_url
    """,
    "data.attributes.gt_score_details": "creation holders info pool transaction",
    "data.attributes.holders": "count distribution_percentage last_updated",
    _DISTRIBUTION: "top_10 11_20 11_30 21_40 31_50 rest",
    "data.attributes.launchpad_details": (
        "completed completed_at graduation_percentage migrated_destination_pool_address"
    ),
    "data.attributes.image": "large small thumb",
    "data.attributes.price_change_percentage": _PERIODS,
    "data.attributes.transactions": _PERIODS,
    "data.attributes.volume_change_percentage": "h1 h6 h12 h24",
    "data.attributes.volume_usd": _PERIODS,
    "meta": "base quote next_cursor",
    "meta.base": "address coingecko_coin_id name symbol",
    "meta.quote": "address coingecko_coin_id name symbol",
}
_SCHEMA.update({f"data.relationships.{relation}": "data" for relation in _RELATIONS.split()})
_SCHEMA.update({f"data.relationships.{relation}.data": "id type" for relation in _RELATIONS.split()})
_SCHEMA.update(
    {
        f"data.attributes.transactions.{period}": "buys sellers sells buyers unique_traders"
        for period in _PERIODS.split()
    }
)
_FIELDS_BY_PATH = {name: frozenset(fields.split()) for name, fields in _SCHEMA.items()}

type Position = tuple[str | int, ...]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _seed(position: Position) -> int:
    return int(_digest("fixture-v2:" + repr(position))[:16], 16)


def _fake_base58(length: int, position: Position) -> str:
    stream = hashlib.shake_256(repr(position).encode()).digest(max(1, length))
    return "".join(BASE58[byte % len(BASE58)] for byte in stream)


def _fake_identifier(length: int, size: int, position: Position) -> str:
    # Vary a short suffix of a repeated-character Base58 pattern. The selected
    # value must decode to the right byte width, including any leading zeroes.
    radix = len(BASE58)
    for leading in range(min(size, length)):
        digits = length - leading
        remaining = size - leading
        low, high = 256 ** (remaining - 1), 256**remaining
        stride = radix ** (digits - 1)
        first = max(1, (low + stride - 1) // stride)
        prefix = first * stride
        suffix_limit = min(radix**4, stride, high - prefix)
        if first < radix and suffix_limit > 0:
            offset = _seed(position) % suffix_limit if suffix_limit > 1 else 0
            return "1" * leading + b58encode(prefix + offset)
    return _fake_base58(length, position)


def _synthetic_number(value: int | float, position: Position) -> int | float:
    field = position[-1]
    if field == "decimals":
        modulus, divisor = 19, 1
    elif any("percentage" in part or part.startswith("gt_score") for part in position if isinstance(part, str)):
        modulus, divisor = (101, 1) if isinstance(value, int) else (10001, 100)
    else:
        modulus, divisor = (1_000_000, 1) if isinstance(value, int) else (1_000_000, 1000)
    generated = _seed(position) % modulus
    if generated / divisor == value:
        generated = (generated + 1) % modulus
    return generated if isinstance(value, int) else generated / divisor


def _different_text(source: str, replacement: str) -> str:
    if replacement == source:
        offset = (BASE58.index(replacement[0]) + 1) % len(BASE58)
        return BASE58[offset] + replacement[1:]
    return replacement


def _coherent_bar(row: list[object], position: Position, index: int) -> list[object]:
    # The scenario depends on the fixture position and scalar types.
    base = 100 + _seed(position) % 500
    open_price, close_price = base + 2, base + _seed((*position, "close")) % 9
    numbers = (
        int(_EPOCH.timestamp()) - index * _BAR_SECONDS,
        open_price,
        max(open_price, close_price) + 1,
        min(open_price, close_price) - 1,
        close_price,
        1 + _seed((*position, "volume")) % 900,
    )
    return [float(number) if isinstance(old, float) else number for old, number in zip(row, numbers, strict=True)]


def _number_like(value: object, number: int) -> int | float | str:
    if isinstance(value, str):
        return str(number)
    return float(number) if isinstance(value, float) else number


def _holder_partition(fields: Payload, position: Position) -> None:
    weights = {
        key: 1 + _seed((*position, key)) % 1000
        for key, value in fields.items()
        if type(value) in (int, float) or (isinstance(value, str) and _NUMBER.fullmatch(value))
    }
    total = sum(weights.values())
    cumulative = assigned = 0
    for key, weight in weights.items():
        cumulative += weight
        boundary = cumulative * 100 // total
        fields[key] = _number_like(fields[key], boundary - assigned)
        assigned = boundary


def _transaction_fields(fields: Payload) -> None:
    signature = fields.get("tx_hash")
    if not isinstance(signature, str):
        return
    offset = _seed(("transaction", signature)) % 31_536_000
    block = fields.get("block_number")
    if type(block) in (int, float, str):
        fields["block_number"] = _number_like(block, offset + 1)
    if isinstance(fields.get("block_timestamp"), str):
        fields["block_timestamp"] = (_EPOCH + timedelta(seconds=offset)).isoformat()


class _Scenario:
    def __init__(self) -> None:
        self.addresses: dict[str, str] = {}
        self.networks: dict[str, str] = {}

    def identifier(self, value: str, *, size: int = SOLANA_ADDRESS_BYTES) -> str:
        replacement = self.addresses.get(value)
        if replacement is None:
            position = ("identifier-v3", len(self.addresses), len(value))
            replacement = _fake_identifier(len(value), size, position)
            if replacement == value:
                replacement = _fake_identifier(len(value), size, (*position, "alternate"))
            self.addresses[value] = replacement
        return replacement

    def _network(self, value: str) -> str:
        if value not in self.networks:
            index = len(self.networks)
            self.networks[value] = "solana" if index == 0 else f"fixture-network-{index}"
        return self.networks[value]

    def _text(self, value: str, position: Position) -> str:  # noqa: PLR0911
        field = position[-1]
        if field == "id" and (match := _COMPOSITE.fullmatch(value)):
            network, address = match.groups()
            return f"{self._network(network)}_{self.identifier(address)}"
        if field == "id":
            if position[-3:] == ("network", "data", "id"):
                return self._network(value)
            identifier = f"fixture-{_seed(position):016x}"
            return identifier if identifier != value else f"{identifier}-id"
        if field == "tx_hash":
            return self.identifier(value, size=SOLANA_SIGNATURE_BYTES)
        if isinstance(field, str) and (field == "address" or field.endswith("_address")):
            return self.identifier(value)
        if _ISO_TIMESTAMP.fullmatch(value):
            when = _EPOCH + timedelta(seconds=_seed(position) % 31_536_000)
            return when.isoformat()
        if field == "kind":
            return ("buy", "sell")[_seed(position) % 2]
        if field not in {"name", "symbol", "pool_name", "next_cursor"} and _NUMBER.fullmatch(value):
            numeric = int(value) if field == "decimals" and value.isdecimal() else float(value)
            return str(_synthetic_number(numeric, position))
        return _different_text(value, _fake_base58(len(value), position))

    def record(self, value: Payload, position: Position = ()) -> Payload:
        path = ".".join(part for part in position if isinstance(part, str))
        documented = _FIELDS_BY_PATH.get(path, frozenset())
        fields = (
            (key if key in documented else f"fixture_field_{i}", item) for i, (key, item) in enumerate(value.items())
        )
        result = {key: self.scrub(item, (*position, key)) for key, item in fields}
        if path == _DISTRIBUTION:
            _holder_partition(result, position)
        if path == "data.attributes":
            _transaction_fields(result)
        return result

    def scrub(self, value: object, position: Position) -> object:  # noqa: PLR0911
        if isinstance(value, dict):
            return self.record(value, position)
        if isinstance(value, list):
            index = position[-1]
            if (
                isinstance(index, int)
                and position[-2:-1] == ("ohlcv_list",)
                and len(value) == _BAR_FIELDS
                and all(type(item) in (int, float) for item in value)
            ):
                return _coherent_bar(value, position, index)
            return [self.scrub(item, (*position, i)) for i, item in enumerate(value)]
        if isinstance(value, str):
            return self._text(value, position)
        if isinstance(value, bool):
            ordinal = sum(part for part in position if isinstance(part, int))
            return bool((_seed((position[-1],)) + ordinal) % 2)
        if isinstance(value, int | float):
            return _synthetic_number(value, position)
        return value


def _texts(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _texts(child)
    elif isinstance(value, str):
        yield value


def address_fingerprints(value: object) -> set[str]:
    return {_digest(match.group()) for item in _texts(value) for match in _ADDRESS.finditer(item)}


def scrub_response(payload: Payload) -> tuple[Payload, set[str]]:
    denylist = address_fingerprints(payload)
    fixture = _Scenario().record(payload)
    if not address_fingerprints(fixture).isdisjoint(denylist):
        raise ValueError("Synthetic fixture matches a recorded identifier")
    return fixture, denylist


def write_fixture(payload: Payload, destination: Path, *, credential: CredentialGuard | None = None) -> None:
    if destination.suffix == ".denylist":
        raise ValueError("The fixture output must have a different name from its denylist")
    result, denylist = scrub_response(payload)
    fixture_json = json.dumps(result, indent=2, ensure_ascii=True) + "\n"
    fingerprints = "".join(f"{digest}\n" for digest in sorted(denylist))
    if credential is not None and credential.contains((result, fixture_json, fingerprints)):
        raise ValueError("Refusing to write a fixture containing a credential")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(fixture_json, encoding="utf-8")
    destination.with_suffix(".denylist").write_text(fingerprints, encoding="utf-8")


def scrub_file(source: Path, destination: Path, *, credential: CredentialGuard | None = None) -> None:
    if source.resolve() in {destination.resolve(), destination.with_suffix(".denylist").resolve()}:
        raise ValueError("Use a separate output path for the scrubbed fixture")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except UnicodeError, ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise ValueError("The recording must contain a JSON object")
    write_fixture(payload, destination, credential=credential)
