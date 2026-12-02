"""Wire identifier validation shared by adapters and fixture generation."""

import re
from collections.abc import Iterable

BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
SOLANA_ADDRESS_BYTES = 32
SOLANA_SIGNATURE_BYTES = 64
_TX_HASH = re.compile(r"(?:0x)?[0-9A-Fa-f]{64}")
_BASE58_INDEX = {character: index for index, character in enumerate(BASE58)}
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def slug(value: object) -> str:
    if not isinstance(value, str) or _SLUG.fullmatch(value) is None:
        raise ValueError("Invalid CoinGecko identifier")
    return value


def b58encode(number: int) -> str:
    result: list[str] = []
    while number:
        number, digit = divmod(number, len(BASE58))
        result.append(BASE58[digit])
    return "".join(reversed(result))


def _decoded_size(value: Iterable[str]) -> int:
    number = 0
    for character in value:
        number = number * len(BASE58) + _BASE58_INDEX[character]
    return (number.bit_length() + 7) // 8


def _is_base58_size(value: str, size: int) -> bool:
    if not size <= len(value) <= (size * 138 + 99) // 100:
        return False
    digits = value.lstrip("1")
    try:
        return len(value) - len(digits) + _decoded_size(digits) == size
    except KeyError:
        return False


def solana_address(value: object) -> str:
    if isinstance(value, str) and _is_base58_size(value, SOLANA_ADDRESS_BYTES):
        return value
    raise ValueError("Invalid Solana address")


def transaction_signature(value: object, network: str) -> str:
    if isinstance(value, str):
        valid = _is_base58_size(value, SOLANA_SIGNATURE_BYTES) if network == "solana" else _TX_HASH.fullmatch(value)
        if valid:
            return value
    raise ValueError("Invalid transaction signature")
