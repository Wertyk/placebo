"""Prepare the commitment and unsigned wire transaction for wallet signing."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import floor
from time import time

from placebo.application.ports_registry import RegistryChain
from placebo.application.use_cases.read_registry import require_unregistered
from placebo.domain.registry.payload import REGISTRY_ADDRESS, RegistrationPayload, memo_text, require_forward_window


@dataclass(frozen=True, slots=True)
class PreparedRegistration:
    canonical_payload: bytes
    payload_sha256: str
    memo: str
    registry_address: str
    unsigned_transaction: bytes
    last_valid_block_height: int | None = None


def prepare_registration(  # noqa: PLR0913
    payload: RegistrationPayload,
    payer: str,
    chain: RegistryChain,
    build_unsigned: Callable[[str, str, str], bytes],
    *,
    blockhash: str | None = None,
    clock: Callable[[], float] = time,
    reject_duplicates: bool = False,
    checked_through: str | None = None,
) -> PreparedRegistration:
    require_forward_window(payload.t_end, floor(clock()))
    canonical = payload.canonical_bytes()
    digest = sha256(canonical).hexdigest()
    if reject_duplicates:
        require_unregistered(chain, digest, checked_through=checked_through)
        require_forward_window(payload.t_end, floor(clock()))
    memo = memo_text(digest)
    last_valid_block_height = None
    if blockhash is None:
        recent = chain.latest_blockhash()
        blockhash = recent.blockhash
        last_valid_block_height = recent.last_valid_block_height
    wire = build_unsigned(payer, blockhash, memo)
    return PreparedRegistration(canonical, digest, memo, REGISTRY_ADDRESS, wire, last_valid_block_height)
