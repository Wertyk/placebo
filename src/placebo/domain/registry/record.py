"""Finalized registration records and commitment checks."""

from collections.abc import Iterable
from dataclasses import dataclass

from placebo.domain.registry.payload import (
    REGISTRY_ACTIVATION_SLOT,
    RegistrationPayload,
    memo_hash,
    require_forward_window,
)


@dataclass(frozen=True, slots=True)
class RegistrationRecord:
    signature: str
    slot: int
    block_time: int
    payer: str
    memo: str
    duplicate_of: str | None = None
    authority_unverified: bool = False

    @property
    def memo_hash(self) -> str:
        return memo_hash(self.memo)


def verify_registration_commitment(record: RegistrationRecord, payload: RegistrationPayload) -> None:
    if record.slot < REGISTRY_ACTIVATION_SLOT:
        raise ValueError("registration precedes the v1 registry activation slot")
    if record.duplicate_of is not None or record.authority_unverified:
        raise ValueError("registration is not authoritative")
    if record.memo_hash != payload.sha256():
        raise ValueError("payload SHA-256 does not match the registration memo")
    require_forward_window(payload.t_end, record.block_time)


def verify_registration(
    record: RegistrationRecord, payload: RegistrationPayload, spec_hashes: Iterable[str]
) -> tuple[str, ...]:
    """Verify the payload and supplied canonical spec hashes, returning any missing spec hashes."""
    verify_registration_commitment(record, payload)
    supplied = set(spec_hashes)
    expected = set(payload.specs)
    if supplied - expected:
        raise ValueError("a supplied spec hash is not listed in the registration payload")
    return tuple(sorted(expected - supplied))
