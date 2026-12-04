"""Solana operations and decoded evidence needed by registration use cases."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

REGISTRATION_BLOCKHASH_COMMITMENT = "confirmed"


@dataclass(frozen=True, slots=True)
class RecentBlockhash:
    blockhash: str
    last_valid_block_height: int


@dataclass(frozen=True, slots=True)
class RegistrySignature:
    signature: str
    slot: int
    failed: bool
    block_time: int | None
    confirmation_status: str | None


@dataclass(frozen=True, slots=True)
class MemoV2:
    text: str
    has_accounts: bool


@dataclass(frozen=True, slots=True)
class SystemTransfer:
    source: str
    destination: str
    lamports: int


class WalletInstruction(Enum):
    COMPUTE_BUDGET = "ComputeBudget111111111111111111111111111111"
    LIGHTHOUSE = "L2TExMFKdjpN9kozasaurPirfHy9P8sbXoAN1qA3S95"


type RegistryInstruction = MemoV2 | SystemTransfer | WalletInstruction | None


@dataclass(frozen=True, slots=True)
class RegistryTransaction:
    signature: str
    slot: int
    block_time: int | None
    payer: str
    # Unknown instructions retain their position as None.
    instructions: tuple[RegistryInstruction, ...] = ()
    failed: bool = False
    fee_lamports: int | None = None


class RegistryChain(Protocol):
    def first_available_block(self) -> int:
        """Return the lowest confirmed block still available in the RPC's ledger."""

    def latest_blockhash(self) -> RecentBlockhash:
        """Get a recent confirmed blockhash and its expiry height from the same RPC response."""

    def send_raw_transaction(self, signed_transaction: bytes) -> str:
        """Submit signed wire bytes and return their first signature if acknowledged by the RPC."""

    def signatures_for_address(
        self, address: str, *, before: str | None = None, limit: int = 1000
    ) -> tuple[RegistrySignature, ...]:
        """Get a page of finalized signatures, newest first."""

    def get_transaction(self, signature: str) -> RegistryTransaction | None:
        """Get a decoded finalized body, or None if the RPC has no result."""
