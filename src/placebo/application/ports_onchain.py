"""The finalized chain data needed by the migration scanner."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from placebo.domain.universe.migration import Migration


class OnchainReadError(RuntimeError):
    """The chain source could not complete a request."""


@dataclass(frozen=True, slots=True)
class SignatureHit:
    signature: str
    slot: int
    block_time: datetime | None
    failed: bool = False


@dataclass(frozen=True, slots=True)
class FinalizedHead:
    slot: int
    block_time: datetime | None


@dataclass(frozen=True, slots=True)
class TransactionMigrations:
    block_time: datetime | None
    pools: tuple[Migration, ...] = ()
    non_wsol_pools: int = 0
    decode_failures: int = 0


class MigrationTransaction(Protocol):
    @property
    def block_time(self) -> datetime | None:
        """Return the block time from the transaction body."""

    @property
    def failed(self) -> bool | None:
        """Return the finalized body status, or None if the evidence is unavailable."""

    def decode(self, block_time: datetime | None) -> TransactionMigrations:
        """Decode against the timestamp resolved for the whole slot."""


class MigrationSource(Protocol):
    @property
    def rpc_calls(self) -> int:
        """Count HTTP attempts, including retries, for this source."""

    def withdraw_authority(self) -> str:
        """Return the withdrawal authority from finalized Pump Global."""

    def finalized_head(self) -> FinalizedHead:
        """Return the finalized tip slot and its block time."""

    def signature_page(
        self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
    ) -> tuple[SignatureHit, ...]:
        """Get a descending page for this authority, before the exclusive cursor."""

    def discard_signature_pages(self, authority: str) -> None:
        """Discard checkpoints used for an index whose coverage could not be established."""

    def block_time(self, slot: int) -> datetime | None:
        """Get the finalized block time for a slot."""

    def transaction(self, hit: SignatureHit) -> MigrationTransaction | None:
        """Read the transaction, or return None for an unavailable result."""

    def discard_transaction_evidence(self, hit: SignatureHit) -> None:
        """Discard cached body and slot evidence when timestamps disagree."""


class CohortMigrationSource(MigrationSource, Protocol):
    def pool_creation_time(self, pool: str) -> datetime | None:
        """Prove canonical pool creation from finalized history or return no evidence."""
