"""Read final registrations and account for every signature inspected."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import (
    MemoV2,
    RegistryChain,
    RegistrySignature,
    RegistryTransaction,
    SystemTransfer,
    WalletInstruction,
)
from placebo.domain.registry.payload import REGISTRY_ACTIVATION_SLOT, REGISTRY_ADDRESS, memo_hash
from placebo.domain.registry.record import RegistrationRecord

_PAGE_SIZE = 1000


@dataclass(frozen=True, slots=True)
class RegistryIssue:
    signature: str
    reason: str
    failed: bool = False
    unresolved_slot: int | None = None
    unresolved_hash: str | None = None


@dataclass(frozen=True, slots=True)
class RegistryRead:
    records: tuple[RegistrationRecord, ...]
    issues: tuple[RegistryIssue, ...]
    first_available_block: int | None
    newest_signature: str | None = None

    @property
    def has_activation_history(self) -> bool:
        return self.first_available_block is not None and self.first_available_block <= REGISTRY_ACTIVATION_SLOT

    @property
    def authoritative_records(self) -> tuple[RegistrationRecord, ...]:
        return tuple(
            record for record in self.records if record.duplicate_of is None and not record.authority_unverified
        )

    @property
    def scanned(self) -> int:
        return len(self.records) + len(self.issues)

    @property
    def failed(self) -> int:
        return sum(issue.failed for issue in self.issues)

    @property
    def unparseable(self) -> int:
        return len(self.issues) - self.failed


def registration_record(transaction: RegistryTransaction) -> RegistrationRecord:
    if transaction.failed:
        raise ValueError("transaction failed")
    if transaction.block_time is None:
        raise ValueError("transaction has no block time")
    memo = _registration_memo(transaction)
    if transaction.slot < REGISTRY_ACTIVATION_SLOT:
        raise ValueError("transaction precedes the v1 registry activation slot")
    return RegistrationRecord(transaction.signature, transaction.slot, transaction.block_time, transaction.payer, memo)


def _registration_memo(transaction: RegistryTransaction) -> str:
    instructions = tuple(ix for ix in transaction.instructions if not isinstance(ix, WalletInstruction))
    match instructions:
        case (MemoV2(text=memo, has_accounts=False), SystemTransfer() as transfer) | (
            SystemTransfer() as transfer,
            MemoV2(text=memo, has_accounts=False),
        ):
            memo_hash(memo)
            if transfer != SystemTransfer(transaction.payer, REGISTRY_ADDRESS, 0):
                raise ValueError("System transfer must transfer exactly 0 lamports from the fee payer to REGISTRY")
        case _:
            raise ValueError("expected exactly one account-free Memo v2 and one System transfer")
    return memo


def verify_registry_index(hit: RegistrySignature, tx: RegistryTransaction) -> None:
    if (tx.signature, tx.slot) != (hit.signature, hit.slot):
        raise ValueError("transaction does not match the finalized signature index")
    if hit.confirmation_status not in (None, "finalized"):
        raise ValueError(f"signature index confirmation status {hit.confirmation_status!r} contradicts finalized")
    if hit.failed != tx.failed:
        raise ValueError("signature index and transaction disagree on whether the transaction failed")
    if hit.block_time is None or tx.block_time is None:
        raise ValueError("signature index and transaction must both provide a block time")
    if hit.block_time != tx.block_time:
        raise ValueError("signature index and transaction block times disagree")


def _read_hit(
    chain: RegistryChain, hit: RegistrySignature, *, raise_rpc_errors: bool
) -> RegistrationRecord | RegistryIssue:
    try:
        tx = chain.get_transaction(hit.signature)
        if tx is None:
            raise ValueError("finalized transaction is unavailable")
        if tx.signature != hit.signature:
            raise ValueError("transaction signature does not match the finalized signature index")
    except (OnchainReadError, ValueError) as error:
        if raise_rpc_errors and isinstance(error, OnchainReadError):
            raise
        return RegistryIssue(hit.signature, str(error), unresolved_slot=hit.slot)
    try:
        memo = _registration_memo(tx)
        if hit.slot == tx.slot and tx.slot < REGISTRY_ACTIVATION_SLOT:
            raise ValueError("transaction precedes the v1 registry activation slot")
    except ValueError as error:
        if hit.failed and tx.failed:
            return RegistryIssue(hit.signature, "finalized transaction failed", failed=True)
        return RegistryIssue(hit.signature, str(error))
    try:
        verify_registry_index(hit, tx)
    except ValueError as error:
        return RegistryIssue(
            hit.signature, str(error), unresolved_slot=min(hit.slot, tx.slot), unresolved_hash=memo_hash(memo)
        )
    if tx.failed:
        return RegistryIssue(hit.signature, "finalized transaction failed", failed=True)
    return registration_record(tx)


def registry_signatures(chain: RegistryChain, *, limit: int | None = None) -> Iterator[RegistrySignature]:
    if limit is not None and limit < 1:
        raise ValueError("registry scan limit must be positive")
    seen: set[str] = set()
    before = None
    while limit is None or len(seen) < limit:
        page_size = _PAGE_SIZE if limit is None else min(_PAGE_SIZE, limit - len(seen))
        hits = chain.signatures_for_address(REGISTRY_ADDRESS, before=before, limit=page_size)
        if not hits:
            break
        if len(hits) > page_size:
            raise OnchainReadError("registry signature page exceeds the requested limit")
        for hit in hits:
            if hit.signature in seen:
                raise OnchainReadError("registry signature pagination repeated a signature")
            seen.add(hit.signature)
            yield hit
        before = hits[-1].signature


class RegistrationAlreadyFinalizedError(ValueError):
    """The index already contains a finalized registration for this payload."""


def require_unregistered(chain: RegistryChain, payload_sha256: str, *, checked_through: str | None = None) -> None:
    """Check finalized history through a complete prior scan, or through activation."""
    first_block = _first_available_block(chain, raise_rpc_errors=True)
    if first_block is None or first_block > REGISTRY_ACTIVATION_SLOT:
        raise OnchainReadError("registry history is unavailable back to activation")

    for hit in registry_signatures(chain):
        if hit.signature == checked_through:
            return
        result = _read_hit(chain, hit, raise_rpc_errors=True)
        if isinstance(result, RegistryIssue):
            if result.unresolved_slot is not None and result.unresolved_hash in (None, payload_sha256):
                raise OnchainReadError("unable to check an indexed transaction for duplicate registration")
        elif result.memo_hash == payload_sha256:
            raise RegistrationAlreadyFinalizedError("payload already has a finalized registration")
    if checked_through is not None:
        raise OnchainReadError("the finalized index no longer includes the previous scan's newest signature")


def _first_available_block(chain: RegistryChain, *, raise_rpc_errors: bool) -> int | None:
    try:
        return chain.first_available_block()
    except OnchainReadError:
        if raise_rpc_errors:
            raise
        return None


def read_registry(chain: RegistryChain, *, limit: int | None = None, raise_rpc_errors: bool = False) -> RegistryRead:
    if limit is not None and limit < 1:
        raise ValueError("registry scan limit must be positive")
    first_available_block = _first_available_block(chain, raise_rpc_errors=raise_rpc_errors)
    has_history = first_available_block is not None and first_available_block <= REGISTRY_ACTIVATION_SLOT
    records: list[RegistrationRecord] = []
    issues: list[RegistryIssue] = []
    earliest: dict[str, RegistrationRecord] = {}
    gaps: dict[str | None, int] = {}
    slot_times: dict[int, int] = {}
    conflicting_slots: set[int] = set()
    newest_signature = None
    for index, hit in enumerate(registry_signatures(chain)):
        if index == 0:
            newest_signature = hit.signature
        visible = limit is None or index < limit
        if not visible and not earliest:
            break
        result = _read_hit(chain, hit, raise_rpc_errors=raise_rpc_errors)
        if isinstance(result, RegistryIssue):
            if visible:
                issues.append(result)
            if result.unresolved_slot is not None:
                gap = gaps.setdefault(result.unresolved_hash, result.unresolved_slot)
                gaps[result.unresolved_hash] = min(gap, result.unresolved_slot)
            continue
        if slot_times.setdefault(result.slot, result.block_time) != result.block_time:
            conflicting_slots.add(result.slot)
        digest = result.memo_hash
        if visible:
            records.append(result)
        elif digest not in earliest:
            continue
        previous = earliest.get(digest)
        if previous is None or (result.slot, result.signature) < (previous.slot, previous.signature):
            earliest[digest] = result

    indexed = []
    for record in records:
        first = earliest[record.memo_hash]
        indexed.append(
            replace(
                record,
                duplicate_of=first.signature if first.signature != record.signature else None,
                authority_unverified=(
                    not has_history
                    or first.slot in conflicting_slots
                    or gaps.get(None, first.slot + 1) <= first.slot
                    or gaps.get(record.memo_hash, first.slot + 1) <= first.slot
                ),
            )
        )
    return RegistryRead(tuple(indexed), tuple(issues), first_available_block, newest_signature)
