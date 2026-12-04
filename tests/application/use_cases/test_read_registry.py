from dataclasses import replace
from typing import ClassVar, Never

import pytest

from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import MemoV2, RegistrySignature, RegistryTransaction, SystemTransfer
from placebo.application.use_cases.read_registry import read_registry, require_unregistered
from placebo.domain.registry.payload import REGISTRY_ADDRESS, memo_text

BLOCK_TIME = 1796227470
ACTIVATION = 476628959

VALID = RegistryTransaction(
    "valid",
    ACTIVATION + 9,
    BLOCK_TIME,
    "other-wallet",
    (MemoV2(memo_text("a" * 64), False), SystemTransfer("other-wallet", REGISTRY_ADDRESS, 0)),
)


class RegistryStub:
    def __init__(self) -> None:
        self.cursors: list[str | None] = []

    def first_available_block(self) -> int:
        return ACTIVATION

    def latest_blockhash(self) -> Never:
        raise AssertionError("reading cannot request a blockhash")

    def send_raw_transaction(self, signed_transaction: bytes) -> Never:
        raise AssertionError("reading cannot send a transaction")

    def signatures_for_address(
        self, address: str, *, before: str | None = None, limit: int = 1000
    ) -> tuple[RegistrySignature, ...]:
        assert address == REGISTRY_ADDRESS
        self.cursors.append(before)
        pages = {
            None: ("valid", "wrong-prefix", "bad-hex", "failed-index"),
            "failed-index": ("missing-time", "failed-body", "wrong-destination", "unavailable", "rpc-failed"),
        }
        return tuple(
            RegistrySignature(sig, VALID.slot, sig in {"failed-index", "failed-body"}, VALID.block_time, "finalized")
            for sig in pages.get(before, ())
        )[:limit]

    def get_transaction(self, signature: str) -> RegistryTransaction | None:
        if signature == "rpc-failed":
            raise OnchainReadError("getTransaction returned HTTP 429")
        if signature == "unavailable":
            return None
        memo, transfer = VALID.instructions
        rows = {
            "valid": VALID,
            "wrong-prefix": replace(VALID, instructions=(MemoV2("other/v1 " + "a" * 64, False), transfer)),
            "bad-hex": replace(VALID, instructions=(MemoV2("placebo/v1 " + "G" * 64, False), transfer)),
            "missing-time": replace(VALID, block_time=None),
            "failed-index": replace(VALID, failed=True),
            "failed-body": replace(VALID, failed=True),
            "wrong-destination": replace(VALID, instructions=(memo, SystemTransfer(VALID.payer, "other", 0))),
        }
        assert signature in rows
        return replace(rows[signature], signature=signature)


def test_read_registry_pages_and_reports_every_gap() -> None:
    chain = RegistryStub()
    result = read_registry(chain)
    assert chain.cursors == [None, "failed-index", "rpc-failed"]
    assert len(result.records) == 1
    assert (result.scanned, result.failed, result.unparseable) == (9, 2, 6)
    assert result.records[0].payer == VALID.payer
    assert result.records[0].block_time == VALID.block_time
    assert result.records[0].memo_hash == "a" * 64
    reasons = {issue.signature: issue.reason for issue in result.issues}
    assert "prefix" in reasons["wrong-prefix"]
    assert "SHA-256" in reasons["bad-hex"]
    assert "block time" in reasons["missing-time"]
    assert "failed" in reasons["failed-index"]
    assert "failed" in reasons["failed-body"]
    assert "REGISTRY" in reasons["wrong-destination"]
    assert "unavailable" in reasons["unavailable"]
    assert "429" in reasons["rpc-failed"]


def test_read_registry_respects_the_signature_limit() -> None:
    chain = RegistryStub()
    result = read_registry(chain, limit=1)
    assert result.scanned == 1
    assert chain.cursors == [None, "failed-index", "rpc-failed"]


class DuplicateRegistryStub(RegistryStub):
    rows: ClassVar[dict[str, RegistryTransaction]] = {
        "latest": replace(VALID, signature="latest", slot=ACTIVATION + 12, block_time=BLOCK_TIME + 300),
        "earliest": replace(VALID, signature="earliest", slot=ACTIVATION + 8),
        "same-slot": replace(VALID, signature="same-slot", slot=ACTIVATION + 8),
        "failed-earlier": replace(VALID, signature="failed-earlier", slot=ACTIVATION + 7, failed=True),
    }

    def signatures_for_address(
        self, address: str, *, before: str | None = None, limit: int = 1000
    ) -> tuple[RegistrySignature, ...]:
        rows = list(self.rows.values())
        start = 0 if before is None else list(self.rows).index(before) + 1
        return tuple(
            RegistrySignature(tx.signature, tx.slot, tx.failed, tx.block_time, "finalized")
            for tx in rows[start : start + limit]
        )

    def get_transaction(self, signature: str) -> RegistryTransaction | None:
        return self.rows[signature]


def test_lowest_finalized_successful_slot_is_authoritative_even_beyond_list_limit() -> None:
    chain = DuplicateRegistryStub()
    full = read_registry(chain)
    assert {record.signature: record.duplicate_of for record in full.records} == {
        "latest": "earliest",
        "earliest": None,
        "same-slot": "earliest",
    }
    assert [record.signature for record in full.authoritative_records] == ["earliest"]
    limited = read_registry(chain, limit=1)
    assert limited.scanned == 1
    assert limited.records[0].duplicate_of == "earliest"
    assert not limited.authoritative_records


@pytest.mark.parametrize("gap", ["missing-body", "contradictory-slot-time"])
def test_earliest_candidate_requires_consistent_finalized_evidence(gap: str) -> None:
    class IncompleteRegistryStub(DuplicateRegistryStub):
        rows: ClassVar[dict[str, RegistryTransaction]] = {
            **DuplicateRegistryStub.rows,
            "same-slot": replace(
                DuplicateRegistryStub.rows["same-slot"],
                block_time=BLOCK_TIME + 300 if gap == "contradictory-slot-time" else BLOCK_TIME,
            ),
        }

        def get_transaction(self, signature: str) -> RegistryTransaction | None:
            if gap == "missing-body" and signature == "earliest":
                return None
            return super().get_transaction(signature)

    report = read_registry(IncompleteRegistryStub())
    assert not report.authoritative_records
    assert all(record.authority_unverified for record in report.records)


@pytest.mark.parametrize("coverage", ["pruned", "unavailable"])
def test_registry_requires_ledger_history_to_activation(coverage: str) -> None:
    class PrunedRegistry(DuplicateRegistryStub):
        def first_available_block(self) -> int:
            if coverage == "unavailable":
                raise OnchainReadError("getFirstAvailableBlock unavailable")
            return ACTIVATION + 1

    report = read_registry(PrunedRegistry())
    assert not report.authoritative_records
    assert all(record.authority_unverified for record in report.records)


@pytest.mark.parametrize("defect", ["failure", "slot", "time", "unrelated"])
def test_earlier_evidence_only_blocks_the_affected_memo(defect: str) -> None:
    other = replace(
        VALID,
        signature="other",
        slot=VALID.slot + 1,
        instructions=(
            MemoV2(memo_text("b" * 64), False),
            SystemTransfer(VALID.payer, REGISTRY_ADDRESS, 0),
        ),
    )
    earlier = replace(VALID, signature="earlier", slot=VALID.slot - 1)
    if defect == "unrelated":
        earlier = replace(earlier, instructions=(SystemTransfer(VALID.payer, REGISTRY_ADDRESS, 1),))

    class Registry(RegistryStub):
        def signatures_for_address(
            self, address: str, *, before: str | None = None, limit: int = 1000
        ) -> tuple[RegistrySignature, ...]:
            if before is not None:
                return ()
            return (
                RegistrySignature(other.signature, other.slot, False, other.block_time, "finalized"),
                RegistrySignature(VALID.signature, VALID.slot, False, VALID.block_time, "finalized"),
                RegistrySignature(
                    earlier.signature,
                    earlier.slot - int(defect == "slot"),
                    defect == "failure",
                    None if defect == "unrelated" else BLOCK_TIME + int(defect == "time"),
                    "finalized",
                ),
            )

        def get_transaction(self, signature: str) -> RegistryTransaction | None:
            return {VALID.signature: VALID, other.signature: other, earlier.signature: earlier}[signature]

    report = read_registry(Registry())
    assert [record.signature for record in report.authoritative_records] == (
        ["other", "valid"] if defect == "unrelated" else ["other"]
    )
    if defect != "unrelated":
        assert report.records[-1].authority_unverified


def test_pre_activation_transactions_cannot_register() -> None:
    class Registry(DuplicateRegistryStub):
        rows: ClassVar[dict[str, RegistryTransaction]] = {
            "earliest": replace(DuplicateRegistryStub.rows["earliest"], slot=ACTIVATION),
            "before-activation": replace(VALID, signature="before-activation", slot=ACTIVATION - 1),
        }

    report = read_registry(Registry())
    assert [record.signature for record in report.authoritative_records] == ["earliest"]
    assert [issue.signature for issue in report.issues] == ["before-activation"]


@pytest.mark.parametrize("first_block", [None, ACTIVATION + 1])
def test_duplicate_check_requires_activation_history(first_block: int | None) -> None:
    class PrunedRegistry(DuplicateRegistryStub):
        def first_available_block(self) -> int:
            if first_block is None:
                raise OnchainReadError("activation history is unavailable")
            return first_block

    with pytest.raises(OnchainReadError):
        require_unregistered(PrunedRegistry(), "f" * 64)
