import json
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import (
    MemoV2,
    RegistryChain,
    RegistrySignature,
    RegistryTransaction,
    SystemTransfer,
)
from placebo.domain.journal.chain import TrialEntry, append_entry
from placebo.domain.registry.payload import REGISTRY_ACTIVATION_SLOT, REGISTRY_ADDRESS, RegistrationPayload, memo_text
from placebo.interfaces import registry_provenance
from placebo.interfaces.journal_input import parse_journal_json

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("raw", "message"),
    [(b" " * (256 * 1024 + 1), "journal exceeds 262144 bytes"), (json.dumps([{}] * 513).encode(), "512 entries")],
)
def test_journal_limits_apply_before_decoding_entries(raw: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_journal_json(raw)


def test_registry_preserves_m1_invalid_entry_error() -> None:
    with pytest.raises(ValueError, match=r"^journal contains an invalid trial entry$"):
        registry_provenance.read_trial_journal(b"[{}]")


@pytest.fixture(autouse=True)
def fresh_verification_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_provenance, "_verified_registrations", {})


@pytest.fixture
def published_registration(monkeypatch: pytest.MonkeyPatch) -> RegistrationPayload:
    base = RegistrationPayload.from_json((ROOT / "registry/batch-1.json").read_bytes())
    entries: list[TrialEntry] = []
    for spec_hash in base.specs:
        entries.append(
            append_entry(
                entries[-1] if entries else None,
                spec_sha256=spec_hash,
                status="ok",
                cohort_fingerprint="e" * 64,
                semantics_hash=base.semantics["semantics_sha256"],
            )
        )
    head = entries[-1].entry_hash
    payload = replace(base, batch="offline-unsent", journal_head=head)
    original = bootstrap.committed_json_blobs

    def blobs(commit: str, path: str, *, recursive: bool = False, cwd: Path | None = None) -> Iterator[bytes]:
        if path == f"registry/journals/{head}.json":
            return iter((json.dumps([asdict(entry) for entry in entries]).encode(),))
        return original(commit, path, recursive=recursive, cwd=cwd)

    monkeypatch.setattr(bootstrap, "committed_json_blobs", blobs)
    monkeypatch.setattr(bootstrap, "registered_payload_blobs", lambda: iter((payload.canonical_bytes(),)))
    return payload


@pytest.fixture
def registry_chain(monkeypatch: pytest.MonkeyPatch) -> Mock:
    chain = Mock(spec=RegistryChain)
    chain.first_available_block.return_value = REGISTRY_ACTIVATION_SLOT
    chain.signatures_for_address.return_value = ()
    monkeypatch.setattr(bootstrap, "solana_registry_chain", Mock(return_value=nullcontext(chain)))
    return chain


def _finalized_registration(
    payload: RegistrationPayload, signature: str, slot: int, block_time: int
) -> tuple[RegistrySignature, RegistryTransaction]:
    hit = RegistrySignature(signature, slot, False, block_time, "finalized")
    tx = RegistryTransaction(
        hit.signature,
        hit.slot,
        hit.block_time,
        "payer",
        (MemoV2(memo_text(payload.sha256()), False), SystemTransfer("payer", REGISTRY_ADDRESS, 0)),
    )
    return hit, tx


def test_registration_anchor_requires_finalized_memo_and_caches_only_success(
    published_registration: RegistrationPayload, registry_chain: Mock
) -> None:
    payload = published_registration
    head = payload.journal_head
    assert head is not None
    chain = registry_chain
    open_chain = cast(Mock, bootstrap.solana_registry_chain)

    unknown = registry_provenance.journal_anchor("c" * 64)
    assert (unknown.label, unknown.reason) == ("self_reported", "not_registered")
    open_chain.assert_not_called()
    unsent = registry_provenance.journal_anchor(head)
    assert (unsent.label, unsent.reason) == ("self_reported", "not_registered")
    chain.signatures_for_address.side_effect = OnchainReadError("RPC unavailable")
    unavailable = registry_provenance.journal_anchor(head)
    assert (unavailable.label, unavailable.reason) == ("self_reported", "registration_unverified")

    hit, tx = _finalized_registration(payload, "signature", REGISTRY_ACTIVATION_SLOT + 1, payload.t_end - 300)
    chain.get_transaction.return_value = tx
    chain.signatures_for_address.side_effect = [(replace(hit, confirmation_status="confirmed"),), ()]
    unfinalized = registry_provenance.journal_anchor(head)
    assert (unfinalized.label, unfinalized.reason) == ("self_reported", "registration_unverified")
    chain.signatures_for_address.side_effect = [(hit,), ()]
    registered = registry_provenance.journal_anchor(head)
    assert (registered.label, registered.reason) == ("registered:offline-unsent", None)
    open_chain.reset_mock(side_effect=True, return_value=True)
    open_chain.side_effect = OnchainReadError("RPC unavailable")
    assert registry_provenance.journal_anchor(head) == registered
    open_chain.assert_not_called()


@pytest.mark.parametrize("defect", ["closed_window", "incomplete_history"])
def test_registration_anchor_rejects_invalid_commitment(
    published_registration: RegistrationPayload, registry_chain: Mock, defect: str
) -> None:
    payload = published_registration
    head = payload.journal_head
    assert head is not None
    slot = REGISTRY_ACTIVATION_SLOT + 1
    block_time = payload.t_end if defect == "closed_window" else payload.t_end - 300
    hit, tx = _finalized_registration(payload, "signature", slot, block_time)
    if defect == "incomplete_history":
        registry_chain.first_available_block.return_value = slot
    registry_chain.get_transaction.return_value = tx
    registry_chain.signatures_for_address.side_effect = [(hit,), ()]

    rejected = registry_provenance.journal_anchor(head)
    assert (rejected.label, rejected.reason) == ("self_reported", "registration_unverified")

    registry_chain.first_available_block.return_value = REGISTRY_ACTIVATION_SLOT
    registry_chain.signatures_for_address.side_effect = None
    unregistered = registry_provenance.journal_anchor(head)
    assert (unregistered.label, unregistered.reason) == ("self_reported", "not_registered")


@pytest.mark.parametrize("same_slot", [False, True])
def test_registration_anchor_orders_cached_and_new_batches_by_slot_and_signature(
    monkeypatch: pytest.MonkeyPatch, published_registration: RegistrationPayload, registry_chain: Mock, same_slot: bool
) -> None:
    head = published_registration.journal_head
    assert head is not None
    alpha = replace(published_registration, batch="alpha")
    zeta = replace(published_registration, batch="zeta")
    monkeypatch.setattr(
        bootstrap, "registered_payload_blobs", lambda: iter((alpha.canonical_bytes(), zeta.canonical_bytes()))
    )
    slot = REGISTRY_ACTIVATION_SLOT + 1
    block_time = alpha.t_end - 300
    alpha_slot = slot if same_slot else slot + 1
    alpha_hit, alpha_tx = _finalized_registration(alpha, "z" if same_slot else "a", alpha_slot, block_time)
    zeta_hit, zeta_tx = _finalized_registration(zeta, "a" if same_slot else "z", slot, block_time)
    transactions = {tx.signature: tx for tx in (alpha_tx, zeta_tx)}
    registry_chain.get_transaction.side_effect = transactions.__getitem__
    registry_chain.signatures_for_address.side_effect = [(alpha_hit,), ()]
    assert registry_provenance.journal_anchor(head).label == "registered:alpha"

    verify = Mock(wraps=registry_provenance.verify_registration_commitment)
    monkeypatch.setattr(registry_provenance, "verify_registration_commitment", verify)
    registry_chain.signatures_for_address.side_effect = [(alpha_hit, zeta_hit), ()]
    warm = registry_provenance.journal_anchor(head)
    verify.assert_called_once()
    assert verify.call_args.args[1] == zeta
    monkeypatch.setattr(registry_provenance, "_verified_registrations", {})
    registry_chain.signatures_for_address.side_effect = [(alpha_hit, zeta_hit), ()]
    fresh = registry_provenance.journal_anchor(head)
    assert warm == fresh
    assert (fresh.label, fresh.reason) == ("registered:zeta", None)


@pytest.mark.parametrize("include_duplicate", [False, True])
@pytest.mark.parametrize("both_cached", [False, True])
def test_registration_rescan_uses_earlier_authority_for_cached_payload(
    monkeypatch: pytest.MonkeyPatch,
    published_registration: RegistrationPayload,
    registry_chain: Mock,
    *,
    include_duplicate: bool,
    both_cached: bool,
) -> None:
    head = published_registration.journal_head
    assert head is not None
    alpha = replace(published_registration, batch="alpha")
    beta = replace(published_registration, batch="beta")
    monkeypatch.setattr(
        bootstrap, "registered_payload_blobs", lambda: iter((alpha.canonical_bytes(), beta.canonical_bytes()))
    )
    start = REGISTRY_ACTIVATION_SLOT
    block_time = alpha.t_end - 300
    early, early_tx = _finalized_registration(alpha, "early-alpha", start + 1, block_time)
    middle, middle_tx = _finalized_registration(beta, "beta", start + 2, block_time)
    late, late_tx = _finalized_registration(alpha, "late-alpha", start + 3, block_time)
    registry_chain.get_transaction.side_effect = {tx.signature: tx for tx in (early_tx, middle_tx, late_tx)}.__getitem__
    initial_hits = (late, middle) if both_cached else (late,)
    registry_chain.signatures_for_address.side_effect = [initial_hits, ()]
    initial = registry_provenance.journal_anchor(head)
    assert initial.label == ("registered:beta" if both_cached else "registered:alpha")
    expected_digests = {alpha.sha256(), beta.sha256()} if both_cached else {alpha.sha256()}
    assert set(registry_provenance._verified_registrations) == expected_digests

    refreshed = (late, middle, early) if include_duplicate else (middle, early)
    verify = Mock(wraps=registry_provenance.verify_registration_commitment)
    monkeypatch.setattr(registry_provenance, "verify_registration_commitment", verify)
    registry_chain.signatures_for_address.side_effect = [refreshed, ()]
    warm = registry_provenance.journal_anchor(head)
    verified_warm = {call.args[0].signature for call in verify.call_args_list}

    monkeypatch.setattr(registry_provenance, "_verified_registrations", {})
    registry_chain.signatures_for_address.side_effect = [refreshed, ()]
    cold = registry_provenance.journal_anchor(head)
    assert warm == cold
    assert (cold.label, cold.reason) == ("registered:alpha", None)
    assert verified_warm == ({early.signature} if both_cached else {early.signature, middle.signature})


@pytest.mark.parametrize("failing_rpc", ["index", "transaction", "history"])
def test_registration_rescan_preserves_cached_verification_during_outage(
    monkeypatch: pytest.MonkeyPatch,
    published_registration: RegistrationPayload,
    registry_chain: Mock,
    failing_rpc: str,
) -> None:
    alpha = replace(published_registration, batch="alpha")
    beta = replace(published_registration, batch="beta")
    head = alpha.journal_head
    assert head is not None
    payloads = [alpha.canonical_bytes()]
    monkeypatch.setattr(bootstrap, "registered_payload_blobs", lambda: iter(payloads))
    slot = REGISTRY_ACTIVATION_SLOT + 1
    hit, tx = _finalized_registration(alpha, "alpha", slot, alpha.t_end - 300)
    registry_chain.get_transaction.return_value = tx
    registry_chain.signatures_for_address.side_effect = [(hit,), ()]
    registered = registry_provenance.journal_anchor(head)
    assert (registered.label, registered.reason) == ("registered:alpha", None)

    payloads.append(beta.canonical_bytes())
    offline = OnchainReadError("RPC unavailable")
    registry_chain.signatures_for_address.side_effect = [(hit,), offline if failing_rpc == "index" else ()]
    if failing_rpc == "transaction":
        registry_chain.get_transaction.side_effect = offline
    elif failing_rpc == "history":
        registry_chain.first_available_block.side_effect = offline

    fallback = registry_provenance.journal_anchor(head)
    assert (fallback.label, fallback.reason) == ("registered:alpha", "verified_earlier")
    assert alpha.sha256() in registry_provenance._verified_registrations
    payloads.pop()
    assert registry_provenance.journal_anchor(head) == registered


def test_registration_rescan_discards_cached_record_absent_from_scan(
    monkeypatch: pytest.MonkeyPatch, published_registration: RegistrationPayload, registry_chain: Mock
) -> None:
    head = published_registration.journal_head
    assert head is not None
    alpha = replace(published_registration, batch="alpha")
    beta = replace(published_registration, batch="beta")
    monkeypatch.setattr(
        bootstrap, "registered_payload_blobs", lambda: iter((alpha.canonical_bytes(), beta.canonical_bytes()))
    )
    slot = REGISTRY_ACTIVATION_SLOT + 1
    block_time = alpha.t_end - 300
    first, first_tx = _finalized_registration(alpha, "alpha", slot, block_time)
    second, second_tx = _finalized_registration(beta, "beta", slot + 1, block_time)
    registry_chain.get_transaction.side_effect = {tx.signature: tx for tx in (first_tx, second_tx)}.__getitem__
    registry_chain.signatures_for_address.side_effect = [(first,), ()]
    assert registry_provenance.journal_anchor(head).label == "registered:alpha"

    registry_chain.signatures_for_address.side_effect = [(second,), ()]
    assert registry_provenance.journal_anchor(head).label == "registered:beta"
    assert alpha.sha256() not in registry_provenance._verified_registrations
