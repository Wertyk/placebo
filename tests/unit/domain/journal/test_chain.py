from dataclasses import asdict, replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from placebo.domain.journal.chain import (
    GENESIS_HASH,
    JournalHead,
    TrialEntry,
    TrialStatus,
    append_entry,
    count_trials,
    verify,
)


def _append(previous: TrialEntry | None, spec: str = "a" * 64, status: TrialStatus = "ok") -> TrialEntry:
    return append_entry(previous, spec_sha256=spec, status=status, cohort_fingerprint="b" * 64, semantics_hash="c" * 64)


def test_canonical_genesis_digest() -> None:
    first = _append(None)
    assert first.seq == 0
    assert first.prev_hash == GENESIS_HASH
    assert first.entry_hash == "1df001850fc7f05d6372ec66ed26e9a72b9603e6aa7a366f765bd37c92cb4aeb"
    assert verify([first], expected_head=first.head) is None


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("seq", 2),
        ("prev_hash", "d" * 64),
        ("spec_sha256", "d" * 64),
        ("status", "failed"),
        ("cohort_fingerprint", "d" * 64),
        ("semantics_hash", "d" * 64),
        ("entry_hash", "d" * 64),
    ],
)
def test_each_field_is_verified(field: str, replacement: str | int) -> None:
    first = _append(None)
    second = _append(first)
    tampered = replace(second, **{field: replacement})
    assert verify([first, tampered]) == 1


def test_verify_reorder_insertion_and_deletion() -> None:
    first = _append(None)
    second = _append(first)
    third = _append(second)
    assert verify([second, first, third]) == 0
    assert verify([first, third, second]) == 1
    assert verify([first, first, second, third]) == 1
    assert verify([first, third]) == 1
    assert verify([first, second], expected_head=third.head) == third.seq
    assert verify([], expected_head=third.head) == 0
    assert verify([first, second, third], expected_head=second.head) == third.seq
    assert verify([first, _append(first, "d" * 64)], expected_head=second.head) == 1


def test_empty_journal() -> None:
    assert verify([], expected_head=JournalHead(0, GENESIS_HASH)) is None
    assert count_trials([]) == 0


def test_entry_validates_local_invariants() -> None:
    first = _append(None)
    with pytest.raises(ValueError, match="seq"):
        replace(first, seq=-1)
    with pytest.raises(ValueError, match="prev_hash"):
        replace(first, prev_hash="d" * 64)
    with pytest.raises(ValueError, match="spec_sha256"):
        replace(first, spec_sha256="A" * 64)
    with pytest.raises(ValueError, match="status"):
        replace(first, status="unknown")
    with pytest.raises(ValueError, match="entry_hash"):
        replace(first, entry_hash="")


def test_count_trials_includes_failures_and_no_trades_once_per_spec() -> None:
    first = _append(None, status="failed")
    retry = _append(first)
    no_trades = _append(retry, "d" * 64, "no_trades")
    failed_only = _append(no_trades, "e" * 64, "failed")
    expected_unique = 3
    assert count_trials([first, retry, no_trades, failed_only]) == expected_unique


@given(st.lists(st.integers(min_value=0, max_value=15), max_size=25))
def test_journal_round_trip(specs: list[int]) -> None:
    entries: list[TrialEntry] = []
    for spec in specs:
        entries.append(_append(entries[-1] if entries else None, f"{spec:064x}"))
    reloaded = [TrialEntry(**asdict(entry)) for entry in entries]
    head = entries[-1].head if entries else JournalHead(0, GENESIS_HASH)
    assert verify(reloaded, expected_head=head) is None
    assert count_trials(reloaded) == len(set(specs))
