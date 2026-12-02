"""A deterministic hash chain of attempted strategy specifications."""

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal, TypedDict

GENESIS_HASH = "0" * 64
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
type TrialStatus = Literal["ok", "failed", "no_trades"]


class _Payload(TypedDict):
    seq: int
    prev_hash: str
    spec_sha256: str
    status: TrialStatus
    cohort_fingerprint: str
    semantics_hash: str


@dataclass(frozen=True, slots=True)
class JournalHead:
    """The total entry count and terminal digest, kept as a trusted checkpoint."""

    entry_count: int
    entry_hash: str

    def __post_init__(self) -> None:
        if type(self.entry_count) is not int or self.entry_count < 0:
            raise ValueError("entry_count must be a nonnegative integer")
        _validate_hash("entry_hash", self.entry_hash)
        if self.entry_count == 0 and self.entry_hash != GENESIS_HASH:
            raise ValueError("an empty journal head must use the genesis hash")


@dataclass(frozen=True, slots=True)
class TrialEntry:
    """A structurally valid record. Use verify to check its digest and link."""

    seq: int
    prev_hash: str
    spec_sha256: str
    status: TrialStatus
    cohort_fingerprint: str
    semantics_hash: str
    entry_hash: str

    def __post_init__(self) -> None:
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("seq must be a nonnegative integer")
        if self.status not in ("ok", "failed", "no_trades"):
            raise ValueError("status must be ok, failed, or no_trades")
        for field in ("prev_hash", "spec_sha256", "cohort_fingerprint", "semantics_hash", "entry_hash"):
            _validate_hash(field, getattr(self, field))
        if self.seq == 0 and self.prev_hash != GENESIS_HASH:
            raise ValueError("prev_hash must be the genesis hash at seq 0")

    @property
    def head(self) -> JournalHead:
        return JournalHead(self.seq + 1, self.entry_hash)


def append_entry(
    previous: TrialEntry | None,
    *,
    spec_sha256: str,
    status: TrialStatus,
    cohort_fingerprint: str,
    semantics_hash: str,
) -> TrialEntry:
    """Build the next entry from the current tail, or the genesis entry from None."""
    payload: _Payload = {
        "seq": 0 if previous is None else previous.seq + 1,
        "prev_hash": GENESIS_HASH if previous is None else previous.entry_hash,
        "spec_sha256": spec_sha256,
        "status": status,
        "cohort_fingerprint": cohort_fingerprint,
        "semantics_hash": semantics_hash,
    }
    return TrialEntry(**payload, entry_hash=_hash_payload(payload))


def verify(entries: Iterable[TrialEntry], *, expected_head: JournalHead | None = None) -> int | None:
    """Return the first failing sequence position, or None for a valid chain.

    A trusted head detects suffix deletion and a rewritten chain. If only the
    terminal digest differs, the terminal position is the one that fails.
    """
    prev_hash = GENESIS_HASH
    entry_count = 0
    for seq, entry in enumerate(entries):
        if expected_head is not None and seq >= expected_head.entry_count:
            return seq
        if entry.seq != seq or entry.prev_hash != prev_hash:
            return seq
        payload = asdict(entry)
        del payload["entry_hash"]
        if _hash_payload(payload) != entry.entry_hash:
            return seq
        prev_hash = entry.entry_hash
        entry_count += 1

    if expected_head is not None:
        if entry_count < expected_head.entry_count:
            return entry_count
        if prev_hash != expected_head.entry_hash:
            return entry_count - 1
    return None


def count_trials(entries: Iterable[TrialEntry]) -> int:
    """Count unique spec digests across all statuses in the supplied journal."""
    return len({entry.spec_sha256 for entry in entries})


def _validate_hash(field: str, value: str) -> None:
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 hex digest")


def _hash_payload(payload: _Payload | dict[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(canonical.encode("ascii")).hexdigest()
