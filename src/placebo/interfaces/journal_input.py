"""Decode external journal entries and their spec preimages."""

import json

from placebo.application.use_cases.run_strategy import MAX_JOURNAL_ENTRIES, JournalInput
from placebo.domain.journal.chain import JournalHead, TrialEntry
from placebo.domain.spec.model import StrategySpec
from placebo.interfaces.spec_input import parse_spec_json
from placebo.interfaces.strict_json import loads

MAX_JOURNAL_BYTES = 256 * 1024


class InvalidTrialEntryError(ValueError):
    """An entry has the wrong fields or field values."""


def decode_trial_entries(document: object, *, max_entries: int | None = None) -> tuple[TrialEntry, ...]:
    if not isinstance(document, list):
        raise ValueError("journal entries must be a JSON array")
    if max_entries is not None and len(document) > max_entries:
        raise ValueError(f"journal exceeds {max_entries} entries")
    entries: list[TrialEntry] = []
    for position, row in enumerate(document):
        if not isinstance(row, dict):
            raise InvalidTrialEntryError(f"invalid trial entry at journal position {position}")
        try:
            entries.append(TrialEntry(**row))
        except TypeError, ValueError:
            raise InvalidTrialEntryError(f"invalid trial entry at journal position {position}") from None
    return tuple(entries)


def parse_journal_json(raw: bytes) -> JournalInput:
    if len(raw) > MAX_JOURNAL_BYTES:
        raise ValueError(f"journal exceeds {MAX_JOURNAL_BYTES} bytes")
    document = loads(raw)
    if isinstance(document, list):
        return JournalInput(decode_trial_entries(document, max_entries=MAX_JOURNAL_ENTRIES), {})
    if not isinstance(document, dict) or "entries" not in document:
        raise ValueError("journal must contain an entries array")
    if document.keys() - {"entries", "specs", "expected_head"}:
        raise ValueError("journal contains an unknown field")
    entries = decode_trial_entries(document["entries"], max_entries=MAX_JOURNAL_ENTRIES)
    return JournalInput(entries, _parse_specs(document.get("specs", {})), _parse_head(document.get("expected_head")))


def _parse_specs(value: object) -> dict[str, StrategySpec]:
    if not isinstance(value, dict):
        raise ValueError("journal specs must be an object keyed by spec SHA-256")
    if len(value) > MAX_JOURNAL_ENTRIES:
        raise ValueError(f"journal exceeds {MAX_JOURNAL_ENTRIES} spec preimages")
    specs: dict[str, StrategySpec] = {}
    for digest, spec in value.items():
        raw = json.dumps(spec, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        specs[digest] = parse_spec_json(raw)
    return specs


def _parse_head(value: object) -> JournalHead | None:
    if value is None:
        return None
    if isinstance(value, dict):
        try:
            return JournalHead(**value)
        except TypeError, ValueError:
            pass
    raise ValueError("invalid journal expected_head")
