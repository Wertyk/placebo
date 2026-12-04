"""Read the canonical published batch files and classify finalized records."""

import json
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from placebo.domain.registry.payload import InvalidRegistrationWindowError, RegistrationPayload
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.interfaces.registry_provenance import verify_provenance


def batch_filename(batch: str) -> str:
    if not batch or batch in {".", ".."} or any(char in batch for char in ("/", "\\", "\x00")):
        raise ValueError("batch must be a single filename component for publication")
    return f"{batch}.json"


def parse_payload(raw: bytes) -> RegistrationPayload:
    try:
        return RegistrationPayload.from_json(raw)
    except UnicodeDecodeError, json.JSONDecodeError, RecursionError:
        raise ValueError("expected a UTF-8 registration JSON object") from None


def load_published_payloads(payload_dir: Path) -> tuple[dict[str, RegistrationPayload], list[dict[str, str]]]:
    local_errors: list[dict[str, str]] = []
    payloads: dict[str, RegistrationPayload] = {}
    for path in sorted(payload_dir.glob("*.json")):
        try:
            raw = path.read_bytes()
            payload = parse_payload(raw)
            if raw != payload.canonical_bytes():
                raise ValueError("publication file must contain the exact canonical payload bytes")
            payloads[sha256(raw).hexdigest()] = payload
        except (OSError, ValueError) as error:
            local_errors.append({"path": str(path), "reason": str(error)})
    return payloads, local_errors


def verify_record(
    record: RegistrationRecord,
    payloads: dict[str, RegistrationPayload],
    *,
    has_activation_history: bool,
    cwd: Path | None = None,
    check_provenance: Callable[[RegistrationPayload], None] | None = None,
) -> dict[str, object]:
    result = {**asdict(record), "memo_hash": record.memo_hash}
    if record.authority_unverified:
        reason = (
            "RPC ledger history is unverified back to the v1 activation slot"
            if not has_activation_history
            else "registry evidence at or before the earliest known slot is incomplete or contradictory"
        )
        return {**result, "verification": "authority-unverified", "reason": reason}
    if record.duplicate_of is not None:
        return {**result, "verification": "duplicate"}
    payload = payloads.get(record.memo_hash)
    if payload is None:
        return {**result, "verification": "payload-missing"}
    result["batch"] = payload.batch
    try:
        verify_registration_commitment(record, payload)
        if check_provenance is None:
            verify_provenance(payload, cwd=cwd)
        else:
            check_provenance(payload)
    except InvalidRegistrationWindowError as error:
        return {**result, "verification": "invalid-window", "reason": str(error)}
    except (OSError, ValueError) as error:
        return {**result, "verification": "provenance-unverified", "reason": str(error)}
    return {**result, "verification": "verified"}
