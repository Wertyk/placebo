import json
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from placebo.domain.registry.payload import RegistrationPayload, memo_hash, memo_text, report_cutoff
from placebo.domain.spec.model import MAX_SAFE_INTEGER

WIRE = (
    b'{"batch":"batch-\\u00e9","git_commit":"abababababababababababababababababababab",'
    b'"journal_head":null,"kind":"placebo/registration","n_trials":1,"report_at":1700000123,'
    b'"semantics":{"canonicalizer_sha256":"'
    + b"e" * 64
    + b'","future-field":"v2.1","reference_sha256":"'
    + b"a" * 64
    + b'","semantics_sha256":"'
    + b"b" * 64
    + b'","semantics_version":"v1","spec_schema_sha256":"'
    + b"c" * 64
    + b'","version_sha256":"'
    + b"d" * 64
    + b'"},"specs":'
    b'["1111111111111111111111111111111111111111111111111111111111111111"],"t_end":1700000100,"version":1}'
)


def test_canonical_golden_and_exact_memo() -> None:
    payload = RegistrationPayload.from_json(WIRE)
    assert payload.canonical_bytes() == WIRE
    assert payload.sha256() == "3b556607a88dbc7b9f6d580d17857a5d3b5b46cff917fa1526faa5b2c130dcf3"
    assert payload.memo() == "placebo/v1 " + payload.sha256()
    assert memo_hash(payload.memo()) == payload.sha256()


@pytest.mark.parametrize("value", ["", "a" * 63, "A" * 64, "g" * 64, "a" * 64 + "\n"])
def test_invalid_memo_hash(value: str) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        memo_text(value)


@given(st.integers(min_value=0, max_value=2**53 - 1))
def test_cutoff_roundtrip(report_at: int) -> None:
    payload = replace(RegistrationPayload.from_json(WIRE), report_at=report_at, t_end=report_at // 300 * 300)
    assert RegistrationPayload.from_json(payload.canonical_bytes()) == payload


def test_rejects_unsorted_specs_bad_timing_and_duplicate_keys() -> None:
    payload = RegistrationPayload.from_json(WIRE)
    for change in (
        {"specs": ("2" * 64, "1" * 64)},
        {"specs": ("1" * 64, "1" * 64)},
        {"n_trials": True},
        {"n_trials": 0},
        {"t_end": 1700000123},
        {"semantics": {"new_key": "v1"}},
        {"semantics": {"semantics_version": ""}},
        {"semantics": {"semantics_version": "v1", "unknown": 4}},
    ):
        with pytest.raises(ValueError, match=r"specs|trials|t_end|semantics"):
            replace(payload, **change)
    with pytest.raises(ValueError, match="duplicate"):
        RegistrationPayload.from_json(WIRE.replace(b'"version":1', b'"version":1,"version":1'))


def test_manifest_cannot_be_mutated_after_validation() -> None:
    manifest = dict(RegistrationPayload.from_json(WIRE).semantics)
    payload = replace(RegistrationPayload.from_json(WIRE), semantics=manifest)
    manifest["semantics_version"] = "v2"
    assert payload.semantics["semantics_version"] == "v1"
    with pytest.raises(TypeError):
        payload.semantics["semantics_version"] = "v3"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "key", ["semantics_sha256", "reference_sha256", "version_sha256", "spec_schema_sha256", "canonicalizer_sha256"]
)
@pytest.mark.parametrize("digest", [None, "pending", "A" * 64, "0" * 63])
def test_h4_requires_every_lowercase_manifest_digest(key: str, digest: str | None) -> None:
    document = json.loads(WIRE)
    if digest is None:
        document["semantics"].pop(key, None)
    else:
        document["semantics"][key] = digest
    with pytest.raises(ValueError, match=rf"semantics\.{key}.*SHA-256"):
        RegistrationPayload.from_json(json.dumps(document).encode())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_trials", 9_007_199_254_740_993),
        ("report_at", MAX_SAFE_INTEGER + 1),
        ("t_end", report_cutoff(-MAX_SAFE_INTEGER)),
    ],
)
def test_low_payload_integers_use_the_project_safe_range(field: str, value: int) -> None:
    document = json.loads(WIRE)
    document[field] = value
    if field == "report_at":
        document["t_end"] = report_cutoff(value)
    elif field == "t_end":
        document["report_at"] = -MAX_SAFE_INTEGER
    with pytest.raises(ValueError, match=rf"{field} must be a safe integer"):
        RegistrationPayload.from_json(json.dumps(document).encode())
