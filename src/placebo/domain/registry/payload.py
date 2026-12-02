"""The version 1 registration commitment."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from types import MappingProxyType
from typing import cast

from placebo.domain.spec.model import MAX_SAFE_INTEGER

MEMO_PROGRAM_ADDRESS = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr"
REGISTRY_ADDRESS = "D1RrJyUDXTFwdd933qSifhQSvbDmEXutq1TUC7zMSVau"
REGISTRY_ACTIVATION_SLOT = 476628959
MEMO_PREFIX = "placebo/v1 "
REGISTRATION_KIND = "placebo/registration"
REGISTRATION_VERSION = 1
BAR_SECONDS = 300

_HEX = frozenset("0123456789abcdef")
_FIELDS = frozenset(
    {"kind", "version", "batch", "specs", "semantics", "git_commit", "report_at", "t_end", "n_trials", "journal_head"}
)
_SEMANTICS_DIGESTS = (
    "semantics_sha256",
    "reference_sha256",
    "version_sha256",
    "spec_schema_sha256",
    "canonicalizer_sha256",
)


def _is_hex(value: object, size: int) -> bool:
    return isinstance(value, str) and len(value) == size and _HEX.issuperset(value)


def _is_label(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.isprintable() and value == value.strip()


def _is_version(value: object) -> bool:
    return _is_label(value) and isinstance(value, str) and all(not char.isspace() for char in value)


def _validated_manifest(semantics: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(semantics, Mapping):
        raise ValueError("semantics must be a mapping")
    manifest = dict(semantics)
    if not _is_version(manifest.get("semantics_version")):
        raise ValueError("semantics.semantics_version must be a version string")
    for key in _SEMANTICS_DIGESTS:
        if not _is_hex(manifest.get(key), 64):
            raise ValueError(f"semantics.{key} must be a lowercase SHA-256 digest")
    if any(not _is_label(key) or not _is_version(value) for key, value in manifest.items()):
        raise ValueError("semantics must contain version strings or digests")
    return MappingProxyType(manifest)


def memo_text(payload_hash: str) -> str:
    if not _is_hex(payload_hash, 64):
        raise ValueError("memo must carry a lowercase SHA-256 digest")
    return MEMO_PREFIX + payload_hash


def memo_hash(memo: str) -> str:
    if not memo.startswith(MEMO_PREFIX):
        raise ValueError("memo must start with the Placebo v1 prefix")
    digest = memo[len(MEMO_PREFIX) :]
    memo_text(digest)
    return digest


def report_cutoff(report_at: int) -> int:
    return report_at // BAR_SECONDS * BAR_SECONDS


class InvalidRegistrationWindowError(ValueError):
    """The registration cutoff leaves no forward observation bar."""


def require_forward_window(t_end: int, start_unix: int) -> None:
    if report_cutoff(start_unix) >= t_end:
        raise InvalidRegistrationWindowError("t_end must be after the start time floored to the 300-second grid")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("registration JSON contains a duplicate key")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class RegistrationPayload:
    batch: str
    specs: tuple[str, ...]
    semantics: Mapping[str, str]
    git_commit: str
    report_at: int
    t_end: int
    n_trials: int
    journal_head: str | None
    kind: str = field(init=False, default=REGISTRATION_KIND)
    version: int = field(init=False, default=REGISTRATION_VERSION)

    def __post_init__(self) -> None:
        if not _is_label(self.batch):
            raise ValueError("batch must be a non-empty printable string")
        if not isinstance(self.specs, tuple) or not self.specs or any(not _is_hex(spec, 64) for spec in self.specs):
            raise ValueError("specs must contain at least one lowercase SHA-256 digest")
        if self.specs != tuple(sorted(set(self.specs))):
            raise ValueError("specs must be sorted and unique")
        object.__setattr__(self, "semantics", _validated_manifest(self.semantics))
        if not _is_hex(self.git_commit, 40):
            raise ValueError("git_commit must be 40 lowercase hex digits")
        for key, value in (("report_at", self.report_at), ("t_end", self.t_end), ("n_trials", self.n_trials)):
            if type(value) is not int or abs(value) > MAX_SAFE_INTEGER:
                raise ValueError(f"{key} must be a safe integer (magnitude at most {MAX_SAFE_INTEGER})")
        if self.t_end != report_cutoff(self.report_at):
            raise ValueError("t_end must be report_at rounded down to a 300-second boundary")
        if self.n_trials < len(self.specs):
            raise ValueError("n_trials must be an integer at least as large as the number of specs")
        if self.journal_head is None and self.n_trials != len(self.specs):
            raise ValueError("n_trials must equal the number of distinct batch specs without a journal")
        if self.journal_head is not None and not _is_hex(self.journal_head, 64):
            raise ValueError("journal_head must be a lowercase SHA-256 digest or null")

    @classmethod
    def from_json(cls, raw: bytes) -> RegistrationPayload:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs)
        if not isinstance(data, dict) or data.keys() != _FIELDS:
            raise ValueError("registration JSON must contain exactly the v1 payload fields")
        if (
            data["kind"] != REGISTRATION_KIND
            or type(data["version"]) is not int
            or data["version"] != REGISTRATION_VERSION
        ):
            raise ValueError("registration kind or version is unsupported")
        specs = data["specs"]
        if not isinstance(specs, list):
            raise ValueError("specs must be a JSON array")
        return cls(
            batch=cast("str", data["batch"]),
            specs=tuple(specs),
            semantics=cast("Mapping[str, str]", data["semantics"]),
            git_commit=cast("str", data["git_commit"]),
            report_at=cast("int", data["report_at"]),
            t_end=cast("int", data["t_end"]),
            n_trials=cast("int", data["n_trials"]),
            journal_head=cast("str | None", data["journal_head"]),
        )

    def canonical_bytes(self) -> bytes:
        document = {
            "kind": self.kind,
            "version": self.version,
            "batch": self.batch,
            "specs": self.specs,
            "semantics": dict(self.semantics),
            "git_commit": self.git_commit,
            "report_at": self.report_at,
            "t_end": self.t_end,
            "n_trials": self.n_trials,
            "journal_head": self.journal_head,
        }
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest()

    def memo(self) -> str:
        return memo_text(self.sha256())
