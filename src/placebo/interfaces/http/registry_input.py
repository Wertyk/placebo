"""Input parsing and build requirements for wallet registration."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, ConfigDict, JsonValue

from placebo import bootstrap
from placebo.application.use_cases.run_strategy import JournalInput, validate_journal
from placebo.domain.spec.canonical import canonical_bytes
from placebo.interfaces.http.schemas import WalletRegistrationStatus, compact_json
from placebo.interfaces.journal_input import parse_journal_json
from placebo.interfaces.registry_provenance import frozen_v1_manifest, installed_canonicalizer_digest
from placebo.interfaces.spec_input import parse_spec_json

CHECKOUT = Path(__file__).resolve().parents[4]
HEX_DIGEST = re.compile(r"[a-f0-9]{64}")
LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
MIN_REPORT_DELAY = 3600
MAX_REPORT_DELAY = 366 * 86400
_STATUS_TTL_SECONDS = 30


class PayloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    payer: str
    label: str
    report_at: int
    specs: list[dict[str, JsonValue]]
    journal: dict[str, JsonValue]


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    payload: dict[str, JsonValue]
    specs: list[dict[str, JsonValue]]
    journal: dict[str, JsonValue] | None


@dataclass(frozen=True, slots=True)
class RegistrationBuild:
    commit: str
    manifest: dict[str, str]


def registration_build() -> RegistrationBuild:
    try:
        enabled = bootstrap.wallet_registration_enabled()
    except ValueError:
        raise ValueError("Wallet registration has an invalid server setting.") from None
    if not enabled:
        raise ValueError("Wallet registration is disabled on this server.")
    try:
        build = bootstrap.read_build_info(refresh_status=True)
        commit, manifest = bootstrap.frozen_manifest("HEAD", cwd=CHECKOUT)
        if (
            build.dirty
            or build.git_sha != commit
            or frozen_v1_manifest(commit, cwd=CHECKOUT) != manifest
            or installed_canonicalizer_digest() != manifest["canonicalizer_sha256"]
        ):
            raise ValueError
    except OSError, KeyError, ValueError:
        raise ValueError("Wallet registration requires a clean checkout with frozen v1 semantics.") from None
    return RegistrationBuild(commit, manifest)


def _registration_availability() -> WalletRegistrationStatus:
    try:
        build = registration_build()
    except ValueError as error:
        return WalletRegistrationStatus(reason=str(error))
    return WalletRegistrationStatus(enabled=True, git_commit=build.commit)


def registration_status_cache(clock: Callable[[], float]) -> Callable[[], WalletRegistrationStatus]:
    lock = Lock()
    cached = WalletRegistrationStatus()
    expires_at = float("-inf")

    def get() -> WalletRegistrationStatus:
        nonlocal cached, expires_at
        with lock:
            if clock() >= expires_at:
                cached = _registration_availability()
                expires_at = clock() + _STATUS_TTL_SECONDS
            return cached

    return get


def spec_preimages(specs: list[dict[str, JsonValue]]) -> dict[str, str]:
    preimages = {}
    for spec in specs:
        raw = canonical_bytes(parse_spec_json(compact_json(spec)))
        preimages[sha256(raw).hexdigest()] = raw.decode("ascii")
    return preimages


def validated_journal(document: dict[str, JsonValue]) -> JournalInput:
    if document.keys() != {"entries", "specs"}:
        raise ValueError("Journal must contain entries and spec preimages.")
    journal = parse_journal_json(compact_json(document))
    validate_journal(journal)
    if {entry.spec_sha256 for entry in journal.entries} - journal.specs.keys():
        raise ValueError("Journal must include a spec preimage for every trial.")
    return journal
