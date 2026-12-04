"""Produce the same verification steps for published and self-custodied payloads."""

from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from typing import Literal, TypedDict

from placebo import bootstrap
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.domain.spec.errors import SpecError
from placebo.interfaces.http.registry_input import CHECKOUT, VerifyRequest, spec_preimages, validated_journal
from placebo.interfaces.registry_provenance import (
    committed_journal,
    committed_spec_preimages,
    frozen_v1_manifest,
    installed_canonicalizer_digest,
    journal_commitment,
)

type StepStatus = Literal["pass", "fail", "unknown"]


class Step(TypedDict):
    id: str
    label: str
    status: StepStatus
    detail: str


@dataclass(frozen=True, slots=True)
class Verification:
    steps: list[Step]
    spec_preimages: dict[str, str]


@dataclass(frozen=True, slots=True)
class PayloadProvenance:
    semantics: Step
    canonicalizer: Step
    specs: Step
    journal: Step
    preimages: dict[str, str]


_PUBLISHED_CACHE_SIZE = 128
_published_lock = Lock()
_published: OrderedDict[tuple[str, str], PayloadProvenance] = OrderedDict()


def _step(id_: str, label: str, status: StepStatus, detail: str) -> Step:
    return {"id": id_, "label": label, "status": status, "detail": detail}


def _check(id_: str, label: str, valid: bool, success: str, failure: str) -> Step:
    return _step(id_, label, "pass" if valid else "fail", success if valid else failure)


def _semantics_step(payload: RegistrationPayload) -> Step:
    label = "Frozen semantics at the Git commit"
    try:
        commit, manifest = bootstrap.frozen_manifest(payload.git_commit, cwd=CHECKOUT)
        frozen = frozen_v1_manifest(cwd=CHECKOUT)
    except bootstrap.GitCommitUnavailableError:
        return _step("semantics", label, "unknown", "Git commit is unavailable on this server.")
    except OSError, ValueError:
        return _step("semantics", label, "fail", "Frozen artifacts could not be verified at the Git commit.")
    if payload.semantics != frozen or manifest != frozen:
        return _step("semantics", label, "fail", "The payload manifest is not the frozen v1 semantics.")
    return _check(
        "semantics",
        label,
        commit == payload.git_commit,
        "Manifest matches the committed artifacts.",
        "The named Git object is not the committed revision.",
    )


def _canonicalizer_step(payload: RegistrationPayload) -> Step:
    label = "Canonicalizer source digest"
    try:
        matches = installed_canonicalizer_digest() == payload.semantics["canonicalizer_sha256"]
    except OSError, ValueError:
        return _step("canonicalizer", label, "unknown", "Installed canonicalizer source is unavailable.")
    return _check(
        "canonicalizer",
        label,
        matches,
        "Installed canonicalizer matches the payload.",
        "Installed canonicalizer differs from the payload.",
    )


def _preimages(
    payload: RegistrationPayload,
    reveal: VerifyRequest | None,
    *,
    git_unknown: bool,
    canonicalizer_matches: bool,
) -> tuple[dict[str, str], Step, Step]:
    specs_label = "Canonical strategy preimages"
    journal_label = "Trial journal commitment"
    spec_step = _step("spec_preimages", specs_label, "unknown", "Canonicalizer or committed specs are unavailable.")
    journal_step = (
        _step("journal", journal_label, "pass", "no journal")
        if payload.journal_head is None
        else _step("journal", journal_label, "unknown", "Journal preimages are unavailable.")
    )
    if not canonicalizer_matches or (reveal is None and git_unknown):
        return {}, spec_step, journal_step

    wanted = set(payload.specs)
    entries = ()
    journal_specs = None
    if payload.journal_head is not None:
        try:
            if reveal is None:
                entries = committed_journal(payload, cwd=CHECKOUT)
            elif reveal.journal is not None:
                journal = validated_journal(reveal.journal)
                entries, journal_specs = journal.entries, journal.specs.keys()
            if journal_commitment(entries, payload.specs) != (payload.n_trials, payload.journal_head):
                raise ValueError
        except OSError, SpecError, ValueError:
            journal_step = _step(
                "journal", journal_label, "fail", "Journal is missing, invalid, or differs from the commitment."
            )
        else:
            journal_step = _step("journal", journal_label, "pass", "Journal head and distinct trial count match.")

    journal_hashes = {entry.spec_sha256 for entry in entries}
    try:
        if reveal is None:
            available = committed_spec_preimages(payload.git_commit, wanted | journal_hashes, cwd=CHECKOUT)
            preimages = {digest: raw for digest, raw in available.items() if digest in wanted}
            journal_specs = available.keys()
        else:
            preimages = spec_preimages(reveal.specs)
    except OSError, SpecError, ValueError:
        preimages = {}
    if (
        journal_step["status"] == "pass"
        and journal_hashes
        and (journal_specs is None or journal_hashes - journal_specs)
    ):
        journal_step = _step("journal", journal_label, "fail", "A trial is missing its canonical spec preimage.")
    spec_step = _check(
        "spec_preimages",
        specs_label,
        preimages.keys() == wanted,
        "Canonical spec hashes match the payload.",
        "Spec preimages are missing or differ from the payload.",
    )
    return preimages, spec_step, journal_step


def _payload_provenance(payload: RegistrationPayload, reveal: VerifyRequest | None) -> PayloadProvenance:
    semantics = _semantics_step(payload)
    canonicalizer = _canonicalizer_step(payload)
    preimages, specs, journal = _preimages(
        payload,
        reveal,
        git_unknown=semantics["status"] == "unknown",
        canonicalizer_matches=canonicalizer["status"] == "pass",
    )
    return PayloadProvenance(semantics, canonicalizer, specs, journal, preimages)


def _published_provenance(payload: RegistrationPayload) -> PayloadProvenance:
    key = (payload.sha256(), payload.git_commit)
    with _published_lock:
        if key not in _published:
            _published[key] = _payload_provenance(payload, None)
            if len(_published) > _PUBLISHED_CACHE_SIZE:
                _published.popitem(last=False)
        _published.move_to_end(key)
        return _published[key]


def require_published_provenance(payload: RegistrationPayload) -> None:
    result = _published_provenance(payload)
    for step in (result.semantics, result.canonicalizer, result.specs, result.journal):
        if step["status"] != "pass":
            raise ValueError(step["detail"])


def verify_registration_steps(
    payload: RegistrationPayload | None,
    records: tuple[RegistrationRecord, ...],
    *,
    reveal: VerifyRequest | None = None,
    index_incomplete: bool = False,
) -> Verification:
    authority = next(
        (record for record in records if record.duplicate_of is None and not record.authority_unverified), None
    )
    chain_label = "Authoritative finalized memo"
    if authority is not None:
        onchain = _step(
            "onchain_memo", chain_label, "pass", "The authoritative finalized transaction carries this memo hash."
        )
    elif records or index_incomplete:
        onchain = _step(
            "onchain_memo",
            chain_label,
            "unknown",
            "The finalized index could not establish authority for this memo hash.",
        )
    else:
        onchain = _step("onchain_memo", chain_label, "fail", "No finalized registration carries this memo hash.")

    hash_label = "Canonical payload SHA-256"
    timing_label = "Registered before the cohort cutoff"
    before = _step("before_t_end", timing_label, "unknown", "An authoritative block time and the payload are required.")
    if payload is None:
        return Verification(
            [
                onchain,
                _step("payload_hash", hash_label, "unknown", "The payload has not been published or revealed."),
                _step("spec_preimages", "Canonical strategy preimages", "unknown", "The payload is unavailable."),
                _step("journal", "Trial journal commitment", "unknown", "The payload is unavailable."),
                _step("semantics", "Frozen semantics at the Git commit", "unknown", "The payload is unavailable."),
                _step("canonicalizer", "Canonicalizer source digest", "unknown", "The payload is unavailable."),
                before,
                _step("forward", "Forward evaluation", "unknown", "The cohort cutoff is unavailable."),
            ],
            {},
        )

    payload_hash = (
        _check(
            "payload_hash",
            hash_label,
            payload.sha256() == records[0].memo_hash,
            "Canonical payload hashes to the on-chain memo digest.",
            "Canonical payload differs from the memo hash.",
        )
        if records
        else _step("payload_hash", hash_label, "unknown", "There is no matching on-chain memo to compare.")
    )
    provenance = _published_provenance(payload) if reveal is None else _payload_provenance(payload, reveal)
    if authority is not None:
        try:
            verify_registration_commitment(authority, payload)
        except ValueError:
            before = _step(
                "before_t_end", timing_label, "fail", "Registration does not prove a forward observation window."
            )
        else:
            before = _step("before_t_end", timing_label, "pass", "The block time precedes the cohort cutoff.")
    try:
        cutoff = datetime.fromtimestamp(payload.t_end, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except OSError, OverflowError, ValueError:
        cutoff = f"Unix time {payload.t_end} (UTC)"
    forward = _step("forward", "Forward evaluation", "unknown", f"Forward evaluation is available after {cutoff}")
    return Verification(
        [
            onchain,
            payload_hash,
            provenance.specs,
            provenance.journal,
            provenance.semantics,
            provenance.canonicalizer,
            before,
            forward,
        ],
        provenance.preimages,
    )
