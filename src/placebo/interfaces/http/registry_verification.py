"""Produce the same verification steps for published and self-custodied payloads."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from logging import getLogger
from pathlib import Path
from threading import Lock
from time import time
from typing import TypedDict

from placebo import bootstrap
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.domain.spec.canonical import canonical_bytes
from placebo.domain.spec.errors import SpecError
from placebo.domain.spec.model import StrategySpec
from placebo.interfaces.http.registry_input import CHECKOUT, VerifyRequest, spec_preimages, validated_journal
from placebo.interfaces.http.schemas import EvaluatorCode, ForwardPublication, RegistryStepStatus
from placebo.interfaces.published_forward import matches_registration, parse_forward
from placebo.interfaces.published_registry import batch_filename
from placebo.interfaces.registry_provenance import (
    CommittedJournalMissingError,
    committed_journal,
    committed_spec_preimages,
    frozen_v1_manifest,
    installed_canonicalizer_digest,
    journal_commitment,
)
from placebo.interfaces.spec_input import parse_spec_json

_SPEC_LABEL = "Canonical spec preimages committed in Git"
_JOURNAL_LABEL = "Trial journal committed in Git"
_FORWARD_LABEL = "Forward evaluation"
_logger = getLogger(__name__)


class Step(TypedDict):
    id: str
    label: str
    status: RegistryStepStatus
    detail: str


@dataclass(frozen=True, slots=True)
class Verification:
    steps: list[Step]
    spec_preimages: dict[str, str]
    s15_verified: bool = False
    forward: ForwardPublication | None = None
    evaluator_code: EvaluatorCode | None = None


@dataclass(frozen=True, slots=True)
class PayloadProvenance:
    semantics: Step
    canonicalizer: Step
    specs: Step
    journal: Step
    preimages: dict[str, str]
    committed_specs: dict[str, StrategySpec]


@dataclass(frozen=True, slots=True)
class CommittedPreimages:
    preimages: dict[str, str]
    specs: Step
    journal: Step
    missing_specs: int | None
    journal_missing: bool


_PUBLISHED_CACHE_SIZE = 128
_published_lock = Lock()
_published: OrderedDict[tuple[str, str], PayloadProvenance] = OrderedDict()


def _step(id_: str, label: str, status: RegistryStepStatus, detail: str) -> Step:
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


def _committed_preimages(
    payload: RegistrationPayload,
    *,
    git_unknown: bool = False,
    canonicalizer_matches: bool = True,
    submitted_journal_specs: set[str] | None = None,
) -> CommittedPreimages:
    specs = _step("spec_preimages", _SPEC_LABEL, "unknown", "Canonicalizer or committed specs are unavailable.")
    journal = _step("journal", _JOURNAL_LABEL, "pass", "The payload has no journal.")
    journal_hashes: set[str] = set()
    journal_missing = False
    if payload.journal_head is not None:
        if git_unknown:
            journal = _step("journal", _JOURNAL_LABEL, "unknown", "The named Git commit is unavailable.")
        else:
            try:
                entries = committed_journal(payload, cwd=CHECKOUT)
                matches = journal_commitment(entries, payload.specs) == (payload.n_trials, payload.journal_head)
            except bootstrap.GitCommitUnavailableError:
                journal = _step("journal", _JOURNAL_LABEL, "unknown", "The named Git commit is unavailable.")
            except (OSError, ValueError) as error:
                journal_missing = isinstance(error, CommittedJournalMissingError)
                journal = _step(
                    "journal", _JOURNAL_LABEL, "fail", "The journal is missing or invalid at the named Git commit."
                )
            else:
                journal_hashes = {entry.spec_sha256 for entry in entries}
                journal = _check(
                    "journal",
                    _JOURNAL_LABEL,
                    matches,
                    "Committed journal head and distinct trial count match.",
                    "The committed journal differs from the payload commitment.",
                )
    if git_unknown or not canonicalizer_matches:
        return CommittedPreimages({}, specs, journal, None, journal_missing)

    wanted = set(payload.specs)
    required = wanted | (journal_hashes if submitted_journal_specs is None else submitted_journal_specs)
    try:
        available = committed_spec_preimages(payload.git_commit, required, cwd=CHECKOUT, original_blobs=True)
    except OSError, ValueError:
        return CommittedPreimages({}, specs, journal, None, journal_missing)
    missing_specs = len(required - available.keys())
    specs = _check(
        "spec_preimages",
        _SPEC_LABEL,
        missing_specs == 0,
        "All required canonical spec hashes match committed Git files.",
        "A required canonical spec preimage is missing at the named Git commit.",
    )
    if specs["status"] == "pass" and journal["status"] != "pass":
        specs = _step(
            "spec_preimages", _SPEC_LABEL, "unknown", "The committed journal is needed to check all trial specs."
        )
    selected = {digest: raw for digest, raw in available.items() if digest in wanted}
    return CommittedPreimages(selected, specs, journal, missing_specs, journal_missing)


def registration_readiness(payload: RegistrationPayload, journal_specs: set[str]) -> dict[str, bool | int]:
    """Check a prepared payload from a build whose frozen semantics have already been validated."""
    committed = _committed_preimages(payload, submitted_journal_specs=journal_specs)
    journal_status = committed.journal["status"]
    if committed.missing_specs is None or journal_status == "unknown":
        raise ValueError("Committed registration provenance is unavailable.")
    return {
        "s15_ready": committed.specs["status"] == journal_status == "pass",
        "missing_spec_preimages": committed.missing_specs,
        "journal_missing": committed.journal_missing,
        "journal_invalid": journal_status == "fail" and not committed.journal_missing,
    }


def _revealed_preimages(payload: RegistrationPayload, reveal: VerifyRequest) -> tuple[dict[str, str], list[Step]]:
    try:
        preimages = spec_preimages(reveal.specs)
    except SpecError, ValueError:
        preimages = {}
    journal_matches = reveal.journal is None and payload.journal_head is None
    if reveal.journal is not None:
        try:
            journal = validated_journal(reveal.journal)
            journal_matches = journal_commitment(journal.entries, payload.specs) == (
                payload.n_trials,
                payload.journal_head,
            )
        except SpecError, ValueError:
            journal_matches = False
    return preimages, [
        _check(
            "revealed_specs",
            "Revealed specs match the payload",
            preimages.keys() == set(payload.specs),
            "Self-reported canonical spec hashes match the payload.",
            "Self-reported spec preimages are missing or differ from the payload.",
        ),
        _check(
            "revealed_journal",
            "Revealed journal matches the commitment",
            journal_matches,
            "Self-reported journal matches the payload commitment.",
            "Self-reported journal is missing, invalid, or differs from the commitment.",
        ),
    ]


def _payload_provenance(payload: RegistrationPayload) -> PayloadProvenance:
    semantics = _semantics_step(payload)
    canonicalizer = _canonicalizer_step(payload)
    committed = _committed_preimages(
        payload,
        git_unknown=semantics["status"] == "unknown",
        canonicalizer_matches=canonicalizer["status"] == "pass",
    )
    committed_specs = {digest: parse_spec_json(raw.encode("utf-8")) for digest, raw in committed.preimages.items()}
    preimages = {digest: canonical_bytes(spec).decode("ascii") for digest, spec in committed_specs.items()}
    return PayloadProvenance(semantics, canonicalizer, committed.specs, committed.journal, preimages, committed_specs)


def _published_provenance(payload: RegistrationPayload) -> PayloadProvenance:
    key = (payload.sha256(), payload.git_commit)
    with _published_lock:
        cached = _published.get(key)
        if cached is not None:
            _published.move_to_end(key)
            return cached
        result = _payload_provenance(payload)
        if all(
            step["status"] == "pass" for step in (result.semantics, result.canonicalizer, result.specs, result.journal)
        ):
            _published[key] = result
            if len(_published) > _PUBLISHED_CACHE_SIZE:
                _published.popitem(last=False)
        return result


def require_published_provenance(payload: RegistrationPayload) -> None:
    result = _published_provenance(payload)
    for step in (result.semantics, result.canonicalizer, result.specs, result.journal):
        if step["status"] != "pass":
            raise ValueError(step["detail"])


def verify_registration_steps(  # noqa: PLR0913
    payload: RegistrationPayload | None,
    records: tuple[RegistrationRecord, ...],
    *,
    reveal: VerifyRequest | None = None,
    index_incomplete: bool = False,
    forward_dir: Path | None = None,
    clock: Callable[[], float] = time,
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
                _step("spec_preimages", _SPEC_LABEL, "unknown", "The payload is unavailable."),
                _step("journal", _JOURNAL_LABEL, "unknown", "The payload is unavailable."),
                _step("semantics", "Frozen semantics at the Git commit", "unknown", "The payload is unavailable."),
                _step("canonicalizer", "Canonicalizer source digest", "unknown", "The payload is unavailable."),
                before,
                _step(
                    "forward",
                    _FORWARD_LABEL,
                    "unknown",
                    "No forward result has been published. The cohort cutoff is unavailable.",
                ),
            ],
            {},
        )

    payload_hash = (
        _check(
            "payload_hash",
            hash_label,
            payload.sha256() == (authority or records[0]).memo_hash,
            "Canonical payload hashes to the on-chain memo digest.",
            "Canonical payload differs from the memo hash.",
        )
        if records
        else _step("payload_hash", hash_label, "unknown", "There is no matching on-chain memo to compare.")
    )
    provenance = _published_provenance(payload)
    if authority is not None:
        try:
            verify_registration_commitment(authority, payload)
        except ValueError:
            before = _step(
                "before_t_end", timing_label, "fail", "Registration does not prove a forward observation window."
            )
        else:
            before = _step("before_t_end", timing_label, "pass", "The block time precedes the cohort cutoff.")
    cutoff = _utc(payload.t_end)
    forward = _step(
        "forward", _FORWARD_LABEL, "unknown", f"No forward result has been published. Cohort cutoff: {cutoff}."
    )
    steps = [
        onchain,
        payload_hash,
        provenance.specs,
        provenance.journal,
        provenance.semantics,
        provenance.canonicalizer,
        before,
    ]
    verified = all(step["status"] == "pass" for step in steps)
    preimages = provenance.preimages
    if reveal is not None:
        preimages, revealed = _revealed_preimages(payload, reveal)
        steps.extend(revealed)
    publication = None
    evaluator = None
    if verified and authority is not None and forward_dir is not None:
        published_step, publication, evaluator = _published_forward(
            forward_dir, payload, authority, provenance.committed_specs, now=clock()
        )
        if published_step is not None:
            forward = published_step
    return Verification([*steps, forward], preimages, verified, publication, evaluator)


def _utc(timestamp: int) -> str:
    try:
        return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except OSError, OverflowError, ValueError:
        return f"Unix time {timestamp} (UTC)"


def _published_forward(
    directory: Path,
    payload: RegistrationPayload,
    authority: RegistrationRecord,
    committed_specs: dict[str, StrategySpec],
    *,
    now: float,
) -> tuple[Step | None, ForwardPublication | None, EvaluatorCode | None]:
    try:
        path = directory / batch_filename(payload.batch)
        publication = parse_forward(path.read_bytes())
        if not matches_registration(publication, payload, authority, committed_specs, now=now):
            raise ValueError("forward result does not match the registration")
    except FileNotFoundError:
        return None, None, None
    except OSError, ValueError, OverflowError, RecursionError:
        _logger.warning("Invalid or mismatching forward publication for registry memo %s", authority.memo_hash)
        return (
            _step("forward", _FORWARD_LABEL, "fail", "Published forward result does not match this registration"),
            None,
            None,
        )
    provenance = publication.provenance
    builder = publication.cohort.builder
    if builder.source_sha256 != provenance.source_sha256:
        detail = "Cohort builder source digest does not match the evaluator."
        return _step("forward", _FORWARD_LABEL, "fail", detail), None, None
    commits = [("Evaluator", provenance.git_sha)]
    if builder.git_sha != provenance.git_sha:
        commits.append(("Cohort builder", builder.git_sha))
    evaluator: EvaluatorCode = "verified"
    for role, commit in commits:
        try:
            actual = bootstrap.committed_source_digest(commit, cwd=CHECKOUT)
        except bootstrap.GitCommitUnavailableError:
            evaluator = "self_reported"
            continue
        except OSError, ValueError:
            detail = f"{role} source digest could not be verified."
            return _step("forward", _FORWARD_LABEL, "fail", detail), None, None
        if actual != provenance.source_sha256:
            detail = f"{role} source digest does not match the published digest."
            return _step("forward", _FORWARD_LABEL, "fail", detail), None, None
    if publication.status == "provisional":
        detail = (
            f"Provisional forward result as of {_utc(publication.as_of)}; "
            f"the verdict is fixed at {_utc(publication.report_at)}"
        )
    else:
        detail = f"Final forward result (cutoff {_utc(publication.cutoff_unix)})"
    return _step("forward", _FORWARD_LABEL, "pass", detail), publication, evaluator
