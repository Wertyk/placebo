"""Verify registration provenance against committed Git artifacts and finalized memos."""

from collections.abc import Iterator, Mapping
from hashlib import sha256
from pathlib import Path

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.read_registry import read_registry
from placebo.application.use_cases.run_strategy import JournalAnchor
from placebo.domain.journal.chain import GENESIS_HASH, TrialEntry, count_trials, verify
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.domain.spec import canonical, errors, model, normalize
from placebo.domain.spec.errors import SpecError
from placebo.interfaces import spec_input, strict_json
from placebo.interfaces.journal_input import InvalidTrialEntryError, decode_trial_entries

_FROZEN_BATCH_SHA256 = "1bc09db8adf7fe97d96697e368d5ef8fea945bd722cf1342a04c425c7615de93"
_CHECKOUT = Path(__file__).resolve().parents[3]
_CANONICALIZER = (errors, model, normalize, canonical, strict_json, spec_input)
_verified_registrations: dict[str, RegistrationRecord] = {}
frozen_manifest = bootstrap.frozen_manifest
require_publishable_path = bootstrap.require_publishable_path


class CommittedJournalMissingError(ValueError):
    """The journal path does not exist in the payload's Git commit."""


def frozen_v1_manifest(revision: str = "HEAD", *, cwd: Path | None = None) -> Mapping[str, str]:
    batch = next(bootstrap.committed_json_blobs(revision, "registry/batch-1.json", cwd=cwd), b"")
    if sha256(batch).hexdigest() != _FROZEN_BATCH_SHA256:
        raise ValueError("the committed batch-1 payload differs from the frozen v1 commitment")
    return RegistrationPayload.from_json(batch).semantics


def _installed_canonicalizer() -> Iterator[bytes]:
    for module in _CANONICALIZER:
        if module.__file__ is None:
            raise ValueError("the installed canonicalizer must include its Python sources")
        yield Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")


def read_trial_journal(raw: bytes) -> tuple[TrialEntry, ...]:
    try:
        document = strict_json.loads(raw)
    except ValueError as error:
        raise ValueError(f"invalid journal JSON at {error}") from None
    try:
        entries = decode_trial_entries(document)
    except InvalidTrialEntryError:
        raise ValueError("journal contains an invalid trial entry") from None
    failed_at = verify(entries)
    if failed_at is not None:
        raise ValueError(f"journal hash chain is invalid at entry {failed_at}")
    return entries


def journal_commitment(entries: tuple[TrialEntry, ...], specs: tuple[str, ...]) -> tuple[int, str]:
    if set(specs).difference(entry.spec_sha256 for entry in entries):
        raise ValueError("journal must include every batch spec digest")
    return count_trials(entries), entries[-1].entry_hash if entries else GENESIS_HASH


def installed_canonicalizer_digest() -> str:
    return bootstrap.canonicalizer_digest(_installed_canonicalizer())


def committed_journal(payload: RegistrationPayload, *, cwd: Path | None = None) -> tuple[TrialEntry, ...]:
    if payload.journal_head is None:
        return ()
    path = f"registry/journals/{payload.journal_head}.json"
    blob = next(bootstrap.committed_json_blobs(payload.git_commit, path, cwd=cwd), None)
    if blob is None:
        raise CommittedJournalMissingError(f"journal {path} is absent at Git commit {payload.git_commit}")
    return read_trial_journal(blob)


def _required_spec_digests(payload: RegistrationPayload, cwd: Path | None) -> set[str]:
    if payload.journal_head is None:
        return set(payload.specs)
    entries = committed_journal(payload, cwd=cwd)
    count, head = journal_commitment(entries, payload.specs)
    if head != payload.journal_head:
        raise ValueError("committed journal head does not match the payload")
    if count != payload.n_trials:
        raise ValueError("committed journal trial count does not match the payload")
    return {entry.spec_sha256 for entry in entries}


def verify_provenance(
    payload: RegistrationPayload,
    manifest: dict[str, str] | None = None,
    *,
    cwd: Path | None = None,
    original_blobs: bool = False,
) -> dict[str, str]:
    commit, committed = frozen_manifest(payload.git_commit, cwd=cwd)
    if commit != payload.git_commit:
        raise ValueError("git_commit must identify a Git commit object")
    if committed != payload.semantics or (manifest is not None and manifest != committed):
        raise ValueError(f"payload semantics manifest does not match Git commit {payload.git_commit}")
    # Compare against trusted installed sources before parsing; a payload can name arbitrary local Git objects.
    if installed_canonicalizer_digest() != committed["canonicalizer_sha256"]:
        raise ValueError(
            f"installed canonicalizer differs from Git commit {payload.git_commit} (canonicalizer_sha256). "
            "Check out code with the frozen v1 semantics."
        )
    if payload.semantics != frozen_v1_manifest(cwd=_CHECKOUT):
        raise ValueError("the payload manifest is not the frozen v1 semantics")

    required = _required_spec_digests(payload, cwd)
    preimages = committed_spec_preimages(payload.git_commit, required, cwd=cwd, original_blobs=original_blobs)
    missing = required - preimages.keys()
    if missing:
        kind = "spec" if payload.journal_head is None else "journal spec"
        raise ValueError(
            f"no committed {kind} preimage at Git commit {payload.git_commit} for {', '.join(sorted(missing))}"
        )
    return {digest: preimages[digest] for digest in payload.specs}


def committed_spec_preimages(
    commit: str, required: set[str], *, cwd: Path | None = None, original_blobs: bool = False
) -> dict[str, str]:
    preimages: dict[str, str] = {}
    for blob in bootstrap.committed_json_blobs(commit, "specs/", recursive=True, cwd=cwd):
        try:
            raw = canonical.canonical_bytes(spec_input.parse_spec_json(blob))
        except SpecError:
            continue
        digest = sha256(raw).hexdigest()
        if digest in required:
            preimages[digest] = blob.decode("utf-8") if original_blobs else raw.decode("ascii")
        if preimages.keys() == required:
            break
    return preimages


def journal_anchor(entry_hash: str) -> JournalAnchor:
    """Match the submitted head to a verified payload committed by a finalized memo."""
    candidates: dict[str, RegistrationPayload] = {}
    cached: dict[str, RegistrationRecord] = {}
    unverified = False
    try:
        for raw in bootstrap.registered_payload_blobs():
            try:
                payload = RegistrationPayload.from_json(raw)
            except ValueError, RecursionError:
                continue
            if payload.journal_head != entry_hash or raw != payload.canonical_bytes():
                continue
            digest = payload.sha256()
            record = _verified_registrations.get(digest)
            if record is None:
                try:
                    verify_provenance(payload, cwd=_CHECKOUT)
                except ValueError, RecursionError:
                    unverified = True
                    continue
            else:
                cached[digest] = record
            candidates[digest] = payload
    except ValueError:
        unverified = True

    verified = cached
    verified_earlier: set[str] = set()
    if len(candidates) > 1 or len(cached) < len(candidates):
        verified, verified_earlier, scan_unverified = _refresh_finalized_candidates(candidates, cached)
        unverified |= scan_unverified
    earliest = min(
        verified,
        key=lambda digest: (verified[digest].slot, verified[digest].signature, candidates[digest].batch),
        default=None,
    )
    if earliest is not None:
        return JournalAnchor(
            f"registered:{candidates[earliest].batch}", "verified_earlier" if earliest in verified_earlier else None
        )
    return JournalAnchor("self_reported", "registration_unverified" if unverified else "not_registered")


def _refresh_finalized_candidates(
    candidates: dict[str, RegistrationPayload], cached: dict[str, RegistrationRecord]
) -> tuple[dict[str, RegistrationRecord], set[str], bool]:
    """Refresh verified commitments and retain earlier proof where the scan is inconclusive."""
    try:
        with bootstrap.solana_registry_chain() as chain:
            registry = read_registry(chain)
    except OnchainReadError:
        return cached, set(cached), True
    if not registry.has_activation_history:
        return cached, set(cached), True

    verified: dict[str, RegistrationRecord] = {}
    rejected: set[str] = set()
    unresolved = {issue.unresolved_hash for issue in registry.issues if issue.unresolved_slot is not None}
    for record in registry.records:
        digest = record.memo_hash
        if record.duplicate_of is not None or digest not in candidates:
            continue
        if record.authority_unverified:
            unresolved.add(digest)
            continue
        try:
            if record != cached.get(digest):
                verify_registration_commitment(record, candidates[digest])
        except ValueError:
            rejected.add(digest)
        else:
            verified[digest] = record

    missing = cached.keys() - verified.keys()
    uncertain = missing - rejected
    retained = uncertain if None in unresolved else uncertain.intersection(unresolved)
    for digest in missing - retained:
        _verified_registrations.pop(digest, None)
    _verified_registrations.update(verified)
    unverified = bool(rejected) or None in unresolved or not candidates.keys().isdisjoint(unresolved)
    return verified | {digest: cached[digest] for digest in retained}, retained, unverified
