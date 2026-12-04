"""Browser wallet preparation, cached registry reads and bundle reveals."""

from base64 import b64encode
from collections.abc import Callable
from hashlib import sha256

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.prepare_registration import PreparedRegistration
from placebo.application.use_cases.read_registry import RegistrationAlreadyFinalizedError, RegistryIssue, RegistryRead
from placebo.domain.registry.payload import REGISTRY_ACTIVATION_SLOT, RegistrationPayload, report_cutoff
from placebo.domain.registry.record import RegistrationRecord
from placebo.domain.spec.errors import SpecError
from placebo.interfaces.http.limits import MAX_REGISTRATION_SPECS, MAX_REGISTRY_PAYLOAD_BYTES
from placebo.interfaces.http.rate_limit import rate_limit
from placebo.interfaces.http.registry_cache import REGISTRY_RETRY_SECONDS, RegistryCache, RegistrySnapshot
from placebo.interfaces.http.registry_input import (
    CHECKOUT,
    HEX_DIGEST,
    LABEL,
    MAX_REPORT_DELAY,
    MIN_REPORT_DELAY,
    PayloadRequest,
    VerifyRequest,
    registration_build,
    spec_preimages,
    validated_journal,
)
from placebo.interfaces.http.registry_verification import (
    evaluator_code,
    registration_readiness,
    require_published_provenance,
    verify_registration_steps,
)
from placebo.interfaces.http.request_body import read_json
from placebo.interfaces.http.routers.registry import registry_envelope
from placebo.interfaces.http.schemas import MARKET_ATTRIBUTION, RegistryDetailResponse, compact_json
from placebo.interfaces.published_registry import load_published_payloads, verify_record
from placebo.interfaces.registry_provenance import journal_commitment

router = APIRouter()
_PAYLOADS = CHECKOUT / "registry"
_FORWARD = _PAYLOADS / "forward"
_READ_LIMIT = [Depends(rate_limit("registry_read"))]


async def _document[Model: BaseModel](request: Request, model: type[Model], message: str) -> Model:
    try:
        raw = await read_json(
            request, limit=MAX_REGISTRY_PAYLOAD_BYTES, too_large="Registration request exceeds the byte limit."
        )
        return model.model_validate(raw)
    except ValueError:
        raise HTTPException(422, message) from None


def _prepare(
    data: PayloadRequest,
    cache: RegistryCache,
    clock: Callable[[], float],
    request: Request,
) -> dict[str, object]:
    try:
        build = registration_build()
    except ValueError as error:
        raise HTTPException(503, str(error)) from None

    if not LABEL.fullmatch(data.label) or data.label.startswith(("batch-", "demo")):
        raise HTTPException(
            422,
            "Use 1 to 48 lowercase letters, digits or hyphens, starting with a letter or digit. "
            "The batch- and demo prefixes are reserved.",
        )
    now = clock()
    if not now + MIN_REPORT_DELAY <= data.report_at <= now + MAX_REPORT_DELAY:
        raise HTTPException(422, "Report time must be between 1 hour and 366 days from now (UTC Unix seconds).")
    if not 1 <= len(data.specs) <= MAX_REGISTRATION_SPECS:
        raise HTTPException(422, f"Select between 1 and {MAX_REGISTRATION_SPECS} strategy specs.")
    try:
        preimages = spec_preimages(data.specs)
    except SpecError, ValueError:
        raise HTTPException(422, "Each selected spec must be a valid strategy JSON object.") from None
    try:
        bootstrap.registration_payer(data.payer)
    except ValueError:
        raise HTTPException(422, "Invalid Solana fee payer.") from None

    specs = tuple(sorted(preimages))
    try:
        journal = validated_journal(data.journal)
        count, head = journal_commitment(journal.entries, specs)
    except SpecError:
        raise HTTPException(422, "Journal contains an invalid strategy spec preimage.") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None

    payload = RegistrationPayload(
        data.label,
        specs,
        build.manifest,
        build.commit,
        data.report_at,
        report_cutoff(data.report_at),
        count,
        head,
    )
    try:
        readiness = registration_readiness(payload, {entry.spec_sha256 for entry in journal.entries})
    except ValueError as error:
        raise HTTPException(503, str(error)) from None
    prepared = _prepare_transaction(payload, data.payer, cache, clock)
    return {
        "canonical_payload": prepared.canonical_payload.decode("ascii"),
        "payload_sha256": prepared.payload_sha256,
        "memo": prepared.memo,
        "registry": prepared.registry_address,
        "transaction_base64": b64encode(prepared.unsigned_transaction).decode("ascii"),
        "last_valid_block_height": prepared.last_valid_block_height,
        "spec_preimages": preimages,
        "journal": data.journal,
        **readiness,
        **registry_envelope(request, preparing=True),
    }


def _prepare_transaction(
    payload: RegistrationPayload, payer: str, cache: RegistryCache, clock: Callable[[], float]
) -> PreparedRegistration:
    digest = payload.sha256()
    try:
        snapshot = cache.get()
        if _matching_records(snapshot.index, digest) or cache.has_unindexed_finality(digest):
            raise RegistrationAlreadyFinalizedError
        complete = snapshot.complete(digest)
        if not complete and (snapshot.waited_for_scan or snapshot.refreshing):
            raise _incomplete_index()
        return bootstrap.prepare_wallet_registration(
            payload,
            payer,
            checked_through=snapshot.index.newest_signature if complete else None,
            clock=clock,
        )
    except RegistrationAlreadyFinalizedError:
        raise HTTPException(409, "Payload already has a finalized registration.") from None
    except OnchainReadError:
        raise _incomplete_index() from None
    except ValueError:
        raise HTTPException(422, "The fee payer or forward observation window is invalid.") from None


@router.post("/registry/payload", dependencies=[Depends(rate_limit("registry_payload"))])
async def registry_payload(request: Request) -> dict[str, object]:
    data = await _document(
        request, PayloadRequest, "Expected a fee payer, label, integer report time, specs and a journal."
    )
    return await run_in_threadpool(_prepare, data, request.app.state.registry_cache, request.app.state.clock, request)


def _incomplete_index() -> HTTPException:
    return HTTPException(
        503, "The registry index is incomplete; retry shortly.", headers={"Retry-After": str(REGISTRY_RETRY_SECONDS)}
    )


def _matching_records(index: RegistryRead, digest: str) -> tuple[RegistrationRecord, ...]:
    return tuple(
        sorted(
            (row for row in index.records if row.memo_hash == digest),
            key=lambda row: (row.duplicate_of is not None, row.slot, row.signature),
        )
    )


def _record(
    record: RegistrationRecord,
    published: dict[str, RegistrationPayload],
    *,
    has_activation_history: bool,
) -> dict[str, object]:
    payload = published.get(record.memo_hash)
    publication = None
    if payload is not None:
        result = verify_record(
            record,
            published,
            has_activation_history=has_activation_history,
            check_provenance=require_published_provenance,
        )
        reason = result.get("reason")
        if result["verification"] == "provenance-unverified":
            reason = "The published payload or its Git provenance could not be verified."
        publication = {"batch": payload.batch, "verification": result["verification"], "reason": reason}
    return {
        "signature": record.signature,
        "slot": record.slot,
        "block_time": record.block_time,
        "payer": record.payer,
        "memo_hash": record.memo_hash,
        "duplicate_of": record.duplicate_of,
        "authority_unverified": record.authority_unverified,
        "published": publication,
    }


def _issue(issue: RegistryIssue) -> dict[str, object]:
    reason = "Finalized transaction did not meet the registry rules."
    if issue.failed:
        reason = "Finalized transaction failed."
    elif issue.unresolved_slot is not None:
        reason = "Finalized transaction evidence is incomplete or contradictory."
    return {
        "signature": issue.signature,
        "reason": reason,
        "failed": issue.failed,
        "unresolved_slot": issue.unresolved_slot,
        "unresolved_hash": issue.unresolved_hash,
    }


def _batch_2(
    published: dict[str, RegistrationPayload], cache: RegistryCache, snapshot: RegistrySnapshot
) -> dict[str, object] | None:
    try:
        digest = sha256((_PAYLOADS / "batch-2.json").read_bytes()).hexdigest()
    except OSError:
        return None
    payload = published.get(digest)
    if payload is None or payload.batch != "batch-2":
        return None
    complete = not snapshot.refreshing and snapshot.complete(digest) and not cache.has_unindexed_finality(digest)
    return {
        "payload_sha256": digest,
        "report_at": payload.report_at,
        "journal_head": payload.journal_head,
        "n_trials": payload.n_trials,
        "specs": payload.specs,
        "index_complete": complete,
    }


@router.get("/registry", dependencies=_READ_LIMIT)
def registry_index(request: Request) -> dict[str, object]:
    cache: RegistryCache = request.app.state.registry_cache
    snapshot = cache.get()
    index = snapshot.index
    published, _ = load_published_payloads(_PAYLOADS)
    return {
        "records": [
            _record(row, published, has_activation_history=index.has_activation_history) for row in index.records
        ],
        "activation_slot": REGISTRY_ACTIVATION_SLOT,
        "first_available_block": index.first_available_block,
        "scanned": index.scanned,
        "failed": index.failed,
        "unparseable": index.unparseable,
        "issues": [_issue(issue) for issue in index.issues],
        "fetched_at": snapshot.fetched_at,
        "stale": snapshot.stale,
        "refreshing": snapshot.refreshing,
        "batch_2": _batch_2(published, cache, snapshot),
        **registry_envelope(request),
    }


@router.get("/registry/{memo_hash}", dependencies=_READ_LIMIT, response_model=RegistryDetailResponse)
def registry_detail(request: Request, memo_hash: str) -> dict[str, object]:
    if not HEX_DIGEST.fullmatch(memo_hash):
        raise HTTPException(422, "Expected a 64-character lowercase hexadecimal memo hash.")
    cache: RegistryCache = request.app.state.registry_cache
    snapshot = cache.get()
    index = snapshot.index
    matching = _matching_records(index, memo_hash)
    if not matching:
        if snapshot.refreshing or not snapshot.complete(memo_hash) or cache.has_unindexed_finality(memo_hash):
            raise _incomplete_index()
        raise HTTPException(404, "No finalized registration found for this memo hash in the available index.")
    published, _ = load_published_payloads(_PAYLOADS)
    payload = published.get(memo_hash)
    verified = verify_registration_steps(payload, matching, forward_dir=_FORWARD, clock=request.app.state.clock)
    envelope = registry_envelope(request)
    if verified.forward is not None:
        envelope["attribution"] = [item.model_dump() for item in MARKET_ATTRIBUTION]
    return {
        "payload_sha256": memo_hash,
        "payload": payload.canonical_bytes().decode("ascii") if payload is not None else None,
        "spec_preimages": verified.spec_preimages,
        "records": [_record(row, published, has_activation_history=index.has_activation_history) for row in matching],
        "steps": verified.steps,
        "s15_verified": verified.s15_verified,
        "stale": snapshot.stale,
        "refreshing": snapshot.refreshing,
        "forward": verified.forward,
        "evaluator_code": evaluator_code(verified.forward),
        **envelope,
    }


def _verify(request: Request, data: VerifyRequest) -> dict[str, object]:
    if len(data.specs) > MAX_REGISTRATION_SPECS:
        raise HTTPException(422, f"Provide at most {MAX_REGISTRATION_SPECS} strategy specs.")
    try:
        payload = RegistrationPayload.from_json(compact_json(data.payload))
    except ValueError:
        raise HTTPException(422, "Invalid v1 registration payload.") from None
    if len(payload.specs) > MAX_REGISTRATION_SPECS:
        raise HTTPException(422, f"Payload must commit to at most {MAX_REGISTRATION_SPECS} strategy specs.")
    digest = payload.sha256()
    cache: RegistryCache = request.app.state.registry_cache
    snapshot = cache.get()
    index = snapshot.index
    matching = _matching_records(index, digest)
    verified = verify_registration_steps(
        payload,
        matching,
        reveal=data,
        index_incomplete=snapshot.refreshing or not snapshot.complete(digest) or cache.has_unindexed_finality(digest),
    )
    published, _ = load_published_payloads(_PAYLOADS)
    return {
        "payload_sha256": digest,
        "payload": payload.canonical_bytes().decode("ascii"),
        "spec_preimages": verified.spec_preimages,
        "records": [_record(row, published, has_activation_history=index.has_activation_history) for row in matching],
        "steps": verified.steps,
        "s15_verified": verified.s15_verified,
        "stale": snapshot.stale,
        "refreshing": snapshot.refreshing,
        **registry_envelope(request),
    }


@router.post("/registry/verify", dependencies=[Depends(rate_limit("registry_verify"))])
async def registry_verify(request: Request) -> dict[str, object]:
    data = await _document(request, VerifyRequest, "Expected a payload, an array of specs and a journal or null.")
    return await run_in_threadpool(_verify, request, data)
