"""Same-origin strategy and evidence API."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import JsonValue, TypeAdapter, ValidationError

from placebo import bootstrap
from placebo.application.use_cases.record_demo import normalized_spec_document
from placebo.application.use_cases.run_strategy import JournalInput, RunInputError, RunResult, validate_journal
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.canonical import canonical_bytes, spec_sha256
from placebo.domain.spec.errors import SpecError
from placebo.interfaces.http.envelope import api_provenance, build_provenance
from placebo.interfaces.http.limits import MAX_DEMO_BYTES, MAX_RUN_BYTES, MAX_TRADES_PAGE_SIZE, Limits, evaluate_in_slot
from placebo.interfaces.http.rate_limit import rate_limit
from placebo.interfaces.http.registry_input import registration_status_cache
from placebo.interfaces.http.request_body import read_body, read_json
from placebo.interfaces.http.run_store import RunStore
from placebo.interfaces.http.schemas import (
    CohortSummaryResponse,
    ExamplesResponse,
    JournalResponse,
    NormalizedResponse,
    RecordedMetadata,
    RecordedPayload,
    RecordedResponse,
    RunRequest,
    RunResponse,
    SchemaResponse,
    SpecExample,
    StatusResponse,
    TradesLink,
    TradesResponse,
    attribution,
    build_ledger,
    compact_json,
    finite_report,
    journal_document,
    run_journal,
    run_metadata,
    run_report,
    unique_report_fields,
)
from placebo.interfaces.http.verdict import verdict
from placebo.interfaces.journal_input import MAX_JOURNAL_BYTES, parse_journal_json
from placebo.interfaces.registry_provenance import journal_anchor
from placebo.interfaces.spec_input import MAX_SPEC_BYTES, parse_spec_json

_ROOT = Path(__file__).resolve().parents[5]
_READ_LIMIT = [Depends(rate_limit("read"))]
_NORMALIZE_LIMIT = [Depends(rate_limit("normalize"))]
_OBJECT = TypeAdapter(dict[str, JsonValue])
_COHORT_EXPIRED = "The cohort expired during the run; run again on the new cohort."


def _submitted_preimages(journal: object) -> dict[str, JsonValue]:
    return journal.get("specs", {}) if isinstance(journal, dict) else {}


def _parse_journal(raw: bytes) -> JournalInput:
    try:
        return parse_journal_json(raw)
    except SpecError:
        raise
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


def _verdict_for_run(result: RunResult) -> dict[str, object]:
    placebo = result.placebo
    return verdict(
        n_attempts=placebo.n_attempts,
        degenerate_null=placebo.degenerate_null,
        status=placebo.status,
        adjusted_significance_unattainable=placebo.adjusted_significance_unattainable,
        adjusted_p_value=placebo.adjusted_p_value,
        t_obs=placebo.t_obs,
    ).model_dump()


def _evaluate(data: RunRequest, cohort_dir: Path, clock: Callable[[], float], store: RunStore) -> RunResponse:
    spec = parse_spec_json(compact_json(data.spec))
    journal = _parse_journal(compact_json(data.journal)) if data.journal is not None else None
    reference = data.reference
    if isinstance(reference, str) and not any(
        item.fingerprint == reference for item in bootstrap.read_cohort_summaries(cohort_dir, clock=clock)
    ):
        raise HTTPException(404, "Unknown cohort fingerprint.")
    try:
        result = bootstrap.run_evidence(
            spec,
            reference,
            journal=journal,
            record_run=True,
            resolve_journal_anchor=journal_anchor,
            cohort_dir=cohort_dir,
            clock=clock,
        )
    except bootstrap.CohortUnavailableError:
        raise HTTPException(404, "Unknown cohort fingerprint.") from None
    except RunInputError as error:
        raise HTTPException(422, str(error)) from None

    journal_out = run_journal(result, _submitted_preimages(data.journal))
    if len(compact_json(journal_out.model_dump(mode="json"))) > MAX_JOURNAL_BYTES:
        raise HTTPException(422, f"recording the current run would exceed {MAX_JOURNAL_BYTES} journal bytes")
    metadata = run_metadata(result)
    ledger = build_ledger(result, metadata)
    response = RunResponse.model_validate(
        {
            **finite_report(run_report(result)),
            "provenance": metadata,
            "attribution": attribution(metadata.label),
            "label": metadata.label,
            "spec_name": result.spec_name,
            "spec_sha256": metadata.spec_sha256,
            "verdict": _verdict_for_run(result),
            "journal_out": journal_out,
            "trades": TradesLink(count=len(ledger.rows), url=f"/api/run/{metadata.run_id}/trades"),
        }
    )
    expires_at = result.provenance.expires_at if metadata.label == "real" else None
    if not store.put(metadata.run_id, ledger, cohort_expires_at=expires_at):
        raise HTTPException(409, _COHORT_EXPIRED)
    return response


def _read_recording(path: Path) -> RecordedResponse:
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_DEMO_BYTES + 1)
    except FileNotFoundError:
        raise HTTPException(404, "Recorded demo unavailable.") from None
    if len(raw) > MAX_DEMO_BYTES:
        raise HTTPException(422, "Invalid recorded demo.")
    try:
        saved = RecordedPayload.model_validate(json.loads(raw, object_pairs_hook=unique_report_fields))
    except ValueError, OverflowError, RecursionError:
        raise HTTPException(422, "Invalid recorded demo.") from None

    provenance = saved.provenance
    placebo = saved.placebo
    return RecordedResponse.model_validate(
        {
            **dict(saved),
            "label": provenance.label,
            "provenance": RecordedMetadata(
                **dict(provenance), semantics_version=provenance.semantics.semantics_version
            ),
            "attribution": attribution(provenance.label),
            "verdict": verdict(
                n_attempts=placebo.n_attempts,
                degenerate_null=placebo.degenerate_null,
                status=placebo.status,
                adjusted_significance_unattainable=placebo.adjusted_significance_unattainable,
                adjusted_p_value=placebo.adjusted_p_value,
                t_obs=placebo.t_obs,
            ),
        }
    )


def lab_router(
    cohort_dir: Path, demo_path: Path, clock: Callable[[], float], limits: Limits, store: RunStore
) -> APIRouter:
    router = APIRouter()
    registration_availability = registration_status_cache(clock)

    @router.get("/status", dependencies=_READ_LIMIT)
    def status(request: Request) -> StatusResponse:
        try:
            build = request.app.state.build_info()
        except OSError, ValueError:
            build = None
        registration_reason = bootstrap.wallet_registration_disabled_reason()
        cohorts = bootstrap.read_cohort_summaries(cohort_dir, clock=clock)
        return StatusResponse(
            provenance=build_provenance(build) if build is not None else api_provenance(request),
            attribution=attribution("real" if any(item.label == "real" for item in cohorts) else "synthetic"),
            source_sha256=build.source_sha256 if build is not None else None,
            semantics=build.semantics if build is not None else None,
            PLACEBO_B=PLACEBO_B,
            limits=limits.describe(),
            wallet_registration=False if registration_reason else registration_availability(),
            wallet_registration_reason=registration_reason,
            cohort_refresh=bootstrap.read_cohort_refresh_state(),
            cohorts=[CohortSummaryResponse.model_validate(item) for item in cohorts],
        )

    @router.get("/spec/schema", dependencies=_READ_LIMIT)
    def schema(request: Request) -> SchemaResponse:
        document = _OBJECT.validate_json((_ROOT / "schemas" / "spec-v1.schema.json").read_bytes())
        return SchemaResponse(schema_document=document, provenance=api_provenance(request))

    @router.get("/spec/examples", dependencies=_READ_LIMIT)
    def examples(request: Request) -> ExamplesResponse:
        items = []
        for path in sorted((_ROOT / "specs" / "examples").glob("*.json")):
            raw = path.read_bytes()
            parsed = parse_spec_json(raw)
            items.append(SpecExample(file=path.name, name=parsed.name or path.stem, spec=json.loads(raw)))
        return ExamplesResponse(provenance=api_provenance(request), examples=items)

    @router.post("/spec/normalize", dependencies=_NORMALIZE_LIMIT)
    async def normalize(request: Request) -> NormalizedResponse:
        raw = await read_body(request, limit=MAX_SPEC_BYTES, too_large="Spec request exceeds 64 KiB.")
        spec = parse_spec_json(raw)
        build = await run_in_threadpool(request.app.state.build_info)
        return NormalizedResponse(
            provenance=build_provenance(build),
            spec=_OBJECT.validate_python(normalized_spec_document(spec)),
            canonical_bytes=canonical_bytes(spec).decode("ascii"),
            spec_sha256=spec_sha256(spec),
            spec_name=spec.name,
            semantics=build.semantics,
        )

    @router.post("/journal/validate", dependencies=_NORMALIZE_LIMIT)
    async def import_journal(request: Request) -> JournalResponse:
        raw = await read_body(request, limit=MAX_JOURNAL_BYTES, too_large="Journal request exceeds 256 KiB.")

        def validate() -> JournalResponse:
            journal = _parse_journal(raw)
            try:
                validate_journal(journal)
            except RunInputError as error:
                raise HTTPException(422, str(error)) from None
            specs = {digest: normalized_spec_document(spec) for digest, spec in journal.specs.items()}
            journal_out = journal_document(journal.entries, specs)
            if len(compact_json(journal_out.model_dump(mode="json"))) > MAX_JOURNAL_BYTES:
                raise HTTPException(422, f"normalized journal exceeds {MAX_JOURNAL_BYTES} bytes")
            return JournalResponse(provenance=api_provenance(request), journal_out=journal_out)

        return await run_in_threadpool(validate)

    @router.post("/run", dependencies=[Depends(rate_limit("run"))])
    async def run(request: Request) -> RunResponse:
        document = await read_json(request, limit=MAX_RUN_BYTES, too_large="Run request exceeds 384 KiB.")
        try:
            data = RunRequest.model_validate(document)
        except ValidationError:
            raise HTTPException(
                422, "Expected a spec, exactly one cohort fingerprint or synthetic seed, and an optional journal."
            ) from None
        response = await evaluate_in_slot(partial(_evaluate, data, cohort_dir, clock, store), limits.run_wait_seconds)
        expires_at = response.provenance.expires_at
        if response.label == "real" and expires_at is not None and clock() >= expires_at:
            raise HTTPException(409, _COHORT_EXPIRED)
        return response

    @router.get("/run/{run_id}/trades", dependencies=_READ_LIMIT)
    def trades(
        run_id: str,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_TRADES_PAGE_SIZE)] = 50,
    ) -> TradesResponse:
        ledger = store.get(run_id)
        if ledger is None:
            raise HTTPException(404, "run expired, run it again")
        return TradesResponse(
            provenance=ledger.provenance,
            attribution=attribution(ledger.provenance.label),
            offset=offset,
            limit=limit,
            total=len(ledger.rows),
            rows=ledger.rows[offset : offset + limit],
        )

    @router.get("/demo/recorded", dependencies=_READ_LIMIT)
    def recorded() -> RecordedResponse:
        return _read_recording(demo_path)

    return router
