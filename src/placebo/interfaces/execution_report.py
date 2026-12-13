"""Price-safe execution check publication format shared by the CLI and HTTP."""

import json
from dataclasses import asdict
from functools import lru_cache
from math import ceil
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, NonNegativeInt, model_validator

from placebo import bootstrap
from placebo.application.use_cases.check_execution import (
    METHOD,
    POOL_METADATA_BATCH_SIZE,
    TRADE_ENDPOINT,
    ExecutionCheck,
)
from placebo.application.use_cases.run_strategy import BuildInfo, RunProvenance, SemanticsManifest, compute_run_id
from placebo.domain.cohort.model import BAR_SECONDS
from placebo.domain.engine.execution_check import SampleStatus, summarize_errors
from placebo.interfaces.http.schemas import ReportModel, Sha256, unique_report_fields

_CHECKOUT = Path(__file__).resolve().parents[3]
REPORT_PATH = _CHECKOUT / "registry" / "checks" / "execution.json"
MAX_REPORT_BYTES = 4 * 1024**2
_KIND = "placebo_execution_check"
_VERSION = 3


class ExecutionProvenance(ReportModel):
    run_id: Sha256
    spec_sha256: Sha256
    cohort_fingerprint: Sha256
    evaluation_fingerprint: Sha256
    git_sha: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
    dirty: bool
    source_sha256: Sha256
    coingecko_endpoint: str
    coingecko_http_attempts: NonNegativeInt
    rpc_http_attempts: NonNegativeInt
    computed_at: NonNegativeInt

    @model_validator(mode="after")
    def check_origin(self) -> Self:
        if self.dirty or self.coingecko_endpoint != TRADE_ENDPOINT:
            raise ValueError("execution check must use the CoinGecko tape on a clean checkout")
        return self


class Row(ReportModel):
    pool_id: Annotated[str, Field(pattern=r"^[1-9A-HJ-NP-Za-km-z]{32,44}$")]
    fill_bar_time: NonNegativeInt
    status: SampleStatus
    gross_price_error_bp: FiniteFloat | None
    curve_price_error_bp: FiniteFloat | None

    @model_validator(mode="after")
    def check_fill(self) -> Self:
        if self.fill_bar_time % BAR_SECONDS:
            raise ValueError("fill bar time must align to the five-minute grid")
        values = (self.gross_price_error_bp, self.curve_price_error_bp)
        if self.status == "verified":
            if any(value is None for value in values):
                raise ValueError("verified rows require gross and curve errors")
        elif any(value is not None for value in values):
            raise ValueError("excluded rows cannot contain errors")
        return self


class Statistics(ReportModel):
    median_abs_bp: FiniteFloat
    p90_abs_bp: FiniteFloat
    bias_bp: FiniteFloat


class Summary(ReportModel):
    status: Literal["verified", "not_verified"]
    message: str | None
    n_sampled: NonNegativeInt
    n_verified: NonNegativeInt
    n_slippage_rejected: NonNegativeInt
    n_no_tape: NonNegativeInt
    n_ambiguous: NonNegativeInt
    n_incomplete: NonNegativeInt
    n_unreadable: NonNegativeInt
    n_undecodable: NonNegativeInt
    n_token_mismatch: NonNegativeInt
    n_rpc_budget_exhausted: NonNegativeInt
    coverage: FiniteFloat
    denominator: str
    gross_price_error_bp: Statistics | None
    curve_price_error_bp: Statistics | None


class TapeSolMatchCounts(ReportModel):
    gross: NonNegativeInt
    curve: NonNegativeInt
    curve_plus_lp_fee: NonNegativeInt
    none: NonNegativeInt


class ExecutionReport(ReportModel):
    kind: Literal["placebo_execution_check"]
    version: Annotated[int, Field(ge=_VERSION, le=_VERSION)]
    method: str
    seed: int
    provenance: ExecutionProvenance
    tape_sol_matches: TapeSolMatchCounts
    rows: list[Row]
    summary: Summary

    @model_validator(mode="after")
    def check_summary(self) -> Self:
        if self.method != METHOD:
            raise ValueError("unexpected execution check method")
        if len({row.pool_id for row in self.rows}) != len(self.rows):
            raise ValueError("execution check rows must be unique by pool")
        errors = self._row_errors()
        statuses = [row.status for row in self.rows]
        if self.summary.model_dump() != asdict(summarize_errors(statuses, errors, self.summary.n_slippage_rejected)):
            raise ValueError("execution check summary does not match the sampled rows")
        # A missing pool mint can produce an incomplete row without a tape read.
        metadata_calls = ceil(len(self.rows) / POOL_METADATA_BATCH_SIZE)
        tape_reads = len(self.rows) - statuses.count("incomplete")
        if self.provenance.coingecko_http_attempts < metadata_calls + tape_reads:
            raise ValueError("execution check rows require CoinGecko attempts")
        reads = sum(statuses.count(status) for status in ("verified", "unreadable", "undecodable", "token_mismatch"))
        if self.provenance.rpc_http_attempts < reads:
            raise ValueError("execution check rows require RPC attempts")
        tape = self.tape_sol_matches
        matching = self.summary.n_verified - tape.none
        counts = (tape.gross, tape.curve, tape.curve_plus_lp_fee)
        if not max(counts) <= matching <= sum(counts):
            raise ValueError("invalid tape SOL match counts")
        return self

    def _row_errors(self) -> list[tuple[float, float]]:
        result = []
        for row in self.rows:
            gross, curve = row.gross_price_error_bp, row.curve_price_error_bp
            if row.status == "verified" and gross is not None and curve is not None:
                result.append((gross, curve))
        return result


def execution_document(identity: RunProvenance, check: ExecutionCheck, computed_at: int) -> dict[str, object]:
    document = ExecutionReport.model_validate(
        {
            "kind": _KIND,
            "version": _VERSION,
            "method": METHOD,
            "seed": check.seed,
            "provenance": {
                "run_id": identity.run_id,
                "spec_sha256": identity.spec_sha256,
                "cohort_fingerprint": identity.cohort_fingerprint,
                "evaluation_fingerprint": identity.evaluation_fingerprint,
                "git_sha": identity.git_sha,
                "dirty": identity.dirty,
                "source_sha256": identity.source_sha256,
                "coingecko_endpoint": TRADE_ENDPOINT,
                "coingecko_http_attempts": check.coingecko_http_attempts,
                "rpc_http_attempts": check.rpc_http_attempts,
                "computed_at": computed_at,
            },
            "tape_sol_matches": asdict(check.tape_sol_matches),
            "rows": [asdict(row) for row in check.rows],
            "summary": asdict(check.summary),
        }
    )
    return document.model_dump(mode="json")


def write_execution_report(path: Path, document: dict[str, object]) -> None:
    bootstrap.write_evidence_json(path, document, canonical=True, max_bytes=MAX_REPORT_BYTES)


def read_execution_report(path: Path) -> ExecutionReport:
    with path.open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("execution check report exceeds 4 MiB")
    report = ExecutionReport.model_validate(json.loads(raw, object_pairs_hook=unique_report_fields))
    provenance = report.provenance
    build = _committed_build(provenance.git_sha)
    if build.source_sha256 != provenance.source_sha256:
        raise ValueError("execution check source digest does not match its commit")
    if provenance.run_id != compute_run_id(
        build, provenance.spec_sha256, provenance.cohort_fingerprint, provenance.evaluation_fingerprint
    ):
        raise ValueError("execution check run ID does not match its provenance")
    return report


@lru_cache(maxsize=128)
def _committed_build(revision: str) -> BuildInfo:
    commit, manifest = bootstrap.frozen_manifest(revision, cwd=_CHECKOUT)
    return BuildInfo(
        SemanticsManifest(**manifest), commit, False, bootstrap.committed_source_digest(commit, cwd=_CHECKOUT)
    )
