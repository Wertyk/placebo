"""Price-safe execution check publication format shared by the CLI and HTTP."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, NonNegativeInt, model_validator

from placebo import bootstrap
from placebo.application.use_cases.check_execution import DEFAULT_CALIBRATE, METHOD, TRADE_ENDPOINT, ExecutionCheck
from placebo.application.use_cases.run_strategy import RunProvenance
from placebo.domain.cohort.model import BAR_SECONDS
from placebo.domain.engine.execution_check import SampleStatus, TapeConvention, summarize_errors
from placebo.interfaces.http.schemas import ReportModel, Sha256, unique_report_fields

REPORT_PATH = Path(__file__).resolve().parents[3] / "registry" / "checks" / "execution.json"
MAX_REPORT_BYTES = 4 * 1024**2
_KIND = "placebo_execution_check"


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
    tape_size_sol: Annotated[FiniteFloat, Field(gt=0)] | None
    bar_open_vs_first_in_bar_buy_error_bp: FiniteFloat | None
    one_sol_bar_open_vs_first_in_bar_buy_error_bp: FiniteFloat | None

    @model_validator(mode="after")
    def check_fill(self) -> Self:
        if self.fill_bar_time % BAR_SECONDS:
            raise ValueError("fill bar time must align to the five-minute grid")
        values = (
            self.tape_size_sol,
            self.bar_open_vs_first_in_bar_buy_error_bp,
            self.one_sol_bar_open_vs_first_in_bar_buy_error_bp,
        )
        if self.status == "verified":
            size = self.tape_size_sol
            if any(value is None for value in values) or size is None or size != float(format(size, ".3g")):
                raise ValueError("verified rows require both errors and a size rounded to three significant digits")
        elif any(value is not None for value in values):
            raise ValueError("excluded rows cannot contain prices or errors")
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
    n_ambiguous: NonNegativeInt
    n_incomplete: NonNegativeInt
    coverage: FiniteFloat
    denominator: str
    bar_open_vs_first_in_bar_buy_error_bp: Statistics | None
    one_sol_bar_open_vs_first_in_bar_buy_error_bp: Statistics | None


class CalibrationReport(ReportModel):
    convention: TapeConvention | None
    n_matched: NonNegativeInt
    n_read: Annotated[int, Field(ge=0, le=DEFAULT_CALIBRATE)]


class ExecutionReport(ReportModel):
    kind: Literal["placebo_execution_check"]
    version: Annotated[int, Field(ge=2, le=2)]
    method: str
    seed: int
    provenance: ExecutionProvenance
    calibration: CalibrationReport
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
        count = statuses.count("verified") + statuses.count("unverified")
        calibration = self.calibration
        if not 0 <= calibration.n_matched <= calibration.n_read <= count or bool(calibration.n_read) != bool(count):
            raise ValueError("invalid calibration counts")
        if calibration.convention is None:
            if errors or calibration.n_read == calibration.n_matched == 1:
                raise ValueError("unreconciled calibration cannot verify rows")
        elif not errors or count != len(errors) or calibration.n_matched != calibration.n_read:
            raise ValueError("verified rows require one reconciled tape convention")
        return self

    def _row_errors(self) -> list[tuple[float, float]]:
        result = []
        for row in self.rows:
            error, naive = row.bar_open_vs_first_in_bar_buy_error_bp, row.one_sol_bar_open_vs_first_in_bar_buy_error_bp
            if error is not None and naive is not None:
                result.append((error, naive))
        return result


def execution_document(identity: RunProvenance, check: ExecutionCheck, computed_at: int) -> dict[str, object]:
    document = ExecutionReport.model_validate(
        {
            "kind": _KIND,
            "version": 2,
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
                "computed_at": computed_at,
            },
            "calibration": asdict(check.calibration),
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
    return ExecutionReport.model_validate(json.loads(raw, object_pairs_hook=unique_report_fields))
