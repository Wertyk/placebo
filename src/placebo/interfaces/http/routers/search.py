"""Publish the checked-in market-derived Batch 2 search."""

import json
from itertools import product
from pathlib import Path
from typing import Annotated, Literal, Self

from fastapi import APIRouter, Depends, HTTPException
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from placebo.domain.cohort.model import BAR_SECONDS
from placebo.domain.journal.chain import TrialStatus
from placebo.domain.journal.search_selection import BATCH_2_SELECTION_RULE, select_batch_2_winner
from placebo.domain.semantics.version import PLACEBO_B
from placebo.interfaces.http.rate_limit import rate_limit
from placebo.interfaces.http.schemas import (
    Envelope,
    Provenance,
    RecordedSemantics,
    ReportModel,
    Sha256,
    Verdict,
    attribution,
    unique_report_fields,
)
from placebo.interfaces.http.verdict import conclusive_verdict

CHECKOUT_SEARCH = Path(__file__).resolve().parents[5] / "registry" / "search" / "batch-2.json"
_MAX_SEARCH_BYTES = 256 * 1024
type Probability = Annotated[float, Field(ge=0, le=1)]
type UnixTime = Annotated[int | float, Field(ge=0)]


class SearchWindow(ReportModel):
    migration_start_unix: UnixTime
    migration_end_unix: UnixTime
    cutoff_unix: UnixTime

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if not (self.migration_start_unix < self.migration_end_unix <= self.cutoff_unix):
            raise ValueError("The migration window must end by the cohort cutoff.")
        if self.cutoff_unix % BAR_SECONDS:
            raise ValueError("The cohort cutoff must align to a five-minute bar.")
        return self


class SearchFamily(ReportModel):
    name: Literal["spike", "dip", "momentum"]
    example: str
    feature: Literal["vol_ratio", "dd", "vol"]
    thresholds: Annotated[list[int], Field(min_length=3, max_length=3)]


class SearchGrid(ReportModel):
    families: Annotated[list[SearchFamily], Field(min_length=3, max_length=3)]
    tp_sl_bp: Annotated[
        list[Annotated[list[PositiveInt], Field(min_length=2, max_length=2)]], Field(min_length=3, max_length=3)
    ]
    max_hold_bars: Annotated[list[PositiveInt], Field(min_length=2, max_length=2)]


class SearchVariant(ReportModel):
    name: str
    spec_sha256: Sha256
    status: TrialStatus
    placebo_status: str | None
    collisions: NonNegativeInt
    collision_rate: Probability | None
    uncensored_attempts: NonNegativeInt
    naive_mean_net_return: float | None
    realistic_mean_net_return: float | None
    t_obs: float | None
    p_value: Probability | None
    adjusted_p_value: Probability | None
    verdict_status: Literal[
        "inconclusive", "edge_survives_placebo", "beats_placebo_unprofitable", "indistinguishable_from_luck"
    ]


class SearchBatch(ReportModel):
    cohort_fingerprint: Sha256
    cohort_window: SearchWindow
    diagnostic: bool
    dirty: bool
    git_sha: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
    grid: SearchGrid
    journal_head: Sha256
    label: Literal["real"]
    n_trials: PositiveInt
    replicates: PositiveInt
    selected: SearchVariant | None
    selection_rule: str
    semantics: RecordedSemantics
    variants: list[SearchVariant]

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if self.dirty or self.diagnostic or self.replicates != PLACEBO_B:
            raise ValueError("A published search must be a clean, non-diagnostic run with the full placebo sample.")
        expected = {
            f"b2-{family.name}-v{str(threshold).replace('-', 'm')}-tp{tp}-sl{sl}-h{hold}"
            for family in self.grid.families
            for threshold, (tp, sl), hold in product(family.thresholds, self.grid.tp_sl_bp, self.grid.max_hold_bars)
        }
        total = sum(len(family.thresholds) for family in self.grid.families)
        total *= len(self.grid.tp_sl_bp) * len(self.grid.max_hold_bars)
        if (
            total != len(expected)
            or total != self.n_trials
            or total != len(self.variants)
            or expected != {row.name for row in self.variants}
            or total != len({row.spec_sha256 for row in self.variants})
        ):
            raise ValueError("Variants must match the search grid and trial count.")
        winner = select_batch_2_winner(
            self.variants, lambda row: (row.status, row.uncensored_attempts, row.t_obs, row.spec_sha256)
        )
        if self.selection_rule != BATCH_2_SELECTION_RULE or self.selected != winner:
            raise ValueError("The selection must match the fixed Batch 2 rule.")
        return self


class SearchResponse(SearchBatch, Envelope):
    selected_verdict: Verdict | None


def search_router(path: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/search/batch-2", dependencies=[Depends(rate_limit("read"))])
    def batch_2() -> SearchResponse:
        try:
            with path.open("rb") as stream:
                raw = stream.read(_MAX_SEARCH_BYTES + 1)
        except FileNotFoundError:
            raise HTTPException(404, "Batch 2 search unavailable.") from None
        if len(raw) > _MAX_SEARCH_BYTES:
            raise HTTPException(500, "Internal server error.")

        try:
            batch = SearchBatch.model_validate(json.loads(raw, object_pairs_hook=unique_report_fields))
        except ValueError, OverflowError, RecursionError:
            raise HTTPException(500, "Internal server error.") from None
        provenance = Provenance(
            semantics_version=batch.semantics.semantics_version, git_sha=batch.git_sha, dirty=batch.dirty
        )
        selected_verdict = None
        if batch.selected is not None:
            status = batch.selected.verdict_status
            if status == "inconclusive":
                reason = "The published search recorded insufficient evidence for a verdict."
                selected_verdict = Verdict(status=status, text=f"Inconclusive. {reason}", reason=reason)
            else:
                selected_verdict = conclusive_verdict(status)
        return SearchResponse.model_validate(
            {
                **batch.model_dump(),
                "provenance": provenance,
                "attribution": attribution(batch.label),
                "selected_verdict": selected_verdict,
            }
        )

    return router
