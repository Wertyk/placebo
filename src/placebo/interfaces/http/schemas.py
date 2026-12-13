"""Public HTTP models and adapters for the application result."""

import json
from collections.abc import Mapping
from dataclasses import asdict, fields
from datetime import UTC, datetime, timedelta
from math import isfinite
from typing import Annotated, Literal, Self
from urllib.parse import quote

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PlainSerializer,
    field_serializer,
    field_validator,
    model_validator,
)

from placebo.application.use_cases.build_cohort import COINGECKO_POOL_LOOKUP_ENDPOINT
from placebo.application.use_cases.forward_evaluate import MAX_FORWARD_FALLBACK_STRATA, ForwardRowStatus
from placebo.application.use_cases.record_demo import ladder_step_details, normalized_spec_document
from placebo.application.use_cases.refresh_cohort import RefreshState
from placebo.application.use_cases.run_strategy import (
    CalendarGrid,
    JournalAnchorReason,
    RunCounts,
    RunResult,
    SemanticsManifest,
)
from placebo.domain.cohort.model import (
    BAR_SECONDS,
    COINGECKO_COHORT_MAX_AGE_SECONDS,
    CandleProvider,
    exceeds_unindexed_limit,
)
from placebo.domain.engine.ladder import BreakEvenStatus, StepLabel
from placebo.domain.journal.chain import JournalHead, TrialEntry
from placebo.domain.semantics.reference_v1 import Trade
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.stats.pbo import PBOStatus
from placebo.domain.stats.placebo import StratumDisclosure
from placebo.domain.stats.sharpe import SharpeStatus
from placebo.domain.stats.verdict import ConclusiveStatus
from placebo.domain.wallet.audit import valid_wallet_address
from placebo.interfaces.run_output import _modeled_trade
from placebo.interfaces.schemas.spec import ExecutionSchema, NonnegativeInt, PositiveInt, StrategySpecSchema

type Label = Literal["real", "synthetic"]


class FingerprintCohort(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fingerprint: Annotated[str, Field(pattern=r"^[a-fA-F0-9]{64}$")]


class SyntheticCohort(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    synthetic_seed: Annotated[int, Field(ge=0, lt=2**32)]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    spec: dict[str, JsonValue]
    cohort: FingerprintCohort | SyntheticCohort
    journal: dict[str, JsonValue] | list[JsonValue] | None = None

    @property
    def reference(self) -> str | int:
        return (
            self.cohort.fingerprint.lower()
            if isinstance(self.cohort, FingerprintCohort)
            else self.cohort.synthetic_seed
        )


class Attribution(BaseModel):
    text: str
    url: str


MARKET_ATTRIBUTION = (
    Attribution(text="Powered by CoinGecko API", url="https://www.coingecko.com/en/api"),
    Attribution(text="On-chain data provided by GeckoTerminal", url="https://www.geckoterminal.com"),
)


def attribution(label: Label) -> tuple[Attribution, ...]:
    return MARKET_ATTRIBUTION if label == "real" else ()


class Provenance(BaseModel):
    computed_by: Literal["Placebo"] = "Placebo"
    semantics_version: str
    git_sha: str | None
    dirty: bool | None


class RunMetadata(Provenance):
    label: Label
    run_id: str
    spec_sha256: str
    cohort_fingerprint: str
    semantics: SemanticsManifest
    source_sha256: str
    coingecko_endpoints: tuple[str, ...]
    coingecko_dispatched_endpoints: tuple[str, ...]
    coingecko_calls: int
    coingecko_endpoints_complete: bool
    fetched_at: int | float | None
    expires_at: int | float | None
    submitted_journal_head: JournalHead | None
    journal_head: JournalHead | None
    journal_spec_hashes: tuple[str, ...]
    evaluation_fingerprint: str
    journal_anchor: str
    journal_anchor_reason: str | None
    diagnostic: bool
    status: str


class LedgerMetadata(Provenance):
    run_id: str
    label: Label
    cohort_fingerprint: str


class Envelope[P: Provenance = Provenance](BaseModel):
    provenance: P
    attribution: tuple[Attribution, ...] = ()


class ErrorResponse(Envelope):
    detail: str | dict[str, str]


class NormalizedResponse(Envelope):
    spec: dict[str, JsonValue]
    canonical_bytes: str
    spec_sha256: str
    spec_name: str | None
    semantics: SemanticsManifest


class SchemaResponse(Envelope):
    schema_document: dict[str, JsonValue] = Field(serialization_alias="schema")


class SpecExample(BaseModel):
    file: str
    name: str
    spec: dict[str, JsonValue]


class ExamplesResponse(Envelope):
    examples: list[SpecExample]


class CohortSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    fingerprint: str
    label: Label
    window_start: int
    window_end: int
    acquired_at: int | float | None
    expires_at: int | float | None
    pools_with_candles: int
    survivors: int
    dead: int | None
    no_trade_pools: int


class RateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    per_minute: int
    burst: int


class LimitsResponse(BaseModel):
    rates: dict[str, RateResponse]
    run_slots: int
    run_wait_seconds: float
    max_spec_bytes: int
    max_run_bytes: int
    max_journal_bytes: int
    max_journal_entries: int
    max_recomputed_trials: int
    max_calendar_bars: int
    max_demo_bytes: int
    max_registry_bytes: int
    max_registry_payload_bytes: int
    max_registry_verify_bytes: int
    max_registration_specs: int
    registry_ttl_seconds: int
    registry_stale_seconds: int
    max_trades_page_size: int
    run_store_capacity: int
    run_store_ttl_seconds: float


class WalletRegistrationStatus(BaseModel):
    enabled: bool = False
    git_commit: str | None = None
    reason: str | None = None


class StatusResponse(Envelope):
    source_sha256: str | None
    semantics: SemanticsManifest | None
    wallet_registration: WalletRegistrationStatus | Literal[False]
    wallet_registration_reason: str | None = None
    cohort_refresh: RefreshState | None = None
    PLACEBO_B: int
    limits: LimitsResponse
    cohorts: list[CohortSummaryResponse]
    coingecko_calls: Literal[0] = 0
    note: str = "The HTTP API calls CoinGecko only for wallet audits."


class Verdict(BaseModel):
    status: Literal[
        "inconclusive", "edge_survives_placebo", "beats_placebo_unprofitable", "indistinguishable_from_luck"
    ]
    reason: str | None = None
    text: str


def unique_report_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate report field")
    return result


class ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


FORWARD_PUBLICATION_VERSION = 2

type ForwardDigest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type ForwardTime = Annotated[int, Field(ge=0, le=253402300799)]
type ForwardProbability = Annotated[float, Field(ge=0, le=1)]


class ForwardManifest(ReportModel):
    semantics_version: str
    semantics_sha256: ForwardDigest
    reference_sha256: ForwardDigest
    version_sha256: ForwardDigest
    spec_schema_sha256: ForwardDigest
    canonicalizer_sha256: ForwardDigest


class ForwardBuilderResponse(ReportModel):
    git_sha: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
    dirty: bool
    source_sha256: ForwardDigest


class ForwardBuild(ForwardBuilderResponse):
    semantics: ForwardManifest


class ForwardRegistrationResponse(ReportModel):
    signature: Annotated[str, Field(min_length=1)]
    slot: NonnegativeInt
    block_time: ForwardTime


class ForwardCohortResponse(ReportModel):
    fingerprint: ForwardDigest
    evaluation_fingerprint: ForwardDigest
    t0_unix: ForwardTime
    migration_start_unix: ForwardTime
    migration_end_unix: ForwardTime
    pools_with_candles: NonnegativeInt
    no_trade_pools: NonnegativeInt
    coingecko_endpoints: list[str]
    candle_provider: CandleProvider
    withdraw_authorities: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    uncovered_authorities: list[str]
    builder: ForwardBuilderResponse
    coingecko_unindexed_pool_ids: list[str]
    coingecko_unindexed_pool_count: NonnegativeInt

    @model_validator(mode="after")
    def check_unindexed_census(self) -> Self:
        ids = self.coingecko_unindexed_pool_ids
        excluded = self.coingecko_unindexed_pool_count
        if any(not valid_wallet_address(pool_id) for pool_id in ids):
            raise ValueError("Each CoinGecko unindexed pool ID must be a canonical Solana public key")
        if ids != sorted(set(ids)) or excluded != len(ids):
            raise ValueError("Inconsistent CoinGecko unindexed census")
        if not excluded and COINGECKO_POOL_LOOKUP_ENDPOINT in self.coingecko_endpoints:
            raise ValueError("Pool lookup provenance requires a CoinGecko exclusion")
        if exceeds_unindexed_limit(excluded, self.pools_with_candles + self.no_trade_pools + excluded):
            raise ValueError("too_many_unindexed")
        return self


class ForwardCountsResponse(ReportModel):
    decisions: NonnegativeInt
    attempts: NonnegativeInt
    filled: NonnegativeInt
    unfilled: NonnegativeInt
    slippage_rejected: NonnegativeInt
    written_off: NonnegativeInt
    censored: NonnegativeInt


class ForwardVerdictResponse(ReportModel):
    status: Literal["inconclusive"] | ConclusiveStatus
    reason: str | None
    text: str


class ForwardFallbackStratumResponse(ReportModel):
    launch_bucket: NonnegativeInt
    age: NonnegativeInt
    population_size: PositiveInt
    tercile_sizes: Annotated[list[NonnegativeInt], Field(min_length=3, max_length=3)]
    attempts: PositiveInt


class ForwardSpecResponse(ReportModel):
    spec_sha256: ForwardDigest
    name: str | None = None
    status: ForwardRowStatus
    reason: str | None
    counts: ForwardCountsResponse | None
    t_obs: float | None
    realistic_mean_net_return: float | None
    p_value: ForwardProbability | None
    adjusted_p_value: ForwardProbability | None
    sidak_fraction_of_notional: Annotated[float, Field(ge=0)] | None
    collisions: NonnegativeInt | None
    collision_rate: ForwardProbability | None
    unreliable: bool
    low_trades: bool
    verdict: ForwardVerdictResponse | None
    fallback_attempts: NonnegativeInt
    fallback_strata: Annotated[list[ForwardFallbackStratumResponse], Field(max_length=MAX_FORWARD_FALLBACK_STRATA)]


class ForwardPublication(ReportModel):
    kind: Literal["placebo/forward"]
    version: Annotated[int, Field(ge=1, le=FORWARD_PUBLICATION_VERSION)]
    batch: Annotated[str, Field(min_length=1)]
    payload_sha256: ForwardDigest
    registration: ForwardRegistrationResponse
    as_of: ForwardTime
    report_at: ForwardTime
    t_end: ForwardTime
    cutoff_unix: ForwardTime
    status: Literal["provisional", "final"]
    n_trials: PositiveInt
    replicates: Annotated[int, Field(ge=PLACEBO_B, le=PLACEBO_B)]
    cohort: ForwardCohortResponse
    provenance: ForwardBuild
    specs: Annotated[list[ForwardSpecResponse], Field(min_length=1)]

    @model_validator(mode="before")
    @classmethod
    def apply_legacy_exclusion_defaults(cls, document: object) -> object:
        if (
            isinstance(document, dict)
            and document.get("version") == 1
            and isinstance(cohort := document.get("cohort"), dict)
        ):
            return {
                **document,
                "cohort": {"coingecko_unindexed_pool_ids": [], "coingecko_unindexed_pool_count": 0, **cohort},
            }
        return document


class RegistryReadProvenance(Provenance):
    model_config = ConfigDict(extra="forbid", strict=True)
    chain: Literal["solana:mainnet"]
    commitment: Literal["finalized"]


class RegistryAttribution(Attribution):
    model_config = ConfigDict(extra="forbid", strict=True)


class RegistryRecordPublication(ReportModel):
    batch: str
    verification: Literal[
        "authority-unverified", "duplicate", "payload-missing", "invalid-window", "provenance-unverified", "verified"
    ]
    reason: str | None


class RegistryDetailRecord(ReportModel):
    signature: str
    slot: NonnegativeInt
    block_time: ForwardTime | None
    payer: str
    memo_hash: ForwardDigest
    duplicate_of: str | None
    authority_unverified: bool
    published: RegistryRecordPublication | None


type RegistryStepStatus = Literal["pass", "fail", "unknown"]


class RegistryDetailStep(ReportModel):
    id: str
    label: str
    status: RegistryStepStatus
    detail: str


type EvaluatorCode = Literal["verified", "self_reported"]


class RegistryDetailResponse(ReportModel):
    provenance: RegistryReadProvenance
    attribution: list[RegistryAttribution]
    payload_sha256: ForwardDigest
    payload: str | None
    spec_preimages: dict[ForwardDigest, str]
    records: list[RegistryDetailRecord]
    steps: list[RegistryDetailStep]
    s15_verified: bool
    stale: bool
    refreshing: bool
    forward: ForwardPublication | None
    evaluator_code: EvaluatorCode | None


class Assumption(ReportModel):
    key: str
    value: str | int
    source: str


class LadderStepResponse(ReportModel):
    label: StepLabel
    mean_pnl_sol: float | None
    mean_fraction_of_notional: float | None
    total_pnl_sol: float | None
    attempts: int
    decisions: int
    filled: int
    unfilled: int
    slippage_rejected: int
    written_off: int
    censored: int
    pools_excluded: int
    assumptions: list[Assumption]


class StrataSummary(BaseModel):
    count: int
    fallback_count: int
    fallback_strata: tuple[StratumDisclosure, ...]
    truncated: bool


class HistogramResponse(ReportModel):
    bin_edges: list[float | None]
    counts: list[int]


class MinimumDetectableEffect(ReportModel):
    sol_per_attempt: float | None
    fraction_of_notional: float | None
    sidak_alpha: float | None
    sidak_sol_per_attempt: float | None
    sidak_fraction_of_notional: float | None
    method: Literal["normal approximation"]


class PlaceboSummary(ReportModel):
    t_obs: float | None
    n_attempts: int
    replicates: int
    n_trials: int
    p_value: float | None
    adjusted_p_value: float | None
    mde: MinimumDetectableEffect | None
    degenerate_null: bool
    raw_significance_unattainable: bool
    adjusted_significance_unattainable: bool
    histogram: HistogramResponse
    collisions: int
    collision_rate: float | None
    status: str | None
    null_description: str
    later_matching_attempts: int
    later_matching_share: float | None
    sidak_journal_anchor: str


class PlaceboResponse(PlaceboSummary):
    seed: str
    strata: StrataSummary


class CostSensitivityResponse(ReportModel):
    mean_at_zero: float | None
    mean_at_one: float | None
    mean_at_two: float | None
    break_even_multiple: float | None
    break_even_status: BreakEvenStatus


class LadderResponse(ReportModel):
    steps: Annotated[list[LadderStepResponse], Field(min_length=3, max_length=3)]
    cost_sensitivity: CostSensitivityResponse
    no_trade_pool_count: int


class EvidenceResponse(BaseModel):
    moments: dict[str, JsonValue]
    psr: dict[str, JsonValue]
    dsr: dict[str, JsonValue]
    n_trials: int
    n_recomputed: int
    n_eff: float | None
    n_eff_status: str
    pbo: dict[str, JsonValue]
    excluded_partial_bars: int
    subset_estimate: bool
    covered_digests: int
    missing_digests: int
    dsr_journal_anchor: str


class JournalDocument(BaseModel):
    entries: tuple[TrialEntry, ...]
    specs: dict[str, dict[str, JsonValue]]


class JournalResponse[P: Provenance = Provenance](Envelope[P]):
    journal_out: JournalDocument


class TradesLink(BaseModel):
    count: int
    url: str


class RunResponse(JournalResponse[RunMetadata]):
    label: Label
    spec_name: str | None
    spec_sha256: str
    verdict: Verdict
    ladder: LadderResponse
    placebo: PlaceboResponse
    evidence: EvidenceResponse
    counts: RunCounts
    calendar: CalendarGrid
    series: dict[str, JsonValue]
    trades: TradesLink
    non_finite: dict[str, Literal["non_finite"]] = {}


type Sha256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class RecordedExecution(ExecutionSchema):
    latency_bars: PositiveInt = Field()
    priority_fee_lamports: NonnegativeInt = Field()


class RecordedSpec(StrategySpecSchema):
    exec: RecordedExecution


class RecordedSemantics(ReportModel):
    semantics_version: str
    semantics_sha256: Sha256
    reference_sha256: Sha256
    version_sha256: Sha256
    spec_schema_sha256: Sha256
    canonicalizer_sha256: Sha256


class RecordedJournalHead(ReportModel):
    entry_count: int
    entry_hash: Sha256


class RecordedProvenance(ReportModel):
    label: Label
    run_id: Sha256
    spec_sha256: Sha256
    cohort_fingerprint: Sha256
    evaluation_fingerprint: Sha256
    journal_anchor: str
    journal_anchor_reason: JournalAnchorReason | None
    diagnostic: bool
    status: Literal["ok"]
    git_sha: str
    dirty: bool
    source_sha256: Sha256
    coingecko_endpoints: list[str]
    coingecko_dispatched_endpoints: list[str]
    coingecko_calls: int
    coingecko_endpoints_complete: bool
    fetched_at: int | float | None
    expires_at: int | float | None
    journal_spec_hashes: list[Sha256]
    semantics: RecordedSemantics
    submitted_journal_head: RecordedJournalHead | None
    journal_head: RecordedJournalHead | None

    @model_validator(mode="after")
    def check_label(self) -> Self:
        expiry = None if self.fetched_at is None else self.fetched_at + COINGECKO_COHORT_MAX_AGE_SECONDS
        if self.expires_at != expiry or (self.label == "real" and expiry is None):
            raise ValueError("Invalid recording acquisition timestamps")
        if self.label == "synthetic" and (
            self.coingecko_endpoints
            or self.coingecko_dispatched_endpoints
            or self.coingecko_calls
            or not self.coingecko_endpoints_complete
        ):
            raise ValueError("Synthetic recording contains CoinGecko activity")
        return self


class RecordedStratum(ReportModel):
    launch_bucket: int
    age: int
    population_size: int
    tercile_sizes: Annotated[list[int], Field(min_length=3, max_length=3)]
    used_fallback: bool
    attempts: int
    later_matching_attempts: int


class RecordedPlacebo(PlaceboSummary):
    seed: Annotated[int, Field(ge=0, lt=2**64), PlainSerializer(str, return_type=str, when_used="json")]
    strata: list[RecordedStratum]


class RecordedMoments(ReportModel):
    n_periods: int
    sharpe: float | None
    skewness: float | None
    kurtosis: float | None
    degenerate: bool


class RecordedSharpe(ReportModel):
    probability: float | None
    benchmark: float | None
    moments_unstable: bool
    status: SharpeStatus


class RecordedPBO(ReportModel):
    status: PBOStatus
    probability: float | None
    dropped_periods: int
    inactive_is_splits: int
    qualification: str | None
    subset_estimate: bool
    covered_digests: int
    missing_digests: int


class RecordedEvidence(ReportModel):
    n_trials: int
    n_recomputed: int
    n_eff: float | None
    n_eff_status: Literal["ok", "insufficient_series", "insufficient_periods"]
    excluded_partial_bars: int
    subset_estimate: bool
    covered_digests: int
    missing_digests: int
    dsr_journal_anchor: str
    moments: RecordedMoments
    psr: RecordedSharpe
    dsr: RecordedSharpe
    pbo: RecordedPBO


class RecordedCounts(ReportModel):
    pools_with_candles: int
    no_trade_pools: int
    survivors: int
    unknown_snapshots: int | None
    decisions: int
    attempts: int
    filled: int
    unfilled: int
    slippage_rejected: int
    written_off: int
    censored: int


class RecordedPayload[P: RecordedProvenance = RecordedProvenance](ReportModel):
    spec_name: str | None
    spec_sha256: Sha256
    spec: RecordedSpec
    recorded_at: str
    provenance: P
    ladder: LadderResponse
    placebo: RecordedPlacebo
    evidence: RecordedEvidence
    counts: RecordedCounts

    @field_validator("recorded_at")
    @classmethod
    def check_recorded_at(cls, value: str) -> str:
        if datetime.fromisoformat(value).utcoffset() != timedelta(0):
            raise ValueError("Recording time must be in UTC")
        return value

    @model_validator(mode="after")
    def check_reportability(self) -> Self:
        if self.provenance.diagnostic or self.placebo.replicates != PLACEBO_B:
            raise ValueError("Recording is not reportable")
        return self


class RecordedMetadata(RecordedProvenance):
    computed_by: Literal["Placebo"] = "Placebo"
    semantics_version: str


class RecordedResponse(RecordedPayload[RecordedMetadata]):
    label: Label
    verdict: Verdict
    attribution: tuple[Attribution, ...]
    recorded: Literal[True] = True
    non_finite: dict[str, Literal["non_finite"]] = Field(default_factory=dict)

    @field_serializer("spec")
    def serialize_spec(self, spec: RecordedSpec) -> dict[str, object]:
        return spec.model_dump(exclude_unset=True)


class TradeRow(BaseModel):
    pool_id: str
    geckoterminal_url: str | None
    entry_fill_time: datetime
    exit_fill_time: datetime | None
    outcome: str
    execution_prices_computed_by: Literal["Placebo"] = "Placebo"
    entry_price: float
    exit_price: float | None
    tokens: float
    entry_fee_sol: float
    exit_fee_sol: float
    pool_fee_sol: float
    entry_base_fee_sol: float
    exit_base_fee_sol: float
    entry_priority_fee_sol: float
    exit_priority_fee_sol: float
    net_pnl_sol: float


class TradeLedger(BaseModel):
    provenance: LedgerMetadata
    rows: tuple[TradeRow, ...]


class TradesResponse(Envelope[LedgerMetadata]):
    offset: int
    limit: int
    total: int
    rows: tuple[TradeRow, ...]


MAX_FALLBACK_STRATA = 50


def run_metadata(result: RunResult) -> RunMetadata:
    metadata = result.provenance
    return RunMetadata.model_validate({**asdict(metadata), "semantics_version": metadata.semantics.semantics_version})


def compact_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def journal_document(entries: tuple[TrialEntry, ...], specs: object) -> JournalDocument:
    return JournalDocument.model_validate({"entries": entries, "specs": specs})


def run_journal(result: RunResult, preimages: dict[str, JsonValue]) -> JournalDocument:
    if result.journal is None:
        raise RuntimeError("recorded run is missing its journal")
    entries = tuple(row.entry for row in result.journal.entries)
    return journal_document(
        entries, {**preimages, result.provenance.spec_sha256: normalized_spec_document(result.spec)}
    )


def run_report(result: RunResult) -> dict[str, object]:
    placebo = result.placebo
    fallback = tuple(row for row in placebo.strata if row.used_fallback)
    anchor = result.provenance.journal_anchor
    return {
        "ladder": {
            "steps": [{**asdict(step), **ladder_step_details(step, result.spec)} for step in result.ladder.steps],
            "cost_sensitivity": asdict(result.ladder.cost_sensitivity),
            "no_trade_pool_count": result.ladder.no_trade_pool_count,
        },
        "placebo": {
            **{
                field.name: getattr(placebo, field.name)
                for field in fields(placebo)
                if field.name not in {"replicate_means", "strata", "mde", "histogram", "seed"}
            },
            "seed": str(placebo.seed),
            "mde": asdict(placebo.mde) if placebo.mde is not None else None,
            "histogram": asdict(placebo.histogram),
            "strata": StrataSummary(
                count=len(placebo.strata),
                fallback_count=len(fallback),
                fallback_strata=fallback[:MAX_FALLBACK_STRATA],
                truncated=len(fallback) > MAX_FALLBACK_STRATA,
            ),
            "sidak_journal_anchor": anchor,
        },
        "evidence": {**asdict(result.evidence), "dsr_journal_anchor": anchor},
        "counts": result.counts,
        "calendar": result.calendar,
        "series": asdict(result.series),
    }


def finite_report(report: Mapping[str, object]) -> dict[str, object]:
    """Record the paths of non-finite results alongside their JSON nulls."""
    statuses = {}

    def visit(value: object, path: str) -> object:
        if isinstance(value, float) and not isfinite(value):
            statuses[path] = "non_finite"
            return None
        if isinstance(value, dict):
            return {key: visit(item, f"{path}.{key}") for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [visit(item, f"{path}[{index}]") for index, item in enumerate(value)]
        return value

    clean = {key: visit(item, key) for key, item in report.items()}
    return {**clean, "non_finite": statuses}


def build_ledger(result: RunResult, metadata: RunMetadata) -> TradeLedger:
    rows = []
    for attempt in result.strategy.attempts:
        trade = attempt.settlement
        if not isinstance(trade, Trade):
            continue
        launch = attempt.global_decision_bar - attempt.decision_bar
        t0 = result.calendar.t0_unix + launch * BAR_SECONDS
        rows.append(
            TradeRow.model_validate(
                {
                    **_modeled_trade(trade),
                    "entry_fill_time": datetime.fromtimestamp(t0 + trade.entry_fill_bar * BAR_SECONDS, UTC),
                    "exit_fill_time": (
                        datetime.fromtimestamp(t0 + trade.exit_fill_bar * BAR_SECONDS, UTC)
                        if trade.exit_fill_bar is not None
                        else None
                    ),
                    "geckoterminal_url": (
                        f"https://www.geckoterminal.com/solana/pools/{quote(trade.pool_id, safe='')}"
                        if metadata.label == "real"
                        else None
                    ),
                    "pool_fee_sol": trade.entry_fee_sol + trade.exit_fee_sol,
                }
            )
        )
    rows.sort(key=lambda row: row.entry_fill_time)
    return TradeLedger(provenance=LedgerMetadata.model_validate(metadata.model_dump()), rows=tuple(rows))
