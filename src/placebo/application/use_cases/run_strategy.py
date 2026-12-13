"""Run a strategy and assemble reproducible evidence on one cohort."""

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal, Protocol

from placebo.domain.cohort.model import BAR_SECONDS, COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort
from placebo.domain.engine import evaluate
from placebo.domain.engine.ladder import HonestyLadder, honesty_ladder
from placebo.domain.engine.outcomes import OutcomeTable, build
from placebo.domain.journal.chain import JournalHead, TrialEntry, TrialStatus, append_entry, count_trials, verify
from placebo.domain.semantics.reference_v1 import ReferenceResult
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.evidence import BUCKET_BARS, Evidence, TrialSeries, calendar_series, summarize_evidence
from placebo.domain.stats.placebo import PlaceboResult, placebo_test

MAX_JOURNAL_ENTRIES = 512
MAX_RECOMPUTED_TRIALS = 64
MAX_CALENDAR_BARS = 150 * 24 * 60 * 60 // BAR_SECONDS
DIAGNOSTIC_STATUS = "diagnostic — not reportable"

type RunStatus = Literal["ok", "diagnostic — not reportable"]


class RunInputError(ValueError):
    """Invalid run input whose message can be shown to the caller."""


@dataclass(frozen=True, slots=True)
class LoadedCohort:
    cohort: Cohort
    coingecko_endpoints: tuple[str, ...] = ()
    coingecko_calls: int = 0
    coingecko_endpoints_complete: bool = True
    coingecko_dispatched_endpoints: tuple[str, ...] = ()


class CohortLoader(Protocol):
    def __call__(self, reference: str | int, /) -> LoadedCohort: ...


@dataclass(frozen=True, slots=True)
class SemanticsManifest:
    semantics_version: str
    semantics_sha256: str
    reference_sha256: str
    version_sha256: str
    spec_schema_sha256: str
    canonicalizer_sha256: str


@dataclass(frozen=True, slots=True)
class BuildInfo:
    semantics: SemanticsManifest
    git_sha: str
    dirty: bool
    source_sha256: str


class BuildInfoReader(Protocol):
    def __call__(self) -> BuildInfo: ...


@dataclass(frozen=True, slots=True)
class JournalInput:
    """Entries and decoded spec preimages, keyed by their canonical digest."""

    entries: tuple[TrialEntry, ...]
    specs: Mapping[str, StrategySpec]
    expected_head: JournalHead | None = None


type RecomputeReason = Literal["cohort_mismatch", "semantics_mismatch", "failed_only", "missing_spec"]


@dataclass(frozen=True, slots=True)
class TrialRecomputation:
    entry: TrialEntry
    reason: RecomputeReason | None


@dataclass(frozen=True, slots=True)
class RecomputedTrial:
    spec_sha256: str
    series: TrialSeries


@dataclass(frozen=True, slots=True)
class JournalReport:
    entries: tuple[TrialRecomputation, ...]
    series: tuple[RecomputedTrial, ...]
    missing_digests: int


type JournalAnchorReason = Literal["registration_unverified", "not_registered", "verified_earlier"]


@dataclass(frozen=True, slots=True)
class JournalAnchor:
    """Registration status of the submitted journal head."""

    label: str
    reason: JournalAnchorReason | None = None


type JournalAnchorResolver = Callable[[str], JournalAnchor | str]


@dataclass(frozen=True, slots=True)
class RunProvenance:
    label: Literal["synthetic", "real"]
    run_id: str
    spec_sha256: str
    cohort_fingerprint: str
    semantics: SemanticsManifest
    git_sha: str
    dirty: bool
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
    journal_anchor_reason: JournalAnchorReason | None
    diagnostic: bool
    status: RunStatus


@dataclass(frozen=True, slots=True)
class RunCounts:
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


@dataclass(frozen=True, slots=True)
class CalendarGrid:
    t0_unix: int
    n_global: int
    bucket_bars: int = BUCKET_BARS


@dataclass(frozen=True, slots=True)
class CohortWindowMetadata:
    migration_start_unix: int | float
    migration_end_unix: int | float
    cutoff_unix: int | float


@dataclass(frozen=True, slots=True)
class RunResult:
    provenance: RunProvenance
    spec_name: str | None
    spec: StrategySpec
    strategy: ReferenceResult
    ladder: HonestyLadder
    placebo: PlaceboResult
    evidence: Evidence
    calendar: CalendarGrid
    series: TrialSeries
    journal: JournalReport | None
    counts: RunCounts
    diagnostic: bool
    status: RunStatus
    cohort_window: CohortWindowMetadata | None = None


def run_strategy(  # noqa: PLR0913
    spec: StrategySpec,
    cohort: str | int,
    *,
    load_cohort: CohortLoader,
    build_info: BuildInfoReader,
    journal: JournalInput | None = None,
    replicates: int = PLACEBO_B,
    diagnostic: bool = False,
    resolve_journal_anchor: JournalAnchorResolver | None = None,
    record_run: bool = False,
    verified_n_trials: int | None = None,
) -> RunResult:
    """Evaluate one spec using the shared unit-cost outcome table.

    Verify the submitted chain and use the run spec as its own preimage.
    Append the current evaluation unless the verified tail describes it.
    With record_run, start a chain or add a new spec to an existing chain.
    A verified registration supplies its own trial count for forward evidence.
    Reportable v1 evidence always uses PLACEBO_B.
    """
    if type(replicates) is not int or not 1 <= replicates <= PLACEBO_B:
        raise ValueError(f"replicates must be an integer between 1 and {PLACEBO_B}")
    if replicates < PLACEBO_B and not diagnostic:
        raise ValueError(f"replicates below {PLACEBO_B} require explicit diagnostic mode")
    if verified_n_trials is not None and (
        type(verified_n_trials) is not int or verified_n_trials < 1 or journal is not None or record_run
    ):
        raise RunInputError("provide a positive verified trial count only for an evaluation without a local journal")
    build_version = build_info()
    semantics_hash = build_version.semantics.semantics_sha256
    spec_hash = spec_sha256(spec)
    specs = _verified_specs(journal, spec_hash, require_current=not record_run) if journal is not None else {}
    if journal is not None or record_run:
        specs[spec_hash] = spec
    entries = journal.entries if journal is not None else ()
    submitted_head = entries[-1].head if entries else None

    anchor = JournalAnchor("none")
    if submitted_head is not None:
        resolved = (
            resolve_journal_anchor(submitted_head.entry_hash)
            if resolve_journal_anchor
            else JournalAnchor("self_reported", "registration_unverified")
        )
        anchor = JournalAnchor(resolved) if isinstance(resolved, str) else resolved
    loaded = load_cohort(cohort)
    data = loaded.cohort
    outcomes, strategy = strategy_fills(spec, data)
    if entries or record_run:
        status: TrialStatus = "ok" if strategy.filled else "no_trades"
        tail = entries[-1] if entries else None
        if (
            tail is None
            or tail.spec_sha256 != spec_hash
            or tail.cohort_fingerprint not in _journal_fingerprints(data)
            or tail.semantics_hash != semantics_hash
            or tail.status != status
        ):
            if len(entries) == MAX_JOURNAL_ENTRIES:
                raise RunInputError(f"appending the current run would exceed {MAX_JOURNAL_ENTRIES} journal entries")
            entry = append_entry(
                tail,
                spec_sha256=spec_hash,
                status=status,
                cohort_fingerprint=data.evaluation_fingerprint,
                semantics_hash=semantics_hash,
            )
            entries = (*entries, entry)
    n_trials = verified_n_trials if verified_n_trials is not None else (count_trials(entries) if entries else 1)
    head = entries[-1].head if entries else None
    series = calendar_series(strategy, data.n_global)
    report = (
        _recompute_journal(entries, specs, data, semantics_hash, RecomputedTrial(spec_hash, series))
        if entries
        else None
    )
    trial_series = tuple(trial.series for trial in report.series) if report is not None else (series,)
    evidence = summarize_evidence(
        series, trial_series, n_trials=n_trials, missing_digests=report.missing_digests if report else n_trials - 1
    )
    ladder = honesty_ladder(spec, data, outcomes=outcomes)
    placebo = placebo_test(spec, data, outcomes, strategy, n_trials=n_trials, replicates=replicates)
    provenance = _provenance(
        loaded,
        build_version,
        spec_hash,
        head,
        tuple(sorted(specs)),
        replicates=replicates,
        diagnostic=diagnostic,
        submitted_head=submitted_head,
        journal_anchor=anchor,
        verified_n_trials=verified_n_trials,
    )
    return RunResult(
        provenance,
        spec.name,
        spec,
        strategy,
        ladder,
        placebo,
        evidence,
        CalendarGrid(data.t0_unix, data.n_global),
        series,
        report,
        _counts(data, strategy),
        provenance.diagnostic,
        provenance.status,
        _cohort_window(data.provenance.params),
    )


def strategy_fills(spec: StrategySpec, cohort: Cohort) -> tuple[OutcomeTable, ReferenceResult]:
    """Run the unit-cost strategy evaluation without the ladder or placebo."""
    if cohort.n_global > MAX_CALENDAR_BARS:
        raise RunInputError(f"calendar exceeds {MAX_CALENDAR_BARS} five-minute bars")
    outcomes = build(spec, cohort)
    return outcomes, evaluate(spec, cohort, outcomes=outcomes)


def unjournaled_run_provenance(cohort: Cohort, build_info: BuildInfo, spec: StrategySpec) -> RunProvenance:
    """Identify the corresponding reportable run without running the placebo."""
    return _provenance(
        LoadedCohort(cohort),
        build_info,
        spec_sha256(spec),
        None,
        (),
        replicates=PLACEBO_B,
        diagnostic=False,
        submitted_head=None,
        journal_anchor=JournalAnchor("none"),
        verified_n_trials=None,
    )


def _cohort_window(params: Mapping[str, int | float | str]) -> CohortWindowMetadata | None:
    start = params.get("migration_start_unix")
    end = params.get("migration_end_unix")
    cutoff = params.get("cutoff_unix")
    if isinstance(start, int | float) and isinstance(end, int | float) and isinstance(cutoff, int | float):
        return CohortWindowMetadata(start, end, cutoff)
    return None


def _verified_specs(journal: JournalInput, spec_hash: str, *, require_current: bool) -> dict[str, StrategySpec]:
    positions = _verify_journal_chain(journal)
    if require_current and spec_hash not in positions:
        raise RunInputError("journal must include the run spec")
    return _verify_preimages(journal, positions)


def validate_journal(journal: JournalInput) -> None:
    """Verify an imported journal before a browser stores it."""
    _verify_preimages(journal, _verify_journal_chain(journal))


def _verify_journal_chain(journal: JournalInput) -> dict[str, int]:
    if len(journal.entries) > MAX_JOURNAL_ENTRIES:
        raise RunInputError(f"journal exceeds {MAX_JOURNAL_ENTRIES} entries")
    if len(journal.specs) > MAX_JOURNAL_ENTRIES:
        raise RunInputError(f"journal exceeds {MAX_JOURNAL_ENTRIES} spec preimages")
    failed = verify(journal.entries, expected_head=journal.expected_head)
    if failed is not None:
        raise RunInputError(f"journal hash chain is invalid at entry {failed}")
    return {entry.spec_sha256: entry.seq for entry in reversed(journal.entries)}


def _verify_preimages(journal: JournalInput, positions: Mapping[str, int]) -> dict[str, StrategySpec]:
    specs = dict(journal.specs)
    for digest, trial_spec in specs.items():
        if digest not in positions:
            raise RunInputError("journal spec preimage has no matching entry")
        if spec_sha256(trial_spec) != digest:
            raise RunInputError(f"journal spec hash does not match entry {positions[digest]}")
    return specs


def _journal_fingerprints(cohort: Cohort) -> tuple[str, str]:
    # Older journals committed to the full archive, including acquisition and survivor metadata.
    return cohort.evaluation_fingerprint, cohort.provenance.fingerprint


def _recompute_journal(
    entries: tuple[TrialEntry, ...],
    specs: Mapping[str, StrategySpec],
    cohort: Cohort,
    semantics_hash: str,
    current: RecomputedTrial,
) -> JournalReport:
    fingerprints = _journal_fingerprints(cohort)
    eligible = {
        entry.spec_sha256
        for entry in entries
        if entry.cohort_fingerprint in fingerprints
        and entry.semantics_hash == semantics_hash
        and entry.status != "failed"
    }
    covered = eligible & specs.keys()
    if len(covered) > MAX_RECOMPUTED_TRIALS:
        raise RunInputError(f"run exceeds {MAX_RECOMPUTED_TRIALS} distinct trial recomputations")

    reports: list[TrialRecomputation] = []
    recomputed: dict[str, RecomputedTrial] = {}
    for entry in entries:
        digest = entry.spec_sha256
        reason: RecomputeReason | None = None
        if entry.cohort_fingerprint not in fingerprints:
            reason = "cohort_mismatch"
        elif entry.semantics_hash != semantics_hash:
            reason = "semantics_mismatch"
        elif digest not in eligible:
            reason = "failed_only"
        elif digest not in covered:
            reason = "missing_spec"
        elif entry.status != "failed" and digest not in recomputed:
            if digest == current.spec_sha256:
                recomputed[digest] = current
            else:
                result = evaluate(specs[digest], cohort)
                recomputed[digest] = RecomputedTrial(digest, calendar_series(result, cohort.n_global))
        reports.append(TrialRecomputation(entry, reason))
    return JournalReport(tuple(reports), tuple(recomputed.values()), len(eligible - covered))


def compute_run_id(  # noqa: PLR0913
    build_version: BuildInfo,
    spec_hash: str,
    cohort_fingerprint: str,
    evaluation_fingerprint: str,
    *,
    head: JournalHead | None = None,
    journal_spec_hashes: tuple[str, ...] = (),
    replicates: int = PLACEBO_B,
    diagnostic: bool = False,
    submitted_head: JournalHead | None = None,
    journal_anchor: JournalAnchor = JournalAnchor("none"),
    verified_n_trials: int | None = None,
) -> str:
    """Hash a run identity, with defaults for an ordinary unjournaled run."""
    identity = {
        "spec_sha256": spec_hash,
        "cohort_fingerprint": cohort_fingerprint,
        "evaluation_fingerprint": evaluation_fingerprint,
        "journal_anchor": journal_anchor.label,
        "journal_anchor_reason": journal_anchor.reason,
        "diagnostic": diagnostic,
        "semantics": asdict(build_version.semantics),
        "submitted_journal_head": asdict(submitted_head) if submitted_head is not None else None,
        "journal_head": asdict(head) if head is not None else None,
        "journal_spec_hashes": journal_spec_hashes,
        "replicates": replicates,
        "git_sha": build_version.git_sha,
        "source_sha256": build_version.source_sha256,
    }
    if verified_n_trials is not None:
        identity["verified_n_trials"] = verified_n_trials
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(encoded.encode("ascii")).hexdigest()


def _provenance(  # noqa: PLR0913
    loaded: LoadedCohort,
    build_version: BuildInfo,
    spec_hash: str,
    head: JournalHead | None,
    journal_spec_hashes: tuple[str, ...],
    *,
    replicates: int,
    diagnostic: bool,
    submitted_head: JournalHead | None,
    journal_anchor: JournalAnchor,
    verified_n_trials: int | None,
) -> RunProvenance:
    metadata = loaded.cohort.provenance
    fetched_at = metadata.acquired_at_unix
    return RunProvenance(
        # Only CoinGecko-sourced archives are real market data; fixtures and generated cohorts never are.
        label="real" if metadata.is_coingecko and not metadata.synthetic else "synthetic",
        run_id=compute_run_id(
            build_version,
            spec_hash,
            metadata.fingerprint,
            loaded.cohort.evaluation_fingerprint,
            head=head,
            journal_spec_hashes=journal_spec_hashes,
            replicates=replicates,
            diagnostic=diagnostic,
            submitted_head=submitted_head,
            journal_anchor=journal_anchor,
            verified_n_trials=verified_n_trials,
        ),
        spec_sha256=spec_hash,
        cohort_fingerprint=metadata.fingerprint,
        semantics=build_version.semantics,
        git_sha=build_version.git_sha,
        dirty=build_version.dirty,
        source_sha256=build_version.source_sha256,
        coingecko_endpoints=loaded.coingecko_endpoints,
        coingecko_dispatched_endpoints=loaded.coingecko_dispatched_endpoints,
        coingecko_calls=loaded.coingecko_calls,
        coingecko_endpoints_complete=loaded.coingecko_endpoints_complete,
        fetched_at=fetched_at,
        expires_at=fetched_at + COINGECKO_COHORT_MAX_AGE_SECONDS if fetched_at is not None else None,
        submitted_journal_head=submitted_head,
        journal_head=head,
        journal_spec_hashes=journal_spec_hashes,
        evaluation_fingerprint=loaded.cohort.evaluation_fingerprint,
        journal_anchor=journal_anchor.label,
        journal_anchor_reason=journal_anchor.reason,
        diagnostic=diagnostic,
        status=DIAGNOSTIC_STATUS if diagnostic else "ok",
    )


def _counts(cohort: Cohort, strategy: ReferenceResult) -> RunCounts:
    metadata = cohort.provenance
    missing = metadata.snapshot_missing_pool_ids
    return RunCounts(
        pools_with_candles=len(cohort.pool_ids),
        no_trade_pools=metadata.no_trade_pool_count,
        survivors=int(cohort.alive_now.sum()),
        unknown_snapshots=len(missing) if missing is not None else None,
        decisions=strategy.decisions,
        attempts=len(strategy.attempts),
        filled=strategy.filled,
        unfilled=strategy.unfilled,
        slippage_rejected=strategy.slippage_rejected,
        written_off=strategy.written_off,
        censored=strategy.censored,
    )
