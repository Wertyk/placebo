import json
from dataclasses import replace
from math import fsum
from pathlib import Path

import pytest

from placebo.application.use_cases.record_demo import record_demo
from placebo.application.use_cases.run_strategy import (
    BuildInfo,
    JournalInput,
    LoadedCohort,
    RunResult,
    SemanticsManifest,
    run_strategy,
)
from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Cohort, Provenance
from placebo.domain.journal.chain import JournalHead, TrialEntry, TrialStatus, append_entry
from placebo.domain.semantics.version import PLACEBO_B, SEMANTICS_VERSION
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.spec.model import Condition, StrategySpec
from placebo.domain.spec.normalize import parse_spec
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.spec_input import parse_spec_json
from tests.unit.domain.semantics.test_reference_v1 import _audit_spec, _causal_bars, _join_pools, make_cohort
from tests.unit.domain.stats.test_placebo import _single_winner_cohort

MANIFEST = SemanticsManifest(SEMANTICS_VERSION, "a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64)
BUILD = BuildInfo(MANIFEST, "a" * 40, False, "f" * 64)


@pytest.fixture
def control() -> StrategySpec:
    return parse_spec(
        {
            "dsl": "placebo/v1",
            "name": "control",
            "universe": {"kind": "pumpswap_graduates", "max_age_bars": 6},
            "entry": {"all": [{"f": "age", "op": "gte", "v": 6}]},
            "exit": {"tp_bp": 10000, "sl_bp": 4000, "max_hold_bars": 12},
            "size": {"notional_lamports": 1000000000},
            "exec": {
                "latency_bars": 2,
                "pool_fee_bp": 125,
                "priority_fee_lamports": 1000000,
                "max_entry_slippage_bp": 1500,
                "impact": {"model": "cpmm_pool_open_k"},
            },
        }
    )


@pytest.fixture
def cohort() -> Cohort:
    params = SyntheticParams(n_pools=48, n_global=816, min_pool_bars=24, max_pool_bars=48, mayhem_share=0.25)
    return generate_cohort(params, 123)[0]


def _append(
    entries: list[TrialEntry],
    spec: StrategySpec,
    cohort: Cohort,
    *,
    status: TrialStatus = "ok",
    semantics: str = MANIFEST.semantics_sha256,
) -> None:
    entries.append(
        append_entry(
            entries[-1] if entries else None,
            spec_sha256=spec_sha256(spec),
            status=status,
            cohort_fingerprint=cohort.evaluation_fingerprint,
            semantics_hash=semantics,
        )
    )


def test_run_uses_fake_ports_and_reports_provenance(control: StrategySpec, cohort: Cohort) -> None:
    acquisition = 300
    calls = 7
    cohort = replace(cohort, provenance=replace(cohort.provenance, fingerprint="", acquired_at_unix=acquisition))

    def load(reference: str | int) -> LoadedCohort:
        assert reference == "fixture"
        return LoadedCohort(cohort, ("endpoint",), calls)

    result = run_strategy(control, "fixture", load_cohort=load, build_info=lambda: BUILD, replicates=8, diagnostic=True)
    provenance = result.provenance
    assert provenance.spec_sha256 == spec_sha256(control)
    assert provenance.cohort_fingerprint == cohort.provenance.fingerprint
    assert provenance.semantics == MANIFEST
    assert provenance.git_sha == BUILD.git_sha
    assert provenance.source_sha256 == BUILD.source_sha256
    assert provenance.dirty is False
    assert provenance.coingecko_endpoints == ("endpoint",)
    assert provenance.coingecko_calls == calls
    assert (provenance.fetched_at, provenance.expires_at) == (300, 86700)
    assert provenance.label == "synthetic"
    assert result.placebo.p_value == result.placebo.adjusted_p_value == 1
    assert result.placebo.degenerate_null
    assert result.evidence.n_trials == result.evidence.n_recomputed == 1
    assert result.evidence.n_eff == 1
    assert result.evidence.psr == result.evidence.dsr
    assert result.evidence.pbo.status == "insufficient_trials"
    assert result.ladder.cost_sensitivity.mean_at_one == result.placebo.t_obs
    assert result.counts.pools_with_candles == len(cohort.pool_ids)
    assert len(result.provenance.run_id) == len(MANIFEST.semantics_sha256)


def test_only_coingecko_archives_are_labelled_real(control: StrategySpec, cohort: Cohort) -> None:
    def label_for(provenance: Provenance) -> str:
        relabelled = replace(cohort, provenance=replace(provenance, fingerprint=""))
        result = run_strategy(
            control,
            "fixture",
            load_cohort=lambda _: LoadedCohort(relabelled),
            build_info=lambda: BUILD,
            replicates=2,
            diagnostic=True,
        )
        return result.provenance.label

    fixture = replace(cohort.provenance, synthetic=False, source="fixture", candle_provider="fixture")
    assert label_for(fixture) == "synthetic"
    real = replace(
        cohort.provenance,
        synthetic=False,
        source="PumpSwap migrations",
        candle_provider="coingecko",
        acquired_at_unix=300,
    )
    assert label_for(real) == "real"


def test_run_id_commits_to_effective_inputs(control: StrategySpec, cohort: Cohort) -> None:
    entries: list[TrialEntry] = []
    other = replace(control, exit=replace(control.exit, max_hold_bars=13))
    _append(entries, control, cohort)
    _append(entries, other, cohort)
    journal = JournalInput(tuple(entries), {spec_sha256(other): other})
    other_cohort = replace(cohort, provenance=replace(cohort.provenance, fingerprint="", seed=124))

    def identify(
        spec: StrategySpec = control,
        loaded: Cohort = cohort,
        build: BuildInfo = BUILD,
        trials: JournalInput | None = journal,
        replicates: int = 3,
    ) -> str:
        result = run_strategy(
            spec,
            "fixture",
            load_cohort=lambda _: LoadedCohort(loaded),
            build_info=lambda: build,
            journal=trials,
            replicates=replicates,
            diagnostic=True,
        )
        return result.provenance.run_id

    initial = identify()
    assert initial == identify()
    changed = [
        identify(spec=other),
        identify(loaded=other_cohort),
        identify(build=replace(BUILD, semantics=replace(MANIFEST, canonicalizer_sha256="1" * 64))),
        identify(build=replace(BUILD, git_sha="1" * 40)),
        identify(build=replace(BUILD, source_sha256="1" * 64)),
        identify(trials=None),
        identify(trials=JournalInput(tuple(entries), {})),
        identify(replicates=4),
    ]
    assert len(set(changed)) == len(changed)
    assert initial not in changed


def test_journal_recomputes_unique_specs_and_reports_each_incompatible_entry(
    control: StrategySpec,
    cohort: Cohort,
) -> None:
    duplicate = replace(
        control,
        universe=replace(control.universe, max_age_bars=7),
        entry=replace(control.entry, all=(*control.entry.all, Condition("age", "lte", 6))),
    )
    missing, wrong_cohort, wrong_semantics = (
        replace(control, exit=replace(control.exit, max_hold_bars=hold)) for hold in (13, 14, 15)
    )
    entries: list[TrialEntry] = []
    _append(entries, control, cohort)
    _append(entries, duplicate, cohort, status="failed")
    _append(entries, duplicate, cohort, status="no_trades")
    _append(entries, missing, cohort)
    different = replace(cohort, t0_unix=cohort.t0_unix + 300, provenance=replace(cohort.provenance, fingerprint=""))
    _append(entries, wrong_cohort, different)
    _append(entries, wrong_semantics, cohort, semantics="0" * 64)
    specs = {spec_sha256(spec): spec for spec in (duplicate, wrong_cohort, wrong_semantics)}
    result = run_strategy(
        control,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        journal=JournalInput(tuple(entries), specs, entries[-1].head),
        replicates=4,
        diagnostic=True,
    )

    assert result.journal is not None
    assert [trial.reason for trial in result.journal.entries] == [
        None,
        None,
        None,
        "missing_spec",
        "cohort_mismatch",
        "semantics_mismatch",
        None,
    ]
    new_tail = result.journal.entries[-1].entry
    assert new_tail.prev_hash == entries[-1].entry_hash
    assert new_tail.spec_sha256 == spec_sha256(control)
    assert result.provenance.journal_head == new_tail.head
    assert tuple(trial.spec_sha256 for trial in result.journal.series) == (spec_sha256(control), spec_sha256(duplicate))
    assert (result.evidence.n_trials, result.placebo.n_trials, result.evidence.n_recomputed) == (5, 5, 2)
    assert result.evidence.n_eff == 1
    assert result.evidence.pbo.status == "insufficient_trials"
    assert result.series == result.journal.series[0].series == result.journal.series[1].series

    realistic = result.ladder.steps[-1]
    assert sum(result.series.filled_counts) == realistic.filled
    assert fsum(result.series.pnl_sol) == pytest.approx(realistic.total_pnl_sol)
    periods = 17
    assert len(result.series.pnl_sol) == periods
    for bucket, actual in enumerate(result.series.filled_counts):
        assert actual == sum(fill.entry_bar // 48 == bucket for fill in result.series.fills)


def test_invalid_journal_rejected_with_position_or_spec_hash(control: StrategySpec, cohort: Cohort) -> None:
    entries: list[TrialEntry] = []
    other = replace(control, exit=replace(control.exit, max_hold_bars=13))
    _append(entries, control, cohort)
    _append(entries, other, cohort)

    def invoke(journal: JournalInput) -> None:
        run_strategy(
            control,
            "fixture",
            load_cohort=lambda _: LoadedCohort(cohort),
            build_info=lambda: BUILD,
            journal=journal,
            replicates=2,
            diagnostic=True,
        )

    tampered = replace(entries[1], status="failed")
    with pytest.raises(ValueError, match=r"hash chain.*entry 1"):
        invoke(JournalInput((entries[0], tampered), {}))
    with pytest.raises(ValueError, match=r"hash chain.*entry 1"):
        invoke(JournalInput((entries[0],), {}, entries[1].head))
    with pytest.raises(ValueError, match=r"hash chain.*entry 1"):
        invoke(JournalInput(tuple(entries), {}, JournalHead(2, "0" * 64)))
    with pytest.raises(ValueError, match=r"spec hash.*entry 1"):
        invoke(JournalInput(tuple(entries), {spec_sha256(other): control}))
    with pytest.raises(ValueError, match="include the run spec"):
        invoke(JournalInput((), {}))


def test_pbo_computes_at_ten_recomputed_trials(control: StrategySpec, cohort: Cohort) -> None:
    variants = [
        replace(
            control,
            name=f"trial-{i}",
            size=replace(control.size, notional_lamports=control.size.notional_lamports + i * 10_000_000),
        )
        for i in range(1, 10)
    ]
    entries: list[TrialEntry] = []
    for spec in [*variants, control]:
        _append(entries, spec, cohort)
    specs = {spec_sha256(spec): spec for spec in variants}
    result = run_strategy(
        control,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        journal=JournalInput(tuple(entries), specs),
        replicates=3,
        diagnostic=True,
    )
    assert result.evidence.n_trials == result.evidence.n_recomputed == len(entries)
    assert result.evidence.pbo.status == "ok"
    assert result.evidence.pbo.probability is not None

    specs.pop(spec_sha256(variants[-1]))
    partial = run_strategy(
        control,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        journal=JournalInput(tuple(entries), specs),
        replicates=3,
        diagnostic=True,
    )
    assert (partial.evidence.n_trials, partial.evidence.n_recomputed) == (10, 9)
    assert partial.evidence.pbo.status == "insufficient_trials"


def test_record_demo_writes_only_the_recursive_allowlist(
    control: StrategySpec,
    cohort: Cohort,
    tmp_path: Path,
) -> None:
    strategy = replace(
        control,
        entry=replace(
            control.entry,
            all=(*control.entry.all, Condition("vol", "gte", 1000, n=1)),
        ),
    )
    entries: list[TrialEntry] = []
    _append(entries, strategy, cohort)
    result = run_strategy(
        strategy,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        journal=JournalInput(tuple(entries), {}),
    )
    assert result.placebo.mde is not None
    expected = {
        "": "provenance ladder placebo evidence counts spec_name spec_sha256 spec recorded_at",
        "spec": "dsl name universe entry exit size exec",
        "spec.universe": "kind max_age_bars",
        "spec.entry": "all",
        "spec.exit": "tp_bp sl_bp max_hold_bars",
        "spec.size": "notional_lamports",
        "spec.exec": "pool_fee_bp max_entry_slippage_bp impact latency_bars priority_fee_lamports",
        "spec.exec.impact": "model",
        "provenance": (
            "run_id spec_sha256 cohort_fingerprint semantics git_sha dirty source_sha256 coingecko_endpoints "
            "coingecko_dispatched_endpoints coingecko_calls coingecko_endpoints_complete fetched_at label expires_at "
            "journal_head journal_spec_hashes evaluation_fingerprint journal_anchor journal_anchor_reason "
            "submitted_journal_head diagnostic status"
        ),
        "provenance.semantics": (
            "semantics_version semantics_sha256 reference_sha256 version_sha256 spec_schema_sha256 canonicalizer_sha256"
        ),
        "provenance.journal_head": "entry_count entry_hash",
        "provenance.submitted_journal_head": "entry_count entry_hash",
        "ladder": "steps cost_sensitivity no_trade_pool_count",
        "ladder.steps[]": (
            "label mean_pnl_sol total_pnl_sol attempts decisions filled unfilled slippage_rejected written_off "
            "censored pools_excluded mean_fraction_of_notional assumptions"
        ),
        "ladder.steps[].assumptions[]": "key value source",
        "ladder.cost_sensitivity": ("mean_at_zero mean_at_one mean_at_two break_even_multiple break_even_status"),
        "placebo": (
            "t_obs n_attempts replicates seed n_trials p_value adjusted_p_value mde degenerate_null "
            "raw_significance_unattainable adjusted_significance_unattainable histogram collisions collision_rate "
            "status null_description later_matching_attempts later_matching_share sidak_journal_anchor strata"
        ),
        "placebo.mde": (
            "sol_per_attempt fraction_of_notional sidak_alpha sidak_sol_per_attempt sidak_fraction_of_notional method"
        ),
        "placebo.histogram": "bin_edges counts",
        "placebo.strata[]": (
            "launch_bucket age population_size tercile_sizes used_fallback attempts later_matching_attempts"
        ),
        "evidence": (
            "moments psr dsr n_trials n_recomputed n_eff n_eff_status pbo excluded_partial_bars "
            "subset_estimate covered_digests missing_digests dsr_journal_anchor"
        ),
        "evidence.moments": "n_periods sharpe skewness kurtosis degenerate",
        "evidence.psr": "probability benchmark moments_unstable status",
        "evidence.dsr": "probability benchmark moments_unstable status",
        "evidence.pbo": (
            "status probability dropped_periods inactive_is_splits subset_estimate covered_digests missing_digests "
            "qualification"
        ),
        "counts": (
            "pools_with_candles no_trade_pools survivors unknown_snapshots decisions attempts filled unfilled "
            "slippage_rejected written_off censored"
        ),
    }
    allowed_arrays = {
        "ladder.steps",
        "ladder.steps[].assumptions",
        "spec.entry.all",
        "placebo.histogram.bin_edges",
        "placebo.histogram.counts",
        "placebo.strata",
        "placebo.strata[].tercile_sizes",
        "provenance.coingecko_endpoints",
        "provenance.coingecko_dispatched_endpoints",
        "provenance.journal_spec_hashes",
    }
    seen: set[str] = set()

    def check(value: object, key_path: str) -> None:
        if key_path == "spec.entry.all[]":
            assert isinstance(value, dict)
            assert set(value) in ({"f", "op", "v"}, {"f", "op", "v", "n"})
        elif isinstance(value, dict):
            assert set(value) == set(expected[key_path].split())
            seen.add(key_path)
            for key, item in value.items():
                check(item, f"{key_path}.{key}" if key_path else key)
        elif isinstance(value, (list, tuple)):
            assert key_path in allowed_arrays
            for item in value:
                check(item, key_path + "[]")

    target = tmp_path / "demo.json"

    def capture(path: Path, payload: dict[str, object]) -> None:
        assert path == target
        assert payload["recorded_at"] == "1970-01-01T00:01:00+00:00"
        assert payload["spec_name"] == strategy.name
        assert payload["spec_sha256"] == spec_sha256(strategy)
        assert parse_spec_json(json.dumps(payload["spec"]).encode()) == strategy
        check(payload, "")

    record_demo(result, target, write=capture, clock=lambda: 60)
    assert seen == set(expected)
    assert sum(result.placebo.histogram.counts) == result.placebo.replicates


def _run_vector(
    spec: StrategySpec,
    cohort: Cohort,
    journal: JournalInput | None = None,
    *,
    replicates: int = PLACEBO_B,
    diagnostic: bool = False,
) -> RunResult:
    return run_strategy(
        spec,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        journal=journal,
        replicates=replicates,
        diagnostic=diagnostic,
    )


def test_short_placebo_prefix_requires_diagnostic_and_cannot_be_recorded(tmp_path: Path) -> None:
    cohort = _single_winner_cohort(12, winning_pool=3)
    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    assert _run_vector(spec, cohort).placebo.p_value == 776 / 10001
    with pytest.raises(ValueError, match="diagnostic"):
        _run_vector(spec, cohort, replicates=63)
    result = _run_vector(spec, cohort, replicates=63, diagnostic=True)
    assert result.placebo.p_value == 2 / 64
    assert result.diagnostic
    assert result.provenance.diagnostic
    assert result.status == result.provenance.status == "diagnostic — not reportable"
    with pytest.raises(ValueError, match="diagnostic"):
        record_demo(result, tmp_path / "demo.json", write=lambda *_: pytest.fail("diagnostic demo was written"))


@pytest.mark.parametrize("legacy", ["none", "loser", "all"])
def test_withheld_losing_preimage_cannot_improve_dsr(legacy: str) -> None:
    rows = []
    for i in range(16):
        value = 2.0 + 0.1 * (i % 3)
        bars = _causal_bars((1.0, 1.0, value, value) + (1.0,) * (768 - 48 * i - 4))
        rows.append((str(i), 48 * i, make_cohort(*bars, *([None] * (48 * i)), window=len(bars))))
    data = _join_pools(rows)
    winner = _audit_spec(age=1)
    duplicate = replace(winner, universe=replace(winner.universe, max_age_bars=2))
    loser = _audit_spec(Condition("age", "gte", 2), age=2)
    entries: list[TrialEntry] = []
    for spec in (duplicate, loser, winner):
        fingerprint = (
            data.provenance.fingerprint
            if legacy == "all" or (legacy == "loser" and spec == loser)
            else (data.evaluation_fingerprint)
        )
        entries.append(
            append_entry(
                entries[-1] if entries else None,
                spec_sha256=spec_sha256(spec),
                status="ok",
                cohort_fingerprint=fingerprint,
                semantics_hash=MANIFEST.semantics_sha256,
            )
        )
    specs = {spec_sha256(spec): spec for spec in (duplicate, loser)}
    complete = _run_vector(winner, data, JournalInput(tuple(entries), specs, entries[-1].head))
    assert complete.evidence.dsr.status == "ok"
    assert complete.evidence.dsr.probability == pytest.approx(3.21e-11, rel=0.02, abs=0)
    assert complete.journal is not None
    assert tuple(report.entry for report in complete.journal.entries) == tuple(entries)
    assert all(report.reason is None for report in complete.journal.entries)
    assert complete.provenance.journal_head == entries[-1].head
    subset = _run_vector(
        winner, data, JournalInput(tuple(entries), {spec_sha256(duplicate): duplicate}, entries[-1].head)
    )
    assert subset.provenance.journal_head == complete.provenance.journal_head
    assert subset.placebo.adjusted_p_value == complete.placebo.adjusted_p_value
    assert subset.evidence.dsr.status == "incomplete_trial_panel"
    assert subset.evidence.dsr.probability is None
    assert subset.evidence.subset_estimate
    assert subset.evidence.pbo.subset_estimate
    assert (subset.evidence.covered_digests, subset.evidence.missing_digests) == (2, 1)


def test_failed_digest_counts_in_n_but_its_series_requires_successful_retry() -> None:
    data = _join_pools([("one", 0, make_cohort(*_causal_bars((1.0, 1.0) + (2.0,) * 94)))])
    winner = _audit_spec(age=1)
    other = _audit_spec(Condition("age", "gte", 2), age=2)
    entries: list[TrialEntry] = []
    _append(entries, other, data, status="failed")
    _append(entries, winner, data)
    specs = {spec_sha256(other): other}
    failed = _run_vector(winner, data, JournalInput(tuple(entries), specs))
    assert (failed.evidence.n_trials, failed.evidence.n_recomputed) == (2, 1)
    assert failed.evidence.dsr.status == "insufficient_trial_sharpes"
    _append(entries, other, data)
    retry = _run_vector(winner, data, JournalInput(tuple(entries), specs))
    assert retry.evidence.n_trials == retry.evidence.n_recomputed == len(specs) + 1
    assert retry.evidence.dsr.status == "ok"


@pytest.mark.parametrize("mismatch", ["cohort", "semantics", "failed", "no_trades"])
def test_tail_reused_only_when_it_describes_current_run(control: StrategySpec, cohort: Cohort, mismatch: str) -> None:
    other = replace(control, exit=replace(control.exit, max_hold_bars=13))
    old = replace(cohort, t0_unix=cohort.t0_unix + 300, provenance=replace(cohort.provenance, fingerprint=""))
    entries: list[TrialEntry] = []
    _append(entries, other, cohort)
    status: TrialStatus = "failed" if mismatch == "failed" else "no_trades" if mismatch == "no_trades" else "ok"
    _append(
        entries,
        control,
        old if mismatch == "cohort" else cohort,
        status=status,
        semantics="0" * 64 if mismatch == "semantics" else MANIFEST.semantics_sha256,
    )
    result = _run_vector(control, cohort, JournalInput(tuple(entries), {spec_sha256(other): other}))
    assert result.journal is not None
    assert result.provenance.journal_head is not None
    assert result.provenance.journal_head.entry_count == len(entries) + 1
    assert tuple(trial.spec_sha256 for trial in result.journal.series).count(spec_sha256(control)) == 1
    assert result.evidence.n_recomputed == len(entries)


def test_snapshot_change_preserves_evaluation_fingerprint_and_trial_panel(
    control: StrategySpec, cohort: Cohort
) -> None:
    variants = [replace(control, exit=replace(control.exit, max_hold_bars=hold)) for hold in range(12, 22)]
    entries: list[TrialEntry] = []
    for spec in variants:
        _append(entries, spec, cohort)
    snapshot = replace(cohort, alive_now=~cohort.alive_now, provenance=replace(cohort.provenance, fingerprint=""))
    assert snapshot.provenance.fingerprint != cohort.provenance.fingerprint
    assert snapshot.evaluation_fingerprint == cohort.evaluation_fingerprint
    result = _run_vector(control, snapshot, JournalInput(tuple(entries), {spec_sha256(s): s for s in variants}))
    assert result.provenance.evaluation_fingerprint == cohort.evaluation_fingerprint
    assert result.evidence.n_recomputed == len(variants)
    assert result.evidence.pbo.status == "ok"


def test_run_rejects_calendar_length_before_statistical_allocation(control: StrategySpec, cohort: Cohort) -> None:
    arrays = {name: getattr(cohort, name)[:0, ...] for name in COHORT_ARRAY_FIELDS}
    huge = replace(
        cohort, n_global=48_000, pool_ids=(), provenance=replace(cohort.provenance, fingerprint=""), **arrays
    )
    with pytest.raises(ValueError, match=r"calendar.*bars"):
        _run_vector(control, huge)


def test_run_limits_distinct_recomputations(control: StrategySpec, cohort: Cohort) -> None:
    variants = [replace(control, size=replace(control.size, notional_lamports=1_000_000_000 + i)) for i in range(65)]
    entries: list[TrialEntry] = []
    for spec in variants:
        _append(entries, spec, cohort)
    journal = JournalInput(tuple(entries), {spec_sha256(s): s for s in variants})
    with pytest.raises(ValueError, match="64 distinct"):
        _run_vector(control, cohort, journal)


@pytest.mark.parametrize("submitted", [None, JournalInput((), {})])
def test_record_run_starts_chain_and_counts_distinct_specs(
    control: StrategySpec, cohort: Cohort, submitted: JournalInput | None
) -> None:
    def run(spec: StrategySpec, journal: JournalInput | None, *, record_run: bool) -> RunResult:
        return run_strategy(
            spec,
            "fixture",
            load_cohort=lambda _: LoadedCohort(cohort),
            build_info=lambda: BUILD,
            journal=journal,
            record_run=record_run,
            diagnostic=True,
            replicates=2,
        )

    if submitted is None:
        assert run(control, submitted, record_run=False).journal is None
    else:
        with pytest.raises(ValueError, match="journal must include the run spec"):
            run(control, submitted, record_run=False)

    genesis = run(control, submitted, record_run=True)
    assert genesis.provenance.journal_anchor == "none"
    assert genesis.provenance.submitted_journal_head is None
    assert genesis.journal is not None
    entry = genesis.journal.entries[0].entry
    assert entry.seq == 0
    assert genesis.evidence.n_trials == genesis.placebo.n_trials == 1
    prior = JournalInput((entry,), {spec_sha256(control): control})
    assert run(control, prior, record_run=True).provenance.journal_head == entry.head

    next_spec = replace(control, size=replace(control.size, notional_lamports=2_000_000_000))
    with pytest.raises(ValueError, match="journal must include the run spec"):
        run(next_spec, prior, record_run=False)
    next_run = run(next_spec, prior, record_run=True)
    assert next_run.evidence.n_trials == next_run.placebo.n_trials == 2  # noqa: PLR2004
    assert next_run.provenance.submitted_journal_head == entry.head
    assert next_run.provenance.journal_anchor == "self_reported"
    assert next_run.journal is not None
    assert next_run.journal.entries[1].entry.prev_hash == entry.entry_hash


def test_registered_trial_count_adjusts_forward_p_and_mde() -> None:
    cohort = _single_winner_cohort(12, winning_pool=3)
    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    n_trials = 54
    ordinary_run = _run_vector(spec, cohort)
    registered_run = run_strategy(
        spec,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        verified_n_trials=n_trials,
    )
    ordinary = ordinary_run.placebo
    registered = registered_run.placebo
    registered_one = run_strategy(
        spec,
        "fixture",
        load_cohort=lambda _: LoadedCohort(cohort),
        build_info=lambda: BUILD,
        verified_n_trials=1,
    )
    assert registered_run.provenance.run_id != registered_one.provenance.run_id
    assert registered_one.provenance.run_id != ordinary_run.provenance.run_id
    assert registered.replicates == PLACEBO_B
    assert registered.n_trials == n_trials
    assert registered.p_value == ordinary.p_value == 776 / 10001
    assert ordinary.adjusted_p_value == ordinary.p_value
    assert registered.adjusted_p_value == pytest.approx(1 - (1 - 776 / 10001) ** n_trials)
    assert ordinary.mde is not None
    assert registered.mde is not None
    assert registered.mde.sidak_fraction_of_notional > ordinary.mde.sidak_fraction_of_notional
