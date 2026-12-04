"""Evaluate a strategy and print its provenance and evidence."""

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from re import fullmatch
from textwrap import fill
from typing import Annotated
from unicodedata import normalize

import typer

from placebo import bootstrap
from placebo.application.use_cases.run_strategy import RunProvenance, RunResult
from placebo.domain.errors import PlaceboError
from placebo.domain.semantics.version import PLACEBO_B
from placebo.interfaces.journal_input import MAX_JOURNAL_BYTES, parse_journal_json
from placebo.interfaces.registry_provenance import journal_anchor
from placebo.interfaces.run_output import run_document
from placebo.interfaces.spec_input import MAX_SPEC_BYTES, parse_spec_json

_MAX_FALLBACK_STRATA_SHOWN = 20


def run(  # noqa: PLR0913
    *,
    spec: Annotated[Path, typer.Option(help="Strategy spec JSON.")],
    cohort: Annotated[str | None, typer.Option(help="NPZ archive path or cached fingerprint.")] = None,
    journal: Annotated[Path | None, typer.Option(help="Trial journal JSON with optional spec preimages.")] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Write the full run result as JSON.")] = None,
    replicates: Annotated[
        int, typer.Option(min=1, max=PLACEBO_B, help="Monte Carlo replicates. Short runs require --diagnostic.")
    ] = PLACEBO_B,
    diagnostic: Annotated[bool, typer.Option(help="Mark the run diagnostic and ineligible for reporting.")] = False,
    demo: Annotated[Path | None, typer.Option(help="Save a reportable demo summary as JSON.")] = None,
    synthetic_seed: Annotated[int | None, typer.Option(min=0, help="Use a synthetic cohort with this seed.")] = None,
) -> None:
    """Run a strategy on a stored or synthetic cohort."""
    reference = synthetic_seed if cohort is None else cohort
    if reference is None or (cohort is not None and synthetic_seed is not None):
        raise typer.BadParameter("provide exactly one of --cohort or --synthetic-seed")
    try:
        if demo is not None and json_out is not None and _same_file(demo, json_out):
            raise ValueError("--demo and --json resolve to the same file")
        for output in (json_out, demo):
            if output is not None:
                _require_distinct_output(output, spec, journal, cohort)
        strategy = parse_spec_json(_read_limited(spec, MAX_SPEC_BYTES, "spec"))
        trials = (
            parse_journal_json(_read_limited(journal, MAX_JOURNAL_BYTES, "journal")) if journal is not None else None
        )
        result = bootstrap.run_evidence(
            strategy,
            reference,
            journal=trials,
            replicates=replicates,
            diagnostic=diagnostic,
            resolve_journal_anchor=journal_anchor,
        )
        if demo is not None:
            bootstrap.record_demo(result, demo)
        if json_out is not None:
            bootstrap.write_evidence_json(json_out, run_document(result))
    except (OSError, PlaceboError, ValueError) as error:
        typer.echo(f"Run failed: {_terminal_text(str(error))}", err=True)
        raise typer.Exit(1) from None
    _print_report(result)


def _require_distinct_output(output: Path, spec: Path, journal: Path | None, cohort: str | None) -> None:
    sources = [spec]
    if journal is not None:
        sources.append(journal)
    if cohort is not None:
        sources.append(
            bootstrap.cache_directory() / "cohorts" / f"{cohort}.npz"
            if fullmatch(r"[a-f0-9]{64}", cohort)
            else Path(cohort)
        )
    if any(_same_file(output, source) for source in sources):
        raise ValueError("output path matches an input file")


def _same_file(first: Path, second: Path) -> bool:
    first, second = first.resolve(), second.resolve()
    if first.exists() and second.exists() and first.samefile(second):
        return True
    first_ancestor, first_suffix = _existing_parent(first)
    second_ancestor, second_suffix = _existing_parent(second)
    return first_ancestor.samefile(second_ancestor) and first_suffix == second_suffix


def _existing_parent(path: Path) -> tuple[Path, tuple[str, ...]]:
    # Keep the leaf in the suffix so an alternate spelling can match it even
    # when only one spelling currently exists.
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    suffix = tuple(normalize("NFC", part).casefold() for part in path.relative_to(ancestor).parts)
    return ancestor, suffix


def _read_limited(path: Path, limit: int, kind: str) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{kind} exceeds {limit} bytes")
    return raw


def _terminal_text(value: str) -> str:
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in value)


def _number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.8g}"


def _timestamp(value: int | float | None) -> str:
    if value is None:
        return "unavailable"
    try:
        return datetime.fromtimestamp(value, UTC).isoformat()
    except OverflowError, OSError, ValueError:
        return f"{value} Unix seconds"


def _print_provenance(provenance: RunProvenance, name: str | None) -> None:
    label = "SYNTHETIC COHORT" if provenance.label == "synthetic" else "REAL COHORT"
    typer.echo(label)
    if provenance.diagnostic:
        typer.echo(f"WARNING: {provenance.status}")
    typer.echo(_terminal_text(name or "unnamed strategy"))
    typer.echo(f"Run ID: {provenance.run_id}")
    typer.echo(f"Spec SHA-256: {provenance.spec_sha256}")
    typer.echo(f"Cohort fingerprint: {provenance.cohort_fingerprint}")
    typer.echo(f"Evaluation fingerprint: {provenance.evaluation_fingerprint}")
    typer.echo(f"Git SHA: {provenance.git_sha} ({'dirty' if provenance.dirty else 'clean'} worktree)")
    typer.echo(f"Source SHA-256: {provenance.source_sha256}")
    semantics = provenance.semantics
    typer.echo(f"Semantics: {semantics.semantics_version}")
    for key, digest in asdict(semantics).items():
        if key != "semantics_version":
            typer.echo(f"  {key}: {digest}")
    typer.echo(f"Fetched at: {_timestamp(provenance.fetched_at)} | Expires at: {_timestamp(provenance.expires_at)}")
    endpoints = _terminal_text(", ".join(provenance.coingecko_endpoints)) or "none recorded"
    completeness = " (archive endpoint history incomplete)" if not provenance.coingecko_endpoints_complete else ""
    typer.echo(f"Cohort CoinGecko endpoints: {endpoints}{completeness}")
    typer.echo(f"CoinGecko calls this run: {provenance.coingecko_calls}")
    anchor = _terminal_text(provenance.journal_anchor)
    if provenance.journal_anchor_reason is not None:
        anchor += f" ({provenance.journal_anchor_reason})"
    typer.echo(f"Journal anchor: {anchor}")
    submitted = provenance.submitted_journal_head
    if submitted is not None:
        typer.echo(f"Submitted journal head: {submitted.entry_hash} ({submitted.entry_count} entries)")
    head = provenance.journal_head
    if head is not None:
        typer.echo(f"Resulting journal head: {head.entry_hash} ({head.entry_count} entries)")


def _print_report(result: RunResult) -> None:
    _print_provenance(result.provenance, result.spec_name)
    if result.provenance.label == "real":
        typer.echo("Powered by CoinGecko API (https://www.coingecko.com/en/api)")
        typer.echo("On-chain data provided by GeckoTerminal")
    typer.echo("Computed by Placebo")
    typer.echo("\nHonesty ladder (net SOL per uncensored attempt)")
    typer.echo(f"{'Step':<24} {'SOL / attempt':>14} {'Attempts':>9} {'Filled':>8} {'Censored':>9}")
    for step in result.ladder.steps:
        label = step.label.replace("_", " ")
        typer.echo(
            f"{label:<24} {_number(step.mean_pnl_sol):>14} {step.attempts:>9} {step.filled:>8} {step.censored:>9}"
        )
    for step in result.ladder.steps:
        assumptions = ", ".join(f"{key}={value} [{source}]" for key, value, source in step.assumptions)
        details = f"{step.label.replace('_', ' ')}: {assumptions}"
        typer.echo(fill(_terminal_text(details), width=110, initial_indent="  ", subsequent_indent="    "))

    costs = result.ladder.cost_sensitivity
    typer.echo(
        f"Cost sensitivity (SOL / attempt): 0x {_number(costs.mean_at_zero)}, "
        f"1x {_number(costs.mean_at_one)}, 2x {_number(costs.mean_at_two)}"
    )
    typer.echo(f"Break-even cost multiple: {_number(costs.break_even_multiple)} ({costs.break_even_status})")
    _print_evidence(result)
    counts = result.counts
    unknown_snapshots = counts.unknown_snapshots if counts.unknown_snapshots is not None else "unavailable"
    typer.echo(
        f"Pools: {counts.pools_with_candles} with candles, {counts.no_trade_pools} without trades, "
        f"{counts.survivors} survivors, unknown snapshots={unknown_snapshots}"
    )
    typer.echo(
        f"Decisions={counts.decisions}, attempts={counts.attempts}, filled={counts.filled}, "
        f"unfilled={counts.unfilled}, slippage rejected={counts.slippage_rejected}, "
        f"written off={counts.written_off}, censored={counts.censored}"
    )


def _print_evidence(result: RunResult) -> None:
    placebo = result.placebo
    anchor = _terminal_text(result.provenance.journal_anchor)
    status = placebo.status or ("no attempts" if placebo.n_attempts == 0 else "ok")
    typer.echo(
        f"\nPlacebo ({placebo.replicates} replicates): p={_number(placebo.p_value)}, "
        f"adjusted p={_number(placebo.adjusted_p_value)} (Šidák, {anchor}) [{status}]"
    )
    if placebo.mde is not None:
        typer.echo(
            f"MDE: {_number(placebo.mde.sol_per_attempt)} SOL / attempt, "
            f"Šidák ({anchor}) {_number(placebo.mde.sidak_sol_per_attempt)} SOL / attempt"
        )
    else:
        typer.echo(f"MDE: {'degenerate null' if placebo.degenerate_null else 'undefined'}")
    typer.echo(f"Collisions: {placebo.collisions} (rate={_number(placebo.collision_rate)})")
    typer.echo(
        f"S17 later matching windows: {placebo.later_matching_attempts}/{placebo.n_attempts} attempts "
        f"({placebo.later_matching_share:.1%})"
    )
    if placebo.strata:
        fallback_count = sum(stratum.used_fallback for stratum in placebo.strata)
        typer.echo(f"S17 strata: {len(placebo.strata)}, full-population fallback in {fallback_count}")
        # The terminal lists fallback strata only; the JSON and demo exports carry every stratum.
        shown = [stratum for stratum in placebo.strata if stratum.used_fallback]
        for stratum in shown[:_MAX_FALLBACK_STRATA_SHOWN]:
            terciles = "/".join(map(str, stratum.tercile_sizes))
            matching = "full-population fallback" if stratum.used_fallback else "tercile matching"
            typer.echo(
                f"  bucket {stratum.launch_bucket} age {stratum.age}: population={stratum.population_size}, "
                f"terciles={terciles}, {matching}, later={stratum.later_matching_attempts}/{stratum.attempts}"
            )
        if len(shown) > _MAX_FALLBACK_STRATA_SHOWN:
            typer.echo(f"  ... {len(shown) - _MAX_FALLBACK_STRATA_SHOWN} more fallback strata in the JSON export")
    if placebo.adjusted_significance_unattainable:
        adjusted = "raw and adjusted" if placebo.raw_significance_unattainable else "adjusted"
        typer.echo(f"Monte Carlo resolution cannot reach 5% {adjusted} significance")

    evidence = result.evidence
    for label, estimate in (("PSR", evidence.psr), (f"DSR [{anchor}]", evidence.dsr)):
        stability = ", unstable moments" if estimate.moments_unstable else ""
        typer.echo(f"{label}={_number(estimate.probability)} ({estimate.status.replace('_', ' ')}{stability})")
    typer.echo(
        f"N={evidence.n_trials}, recomputed={evidence.n_recomputed}, "
        f"N_eff={_number(evidence.n_eff)} ({evidence.n_eff_status.replace('_', ' ')})"
    )
    typer.echo(f"PBO={_number(evidence.pbo.probability)} ({evidence.pbo.status.replace('_', ' ')})")
    if evidence.pbo.qualification is not None:
        typer.echo(f"  {evidence.pbo.qualification}")
    typer.echo(f"Final partial bucket excluded from statistics: {evidence.excluded_partial_bars} bars")
    if evidence.subset_estimate:
        typer.echo(
            f"N_eff and PBO are subset estimates ({evidence.covered_digests} covered digests, "
            f"{evidence.missing_digests} missing)"
        )
    if result.journal is not None:
        for trial in result.journal.entries:
            if trial.reason is not None:
                typer.echo(f"Trial {trial.entry.seq} skipped: {trial.reason.replace('_', ' ')}")
