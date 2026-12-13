"""Evaluate and optionally publish a registered forward batch."""

import asyncio
from functools import partial
from pathlib import Path
from time import time
from typing import Annotated

import typer

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.build_cohort import CohortWindow
from placebo.application.use_cases.forward_evaluate import (
    DEFAULT_MAX_CALLS,
    ForwardCohortError,
    ForwardPorts,
    ForwardResult,
    ForwardSpec,
    forward_evaluate,
)
from placebo.application.use_cases.run_strategy import LoadedCohort
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.semantics.version import PLACEBO_COLLISION_STATUS
from placebo.domain.spec.model import StrategySpec
from placebo.interfaces.cli.cohort import (
    _candle_progress,
    _print_attempts,
    _print_coverage,
    _print_excluded,
    _print_listing_coverage,
    _scan_progress,
)
from placebo.interfaces.cli.migrations import _utc_bound
from placebo.interfaces.cli.run import _number, _terminal_text, _timestamp
from placebo.interfaces.published_forward import publish_forward
from placebo.interfaces.published_registry import batch_filename, parse_payload
from placebo.interfaces.registry_provenance import verify_provenance
from placebo.interfaces.spec_input import parse_spec_json


def forward(  # noqa: PLR0913
    batch: str,
    *,
    as_of: Annotated[
        str | None, typer.Option(help="Observation time in ISO 8601 UTC. Defaults to now minus 15 min.")
    ] = None,
    cohort: Annotated[str | None, typer.Option(help="Reuse an unexpired matching cohort fingerprint.")] = None,
    max_calls: Annotated[
        int, typer.Option(min=1, help="Maximum CoinGecko HTTP attempts, including retries.")
    ] = DEFAULT_MAX_CALLS,
    publish: Annotated[bool, typer.Option(help="Publish aggregate JSON in registry/forward/.")] = False,
    authority: Annotated[
        list[str] | None,
        typer.Option("--authority", metavar="PUBKEY", help="Additional historical authority, repeatable."),
    ] = None,
    candle_concurrency: Annotated[int, typer.Option(min=1, max=64, help="Maximum concurrent pool candle reads.")] = 8,
) -> None:
    """Evaluate every spec in an authoritative finalized batch."""
    try:
        filename = batch_filename(batch)
        raw = (Path("registry") / filename).read_bytes()
        if parse_payload(raw).batch != batch:
            raise ValueError("The published payload's batch does not match the filename.")
        observed = _observation_time(as_of) if as_of is not None else None
        if publish and bootstrap.read_forward_build_info().dirty:
            raise ValueError("Cannot publish a forward result from a dirty checkout.")
        additional_authorities = tuple(authority or ())

        async def acquire(window: CohortWindow) -> LoadedCohort:
            built = await bootstrap.run_cohort_build(
                window,
                max_calls=max_calls,
                additional_authorities=additional_authorities,
                candle_concurrency=candle_concurrency,
                progress=partial(_candle_progress, max_calls=max_calls),
                scan_progress=_scan_progress,
            )
            if built.report.scan.uncovered_authorities:
                _print_coverage(window, built.report, max_calls)
                uncovered = ", ".join(built.report.scan.uncovered_authorities)
                raise ForwardCohortError(f"Forward cohort has uncovered withdraw authorities: {uncovered}")
            if built.cohort is None:
                _print_coverage(window, built.report, max_calls)
                raise ForwardCohortError("Forward cohort requires complete chain, candle and listing coverage.")
            _print_listing_coverage(built.report.listing)
            _print_attempts(built.report, max_calls)
            typer.echo(f"Wrote {bootstrap.save_built_cohort(built.cohort)}")
            return bootstrap.describe_run_cohort(built.cohort)

        with bootstrap.solana_registry_chain() as chain:
            ports = ForwardPorts(
                chain, _verified_specs, acquire, bootstrap.load_run_cohort, bootstrap.read_forward_build_info, time
            )
            result = asyncio.run(
                forward_evaluate(
                    raw,
                    ports,
                    as_of=observed,
                    cohort_fingerprint=cohort,
                    for_publication=publish,
                    additional_authorities=additional_authorities,
                )
            )
        if cohort is not None:
            typer.echo("CoinGecko HTTP attempts=0 (reused cohort)")
        _print_result(result)
        if publish:
            if bootstrap.read_forward_build_info() != result.provenance:
                raise ValueError("The checkout changed during evaluation. Run again from a clean checkout.")
            path = Path("registry/forward") / filename
            publish_forward(path, result)
            typer.echo(f"Published {path}")
    except (OnchainReadError, OSError, ValueError) as error:
        typer.echo(f"Forward evaluation failed: {_terminal_text(str(error))}", err=True)
        raise typer.Exit(1) from None


def _observation_time(value: str) -> int:
    stamp = _utc_bound(value, "--as-of")
    if stamp.microsecond:
        raise typer.BadParameter("use whole Unix seconds", param_hint="--as-of")
    return int(stamp.timestamp())


def _verified_specs(payload: RegistrationPayload) -> dict[str, StrategySpec]:
    checkout = Path(__file__).resolve().parents[4]
    blobs = verify_provenance(payload, cwd=checkout, original_blobs=True)
    return {digest: parse_spec_json(raw.encode("utf-8")) for digest, raw in blobs.items()}


def _print_result(result: ForwardResult) -> None:
    typer.echo(
        f"{_terminal_text(result.batch)} | {result.status.title()} | "
        f"as of {_timestamp(result.as_of)} | report_at {_timestamp(result.report_at)}"
    )
    if result.status == "provisional":
        typer.echo("Provisional — the verdict is fixed at report_at")
    cohort = result.cohort
    typer.echo(
        f"Migrations ({_timestamp(cohort.migration_start_unix)}, {_timestamp(cohort.migration_end_unix)}), "
        f"grid start {_timestamp(cohort.t0_unix)}, cutoff {_timestamp(result.cutoff_unix)}"
    )
    typer.echo(
        f"Cohort {cohort.fingerprint} | {cohort.pools_with_candles} pools with candles | "
        f"{cohort.no_trade_pools} no-trade pools"
    )
    _print_excluded(cohort.coingecko_unindexed_pool_ids)
    typer.echo(f"Scanned withdraw authorities: {', '.join(map(_terminal_text, cohort.withdraw_authorities))}")
    typer.echo(f"CoinGecko endpoints used: {', '.join(cohort.coingecko_endpoints) or 'none'}")
    typer.echo(
        f"Strategy | Status | Decisions | Attempts | Censored | Mean net return | p | Adjusted p (N={result.n_trials})"
        " | MDE | Warnings"
    )
    for row in result.specs:
        typer.echo(_row_text(row))
    if result.status == "final":
        for row in result.specs:
            if row.verdict is not None:
                typer.echo(f"{_terminal_text(row.name or row.spec_sha256)} — {row.verdict.text}")
    typer.echo("Powered by CoinGecko API (https://www.coingecko.com/en/api)")


def _row_text(row: ForwardSpec) -> str:
    warnings = []
    if row.low_trades:
        warnings.append("fewer than 30 uncensored attempts")
    if row.unreliable:
        warnings.append(PLACEBO_COLLISION_STATUS)
    if row.fallback_attempts:
        warnings.append(f"Fallback: {row.fallback_attempts:,} attempts")
    counts = row.counts
    if counts is not None and counts.attempts == 0 < counts.decisions:
        warnings.append(f"All {counts.decisions:,} decisions are still open at the cutoff (censored)")
    if row.reason:
        warnings.append(row.reason)
    fields = (
        row.name or row.spec_sha256,
        row.status,
        str(counts.decisions) if counts else "—",
        str(counts.attempts) if counts else "—",
        str(counts.censored) if counts else "—",
        f"{row.realistic_mean_net_return:+.2%}" if row.realistic_mean_net_return is not None else "—",
        _number(row.p_value),
        _number(row.adjusted_p_value),
        f"{row.sidak_fraction_of_notional:.2%}" if row.sidak_fraction_of_notional is not None else "—",
        ", ".join(warnings) or "—",
    )
    return " | ".join(map(_terminal_text, fields))
