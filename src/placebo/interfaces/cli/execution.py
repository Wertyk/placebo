"""Measure and publish the modeled entry error against CoinGecko's tape."""

import asyncio
from pathlib import Path
from time import time
from typing import Annotated

import typer

from placebo import bootstrap
from placebo.application.use_cases.check_execution import METRIC, SELECTION
from placebo.domain.errors import PlaceboError
from placebo.interfaces.cli.run import _read_limited, _require_distinct_output, _terminal_text
from placebo.interfaces.execution_report import REPORT_PATH, execution_document, write_execution_report
from placebo.interfaces.http.schemas import MARKET_ATTRIBUTION
from placebo.interfaces.spec_input import MAX_SPEC_BYTES, parse_spec_json

_DEFAULT_SPEC = Path(__file__).resolve().parents[4] / "specs" / "examples" / "control.json"

app = typer.Typer(help=f"Measure {METRIC}.")


@app.command()
def check(  # noqa: PLR0913
    *,
    cohort: Annotated[str, typer.Option(help="Real CoinGecko cohort NPZ path or cached fingerprint.")],
    spec: Annotated[Path, typer.Option(help="Strategy spec JSON (default: age-6 control).")] = _DEFAULT_SPEC,
    sample: Annotated[int, typer.Option(min=1, help="Maximum number of filled entries to sample.")] = 50,
    seed: Annotated[int, typer.Option(help="Seed for sampling without replacement.")] = 0,
    max_calls: Annotated[int, typer.Option(min=1, help="Maximum HTTP attempts, including retries.")] = 200,
    max_rpc: Annotated[
        int | None, typer.Option(min=1, help="Maximum Solana RPC attempts including retries (default: twice --sample).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Derived JSON report destination.")] = REPORT_PATH,
) -> None:
    """Measure bar-open prediction error against the first in-bar buy, amounts verified on-chain."""
    try:
        _require_distinct_output(out, spec, None, cohort)
        strategy = parse_spec_json(_read_limited(spec, MAX_SPEC_BYTES, "spec"))
        identity, result = asyncio.run(
            bootstrap.run_execution_check(
                strategy,
                cohort,
                sample=sample,
                seed=seed,
                max_calls=max_calls,
                max_rpc=max_rpc if max_rpc is not None else 2 * sample,
            )
        )
        write_execution_report(out, execution_document(identity, result, int(time())))
    except (OSError, PlaceboError, ValueError) as error:
        typer.echo(f"Execution check failed: {_terminal_text(str(error))}", err=True)
        raise typer.Exit(1) from None

    summary = result.summary
    typer.echo(summary.denominator)
    typer.echo(SELECTION)
    typer.echo(
        f"{summary.n_no_tape} without a buy, {summary.n_ambiguous} ambiguous, "
        f"{summary.n_incomplete} incomplete tape reads"
    )
    typer.echo(
        f"{summary.n_unreadable} unreadable, {summary.n_undecodable} undecodable, "
        f"{summary.n_token_mismatch} tape token mismatches, {summary.n_rpc_budget_exhausted} skipped at the RPC limit"
    )
    typer.echo(
        f"{result.coingecko_http_attempts} CoinGecko HTTP attempts, {result.rpc_http_attempts} Solana RPC attempts"
    )
    matches = result.tape_sol_matches
    typer.echo(
        f"Tape SOL matches among verified buys, gross {matches.gross}, curve {matches.curve}, "
        f"curve + LP fee {matches.curve_plus_lp_fee}, none {matches.none}"
    )
    typer.echo(METRIC.capitalize())
    if summary.gross_price_error_bp is None:
        typer.echo(summary.message)
    else:
        for label, stats in (
            ("Gross basis", summary.gross_price_error_bp),
            ("Curve basis", summary.curve_price_error_bp),
        ):
            if stats is not None:
                typer.echo(
                    f"{label} median |error| {stats.median_abs_bp:.4g} bp, "
                    f"P90 {stats.p90_abs_bp:.4g} bp, bias {stats.bias_bp:+.4g} bp"
                )
        typer.echo("Gross basis includes modeled versus actual pool fees. Curve basis matches the actual curve input.")
        typer.echo("Trades between the bar open and the first buy, including sells, contribute to the error.")
    for source in MARKET_ATTRIBUTION:
        typer.echo(f"{source.text} ({source.url})")
    typer.echo(f"Wrote {out}")
