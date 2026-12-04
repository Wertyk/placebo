"""Measure and publish the modeled entry error against CoinGecko's tape."""

import asyncio
from pathlib import Path
from time import time
from typing import Annotated

import typer

from placebo import bootstrap
from placebo.application.use_cases.check_execution import DEFAULT_CALIBRATE, METRIC, SELECTION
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
    calibrate: Annotated[
        int, typer.Option(min=1, max=DEFAULT_CALIBRATE, help="Finalized buys to read for tape fee calibration.")
    ] = DEFAULT_CALIBRATE,
    out: Annotated[Path, typer.Option(help="Derived JSON report destination.")] = REPORT_PATH,
) -> None:
    """Measure bar-open prediction error against the first in-bar buy."""
    try:
        _require_distinct_output(out, spec, None, cohort)
        strategy = parse_spec_json(_read_limited(spec, MAX_SPEC_BYTES, "spec"))
        identity, result = asyncio.run(
            bootstrap.run_execution_check(
                strategy, cohort, sample=sample, seed=seed, max_calls=max_calls, calibrate=calibrate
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
        f"{summary.n_ambiguous} ambiguous, {summary.n_incomplete} incomplete, "
        f"{result.coingecko_http_attempts} CoinGecko HTTP attempts"
    )
    calibration = result.calibration
    convention = calibration.convention.replace("_", " ") if calibration.convention is not None else "unresolved"
    typer.echo(f"Tape fee calibration {convention} ({calibration.n_matched} matched of {calibration.n_read} read)")
    metric = summary.bar_open_vs_first_in_bar_buy_error_bp
    if metric is None:
        typer.echo(summary.message)
    else:
        typer.echo(
            f"{METRIC.capitalize()} — median |error| {metric.median_abs_bp:.4g} bp, "
            f"P90 {metric.p90_abs_bp:.4g} bp, bias {metric.bias_bp:+.4g} bp"
        )
        typer.echo("Trades between the bar open and the first buy, including sells, contribute to the error.")
    for source in MARKET_ATTRIBUTION:
        typer.echo(f"{source.text} ({source.url})")
    typer.echo(f"Wrote {out}")
