"""Audit a public Solana wallet against the daily cohort."""

from asyncio import run
from dataclasses import asdict
from json import dumps
from pathlib import Path
from time import time
from typing import Annotated

import typer

from placebo import bootstrap
from placebo.application.use_cases.audit_wallet import MAX_AUDIT_CALLS, validate_wallet_inputs
from placebo.domain.errors import PlaceboError
from placebo.interfaces.http.schemas import MARKET_ATTRIBUTION

app = typer.Typer(help="Audit a Solana wallet's pool selection against a matched placebo.")


@app.command()
def audit(
    address: str,
    *,
    k: Annotated[int, typer.Option(min=1, help="Number of wallets screened.")] = 1,
    cohort: Annotated[str | None, typer.Option(help="Real cohort fingerprint. Defaults to the newest.")] = None,
    max_calls: Annotated[
        int, typer.Option(min=1, max=MAX_AUDIT_CALLS, help="CoinGecko HTTP attempt cap.")
    ] = MAX_AUDIT_CALLS,
    json_path: Annotated[Path | None, typer.Option("--json", help="Write the derived report as JSON.")] = None,
) -> None:
    """Compare a wallet's FIFO rounds to equally timed rounds in sibling pools."""
    try:
        validate_wallet_inputs(address, k)
        directory = bootstrap.cache_directory() / "cohorts"
        selected = bootstrap.select_wallet_cohort(directory, time, cohort)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None
    try:
        report = run(bootstrap.run_wallet_audit(address, k, selected.fingerprint, directory, time, max_calls=max_calls))
        document = {
            **asdict(report),
            "attribution": [source.model_dump() for source in MARKET_ATTRIBUTION],
        }
        encoded = dumps(document, indent=2, allow_nan=False)
        if json_path is not None:
            json_path.write_text(encoded + "\n", encoding="utf-8")
        else:
            typer.echo(encoded)
    except OSError, PlaceboError, ValueError:
        typer.echo("Wallet audit failed. Check CoinGecko access and the cohort's availability.", err=True)
        raise typer.Exit(1) from None
