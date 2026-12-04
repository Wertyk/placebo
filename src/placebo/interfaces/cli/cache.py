"""Commands for maintaining local market data caches."""

from pathlib import Path
from typing import Annotated

import typer

from placebo.bootstrap import cache_directory, purge_market_cache

app = typer.Typer(help="Maintain local market data caches.")


@app.command()
def purge(
    directory: Annotated[Path | None, typer.Argument(help="Cache directory (default .cache).")] = None,
    all_ages: Annotated[bool, typer.Option("--all", help="Remove CoinGecko data regardless of age.")] = False,
) -> None:
    """Remove expired CoinGecko cohort archives discovered recursively by format and expired API responses."""
    try:
        removed, rows = purge_market_cache(directory or cache_directory(), all_ages=all_ages)
    except OSError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    noun = "archive" if removed == 1 else "archives"
    age = "" if all_ages else "expired "
    typer.echo(f"Removed {removed} {age}CoinGecko cohort {noun} (discovered recursively by format).")
    if rows:
        responses = "response" if rows == 1 else "responses"
        typer.echo(f"Removed {rows} {age}CoinGecko {responses} from the SQLite cache.")
