"""Commands for maintaining local market data caches."""

from pathlib import Path
from typing import Annotated

import typer

from placebo.bootstrap import purge_cohort_cache, purge_coingecko_response_cache

app = typer.Typer(help="Maintain local market data caches.")
_DEFAULT_CACHE_DIR = Path(".cache")


@app.command()
def purge(directory: Annotated[Path, typer.Argument(help="Cache directory.")] = _DEFAULT_CACHE_DIR) -> None:
    """Remove expired CoinGecko cohort archives discovered recursively by format and expired API responses."""
    try:
        removed = purge_cohort_cache(directory)
        rows = purge_coingecko_response_cache(directory)
    except OSError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    noun = "archive" if removed == 1 else "archives"
    typer.echo(f"Removed {removed} expired CoinGecko cohort {noun} (discovered recursively by format).")
    if rows:
        responses = "response" if rows == 1 else "responses"
        typer.echo(f"Removed {rows} expired CoinGecko {responses} from the SQLite cache.")
