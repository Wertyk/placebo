"""Commands for maintaining the cohort cache."""

from pathlib import Path
from typing import Annotated

import typer

from placebo.bootstrap import purge_cohort_cache

app = typer.Typer(help="Maintain the local cohort cache.")
_DEFAULT_CACHE_DIR = Path(".cache")


@app.command()
def purge(directory: Annotated[Path, typer.Argument(help="Cache directory.")] = _DEFAULT_CACHE_DIR) -> None:
    """Remove CoinGecko cohort archives past their 24-hour acquisition deadline."""
    try:
        removed = purge_cohort_cache(directory)
    except OSError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    typer.echo(f"Removed {removed} expired CoinGecko cohort archive(s).")
