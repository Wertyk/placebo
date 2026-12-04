"""Placebo's command-line application."""

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from placebo import __version__, bootstrap
from placebo.application.use_cases.probe_data import DEFAULT_PAGE_CAP
from placebo.domain.errors import PlaceboError
from placebo.interfaces.cli.cache import app as cache_app
from placebo.interfaces.cli.cohort import app as cohort_app
from placebo.interfaces.cli.cohort import build_cohort
from placebo.interfaces.cli.execution import app as execution_app
from placebo.interfaces.cli.forward import forward
from placebo.interfaces.cli.migrations import app as migrations_app
from placebo.interfaces.cli.registry import app as registry_app
from placebo.interfaces.cli.registry import register
from placebo.interfaces.cli.run import run
from placebo.interfaces.cli.semantics import app as semantics_app
from placebo.interfaces.cli.spec import app as spec_app
from placebo.interfaces.cli.wallet import app as wallet_app

app = typer.Typer()
app.add_typer(cache_app, name="cache")
app.add_typer(cohort_app, name="cohort")
app.add_typer(execution_app, name="execution")
app.add_typer(spec_app, name="spec")
app.add_typer(wallet_app, name="wallet")
app.add_typer(registry_app, name="registry")
app.command("register")(register)
app.command("build-cohort")(build_cohort)
app.command("forward")(forward)
app.command("run")(run)
app.add_typer(migrations_app, name="migrations")
dev = typer.Typer(help="Development tools.")
app.add_typer(dev, name="dev")
app.add_typer(semantics_app, name="semantics")


@app.callback()
def main() -> None:
    """Run Placebo commands."""


@app.command()
def version() -> None:
    """Print the installed Placebo version."""
    typer.echo(__version__)


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1", port: Annotated[int, typer.Option(min=1, max=65535)] = 8000
) -> None:
    """Serve the Placebo web app and registry API."""
    uvicorn.run(
        "placebo.interfaces.http.app:app", host=host, port=port, access_log=False, proxy_headers=False, workers=1
    )


@app.command()
def probe(
    max_calls: Annotated[int, typer.Option(min=2, help="Maximum number of HTTP attempts.")] = 60,
    page_cap: Annotated[
        int, typer.Option(min=1, help="Maximum pages per discovery slice or category.")
    ] = DEFAULT_PAGE_CAP,
    out: Annotated[Path, typer.Option(help="Markdown report destination.")] = Path("docs/data-probe.md"),
) -> None:
    """Measure live Solana market-data coverage."""
    try:
        report = asyncio.run(bootstrap.run_probe(max_calls, page_cap=page_cap))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
    except (PlaceboError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Wrote {out}")


@dev.command()
def scrub(
    source: Path,
    destination: Path,
    request_key: Annotated[str | None, typer.Option(help="Request hash for a SQLite recording under .cache/.")] = None,
) -> None:
    """Scrub a captured JSON response into a synthetic fixture."""
    try:
        bootstrap.scrub_recording(source, destination, request_key=request_key)
    except (PlaceboError, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
