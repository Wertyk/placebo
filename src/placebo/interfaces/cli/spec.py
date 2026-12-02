"""Commands for strategy specifications."""

import sys
from hashlib import sha256
from pathlib import Path

import typer

from placebo.domain.spec.canonical import canonical_bytes
from placebo.domain.spec.errors import SpecError
from placebo.interfaces.spec_input import parse_spec_json

app = typer.Typer(help="Work with strategy specifications.")


@app.command()
def normalize(file: Path) -> None:
    """Print canonical JSON followed by its SHA-256 digest."""
    try:
        wire = canonical_bytes(parse_spec_json(file.read_bytes()))
    except SpecError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
    except OSError as error:
        typer.echo(f"$: {error}", err=True)
        raise typer.Exit(2) from error

    digest = sha256(wire).hexdigest().encode("ascii")
    sys.stdout.buffer.write(wire + b"\n" + digest + b"\n")
