"""Commands for the frozen reference and registration manifest."""

import json
import sys
from typing import Annotated

import typer

from placebo.interfaces.registry_provenance import frozen_manifest

app = typer.Typer(help="Work with frozen evaluation semantics.")


@app.command()
def manifest(
    commit: Annotated[str, typer.Option(help="Git revision containing the frozen artifacts.")] = "HEAD",
) -> None:
    """Print the canonical registration manifest from committed Git blobs."""
    try:
        _, digests = frozen_manifest(commit)
    except (OSError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    wire = json.dumps(digests, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode(
        "ascii"
    )
    sys.stdout.buffer.write(wire + b"\n")
