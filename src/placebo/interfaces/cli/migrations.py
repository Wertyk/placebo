"""Commands for enumerating PumpSwap migrations."""

import json
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import typer

from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.scan_migrations import MigrationScan, scan_migrations
from placebo.bootstrap import solana_migration_source
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH, Migration

app = typer.Typer(help="Enumerate canonical PumpSwap pool migrations.")


@app.command()
def scan(
    start: Annotated[str, typer.Option("--from", help="Inclusive ISO 8601 UTC start.")],
    end: Annotated[str, typer.Option("--to", help="Exclusive ISO 8601 UTC end.")],
    out: Annotated[Path | None, typer.Option(help="JSONL path. The genesis hash is appended to the filename.")] = None,
    authority: Annotated[
        list[str] | None,
        typer.Option("--authority", metavar="PUBKEY", help="Additional historical authority, repeatable."),
    ] = None,
    allow_partial: Annotated[
        bool, typer.Option(help="Write results with an unfinalized tail or unresolved boundary times.")
    ] = False,
) -> None:
    """Scan finalized Solana transactions and write one JSONL record per pool."""
    lower = _utc_bound(start, "--from")
    upper = _utc_bound(end, "--to")
    if lower >= upper:
        raise typer.BadParameter("--to must be later than --from")
    out = out or Path("data/migrations") / f"{lower:%Y%m%dT%H%M%S.%fZ}_{upper:%Y%m%dT%H%M%S.%fZ}.jsonl"
    if not out.stem.endswith(f"_{MAINNET_GENESIS_HASH}"):
        out = out.with_name(f"{out.stem}_{MAINNET_GENESIS_HASH}{out.suffix or '.jsonl'}")

    started = time.monotonic()
    try:
        with solana_migration_source() as source:
            result = scan_migrations(source, lower, upper, additional_authorities=tuple(authority or ()))
        boundary_gap = result.unconfirmed_boundary_slots or result.conflicting_block_times
        write_output = (result.uncovered_tail_start is None and not boundary_gap) or allow_partial
        if write_output:
            _write_jsonl(out, result.pools)
    except (OnchainReadError, OSError) as exc:
        typer.echo(f"Migration scan failed: {exc}", err=True)
        raise typer.Exit(1) from None

    _print_summary(result, out if write_output else None, upper, time.monotonic() - started)
    if not write_output:
        raise typer.Exit(1)


def _print_summary(result: MigrationScan, out: Path | None, end: datetime, elapsed: float) -> None:
    mayhem = sum(pool.mode == "mayhem" for pool in result.pools)
    mode_counts = f"standard={len(result.pools) - mayhem}, mayhem={mayhem}"
    if out is None:
        typer.echo(f"Found {len(result.pools)} pools ({mode_counts}). Use --allow-partial to write partial results.")
    else:
        typer.echo(f"Wrote {len(result.pools)} pools to {out} ({mode_counts})")
    typer.echo(
        f"Coverage gaps: null transactions={result.null_transactions}, "
        f"missing block times={result.missing_block_times}, conflicting block times={result.conflicting_block_times}, "
        f"unconfirmed boundary slots={result.unconfirmed_boundary_slots}, decode failures={result.decode_failures}"
    )
    if result.uncovered_tail_start is not None:
        typer.echo(
            f"Coverage gap: unverified finalized tail [{_format_utc(result.uncovered_tail_start)}, {_format_utc(end)})"
        )
    _print_authority_history(result)
    typer.echo(f"Skipped non-WSOL pools={result.non_wsol_pools}, duplicate pools={result.duplicate_pools}")
    for authority in result.uncovered_authorities:
        typer.echo(f"Coverage gap: signature index for {authority} exhausted before reaching --from.")
    typer.echo(
        f"RPC calls={result.rpc_calls}, boundary RPC calls={result.boundary_rpc_calls}, "
        f"monotonicity fallbacks={result.monotonicity_fallbacks}, elapsed={elapsed:.2f}s"
    )


def _print_authority_history(scan: MigrationScan) -> None:
    typer.echo(f"Withdrawal authorities scanned: {', '.join(scan.authorities)}")
    typer.echo(f"authority_history_verified={int(scan.authority_history_verified)}")
    if not scan.authority_history_verified:
        typer.echo("WARNING: Withdrawal authority history for this window is unverified.", err=True)


def _utc_bound(value: str, flag: str) -> datetime:
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter("use an ISO 8601 timestamp with a UTC offset", param_hint=flag) from None
    if result.utcoffset() != timedelta(0):
        raise typer.BadParameter("use a timezone-aware UTC timestamp", param_hint=flag)
    return result


def _write_jsonl(path: Path, pools: tuple[Migration, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for pool in pools:
                record = asdict(pool)
                record["block_time"] = _format_utc(pool.block_time)
                record["genesis_hash"] = MAINNET_GENESIS_HASH
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _format_utc(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")
