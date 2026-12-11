"""Build and publish a historical cohort locally."""

import asyncio
import logging
import signal
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from typing import Annotated

import typer

from placebo import bootstrap
from placebo.application.ports_onchain import OnchainReadError
from placebo.application.use_cases.build_cohort import DEFAULT_MAX_CALLS, CohortCoverage, CohortWindow, ListingCoverage
from placebo.domain.errors import PlaceboError
from placebo.interfaces.cli.migrations import _format_utc, _print_authority_history, _utc_bound
from placebo.interfaces.cli.run import _terminal_text

app = typer.Typer(help="Maintain the daily PumpSwap cohort.")


@app.command()
def refresh(
    once: Annotated[bool, typer.Option(help="Purge and check the refresh schedule once, then exit.")] = False,
    reset_budget: Annotated[bool, typer.Option(help="Clear the persisted refresh budget and quota hold.")] = False,
) -> None:
    """Keep the lab supplied with unexpired CoinGecko cohorts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    http_log = logging.getLogger("httpx")
    previous_level = http_log.level
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        http_log.setLevel(logging.WARNING)
        if reset_budget:
            bootstrap.reset_cohort_refresh_budget()
            if not once:
                return
        succeeded = bootstrap.run_cohort_refresh(once=once)
    except KeyboardInterrupt:
        return
    except Exception as error:
        logging.error("Cohort refresher stopped (%s)", type(error).__name__)
        raise typer.Exit(1) from None
    finally:
        http_log.setLevel(previous_level)
        signal.signal(signal.SIGTERM, previous)
    if not succeeded:
        raise typer.Exit(1)


def build_cohort(
    start: Annotated[str, typer.Option("--from", help="Inclusive migration time (ISO 8601 UTC).")],
    end: Annotated[str, typer.Option("--to", help="Exclusive migration time (ISO 8601 UTC).")],
    cutoff: Annotated[
        str | None,
        typer.Option(help="Common five-minute cutoff (default --to + 48h15m, rounded up, max 150 days after --from)."),
    ] = None,
    max_calls: Annotated[int, typer.Option(min=1, help="Maximum CoinGecko HTTP attempts, including retries.")] = (
        DEFAULT_MAX_CALLS
    ),
    authority: Annotated[
        list[str] | None,
        typer.Option("--authority", metavar="PUBKEY", help="Additional historical authority, repeatable."),
    ] = None,
) -> None:
    """Build a PumpSwap graduate cohort using finalized Solana migrations."""
    window = CohortWindow(
        _utc_bound(start, "--from"), _utc_bound(end, "--to"), _utc_bound(cutoff, "--cutoff") if cutoff else None
    )
    started = time.monotonic()
    try:
        result = asyncio.run(
            bootstrap.run_cohort_build(
                window,
                max_calls=max_calls,
                additional_authorities=tuple(authority or ()),
                progress=partial(_candle_progress, max_calls=max_calls),
                scan_progress=_scan_progress,
            )
        )
        _print_coverage(window, result.report, max_calls)
        if result.cohort is None:
            typer.echo(
                "Cohort publication requires complete chain, candle and listing coverage and a source origin.", err=True
            )
            raise typer.Exit(1)
        path = bootstrap.save_built_cohort(result.cohort)
    except (OnchainReadError, OSError, PlaceboError, ValueError) as exc:
        typer.echo(f"Cohort build failed: {exc}", err=True)
        raise typer.Exit(1) from None
    finally:
        typer.echo(f"Elapsed={time.monotonic() - started:.2f}s")
    cohort = result.cohort
    threshold = int(cohort.provenance.params["survivor_volume_24h_usd"])
    unknown = len(result.report.snapshot_missing_pool_ids)
    survivors = int(cohort.alive_now.sum())
    others = len(cohort.pool_ids) - survivors - unknown
    typer.echo(
        f"Survivor snapshot (24h volume >= ${threshold:,}): survivors={survivors}, others={others}, unknown={unknown}"
    )
    typer.echo(f"Wrote {path}")


def _print_coverage(window: CohortWindow, report: CohortCoverage, max_calls: int) -> None:
    scan = report.scan
    mayhem = sum(pool.mode == "mayhem" for pool in scan.pools)
    snapshots = "" if window.forward else f", unknown snapshots={len(report.snapshot_missing_pool_ids)}"
    typer.echo(
        f"Migration window [{window.start.isoformat()}, {window.end.isoformat()}); cutoff={window.t_end.isoformat()}"
    )
    typer.echo(
        f"Census: migrations={len(scan.pools)} (standard={len(scan.pools) - mayhem}, mayhem={mayhem}), "
        f"with candles={len(report.candle_pool_ids)}, no trade={len(report.no_trade_pool_ids)}, "
        f"candle gaps={len(report.candle_gaps)}{snapshots}"
    )
    _print_excluded(report.coingecko_unindexed_pool_ids)
    if report.exclusion_gap is not None:
        typer.echo(f"Coverage gap: {report.exclusion_gap}")
    typer.echo(
        f"Chain coverage: reached start={scan.reached_start_boundary}, "
        f"uncovered tail={scan.uncovered_tail_start}, null transactions={scan.null_transactions}, "
        f"missing block times={scan.missing_block_times}, conflicting block times={scan.conflicting_block_times}, "
        f"unconfirmed boundary slots={scan.unconfirmed_boundary_slots}, "
        f"decode failures={scan.decode_failures}, "
        f"listing discrepancies={len(report.chain_gaps)}"
    )
    _print_authority_history(scan)
    if scan.uncovered_authorities:
        typer.echo(f"Signature index incomplete for: {', '.join(scan.uncovered_authorities)}")
    for gap in report.chain_gaps:
        typer.echo(f"Chain gap {gap.reason}: {gap.pool_id}")
    for reason, count in sorted(Counter(gap.reason for gap in report.candle_gaps).items()):
        ids = ", ".join(gap.pool_id for gap in report.candle_gaps if gap.reason == reason)
        typer.echo(f"Candle gap {reason} ({count}): {ids}")
    listing = report.listing
    _print_listing_coverage(listing)
    for label, details in (
        ("CoinGecko only", listing.coingecko_only),
        ("Chain only", listing.chain_only),
        ("Unverified", listing.unverified),
        ("Resolved outside window", listing.resolved_outside_window),
        ("Listing gaps", listing.gaps),
        ("Unknown snapshots", report.snapshot_missing_pool_ids),
    ):
        if details:
            typer.echo(f"{label}: {', '.join(details)}")
    _print_attempts(report, max_calls)


def _print_listing_coverage(listing: ListingCoverage) -> None:
    typer.echo(
        f"Listing cross-check: canonical={listing.canonical_count}, CoinGecko only={len(listing.coingecko_only)}, "
        f"chain only={len(listing.chain_only)}, unverified={len(listing.unverified)}, "
        f"rejected noncanonical={listing.rejected_noncanonical_count}, "
        f"resolved outside window={len(listing.resolved_outside_window)}, listing gaps={len(listing.gaps)}, "
        f"slice retries={listing.slice_retries}, tolerated boundary ties={listing.tolerated_boundary_ties}"
    )


def _print_excluded(pool_ids: tuple[str, ...]) -> None:
    if pool_ids:
        ids = ", ".join(map(_terminal_text, pool_ids))
        typer.echo(f"Excluded: {len(pool_ids)} migrations not indexed by CoinGecko (HTTP 404): {ids}")


def _print_attempts(report: CohortCoverage, max_calls: int) -> None:
    typer.echo(f"Candle retry pass: retried={report.candle_retried}, recovered={report.candle_recovered}")
    typer.echo(
        f"CoinGecko HTTP attempts={report.api_calls}/{max_calls}, Solana RPC attempts={report.rpc_calls}, "
        f"earliest CoinGecko origin={report.acquired_at_unix}"
    )
    if report.coingecko_endpoint_calls:
        calls = ", ".join(f"{endpoint}={count}" for endpoint, count in report.coingecko_endpoint_calls)
        typer.echo(f"CoinGecko HTTP attempts by endpoint: {calls}")


def _print_progress(message: str) -> None:
    typer.echo(f"{datetime.now(UTC):%H:%M:%SZ} {message}", err=True)


def _scan_progress(scanned_to: datetime | None, attempts: int) -> None:
    bound = _format_utc(scanned_to) if scanned_to is not None else "unknown"
    _print_progress(f"Migration scan down to {bound} | Solana RPC attempts={attempts:,}")


def _candle_progress(done: int, total: int, attempts: int, *, max_calls: int) -> None:
    _print_progress(f"Candles {done:,}/{total:,} pools | CoinGecko HTTP attempts={attempts:,}/{max_calls:,}")
