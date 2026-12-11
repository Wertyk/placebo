from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import (
    CandleProgress,
    CohortBuild,
    CohortCoverage,
    CohortWindow,
    ListingCoverage,
)
from placebo.application.use_cases.scan_migrations import MigrationScan, ScanProgress
from placebo.domain.cohort.builder import Candle, PoolBars, assemble_cohort
from placebo.domain.cohort.model import Provenance
from placebo.domain.universe.migration import WSOL_MINT, Migration
from placebo.interfaces.cli.main import app


def test_build_cohort_forwards_authorities_and_prints_listing_census(monkeypatch: pytest.MonkeyPatch) -> None:
    async def build(
        window: CohortWindow,
        *,
        max_calls: int,
        additional_authorities: tuple[str, ...],
        progress: CandleProgress,
        scan_progress: ScanProgress,
    ) -> CohortBuild:
        assert additional_authorities == ("first", "second")
        scan = MigrationScan((), 1, 0, 0, 0, 0, 0, True, ("current", *additional_authorities), None, ())
        listing = ListingCoverage((), (), (), (), 0, 2, (), slice_retries=1, tolerated_boundary_ties=2)
        coverage = CohortCoverage(scan, (), (), (), (), (), listing, 2, 1, None, candle_retried=1, candle_recovered=1)
        return CohortBuild(None, coverage)

    def forbidden(*args: object) -> Path:
        pytest.fail("incomplete build tried to publish")

    monkeypatch.setattr(bootstrap, "run_cohort_build", build)
    monkeypatch.setattr(bootstrap, "save_built_cohort", forbidden)
    result = CliRunner().invoke(
        app,
        [
            "build-cohort",
            "--from",
            "2026-12-01T12:00:00Z",
            "--to",
            "2026-12-01T13:00:00Z",
            "--authority",
            "first",
            "--authority",
            "second",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "rejected noncanonical=2" in result.output
    assert "slice retries=1, tolerated boundary ties=2" in result.stdout
    assert "Candle retry pass: retried=1, recovered=1" in result.stdout.splitlines()
    assert "Census: migrations=0" in result.output
    assert "Withdrawal authorities scanned: current, first, second" in result.stdout
    assert "authority_history_verified=0" in result.stdout


def test_build_cohort_prints_survivor_snapshot_census(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def build(window: CohortWindow, **_: object) -> CohortBuild:
        t0 = int(window.t0.timestamp())
        ids = ("survivor", "other", "unknown")
        migrations = tuple(
            Migration(pool, f"mint-{pool}", WSOL_MINT, pool, i, window.start, 1, 1, 6, 9, "standard", "migrate", "a")
            for i, pool in enumerate(ids)
        )
        missing = ("unknown",)
        provenance = Provenance(
            False, "fixture", None, {"survivor_volume_24h_usd": 1_000}, "fixture", snapshot_missing_pool_ids=missing
        )
        rows = tuple(
            PoolBars(pool, {0: Candle(t0, 1, 1, 1, 1, 1)}, pool.pool_address == "survivor") for pool in migrations
        )
        cohort = assemble_cohort(rows, t0_unix=t0, cutoff_unix=int(window.t_end.timestamp()), provenance=provenance)
        scan = MigrationScan(migrations, 1, 0, 0, 0, 0, 0, True, ("current",), None, ())
        listing = ListingCoverage((), (), (), (), len(ids), 0, ())
        return CohortBuild(cohort, CohortCoverage(scan, (), ids, (), (), missing, listing, 2, 1, None))

    monkeypatch.setattr(bootstrap, "run_cohort_build", build)
    monkeypatch.setattr(bootstrap, "save_built_cohort", lambda cohort: tmp_path / "cohort.npz")
    result = CliRunner().invoke(app, ["build-cohort", "--from", "2026-12-01T12:00:00Z", "--to", "2026-12-01T13:00:00Z"])

    assert result.exit_code == 0, result.output
    assert "Survivor snapshot (24h volume >= $1,000): survivors=1, others=1, unknown=1" in result.output.splitlines()
