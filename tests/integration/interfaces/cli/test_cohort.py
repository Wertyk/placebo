from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import CohortBuild, CohortCoverage, CohortWindow, ListingCoverage
from placebo.application.use_cases.scan_migrations import MigrationScan
from placebo.interfaces.cli.main import app


def test_build_cohort_forwards_authorities_and_prints_rejection_census(monkeypatch: pytest.MonkeyPatch) -> None:
    async def build(window: CohortWindow, *, max_calls: int, additional_authorities: tuple[str, ...]) -> CohortBuild:
        assert additional_authorities == ("first", "second")
        scan = MigrationScan((), 1, 0, 0, 0, 0, 0, True, ("current", *additional_authorities), None, ())
        return CohortBuild(
            None,
            CohortCoverage(scan, (), (), (), (), (), ListingCoverage((), (), (), (), 0, 2, ()), 2, 1, None),
        )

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
    assert "Census: migrations=0" in result.output
