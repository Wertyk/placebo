import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import CandleProgress, CohortBuild, CohortWindow
from placebo.application.use_cases.scan_migrations import ScanProgress
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.universe.migration import WSOL_MINT
from placebo.infrastructure import git_provenance
from placebo.interfaces.cli import forward as forward_cli
from placebo.interfaces.cli.main import app
from placebo.interfaces.published_forward import parse_forward
from placebo.interfaces.spec_input import parse_spec_json
from tests.application.use_cases.test_build_cohort import Market, Source, run
from tests.application.use_cases.test_forward_evaluate import NOW, REPORT, T0, T_END, Chain, Harness


@pytest.mark.parametrize(
    ("builder", "requested", "error"),
    [
        ("matching", (), None),
        ("dirty", (), "dirty builder"),
        ("different", (), "builder source_sha256"),
        pytest.param("matching", ("authority",), None, id="requested-authority-present"),
        pytest.param(
            "matching",
            ("authority", "former-authority"),
            "missing requested withdraw authorities: former-authority",
            id="requested-authority-missing",
        ),
    ],
)
def test_forward_cli_reuses_archive_and_publishes_all_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builder: str, requested: tuple[str, ...], error: str | None
) -> None:
    harness = Harness()
    harness.pools = 29
    harness.no_trade_pool_ids = tuple(f"no-trade-{i:02d}" for i in range(70))
    harness.unindexed_pool_ids = (WSOL_MINT,)
    harness.builder_dirty = builder == "dirty"
    if builder == "different":
        harness.builder_sha = "e" * 64
    root = tmp_path / "registry"
    root.mkdir()
    batch = harness.payload.batch
    (root / f"{batch}.json").write_bytes(harness.payload.canonical_bytes())

    @contextmanager
    def registry_chain() -> Generator[Chain]:
        yield harness.chain

    async def no_market(*args: object, **kwargs: object) -> None:
        pytest.fail("archive reuse must not acquire market data")

    monkeypatch.setattr(bootstrap, "solana_registry_chain", registry_chain)
    monkeypatch.setattr(bootstrap, "load_run_cohort", harness.load)
    monkeypatch.setattr(bootstrap, "read_forward_build_info", lambda: harness.info)
    monkeypatch.setattr(bootstrap, "run_cohort_build", no_market)
    monkeypatch.setattr(forward_cli, "_verified_specs", harness.preimages)
    monkeypatch.setattr(forward_cli, "time", lambda: NOW)
    as_of = datetime.fromtimestamp(REPORT - 1, UTC).isoformat()
    fingerprint = harness.make_cohort(T_END).cohort.provenance.fingerprint
    args = ["forward", batch, "--as-of", as_of, "--cohort", fingerprint, "--publish"]
    for authority in requested:
        args.extend(["--authority", authority])
    completed = CliRunner().invoke(app, args)

    if error is not None:
        assert completed.exit_code == 1, completed.output
        assert error in completed.stderr
        assert not (root / "forward").exists()
        return
    assert completed.exit_code == 0, completed.output
    assert "Scanned withdraw authorities: authority" in completed.output
    assert "survivors" not in completed.output
    assert "Provisional — the verdict is fixed at report_at" in completed.output
    assert "Adjusted p (N=54)" in completed.output
    assert "CoinGecko HTTP attempts=0 (reused cohort)" in completed.output
    assert "Powered by CoinGecko API" in completed.output
    assert "Fallback: 29 attempts" in completed.output
    assert f"Excluded: 1 migrations not indexed by CoinGecko (HTTP 404): {WSOL_MINT}" in completed.stdout.splitlines()
    assert all(spec.name and spec.name in completed.output for spec in harness.specs.values())
    published = parse_forward((root / "forward" / f"{batch}.json").read_bytes())
    assert published.status == "provisional"
    assert tuple(row.spec_sha256 for row in published.specs) == harness.payload.specs
    assert all(row.verdict is None for row in published.specs)
    assert published.cohort.withdraw_authorities == ["authority"]
    assert published.cohort.builder.source_sha256 == harness.builder_sha
    assert published.cohort.coingecko_unindexed_pool_ids == [WSOL_MINT]
    assert published.cohort.coingecko_unindexed_pool_count == 1


def test_forward_resolves_real_batch_1_names_and_digests() -> None:
    root = Path(__file__).resolve().parents[4]
    payload = RegistrationPayload.from_json((root / "registry/batch-1.json").read_bytes())
    preimages = forward_cli._verified_specs(payload)
    expected = {}
    for path in (root / "specs/examples").glob("*.json"):
        spec = parse_spec_json(path.read_bytes())
        if (digest := spec_sha256(spec)) in payload.specs:
            expected[digest] = spec.name
    assert set(expected.values()) == {
        "grad-age-6-control",
        "grad-vol-spike",
        "grad-dip-buy",
        "grad-launch-momentum",
    }
    assert {digest: spec.name for digest, spec in preimages.items()} == expected
    assert all(spec_sha256(spec) == digest for digest, spec in preimages.items())


def test_forward_passes_repeatable_authorities_and_blocks_uncovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness()
    root = tmp_path / "registry"
    root.mkdir()
    (root / f"{harness.payload.batch}.json").write_bytes(harness.payload.canonical_bytes())

    @contextmanager
    def registry_chain() -> Generator[Chain]:
        yield harness.chain

    uncovered = run(Source(()), Market()).report

    async def acquire(
        window: CohortWindow,
        *,
        additional_authorities: tuple[str, ...],
        scan_progress: ScanProgress,
        progress: CandleProgress,
        **_: object,
    ) -> CohortBuild:
        assert window.registration is not None
        assert additional_authorities == ("former-a", "former-b")
        scan_progress(window.start, 526)
        progress(123, 123, 456)
        return CohortBuild(
            harness.make_cohort(T_END).cohort,
            replace(uncovered, scan=replace(uncovered.scan, uncovered_authorities=("former-a",))),
        )

    monkeypatch.setattr(bootstrap, "solana_registry_chain", registry_chain)
    monkeypatch.setattr(bootstrap, "read_forward_build_info", lambda: harness.info)
    monkeypatch.setattr(bootstrap, "run_cohort_build", acquire)
    monkeypatch.setattr(forward_cli, "_verified_specs", harness.preimages)
    monkeypatch.setattr(forward_cli, "time", lambda: NOW)
    completed = CliRunner().invoke(
        app,
        [
            "forward",
            harness.payload.batch,
            "--as-of",
            datetime.fromtimestamp(REPORT, UTC).isoformat(),
            "--authority",
            "former-a",
            "--authority",
            "former-b",
            "--publish",
        ],
    )
    assert completed.exit_code == 1
    assert "uncovered" in completed.output.lower()
    assert "former-a" in completed.output
    lines = completed.stderr.splitlines()
    stamp = r"\d{2}:\d{2}:\d{2}Z"
    assert re.fullmatch(rf"{stamp} Migration scan down to .*Z \| Solana RPC attempts=526", lines[0])
    assert re.fullmatch(rf"{stamp} Candles 123/123 pools \| CoinGecko HTTP attempts=456/40,000", lines[1])
    assert not (root / "forward").exists()


def test_forward_dirty_ignores_only_forward_output_directory(tmp_path: Path) -> None:
    assert git_provenance._git("init", cwd=tmp_path).returncode == 0
    forward = tmp_path / "registry/forward"
    forward.mkdir(parents=True)
    (forward / "batch-1.json").write_text("{}")
    assert not git_provenance.forward_worktree_dirty(cwd=tmp_path)
    assert git_provenance._git("add", "registry/forward/batch-1.json", cwd=tmp_path).returncode == 0
    assert not git_provenance.forward_worktree_dirty(cwd=tmp_path)
    (tmp_path / "registry/forward-extra").write_text("outside publication directory")
    assert git_provenance.forward_worktree_dirty(cwd=tmp_path)


def test_forward_cli_reports_open_decisions() -> None:
    harness = Harness()
    result = harness.run(as_of=T0 + 9 * 300)
    censored = next(row for row in result.specs if row.status == "censored")
    row = forward_cli._row_text(censored)
    assert "| censored | 30 | 0 | 30 |" in row
    assert "All 30 decisions are still open at the cutoff (censored)" in row
