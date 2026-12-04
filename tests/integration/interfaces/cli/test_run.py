import json
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.run_strategy import JournalAnchor
from placebo.domain.journal.chain import append_entry
from placebo.domain.spec.canonical import spec_sha256
from placebo.infrastructure.storage import npz_cohort_store
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.cli import run as cli_run
from placebo.interfaces.cli.main import app
from placebo.interfaces.spec_input import MAX_SPEC_BYTES, parse_spec_json
from tests.unit.domain.stats.test_placebo import _single_winner_cohort

ROOT = Path(__file__).resolve().parents[4]
CONTROL = ROOT / "specs/examples/control.json"


def test_synthetic_run_prints_label_and_round_trips_full_json(tmp_path: Path) -> None:
    runner = CliRunner()
    seed = 123
    params = SyntheticParams()
    cohort, _ = generate_cohort(params, seed)
    control = parse_spec_json(CONTROL.read_bytes())
    variant_json = json.loads(CONTROL.read_bytes())
    variant_json["exit"]["max_hold_bars"] -= 1
    variant = parse_spec_json(json.dumps(variant_json).encode())
    manifest_cmd = runner.invoke(app, ["semantics", "manifest"])
    assert manifest_cmd.exit_code == 0, manifest_cmd.stderr
    manifest = json.loads(manifest_cmd.stdout)
    control_entry = append_entry(
        None,
        spec_sha256=spec_sha256(control),
        status="ok",
        cohort_fingerprint=cohort.evaluation_fingerprint,
        semantics_hash=manifest["semantics_sha256"],
    )
    variant_entry = append_entry(
        control_entry,
        spec_sha256=spec_sha256(variant),
        status="ok",
        cohort_fingerprint=cohort.evaluation_fingerprint,
        semantics_hash=manifest["semantics_sha256"],
    )
    journal = tmp_path / "journal.json"
    journal.write_text(
        json.dumps(
            {
                "entries": [asdict(control_entry), asdict(variant_entry)],
                "specs": {variant_entry.spec_sha256: variant_json},
                "expected_head": asdict(variant_entry.head),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "result.json"
    args = [
        "run",
        "--spec",
        str(CONTROL),
        "--synthetic-seed",
        str(seed),
        "--journal",
        str(journal),
        "--json",
        str(output),
        "--diagnostic",
        "--replicates",
        "5",
    ]
    completed = runner.invoke(app, args)
    assert completed.exit_code == 0, completed.output
    assert completed.stdout.startswith("SYNTHETIC COHORT")
    assert "N=2, recomputed=2" in completed.stdout
    assert "p=1, adjusted p=1" in completed.stdout
    wire = output.read_text(encoding="utf-8")
    assert "NaN" not in wire
    assert "Infinity" not in wire
    document = json.loads(wire)
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    assert next(iter(document)) == "provenance"

    provenance = document["provenance"]
    assert next(iter(provenance)) == "label"
    assert provenance["label"] == "synthetic"
    assert provenance["semantics"] == manifest
    tail = document["journal"]["entries"][-1]["entry"]
    assert tail["prev_hash"] == variant_entry.entry_hash
    assert tail["spec_sha256"] == control_entry.spec_sha256
    assert provenance["journal_head"] == {
        "entry_count": len(document["journal"]["entries"]),
        "entry_hash": tail["entry_hash"],
    }
    assert provenance["coingecko_calls"] == 0
    assert provenance["fetched_at"] is provenance["expires_at"] is None
    assert provenance["run_id"] in completed.stdout
    assert document["evidence"]["pbo"]["probability"] is None
    assert document["placebo"]["p_value"] == 1
    assert document["journal"]["series"][0]["series"] == document["series"]
    assert document["strategy"]["trades"]
    assert all(field not in wire for field in ("entry_open", "exit_open"))
    assert provenance["journal_anchor"] == "self_reported"
    assert "self_reported" in completed.stdout
    assert "diagnostic — not reportable" in completed.stdout
    assert document["diagnostic"] is provenance["diagnostic"] is True
    assert runner.invoke(app, args).exit_code == 0
    assert output.read_text(encoding="utf-8") == wire


def test_run_by_fingerprint_and_clear_error_for_missing_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cohort, _ = generate_cohort(SyntheticParams(n_pools=4), 12)
    path = bootstrap.save_built_cohort(cohort)
    fingerprint = cohort.provenance.fingerprint
    args = ["run", "--spec", str(CONTROL), "--cohort", fingerprint, "--diagnostic", "--replicates", "2"]
    runner = CliRunner()
    cached = runner.invoke(app, args)
    assert cached.exit_code == 0, cached.output
    assert f"Cohort fingerprint: {fingerprint}" in cached.stdout
    path.unlink()
    missing = runner.invoke(app, args)
    assert missing.exit_code == 1
    assert "cohort archive not found" in missing.stderr


@pytest.mark.parametrize("reference_kind", ["path", "fingerprint", "symlink", "cleanup_failure"])
def test_expired_archive_is_rejected_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference_kind: str
) -> None:
    monkeypatch.chdir(tmp_path)
    cohort, _ = generate_cohort(SyntheticParams(n_pools=4), 12)
    acquired = 1_800_000_000
    cohort = replace(
        cohort,
        provenance=replace(
            cohort.provenance,
            fingerprint="",
            acquired_at_unix=acquired,
            synthetic=False,
            source="solana-mainnet-pump-migrations+coingecko",
            candle_provider="coingecko",
        ),
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    archive = bootstrap.save_built_cohort(cohort)
    reference = str(archive)
    if reference_kind == "fingerprint":
        reference = cohort.provenance.fingerprint
    elif reference_kind == "symlink":
        link = tmp_path / "link.npz"
        link.symlink_to(archive)
        reference = str(link)
    elif reference_kind == "cleanup_failure":

        def lock_file(target: Path) -> Path:
            raise PermissionError("test denial opening archive cleanup lock")

        monkeypatch.setattr(npz_cohort_store, "_lock_file", lock_file)
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 86_401)
    expired = CliRunner().invoke(app, ["run", "--spec", str(CONTROL), "--cohort", reference])
    assert expired.exit_code == 1
    if reference_kind == "cleanup_failure":
        assert "test denial opening archive cleanup lock" in expired.stderr
        assert archive.exists()
    else:
        assert "24-hour ceiling" in expired.stderr
        assert not archive.exists()


def test_json_writer_normalizes_nonfinite_values(tmp_path: Path) -> None:
    destination = tmp_path / "strict.json"
    bootstrap.write_evidence_json(destination, {"nested": (float("nan"), {"value": float("inf")})})
    assert json.loads(destination.read_text(encoding="utf-8")) == {"nested": [None, {"value": None}]}


@pytest.mark.parametrize("output_option", ["--json", "--demo"])
@pytest.mark.parametrize("alias_kind", ["symlink", "case"])
def test_cli_blocks_output_aliases_before_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_option: str,
    alias_kind: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_bytes(CONTROL.read_bytes())
    journal = tmp_path / "journal.json"
    journal.write_text("[]")
    fingerprint = "c" * 64
    cache = tmp_path / ".cache" / "cohorts"
    cache.mkdir(parents=True)
    cohort = cache / f"{fingerprint}.npz"
    cohort.touch()
    monkeypatch.setattr(bootstrap, "run_evidence", lambda *_args, **_kw: pytest.fail("evaluated an unsafe output"))
    inputs = ["run", "--spec", str(spec), "--journal", str(journal), "--cohort", fingerprint]
    for source in (spec, journal, cohort):
        alias = source.with_name(source.name.upper())
        if alias_kind == "symlink":
            alias = tmp_path / f"{source.stem}.link"
            alias.symlink_to(source)
        result = CliRunner().invoke(app, [*inputs, output_option, str(alias)])
        assert result.exit_code == 1
        assert "output path matches an input" in result.stderr


@pytest.mark.parametrize("alias_kind", ["same", "symlink", "hardlink", "case"])
def test_cli_blocks_shared_json_and_demo_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias_kind: str
) -> None:
    output = tmp_path / "report.json"
    demo = output if alias_kind == "same" else tmp_path / "demo.json"
    if alias_kind == "symlink":
        demo.symlink_to(output)
    if alias_kind == "hardlink":
        output.touch()
        demo.hardlink_to(output)
    if alias_kind == "case":
        demo = tmp_path / "REPORT.JSON"
    monkeypatch.setattr(bootstrap, "run_evidence", lambda *_args, **_kw: pytest.fail("evaluated an unsafe output"))
    args = ["run", "--spec", str(CONTROL), "--synthetic-seed", "123", "--json", str(output), "--demo", str(demo)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "--demo and --json resolve to the same file" in result.stderr


@pytest.mark.parametrize(
    ("demo", "output"),
    [("ReportNew/Demo.json", "reportnew/demo.JSON"), ("Café/Résumé.json", "Cafe\u0301/Re\u0301sume\u0301.json")],
)
def test_cli_blocks_shared_output_under_new_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo: str, output: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bootstrap, "run_evidence", lambda *_args, **_kw: pytest.fail("evaluated an unsafe output"))
    args = ["run", "--spec", str(CONTROL), "--synthetic-seed", "123", "--demo", demo, "--json", output]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "--demo and --json resolve to the same file" in result.stderr


def test_cli_and_demo_disclose_fallback_and_its_submitted_journal_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "cohort.npz"
    cohort = _single_winner_cohort(12, winning_pool=3)
    npz_cohort_store.save_cohort(archive, cohort)
    document = json.loads(CONTROL.read_bytes())
    document["entry"]["all"] = [{"f": "vol", "op": "gte", "n": 1, "v": 10}]
    document["universe"]["max_age_bars"] = 1
    document["exec"]["latency_bars"] = 1
    document["exit"]["max_hold_bars"] = 1
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(document))
    runner = CliRunner()
    semantics = json.loads(runner.invoke(app, ["semantics", "manifest"]).stdout)["semantics_sha256"]
    entry = append_entry(
        None,
        spec_sha256=spec_sha256(parse_spec_json(spec.read_bytes())),
        status="ok",
        cohort_fingerprint=cohort.evaluation_fingerprint,
        semantics_hash=semantics,
    )
    submitted = append_entry(
        entry,
        spec_sha256="a" * 64,
        status="failed",
        cohort_fingerprint=cohort.evaluation_fingerprint,
        semantics_hash=semantics,
    )

    def anchor(head: str) -> JournalAnchor:
        assert head == submitted.entry_hash
        return JournalAnchor("registered:example")

    monkeypatch.setattr(cli_run, "journal_anchor", anchor)
    journal, demo, output = (tmp_path / name for name in ("journal.json", "demo.json", "run.json"))
    journal.write_text(json.dumps([asdict(entry), asdict(submitted)]))
    args = ["run", "--spec", str(spec), "--cohort", str(archive), "--journal", str(journal)]
    result = runner.invoke(app, [*args, "--demo", str(demo), "--json", str(output)])
    assert result.exit_code == 0, result.output
    assert "bucket 0 age 0: population=12, terciles=4/4/4, full-population fallback, later=0/1" in result.stdout
    qualification = "purge dependency starts at the pool's first traded bar; data-dependent (see methodology)"
    assert qualification in result.stdout
    demo_wire, full_wire = (json.loads(path.read_bytes()) for path in (demo, output))
    for wire in (demo_wire, full_wire):
        assert wire["evidence"]["pbo"]["qualification"] == qualification
        provenance = wire["provenance"]
        assert provenance["journal_anchor"] == "registered:example"
        assert provenance["submitted_journal_head"] == asdict(submitted.head)
        assert provenance["journal_head"]["entry_count"] == 3  # noqa: PLR2004 - One evaluation appended.
        assert provenance["journal_head"]["entry_hash"] != submitted.entry_hash
        assert wire["placebo"]["strata"] == [
            {
                "launch_bucket": 0,
                "age": 0,
                "population_size": 12,
                "tercile_sizes": [4, 4, 4],
                "used_fallback": True,
                "attempts": 1,
                "later_matching_attempts": 0,
            }
        ]


def test_cli_escapes_display_name_and_keeps_watermark_on_own_line(tmp_path: Path) -> None:
    source = json.loads(CONTROL.read_bytes())
    source["name"] = "control\rREAL COHORT\u001b[0m"
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(source))
    run = CliRunner().invoke(app, ["run", "--spec", str(path), "--synthetic-seed", "123"])
    assert run.exit_code == 0, run.output
    assert run.stdout.splitlines()[0] == "SYNTHETIC COHORT"
    assert r"control\rREAL COHORT\x1b[0m" in run.stdout
    assert "Journal anchor: none" in run.stdout


@pytest.mark.parametrize("used_recorded", [False, True])
@pytest.mark.parametrize("dispatched_recorded", [False, True])
def test_cli_real_run_exports_endpoint_provenance_and_credits_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, used_recorded: bool, dispatched_recorded: bool
) -> None:
    cohort, _ = generate_cohort(SyntheticParams(n_pools=4), 12)
    acquired = 1_800_000_000
    chart = "/onchain/networks/solana/pools/{pool}/ohlcv/minute"
    snapshot = "/onchain/networks/solana/pools/multi/{addresses}"
    params = dict(cohort.provenance.params)
    if used_recorded:
        params["coingecko_endpoints"] = json.dumps([chart])
    if dispatched_recorded:
        params["coingecko_dispatched_endpoints"] = json.dumps([chart, snapshot])
    cohort = replace(
        cohort,
        provenance=replace(
            cohort.provenance,
            fingerprint="",
            params=params,
            acquired_at_unix=acquired,
            synthetic=False,
            candle_provider="coingecko",
            source="coingecko",
        ),
    )
    archive = tmp_path / "cohort.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    npz_cohort_store.save_cohort(archive, cohort)
    demo, output = tmp_path / "demo.json", tmp_path / "run.json"
    args = ["run", "--spec", str(CONTROL), "--cohort", str(archive), "--demo", str(demo), "--json", str(output)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    assert run.stdout.startswith("REAL COHORT\n")
    assert "Powered by CoinGecko API (https://www.coingecko.com/en/api)" in run.stdout
    assert "On-chain data provided by GeckoTerminal" in run.stdout
    assert "Computed by Placebo" in run.stdout
    for path in (demo, output):
        provenance = json.loads(path.read_bytes())["provenance"]
        assert provenance["coingecko_endpoints_complete"] is (used_recorded and dispatched_recorded)
        assert provenance["coingecko_endpoints"] == ([chart] if used_recorded else [])
        assert provenance["coingecko_dispatched_endpoints"] == ([snapshot, chart] if dispatched_recorded else [])


def test_cli_applies_spec_byte_limit_during_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "oversized.json"
    original_open = Path.open
    read_sizes: list[int] = []

    class RecordingStream(BytesIO):
        def read(self, size: int | None = -1, /) -> bytes:
            assert size is not None
            assert 0 <= size <= MAX_SPEC_BYTES + 1
            read_sizes.append(size)
            return super().read(size)

    stream = RecordingStream(b" " * (MAX_SPEC_BYTES + 2))
    monkeypatch.setattr(
        Path,
        "open",
        lambda self, *args, **kwargs: stream if self == path else original_open(self, *args, **kwargs),
    )
    result = CliRunner().invoke(app, ["run", "--spec", str(path), "--synthetic-seed", "123"])
    assert result.exit_code == 1
    assert f"spec exceeds {MAX_SPEC_BYTES} bytes" in result.stderr
    assert 0 < sum(read_sizes) <= MAX_SPEC_BYTES + 1
