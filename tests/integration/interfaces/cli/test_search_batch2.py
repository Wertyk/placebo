"""Exercise the standalone batch-2 search with generated cohorts only."""

import json
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import placebo
from placebo import bootstrap
from placebo.application.use_cases.run_strategy import LoadedCohort
from placebo.domain.semantics.version import PLACEBO_COLLISION_LIMIT_PERCENT, PLACEBO_COLLISION_STATUS
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.infrastructure.storage.npz_cohort_store import save_cohort
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.registry_provenance import journal_commitment, read_trial_journal
from placebo.interfaces.spec_input import parse_spec_json

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts/search_batch2.py"
SPEC_DIR = Path("specs/search/batch-2")
SUMMARY = Path("registry/search/batch-2.json")
JOURNAL_DIR = Path("registry/journals")
EXPECTED_GRID_SIZE = 54
USAGE_ERROR = 2


@pytest.fixture(scope="module")
def search() -> SimpleNamespace:
    return SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def test_fixed_grid(search: SimpleNamespace) -> None:
    grid = search.generate_grid()
    assert len({variant.spec_sha256 for variant in grid}) == EXPECTED_GRID_SIZE
    expected_names = []
    by_name = {variant.name: variant for variant in grid}
    for family, example, feature, thresholds in (
        ("spike", "spike.json", "vol_ratio", (30000, 50000, 100000)),
        ("dip", "dip_buy.json", "dd", (-2000, -3000, -5000)),
        ("momentum", "launch_momentum.json", "vol", (5000, 10000, 20000)),
    ):
        base = (ROOT / "specs/examples" / example).read_bytes()
        for threshold in thresholds:
            for tp, sl in ((5000, 2500), (10000, 4000), (20000, 5000)):
                for hold in (72, 288):
                    token = str(threshold).replace("-", "m")
                    name = f"b2-{family}-v{token}-tp{tp}-sl{sl}-h{hold}"
                    expected_names.append(name)
                    variant = by_name[name]
                    expected = json.loads(base)
                    expected["name"] = name
                    next(condition for condition in expected["entry"]["all"] if condition["f"] == feature)["v"] = (
                        threshold
                    )
                    expected["exit"] = {"tp_bp": tp, "sl_bp": sl, "max_hold_bars": hold}
                    assert variant.raw == (json.dumps(expected, sort_keys=True, indent=2) + "\n").encode()
                    assert spec_sha256(parse_spec_json(variant.raw)) == variant.spec_sha256
    assert [variant.name for variant in grid] == expected_names
    assert [variant.raw for variant in grid] == [variant.raw for variant in search.generate_grid()]


def test_fixed_selection_rule(search: SimpleNamespace) -> None:
    tied = {"status": "ok", "uncensored_attempts": 30, "t_obs": -0.5}
    preferred = {**tied, "spec_sha256": "a" * 64}
    other = {**tied, "spec_sha256": "b" * 64, "uncensored_attempts": 100}
    lower = {**preferred, "spec_sha256": "0" * 64, "t_obs": -1.0}
    ineligible = [
        {**preferred, "uncensored_attempts": 29, "t_obs": 1.0},
        {**preferred, "status": "no_trades", "t_obs": 1.0},
        {**preferred, "t_obs": None},
        {**preferred, "t_obs": float("inf")},
        {**preferred, "t_obs": float("nan")},
    ]
    assert search.select_best([other, *ineligible, preferred, lower]) == preferred
    assert search.select_best(ineligible) is None


def test_synthetic_search_round_trips_journal(
    search: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    grid = search.generate_grid()[::18]
    replicates = 8
    search.main(["--synthetic-seed", "123", "--diagnostic", "--replicates", str(replicates)], grid=grid)

    summary = json.loads((tmp_path / SUMMARY).read_bytes())
    assert summary["label"] == "synthetic"
    assert summary["diagnostic"] is True
    assert summary["replicates"] == replicates
    assert summary["n_trials"] == len(grid)
    assert summary["grid"] == {"variants": [row["name"] for row in summary["variants"]]}
    assert [row["spec_sha256"] for row in summary["variants"]] == [variant.spec_sha256 for variant in grid]
    for variant, row in zip(grid, summary["variants"], strict=True):
        assert (tmp_path / SPEC_DIR / f"{variant.name}.json").read_bytes() == variant.raw
        draws = row["uncensored_attempts"] * replicates
        rate = row["collisions"] / draws if draws else None
        assert row["collision_rate"] == rate
        unreliable = 100 * row["collisions"] > draws * PLACEBO_COLLISION_LIMIT_PERCENT
        assert row["placebo_status"] == (PLACEBO_COLLISION_STATUS if unreliable else None)
        if row["p_value"] is not None:
            assert row["adjusted_p_value"] == sidak_adjusted_p_value(row["p_value"], len(grid))
        assert row["verdict_status"] == "inconclusive"
    best = summary["selected"]
    assert search.select_best(summary["variants"]) == best
    journal_path = JOURNAL_DIR / f"{summary['journal_head']}.json"
    entries = read_trial_journal((tmp_path / journal_path).read_bytes())
    assert [entry.spec_sha256 for entry in entries] == [variant.spec_sha256 for variant in grid]
    assert [entry.status for entry in entries] == [row["status"] for row in summary["variants"]]
    assert journal_commitment(entries, (best["spec_sha256"],)) == (len(grid), summary["journal_head"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[:-1]] == [variant.name for variant in grid]
    assert lines[-1] == (
        f"uv run placebo register --batch batch-2 --spec {SPEC_DIR / (best['name'] + '.json')} "
        f"--report-at 1797120000 --journal {journal_path} --git-commit <SNAPSHOT_COMMIT> --dry-run"
    )


def test_no_eligible_variant_keeps_journal_without_selection(
    search: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    grid = search.generate_grid()[-1:]
    with pytest.raises(SystemExit) as exc:
        search.main(
            ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)], grid=grid
        )
    assert exc.value.code == 1
    assert "no eligible variant" in capsys.readouterr().err
    assert not (tmp_path / SUMMARY).exists()
    (journal,) = (tmp_path / JOURNAL_DIR).glob("*.json")
    assert journal_commitment(read_trial_journal(journal.read_bytes()), ()) == (len(grid), journal.stem)


def test_force_replaces_previous_winner_when_no_variant_is_eligible(
    search: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)]
    variants = search.generate_grid()
    search.main(args, grid=variants[:1])
    old_summary = json.loads((tmp_path / SUMMARY).read_bytes())
    assert old_summary["selected"] is not None
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        search.main([*args, "--force"], grid=variants[-1:])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "no eligible variant" in captured.err
    assert "placebo register" not in captured.out
    summary = json.loads((tmp_path / SUMMARY).read_bytes())
    assert summary["selected"] is None
    assert summary["journal_head"] != old_summary["journal_head"]
    assert summary["grid"] == {"variants": [variants[-1].name]}
    journal = tmp_path / JOURNAL_DIR / f"{summary['journal_head']}.json"
    entries = read_trial_journal(journal.read_bytes())
    assert journal_commitment(entries, ()) == (1, summary["journal_head"])
    assert [entry.spec_sha256 for entry in entries] == [row["spec_sha256"] for row in summary["variants"]]


def test_reports_unreliable_placebo_without_disqualifying_trial(search: SimpleNamespace, tmp_path: Path) -> None:
    (variant,) = [v for v in search.generate_grid() if v.name == "b2-spike-v50000-tp5000-sl2500-h288"]
    search.main(
        ["--synthetic-seed", "123", "--diagnostic", "--replicates", "499", "--out-root", str(tmp_path)], grid=(variant,)
    )
    summary = json.loads((tmp_path / SUMMARY).read_bytes())
    (row,) = summary["variants"]
    assert row["status"] == "ok"
    assert row["placebo_status"] == PLACEBO_COLLISION_STATUS
    assert row["collision_rate"] == row["collisions"] / (499 * row["uncensored_attempts"])
    assert row["p_value"] is not None
    assert summary["selected"] == row


def test_summary_publishes_migration_bounds_from_archive_metadata(
    search: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort, _ = generate_cohort(SyntheticParams(), 123)
    window = {
        "migration_start_unix": cohort.t0_unix + 10.5,
        "migration_end_unix": cohort.t0_unix + 3600,
        "cutoff_unix": cohort.t_end_unix,
    }
    provenance = replace(cohort.provenance, params={**cohort.provenance.params, **window}, fingerprint="")
    archive = tmp_path / "fixture.npz"
    save_cohort(archive, replace(cohort, provenance=provenance))
    load_run_cohort = bootstrap.load_run_cohort

    def load_archive(_reference: str | int, **_kwargs: object) -> LoadedCohort:
        return load_run_cohort(str(archive))

    monkeypatch.setattr(bootstrap, "load_run_cohort", load_archive)
    search.main(
        ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)],
        grid=search.generate_grid()[:1],
    )
    summary = json.loads((tmp_path / SUMMARY).read_bytes())
    assert summary["cohort_window"] == window


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "one of the arguments"),
        (["--cohort", "a" * 64, "--synthetic-seed", "0"], "not allowed with argument"),
        (["--cohort", "a" * 64, "--replicates", "1"], "--replicates requires --synthetic-seed"),
        (["--cohort", "a" * 64, "--diagnostic"], "--diagnostic requires --synthetic-seed"),
        (["--synthetic-seed", "0", "--replicates", "1"], "--replicates requires --diagnostic"),
        (["--cohort", "not-a-fingerprint"], "lowercase SHA-256 fingerprint"),
    ],
)
def test_refuses_invalid_arguments(
    search: SimpleNamespace, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        search.main(args)
    assert exc.value.code == USAGE_ERROR
    assert message in capsys.readouterr().err


def test_refuses_dirty_build_before_running(
    search: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: SimpleNamespace(dirty=True))
    with pytest.raises(SystemExit) as exc:
        search.main(["--cohort", "a" * 64, "--out-root", str(tmp_path)])
    assert exc.value.code == 1
    assert "clean build" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module", [placebo, bootstrap.git_provenance])
def test_refuses_checkout_mismatch_before_reading_build_info(
    search: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    module: object,
) -> None:
    monkeypatch.setattr(module, "__file__", str(tmp_path / "sibling/src/placebo" / "other.py"))
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: pytest.fail("read mismatched build info"))
    with pytest.raises(SystemExit) as exc:
        search.main(["--cohort", "a" * 64, "--out-root", str(tmp_path)])
    assert exc.value.code == 1
    assert "checkout" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_refuses_stale_build_sha(
    search: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: SimpleNamespace(dirty=False, git_sha="0" * 40))
    with pytest.raises(SystemExit) as exc:
        search.main(["--cohort", "a" * 64, "--out-root", str(tmp_path)])
    assert exc.value.code == 1
    assert "does not match HEAD" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_refuses_template_bytes_that_differ_from_head_even_if_build_reports_clean(
    search: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    template = ROOT / "specs/examples/spike.json"
    read_bytes = Path.read_bytes
    edited = b"\n" + read_bytes(template)
    build = replace(bootstrap.read_build_info(), dirty=False)
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: build)
    monkeypatch.setattr(Path, "read_bytes", lambda self: edited if self == template else read_bytes(self))
    with pytest.raises(SystemExit) as exc:
        search.main(["--cohort", "a" * 64, "--out-root", str(tmp_path)])
    assert exc.value.code == 1
    assert "specs/examples/spike.json differs from HEAD" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("blocked", [JOURNAL_DIR, SUMMARY.parent, Path("registry")])
def test_validates_all_destination_parents_before_publication(
    search: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str], blocked: Path
) -> None:
    parent = tmp_path / blocked
    parent.parent.mkdir(parents=True, exist_ok=True)
    parent.write_bytes(b"blocks the output directory")

    with pytest.raises(SystemExit) as exc:
        search.main(
            ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)],
            grid=search.generate_grid()[:1],
        )
    assert exc.value.code == 1
    assert f"output parent is not a directory: {parent}" in capsys.readouterr().err
    assert not (tmp_path / SPEC_DIR).exists()
    assert parent.read_bytes() == b"blocks the output directory"


@pytest.mark.parametrize("force", [False, True])
def test_rolls_back_new_files_on_publication_error(
    search: SimpleNamespace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    force: bool,
) -> None:
    grid = search.generate_grid()[:2]
    first_spec = tmp_path / SPEC_DIR / f"{grid[0].name}.json"
    if force:
        first_spec.parent.mkdir(parents=True)
        first_spec.write_bytes(b"old spec bytes")
        summary = tmp_path / SUMMARY
        summary.parent.mkdir(parents=True)
        summary.write_bytes(b"old summary bytes")
    args = ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)]
    hardlink_to = Path.hardlink_to

    def fail_summary(self: Path, target: Path) -> None:
        if self == tmp_path / SUMMARY:
            assert first_spec.read_bytes() == grid[0].raw
            assert (tmp_path / SPEC_DIR / f"{grid[1].name}.json").is_file()
            assert len(list((tmp_path / JOURNAL_DIR).glob("*.json"))) == 1
            raise OSError("simulated summary publication failure")
        hardlink_to(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", fail_summary)
        with pytest.raises(SystemExit) as exc:
            search.main([*args, "--force"] if force else args, grid=grid)

    assert exc.value.code == 1
    assert "simulated summary publication failure" in capsys.readouterr().err
    assert {path for path in tmp_path.rglob("*") if path.is_file()} == ({first_spec, summary} if force else set())
    if force:
        assert first_spec.read_bytes() == b"old spec bytes"
        assert summary.read_bytes() == b"old summary bytes"
    search.main([*args, "--force"] if force else args, grid=grid)
    assert (tmp_path / SUMMARY).is_file()


def test_refuses_overwrite_unless_forced(
    search: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    grid = search.generate_grid()[:1]
    variant = grid[0]
    path = tmp_path / SPEC_DIR / f"{variant.name}.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"existing spec")
    args = ["--synthetic-seed", "123", "--diagnostic", "--replicates", "2", "--out-root", str(tmp_path)]

    with pytest.raises(SystemExit) as exc:
        search.main(args, grid=grid)
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--force" in captured.err
    assert path.read_bytes() == b"existing spec"

    search.main([*args, "--force"], grid=grid)
    assert path.read_bytes() == variant.raw
    assert (tmp_path / SUMMARY).is_file()
