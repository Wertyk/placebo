"""Run the fixed batch-2 strategy search on one cached or synthetic cohort.

Grid order is family, threshold, exit pair, then holding period.

* spike from spike.json sets vol_ratio to 30000, 50000, or 100000.
* dip from dip_buy.json sets dd (n=12) to -2000, -3000, or -5000.
* momentum from launch_momentum.json sets vol (n=3) to 5000, 10000, or 20000.
* Each threshold uses (tp_bp, sl_bp) of (5000, 2500), (10000, 4000), or
  (20000, 5000), each with max_hold_bars of 72 and 288.

The summary uses journal trial status and reports the naive-survivor and
realistic ladder means as fractions of the SOL notional per attempt.
All adjusted p-values and verdicts use the final distinct trial count.
"""

import argparse
import json
import re
import subprocess
from collections.abc import Iterable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite
from os import fsdecode, stat_result
from os.path import samestat
from pathlib import Path
from shlex import quote
from shutil import copy2, which
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TypedDict

import placebo
from placebo import bootstrap
from placebo.application.use_cases.run_strategy import MAX_RECOMPUTED_TRIALS, JournalInput, RunResult
from placebo.domain.journal.chain import TrialEntry, TrialStatus
from placebo.domain.journal.search_selection import BATCH_2_SELECTION_RULE, select_batch_2_winner
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.interfaces.http.verdict import verdict
from placebo.interfaces.registry_provenance import journal_commitment, read_trial_journal
from placebo.interfaces.spec_input import parse_spec_json

if TYPE_CHECKING:
    from placebo.application.use_cases.run_strategy import CohortWindowMetadata

_CHECKOUT = Path(__file__).resolve().parents[1]
_EXAMPLES = Path("specs/examples")
_SPEC_DIR = Path("specs/search/batch-2")
_SUMMARY_PATH = Path("registry/search/batch-2.json")
_JOURNAL_DIR = Path("registry/journals")
_GRID_SIZE = 54
_ALPHA = 0.05
_REPORT_AT = 1797120000


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    example: str
    feature: str
    thresholds: tuple[int, ...]


_FAMILIES = (
    Family("spike", "spike.json", "vol_ratio", (30_000, 50_000, 100_000)),
    Family("dip", "dip_buy.json", "dd", (-2000, -3000, -5000)),
    Family("momentum", "launch_momentum.json", "vol", (5000, 10_000, 20_000)),
)
_EXIT_PAIRS = ((5000, 2500), (10_000, 4000), (20_000, 5000))
_HOLD_BARS = (72, 288)


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    spec: StrategySpec
    spec_sha256: str
    raw: bytes


class VariantSummary(TypedDict):
    name: str
    spec_sha256: str
    status: TrialStatus
    placebo_status: str | None
    collisions: int
    collision_rate: float | None
    uncensored_attempts: int
    naive_mean_net_return: float | None
    realistic_mean_net_return: float | None
    t_obs: float | None
    p_value: float | None
    adjusted_p_value: float | None
    verdict_status: str


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _git_output(directory: Path, *args: str, error: str) -> bytes:
    git = which("git")
    if git is None:
        raise ValueError("Git is required to verify the real search checkout")
    result = subprocess.run(  # noqa: S603
        [git, "--no-replace-objects", "--no-optional-locks", *args], cwd=directory, capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError(error)
    return result.stdout


def _require_local_checkout() -> None:
    package = Path(placebo.__file__).resolve().parent
    # The build reader runs Git from its own resolved package directory.
    build_package = Path(bootstrap.git_provenance.__file__).resolve().parents[1]
    if package != _CHECKOUT / "src/placebo" or build_package != package:
        raise ValueError(
            f"--cohort requires Placebo and its build reader from the script checkout {_CHECKOUT}. "
            f"Resolved package: {package}. Resolved build reader package: {build_package}. "
            "Run uv sync in the script checkout and use its environment."
        )
    worktree = _git_output(
        build_package,
        "rev-parse",
        "--show-toplevel",
        error="unable to identify the Placebo build reader's Git checkout",
    )
    if Path(fsdecode(worktree).rstrip("\n")).resolve() != _CHECKOUT:
        raise ValueError(f"Placebo build reader's Git checkout does not match the script checkout {_CHECKOUT}")


def generate_grid(*, commit: str | None = None) -> tuple[Variant, ...]:
    variants = []
    for family in _FAMILIES:
        path = _EXAMPLES / family.example
        template = (_CHECKOUT / path).read_bytes()
        if commit is not None:
            committed = _git_output(
                _CHECKOUT, "cat-file", "blob", f"{commit}:{path.as_posix()}", error=f"unable to read {path} at HEAD"
            )
            if template != committed:
                raise ValueError(f"{path} differs from HEAD. A real search requires the committed template bytes.")
        parse_spec_json(template)
        document = json.loads(template)
        matches = [i for i, cond in enumerate(document["entry"]["all"]) if cond["f"] == family.feature]
        if len(matches) != 1:
            raise ValueError(f"{family.example} must have exactly one {family.feature} entry condition")
        for threshold, (tp, sl), hold in product(family.thresholds, _EXIT_PAIRS, _HOLD_BARS):
            token = str(threshold).replace("-", "m")
            name = f"b2-{family.name}-v{token}-tp{tp}-sl{sl}-h{hold}"
            variant = deepcopy(document)
            variant["name"] = name
            variant["entry"]["all"][matches[0]]["v"] = threshold
            variant["exit"].update(tp_bp=tp, sl_bp=sl, max_hold_bars=hold)
            raw = _json_bytes(variant)
            spec = parse_spec_json(raw)
            variants.append(Variant(name, spec, spec_sha256(spec), raw))
    if len(variants) != _GRID_SIZE or len({variant.spec_sha256 for variant in variants}) != _GRID_SIZE:
        raise ValueError(f"batch-2 grid must contain exactly {_GRID_SIZE} distinct spec hashes")
    return tuple(variants)


def select_best(trials: Iterable[VariantSummary]) -> VariantSummary | None:
    return select_batch_2_winner(
        trials, lambda row: (row["status"], row["uncensored_attempts"], row["t_obs"], row["spec_sha256"])
    )


def _finite(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) else None


def _summarize(variant: Variant, result: RunResult, status: TrialStatus, n_trials: int) -> VariantSummary:
    placebo = result.placebo
    raw_p = _finite(placebo.p_value)
    adjusted_p = None if raw_p is None else sidak_adjusted_p_value(raw_p, n_trials)
    score = _finite(placebo.t_obs)
    verdict_status = verdict(
        n_attempts=placebo.n_attempts,
        degenerate_null=placebo.degenerate_null,
        status=placebo.status,
        adjusted_significance_unattainable=sidak_adjusted_p_value(1 / (placebo.replicates + 1), n_trials) > _ALPHA,
        adjusted_p_value=adjusted_p,
        t_obs=score,
    ).status
    naive, _, realistic = result.ladder.steps
    notional = variant.spec.size.notional_lamports / 1e9
    return VariantSummary(
        name=variant.name,
        spec_sha256=variant.spec_sha256,
        status=status,
        placebo_status=placebo.status,
        collisions=placebo.collisions,
        collision_rate=placebo.collision_rate,
        uncensored_attempts=placebo.n_attempts,
        naive_mean_net_return=_finite(naive.mean_pnl_sol / notional) if naive.mean_pnl_sol is not None else None,
        realistic_mean_net_return=_finite(realistic.mean_pnl_sol / notional)
        if realistic.mean_pnl_sol is not None
        else None,
        t_obs=score,
        p_value=raw_p,
        adjusted_p_value=adjusted_p,
        verdict_status=verdict_status,
    )


def _require_new(path: Path, *, force: bool) -> None:
    if not force and (path.exists() or path.is_symlink()):
        raise ValueError(f"refusing to overwrite {path}. Use --force to replace it.")


def _require_directory(path: Path) -> None:
    for parent in (*reversed(path.parents), path):
        if not parent.is_dir() and (parent.exists() or parent.is_symlink()):
            raise ValueError(f"output parent is not a directory: {parent}")


def _write_atomic(
    path: Path, data: bytes, *, force: bool, staging: Path
) -> tuple[stat_result, Path | None]:
    staged = staging / "new"
    staged.write_bytes(data)
    staged_stat = staged.stat()
    backup = None
    try:
        path.hardlink_to(staged)
    except FileExistsError:
        if not force:
            raise ValueError(f"refusing to overwrite {path}. Use --force to replace it.") from None
        backup = staging / "previous"
        copy2(path, backup, follow_symlinks=False)
        staged.replace(path)
    return staged_stat, backup


def _publish(outputs: list[tuple[Path, bytes]], *, force: bool) -> None:
    for parent in dict.fromkeys(path.parent for path, _ in outputs):
        parent.mkdir(parents=True, exist_ok=True)
    written: dict[Path, tuple[stat_result, Path | None]] = {}
    with ExitStack() as staging:
        try:
            for path, raw in outputs:
                directory = Path(staging.enter_context(TemporaryDirectory(dir=path.parent)))
                written[path] = _write_atomic(path, raw, force=force, staging=directory)
        except (OSError, ValueError) as error:
            failures = []
            for path, (installed, backup) in reversed(written.items()):
                try:
                    if samestat(path.lstat(), installed):
                        if backup is None:
                            path.unlink()
                        else:
                            backup.replace(path)
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    failures.append(str(cleanup_error))
            if failures:
                raise OSError(f"{error}\nPublication rollback failed: {', '.join(failures)}") from error
            raise


def _evaluate_grid(
    variants: tuple[Variant, ...], cohort: str | int, *, replicates: int, diagnostic: bool
) -> tuple[list[VariantSummary], tuple[TrialEntry, ...], str, CohortWindowMetadata | None]:
    journal = JournalInput((), {})
    rows = []
    fingerprint = cohort if isinstance(cohort, str) else None
    cohort_window = None
    label = "real" if isinstance(cohort, str) else "synthetic"
    for index, variant in enumerate(variants, start=1):
        result = bootstrap.run_evidence(
            variant.spec,
            cohort,
            journal=journal,
            replicates=replicates,
            diagnostic=diagnostic,
            record_run=True,
        )
        provenance = result.provenance
        if provenance.label != label or fingerprint not in (None, provenance.cohort_fingerprint):
            raise ValueError(f"evidence for {variant.name} does not match the requested {label} cohort")
        fingerprint = provenance.cohort_fingerprint
        cohort_window = result.cohort_window
        if result.journal is None:
            raise ValueError(f"run for {variant.name} did not return a journal")
        updated = tuple(trial.entry for trial in result.journal.entries)
        if not updated or updated[:-1] != journal.entries or updated[-1].spec_sha256 != variant.spec_sha256:
            raise ValueError(f"run for {variant.name} did not append the expected journal entry")
        journal = JournalInput(updated, {**journal.specs, variant.spec_sha256: variant.spec})
        row = _summarize(variant, result, updated[-1].status, len(variants))
        rows.append(row)
        print(f"[{index}/{len(variants)}] {variant.name} status={row['status']} t_obs={row['t_obs']}", flush=True)
    if fingerprint is None:
        raise ValueError("search did not evaluate a cohort")
    return rows, journal.entries, fingerprint, cohort_window


def _run_search(  # noqa: PLR0913
    cohort: str | int,
    out_root: Path,
    *,
    replicates: int,
    diagnostic: bool,
    force: bool,
    grid: tuple[Variant, ...] | None,
) -> None:
    real = isinstance(cohort, str)
    if real and grid is not None:
        raise ValueError("the reduced grid hook requires a synthetic cohort")
    if real:
        _require_local_checkout()
    build = bootstrap.read_build_info(refresh_status=True)
    if real:
        if build.dirty:
            raise ValueError("--cohort requires a clean build. Commit or remove worktree changes before searching.")
        head = _git_output(
            _CHECKOUT, "rev-parse", "--verify", "HEAD", error="unable to read the script checkout's HEAD"
        )
        if build.git_sha != head.decode("ascii").strip():
            raise ValueError("Placebo build SHA does not match HEAD of the script checkout. Restart the search.")
    variants = generate_grid(commit=build.git_sha if real else None) if grid is None else grid
    if not 1 <= len(variants) <= MAX_RECOMPUTED_TRIALS:
        raise ValueError(f"search requires between 1 and {MAX_RECOMPUTED_TRIALS} variants")
    if len({variant.spec_sha256 for variant in variants}) != len(variants):
        raise ValueError("search variants must have distinct spec hashes")

    spec_paths = [out_root / _SPEC_DIR / f"{variant.name}.json" for variant in variants]
    summary_path = out_root / _SUMMARY_PATH
    journal_dir = out_root / _JOURNAL_DIR
    for parent in dict.fromkeys([journal_dir, summary_path.parent, *(path.parent for path in spec_paths)]):
        _require_directory(parent)
    for path in (*spec_paths, summary_path):
        _require_new(path, force=force)

    rows, entries, fingerprint, cohort_window = _evaluate_grid(
        variants, cohort, replicates=replicates, diagnostic=diagnostic
    )
    best = select_best(rows)
    head = entries[-1].entry_hash
    journal_path = journal_dir / f"{head}.json"
    journal_raw = _json_bytes([asdict(entry) for entry in entries])
    verified = read_trial_journal(journal_raw)
    selected_hashes = (best["spec_sha256"],) if best is not None else ()
    n_trials, verified_head = journal_commitment(verified, selected_hashes)
    if (n_trials, verified_head) != (len(variants), head):
        raise ValueError("verified journal commitment differs from the search grid or head")

    _require_new(journal_path, force=force)
    summary = {
        "cohort_fingerprint": fingerprint,
        "cohort_window": asdict(cohort_window) if cohort_window is not None else None,
        "label": "real" if real else "synthetic",
        "semantics": asdict(build.semantics),
        "git_sha": build.git_sha,
        "dirty": build.dirty,
        "diagnostic": diagnostic,
        "replicates": replicates,
        "grid": {
            "families": [asdict(family) for family in _FAMILIES],
            "tp_sl_bp": _EXIT_PAIRS,
            "max_hold_bars": _HOLD_BARS,
        }
        if grid is None
        else {"variants": [variant.name for variant in variants]},
        "selection_rule": BATCH_2_SELECTION_RULE,
        "journal_head": head,
        "n_trials": n_trials,
        "variants": rows,
        "selected": best,
    }
    outputs = [(path, variant.raw) for path, variant in zip(spec_paths, variants, strict=True)]
    outputs.append((journal_path, journal_raw))
    if best is not None or force:
        outputs.append((summary_path, _json_bytes(summary)))
    _publish(outputs, force=force)
    if best is None:
        raise ValueError(f"no eligible variant. Trial journal saved to {journal_path}.")
    spec_path = out_root / _SPEC_DIR / f"{best['name']}.json"
    print(
        f"uv run placebo register --batch batch-2 --spec {quote(str(spec_path))} --report-at {_REPORT_AT} "
        f"--journal {quote(str(journal_path))} --git-commit <SNAPSHOT_COMMIT> --dry-run"
    )


def main(argv: list[str] | None = None, *, grid: tuple[Variant, ...] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cohort", help="Fingerprint of a cached historical cohort")
    source.add_argument("--synthetic-seed", type=int, help="Generate a synthetic cohort for testing")
    parser.add_argument(
        "--out-root", type=Path, default=Path("."), help="Root for generated specs, journal and summary"
    )
    parser.add_argument("--replicates", type=int, help=f"Diagnostic replicate count (1 to {PLACEBO_B})")
    parser.add_argument("--diagnostic", action="store_true", help="Mark a synthetic search as diagnostic")
    parser.add_argument("--force", action="store_true", help="Replace existing output files")
    args = parser.parse_args(argv)
    if args.cohort is not None and re.fullmatch(r"[a-f0-9]{64}", args.cohort) is None:
        parser.error("--cohort must be a lowercase SHA-256 fingerprint")
    if args.synthetic_seed is not None and args.synthetic_seed < 0:
        parser.error("--synthetic-seed must be nonnegative")
    if args.replicates is not None:
        if args.cohort is not None:
            parser.error("--replicates requires --synthetic-seed")
        if not args.diagnostic:
            parser.error("--replicates requires --diagnostic")
        if not 1 <= args.replicates <= PLACEBO_B:
            parser.error(f"--replicates must be between 1 and {PLACEBO_B}")
    if args.diagnostic and args.cohort is not None:
        parser.error("--diagnostic requires --synthetic-seed")

    try:
        _run_search(
            args.cohort if args.cohort is not None else args.synthetic_seed,
            args.out_root,
            replicates=PLACEBO_B if args.replicates is None else args.replicates,
            diagnostic=args.diagnostic,
            force=args.force,
            grid=grid,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
