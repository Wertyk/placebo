import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from threading import Event

import numpy as np
import pytest
from typer.testing import CliRunner

from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Provenance
from placebo.infrastructure.storage import npz_cohort_store
from placebo.infrastructure.storage.npz_cohort_store import load_cohort, save_cohort
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.cli.main import app


@pytest.fixture
def cohort_file(tmp_path: Path) -> Path:
    params = SyntheticParams(n_pools=5, n_global=12, min_pool_bars=8, max_pool_bars=12, mayhem_share=0.6)
    cohort, _ = generate_cohort(params, seed=45)
    path = tmp_path / "cohort.npz"
    save_cohort(path, cohort)
    return path


def test_round_trip(cohort_file: Path) -> None:
    cohort = load_cohort(cohort_file)
    params = SyntheticParams(n_pools=5, n_global=12, min_pool_bars=8, max_pool_bars=12, mayhem_share=0.6)
    original, _ = generate_cohort(params, seed=45)
    assert cohort.provenance.synthetic is True
    assert cohort.provenance == original.provenance
    assert cohort.pool_ids == original.pool_ids
    for field in COHORT_ARRAY_FIELDS:
        data = getattr(cohort, field)
        np.testing.assert_array_equal(data, getattr(original, field))
        assert not data.flags.writeable


@pytest.mark.parametrize("changed", ["volume_usd", "open_q0_lamports", "synthetic", "fingerprint", "candle_provider"])
def test_load_rejects_tampering(cohort_file: Path, changed: str) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        contents = dict(archive)
    if changed in ("volume_usd", "open_q0_lamports"):
        contents[changed].flat[0] += 1
    else:
        metadata = json.loads(contents["metadata"].item())
        replacement = {"synthetic": False, "fingerprint": "", "candle_provider": "fixture"}
        metadata["provenance"][changed] = replacement[changed]
        contents["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(cohort_file, **contents)

    with pytest.raises(ValueError, match="fingerprint"):
        load_cohort(cohort_file)


def test_unknown_snapshot_ids_survive_round_trip_and_change_fingerprint(cohort_file: Path) -> None:
    cohort = load_cohort(cohort_file)
    dead = np.zeros_like(cohort.alive_now)
    first, second = (
        replace(
            cohort,
            alive_now=dead,
            provenance=replace(cohort.provenance, fingerprint="", snapshot_missing_pool_ids=(pool_id,)),
        )
        for pool_id in cohort.pool_ids[:2]
    )
    assert first.provenance.fingerprint != second.provenance.fingerprint
    save_cohort(cohort_file, first)
    reopened = load_cohort(cohort_file)
    assert reopened.provenance.snapshot_missing_pool_ids == cohort.pool_ids[:1]
    assert reopened.provenance.fingerprint == first.provenance.fingerprint


def test_v4_archive_preserves_its_fingerprint_and_unspecified_snapshot_status(cohort_file: Path) -> None:
    # Saved by the unmodified v4 implementation at b39e07b using the cohort_file parameters and seed.
    v4_digest = "a1a55d5abbb143204264a01d69765a568cd5f70c7f6fec644230468c9838d404"
    with np.load(cohort_file, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        arrays = {name: archive[name] for name in COHORT_ARRAY_FIELDS}
    metadata["format"] = "placebo/cohort-npz/v4"
    del metadata["provenance"]["snapshot_missing_pool_ids"]
    metadata["provenance"]["fingerprint"] = v4_digest
    np.savez_compressed(cohort_file, metadata=np.array(json.dumps(metadata)), **arrays)
    reopened = load_cohort(cohort_file)
    assert reopened.provenance.fingerprint == v4_digest
    assert reopened.provenance.snapshot_missing_pool_ids is None


def test_v4_coingecko_archive_is_rejected_even_with_recent_receipt(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 10_000.0
    real = replace(
        cohort,
        provenance=Provenance(False, "coingecko", None, {}, candle_provider="coingecko", acquired_at_unix=acquired),
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 1)
    save_cohort(cohort_file, real)
    with np.load(cohort_file, allow_pickle=False) as archive:
        contents = dict(archive)
    metadata = json.loads(contents["metadata"].item())
    metadata["format"] = "placebo/cohort-npz/v4"
    del metadata["provenance"]["snapshot_missing_pool_ids"]
    contents["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(cohort_file, **contents)
    with pytest.raises(ValueError, match=r"v4.*origin"):
        load_cohort(cohort_file)


def test_opt_in_max_age_uses_time_saved(cohort_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        saved = json.loads(archive["metadata"].item())["saved_at_unix"]
    monkeypatch.setattr(npz_cohort_store, "time", lambda: saved + 60)
    assert load_cohort(cohort_file, max_age=timedelta(minutes=1)).provenance.synthetic
    with pytest.raises(ValueError, match="max_age"):
        load_cohort(cohort_file, max_age=timedelta(seconds=59))
    assert load_cohort(cohort_file).provenance.synthetic


def test_legacy_archive_requires_rebuilding_with_opening_facts(cohort_file: Path) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        contents = dict(archive)
    metadata = json.loads(contents["metadata"].item())
    metadata["format"] = "placebo/cohort-npz/v1"
    contents["metadata"] = np.array(json.dumps(metadata))
    for field in ("open_q0_lamports", "open_b0_raw", "base_decimals", "mayhem"):
        del contents[field]
    np.savez_compressed(cohort_file, **contents)
    with pytest.raises(ValueError, match=r"Rebuild.*opening facts"):
        load_cohort(cohort_file)


def test_coingecko_24h_ceiling_and_resave_preserve_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = SyntheticParams(n_pools=1, n_global=5, min_pool_bars=5, max_pool_bars=5)
    generated, _ = generate_cohort(params, seed=45)
    acquired = 10_000.0
    cohort = replace(
        generated,
        provenance=Provenance(
            False,
            "coingecko",
            None,
            {},
            candle_provider="coingecko",
            acquired_at_unix=acquired,
            no_trade_pool_ids=("silent",),
        ),
    )
    first, copied = tmp_path / "first.npz", tmp_path / "copied.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 23 * 3600)
    save_cohort(first, cohort)
    reloaded = load_cohort(first)
    save_cohort(copied, reloaded)
    assert load_cohort(copied).provenance.acquired_at_unix == acquired
    assert reloaded.provenance.no_trade_pool_ids == ("silent",)
    assert reloaded.provenance.no_trade_pool_count == 1
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 24 * 3600)
    assert load_cohort(copied).provenance == cohort.provenance
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 25 * 3600)
    for path, max_age in ((first, None), (copied, timedelta(hours=48))):
        with pytest.raises(ValueError, match="24-hour"):
            load_cohort(path, max_age=max_age)
        assert not path.exists()


@pytest.mark.parametrize("source", ["coingecko", "solana-rpc/coingecko"])
def test_r2_stale_coingecko_cannot_be_saved_or_loaded_under_any_source_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    acquired = 10_000.0
    cohort = replace(
        generated,
        provenance=Provenance(False, source, None, {}, candle_provider="coingecko", acquired_at_unix=acquired),
    )
    path = tmp_path / "cohort.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 24 * 3600)
    save_cohort(path, cohort)
    assert load_cohort(path).provenance.candle_provider == "coingecko"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 25 * 3600)
    with pytest.raises(ValueError, match="24-hour"):
        save_cohort(path, cohort)
    assert not path.exists()


def test_r3_expired_archives_removed_on_load_save_and_cache_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    acquired = 10_000.0
    cohort = replace(
        generated,
        provenance=Provenance(False, "solana-rpc/coingecko", None, {}, "coingecko", acquired_at_unix=acquired),
    )
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / ".cache"
    nested = cache / "cohorts"
    nested.mkdir(parents=True)
    at_load, at_save, untouched, fresh, synthetic = (
        nested / f"{name}.npz" for name in ("load", "save", "untouched", "fresh", "synthetic")
    )
    deadline = acquired + 24 * 3600
    monkeypatch.setattr(npz_cohort_store, "time", lambda: deadline)
    for path in (at_load, at_save, untouched):
        save_cohort(path, cohort)
    save_cohort(synthetic, generated)
    save_cohort(
        fresh, replace(cohort, provenance=replace(cohort.provenance, fingerprint="", acquired_at_unix=deadline))
    )
    foreign = nested / "foreign.npz"
    np.savez(foreign, data=np.array([1]))
    legacy = nested / "legacy.npz"
    with np.load(untouched, allow_pickle=False) as archive:
        contents = dict(archive)
    metadata = json.loads(contents["metadata"].item())
    metadata["format"] = "placebo/cohort-npz/v3"
    metadata["saved_at_unix"] = acquired
    del metadata["provenance"]["acquired_at_unix"]
    del metadata["provenance"]["candle_provider"]
    contents["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(legacy, **contents)
    assert load_cohort(at_load).provenance == cohort.provenance

    monkeypatch.setattr(npz_cohort_store, "time", lambda: deadline + 1)
    with pytest.raises(ValueError, match="24-hour"):
        load_cohort(at_load)
    with pytest.raises(ValueError, match="24-hour"):
        save_cohort(at_save, cohort)
    with pytest.raises(ValueError, match="24-hour"):
        save_cohort(fresh, cohort)
    assert not at_load.exists()
    assert not at_save.exists()
    assert untouched.exists()
    result = CliRunner().invoke(app, ["cache", "purge"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "Removed 2 expired CoinGecko cohort archive(s).\n"
    assert not untouched.exists()
    assert not legacy.exists()
    assert all(path.exists() for path in (fresh, synthetic, foreign))


def test_r4_purge_discovers_suffixless_archives_and_rejects_new_suffixless_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    cohort = replace(
        generated, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=1_000)
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 1_000.0)
    old = tmp_path / "cohort-01"
    with pytest.raises(ValueError, match=r"\.npz"):
        save_cohort(old, cohort)
    assert not old.exists()
    current = old.with_suffix(".npz")
    save_cohort(current, cohort)
    current.rename(old)
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"not an archive")
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 87_401.0)
    assert npz_cohort_store.purge_expired_coingecko_archives(tmp_path) == 1
    assert not old.exists()
    assert unrelated.exists()


def test_r4_legacy_coingecko_word_boundaries_trigger_expiry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def v1_archive(name: str, source: str) -> Path:
        path = tmp_path / name
        metadata = {
            "format": "placebo/cohort-npz/v1",
            "saved_at_unix": 1_000,
            "provenance": {"synthetic": False, "source": source},
        }
        np.savez_compressed(path, metadata=np.array(json.dumps(metadata)))
        return path

    matching = v1_archive("analyst.npz", "CoinGecko Analyst")
    different_provider = v1_archive("other.npz", "notcoingecko service")
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 87_401.0)
    assert npz_cohort_store.purge_expired_coingecko_archives(tmp_path) == 1
    assert not matching.exists()
    assert different_provider.exists()


_FRESH_WRITER = """
import sys
from contextlib import contextmanager
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from placebo.domain.cohort.model import Provenance
from placebo.infrastructure.storage import npz_cohort_store as store
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort

real_lock = store._target_lock

@contextmanager
def observed_lock(target):
    with store._lock_file(target).open('ab') as lock:
        try:
            flock(lock.fileno(), LOCK_EX | LOCK_NB)
        except BlockingIOError:
            print('waiting for the purge lock', flush=True)
        else:
            raise AssertionError('the purge must hold the per-target interprocess lock')
    with real_lock(target):
        yield

store._target_lock = observed_lock
store.time = lambda: 87401.0
cohort, _ = generate_cohort(SyntheticParams(n_pools=1), seed=46)
provenance = Provenance(False, 'CoinGecko', None, {}, 'coingecko', acquired_at_unix=87401.0)
store.save_cohort(Path(sys.argv[1]), replace(cohort, provenance=provenance))
"""


def test_r4_purge_and_fresh_replace_hold_the_same_interprocess_target_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cohort.npz"
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    cohort = replace(
        generated, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=1_000)
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 1_000.0)
    save_cohort(target, cohort)
    now = 87_401.0
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    about_to_unlink, release_unlink = Event(), Event()
    original_unlink = Path.unlink

    def pause_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == target:
            about_to_unlink.set()
            assert release_unlink.wait(timeout=15)
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", pause_unlink)
    with ThreadPoolExecutor(max_workers=1) as worker:
        purge = worker.submit(npz_cohort_store.purge_expired_coingecko_archives, tmp_path)
        try:
            assert about_to_unlink.wait(timeout=10)
            with subprocess.Popen(  # noqa: S603 - Fixed interpreter and test-only writer script.
                [sys.executable, "-c", _FRESH_WRITER, str(target)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as writer:
                try:
                    assert writer.stdout is not None
                    with DefaultSelector() as selector:
                        selector.register(writer.stdout, EVENT_READ)
                        assert selector.select(timeout=10)
                    assert writer.stdout.readline().strip() == "waiting for the purge lock"
                    assert writer.poll() is None
                finally:
                    release_unlink.set()
                    try:
                        _, stderr = writer.communicate(timeout=10)
                    except subprocess.TimeoutExpired:
                        writer.kill()
                        writer.communicate()
                        raise
                assert writer.returncode == 0, stderr
        finally:
            release_unlink.set()
        assert purge.result(timeout=10) == 1
    assert load_cohort(target).provenance.acquired_at_unix == now


def test_cohort_expiring_during_decompression_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = SyntheticParams(n_pools=1, n_global=5, min_pool_bars=5, max_pool_bars=5)
    generated, _ = generate_cohort(params, seed=45)
    cohort = replace(
        generated,
        provenance=Provenance(False, "coingecko", None, {}, candle_provider="coingecko", acquired_at_unix=100.0),
    )
    path = tmp_path / "expiry.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 100.0)
    save_cohort(path, cohort)
    ticks = iter([86_499.9, 86_501.0])
    monkeypatch.setattr(npz_cohort_store, "time", lambda: next(ticks, 86_501.0))
    with pytest.raises(ValueError, match="24-hour"):
        load_cohort(path)
    assert not path.exists()


@pytest.mark.parametrize("coingecko", [True, False])
def test_caller_max_age_is_rechecked_after_decompression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coingecko: bool
) -> None:
    params = SyntheticParams(n_pools=1, n_global=5, min_pool_bars=5, max_pool_bars=5)
    generated, _ = generate_cohort(params, seed=46)
    cohort = generated
    if coingecko:
        cohort = replace(
            generated,
            provenance=Provenance(False, "coingecko", None, {}, candle_provider="coingecko", acquired_at_unix=100.0),
        )
    path = tmp_path / "max-age.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 100.0)
    save_cohort(path, cohort)
    ticks = iter([159.9, 161.0])
    monkeypatch.setattr(npz_cohort_store, "time", lambda: next(ticks, 161.0))
    with pytest.raises(ValueError, match="max_age"):
        load_cohort(path, max_age=timedelta(seconds=60))
