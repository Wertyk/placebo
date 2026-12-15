import fcntl
import json
import subprocess
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from lzma import LZMAError
from os import utime
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from selectors import EVENT_READ, DefaultSelector
from struct import pack
from threading import Event
from time import perf_counter
from tokenize import TokenError
from typing import IO, Literal
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZIP_LZMA, ZIP_STORED, BadZipFile, ZipExtFile, ZipFile, ZipInfo

import numpy as np
import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.run_strategy import LoadedCohort, run_strategy
from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Provenance
from placebo.domain.semantics.version import PLACEBO_B
from placebo.infrastructure.storage import npz_cohort_store
from placebo.infrastructure.storage.npz_cohort_store import load_cohort, save_cohort
from placebo.infrastructure.storage.run_cohort_loader import load_run_cohort
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.cli.main import app
from placebo.interfaces.spec_input import parse_spec_json

_EXPIRY_MEMBER = "placebo-expiry-v1.bin"


@pytest.fixture
def cohort_file(tmp_path: Path) -> Path:
    params = SyntheticParams(n_pools=5, n_global=12, min_pool_bars=8, max_pool_bars=12, mayhem_share=0.6)
    cohort, _ = generate_cohort(params, seed=45)
    path = tmp_path / f"{cohort.provenance.fingerprint}.npz"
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


@pytest.mark.parametrize("used_recorded", [False, True])
@pytest.mark.parametrize("dispatched_recorded", [False, True])
def test_run_uses_recorded_coin_gecko_endpoints(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, used_recorded: bool, dispatched_recorded: bool
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 1_800_000_000
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    listing = "/onchain/pools/megafilter"
    chart = "/onchain/networks/solana/pools/{pool}/ohlcv/minute"
    snapshot = "/onchain/networks/solana/pools/multi/{addresses}"
    params: dict[str, str | int] = {"trade_range_checked": 0}
    if used_recorded:
        params["coingecko_endpoints"] = json.dumps([chart, listing], separators=(",", ":"))
    if dispatched_recorded:
        params["coingecko_dispatched_endpoints"] = json.dumps([snapshot, chart, listing], separators=(",", ":"))
    archive = replace(
        cohort,
        provenance=Provenance(
            False, "solana-mainnet-pump-migrations+coingecko", None, params, "coingecko", acquired_at_unix=acquired
        ),
    )
    save_cohort(cohort_file, archive)

    loaded = load_run_cohort(str(cohort_file))

    assert loaded.coingecko_endpoints_complete is (used_recorded and dispatched_recorded)
    assert loaded.coingecko_endpoints == ((chart, listing) if used_recorded else ())
    assert loaded.coingecko_dispatched_endpoints == ((snapshot, chart, listing) if dispatched_recorded else ())


@pytest.fixture
def materialized_arrays(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    members: list[str] = []
    read_array = np.lib.format.read_array

    def observe_read(
        stream: ZipExtFile,
        allow_pickle: bool = False,
        pickle_kwargs: dict[str, object] | None = None,
        *,
        max_header_size: int = 10_000,
    ) -> np.ndarray:
        if stream.name != "metadata.npy":
            members.append(stream.name)
        return read_array(stream, allow_pickle, pickle_kwargs, max_header_size=max_header_size)

    monkeypatch.setattr(np.lib.format, "read_array", observe_read)
    return members


def test_run_rejects_oversized_calendar_before_materializing_cohort_arrays(
    cohort_file: Path, materialized_arrays: list[str]
) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        contents = dict(archive)
    metadata = json.loads(contents["metadata"].item())
    metadata["n_global"] = 43_201
    contents["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(cohort_file, **contents)
    materialized_arrays.clear()

    with pytest.raises(ValueError, match="calendar exceeds 43200 five-minute bars"):
        load_run_cohort(str(cohort_file))
    assert materialized_arrays == []


@pytest.mark.parametrize(
    ("n_pools", "n_bars", "message"),
    [(50_001, 4, "pool count exceeds 50000"), (1, 43_201, "calendar exceeds 43200")],
)
def test_save_rejects_cohort_outside_reader_limits(tmp_path: Path, n_pools: int, n_bars: int, message: str) -> None:
    params = SyntheticParams(n_pools=n_pools, n_global=n_bars, min_pool_bars=n_bars, max_pool_bars=n_bars)
    cohort, _ = generate_cohort(params, seed=45)
    path = tmp_path / "oversized.npz"

    with pytest.raises(ValueError, match=message):
        save_cohort(path, cohort)

    assert not path.exists()


def test_save_checks_total_uncompressed_size_before_replacing_target(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = load_cohort(cohort_file)
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 1_800_000_000.0)
    save_cohort(cohort_file, cohort)
    previous = cohort_file.read_bytes()
    with ZipFile(cohort_file) as archive:
        total = sum(member.file_size for member in archive.infolist())
    monkeypatch.setattr(npz_cohort_store, "_MAX_ARCHIVE_UNCOMPRESSED_BYTES", total - 1)

    with pytest.raises(ValueError, match="uncompressed size exceeds"):
        save_cohort(cohort_file, cohort)

    assert cohort_file.read_bytes() == previous
    assert list(cohort_file.parent.glob("*.npz")) == [cohort_file]


@pytest.fixture(scope="module")
def large_no_trade_census() -> tuple[str, ...]:
    return tuple(f"pool-{index:039d}" for index in range(180_000))


def test_save_rejects_180000_no_trade_ids_when_metadata_exceeds_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, large_no_trade_census: tuple[str, ...]
) -> None:
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    acquired = 1_800_000_000.0
    cohort = replace(
        generated,
        provenance=Provenance(
            False,
            "CoinGecko",
            None,
            {},
            "coingecko",
            acquired_at_unix=acquired,
            no_trade_pool_ids=large_no_trade_census,
        ),
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    path = tmp_path / "oversized.npz"

    with pytest.raises(ValueError, match="metadata exceeds the uncompressed size limit"):
        save_cohort(path, cohort)

    assert not path.exists()


def test_purge_removes_oversized_headerless_archive_with_recent_mtime(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, large_no_trade_census: tuple[str, ...]
) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in COHORT_ARRAY_FIELDS}
        metadata = json.loads(archive["metadata"].item())
    acquired = 1_800_000_000.0
    metadata["provenance"].update(
        synthetic=False,
        source="CoinGecko",
        candle_provider="coingecko",
        acquired_at_unix=acquired,
        no_trade_pool_ids=large_no_trade_census,
    )
    np.savez_compressed(cohort_file, metadata=np.array(json.dumps(metadata, separators=(",", ":"))), **arrays)
    with ZipFile(cohort_file) as archive:
        assert archive.getinfo("metadata.npy").file_size > 32 * 1024**2
    utime(cohort_file, (acquired + 23 * 3600, acquired + 23 * 3600))
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + 25 * 3600)
    with pytest.raises(ValueError, match="metadata exceeds the uncompressed size limit"):
        load_cohort(cohort_file)

    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 1
    assert not cohort_file.exists()


@pytest.mark.parametrize("compression", [ZIP_STORED, ZIP_DEFLATED, ZIP_BZIP2, ZIP_LZMA])
def test_header_only_purge_reads_only_the_bounded_expiry_member(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, compression: int
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 1_800_000_000.0
    real = replace(
        cohort,
        provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=acquired),
    )
    age = 86_400
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired + age)
    save_cohort(cohort_file, real)
    with ZipFile(cohort_file) as archive:
        first = archive.infolist()[0]
        assert first.filename == _EXPIRY_MEMBER
        contents = {name: archive.read(name) for name in archive.namelist() if name != "metadata.npy"}
    with ZipFile(cohort_file, "w", compression=compression) as archive:
        for name, payload in contents.items():
            archive.writestr(name, payload)

    opens: list[str] = []
    reads: list[tuple[str, int]] = []
    open_member = ZipFile.open
    read_member = ZipExtFile.read

    def observe_open(
        archive: ZipFile,
        name: str | ZipInfo,
        mode: Literal["r", "w"] = "r",
        pwd: bytes | None = None,
        *,
        force_zip64: bool = False,
    ) -> IO[bytes]:
        opens.append(name.filename if isinstance(name, ZipInfo) else name)
        return open_member(archive, name, mode, pwd, force_zip64=force_zip64)

    def observe_read(stream: ZipExtFile, n: int = -1) -> bytes:
        reads.append((stream.name, n))
        return read_member(stream, n)

    monkeypatch.setattr(ZipFile, "open", observe_open)
    monkeypatch.setattr(ZipExtFile, "read", observe_read)
    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 0
    age += 1
    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 1
    assert not cohort_file.exists()
    assert set(opens) == {_EXPIRY_MEMBER}
    assert reads == [(name, 9) for name in opens]


def test_purge_uses_provenance_for_headerless_archives_regardless_of_mtime(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000.0
    past = now - 86_401
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    with np.load(cohort_file, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in COHORT_ARRAY_FIELDS}
        metadata = json.loads(archive["metadata"].item())
    np.savez_compressed(cohort_file, metadata=np.array(json.dumps(metadata)), **arrays)
    utime(cohort_file, (past, past))
    metadata["provenance"].update(synthetic=False, source="CoinGecko", candle_provider="coingecko")
    metadata["saved_at_unix"] = past
    unknown = cohort_file.with_name("a" * 64 + ".npz")
    np.savez_compressed(unknown, metadata=np.array(json.dumps(metadata)), **arrays)
    utime(unknown, (now, now))
    metadata["provenance"]["acquired_at_unix"] = now
    coingecko = cohort_file.with_name("b" * 64 + ".npz")
    np.savez_compressed(coingecko, metadata=np.array(json.dumps(metadata)), **arrays)
    utime(coingecko, (past, past))

    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 1
    assert coingecko.exists()
    assert not unknown.exists()
    assert load_cohort(cohort_file).provenance.synthetic


@pytest.mark.parametrize("damage", ["deflate", "crc"])
def test_fresh_synthetic_survives_recompressed_or_damaged_header(cohort_file: Path, damage: str) -> None:
    with ZipFile(cohort_file) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    if damage == "deflate":
        with ZipFile(cohort_file, "w", compression=ZIP_DEFLATED) as archive:
            for name, payload in contents.items():
                archive.writestr(name, payload)
    else:
        data = cohort_file.read_bytes()
        header = contents[_EXPIRY_MEMBER]
        offset = data.index(header)
        cohort_file.write_bytes(data[:offset] + b"\xff" + data[offset + 1 :])
        with ZipFile(cohort_file) as archive, pytest.raises(BadZipFile, match="CRC"):
            archive.read(_EXPIRY_MEMBER)

    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 0
    assert load_cohort(cohort_file).provenance.synthetic


@pytest.mark.parametrize("remove_by", ["purge", "load"])
@pytest.mark.parametrize(
    "origins",
    [
        pytest.param((1, 0, 25), id="synthetic-header"),
        pytest.param((2, 0, 25), id="metadata-older"),
        pytest.param((2, 25, 0), id="header-older"),
        pytest.param((1, 25, 0), id="synthetic-header-older"),
        pytest.param((255, 25, 0), id="unknown-header-provider"),
        pytest.param((2, 25, None), id="synthetic-metadata"),
    ],
)
def test_expiry_takes_coingecko_label_and_earliest_acquisition(
    cohort_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    remove_by: str,
    origins: tuple[int, int, int | None],
) -> None:
    header_provider, header_age, metadata_age = origins
    cohort = load_cohort(cohort_file)
    now = 1_800_000_000.0
    if metadata_age is not None:
        acquired = now - metadata_age * 3600
        coingecko = replace(
            cohort, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=acquired)
        )
        monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
        save_cohort(cohort_file, coingecko)
    with ZipFile(cohort_file) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents[_EXPIRY_MEMBER] = pack("!Bd", header_provider, now - header_age * 3600)
    with ZipFile(cohort_file, "w") as archive:
        for name, payload in contents.items():
            archive.writestr(name, payload)
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)

    with pytest.raises(ValueError, match="24-hour"):
        load_cohort(cohort_file, remove_expired=False)
    assert cohort_file.exists()
    if remove_by == "purge":
        assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 1
    else:
        with pytest.raises(ValueError, match="24-hour"):
            load_cohort(cohort_file)
    assert not cohort_file.exists()


def test_purge_uses_metadata_acquisition_when_only_header_identifies_coingecko(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000.0
    metadata = {"format": "placebo/cohort-npz/v5", "provenance": {"acquired_at_unix": now - 25 * 3600}}
    with ZipFile(cohort_file, "w") as archive:
        archive.writestr(_EXPIRY_MEMBER, pack("!Bd", 2, now))
        with archive.open("metadata.npy", "w") as member:
            np.save(member, np.array(json.dumps(metadata)), allow_pickle=False)
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)

    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 1
    assert not cohort_file.exists()


@pytest.mark.parametrize("conflict", ["provider", "acquisition", "future-acquisition"])
def test_load_refuses_fresh_conflicting_provenance_before_it_can_be_resaved(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, conflict: str
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 1_800_000_000.0
    now = acquired + 23 * 3600
    recent = replace(cohort, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=now))
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    save_cohort(cohort_file, recent)
    with ZipFile(cohort_file) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    header_provider = 1 if conflict == "provider" else 2
    header_acquired = {"acquisition": acquired, "provider": now, "future-acquisition": now + 1}[conflict]
    contents[_EXPIRY_MEMBER] = pack("!Bd", header_provider, header_acquired)
    with ZipFile(cohort_file, "w") as archive:
        for name, payload in contents.items():
            archive.writestr(name, payload)

    if conflict == "future-acquisition":
        now -= 1
    with pytest.raises(ValueError, match="conflicting provenance"):
        load_cohort(cohort_file, max_age=timedelta(hours=1))
    assert cohort_file.exists()
    if conflict == "acquisition":
        now += 2 * 3600
        with pytest.raises(ValueError, match="24-hour"):
            load_cohort(cohort_file)
        assert not cohort_file.exists()


@pytest.mark.parametrize(
    ("with_save_time", "expired"),
    [(True, True), (True, False), (False, True), (False, False)],
    ids=["old-save", "fresh-save", "old-mtime", "fresh-mtime"],
)
def test_purge_keeps_coingecko_provider_when_acquisition_is_null(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, with_save_time: bool, expired: bool
) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
    now = 1_800_000_000.0
    fallback = now - (25 if expired else 23) * 3600
    metadata["provenance"].update(synthetic=False, source="RPC", candle_provider="coingecko", acquired_at_unix=None)
    if with_save_time:
        metadata["saved_at_unix"] = fallback
    else:
        del metadata["saved_at_unix"]
    with ZipFile(cohort_file, "w") as archive:
        archive.writestr(_EXPIRY_MEMBER, pack("!Bd", 1, -1))
        with archive.open("metadata.npy", "w") as member:
            np.save(member, np.array(json.dumps(metadata)), allow_pickle=False)
    # An opposing mtime proves that recorded save time has precedence.
    mtime = now - (23 if expired else 25) * 3600 if with_save_time else fallback
    utime(cohort_file, (mtime, mtime))
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)

    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == int(expired)
    assert cohort_file.exists() is (not expired)


@pytest.mark.parametrize(
    ("compression", "error"),
    [(ZIP_BZIP2, OSError), (ZIP_LZMA, LZMAError), (ZIP_STORED, TokenError)],
    ids=["bzip2", "lzma", "unterminated-npy-header"],
)
def test_purge_handles_damaged_metadata_and_uses_independent_expiry_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: int, error: type[Exception]
) -> None:
    undamaged = tmp_path / ("a" * 64 + ".npz")
    damaged = tmp_path / ("b" * 64 + ".npz")
    unrelated = tmp_path / ("c" * 64 + ".npz")
    expiry = pack("!Bd", 2, 1_000.0)
    with ZipFile(undamaged, "w") as archive:
        archive.writestr(_EXPIRY_MEMBER, expiry)
    for path in (damaged, unrelated):
        with ZipFile(path, "w") as archive:
            archive.writestr("metadata.npy", b"\x93NUMPY\x01\x00\x02\x00{\n", compress_type=compression)
            if path == damaged:
                archive.writestr(_EXPIRY_MEMBER, expiry)
        if compression != ZIP_STORED:
            data = bytearray(path.read_bytes())
            # The first member has a 30-byte local ZIP header and a short ASCII name with no extra fields.
            offset = 30 + len("metadata.npy")
            # Keep the ZIP LZMA properties readable and corrupt the start of its compressed stream.
            offset += 9 if compression == ZIP_LZMA else 0
            data[offset] = 0xFF
            path.write_bytes(data)
        with ZipFile(path) as archive, archive.open("metadata.npy") as member, pytest.raises(error):
            np.lib.format.read_array(member, allow_pickle=False)

    monkeypatch.setattr(npz_cohort_store, "time", lambda: 87_401.0)
    expired = (undamaged, damaged)
    assert npz_cohort_store.purge_coingecko_archives(tmp_path) == len(expired)
    assert all(not path.exists() for path in expired)
    assert unrelated.exists()


def test_purge_reclaims_abandoned_writer_temporaries_only_after_grace(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 1_800_000_000.0
    coingecko = replace(
        cohort, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=acquired)
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    save_cohort(cohort_file, coingecko)
    with ZipFile(cohort_file) as archive:
        interrupted = cohort_file.read_bytes()[: archive.start_dir]
    now = acquired + 25 * 3600
    directory = cohort_file.parent
    partial = directory / ".placebo-npz-tmp-partial.npz"
    partial.write_bytes(interrupted)
    utime(partial, (acquired, acquired))
    with pytest.raises(BadZipFile), ZipFile(partial):
        pytest.fail("the interrupted write should be missing its central directory")
    expired = directory / ".placebo-npz-tmp-expired.npz"
    expired.write_bytes(cohort_file.read_bytes())
    utime(expired, (acquired, acquired))
    legacy_temp = directory / "tmp-previous-writer.npz"
    metadata = {
        "format": "placebo/cohort-npz/v3",
        "saved_at_unix": acquired,
        "provenance": {"source": "CoinGecko"},
    }
    np.savez_compressed(legacy_temp, metadata=np.array(json.dumps(metadata)))
    cohort_file.write_bytes(interrupted)
    utime(cohort_file, (now, now))
    corrupt = directory / ("a" * 64 + ".npz")
    corrupt.write_bytes(b"invalid archive")
    utime(corrupt, (now, now))
    stale = directory / ".placebo-npz-tmp-stale.npz"
    stale.write_bytes(b"partly written data")
    utime(stale, (now - 3601, now - 3601))
    fresh = directory / ".placebo-npz-tmp-fresh.npz"
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    save_cohort(
        fresh, replace(coingecko, provenance=replace(coingecko.provenance, fingerprint="", acquired_at_unix=now))
    )
    utime(fresh, (now, now))

    with npz_cohort_store._writer_archive(directory) as (active, stream):
        stream.write(interrupted)
        stream.flush()
        utime(active, (acquired, acquired))
        removed = (expired, legacy_temp, partial, stale)
        assert npz_cohort_store.purge_coingecko_archives(directory) == len(removed)
        assert all(not path.exists() for path in removed)
        assert all(path.exists() for path in (active, cohort_file, corrupt, fresh))


def test_purge_all_removes_fresh_abandoned_archive_but_keeps_locked_writer(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000.0
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    cohort = replace(
        load_cohort(cohort_file), provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=now)
    )
    abandoned = cohort_file.parent / ".placebo-npz-tmp-abandoned.npz"
    save_cohort(abandoned, cohort)
    utime(abandoned, (now - 1, now - 1))
    with npz_cohort_store._writer_archive(cohort_file.parent) as (active, stream):
        stream.write(abandoned.read_bytes())
        stream.flush()
        utime(active, (now - 1, now - 1))
        assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent, all_ages=True) == 1
        assert not abandoned.exists()
        assert active.exists()


@pytest.mark.parametrize("all_ages", [False, True])
def test_purge_rechecks_the_writer_temp_inode_before_unlinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_ages: bool
) -> None:
    now = 1_800_000_000
    old = now - 3601
    partial = tmp_path / ".placebo-npz-tmp-race.npz"
    partial.write_bytes(b"partial")
    utime(partial, (old, old))
    flock = fcntl.flock

    def replace_before_recheck(fd: int, operation: int) -> None:
        flock(fd, operation)
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"replacement inode")
        utime(replacement, (old, old))
        replacement.replace(partial)

    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    monkeypatch.setattr(fcntl, "flock", replace_before_recheck)
    assert npz_cohort_store.purge_coingecko_archives(tmp_path, all_ages=all_ages) == 0
    assert partial.read_bytes() == b"replacement inode"


def test_writer_retries_if_purge_all_unlinks_the_temp_before_locking(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = load_cohort(cohort_file)
    flock = fcntl.flock
    purged = False

    def purge_before_lock(fd: int, operation: int) -> None:
        nonlocal purged
        if operation == fcntl.LOCK_EX and not purged:
            purged = True
            assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent, all_ages=True) == 1
        flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", purge_before_lock)
    save_cohort(cohort_file, cohort)
    assert purged
    assert load_cohort(cohort_file).provenance.fingerprint == cohort.provenance.fingerprint


def test_failed_replace_cleans_up_named_writer_temp(cohort_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = load_cohort(cohort_file)
    previous = cohort_file.read_bytes()
    temps: list[Path] = []

    def fail_replace(path: Path, _target: Path) -> Path:
        temps.append(path)
        raise OSError("simulated replace failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        save_cohort(cohort_file, cohort)
    (temporary,) = temps
    assert temporary.name.startswith(".placebo-npz-tmp-")
    assert not temporary.exists()
    assert cohort_file.read_bytes() == previous


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("pools", "pool count exceeds 50000"),
        ("shape", "mayhem.*shape"),
        ("bytes", "uncompressed size exceeds"),
    ],
)
def test_load_validates_archive_layout_before_materializing_cohort_arrays(
    cohort_file: Path,
    materialized_arrays: list[str],
    monkeypatch: pytest.MonkeyPatch,
    defect: str,
    message: str,
) -> None:
    if defect == "bytes":
        with ZipFile(cohort_file) as archive:
            total = sum(member.file_size for member in archive.infolist())
        monkeypatch.setattr(npz_cohort_store, "_MAX_ARCHIVE_UNCOMPRESSED_BYTES", total - 1, raising=False)
    else:
        with np.load(cohort_file, allow_pickle=False) as archive:
            contents = dict(archive)
        if defect == "pools":
            metadata = json.loads(contents["metadata"].item())
            metadata["pool_ids"] = [f"pool-{i}" for i in range(50_001)]
            contents["metadata"] = np.array(json.dumps(metadata))
        else:
            contents["mayhem"] = contents["mayhem"][:, None]
        np.savez_compressed(cohort_file, **contents)
        assert materialized_arrays
        materialized_arrays.clear()

    with pytest.raises(ValueError, match=message):
        load_cohort(cohort_file)
    assert materialized_arrays == []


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

    message = "provenance" if changed == "synthetic" else "fingerprint"
    with pytest.raises(ValueError, match=message):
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


def test_unindexed_census_round_trip_and_fingerprint(cohort_file: Path) -> None:
    cohort = load_cohort(cohort_file)
    with_exclusions = replace(
        cohort,
        provenance=replace(cohort.provenance, fingerprint="", coingecko_unindexed_pool_ids=("last", "first")),
    )
    assert with_exclusions.provenance.fingerprint != cohort.provenance.fingerprint
    assert with_exclusions.evaluation_fingerprint == cohort.evaluation_fingerprint
    save_cohort(cohort_file, with_exclusions)
    with np.load(cohort_file, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())["provenance"]
    assert metadata["coingecko_unindexed_pool_ids"] == ["first", "last"]
    assert metadata["coingecko_unindexed_pool_count"] == len(with_exclusions.provenance.coingecko_unindexed_pool_ids)
    assert load_cohort(cohort_file).provenance == with_exclusions.provenance


def test_fingerprint_valid_coingecko_archive_over_one_percent_cannot_be_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acquired = 1_800_000_000
    monkeypatch.setattr(npz_cohort_store, "time", lambda: acquired)
    params = SyntheticParams(n_pools=98, n_global=12, min_pool_bars=8, max_pool_bars=12)
    cohort, _ = generate_cohort(params, seed=45)
    cohort = replace(
        cohort,
        provenance=Provenance(
            False, "fixture-market", 45, cohort.provenance.params, "coingecko", acquired_at_unix=acquired
        ),
    )
    # Fingerprint of this 98-row cohort with one exclusion, generated by cbc4469.
    fingerprint = "9c0c04876953b30d03a86688fb4b76d80dd4f6c6789b0f73c319a0604069f85c"
    path = tmp_path / f"{fingerprint}.npz"
    save_cohort(path, cohort)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        arrays = {name: archive[name] for name in COHORT_ARRAY_FIELDS}
    metadata["provenance"].update(
        fingerprint=fingerprint, coingecko_unindexed_pool_ids=["excluded"], coingecko_unindexed_pool_count=1
    )
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **arrays)

    with pytest.raises(ValueError, match="too_many_unindexed"):
        load_run_cohort(fingerprint, cohort_dir=tmp_path)


def test_previous_v5_archive_loads_by_its_original_fingerprint_without_unindexed_fields(cohort_file: Path) -> None:
    with np.load(cohort_file, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        arrays = {name: archive[name] for name in COHORT_ARRAY_FIELDS}
    del metadata["provenance"]["coingecko_unindexed_pool_ids"]
    del metadata["provenance"]["coingecko_unindexed_pool_count"]
    np.savez_compressed(cohort_file, metadata=np.array(json.dumps(metadata)), **arrays)

    reopened = load_run_cohort(cohort_file.stem, cohort_dir=cohort_file.parent).cohort
    assert reopened.provenance.fingerprint == cohort_file.stem
    assert reopened.provenance.coingecko_unindexed_pool_ids == ()
    assert reopened.provenance.coingecko_unindexed_pool_count == 0


def test_v4_archive_preserves_its_fingerprint_and_unspecified_snapshot_status(cohort_file: Path) -> None:
    # A v4 archive has no snapshot field, so its fingerprint omits that key. The synthetic arrays can differ in the
    # last bits between platforms' math libraries, so derive the v4 digest from this platform's arrays.
    # On the platform where v4 was written (b39e07b) this equals a1a55d5abbb143204264a01d69765a568cd5f70c….
    current = load_cohort(cohort_file)
    v4_digest = replace(
        current, provenance=replace(current.provenance, snapshot_missing_pool_ids=None, fingerprint="")
    ).provenance.fingerprint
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
    at_load, at_save, untouched, fresh, synthetic = (nested / f"{index:064x}.npz" for index in range(5))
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
    legacy = nested / f"{5:064x}.npz"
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
    assert result.stdout == "Removed 2 expired CoinGecko cohort archives (discovered recursively by format).\n"
    assert not untouched.exists()
    assert not legacy.exists()
    assert all(path.exists() for path in (fresh, synthetic, foreign))


@pytest.mark.parametrize("root", ["default", "relative", "absolute", "custom"])
def test_r4_purge_discovers_suffixless_archives_and_rejects_new_suffixless_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    generated, _ = generate_cohort(SyntheticParams(n_pools=1), seed=45)
    cohort = replace(
        generated, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=1_000)
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 1_000.0)
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / ("other-cache" if root == "custom" else ".cache")
    cohorts = directory / "cohorts"
    nested = cohorts / "old"
    nested.mkdir(parents=True)
    old = cohorts / "cohort-01"
    with pytest.raises(ValueError, match=r"\.npz"):
        save_cohort(old, cohort)
    assert not old.exists()
    current = old.with_suffix(".npz")
    save_cohort(current, cohort)
    current.rename(old)
    nested_cohort = nested / ("a" * 64 + ".npz")
    nested_cohort.write_bytes(old.read_bytes())
    daily = cohorts / "daily.npz"
    daily.write_bytes(old.read_bytes())
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_cohort = outside / "report.npz"
    outside_cohort.write_bytes(old.read_bytes())
    symlink = cohorts / ("b" * 64 + ".npz")
    symlink.symlink_to(outside_cohort)
    linked_dir = directory / "linked-dir"
    linked_dir.symlink_to(outside, target_is_directory=True)
    unrelated = cohorts / "experiment.npz"
    np.savez(unrelated, open=np.array([1.0]), tradeable=np.array([True]), metadata=np.array("user experiment"))
    scores = cohorts / ("c" * 64 + ".npz")
    calibration = directory / ("d" * 64 + ".npz")
    np.savez(scores, scores=np.array([1.0]))
    np.savez(calibration, calibration=np.array([0.0]))
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 87_401.0)
    arguments = {"default": [], "relative": [".cache"], "absolute": [str(directory)], "custom": [str(directory)]}
    result = CliRunner().invoke(app, ["cache", "purge", *arguments[root]])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Removed 3 expired CoinGecko cohort archives (discovered recursively by format).\n"
    assert all(not path.exists() for path in (old, nested_cohort, daily))
    assert all(path.exists() for path in (symlink, linked_dir, outside_cohort, unrelated, scores, calibration))


def test_purge_help_describes_recursive_format_discovery() -> None:
    result = CliRunner().invoke(app, ["cache", "purge", "--help"])
    assert result.exit_code == 0, result.output
    help_text = " ".join(result.stdout.split())
    assert "Remove expired CoinGecko cohort archives" in help_text
    assert "recursively by format" in help_text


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

    matching = v1_archive("legacy.archive", "data via COINGECKO/Analyst")
    different_provider = v1_archive("b" * 64 + ".npz", "notcoingecko service")
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 87_401.0)
    assert npz_cohort_store.purge_coingecko_archives(tmp_path) == 1
    assert not matching.exists()
    assert different_provider.exists()


def test_purge_rechecks_the_clock_after_a_fresh_replacement(cohort_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = load_cohort(cohort_file)
    old = replace(cohort, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=1_000))
    now = 1_000.0
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    save_cohort(cohort_file, old)
    purge_started = 100_000.0
    now = purge_started
    original_lock = npz_cohort_store._target_lock

    @contextmanager
    def replace_before_lock(target: Path) -> Generator[None]:
        nonlocal now
        if target == cohort_file and now == purge_started:
            now += 1
            monkeypatch.setattr(npz_cohort_store, "_target_lock", original_lock)
            fresh = replace(old, provenance=replace(old.provenance, fingerprint="", acquired_at_unix=now))
            save_cohort(target, fresh)
        with original_lock(target):
            yield

    monkeypatch.setattr(npz_cohort_store, "_target_lock", replace_before_lock)
    assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 0
    assert now == purge_started + 1
    assert load_cohort(cohort_file).provenance.acquired_at_unix == now


@pytest.mark.parametrize("elapsed", [3601, 25 * 3600], ids=["fresh", "expired"])
def test_purge_skips_a_writer_waiting_to_publish(
    cohort_file: Path, monkeypatch: pytest.MonkeyPatch, elapsed: int
) -> None:
    cohort = load_cohort(cohort_file)
    acquired = 1_800_000_000.0
    coingecko = replace(
        cohort, provenance=Provenance(False, "CoinGecko", None, {}, "coingecko", acquired_at_unix=acquired)
    )
    now = acquired
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now)
    original_lock = npz_cohort_store._target_lock
    checked = False

    @contextmanager
    def pause_publication(target: Path) -> Generator[None]:
        nonlocal now, checked
        if target == cohort_file and not checked:
            checked = True
            (temporary,) = cohort_file.parent.glob(".placebo-npz-tmp-*.npz")
            utime(temporary, (acquired, acquired))
            now = acquired + elapsed
            assert npz_cohort_store.purge_coingecko_archives(cohort_file.parent) == 0
            assert temporary.exists()
        with original_lock(target):
            yield

    monkeypatch.setattr(npz_cohort_store, "_target_lock", pause_publication)
    if elapsed > 24 * 3600:
        with pytest.raises(ValueError, match="24-hour"):
            save_cohort(cohort_file, coingecko)
        assert load_cohort(cohort_file).provenance.synthetic
    else:
        save_cohort(cohort_file, coingecko)
        assert load_cohort(cohort_file).provenance.acquired_at_unix == acquired
    assert checked
    assert list(cohort_file.parent.glob(".placebo-npz-tmp-*.npz")) == []


_FRESH_WRITER = """
import sys
from contextlib import contextmanager
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from resource import RUSAGE_SELF, getrusage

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
    target = tmp_path / ("a" * 64 + ".npz")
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
        purge = worker.submit(npz_cohort_store.purge_coingecko_archives, tmp_path)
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


@pytest.mark.slow
def test_final_window_archive_and_full_placebo_benchmark(tmp_path: Path) -> None:
    started = perf_counter()
    pools, bars = 8_000, 2_800
    params = SyntheticParams(n_pools=pools, n_global=bars, min_pool_bars=300, max_pool_bars=bars)
    cohort, _ = generate_cohort(params, seed=19)
    path = tmp_path / "final-window.npz"
    assert cohort.open.shape == (pools, bars)
    generated = perf_counter()
    save_cohort(path, cohort)
    fingerprint = cohort.provenance.fingerprint
    del cohort
    saved = perf_counter()
    loaded = load_cohort(path)
    assert loaded.provenance.fingerprint == fingerprint
    read = perf_counter()
    checkout = Path(__file__).resolve().parents[4]
    spec = parse_spec_json((checkout / "specs/examples/control.json").read_bytes())
    result = run_strategy(
        spec,
        fingerprint,
        load_cohort=lambda _: LoadedCohort(loaded),
        build_info=bootstrap.read_build_info,
        verified_n_trials=54,
    )
    elapsed = perf_counter() - started
    peak = getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    print(
        f"8000 x 2800: build={generated - started:.2f}s save={saved - generated:.2f}s load={read - saved:.2f}s "
        f"evaluate={started + elapsed - read:.2f}s wall={elapsed:.2f}s peak RSS={peak:.1f} MiB "
        f"archive={path.stat().st_size / 1024**2:.1f} MiB attempts={result.counts.attempts}"
    )
    assert len(result.placebo.replicate_means) == PLACEBO_B


def test_forward_archive_projection_covers_final_window_and_names_oversize() -> None:
    npz_cohort_store.check_projected_archive_size(8_000, 2_800)
    with pytest.raises(
        ValueError, match=r"uncompressed size exceeds 1,342,177,280 bytes.*projected size: [\d,]+ bytes"
    ):
        npz_cohort_store.check_projected_archive_size(20_000, 2_800)
