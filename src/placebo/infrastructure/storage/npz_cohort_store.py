"""Persist cohorts as NumPy arrays with versioned JSON metadata."""

import json
import math
import re
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from os import O_NOFOLLOW, O_NONBLOCK, O_RDONLY, fdopen, fstat
from os import open as open_fd
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from struct import Struct
from tempfile import NamedTemporaryFile
from time import time
from typing import IO, Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npy

from placebo.application.use_cases.run_strategy import MAX_CALENDAR_BARS
from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort, Provenance
from placebo.domain.errors import ExpiredCoinGeckoArchiveError

_FORMAT = "placebo/cohort-npz/v5"
_PRIOR_FORMAT = "placebo/cohort-npz/v4"
_COINGECKO_MAX_AGE_SECONDS = COINGECKO_COHORT_MAX_AGE_SECONDS
_COINGECKO_LABEL = re.compile(r"\bcoingecko\b", re.IGNORECASE)
_MAX_POOLS = 50_000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 1280 * 1024**2
_MAX_METADATA_BYTES = 32 * 1024**2
_MAX_PURGE_METADATA_BYTES = 512 * 1024**2
_MAX_NPY_HEADER_BYTES = 10_000
# Optional in v5. The first ZIP member holds a provider byte and a binary64 Unix timestamp.
_EXPIRY_MEMBER = "placebo-expiry-v1.bin"
_EXPIRY_HEADER = Struct("!Bd")
_MAX_COMPRESSED_EXPIRY_BYTES = 64
_TEMP_PREFIX = ".placebo-npz-tmp-"
_TEMP_GRACE_SECONDS = 3600
_PROVIDERS = ("fixture", "synthetic", "coingecko")
_NO_ACQUISITION = -1.0
_BAR_NDIM = 2
_BAR_ARRAY_FIELDS = frozenset(("open", "high", "low", "close", "volume_usd", "tradeable"))
_BOOL_ARRAY_FIELDS = frozenset(("tradeable", "alive_now", "mayhem"))
_LEGACY_FORMATS = {
    "placebo/cohort-npz/v1": "cohort NPZ v1 lacks migration reserves. Rebuild the cohort with opening facts",
    "placebo/cohort-npz/v2": "cohort NPZ v2 predates the shared cutoff and acquisition record. Rebuild the cohort",
    "placebo/cohort-npz/v3": "cohort NPZ v3 lacks candle_provider. Rebuild the cohort",
}
_PLACEBO_FORMATS = frozenset((_FORMAT, _PRIOR_FORMAT, *_LEGACY_FORMATS))
type _ExpiryOrigin = tuple[str | None, object]


def _lock_file(target: Path) -> Path:
    key = sha256(target.name.casefold().encode("utf-8", errors="surrogateescape")).hexdigest()
    return target.parent.resolve() / f".placebo-npz-{key}.lock"


@contextmanager
def _target_lock(target: Path) -> Generator[None]:
    from fcntl import LOCK_EX, flock  # noqa: PLC0415

    # Keep one stable file for all holders and waiters, including after target replacement.
    with _lock_file(target).open("ab") as lock:
        flock(lock.fileno(), LOCK_EX)
        yield


@contextmanager
def _writer_archive(directory: Path) -> Generator[tuple[Path, IO[bytes]]]:
    from fcntl import LOCK_EX, flock  # noqa: PLC0415

    while True:
        with NamedTemporaryFile(dir=directory, prefix=_TEMP_PREFIX, suffix=".npz", delete=False) as archive:
            temporary = Path(archive.name)
            try:
                # Lock the inode before writing any content and keep it locked through publication.
                flock(archive.fileno(), LOCK_EX)
                if not temporary.exists():
                    # An all-ages purge can lock and unlink the empty file first.
                    continue
                yield temporary, archive
                return
            finally:
                temporary.unlink(missing_ok=True)


def save_cohort(path: str | Path, cohort: Cohort) -> None:
    """Atomically save a cohort, its provenance and the Unix time of this save."""
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("cohort archive paths must end in .npz")
    provenance = cohort.provenance
    saved = time()
    _check_save_age(target, provenance, saved)
    _validate_dimensions(cohort.n_global, len(cohort.pool_ids))
    metadata = {
        "format": _FORMAT,
        "saved_at_unix": saved,
        "t0_unix": cohort.t0_unix,
        "n_global": cohort.n_global,
        "pool_ids": cohort.pool_ids,
        "provenance": {
            "synthetic": provenance.synthetic,
            "source": provenance.source,
            "candle_provider": provenance.candle_provider,
            "seed": provenance.seed,
            "params": dict(provenance.params),
            "fingerprint": provenance.fingerprint,
            "acquired_at_unix": provenance.acquired_at_unix,
            "no_trade_pool_ids": provenance.no_trade_pool_ids,
            "snapshot_missing_pool_ids": provenance.snapshot_missing_pool_ids,
            "coingecko_unindexed_pool_ids": provenance.coingecko_unindexed_pool_ids,
            "coingecko_unindexed_pool_count": provenance.coingecko_unindexed_pool_count,
        },
    }
    encoded = json.dumps(metadata, allow_nan=False, separators=(",", ":"), sort_keys=True)
    _validate_metadata_size(len(encoded) * np.dtype("U1").itemsize)
    arrays = {"metadata": np.array(encoded), **{name: getattr(cohort, name) for name in COHORT_ARRAY_FIELDS}}
    expiry = _EXPIRY_HEADER.pack(
        _PROVIDERS.index(provenance.candle_provider),
        _NO_ACQUISITION if provenance.acquired_at_unix is None else provenance.acquired_at_unix,
    )
    _validate_save_layout(cohort, arrays)
    try:
        with _writer_archive(target.parent) as (temporary, archive):
            with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
                output.writestr(_EXPIRY_MEMBER, expiry, compress_type=ZIP_STORED)
                for name, array in arrays.items():
                    with output.open(f"{name}.npy", "w", force_zip64=True) as member:
                        npy.write_array(member, array, version=(1, 0), allow_pickle=False)
            with _target_lock(target):
                _check_save_acquisition(provenance, now=time())
                temporary.replace(target)
    except ExpiredCoinGeckoArchiveError:
        remove_expired_coingecko_archive(target)
        raise


def load_cohort(
    path: str | Path,
    *,
    max_age: timedelta | None = None,
    remove_expired: bool = True,
    clock: Callable[[], float] | None = None,
) -> Cohort:
    """Read an NPZ without pickle and verify its arrays and provenance against the fingerprint.

    Remove expired CoinGecko archives by original acquisition age unless
    opened read-only. max_age can tighten reads without early deletion.
    """
    target = Path(path)
    try:
        return _load_cohort(target, clock=clock or time, max_age=max_age)
    except ExpiredCoinGeckoArchiveError:
        if remove_expired:
            try:
                remove_expired_coingecko_archive(target, clock=clock)
            except OSError as error:
                raise OSError(f"could not remove expired CoinGecko archive {target}: {error}") from error
        raise
    except (BadZipFile, EOFError) as error:
        raise ValueError(f"invalid cohort NPZ archive: {error}") from error


def _load_cohort(path: Path, *, clock: Callable[[], float], max_age: timedelta | None) -> Cohort:
    now = clock()
    with path.open("rb") as stream, ZipFile(stream) as archive:
        try:
            header = _read_expiry_header(archive)
            try:
                metadata = _read_metadata(archive)
            except Exception as error:
                if header is not None and header[0] == "coingecko":
                    _check_archive_deadline(_expiry_timestamp(stream, _valid_timestamp(header[1]), None), now)
                raise ValueError(f"invalid cohort NPZ metadata: {error}") from error
            origin = _metadata_origin(metadata)
            conflicting = header is not None and origin is not None and header != origin
            is_coingecko, acquired = _coingecko_acquisition(header, origin)
            expires_from = None
            if is_coingecko:
                expires_from = _expiry_timestamp(stream, acquired, _recorded_save_time(metadata))
                # Future timestamps on conflicting records fail the provenance check below.
                if not conflicting or expires_from is None or expires_from <= now:
                    _check_archive_deadline(expires_from, now)
            if conflicting:
                raise ValueError("conflicting provenance in cohort NPZ expiry header and metadata")
            if metadata["format"] in _LEGACY_FORMATS:
                raise ValueError(_LEGACY_FORMATS[metadata["format"]])
            if metadata["format"] not in (_FORMAT, _PRIOR_FORMAT):
                raise ValueError("unsupported cohort NPZ format")
            n_global = metadata["n_global"]
            pool_ids = metadata["pool_ids"]
            if not isinstance(pool_ids, list):
                raise ValueError("invalid cohort pool_ids metadata")
            _validate_dimensions(n_global, len(pool_ids))
            _validate_array_members(archive, len(pool_ids))
            saved = metadata["saved_at_unix"]
            _validate_save_time(saved)
            raw_provenance = metadata["provenance"]
            _decode_census(raw_provenance, metadata["format"])
            provenance = Provenance(**raw_provenance)
            if metadata["format"] == _PRIOR_FORMAT and provenance.is_coingecko:
                raise ValueError("CoinGecko cohort NPZ v4 lacks a verified origin. Rebuild the cohort")
            timestamp = expires_from if expires_from is not None else saved
            _check_max_age(timestamp, now=now, max_age=max_age)
            if not provenance.fingerprint:
                raise ValueError("missing cohort fingerprint")
            cohort = Cohort(
                t0_unix=metadata["t0_unix"],
                n_global=n_global,
                pool_ids=tuple(pool_ids),
                provenance=provenance,
                **{name: _read_array(archive, f"{name}.npy") for name in COHORT_ARRAY_FIELDS},
            )
        except (KeyError, TypeError) as error:
            raise ValueError("invalid cohort NPZ metadata or missing arrays") from error
    # Decompression and fingerprint verification take time: re-check every age bound right before returning.
    finished_at = clock()
    if is_coingecko:
        _check_archive_deadline(expires_from, finished_at)
    _check_max_age(timestamp, now=finished_at, max_age=max_age)
    return cohort


def _read_metadata(archive: ZipFile, *, max_bytes: int = _MAX_METADATA_BYTES) -> dict[str, Any]:
    member = archive.getinfo("metadata.npy")
    _validate_metadata_size(member.file_size, max_bytes=max_bytes)
    with archive.open(member) as stream:
        shape, dtype = _read_array_header(stream, member)
        if shape != () or dtype.kind not in ("U", "S"):
            raise ValueError("cohort metadata must be a scalar string")
    metadata = json.loads(_read_array(archive, member.filename).item())
    if not isinstance(metadata, dict):
        raise ValueError("invalid cohort NPZ metadata")
    return metadata


def _read_array_header(stream: IO[bytes], member: ZipInfo) -> tuple[tuple[int, ...], np.dtype]:
    version = npy.read_magic(stream)
    if version == (1, 0):
        length_bytes, reader = 2, npy.read_array_header_1_0
    elif version in ((2, 0), (3, 0)):
        # Version 3 uses UTF-8 header text. The primitive dtypes in this format have ASCII descriptors.
        length_bytes, reader = 4, npy.read_array_header_2_0
    else:
        raise ValueError(f"{member.filename} has an unsupported NPY version")
    length = stream.read(length_bytes)
    header_size = int.from_bytes(length, "little")
    if header_size > _MAX_NPY_HEADER_BYTES:
        raise ValueError(f"{member.filename} NPY header exceeds the size limit")
    header = BytesIO(length + stream.read(header_size))
    shape, _, dtype = reader(header, max_header_size=_MAX_NPY_HEADER_BYTES)
    if (
        dtype.hasobject
        or any(size < 0 for size in shape)
        or stream.tell() + math.prod(shape) * dtype.itemsize != member.file_size
    ):
        raise ValueError(f"{member.filename} NPY header does not match its uncompressed size or dtype")
    return shape, dtype


def _validate_save_time(saved: int | float) -> None:
    if type(saved) not in (int, float) or not math.isfinite(saved):
        raise ValueError("invalid cohort save timestamp")


def _validate_dimensions(n_global: int, n_pools: int) -> None:
    if type(n_global) is not int or n_global < 0:
        raise ValueError("invalid cohort n_global metadata")
    if n_global > MAX_CALENDAR_BARS:
        raise ValueError(f"calendar exceeds {MAX_CALENDAR_BARS} five-minute bars")
    if n_pools > _MAX_POOLS:
        raise ValueError(f"cohort pool count exceeds {_MAX_POOLS}")


def _validate_metadata_size(size: int, *, max_bytes: int = _MAX_METADATA_BYTES) -> None:
    if size > max_bytes:
        raise ValueError("cohort metadata exceeds the uncompressed size limit")


def _validate_total_size(size: int) -> None:
    if size > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        raise ValueError(
            f"cohort archive uncompressed size exceeds {_MAX_ARCHIVE_UNCOMPRESSED_BYTES:,} bytes "
            f"(actual or projected size: {size:,} bytes)"
        )


def check_projected_archive_size(n_pools: int, n_bars: int) -> None:
    """Budget for every scanned pool having a full-width row and for all headers and metadata."""
    _validate_dimensions(n_bars, n_pools)
    bar_bytes = sum(1 if name in _BOOL_ARRAY_FIELDS else 8 for name in _BAR_ARRAY_FIELDS)
    pool_bytes = sum(
        1 if name in _BOOL_ARRAY_FIELDS else 8 for name in COHORT_ARRAY_FIELDS if name not in _BAR_ARRAY_FIELDS
    )
    _validate_total_size(
        n_pools * (n_bars * bar_bytes + pool_bytes)
        + _MAX_METADATA_BYTES
        + len(COHORT_ARRAY_FIELDS) * (_MAX_NPY_HEADER_BYTES + 10)
        + _EXPIRY_HEADER.size
    )


def _validate_save_layout(cohort: Cohort, arrays: dict[str, np.ndarray]) -> None:
    total = _EXPIRY_HEADER.size
    for name, array in arrays.items():
        header = BytesIO()
        npy.write_array_header_1_0(header, npy.header_data_from_array_1_0(array))
        # NPY v1 starts with eight magic/version bytes and a two-byte header length.
        if header.tell() - 10 > _MAX_NPY_HEADER_BYTES:
            raise ValueError(f"{name}.npy NPY header exceeds the size limit")
        size = header.tell() + array.nbytes
        if name == "metadata":
            _validate_metadata_size(size)
        else:
            _validate_array_layout(name, array.shape, array.dtype, len(cohort.pool_ids), cohort.open.shape)
        total += size
    _validate_total_size(total)


def _validate_array_members(archive: ZipFile, n_pools: int) -> None:
    members = archive.infolist()
    _validate_total_size(sum(member.file_size for member in members))
    if len({member.filename for member in members}) != len(members):
        raise ValueError("cohort archive has duplicate member names")

    bar_shape: tuple[int, ...] | None = None
    for name in COHORT_ARRAY_FIELDS:
        member = archive.getinfo(f"{name}.npy")
        with archive.open(member) as stream:
            shape, dtype = _read_array_header(stream, member)
        if name == "open":
            bar_shape = shape
        _validate_array_layout(name, shape, dtype, n_pools, bar_shape)


def _validate_array_layout(
    name: str, shape: tuple[int, ...], dtype: np.dtype, n_pools: int, bar_shape: tuple[int, ...] | None
) -> None:
    if name in _BAR_ARRAY_FIELDS:
        if (
            len(shape) != _BAR_NDIM
            or shape[0] != n_pools
            or shape[1] > MAX_CALENDAR_BARS
            or (n_pools and shape[1] == 0)
        ):
            raise ValueError(f"{name} has invalid cohort bar array shape {shape}")
        if shape != bar_shape:
            raise ValueError(f"{name} must have the same shape as open")
    elif shape != (n_pools,):
        raise ValueError(f"{name} must have shape [{n_pools}]")
    expected = np.bool_ if name in _BOOL_ARRAY_FIELDS else np.float64 if name in _BAR_ARRAY_FIELDS else np.int64
    if dtype.newbyteorder("=") != np.dtype(expected):
        raise ValueError(f"{name} has invalid cohort array dtype {dtype}")


def _read_array(archive: ZipFile, name: str) -> np.ndarray:
    with archive.open(name) as stream:
        return npy.read_array(stream, allow_pickle=False)


def _decode_census(raw: dict[str, object], archive_format: str) -> None:
    no_trade_ids = raw["no_trade_pool_ids"]
    if not isinstance(no_trade_ids, list):
        raise ValueError("invalid cohort no-trade census metadata")
    raw["no_trade_pool_ids"] = tuple(no_trade_ids)
    unindexed = raw.get("coingecko_unindexed_pool_ids", [])
    count = raw.pop("coingecko_unindexed_pool_count", 0)
    if not isinstance(unindexed, list) or type(count) is not int or count != len(unindexed):
        raise ValueError("invalid cohort CoinGecko unindexed census metadata")
    raw["coingecko_unindexed_pool_ids"] = tuple(unindexed)
    if archive_format == _FORMAT:
        missing = raw["snapshot_missing_pool_ids"]
        if missing is not None:
            if not isinstance(missing, list):
                raise ValueError("invalid cohort unknown-snapshot metadata")
            raw["snapshot_missing_pool_ids"] = tuple(missing)
    elif "snapshot_missing_pool_ids" in raw:
        raise ValueError("unexpected unknown-snapshot metadata in cohort NPZ v4")


def _check_save_acquisition(provenance: Provenance, *, now: float) -> None:
    if provenance.is_coingecko:
        acquired = provenance.acquired_at_unix
        if acquired is None or acquired > now:
            raise ValueError("invalid or future CoinGecko acquisition timestamp")
        _check_archive_deadline(acquired, now)


def _check_max_age(timestamp: int | float, *, now: float, max_age: timedelta | None) -> None:
    if max_age is not None and not 0 <= now - timestamp <= max_age.total_seconds():
        raise ValueError("cohort timestamp is outside max_age")


def _check_save_age(path: Path, provenance: Provenance, now: float) -> None:
    _validate_save_time(now)
    try:
        _check_save_acquisition(provenance, now=now)
    except ExpiredCoinGeckoArchiveError:
        remove_expired_coingecko_archive(path)
        raise


def _metadata_origin(metadata: dict[str, Any]) -> _ExpiryOrigin | None:
    archive_format = metadata.get("format")
    provenance = metadata.get("provenance")
    if not isinstance(archive_format, str) or not isinstance(provenance, dict):
        return None

    acquired = provenance.get("acquired_at_unix")
    if archive_format in (_FORMAT, _PRIOR_FORMAT):
        provider = provenance.get("candle_provider")
    elif archive_format in _LEGACY_FORMATS:
        source = provenance.get("source")
        if provenance.get("synthetic") is True:
            provider = "synthetic"
        elif isinstance(source, str) and source:
            provider = "coingecko" if _COINGECKO_LABEL.search(source) else "fixture"
        else:
            provider = None
    else:
        return None
    if not isinstance(provider, str) or provider not in _PROVIDERS:
        provider = None
    return provider, acquired


def _recorded_save_time(metadata: dict[str, Any]) -> object:
    archive_format = metadata.get("format")
    if isinstance(archive_format, str) and archive_format in _PLACEBO_FORMATS:
        return metadata.get("saved_at_unix")
    return None


def _valid_timestamp(timestamp: object) -> int | float | None:
    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool) and 0 <= timestamp < math.inf:
        return timestamp
    return None


def _decode_expiry_header(payload: bytes) -> _ExpiryOrigin | None:
    if len(payload) != _EXPIRY_HEADER.size:
        return None
    provider, acquired = _EXPIRY_HEADER.unpack(payload)
    name = _PROVIDERS[provider] if provider < len(_PROVIDERS) else None
    return name, None if acquired == _NO_ACQUISITION else acquired


def _read_expiry_header(archive: ZipFile) -> _ExpiryOrigin | None:
    if archive.namelist().count(_EXPIRY_MEMBER) != 1:
        return None
    member = archive.getinfo(_EXPIRY_MEMBER)
    if member.file_size != _EXPIRY_HEADER.size or not 0 < member.compress_size <= _MAX_COMPRESSED_EXPIRY_BYTES:
        return None
    try:
        with archive.open(member) as stream:
            return _decode_expiry_header(stream.read(_EXPIRY_HEADER.size))
    except Exception:
        # A damaged member does not invalidate independent provenance in metadata.
        return None


def _coingecko_acquisition(*origins: _ExpiryOrigin | None) -> tuple[bool, int | float | None]:
    known = [origin for origin in origins if origin is not None]
    if not any(provider == "coingecko" for provider, _ in known):
        return False, None
    times = (_valid_timestamp(acquired) for _, acquired in known)
    return True, min((timestamp for timestamp in times if timestamp is not None), default=None)


def _expiry_timestamp(stream: IO[bytes], acquired: int | float | None, saved: object) -> int | float | None:
    if acquired is not None:
        return acquired
    if saved is None:
        try:
            saved = fstat(stream.fileno()).st_mtime
        except OSError:
            return None
    return _valid_timestamp(saved)


def _check_archive_deadline(acquired: int | float | None, now: float) -> None:
    if _acquisition_needs_purge(acquired, now):
        raise ExpiredCoinGeckoArchiveError("invalid CoinGecko origin or archive exceeds the 24-hour ceiling")


def _acquisition_needs_purge(acquired: int | float | None, now: float) -> bool:
    return acquired is None or not now - _COINGECKO_MAX_AGE_SECONDS <= acquired <= now


def _archive_needs_removal(path: Path, now: float | None, *, max_metadata_bytes: int) -> bool:
    from fcntl import LOCK_NB, LOCK_SH, flock  # noqa: PLC0415

    try:
        if not S_ISREG(path.lstat().st_mode):
            return False
        with fdopen(open_fd(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK), "rb") as stream:
            if not S_ISREG(fstat(stream.fileno()).st_mode):
                return False
            flock(stream.fileno(), LOCK_SH | LOCK_NB)
            with ZipFile(stream) as archive:
                return _coingecko_archive_matches(archive, stream, now, max_metadata_bytes=max_metadata_bytes)
    except Exception:
        # Unreadable ZIPs and files locked by an active writer do not qualify for removal.
        return False


def _coingecko_archive_matches(
    archive: ZipFile, stream: IO[bytes], now: float | None, *, max_metadata_bytes: int
) -> bool:
    header = _read_expiry_header(archive)
    if header is not None and header[0] == "coingecko":
        acquired = _valid_timestamp(header[1])
        if now is None or (acquired is not None and acquired < now - _COINGECKO_MAX_AGE_SECONDS):
            # Any acquisition time in metadata can only move this deadline earlier.
            return True
    try:
        metadata = _read_metadata(archive, max_bytes=max_metadata_bytes)
    except Exception:
        metadata = {}
    is_coingecko, acquired = _coingecko_acquisition(header, _metadata_origin(metadata))
    return is_coingecko and (
        now is None or _acquisition_needs_purge(_expiry_timestamp(stream, acquired, _recorded_save_time(metadata)), now)
    )


def remove_expired_coingecko_archive(path: Path, *, clock: Callable[[], float] | None = None) -> bool:
    """Recheck the current archive's age under the writer's lock before unlinking."""
    return _remove_coingecko_archive(path, clock=clock or time)


def _remove_coingecko_archive(
    path: Path, *, clock: Callable[[], float | None], max_metadata_bytes: int = _MAX_METADATA_BYTES
) -> bool:
    if not _archive_needs_removal(path, clock(), max_metadata_bytes=max_metadata_bytes):
        return False
    with _target_lock(path):
        if not _archive_needs_removal(path, clock(), max_metadata_bytes=max_metadata_bytes):
            return False
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True


def purge_coingecko_archives(directory: Path, *, all_ages: bool = False) -> int:
    """Recursively discover CoinGecko cohort archives by format and remove eligible files."""
    clock = (lambda: None) if all_ages else time
    removed = 0
    for root, _, files in directory.resolve().walk():
        for name in files:
            path = root / name
            if name.startswith(_TEMP_PREFIX) and name.endswith(".npz"):
                removed += _remove_abandoned_writer_archive(path, all_ages=all_ages)
            else:
                removed += _remove_coingecko_archive(path, clock=clock, max_metadata_bytes=_MAX_PURGE_METADATA_BYTES)
    return removed


def _remove_abandoned_writer_archive(path: Path, *, all_ages: bool) -> bool:
    from fcntl import LOCK_EX, LOCK_NB, flock  # noqa: PLC0415

    try:
        before = path.lstat()
        if not S_ISREG(before.st_mode) or (not all_ages and time() - before.st_mtime < _TEMP_GRACE_SECONDS):
            return False
        with fdopen(open_fd(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK), "rb") as stream:
            inode = fstat(stream.fileno())
            if not S_ISREG(inode.st_mode) or not samestat(before, inode):
                return False
            flock(stream.fileno(), LOCK_EX | LOCK_NB)
            current = path.lstat()
            if not samestat(inode, current) or (not all_ages and time() - current.st_mtime < _TEMP_GRACE_SECONDS):
                return False
            path.unlink()
    except FileNotFoundError, BlockingIOError:
        return False
    return True
