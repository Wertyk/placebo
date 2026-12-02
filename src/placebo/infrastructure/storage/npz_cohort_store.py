"""Persist cohorts as NumPy arrays with versioned JSON metadata."""

import json
import math
import re
from collections.abc import Generator
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time
from zipfile import BadZipFile, is_zipfile

import numpy as np

from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Cohort, Provenance

_FORMAT = "placebo/cohort-npz/v5"
_PRIOR_FORMAT = "placebo/cohort-npz/v4"
_COINGECKO_MAX_AGE_SECONDS = timedelta(hours=24).total_seconds()
_COINGECKO_LABEL = re.compile(r"\bcoingecko\b", re.IGNORECASE)
_LEGACY_FORMATS = {
    "placebo/cohort-npz/v1": "cohort NPZ v1 lacks migration reserves. Rebuild the cohort with opening facts",
    "placebo/cohort-npz/v2": "cohort NPZ v2 predates the shared cutoff and acquisition record. Rebuild the cohort",
    "placebo/cohort-npz/v3": "cohort NPZ v3 lacks candle_provider. Rebuild the cohort",
}


class _ExpiredCoinGeckoArchiveError(ValueError):
    """The archive has exceeded the provider's absolute acquisition age."""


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


def save_cohort(path: str | Path, cohort: Cohort) -> None:
    """Atomically save a cohort, its provenance and the Unix time of this save."""
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("cohort archive paths must end in .npz")
    provenance = cohort.provenance
    saved = time()
    _check_save_age(target, provenance, saved)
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
        },
    }
    arrays = {name: getattr(cohort, name) for name in COHORT_ARRAY_FIELDS}
    encoded = np.array(json.dumps(metadata, allow_nan=False, separators=(",", ":"), sort_keys=True))
    with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete_on_close=False) as archive:
        np.savez_compressed(archive, metadata=encoded, **arrays)
        archive.close()
        try:
            with _target_lock(target):
                _check_age(provenance, saved, now=time())
                Path(archive.name).replace(target)
        except _ExpiredCoinGeckoArchiveError:
            _remove_if_expired(target, time())
            raise


def load_cohort(path: str | Path, *, max_age: timedelta | None = None) -> Cohort:
    """Read an NPZ without pickle and verify its arrays and provenance against the fingerprint.

    Remove expired CoinGecko archives by original acquisition age. max_age
    can tighten reads, with no deletion before the absolute 24-hour limit.
    """
    target = Path(path)
    now = time()
    try:
        return _load_cohort(target, now=now, max_age=max_age)
    except _ExpiredCoinGeckoArchiveError:
        _remove_if_expired(target, time())
        raise


def _load_cohort(path: Path, *, now: float, max_age: timedelta | None) -> Cohort:
    with np.load(path, allow_pickle=False) as archive:
        try:
            metadata = json.loads(archive["metadata"].item())
            if _metadata_is_expired(metadata, now):
                raise _ExpiredCoinGeckoArchiveError("CoinGecko archive exceeds the 24-hour ceiling")
            if metadata["format"] in _LEGACY_FORMATS:
                raise ValueError(_LEGACY_FORMATS[metadata["format"]])
            if metadata["format"] not in (_FORMAT, _PRIOR_FORMAT):
                raise ValueError("unsupported cohort NPZ format")
            saved = metadata["saved_at_unix"]
            if type(saved) not in (int, float) or not math.isfinite(saved):
                raise ValueError("invalid cohort save timestamp")
            raw_provenance = metadata["provenance"]
            _decode_census(raw_provenance, metadata["format"])
            provenance = Provenance(**raw_provenance)
            if metadata["format"] == _PRIOR_FORMAT and provenance.is_coingecko:
                raise ValueError("CoinGecko cohort NPZ v4 lacks a verified origin. Rebuild the cohort")
            _check_age(provenance, saved, now=now, max_age=max_age)
            if not provenance.fingerprint:
                raise ValueError("missing cohort fingerprint")
            pool_ids = metadata["pool_ids"]
            if not isinstance(pool_ids, list):
                raise ValueError("invalid cohort pool_ids metadata")
            cohort = Cohort(
                t0_unix=metadata["t0_unix"],
                n_global=metadata["n_global"],
                pool_ids=tuple(pool_ids),
                provenance=provenance,
                **{name: archive[name] for name in COHORT_ARRAY_FIELDS},
            )
        except (KeyError, TypeError) as error:
            raise ValueError("invalid cohort NPZ metadata or missing arrays") from error
    # Decompression and fingerprint verification take time: re-check every age bound right before returning.
    _check_age(provenance, saved, now=time(), max_age=max_age)
    return cohort


def _decode_census(raw: dict[str, object], archive_format: str) -> None:
    no_trade_ids = raw["no_trade_pool_ids"]
    if not isinstance(no_trade_ids, list):
        raise ValueError("invalid cohort no-trade census metadata")
    raw["no_trade_pool_ids"] = tuple(no_trade_ids)
    if archive_format == _FORMAT:
        missing = raw["snapshot_missing_pool_ids"]
        if missing is not None:
            if not isinstance(missing, list):
                raise ValueError("invalid cohort unknown-snapshot metadata")
            raw["snapshot_missing_pool_ids"] = tuple(missing)
    elif "snapshot_missing_pool_ids" in raw:
        raise ValueError("unexpected unknown-snapshot metadata in cohort NPZ v4")


def _check_age(provenance: Provenance, saved: int | float, *, now: float, max_age: timedelta | None = None) -> None:
    timestamp = saved
    if provenance.is_coingecko:
        acquired = provenance.acquired_at_unix
        if acquired is None or acquired > now:
            raise ValueError("invalid or future CoinGecko acquisition timestamp")
        if acquired < now - _COINGECKO_MAX_AGE_SECONDS:
            raise _ExpiredCoinGeckoArchiveError("CoinGecko archive exceeds the 24-hour ceiling")
        timestamp = acquired
    if max_age is not None and not 0 <= now - timestamp <= max_age.total_seconds():
        raise ValueError("cohort timestamp is outside max_age")


def _check_save_age(path: Path, provenance: Provenance, now: float) -> None:
    try:
        _check_age(provenance, now, now=now)
    except _ExpiredCoinGeckoArchiveError:
        _remove_if_expired(path, now)
        raise


def _metadata_is_expired(metadata: object, now: float) -> bool:
    if not isinstance(metadata, dict) or not isinstance(provenance := metadata.get("provenance"), dict):
        return False
    acquired = provenance.get("acquired_at_unix")
    archive_format = metadata.get("format")
    if archive_format in (_FORMAT, _PRIOR_FORMAT):
        if provenance.get("candle_provider") != "coingecko":
            return False
    elif isinstance(archive_format, str) and archive_format in _LEGACY_FORMATS:
        source = provenance.get("source")
        if (
            provenance.get("synthetic") is not False
            or not isinstance(source, str)
            or _COINGECKO_LABEL.search(source) is None
        ):
            return False
        # Older archives can be identified as stale by their save time if acquisition is unknown.
        if acquired is None:
            acquired = metadata.get("saved_at_unix")
    else:
        return False
    return (
        isinstance(acquired, (int, float))
        and not isinstance(acquired, bool)
        and 0 <= acquired < now - _COINGECKO_MAX_AGE_SECONDS
    )


def _file_is_expired(path: Path, now: float) -> bool:
    try:
        if path.is_symlink():
            return False
        with path.open("rb") as stream:
            if not is_zipfile(stream):
                return False
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].item())
        return _metadata_is_expired(metadata, now)
    except BadZipFile, EOFError, FileNotFoundError, IsADirectoryError, KeyError, TypeError, ValueError:
        return False


def _remove_if_expired(path: Path, now: float) -> bool:
    # Ignore unrelated files without creating lock sidecars for them.
    if not _file_is_expired(path, now):
        return False
    with _target_lock(path):
        if not _file_is_expired(path, now):
            return False
        path.unlink(missing_ok=True)
        return True


def purge_expired_coingecko_archives(directory: Path) -> int:
    """Recursively remove expired CoinGecko cohort archives by metadata."""
    now = time()
    return sum(_remove_if_expired(path, now) for path in directory.rglob("*") if path.is_file())
