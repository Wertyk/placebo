"""Resolve a run cohort without making CoinGecko calls."""

import json
import re
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from time import time
from typing import Literal

from placebo.application.use_cases.build_cohort import COINGECKO_COHORT_ENDPOINTS
from placebo.application.use_cases.run_strategy import LoadedCohort
from placebo.domain.cohort.model import COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort
from placebo.infrastructure.cache.sqlite_ttl import cache_directory, local_cache_path
from placebo.infrastructure.storage.npz_cohort_store import (
    ExpiredCoinGeckoArchiveError,
    load_cohort,
    remove_expired_coingecko_archive,
)
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort

_FINGERPRINT = re.compile(r"[a-f0-9]{64}")


class CohortUnavailableError(ValueError):
    """The requested archive is missing or expired."""


@dataclass(frozen=True, slots=True)
class CohortSummary:
    fingerprint: str
    label: Literal["real", "synthetic"]
    window_start: int
    window_end: int
    acquired_at: int | float | None
    expires_at: int | float | None
    pools_with_candles: int
    survivors: int
    dead: int | None
    no_trade_pools: int


_SUMMARY_CAPACITY = 64
_summary_cache: OrderedDict[tuple[Path, int, int], CohortSummary] = OrderedDict()
_summary_lock = Lock()


def load_run_cohort(
    reference: str | int, *, cohort_dir: Path | None = None, clock: Callable[[], float] | None = None
) -> LoadedCohort:
    if isinstance(reference, int):
        cohort, _ = generate_cohort(SyntheticParams(), reference)
        return LoadedCohort(cohort)

    by_fingerprint = _FINGERPRINT.fullmatch(reference) is not None
    if cohort_dir is not None:
        if not by_fingerprint:
            raise CohortUnavailableError("unknown cohort fingerprint")
        path = cohort_dir / f"{reference}.npz"
        # Local writes to the trusted cohort directory can already replace the archive.
        if path.is_symlink() or not path.is_file():
            raise CohortUnavailableError("unknown cohort fingerprint")
    elif by_fingerprint:
        path = local_cache_path(cache_directory() / "cohorts" / f"{reference}.npz")
    else:
        path = Path(reference).resolve()

    try:
        # S2: an expired CoinGecko archive is purged through the locked removal on any read, HTTP included.
        cohort = load_cohort(path, clock=clock)
    except FileNotFoundError:
        if cohort_dir is not None:
            raise CohortUnavailableError("unknown cohort fingerprint") from None
        raise ValueError(f"cohort archive not found: {path}") from None
    except ExpiredCoinGeckoArchiveError:
        if cohort_dir is not None:
            raise CohortUnavailableError("unknown cohort fingerprint") from None
        raise
    if by_fingerprint and reference != cohort.provenance.fingerprint:
        raise ValueError("requested cohort fingerprint does not match the archive")
    return describe_run_cohort(cohort)


def describe_run_cohort(cohort: Cohort) -> LoadedCohort:
    used, dispatched = _source_endpoints(cohort)
    return LoadedCohort(
        cohort,
        coingecko_endpoints=used or (),
        coingecko_endpoints_complete=used is not None and dispatched is not None,
        coingecko_dispatched_endpoints=dispatched or (),
    )


def _source_endpoints(cohort: Cohort) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    metadata = cohort.provenance
    if not metadata.is_coingecko:
        return (), ()
    used = _read_endpoints(metadata.params.get("coingecko_endpoints"))
    dispatched = _read_endpoints(metadata.params.get("coingecko_dispatched_endpoints"))
    return used, dispatched


def _read_endpoints(encoded: str | int | float | None) -> tuple[str, ...] | None:
    if not isinstance(encoded, str):
        return None
    try:
        endpoints = json.loads(encoded)
    except ValueError, RecursionError:
        return None
    if not isinstance(endpoints, list) or any(
        not isinstance(endpoint, str) or endpoint not in COINGECKO_COHORT_ENDPOINTS for endpoint in endpoints
    ):
        return None
    return tuple(sorted(set(endpoints)))


def read_cohort_summaries(cohort_dir: Path, *, clock: Callable[[], float] = time) -> tuple[CohortSummary, ...]:
    summaries = []
    for path in cohort_dir.resolve().glob("*.npz"):
        if _FINGERPRINT.fullmatch(path.stem) is None:
            continue
        try:
            attributes = path.lstat()
            if not S_ISREG(attributes.st_mode):
                continue
            summary = _archive_summary(path, attributes.st_mtime_ns, attributes.st_size, clock)
        except OSError, ValueError:
            continue
        key = (path, attributes.st_mtime_ns, attributes.st_size)
        if _available_summary(key, summary, clock(), clock):
            summaries.append((key, summary))
    now = clock()
    available = (summary for key, summary in summaries if _available_summary(key, summary, now, clock))
    return tuple(sorted(available, key=lambda row: (row.acquired_at or 0, row.fingerprint), reverse=True))


def _available_summary(
    key: tuple[Path, int, int], summary: CohortSummary, now: float, clock: Callable[[], float]
) -> bool:
    if summary.expires_at is None:
        return True
    if now < summary.expires_at:
        return summary.acquired_at is not None and summary.acquired_at <= now
    with _summary_lock:
        _summary_cache.pop(key, None)
    # Keep the archive excluded even if the cache directory cannot be written.
    with suppress(OSError):
        remove_expired_coingecko_archive(key[0], clock=clock)
    return False


def _archive_summary(path: Path, mtime: int, size: int, clock: Callable[[], float]) -> CohortSummary:
    key = (path, mtime, size)
    with _summary_lock:
        summary = _summary_cache.get(key)
        if summary is None:
            summary = _load_summary(path, clock)
            _summary_cache[key] = summary
            if len(_summary_cache) > _SUMMARY_CAPACITY:
                _summary_cache.popitem(last=False)
        _summary_cache.move_to_end(key)
        return summary


def _load_summary(path: Path, clock: Callable[[], float]) -> CohortSummary:
    cohort = load_run_cohort(path.stem, cohort_dir=path.parent, clock=clock).cohort
    acquired = cohort.provenance.acquired_at_unix
    real = cohort.provenance.is_coingecko
    survivors = int(cohort.alive_now.sum())
    missing = cohort.provenance.snapshot_missing_pool_ids
    return CohortSummary(
        fingerprint=cohort.provenance.fingerprint,
        label="real" if real else "synthetic",
        window_start=cohort.t0_unix,
        window_end=cohort.t_end_unix,
        acquired_at=acquired,
        expires_at=acquired + COINGECKO_COHORT_MAX_AGE_SECONDS if real and acquired is not None else None,
        pools_with_candles=len(cohort.pool_ids),
        survivors=survivors,
        dead=len(cohort.pool_ids) - survivors - len(missing) if missing is not None else None,
        no_trade_pools=cohort.provenance.no_trade_pool_count,
    )
