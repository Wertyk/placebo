"""Validated NumPy cohorts on the shared five-minute grid."""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from placebo.domain.errors import ExpiredCoinGeckoArchiveError

BAR_SECONDS = 300
COINGECKO_COHORT_MAX_AGE_SECONDS = 24 * 60 * 60
MAX_GLOBAL_BARS = int(np.iinfo(np.int64).max)
_BAR_NDIM = 2
_MAX_BASE_DECIMALS = 18
_PRICE_FIELDS = ("open", "high", "low", "close")
_POOL_INT_FIELDS = ("g0", "n_bars", "open_q0_lamports", "open_b0_raw", "base_decimals")
_POOL_BOOL_FIELDS = ("alive_now", "mayhem")
COHORT_ARRAY_FIELDS = (*_PRICE_FIELDS, "volume_usd", "tradeable", *_POOL_INT_FIELDS, *_POOL_BOOL_FIELDS)
type CandleProvider = Literal["coingecko", "synthetic", "fixture"]


def exceeds_unindexed_limit(unindexed_count: int, migration_count: int) -> bool:
    """Apply the 1% limit without rounding down the exclusion percentage."""
    return 100 * unindexed_count > migration_count


def _validate_pool_ids(pool_ids: tuple[str, ...], field: str) -> None:
    if not isinstance(pool_ids, tuple) or any(type(pool_id) is not str or not pool_id for pool_id in pool_ids):
        raise ValueError(f"{field} must be a tuple of nonempty strings")
    if len(set(pool_ids)) != len(pool_ids):
        raise ValueError(f"{field} must be unique")


@dataclass(frozen=True, slots=True)
class Provenance:
    """Source metadata. Surface the synthetic label on every demo using this cohort.

    An empty fingerprint requests computation by the Cohort constructor.
    Clear it when using this metadata to construct a revised cohort.
    """

    synthetic: bool
    source: str
    seed: int | None
    params: Mapping[str, int | float | str]
    candle_provider: CandleProvider
    fingerprint: str = ""
    acquired_at_unix: int | float | None = None
    no_trade_pool_ids: tuple[str, ...] = ()
    # None denotes cohorts that did not record per-row snapshot certainty.
    snapshot_missing_pool_ids: tuple[str, ...] | None = None
    coingecko_unindexed_pool_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self._validate_source()
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("provenance seed must be an integer or None")
        if not isinstance(self.params, Mapping):
            raise ValueError("provenance params must be a mapping")
        params = dict(self.params)
        for key, value in params.items():
            if not isinstance(key, str) or type(value) not in (int, float, str):
                raise ValueError("provenance params require string keys and int, float or str values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("provenance float params must be finite")
        if not isinstance(self.fingerprint, str):
            raise ValueError("provenance fingerprint must be a string")
        acquired = self.acquired_at_unix
        if acquired is None:
            if self.is_coingecko:
                raise ValueError("CoinGecko provenance requires its original acquisition timestamp")
        elif type(acquired) not in (int, float) or not math.isfinite(acquired) or acquired < 0:
            raise ValueError("acquired_at_unix must be a finite nonnegative Unix timestamp")
        _validate_pool_ids(self.no_trade_pool_ids, "no_trade_pool_ids")
        unindexed = self.coingecko_unindexed_pool_ids
        _validate_pool_ids(unindexed, "coingecko_unindexed_pool_ids")
        if set(unindexed).intersection(self.no_trade_pool_ids):
            raise ValueError("unindexed census IDs cannot also be no-trade census IDs")
        object.__setattr__(self, "coingecko_unindexed_pool_ids", tuple(sorted(unindexed)))
        missing = self.snapshot_missing_pool_ids
        if missing is not None:
            _validate_pool_ids(missing, "snapshot_missing_pool_ids")
            object.__setattr__(self, "snapshot_missing_pool_ids", tuple(sorted(missing)))
        object.__setattr__(self, "params", MappingProxyType(params))

    def _validate_source(self) -> None:
        if type(self.synthetic) is not bool or not isinstance(self.source, str) or not self.source:
            raise ValueError("provenance requires a boolean synthetic label and a nonempty source")
        if type(self.candle_provider) is not str or self.candle_provider not in ("coingecko", "synthetic", "fixture"):
            raise ValueError("invalid candle_provider")
        synthetic_source = self.source.casefold().startswith("synthetic")
        if not self.synthetic and (self.candle_provider == "synthetic" or synthetic_source):
            raise ValueError("contradictory synthetic provenance labels")
        if self.synthetic and self.is_coingecko:
            raise ValueError("contradictory synthetic provenance labels")

    @property
    def is_coingecko(self) -> bool:
        return self.candle_provider == "coingecko"

    def is_current_coingecko(self, now: float) -> bool:
        acquired = self.acquired_at_unix
        return self.is_coingecko and acquired is not None and 0 <= now - acquired < COINGECKO_COHORT_MAX_AGE_SECONDS

    def require_current_coingecko(self, now: float) -> None:
        if self.is_coingecko and not self.is_current_coingecko(now):
            raise ExpiredCoinGeckoArchiveError("invalid CoinGecko origin or archive exceeds the 24-hour ceiling")

    @property
    def no_trade_pool_count(self) -> int:
        return len(self.no_trade_pool_ids)

    @property
    def coingecko_unindexed_pool_count(self) -> int:
        return len(self.coingecko_unindexed_pool_ids)


@dataclass(frozen=True, slots=True, eq=False)
class Cohort:
    """Immutable snapshots of pool bars and their global grid coordinates.

    Pool row p, local bar i starts at t0_unix + 300 * (g0[p] + i).
    OHLC is float64 SOL per token, volume is float64 USD. All candle
    arrays have the same [n_pools, L] shape. Bars before n_bars[p] are
    in the observed window, including inactive bars. The remainder is
    padding. Every non-tradeable bar has zero volume and all four prices
    equal to the previous close. Bar zero is always tradeable.

    All rows run through the same observation cutoff, including inactive
    bars after death. Opening reserves are fixed at migration, in effective
    WSOL lamports and raw base token units.

    For CoinGecko cohorts with the provenance parameter
    ``survivor_volume_24h_usd``, alive_now is true when the pool's fresh
    build-time 24-hour USD volume meets or exceeds that threshold ($1,000).
    Unknown snapshots are false and listed in provenance.snapshot_missing_pool_ids.

    WARNING: alive_now is a snapshot for the naive-survivors ladder step
    only. NEVER use it for historical eligibility, features, signals or fills.
    """

    t0_unix: int
    n_global: int
    pool_ids: tuple[str, ...]
    g0: NDArray[np.int64]
    n_bars: NDArray[np.int64]
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume_usd: NDArray[np.float64]
    tradeable: NDArray[np.bool_]
    alive_now: NDArray[np.bool_]
    open_q0_lamports: NDArray[np.int64]
    open_b0_raw: NDArray[np.int64]
    base_decimals: NDArray[np.int64]
    mayhem: NDArray[np.bool_]
    provenance: Provenance
    evaluation_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        self._validate_grid()
        for name in COHORT_ARRAY_FIELDS:
            if name in _POOL_INT_FIELDS:
                dtype = np.dtype(np.int64)
            elif name in (*_POOL_BOOL_FIELDS, "tradeable"):
                dtype = np.dtype(np.bool_)
            else:
                dtype = np.dtype(np.float64)
            array = getattr(self, name)
            if not isinstance(array, np.ndarray) or array.dtype.newbyteorder("=") != dtype:
                raise ValueError(f"{name} must be a NumPy array with dtype {dtype}")
            # Immutable backing bytes prevent writable aliases and later re-enabling writes.
            native = np.asarray(array, dtype=dtype, order="C")
            snapshot = np.frombuffer(native.tobytes(), dtype=dtype).reshape(array.shape)
            snapshot.setflags(write=False)
            object.__setattr__(self, name, snapshot)
        self._validate_shapes_and_bounds()
        missing = self.provenance.snapshot_missing_pool_ids
        if missing is not None and not set(missing) <= {
            pool_id for pool_id, alive in zip(self.pool_ids, self.alive_now, strict=True) if not alive
        }:
            raise ValueError("unknown snapshots must refer to rows without a confirmed alive status")
        self._validate_opening_facts()
        self._validate_bars()

        fingerprint = compute_fingerprint(self)
        if self.provenance.fingerprint and self.provenance.fingerprint != fingerprint:
            raise ValueError("cohort fingerprint does not match its arrays and metadata")
        object.__setattr__(self, "provenance", replace(self.provenance, fingerprint=fingerprint))
        object.__setattr__(self, "evaluation_fingerprint", _evaluation_fingerprint(self))

    @property
    def t_end_unix(self) -> int:
        """Unix timestamp of the common cutoff, the close of the last global bar."""
        return self.t0_unix + BAR_SECONDS * self.n_global

    def _validate_grid(self) -> None:
        if type(self.t0_unix) is not int or self.t0_unix % BAR_SECONDS:
            raise ValueError("t0_unix must be an integer multiple of 300")
        if type(self.n_global) is not int or not 0 <= self.n_global <= MAX_GLOBAL_BARS:
            raise ValueError("n_global must be a nonnegative int64-sized integer")
        _validate_pool_ids(self.pool_ids, "pool_ids")
        if self.n_global == 0 and self.pool_ids:
            raise ValueError("n_global must be positive for a cohort with candle rows")
        if not isinstance(self.provenance, Provenance):
            raise ValueError("provenance must be a Provenance instance")
        if set(self.pool_ids).intersection(self.provenance.no_trade_pool_ids):
            raise ValueError("no-trade census IDs cannot also be candle rows")
        if set(self.pool_ids).intersection(self.provenance.coingecko_unindexed_pool_ids):
            raise ValueError("unindexed census IDs cannot also be candle rows")
        excluded = self.provenance.coingecko_unindexed_pool_count
        census = len(self.pool_ids) + len(self.provenance.no_trade_pool_ids) + excluded
        if self.provenance.is_coingecko and exceeds_unindexed_limit(excluded, census):
            raise ValueError("too_many_unindexed")

    def _validate_shapes_and_bounds(self) -> None:
        n_pools = len(self.pool_ids)
        if self.open.ndim != _BAR_NDIM or self.open.shape[0] != n_pools:
            raise ValueError("open must have shape [n_pools, L]")
        for name in (*_PRICE_FIELDS[1:], "volume_usd", "tradeable"):
            if getattr(self, name).shape != self.open.shape:
                raise ValueError(f"{name} must have the same shape as open")
        for name in (*_POOL_INT_FIELDS, *_POOL_BOOL_FIELDS):
            if getattr(self, name).shape != (n_pools,):
                raise ValueError(f"{name} must have shape [n_pools]")

        padded_length = self.open.shape[1]
        if np.any((self.n_bars < 1) | (self.n_bars > padded_length)):
            raise ValueError("n_bars must be between 1 and L for every pool")
        if np.any((self.g0 < 0) | (self.g0 >= self.n_global)):
            raise ValueError("pool bars must fit inside the global grid")
        if np.any(self.n_bars != self.n_global - self.g0):
            raise ValueError("n_bars must run from the first trade bar to the common cutoff")
        if np.any(self.tradeable & (np.arange(padded_length) >= self.n_bars[:, None])):
            raise ValueError("padding cannot be tradeable")
        if n_pools and not np.all(self.tradeable[:, 0]):
            raise ValueError("bar zero must be tradeable for every pool")

    def _validate_opening_facts(self) -> None:
        for name in ("open_q0_lamports", "open_b0_raw"):
            if np.any(getattr(self, name) <= 0):
                raise ValueError(f"{name} must be positive")
        if np.any((self.base_decimals < 0) | (self.base_decimals > _MAX_BASE_DECIMALS)):
            raise ValueError("base_decimals must be between 0 and 18")

    def _validate_bars(self) -> None:
        for name in (*_PRICE_FIELDS, "volume_usd"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must contain only finite values")
        if np.any(self.volume_usd < 0):
            raise ValueError("volume_usd cannot be negative")
        if np.any((self.low > np.minimum(self.open, self.close)) | (self.high < np.maximum(self.open, self.close))):
            raise ValueError("OHLC prices must satisfy low <= min(open, close) <= max(open, close) <= high")
        if np.any((self.low <= 0) & self.tradeable):
            raise ValueError("tradeable prices must be positive")

        if np.any((self.volume_usd != 0) & ~self.tradeable):
            raise ValueError("missing bars and padding must have zero volume")
        missing = ~self.tradeable[:, 1:]
        previous_close = self.close[:, :-1]
        for name in _PRICE_FIELDS:
            if np.any((getattr(self, name)[:, 1:] != previous_close) & missing):
                raise ValueError(f"{name} must equal the previous close on missing bars and padding")
        if self.provenance.is_coingecko and np.any(self.open[:, 1:] != previous_close):
            raise ValueError("CoinGecko interval opens must equal the previous close after local bar zero")


def compute_fingerprint(cohort: Cohort) -> str:
    """SHA-256 of length-prefixed canonical JSON and ordered little-endian array bytes.

    The JSON includes the grid, pool IDs, provenance fields and array
    names, dtypes and shapes. The fingerprint itself is excluded.
    """
    arrays = [(name, getattr(cohort, name)) for name in COHORT_ARRAY_FIELDS]
    metadata = {
        "version": "cohort/v4",
        "t0_unix": cohort.t0_unix,
        "n_global": cohort.n_global,
        "pool_ids": cohort.pool_ids,
        "synthetic": cohort.provenance.synthetic,
        "source": cohort.provenance.source,
        "candle_provider": cohort.provenance.candle_provider,
        "seed": cohort.provenance.seed,
        "params": dict(cohort.provenance.params),
        "acquired_at_unix": cohort.provenance.acquired_at_unix,
        "no_trade_pool_ids": cohort.provenance.no_trade_pool_ids,
        "arrays": [(name, array.dtype.newbyteorder("<").str, array.shape) for name, array in arrays],
    }
    if cohort.provenance.snapshot_missing_pool_ids is not None:
        metadata["snapshot_missing_pool_ids"] = cohort.provenance.snapshot_missing_pool_ids
    if cohort.provenance.coingecko_unindexed_pool_ids:
        # Empty exclusions keep the fingerprint of archives saved before the census included them.
        metadata["coingecko_unindexed_pool_ids"] = cohort.provenance.coingecko_unindexed_pool_ids
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    digest = hashlib.sha256(len(encoded).to_bytes(8, "little"))
    digest.update(encoded)
    for _, array in arrays:
        canonical = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        digest.update(canonical.reshape(-1).data)
    return digest.hexdigest()


def _evaluation_fingerprint(cohort: Cohort) -> str:
    """Hash the grid, observed bars and opening facts used by historical evaluation."""
    metadata = ("evaluation/v1", cohort.t0_unix, cohort.n_global, cohort.pool_ids)
    encoded = json.dumps(metadata, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    digest = hashlib.sha256(len(encoded).to_bytes(8, "little"))
    digest.update(encoded)
    for name in (*_POOL_INT_FIELDS, "mayhem", *_PRICE_FIELDS, "volume_usd", "tradeable"):
        array = getattr(cohort, name)
        canonical = np.asarray(array, dtype=array.dtype.newbyteorder("<"), order="C")
        if canonical.ndim == _BAR_NDIM:
            for row, n_bars in zip(canonical, cohort.n_bars, strict=True):
                digest.update(row[:n_bars].data)
        else:
            digest.update(canonical.data)
    return digest.hexdigest()
