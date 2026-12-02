"""Pure input preparation for building a cohort on the closed-bar grid."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from placebo.domain.cohort.model import BAR_SECONDS, Cohort, Provenance
from placebo.domain.universe.migration import Migration


@dataclass(frozen=True, slots=True)
class Candle:
    """A source candle timestamped at interval start, with USD volume."""

    start_unix: int
    open: float
    high: float
    low: float
    close: float
    volume_usd: float


@dataclass(frozen=True, slots=True)
class PoolBars:
    migration: Migration
    candles: Mapping[int, Candle]
    alive_now: bool


def assemble_cohort(pools: tuple[PoolBars, ...], *, t0_unix: int, cutoff_unix: int, provenance: Provenance) -> Cohort:
    """Lay out indexed trade bars and carry the last close through gaps and padding."""
    n_global = (cutoff_unix - t0_unix) // BAR_SECONDS
    g0 = np.asarray([min(pool.candles) for pool in pools], dtype=np.int64)
    n_bars = n_global - g0
    shape = (len(pools), int(n_bars.max(initial=0)))
    opening, high, low, close, volume = (np.zeros(shape, dtype=np.float64) for _ in range(5))
    tradeable = np.zeros(shape, dtype=np.bool_)
    for row, pool in enumerate(pools):
        next_local = 0
        previous_close = 0.0
        for global_bar, candle in sorted(pool.candles.items()):
            local = global_bar - int(g0[row])
            for prices in (opening, high, low, close):
                prices[row, next_local:local] = previous_close
            opening[row, local] = candle.open
            high[row, local] = candle.high
            low[row, local] = candle.low
            close[row, local] = candle.close
            volume[row, local] = candle.volume_usd
            tradeable[row, local] = True
            previous_close = candle.close
            next_local = local + 1
        for prices in (opening, high, low, close):
            prices[row, next_local:] = previous_close
    return Cohort(
        t0_unix=t0_unix,
        n_global=n_global,
        pool_ids=tuple(pool.migration.pool_address for pool in pools),
        g0=g0,
        n_bars=n_bars,
        open=opening,
        high=high,
        low=low,
        close=close,
        volume_usd=volume,
        tradeable=tradeable,
        alive_now=np.asarray([pool.alive_now for pool in pools], dtype=np.bool_),
        open_q0_lamports=np.asarray([pool.migration.q0_lamports for pool in pools], dtype=np.int64),
        open_b0_raw=np.asarray([pool.migration.b0_raw for pool in pools], dtype=np.int64),
        base_decimals=np.asarray([pool.migration.base_decimals for pool in pools], dtype=np.int64),
        mayhem=np.asarray([pool.migration.mode == "mayhem" for pool in pools], dtype=np.bool_),
        provenance=provenance,
    )


@dataclass(frozen=True, slots=True)
class ForwardCutoff:
    t_end_unix: int
    provisional: bool


def forward_grid_start(registration_block_time: int) -> int:
    """Keep the five-minute interval containing the registration."""
    if type(registration_block_time) is not int:
        raise ValueError("registration_block_time must be integer Unix seconds")
    return registration_block_time // BAR_SECONDS * BAR_SECONDS


def forward_cutoff(*, report_at: int, as_of: int) -> ForwardCutoff:
    """Cap a forward snapshot at the report time and keep only closed bars."""
    if type(report_at) is not int or type(as_of) is not int:
        raise ValueError("report_at and as_of must be integer Unix seconds")
    boundary = min(report_at, as_of) // BAR_SECONDS * BAR_SECONDS
    return ForwardCutoff(boundary, as_of < report_at)


def _aligned(timestamp: int) -> bool:
    return type(timestamp) is int and timestamp % BAR_SECONDS == 0


def index_pool_candles(
    candles: Iterable[Candle], *, t0_unix: int, cutoff_unix: int, currency: str
) -> dict[int, Candle]:
    """Index native quote candles by global bar, retaining only fully closed intervals.

    The WSOL pool builder supplies the upstream currency flag. A sparse result
    preserves observed gaps for the builder to carry forward as missing bars.
    """
    if currency != "token":
        raise ValueError("cohort OHLC requires native quote-token prices (currency=token)")
    if not (_aligned(t0_unix) and _aligned(cutoff_unix)) or cutoff_unix < t0_unix:
        raise ValueError("cohort grid requires ordered 300-second boundaries")
    indexed = {}
    for candle in candles:
        if not _aligned(candle.start_unix):
            raise ValueError("candle timestamp must be a 300-second interval start")
        if t0_unix <= candle.start_unix < cutoff_unix:
            bar = (candle.start_unix - t0_unix) // BAR_SECONDS
            if bar in indexed:
                raise ValueError("multiple candles for one pool and interval")
            indexed[bar] = candle
    return dict(sorted(indexed.items()))


def index_forward_pool_candles(
    candles: Iterable[Candle],
    *,
    registration_block_time: int,
    migration_time: int,
    cutoff_unix: int,
    currency: str,
) -> dict[int, Candle]:
    """Index a post-registration migration, including its launch interval."""
    t0_unix = forward_grid_start(registration_block_time)
    if type(migration_time) is not int:
        raise ValueError("migration_time must be integer Unix seconds")
    if migration_time <= registration_block_time:
        return {}
    launch_interval = migration_time // BAR_SECONDS * BAR_SECONDS
    return index_pool_candles(
        (candle for candle in candles if candle.start_unix >= launch_interval),
        t0_unix=t0_unix,
        cutoff_unix=cutoff_unix,
        currency=currency,
    )
