"""Generate deterministic, labeled synthetic cohorts and their statistical ground truth."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray

from placebo.domain.cohort.model import BAR_SECONDS, MAX_GLOBAL_BARS, Cohort, Provenance

_MAX_RUG_RESIDUAL = 0.01
_STANDARD_Q0_LAMPORTS = 84_990_359_056
_OPEN_B0_RAW = 206_900_000_000_000
_BASE_DECIMALS = 6
_MAYHEM_Q0_MIN = 60_000_000
_MAYHEM_Q0_MAX = 1_900_000_000


@dataclass(frozen=True, slots=True)
class SyntheticParams:
    """Controls for synthetic SOL prices and USD flow on a five-minute grid.

    Draw a minimum follow-up L uniformly from min_pool_bars..max_pool_bars.
    Launch is uniform over bar 0 through floor((n_global - L) * launch_spread).
    Every pool is observed from launch through the common cohort cutoff.
    On ordinary trades, prices have lognormal diffusion and compound Poisson
    lognormal jumps, both corrected to unit expected gross return.

    Each pool of length L > 1 draws a rug independently with rug_probability.
    Its timing is the minimum of rug_timing_draws independent uniform ages
    from 1 through L - 1. One draw gives uniform timing and more draws skew
    it earlier. The rug trade closes at rug_residual times the previous close.
    The assigned window includes missing bars after a rug.

    `mayhem_share` is the probability of assigning Mayhem opening reserves
    to each pool. Opening prices are the generated reserves' spot ratios.
    Returns and rug timing are independent of the opening reserve regime.

    Ordinary bars can go missing through independent volume_sparsity and
    missing_share draws. The first and rug bars always trade. Positive
    volumes are lognormal with median volume_level_usd.

    A nonzero signal_drift enables signal planting. A trade whose volume
    reaches signal_volume_multiplier times the mean of the preceding full
    signal_volume_lookback bars (including zeroes, with a positive mean)
    schedules that log drift for tradeable bars in the next signal_horizon
    grid bars. Overlapping signals extend the window at the same drift.
    A rug overrides any drift on its bar.
    """

    n_pools: int = 128
    n_global: int = 576
    min_pool_bars: int = 48
    max_pool_bars: int = 288
    t0_unix: int = 0
    launch_spread: float = 1.0
    log_volatility: float = 0.035
    jump_intensity: float = 0.03
    jump_log_mean: float = -0.03
    jump_log_sigma: float = 0.18
    rug_probability: float = 0.5
    rug_timing_draws: int = 1
    rug_residual: float = 0.005
    volume_sparsity: float = 0.15
    missing_share: float = 0.0
    volume_level_usd: float = 1_000.0
    volume_log_sigma: float = 1.0
    signal_drift: float = 0.0
    signal_horizon: int = 6
    signal_volume_lookback: int = 12
    signal_volume_multiplier: float = 5.0
    mayhem_share: float = 0.0

    def __post_init__(self) -> None:
        for field in ("n_pools", "n_global", "min_pool_bars", "max_pool_bars"):
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= MAX_GLOBAL_BARS:
                raise ValueError(f"{field} must be a positive int64-sized integer")
        if not self.min_pool_bars <= self.max_pool_bars <= self.n_global:
            raise ValueError("the pool length range must fit the global grid")
        if type(self.t0_unix) is not int or self.t0_unix % BAR_SECONDS:
            raise ValueError("t0_unix must be an integer multiple of 300")
        for field in ("rug_timing_draws", "signal_horizon", "signal_volume_lookback"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("launch_spread", "rug_probability", "volume_sparsity", "missing_share", "mayhem_share"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be between zero and one")
        self._validate_price_and_volume_params()

    def _validate_price_and_volume_params(self) -> None:
        for field in (
            "log_volatility",
            "jump_intensity",
            "jump_log_mean",
            "jump_log_sigma",
            "rug_residual",
            "volume_level_usd",
            "volume_log_sigma",
            "signal_drift",
            "signal_volume_multiplier",
        ):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field} must be a finite number")
        if min(self.log_volatility, self.jump_intensity, self.jump_log_sigma, self.volume_log_sigma) < 0:
            raise ValueError("volatilities and jump intensity must be nonnegative")
        if not 0 < self.rug_residual <= _MAX_RUG_RESIDUAL:
            raise ValueError("rug_residual must be positive and at most one percent")
        if self.volume_level_usd <= 0 or self.signal_volume_multiplier < 1:
            raise ValueError("volume level must be positive and the signal volume multiplier must be at least one")


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """The no-signal rug benchmark and realized spike triggers.

    planted_events are (pool row, local bar) pairs in row-major order.
    Triggers can occur near the end of observation, including on the rug bar.
    """

    params: SyntheticParams
    planted_events: tuple[tuple[int, int], ...]

    def expected_buy_and_hold_return(self, age: int, horizon: int, n_bars: int) -> float:
        """Expected close-to-close return from age to age+horizon, given survival through age.

        For m = n_bars - 1, the probability of no rug through age a is
        S(a) = (1-p) + p * ((m-a)/m)**rug_timing_draws. Conditional on survival
        through a, the probability of a rug in the holding window is
        (S(a) - S(a+h)) / S(a). The non-rug price multipliers have unit mean
        with drift disabled, so the expected return is that probability
        times (rug_residual - 1).

        Use the observed pool length and a horizon within it. The benchmark
        uses observed closes before execution costs, with signal drift set to zero.
        """
        if type(n_bars) is not int or not self.params.min_pool_bars <= n_bars <= self.params.n_global:
            raise ValueError("n_bars must be a pool length allowed by the generator")
        if type(age) is not int or type(horizon) is not int or age < 0 or horizon < 0 or age + horizon >= n_bars:
            raise ValueError("age and horizon must be nonnegative integers within the pool's observed bars")
        if n_bars == 1 or self.params.rug_probability == 0:
            return 0.0

        last_age = n_bars - 1
        draws = self.params.rug_timing_draws
        probability = self.params.rug_probability
        rug_later = probability * ((last_age - age) / last_age) ** draws
        survival = 1 - probability + rug_later
        if survival == 0:
            raise ValueError("survival through the entry age has zero probability")
        rug_after_horizon = probability * ((last_age - age - horizon) / last_age) ** draws
        return (rug_later - rug_after_horizon) / survival * (self.params.rug_residual - 1)


def generate_cohort(params: SyntheticParams, seed: int) -> tuple[Cohort, GroundTruth]:
    """Sample a visibly synthetic cohort with PCG64 and no external inputs."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = Generator(PCG64(seed))
    minimum_followup = rng.integers(params.min_pool_bars, params.max_pool_bars, size=params.n_pools, endpoint=True)
    latest_launch = params.n_global - minimum_followup
    if params.launch_spread < 1:
        latest_launch = (latest_launch * params.launch_spread).astype(np.int64)
    g0 = rng.integers(0, latest_launch, endpoint=True)
    n_bars = params.n_global - g0
    width = int(n_bars.max())
    shape = (params.n_pools, width)
    ages = np.arange(width)

    has_rug = (rng.random(params.n_pools) < params.rug_probability) & (n_bars > 1)
    rug_ages = np.full(params.n_pools, width, dtype=np.int64)
    for _ in range(params.rug_timing_draws):
        drawn_ages = rng.integers(1, n_bars[has_rug] - 1, endpoint=True)
        rug_ages[has_rug] = np.minimum(rug_ages[has_rug], drawn_ages)
    rug = ages == rug_ages[:, None]

    tradeable = (
        (ages < n_bars[:, None])
        & (ages < rug_ages[:, None])
        & (rng.random(shape) >= params.volume_sparsity)
        & (rng.random(shape) >= params.missing_share)
    ) | rug
    tradeable[:, 0] = True
    volume = params.volume_level_usd * rng.lognormal(sigma=params.volume_log_sigma, size=shape)
    volume[~tradeable] = 0.0

    log_moves = _log_price_moves(params, rng, shape)
    planted = _plant_drift(params, volume, log_moves)
    log_moves[~tradeable] = 0.0
    log_moves[rug] = math.log(params.rug_residual)
    log_moves[:, 0] = 0.0
    mayhem = rng.random(params.n_pools) < params.mayhem_share
    opening_quote = np.full(params.n_pools, _STANDARD_Q0_LAMPORTS, dtype=np.int64)
    opening_quote[mayhem] = rng.integers(_MAYHEM_Q0_MIN, _MAYHEM_Q0_MAX, size=mayhem.sum(), endpoint=True)
    initial_price = (opening_quote / 1_000_000_000) / (_OPEN_B0_RAW / 10**_BASE_DECIMALS)
    close = initial_price[:, None] * np.exp(np.cumsum(log_moves, axis=1))
    opening = np.empty_like(close)
    opening[:, 0] = close[:, 0]
    opening[:, 1:] = close[:, :-1]

    cohort = Cohort(
        t0_unix=params.t0_unix,
        n_global=params.n_global,
        pool_ids=tuple(f"synthetic-pool-{row}" for row in range(params.n_pools)),
        g0=g0,
        n_bars=n_bars,
        open=opening,
        high=np.maximum(opening, close),
        low=np.minimum(opening, close),
        close=close,
        volume_usd=volume,
        tradeable=tradeable,
        alive_now=~has_rug,
        open_q0_lamports=opening_quote,
        open_b0_raw=np.full(params.n_pools, _OPEN_B0_RAW, dtype=np.int64),
        base_decimals=np.full(params.n_pools, _BASE_DECIMALS, dtype=np.int64),
        mayhem=mayhem,
        provenance=Provenance(
            synthetic=True, source="synthetic/v1", seed=seed, params=asdict(params), candle_provider="synthetic"
        ),
    )
    return cohort, GroundTruth(params=params, planted_events=planted)


def _log_price_moves(params: SyntheticParams, rng: Generator, shape: tuple[int, int]) -> NDArray[np.float64]:
    sigma = params.log_volatility
    moves = rng.normal(loc=-0.5 * sigma**2, scale=sigma, size=shape)
    if params.jump_intensity:
        counts = rng.poisson(params.jump_intensity, size=shape)
        # With N jumps, their summed log size is normal with variance N * sigma_jump**2.
        moves += counts * params.jump_log_mean + np.sqrt(counts) * rng.normal(scale=params.jump_log_sigma, size=shape)
        # The compound Poisson gross multiplier has mean exp(intensity * (E[J] - 1)).
        expected_jump_return = math.expm1(params.jump_log_mean + 0.5 * params.jump_log_sigma**2)
        moves -= params.jump_intensity * expected_jump_return
    return moves


def _plant_drift(
    params: SyntheticParams, volume: NDArray[np.float64], log_moves: NDArray[np.float64]
) -> tuple[tuple[int, int], ...]:
    lookback = params.signal_volume_lookback
    if not params.signal_drift or volume.shape[1] <= lookback:
        return ()

    trailing = np.lib.stride_tricks.sliding_window_view(volume[:, :-1], lookback, axis=1).mean(axis=-1)
    spikes = (trailing > 0) & (volume[:, lookback:] >= params.signal_volume_multiplier * trailing)
    ages = np.arange(lookback, volume.shape[1])
    last_spike = np.maximum.accumulate(np.where(spikes, ages, -1), axis=1)[:, :-1]
    in_window = (last_spike >= 0) & (ages[1:] - last_spike <= params.signal_horizon)
    log_moves[:, lookback + 1 :] += params.signal_drift * in_window
    return tuple((int(pool), int(bar) + lookback) for pool, bar in np.argwhere(spikes))
