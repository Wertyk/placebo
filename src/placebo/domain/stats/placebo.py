"""S16 to S19 age- and volume-matched placebo sampling over the shared outcome table."""

from collections import Counter
from dataclasses import dataclass, replace
from math import expm1, fsum, log1p
from statistics import NormalDist, pstdev
from typing import Literal

import numpy as np
from numpy.random import PCG64
from numpy.typing import NDArray

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine import evaluate
from placebo.domain.engine.outcomes import OutcomeTable, Status
from placebo.domain.semantics.reference_v1 import ReferenceResult
from placebo.domain.semantics.version import (
    PLACEBO_B,
    PLACEBO_COLLISION_LIMIT_PERCENT,
    PLACEBO_COLLISION_STATUS,
    PLACEBO_LAUNCH_BUCKET_BARS,
    PLACEBO_NULL_DESCRIPTION,
    PLACEBO_SEED,
)
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value

_VOLUME_BARS = 12
_MIN_TERCILE_SIZE = 10
_WORD_BITS = 64
_LOW_32 = np.uint64(0xFFFFFFFF)
_REPLICATE_BATCH = 1_024
_HISTOGRAM_BINS = 30
_ALPHA = 0.05
_POWER = 0.80
# The positions of the set bits in each byte, padded for direct indexing.
_BYTE_SELECT = np.array(
    [([bit for bit in range(8) if byte & (1 << bit)] + [0] * 8)[:8] for byte in range(256)], dtype=np.uint64
)
_BYTE_SELECT.flags.writeable = False

type _PoolPositions = NDArray[np.intp]
type _Words = NDArray[np.uint64]


@dataclass(frozen=True, slots=True)
class StratumDisclosure:
    launch_bucket: int
    age: int
    population_size: int
    tercile_sizes: tuple[int, int, int]
    used_fallback: bool
    attempts: int = 0
    later_matching_attempts: int = 0


@dataclass(frozen=True, slots=True)
class PlaceboHistogram:
    """Up to 30 equal-width bins; the rightmost bin includes both edges."""

    bin_edges: tuple[float, ...]
    counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PlaceboMDE:
    """Normal approximation for the minimum detectable effect.

    Estimate a shift of mean net SOL per attempt using
    (z_{1-alpha} + z_{power}) * sd(T_b), with population standard deviation,
    one-sided alpha = 0.05, and target power 0.80. The approximation assumes a
    normal statistic with the null's spread. Actual power is not guaranteed
    for discrete or skewed nulls. The Šidák estimate uses per-trial
    alpha = 1 - (1 - 0.05)^(1/n_trials).
    """

    sol_per_attempt: float
    fraction_of_notional: float
    sidak_alpha: float
    sidak_sol_per_attempt: float
    sidak_fraction_of_notional: float
    method: Literal["normal approximation"] = "normal approximation"


@dataclass(frozen=True, slots=True)
class PlaceboResult:
    """Placebo scores in draw order and the S16 to S19 test and diagnostics.

    A degenerate (zero-spread) null has no MDE. With no attempts there is no
    null sample and `degenerate_null` is false. The significance flags
    indicate whether the corresponding Monte Carlo p-value floor exceeds
    0.05. They depend on the replicate and trial counts alone.
    An attempt is exposed to later matching windows if any eligible pool in
    its ranking population has a window ending after the decision bar.
    """

    t_obs: float | None
    n_attempts: int
    replicates: int
    seed: int
    n_trials: int
    p_value: float | None
    adjusted_p_value: float | None
    mde: PlaceboMDE | None
    degenerate_null: bool
    raw_significance_unattainable: bool
    adjusted_significance_unattainable: bool
    histogram: PlaceboHistogram
    replicate_means: tuple[float, ...]
    collisions: int
    collision_rate: float | None
    status: str | None
    strata: tuple[StratumDisclosure, ...]
    null_description: str = PLACEBO_NULL_DESCRIPTION
    later_matching_attempts: int = 0
    later_matching_share: float = 0.0


@dataclass(frozen=True, slots=True)
class _Group:
    members: _PoolPositions
    word_masks: _Words
    count_dtype: np.dtype[np.unsignedinteger]


@dataclass(frozen=True, slots=True)
class _RankedStratum:
    disclosure: StratumDisclosure
    groups: dict[int, _Group]
    latest_launch: int


@dataclass(frozen=True, slots=True)
class _Draw:
    bucket: int
    group: _Group
    pnls: NDArray[np.float64]


def placebo_test(  # noqa: PLR0913 - The optional strategy result preserves the existing call signature.
    spec: StrategySpec,
    cohort: Cohort,
    outcomes: OutcomeTable,
    strategy: ReferenceResult | None = None,
    *,
    n_trials: int = 1,
    replicates: int = PLACEBO_B,
) -> PlaceboResult:
    """Evaluate the strategy on this unit-cost R and test its attempts.

    A caller may supply a precomputed strategy result for verification. A
    mismatch with the fresh evaluation raises ValueError even when either
    result has no attempts. Lower B for tests only.
    """
    if type(replicates) is not int or not 1 <= replicates <= PLACEBO_B:
        raise ValueError(f"replicates must be an integer between 1 and {PLACEBO_B}")
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    evaluated = evaluate(spec, cohort, outcomes=outcomes)
    if strategy is not None and evaluated != strategy:
        raise ValueError("strategy result does not match the spec, cohort and outcome table")
    p_floor = 1 / (replicates + 1)
    raw_unattainable = p_floor > _ALPHA
    adjusted_unattainable = sidak_adjusted_p_value(p_floor, n_trials) > _ALPHA
    observed = evaluated.mean_pnl_sol
    if observed is None:
        return PlaceboResult(
            t_obs=None,
            n_attempts=0,
            replicates=replicates,
            seed=PLACEBO_SEED,
            n_trials=n_trials,
            p_value=None,
            adjusted_p_value=None,
            mde=None,
            degenerate_null=False,
            raw_significance_unattainable=raw_unattainable,
            adjusted_significance_unattainable=adjusted_unattainable,
            histogram=PlaceboHistogram((), ()),
            replicate_means=(),
            collisions=0,
            collision_rate=None,
            status=None,
            strata=(),
        )

    draws, strata = _prepare_draws(spec, cohort, outcomes, evaluated)
    later_matching_attempts = sum(stratum.later_matching_attempts for stratum in strata)
    means, collisions = _sample(draws, replicates)
    p_value = (1 + sum(mean >= observed for mean in means)) / (replicates + 1)
    mde = _minimum_detectable_effect(means, n_trials, spec.size.notional_lamports / 1e9)
    n_draws = replicates * len(draws)
    unreliable = 100 * collisions > n_draws * PLACEBO_COLLISION_LIMIT_PERCENT
    return PlaceboResult(
        t_obs=observed,
        n_attempts=len(draws),
        replicates=replicates,
        seed=PLACEBO_SEED,
        n_trials=n_trials,
        p_value=p_value,
        adjusted_p_value=sidak_adjusted_p_value(p_value, n_trials),
        mde=mde,
        degenerate_null=mde is None,
        raw_significance_unattainable=raw_unattainable,
        adjusted_significance_unattainable=adjusted_unattainable,
        histogram=_histogram(means),
        replicate_means=means,
        collisions=collisions,
        collision_rate=collisions / n_draws,
        status=PLACEBO_COLLISION_STATUS if unreliable else None,
        strata=strata,
        later_matching_attempts=later_matching_attempts,
        later_matching_share=later_matching_attempts / len(draws),
    )


def _prepare_draws(
    spec: StrategySpec, cohort: Cohort, outcomes: OutcomeTable, strategy: ReferenceResult
) -> tuple[tuple[_Draw, ...], tuple[StratumDisclosure, ...]]:
    # Bucket-local positions follow Unicode pool ID order at every age. The same
    # position therefore represents the same used pool across all its strata.
    buckets: dict[int, list[int]] = {}
    positions = {}
    for row in sorted(range(len(cohort.pool_ids)), key=cohort.pool_ids.__getitem__):
        bucket = int(cohort.g0[row]) // PLACEBO_LAUNCH_BUCKET_BARS
        members = buckets.setdefault(bucket, [])
        positions[cohort.pool_ids[row]] = bucket, len(members), row
        members.append(row)
    bucket_rows = {bucket: np.array(rows, dtype=np.intp) for bucket, rows in buckets.items()}

    strata: dict[tuple[int, int], tuple[_RankedStratum, NDArray[np.float64]]] = {}
    draws = []
    attempt_counts: Counter[tuple[int, int]] = Counter()
    later_counts: Counter[tuple[int, int]] = Counter()
    statuses, outcome_pnls = outcomes.status, outcomes.net_pnl_sol
    # ReferenceResult guarantees S16 order and one attempt per pool.
    for attempt in strategy.attempts:
        location = positions.get(attempt.pool_id)
        age = attempt.decision_bar
        if location is None or age >= statuses.shape[1] or age > spec.universe.max_age_bars:
            raise ValueError("strategy attempt is outside the outcome table")
        bucket, position, row = location
        if attempt.global_decision_bar != int(cohort.g0[row]) + age or statuses[row, age] <= Status.CENSORED:
            raise ValueError("strategy attempt does not match an uncensored decision in the outcome table")
        key = (bucket, age)
        if key not in strata:
            rows = bucket_rows[bucket]
            stratum = _ranked_stratum(spec, cohort, rows, bucket, age)
            eligible = rows[np.fromiter(stratum.groups, dtype=np.intp, count=len(stratum.groups))]
            if np.any(statuses[eligible, age] <= Status.CENSORED):
                raise AssertionError("placebo population contains a censored or padding cell")
            strata[key] = stratum, outcome_pnls[rows, age]
        stratum, pnls = strata[key]
        if pnls[position] != attempt.net_pnl_sol:
            raise ValueError("strategy attempt PnL does not match the outcome table")
        attempt_counts[key] += 1
        later_counts[key] += stratum.latest_launch + age > attempt.global_decision_bar
        draws.append(_Draw(bucket, stratum.groups[position], pnls))
    disclosure = tuple(
        replace(strata[key][0].disclosure, attempts=attempt_counts[key], later_matching_attempts=later_counts[key])
        for key in sorted(strata)
    )
    return tuple(draws), disclosure


def _ranked_stratum(
    spec: StrategySpec, cohort: Cohort, bucket_rows: _PoolPositions, bucket: int, age: int
) -> _RankedStratum:
    horizon = age + 2 * spec.exec.latency_bars + spec.exit.max_hold_bars
    population = np.flatnonzero(cohort.n_bars[bucket_rows] > horizon)
    rows = bucket_rows[population]
    volumes = np.zeros(population.size, dtype=np.float64)
    with np.errstate(over="ignore"):
        for bar in range(max(0, age - _VOLUME_BARS + 1), age + 1):
            volumes += cohort.volume_usd[rows, bar]
    # Stable ties preserve the pool IDs' order. The cut points are the first
    # ranks with floor(3r/M) equal to one and two, respectively.
    ranked = population[np.argsort(volumes, stable=True)]
    size = int(population.size)
    first, second = (size + 2) // 3, (2 * size + 2) // 3
    sizes = (first, second - first, size - second)
    fallback = min(sizes) < _MIN_TERCILE_SIZE
    bands = (population,) if fallback else (ranked[:first], ranked[first:second], ranked[second:])
    groups = {}
    n_words = (bucket_rows.size + _WORD_BITS - 1) // _WORD_BITS
    for band in bands:
        members = np.sort(band)
        words = np.zeros(n_words, dtype=np.uint64)
        bits = np.left_shift(np.uint64(1), (members % _WORD_BITS).astype(np.uint64))
        np.bitwise_or.at(words, members // _WORD_BITS, bits)
        group = _Group(members, words, np.min_scalar_type(members.size))
        groups.update(dict.fromkeys(members.tolist(), group))
    latest_launch = int(cohort.g0[rows].max(initial=-1))
    return _RankedStratum(StratumDisclosure(bucket, age, size, sizes, fallback), groups, latest_launch)


def _multiply_high(words: _Words, sizes: _Words) -> _Words:
    """Return the upper 64 bits of each unsigned product using 32-bit limbs."""
    shift = np.uint64(32)
    word_lo, word_hi = words & _LOW_32, words >> shift
    size_lo, size_hi = sizes & _LOW_32, sizes >> shift
    middle = word_hi * size_lo + ((word_lo * size_lo) >> shift)
    carry = ((middle & _LOW_32) + word_lo * size_hi) >> shift
    return word_hi * size_hi + (middle >> shift) + carry


def _select_bits(words: _Words, ranks: _Words) -> _Words:
    """Select the zero-based rank of a set bit, from least to most significant."""
    offsets = np.zeros_like(ranks)
    for width in (32, 16, 8):
        count_below = np.bitwise_count(words & np.uint64((1 << width) - 1))
        upper = ranks >= count_below
        shift = upper.astype(np.uint64) * width
        words = words >> shift
        ranks = ranks - upper * count_below
        offsets += shift
    return offsets + _BYTE_SELECT[words.astype(np.uint8), ranks]


def _select_pools(group: _Group, used: _Words, replicas: _PoolPositions, words: _Words) -> tuple[_PoolPositions, int]:
    available = group.word_masks & ~used
    counts = np.bitwise_count(available)
    prefixes = np.cumsum(counts, axis=1, dtype=group.count_dtype)
    sizes = prefixes[:, -1].astype(np.uint64)
    collided = sizes == 0
    indices = _multiply_high(words, np.where(collided, np.uint64(group.members.size), sizes))
    # On a collision, use rank zero while selecting a bit, then replace the
    # placeholder with the draw from the original full group.
    ranks = np.where(collided, np.uint64(0), indices)
    word_indices = (prefixes > ranks[:, None]).argmax(axis=1)
    before = prefixes[replicas, word_indices] - counts[replicas, word_indices]
    bits = _select_bits(available[replicas, word_indices], ranks - before)
    # Empty words have no valid bit rank. The collapsed ranks on collisions
    # are handled by the fallback below.
    selected = word_indices * _WORD_BITS + bits.astype(np.intp)
    collisions = int(np.count_nonzero(collided))
    if collisions:
        selected[collided] = group.members[indices[collided]]
    used[replicas, selected // _WORD_BITS] |= np.left_shift(np.uint64(1), (selected % _WORD_BITS).astype(np.uint64))
    return selected, collisions


def _sample(draws: tuple[_Draw, ...], replicates: int) -> tuple[tuple[float, ...], int]:
    # PCG64 fills in C order, so the stream consumes all words of one
    # replicate before the next. Batch the work arrays to limit peak memory.
    words = PCG64(PLACEBO_SEED).random_raw((replicates, len(draws)))
    word_counts = {draw.bucket: (draw.pnls.size + _WORD_BITS - 1) // _WORD_BITS for draw in draws}
    means = []
    collisions = 0
    for start in range(0, replicates, _REPLICATE_BATCH):
        columns = words[start : start + _REPLICATE_BATCH].T.copy()
        size = columns.shape[1]
        replicas = np.arange(size, dtype=np.intp)
        used = {bucket: np.zeros((size, count), dtype=np.uint64) for bucket, count in word_counts.items()}
        pnls = np.empty(columns.shape, dtype=np.float64)
        for slot, draw in enumerate(draws):
            selected, count = _select_pools(draw.group, used[draw.bucket], replicas, columns[slot])
            pnls[slot] = draw.pnls[selected]
            collisions += count
        means.extend(_replicate_means(pnls.T.copy()))
    return tuple(means), collisions


def _replicate_means(pnls: NDArray[np.float64]) -> tuple[float, ...]:
    n_attempts = int(pnls.shape[1])
    return tuple(fsum(row.tolist()) / n_attempts for row in pnls)


def _minimum_detectable_effect(means: tuple[float, ...], n_trials: int, notional: float) -> PlaceboMDE | None:
    sd = pstdev(means)
    if sd == 0.0:
        return None
    normal = NormalDist()
    power_quantile = normal.inv_cdf(_POWER)
    adjusted_alpha = -expm1(log1p(-_ALPHA) / n_trials)
    mde = (power_quantile - normal.inv_cdf(_ALPHA)) * sd
    adjusted_mde = (power_quantile - normal.inv_cdf(adjusted_alpha)) * sd
    return PlaceboMDE(mde, mde / notional, adjusted_alpha, adjusted_mde, adjusted_mde / notional)


def _histogram(means: tuple[float, ...]) -> PlaceboHistogram:
    low, high = min(means), max(means)
    if low == high:
        margin = max(0.5, abs(low) * 0.01)
        return PlaceboHistogram((low - margin, high + margin), (len(means),))
    # Adjacent binary64 endpoints can produce repeated interior linspace edges.
    edges = np.unique(np.linspace(low, high, _HISTOGRAM_BINS + 1))
    counts, _ = np.histogram(means, bins=edges)
    return PlaceboHistogram(tuple(edges.tolist()), tuple(counts.tolist()))
