# ruff: noqa: PLR2004 - Literal values describe the test vectors.
from dataclasses import replace
from fractions import Fraction
from math import sqrt
from statistics import NormalDist, pstdev
from time import perf_counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.random import PCG64, Generator
from scipy.stats import kstest

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine import evaluate
from placebo.domain.engine.outcomes import OutcomeTable, Status, build
from placebo.domain.semantics.version import PLACEBO_B, PLACEBO_NULL_DESCRIPTION, PLACEBO_SEED
from placebo.domain.spec.model import Condition, Exit, Size, StrategySpec
from placebo.domain.stats import placebo
from placebo.domain.stats.placebo import StratumDisclosure, _multiply_high, _ranked_stratum, placebo_test
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from tests.unit.domain.semantics.test_reference_v1 import (
    FLAT,
    _audit_spec,
    _causal_bars,
    _draw_assignment,
    _join_pools,
    _placebo_trials,
    _r4_fixed_schedule_cohort,
    _ranked_groups,
    _stratum,
    _tail,
    make_cohort,
    make_spec,
)


@given(st.integers(0, 2**64 - 1), st.integers(0, 2**64 - 1))
def test_multiply_high_matches_exact_integer_arithmetic(word: int, size: int) -> None:
    words = np.array([0, word, 2**64 - 1], dtype=np.uint64)
    sizes = np.array([size, size, size], dtype=np.uint64)
    assert _multiply_high(words, sizes).tolist() == [int(value) * size >> 64 for value in words]


@given(
    seed=st.integers(0, 2**32 - 1),
    n_pools=st.integers(2, 90),
    width=st.sampled_from((12, 31, 82)),
    window=st.integers(1, 3),
    cutoff=st.integers(250, 2_500),
    latency=st.integers(1, 3),
    hold=st.integers(1, 5),
    replicates=st.integers(1, 21),
)
@settings(max_examples=80, deadline=None)
def test_placebo_matches_scalar_oracle(  # noqa: PLR0913
    *, seed: int, n_pools: int, width: int, window: int, cutoff: int, latency: int, hold: int, replicates: int
) -> None:
    params = SyntheticParams(
        n_pools=n_pools,
        n_global=width,
        min_pool_bars=1,
        max_pool_bars=min(width, 10),
        mayhem_share=0.25,
        rug_timing_draws=4,
        volume_sparsity=0.2,
    )
    cohort, _ = generate_cohort(params, seed)
    ids = tuple(f"{('z', 'é', '中')[i % 3]}{n_pools - i}" for i in range(n_pools))
    cohort = replace(cohort, pool_ids=ids, provenance=replace(cohort.provenance, fingerprint=""))
    spec = _audit_spec(Condition("vol", "gte", cutoff, n=window), age=width - 1)
    spec = replace(spec, exec=replace(spec.exec, latency_bars=latency), exit=replace(spec.exit, max_hold_bars=hold))
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    expected = _placebo_trials(spec, cohort, observed, replicates=replicates)
    result = placebo_test(spec, cohort, table, observed, replicates=replicates)
    assert result.t_obs == observed.mean_pnl_sol
    assert result.n_attempts == len(observed.attempts)
    assert result.replicate_means == expected.means
    assert (result.collisions, result.collision_rate, result.status) == (
        expected.collisions,
        expected.collision_rate,
        expected.status,
    )
    if result.t_obs is not None:
        assert result.p_value == _tail(result.t_obs, expected)

    expected_strata = []
    launch = dict(zip(ids, map(int, cohort.g0), strict=True))
    for bucket, age in sorted({_stratum(attempt) for attempt in observed.attempts}):
        oracle_groups = _ranked_groups(spec, cohort, bucket, age)
        rows = np.array(sorted(np.flatnonzero(cohort.g0 // 72 == bucket), key=ids.__getitem__), dtype=np.intp)
        stratum = _ranked_stratum(spec, cohort, rows, bucket, age)
        groups = {
            ids[rows[position]]: tuple(ids[rows[member]] for member in group.members)
            for position, group in stratum.groups.items()
        }
        assert groups == oracle_groups
        population = len(oracle_groups)
        counts = tuple(sum(3 * rank // population == i for rank in range(population)) for i in range(3))
        attempts = [attempt for attempt in observed.attempts if _stratum(attempt) == (bucket, age)]
        latest_end = max(launch[pool_id] for pool_id in oracle_groups) + age
        expected_strata.append(
            StratumDisclosure(
                bucket,
                age,
                population,
                (counts[0], counts[1], counts[2]),
                min(counts) < 10,
                attempts=len(attempts),
                later_matching_attempts=sum(attempt.global_decision_bar < latest_end for attempt in attempts),
            )
        )
    assert result.strata == tuple(expected_strata)


@pytest.mark.parametrize("group_size", [255, 256, 257])
def test_prefix_counts_match_scalar_assignments_at_uint8_boundary(group_size: int) -> None:
    pool = make_cohort(FLAT, FLAT, FLAT, FLAT)
    cohort = _join_pools([(f"p{i:03}", 0, pool) for i in range(3 * group_size)])
    spec = make_spec()
    rows = np.arange(len(cohort.pool_ids), dtype=np.intp)
    group = _ranked_stratum(spec, cohort, rows, bucket=0, age=0).groups[0]
    members = _ranked_groups(spec, cohort, bucket=0, age=0)["p000"]
    assert group.members.size == len(members) == group_size

    # One extra draw after exhaustion exercises the scalar collision fallback.
    groups = (members,) * (group_size + 1)
    replicates = 4
    rng = PCG64(PLACEBO_SEED)
    expected = [_draw_assignment(groups, rng) for _ in range(replicates)]
    assert [count for _, count in expected] == [1] * replicates
    if group_size == 257:
        assert expected[0][0][0] == "p131"

    words = PCG64(PLACEBO_SEED).random_raw((replicates, len(groups)))
    replicas = np.arange(replicates, dtype=np.intp)
    used = np.zeros((replicates, group.word_masks.size), dtype=np.uint64)
    selections = []
    collisions = 0
    for column in words.T:
        positions, count = placebo._select_pools(group, used, replicas, column)
        selections.append(tuple(cohort.pool_ids[rows[position]] for position in positions))
        collisions += count
    assert list(zip(*selections, strict=True)) == [ids for ids, _ in expected]
    assert collisions == sum(count for _, count in expected)


def _with_payoffs(table: OutcomeTable, scores: dict[tuple[int, int], float]) -> OutcomeTable:
    """Use frozen S18 payoffs without relying on CPMM prices to produce them."""
    cells = table._cells.copy()
    for cell, value in scores.items():
        cells["net_pnl_sol"][cell] = value
    cells.flags.writeable = False
    return replace(table, _cells=cells)


def test_s18_draw_order_and_p_value_and_s19_raw_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = make_spec(Condition("vol", "gte", 10, n=1), age=1, notional_lamports=2_000_000_000)
    rows = []
    for pool, launch, signals, tail in (
        ("c", 72, False, (FLAT, None, None)),
        ("b", 71, False, (None, None, None)),
        ("e", 72, True, (FLAT, FLAT, FLAT)),
        ("a", 71, True, (FLAT, None, None)),
        ("d", 72, False, (None, None, None)),
    ):
        rows.append((pool, launch, make_cohort((1.0, 1.0, 10.0 if signals else 5.0), *tail, None, *([None] * 71))))
    cohort = _join_pools(rows)
    table = _with_payoffs(build(spec, cohort), {(0, 0): -1.0, (2, 0): 1.0, (3, 0): -1.0})
    observed = evaluate(spec, cohort, outcomes=table)
    assert observed.written_off == 1
    words = []

    class RecordingPCG64:
        def __init__(self, seed: int) -> None:
            self.generator = PCG64(seed)

        def random_raw(self, size: tuple[int, int]) -> np.ndarray:
            raw = self.generator.random_raw(size)
            words.extend(raw.ravel().tolist())
            return raw

    monkeypatch.setattr(placebo, "PCG64", RecordingPCG64)
    result = placebo_test(spec, cohort, table, observed, n_trials=4, replicates=4)
    assert result.seed == PLACEBO_SEED == 5_427_326_730_394_985_615
    assert words[:2] == [9460579793683131622, 15430561414705986445]
    assert len(words) == 8
    assert result.n_attempts == 2
    assert result.replicates == 4
    assert result.t_obs == 0.0
    assert result.replicate_means == (0.5, 0.0, -1.0, -0.5)
    assert result.p_value == 3 / 5
    assert result.adjusted_p_value == pytest.approx(1 - (1 - 3 / 5) ** 4)
    assert result.null_description == PLACEBO_NULL_DESCRIPTION
    assert result.collisions == 0
    assert result.histogram.bin_edges[0] == -1.0
    assert result.histogram.bin_edges[-1] == 0.5
    assert result.histogram.counts == tuple(int(i in (0, 10, 20, 29)) for i in range(30))
    assert result.histogram == placebo_test(spec, cohort, table, observed, replicates=4).histogram

    normal = NormalDist()
    sd = pstdev(result.replicate_means)
    mde = result.mde
    assert mde is not None
    assert mde.sol_per_attempt == pytest.approx((normal.inv_cdf(0.95) + normal.inv_cdf(0.80)) * sd)
    assert mde.sidak_alpha == pytest.approx(1 - 0.95**0.25)
    assert mde.sidak_sol_per_attempt == pytest.approx((normal.inv_cdf(0.95**0.25) + normal.inv_cdf(0.80)) * sd)
    notional = spec.size.notional_lamports / 1e9
    assert mde.fraction_of_notional == mde.sol_per_attempt / notional
    assert mde.sidak_fraction_of_notional == mde.sidak_sol_per_attempt / notional


def test_age_six_control_ties_exactly() -> None:
    spec = _audit_spec(Condition("age", "gte", 6), age=6)
    rows = [(f"p{i:02}", 0, make_cohort(*_causal_bars((1.0,) * 8 + (0.9 if i < 7 else 1.0, 1.0)))) for i in range(35)]
    cohort = _join_pools(rows)
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    result = placebo_test(spec, cohort, table, observed)
    assert result.replicates == PLACEBO_B
    assert result.n_attempts == 35
    assert set(result.replicate_means) == {result.t_obs}
    assert result.p_value == result.adjusted_p_value == 1.0
    assert result.degenerate_null
    assert result.mde is None
    assert not result.raw_significance_unattainable
    assert not result.adjusted_significance_unattainable
    assert result.histogram.counts == (PLACEBO_B,)
    assert result.strata == (StratumDisclosure(0, 6, 35, (12, 12, 11), False, attempts=35),)
    assert result.collisions == 0


def _single_winner_cohort(n_pools: int, winning_pool: int) -> Cohort:
    winner = make_cohort(*_causal_bars((1.0, 1.0, 2.0, 2.0), signal_age=0))
    loser = make_cohort(FLAT, FLAT, FLAT, FLAT)
    return _join_pools([(f"p{i:02}", 0, winner if i == winning_pool else loser) for i in range(n_pools)])


def test_placebo_rejects_stale_strategy_results_before_sampling() -> None:
    cohort = _single_winner_cohort(25, winning_pool=0)
    spec = _audit_spec(Condition("age", "gte", 0), age=1)
    volume_spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    no_signal_spec = _audit_spec(Condition("vol", "gte", 11, n=1), age=1)
    table = build(spec, cohort)
    all_attempts = evaluate(spec, cohort, outcomes=table)
    winner_only = evaluate(volume_spec, cohort, outcomes=table)
    no_attempts = evaluate(no_signal_spec, cohort, outcomes=table)

    result = placebo_test(spec, cohort, table, all_attempts)
    assert result.n_attempts == 25
    assert result.p_value == 1.0
    [winning_attempt] = winner_only.attempts
    assert winning_attempt == all_attempts.attempts[0]
    assert placebo_test(volume_spec, cohort, table, winner_only).p_value == 374 / 10_001
    for stale in (winner_only, no_attempts):
        with pytest.raises(ValueError, match="strategy result"):
            placebo_test(spec, cohort, table, stale)
    with pytest.raises(ValueError, match="strategy result"):
        placebo_test(no_signal_spec, cohort, table, winner_only)


def test_mde_normal_approximation_in_the_auditors_discrete_null() -> None:
    cohort = _single_winner_cohort(10, winning_pool=0)
    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    table = build(spec, cohort)
    result = placebo_test(spec, cohort, table, evaluate(spec, cohort, outcomes=table))

    assert result.n_attempts == 1
    mde = result.mde
    assert mde is not None
    assert mde.sol_per_attempt == pytest.approx(0.72249)
    assert mde.method == "normal approximation"
    assert not result.degenerate_null
    assert not result.raw_significance_unattainable
    assert not result.adjusted_significance_unattainable
    assert "power is not guaranteed for discrete or skewed nulls" in " ".join((type(mde).__doc__ or "").split())

    # Under a common shift, count each distinct score at its empirical frequency.
    means = result.replicate_means
    rejecting_scores = {
        score
        for score in set(means)
        if (1 + sum(null >= score + mde.sol_per_attempt for null in means)) / (result.replicates + 1) <= 0.05
    }
    assert sum(score in rejecting_scores for score in means) / result.replicates == 0.0991


@pytest.mark.parametrize(
    ("replicates", "n_trials", "raw_unattainable", "adjusted_unattainable"),
    [(18, 1, True, True), (19, 1, False, False), (10_000, 512, False, False), (10_000, 513, False, True)],
)
def test_significance_attainability_uses_raw_and_adjusted_p_value_floors(
    replicates: int, n_trials: int, raw_unattainable: bool, adjusted_unattainable: bool
) -> None:
    cohort = _single_winner_cohort(10, winning_pool=0)
    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    result = placebo_test(spec, cohort, table, observed, n_trials=n_trials, replicates=replicates)

    assert result.raw_significance_unattainable is raw_unattainable
    assert result.adjusted_significance_unattainable is adjusted_unattainable
    assert result.mde is not None


def test_replicate_means_keep_binary64_cancellation_term() -> None:
    cohort = _join_pools([(f"p{i}", 0, make_cohort(FLAT, FLAT, FLAT, FLAT)) for i in range(3)])
    spec = make_spec()
    table = _with_payoffs(build(spec, cohort), {(0, 0): 1.0, (1, 0): 2**-53, (2, 0): -1.0})
    observed = evaluate(spec, cohort, outcomes=table)
    result = placebo_test(spec, cohort, table, observed, replicates=32)
    assert result.t_obs == 2**-53 / 3
    assert result.replicate_means == (2**-53 / 3,) * 32


def test_volume_rank_excludes_old_bars_and_preserves_binary64_ties() -> None:
    rows = []
    for i in reversed(range(30)):
        # With age 12 the launch volume falls out of the window, and the two
        # additions of 1 round away individually. All 30 volumes tie.
        first = (1.0, 1.0, float(2**54 if i == 0 else 0))
        start = (1.0, 1.0, float(2**53))
        small = (1.0, 1.0, float(i == 0))
        signal = (1.0, 1.1, 0.0) if i == 0 else (1.0, 1.0, 0.0)
        tail = (1.0, 1.0, 0.0)
        rows.append((f"p{i:02}", 0, make_cohort(first, start, small, small, *([tail] * 8), signal, tail, tail, tail)))
    cohort = _join_pools(rows)
    spec = make_spec(Condition("since_launch", "gte", 500), age=12)
    table = _with_payoffs(build(spec, cohort), {(row, 12): float(row) for row in range(30)})
    observed = evaluate(spec, cohort, outcomes=table)
    result = placebo_test(spec, cohort, table, observed, replicates=100)
    assert result.n_attempts == 1
    assert set(result.replicate_means) == set(range(20, 30))
    assert result.strata == (StratumDisclosure(0, 12, 30, (10, 10, 10), False, attempts=1),)


def test_r4_fallback_preserves_rejected_attempt_and_reads_shared_cells() -> None:
    spec = _audit_spec(Condition("vol", "gte", 1_000_000, n=1))
    rows = [(f"p{i:02}", 0, make_cohort(FLAT, FLAT, FLAT, FLAT)) for i in range(27)]
    rows.append(("p27", 0, make_cohort((1.0, 1.0, 1_000_000.0), FLAT, FLAT, FLAT, q0=1_000_000_000)))
    cohort = _join_pools(rows)
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    [attempt] = observed.attempts
    index = (cohort.pool_ids.index(attempt.pool_id), attempt.decision_bar)
    assert table.settlement(*index) == attempt.settlement == "slippage_rejected"
    assert table.status[index] == Status.SLIPPAGE_REJECTED
    assert table.net_pnl_sol[index] == attempt.net_pnl_sol == 0.0
    result = placebo_test(spec, cohort, table, observed)
    assert result.t_obs == 0.0
    assert result.p_value == 357 / 10_001
    assert result.collisions == 0
    assert result.strata == (StratumDisclosure(0, 0, 28, (10, 9, 9), True, attempts=1),)
    assert set(result.replicate_means) == set(table.net_pnl_sol[:, 0])


def test_r4_past_only_schedule_matches_exact_frozen_tail() -> None:
    cohort = _r4_fixed_schedule_cohort(Generator(PCG64(0)).integers(0, 2, (8, 30)))
    spec = make_spec(Condition("dd", "lte", -5_000, n=1), age=24, exit_rule=Exit(10_000, 5_000, 1))
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    assert all(
        attempt.net_pnl_sol == table.net_pnl_sol[cohort.pool_ids.index(attempt.pool_id), attempt.decision_bar]
        for attempt in observed.attempts
    )
    result = placebo_test(spec, cohort, table, observed)
    expected = _placebo_trials(spec, cohort, observed)
    assert result.replicate_means == expected.means
    assert result.collisions == expected.collisions > 0
    assert result.p_value == 4_466 / 10_001


def test_collision_flag_is_strictly_above_one_percent() -> None:
    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    rows = []
    for i in range(11):
        bars = list(_causal_bars((1.0,) * 5, signal_age=0 if i == 0 else 1 if i == 6 else None))
        if i != 6:
            bars[4] = None
        rows.append((f"p{i:02}", 70 if i == 6 else 71, make_cohort(*bars, *([None] * 70))))
    cohort = _join_pools(rows)
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    at_limit = placebo_test(spec, cohort, table, observed, replicates=50)
    above = placebo_test(spec, cohort, table, observed, replicates=43)
    assert at_limit.n_attempts == above.n_attempts == 2
    assert at_limit.collisions == above.collisions == 1
    assert at_limit.collision_rate == 0.01
    assert at_limit.status is None
    assert above.collision_rate == 1 / 86
    assert above.status == "unreliable: strata too small"
    assert at_limit.p_value == above.p_value == 1.0


def test_sidak_frozen_vector_through_placebo() -> None:
    spec = _audit_spec(Condition("since_launch", "gte", 10_000), age=1)
    rows = [(f"p{i:03}", 0, make_cohort((1.0, 2.0 if i == 20 else 1.0, 5.0), FLAT, FLAT, FLAT)) for i in range(201)]
    cohort = _join_pools(rows)
    table = _with_payoffs(build(spec, cohort), {(20, 0): 1.0})
    observed = evaluate(spec, cohort, outcomes=table)
    result = placebo_test(spec, cohort, table, observed, n_trials=4)
    assert result.n_attempts == 1
    assert result.p_value == 126 / 10_001
    assert result.adjusted_p_value == pytest.approx(float(Fraction(494703480899376, 10004000600040001)), abs=1e-16)


def test_no_attempts_do_not_initialize_the_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = make_cohort(FLAT, FLAT, FLAT, FLAT)
    spec = make_spec(Condition("age", "gte", 1))
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    assert observed.censored == 1

    def no_rng(seed: int) -> None:
        pytest.fail(f"initialized RNG with seed {seed} for an empty result")

    monkeypatch.setattr(placebo, "PCG64", no_rng)
    result = placebo_test(spec, cohort, table)
    assert result.n_attempts == result.collisions == 0
    assert result.t_obs is result.p_value is result.adjusted_p_value is result.mde is result.collision_rate is None
    assert not result.degenerate_null
    assert result.status is None
    assert result.replicate_means == result.strata == result.histogram.bin_edges == result.histogram.counts == ()


@pytest.mark.parametrize("mismatch", ["exec", "exit", "size", "cost", "cohort", "decision ages", "attempt PnL"])
def test_placebo_refuses_incompatible_outcomes(mismatch: str) -> None:
    cohort = make_cohort(*([FLAT] * 8))
    spec = make_spec()
    table = build(spec, cohort)
    observed = evaluate(spec, cohort, outcomes=table)
    match mismatch:
        case "exec":
            wrong = build(replace(spec, exec=replace(spec.exec, latency_bars=2)), cohort)
        case "exit":
            wrong = build(replace(spec, exit=replace(spec.exit, max_hold_bars=2)), cohort)
        case "size":
            wrong = build(replace(spec, size=Size(2_000_000_000)), cohort)
        case "cost":
            wrong = build(spec, cohort, cost_multiplier=2.0)
        case "cohort":
            wrong = build(spec, make_cohort(*([FLAT] * 8), alive=False))
        case "decision ages":
            wrong = build(replace(spec, universe=replace(spec.universe, max_age_bars=1)), cohort)
        case _:
            wrong = _with_payoffs(table, {(0, 0): -2.0})
    with pytest.raises(ValueError, match="outcome table"):
        placebo_test(spec, cohort, wrong, observed)


@pytest.mark.parametrize(
    "strategies", [pytest.param(60, id="ci"), pytest.param(300, marks=pytest.mark.slow, id="full")]
)
def test_blind_first_signal_calibration(strategies: int, monkeypatch: pytest.MonkeyPatch) -> None:
    params = SyntheticParams(
        n_pools=288,
        n_global=216,
        min_pool_bars=1,
        max_pool_bars=1,
        rug_probability=0.7,
        rug_timing_draws=12,
    )
    spec = _audit_spec(Condition("age", "gte", 0), age=12)
    rng = Generator(PCG64(1489))
    jitter = Generator(PCG64(3658))

    def blind_entry_mask(spec: StrategySpec, cohort: Cohort) -> np.ndarray:
        draws = rng.random((len(cohort.pool_ids), spec.universe.max_age_bars + 1)) < 0.02
        return draws & (np.arange(draws.shape[1]) < cohort.n_bars[:, None])

    monkeypatch.setattr("placebo.domain.engine.evaluation.entry_mask", blind_entry_mask)
    p_values = []
    randomized = []
    alpha, replicates = 0.05, 499
    for seed in range(strategies):
        cohort, _ = generate_cohort(params, seed)
        assert set(cohort.g0 // 72) == {0, 1, 2}
        table = build(spec, cohort)
        result = placebo_test(spec, cohort, table, replicates=replicates)
        assert result.t_obs is not None
        assert result.p_value is not None
        assert result.status is None
        p_values.append(result.p_value)
        # Randomize the observed rank among all ties, including the observed attempt set.
        lower = sum(value > result.t_obs for value in result.replicate_means) / (replicates + 1)
        randomized.append(jitter.uniform(lower, result.p_value))
    ks_p = kstest(randomized, "uniform").pvalue
    rejected = sum(p <= alpha for p in p_values)
    limit = alpha + 2 * sqrt(alpha * (1 - alpha) / strategies)
    print(
        f"Blind calibration: KS p={ks_p:.6f}, rejected {rejected}/{strategies} "
        f"({rejected / strategies:.2%}), limit={limit:.2%}"
    )
    assert ks_p > 0.01
    assert rejected / strategies <= limit


def test_volume_spike_detects_planted_edge() -> None:
    params = SyntheticParams(
        n_pools=240, n_global=216, max_pool_bars=48, signal_drift=0.10, signal_volume_multiplier=4.0
    )
    lookback = params.signal_volume_lookback
    multiplier = params.signal_volume_multiplier
    # The DSL denominator includes the current bar. Translate the planted threshold to that window.
    threshold = round(10_000 * (lookback + 1) * multiplier / (lookback + multiplier))
    spec = make_spec(
        Condition("vol_ratio", "gte", threshold, n=1, m=lookback + 1), age=36, exit_rule=Exit(10_000, 5_000, 5)
    )
    significant = 0
    for seed in range(20):
        cohort, truth = generate_cohort(params, seed)
        table = build(spec, cohort)
        observed = evaluate(spec, cohort, outcomes=table)
        rows = {pool: row for row, pool in enumerate(cohort.pool_ids)}
        planted = set(truth.planted_events)
        assert observed.attempts
        assert all((rows[attempt.pool_id], attempt.decision_bar) in planted for attempt in observed.attempts)
        result = placebo_test(spec, cohort, table, observed, replicates=499)
        assert result.p_value is not None
        significant += result.p_value < 0.01
    print(f"Planted volume-spike edge: {significant}/20 seeds with p < 0.01 ({significant / 20:.0%})")
    assert significant >= 18


@pytest.mark.slow
@pytest.mark.parametrize(("n_pools", "n_global"), [(6_000, 288), (1_964, 1_443)])
def test_placebo_benchmark(n_pools: int, n_global: int, monkeypatch: pytest.MonkeyPatch) -> None:
    params = SyntheticParams(n_pools=n_pools, n_global=n_global, min_pool_bars=8, max_pool_bars=48)
    cohort, _ = generate_cohort(params, seed=3)
    spec = _audit_spec(Condition("vol", "gte", 2_000, n=1), age=24)
    started = perf_counter()
    table = build(spec, cohort)
    table_seconds = perf_counter() - started
    fsum_seconds = 0.0
    calculate_means = placebo._replicate_means

    def timed_means(pnls: np.ndarray) -> tuple[float, ...]:
        nonlocal fsum_seconds
        started = perf_counter()
        means = calculate_means(pnls)
        fsum_seconds += perf_counter() - started
        return means

    monkeypatch.setattr(placebo, "_replicate_means", timed_means)
    started = perf_counter()
    result = placebo_test(spec, cohort, table)
    elapsed = perf_counter() - started
    print(
        f"Placebo benchmark: {n_pools:,} pools, {n_global:,} bars, {result.n_attempts:,} attempts, "
        f"B={result.replicates:,}, R {table_seconds:.3f}s, placebo {elapsed:.3f}s (fsum {fsum_seconds:.3f}s)"
    )
    assert result.n_attempts >= 0.75 * n_pools
    assert len(result.replicate_means) == PLACEBO_B
