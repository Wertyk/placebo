# ruff: noqa: PLR2004 - Literal values describe the test vectors.
from copy import copy, deepcopy
from dataclasses import fields, replace
from math import ceil, floor
from struct import pack
from time import perf_counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Cohort, Provenance
from placebo.domain.engine import evaluate
from placebo.domain.engine.features import entry_mask, first_signals
from placebo.domain.engine.ladder import honesty_ladder
from placebo.domain.engine.outcomes import Status, build
from placebo.domain.semantics import reference_v1
from placebo.domain.semantics.reference_v1 import Trade
from placebo.domain.spec.model import (
    FEATURES,
    MAX_SAFE_INTEGER,
    Condition,
    Entry,
    Execution,
    Exit,
    Impact,
    Size,
    StrategySpec,
    Universe,
)
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort

IMPACT = Impact("cpmm_pool_open_k")


def make_spec(*conditions: Condition, age: int = 8) -> StrategySpec:
    return StrategySpec(
        "placebo/v1",
        Universe("pumpswap_graduates", age),
        Entry(conditions or (Condition("age", "gte", 0),)),
        Exit(10_000, 5_000, 1),
        Size(1_000_000_000),
        Execution(0, 10_000, IMPACT),
    )


def make_cohort(
    closes: list[list[float]],
    *,
    alive: list[bool],
    volumes: list[list[float]] | None = None,
    lengths: list[int] | None = None,
    tradeable: NDArray[np.bool_] | None = None,
) -> Cohort:
    close = np.array(closes, dtype=np.float64)
    opening = close.copy()
    opening[:, 1:] = close[:, :-1]
    n_pools, width = close.shape
    n_bars = np.array(lengths if lengths is not None else [width] * n_pools, dtype=np.int64)
    traded = np.arange(width) < n_bars[:, None] if tradeable is None else tradeable
    return Cohort(
        t0_unix=0,
        n_global=width,
        pool_ids=tuple(f"pool-{row:03}" for row in reversed(range(n_pools))),
        g0=width - n_bars,
        n_bars=n_bars,
        open=opening,
        high=np.maximum(close, opening),
        low=np.minimum(close, opening),
        close=close,
        volume_usd=traded.astype(np.float64) if volumes is None else np.array(volumes, dtype=np.float64),
        tradeable=traded,
        alive_now=np.array(alive, dtype=np.bool_),
        open_q0_lamports=np.full(n_pools, 100_000_000_000, dtype=np.int64),
        open_b0_raw=np.full(n_pools, 100, dtype=np.int64),
        base_decimals=np.zeros(n_pools, dtype=np.int64),
        mayhem=np.zeros(n_pools, dtype=np.bool_),
        provenance=Provenance(True, "fixture", None, {}, "synthetic", no_trade_pool_ids=("no-trade",)),
    )


def assert_matches_reference(spec: StrategySpec, cohort: Cohort) -> None:
    table = build(spec, cohort)
    expected = reference_v1.evaluate(spec, cohort)
    assert evaluate(spec, cohort) == expected
    assert evaluate(spec, cohort, outcomes=table) == expected
    assert evaluate(spec, cohort, outcomes=table).mean_pnl_sol == expected.mean_pnl_sol

    mask = entry_mask(spec, cohort)
    signals = first_signals(mask)
    for pool in range(len(cohort.pool_ids)):
        row = mask[pool, :]
        end = min(spec.universe.max_age_bars + 1, int(cohort.n_bars[pool]))
        assert not row[end:].any()
        assert int(signals[pool]) == (
            decision if (decision := reference_v1._entry_decision(spec, cohort, pool)) is not None else -1
        )
        for age in range(end):
            assert row[age] == all(reference_v1._matches(cond, cohort, pool, age) for cond in spec.entry.all)
            scalar = reference_v1._execute_entry(spec, cohort, pool, age, spec.size.notional_lamports / 1e9)
            actual = table.settlement(pool, age)
            assert actual == scalar
            status = scalar.outcome if isinstance(scalar, Trade) else scalar
            assert table.status[pool, age] == Status[status.upper()]
            if isinstance(actual, Trade) and isinstance(scalar, Trade):
                for field in fields(Trade):
                    value = getattr(scalar, field.name)
                    if isinstance(value, float):
                        assert pack("d", getattr(actual, field.name)) == pack("d", value)
                assert pack("d", table.net_pnl_sol[pool, age]) == pack("d", scalar.net_pnl_sol)
            elif scalar != "censored":
                assert pack("d", table.net_pnl_sol[pool, age]) == pack("d", 0.0)
        if end < row.size:
            assert table.status[pool, end] == Status.PADDING
            with pytest.raises(IndexError):
                table.settlement(pool, end)


@st.composite
def synthetic_cases(draw: st.DrawFn, *, extended: bool = False) -> tuple[StrategySpec, Cohort]:
    width = draw(st.integers(6, 90 if extended else 28))
    params = SyntheticParams(
        n_pools=draw(st.integers(1, 40 if extended else 6)),
        n_global=width,
        min_pool_bars=1,
        max_pool_bars=width // 2,
        rug_probability=draw(st.sampled_from((0.0, 0.4, 1.0))),
        rug_timing_draws=draw(st.integers(1, 4)),
        log_volatility=draw(st.sampled_from((0.0, 0.035, 0.3))),
        missing_share=draw(st.sampled_from((0.0, 0.35, 0.85))),
        mayhem_share=draw(st.sampled_from((0.0, 0.5, 1.0))),
    )
    cohort, _ = generate_cohort(params, seed=draw(st.integers(0, 2**32 - 1)))
    age = draw(st.integers(1, width))
    # Unique feature names keep conjunctions valid while testing more than one condition.
    conditions = []
    for feature in draw(st.lists(st.sampled_from(FEATURES), min_size=1, max_size=6, unique=True)):
        op = draw(st.sampled_from(("gte", "lte")))
        windows = st.one_of(st.integers(1, 8), st.just(width + 1))
        n = draw(windows) if feature in ("ret", "vol", "vol_ratio", "dd") else None
        m = draw(windows) if feature == "vol_ratio" else None
        if feature == "age":
            threshold = draw(st.integers(0, age))
        else:
            query = Condition(feature, op, 0, n=n, m=m)
            pool = draw(st.integers(0, params.n_pools - 1))
            bar = draw(st.integers(0, int(cohort.n_bars[pool]) - 1))
            value = reference_v1._feature(query, cohort, pool, bar)
            edges = [-MAX_SAFE_INTEGER, -10_000, -1, 0, 1, 10_000, MAX_SAFE_INTEGER]
            if value is not None:
                edges.extend((floor(value), ceil(value)))
            threshold = draw(st.sampled_from(edges))
        conditions.append(Condition(feature, op, threshold, n=n, m=m))

    spec = replace(
        make_spec(*conditions, age=age),
        exit=Exit(
            draw(st.sampled_from((1, 2_000, 10_000, MAX_SAFE_INTEGER))),
            draw(st.sampled_from((1, 2_000, 5_000, 10_000))),
            draw(st.one_of(st.integers(1, 4), st.integers(width // 3, width))),
        ),
        size=Size(draw(st.sampled_from((1, 10_000_000, 1_000_000_000, MAX_SAFE_INTEGER)))),
        exec=Execution(
            draw(st.sampled_from((0, 125, 10_000))),
            draw(st.sampled_from((1, 150, 2_000, 10_000, MAX_SAFE_INTEGER))),
            IMPACT,
            draw(st.integers(1, 4)),
            draw(st.sampled_from((0, 1_000_000, MAX_SAFE_INTEGER))),
        ),
    )
    return spec, cohort


@settings(max_examples=150, deadline=None)
@given(case=synthetic_cases())
def test_numpy_matches_scalar_reference(case: tuple[StrategySpec, Cohort]) -> None:
    assert_matches_reference(*case)


@pytest.mark.slow
@settings(max_examples=400, deadline=None)
@given(case=synthetic_cases(extended=True))
def test_numpy_matches_scalar_reference_extended(case: tuple[StrategySpec, Cohort]) -> None:
    assert_matches_reference(*case)


def test_feature_rounding_and_padding() -> None:
    cohort = make_cohort(
        [[1.0] * 5, [1.0] * 5],
        alive=[True, False],
        volumes=[[2**52, 0.5, 0.5, 2, 0], [1, 0, 0, 0, 0]],
        lengths=[5, 2],
    )
    assert_matches_reference(make_spec(Condition("vol", "gte", 2**52 + 1, n=3)), cohort)
    assert not entry_mask(make_spec(Condition("vol", "gte", 2**52 + 1, n=3)), cohort).any()
    assert_matches_reference(make_spec(Condition("vol_ratio", "lte", 0, n=1, m=2)), cohort)
    assert_matches_reference(make_spec(Condition("dd", "gte", 0, n=MAX_SAFE_INTEGER)), cohort)


def test_volume_sums_in_chronological_order() -> None:
    cohort = make_cohort([[1.0] * 8], alive=[True], volumes=[[2**52] + [0.5] * 7])
    condition = Condition("vol", "gte", 2**52 + 1, n=8)
    assert not reference_v1._matches(condition, cohort, 0, 7)
    assert not entry_mask(make_spec(condition), cohort)[0, 7]


@pytest.mark.parametrize(
    ("closes", "q0", "b0", "decimals"),
    [
        ([1.0] * 7, 9_223_372_036_854_775_701, 9_223_372_036_854_774_711, 18),
        ([1.0, 1.0, 1.25, 1.25, 1.25], 9_007_199_254_740_999, 100, 0),
    ],
)
def test_reserve_ratios_are_rounded_from_integers(closes: list[float], q0: int, b0: int, decimals: int) -> None:
    cohort = make_cohort([closes], alive=[True])
    cohort = replace(
        cohort,
        open_q0_lamports=np.array([q0], dtype=np.int64),
        open_b0_raw=np.array([b0], dtype=np.int64),
        base_decimals=np.array([decimals], dtype=np.int64),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    assert_matches_reference(make_spec(), cohort)


def test_forced_settlements_cover_each_status() -> None:
    cohort = make_cohort(
        [
            [1.0] * 8,
            [1.0] * 8,
            [1.0] * 8,
            [1.0, 0.25] + [0.25] * 6,
            [1.0, 1.0, 2.5] + [2.5] * 5,
            [1.0] * 8,
            [1.0] * 8,
            [1.0] * 8,
        ],
        alive=[True] * 6 + [False] * 2,
        lengths=[3] + [8] * 7,
        tradeable=np.array(
            [
                [True] * 3 + [False] * 5,
                [True] + [False] * 7,
                *[[True] * 8] * 4,
                [True, True] + [False] * 6,
                [True] + [False] * 6 + [True],
            ]
        ),
    )
    quote_reserves = cohort.open_q0_lamports.copy()
    quote_reserves[2] = 60_000_000
    cohort = replace(
        cohort,
        open_q0_lamports=quote_reserves,
        mayhem=quote_reserves < 100_000_000,
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    spec = make_spec()
    spec = replace(spec, exec=replace(spec.exec, max_entry_slippage_bp=200))
    assert_matches_reference(spec, cohort)
    table = build(spec, cohort)
    assert table.status[:, 0].tolist() == [
        Status.CENSORED,
        Status.UNFILLED,
        Status.SLIPPAGE_REJECTED,
        Status.STOP_LOSS,
        Status.TAKE_PROFIT,
        Status.TIME,
        Status.WRITTEN_OFF,
        Status.WRITTEN_OFF,
    ]
    assert np.isnan(table.net_pnl_sol[0, 0])
    delayed = table.settlement(7, 0)
    assert isinstance(delayed, Trade)
    assert delayed.exit_decision_bar is None


@pytest.mark.parametrize(("close", "outcome"), [(0.75, "stop_loss"), (1.75, "take_profit")])
def test_outcome_table_exit_thresholds_are_inclusive(close: float, outcome: str) -> None:
    cohort = make_cohort([[1.0, close, 1.0, 1.0]], alive=[True], volumes=[[5.0] * 4])
    cohort = replace(
        cohort,
        open=np.ones_like(cohort.close),
        high=np.maximum(1.0, cohort.close),
        low=np.minimum(1.0, cohort.close),
        open_b0_raw=np.array([10_000], dtype=np.int64),
        base_decimals=np.array([2], dtype=np.int64),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    spec = replace(
        make_spec(age=4), exit=Exit(4_000, 4_000, 1), size=Size(25_000_000_000), exec=Execution(0, 2_500, IMPACT)
    )
    [expected] = reference_v1.evaluate(spec, cohort).trades
    assert expected.entry_price == 1.25
    assert expected.outcome == outcome
    assert expected.exit_decision_bar == 1
    assert build(spec, cohort).settlement(0, 0) == expected


def test_nonfinite_features_are_undefined_and_invalid_forced_reserves_raise() -> None:
    cohort = make_cohort([[1e-300, 1e308, 1e308, 1e308, 1e308]], alive=[True], volumes=[[1e308, 1e308, 1, 1, 1]])
    no_signal = make_spec(Condition("vol_ratio", "lte", 0, n=1, m=2), age=1)
    assert not entry_mask(no_signal, cohort).any()
    overflow = make_spec(Condition("since_launch", "gte", 0), age=2)
    assert entry_mask(overflow, cohort).tolist() == [[True, False, False]]
    with pytest.raises(ValueError, match="CPMM reserves"):
        build(no_signal, cohort)
    with pytest.raises(ValueError, match="CPMM reserves"):
        evaluate(make_spec(Condition("age", "gte", 1)), cohort)
    assert evaluate(no_signal, cohort) == reference_v1.evaluate(no_signal, cohort)


def test_build_rejects_overflowed_entry_prices() -> None:
    cohort = make_cohort([[1e220] * 5], alive=[True])
    with pytest.raises(ValueError, match="entry prices must be finite and positive"):
        build(make_spec(), cohort)


def test_outcome_table_reuses_execution_across_entry_rules() -> None:
    cohort = make_cohort([[1.0] * 10, [1.0] * 10], alive=[True, False], lengths=[10, 4])
    spec = make_spec(age=4)
    table = build(spec, cohort)
    updated = replace(spec, entry=Entry((Condition("age", "gte", 2),)))
    assert evaluate(updated, cohort, outcomes=table) == reference_v1.evaluate(updated, cohort)
    assert not table.net_pnl_sol.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        table.net_pnl_sol.setflags(write=True)
    with pytest.raises(IndexError):
        table.settlement(-1, 0)
    with pytest.raises(ValueError, match="execution"):
        evaluate(replace(spec, size=Size(2)), cohort, outcomes=table)
    with pytest.raises(ValueError, match="decision ages"):
        evaluate(replace(spec, universe=replace(spec.universe, max_age_bars=5)), cohort, outcomes=table)


def test_outcome_table_accepts_first_signal_indices() -> None:
    cohort = make_cohort([[1.0] * 6], alive=[True])
    spec = make_spec()
    age = first_signals(entry_mask(spec, cohort))[0]
    table = build(spec, cohort)
    settlement = table.settlement(np.int64(0), age)
    assert isinstance(settlement, Trade)
    assert settlement.outcome == "time"
    assert settlement == table.settlement(0, 0)


def test_outcome_table_stays_read_only_when_copied() -> None:
    cohort = make_cohort([[1.0] * 6], alive=[True])
    table = build(make_spec(), cohort)
    for candidate in (table, copy(table), deepcopy(table)):
        with pytest.raises(ValueError, match="read-only"):
            candidate.status[0, 0] = Status.CENSORED
        with pytest.raises(ValueError, match="read-only"):
            candidate.net_pnl_sol[0, 0] = 17.0


def test_ladder_rug_contribution_and_counters() -> None:
    cohort = make_cohort(
        [[1.0, 1.5, 1.5, 1.5]] * 2 + [[1.0, 0.125, 0.125, 0.125], [1.0] * 4],
        alive=[True, True, False, False],
        lengths=[4, 4, 4, 3],
        tradeable=np.array([[True] * 4, [True] * 4, [True, True, False, False], [True, True, True, False]]),
    )
    spec = make_spec()
    ladder = honesty_ladder(spec, cohort)
    survivors, all_pools, realistic = ladder.steps
    assert tuple(step.label for step in ladder.steps) == ("naive_survivors", "with_dead_pools", "realistic_execution")
    assert survivors.mean_pnl_sol == 0.5
    assert all_pools.mean_pnl_sol == (2 * 0.5 - 0.875) / 3
    assert all_pools.total_pnl_sol == 0.125
    assert (survivors.attempts, all_pools.attempts, realistic.attempts) == (2, 3, 3)
    assert (survivors.pools_excluded, all_pools.pools_excluded, realistic.pools_excluded) == (2, 0, 0)
    assert (all_pools.decisions, all_pools.filled, all_pools.censored) == (4, 3, 1)
    assert (realistic.decisions, realistic.filled, realistic.censored, realistic.written_off) == (4, 3, 1, 1)
    assert ladder.no_trade_pool_count == 1
    assert realistic.mean_pnl_sol == reference_v1.evaluate(spec, cohort).mean_pnl_sol
    assert all(step.assumptions for step in ladder.steps)


def test_naive_ladder_exits_at_first_target_before_deadline() -> None:
    cohort = make_cohort([[1.0, 2.0, 0.5, 0.5, 0.5, 0.5]], alive=[True])
    spec = replace(make_spec(), exit=Exit(10_000, 5_000, 2))
    survivors, all_pools, _ = honesty_ladder(spec, cohort).steps
    assert survivors.mean_pnl_sol == all_pools.mean_pnl_sol == 1.0


@pytest.mark.parametrize("per_leg_fee", [0.04, 0.2])
def test_cost_sensitivity_affine_with_fixed_fill_and_network_fees(per_leg_fee: float) -> None:
    cohort = make_cohort([[1.0, 1.0, 1.25, 1.25, 1.25]], alive=[True])
    spec = replace(make_spec(), exec=Execution(0, 10_000, IMPACT, priority_fee_lamports=int(per_leg_fee * 1e9) - 5_000))
    ladder = honesty_ladder(spec, cohort)
    sensitivity = ladder.cost_sensitivity
    # S9-S11 with P=1, K=10_000 at entry and P=1.25 at exit. Only network fees vary.
    tokens = 100.0 / 101.0
    gross = np.sqrt(10_000 * 1.25) * tokens / (np.sqrt(10_000 / 1.25) + tokens)
    before_costs = gross - 1.0
    two_leg_fee = 2 * per_leg_fee
    assert sensitivity.mean_at_zero == before_costs
    assert sensitivity.mean_at_one == before_costs - two_leg_fee == ladder.steps[2].mean_pnl_sol
    assert sensitivity.mean_at_two == pytest.approx(before_costs - 2 * two_leg_fee)
    assert sensitivity.break_even_multiple == pytest.approx(before_costs / two_leg_fee, abs=1e-6)


def test_multiplier_scales_pool_and_network_fees_with_fixed_fills() -> None:
    cohort = make_cohort([[1.0, 1.0, 1.25, 1.25, 1.25]], alive=[True])
    spec = replace(make_spec(), exec=Execution(125, 10_000, IMPACT, priority_fee_lamports=7_000))
    for multiplier in (0.0, 1.0, 2.0):
        settlement = build(spec, cohort, multiplier).settlement(0, 0)
        assert isinstance(settlement, Trade)
        fee = 0.0125 * multiplier
        curve_input = 1.0 / (1.0 + fee)
        tokens = 100.0 * curve_input / (100.0 + curve_input)
        gross = np.sqrt(12_500.0) * tokens / (np.sqrt(8_000.0) + tokens)
        assert settlement.entry_fee_sol == 1.0 - curve_input
        assert settlement.exit_fee_sol == gross * fee
        assert settlement.entry_base_fee_sol == settlement.exit_base_fee_sol == 5e-6 * multiplier
        assert settlement.entry_priority_fee_sol == settlement.exit_priority_fee_sol == 7e-6 * multiplier
        assert settlement.net_pnl_sol == gross * (1.0 - fee) - 1.0 - 2.0 * (12e-6 * multiplier)
        assert settlement.exit_fill_bar == 3
    for invalid in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="cost multiplier"):
            build(spec, cohort, invalid)


@pytest.mark.parametrize(
    ("closes", "status"),
    [
        ([1.0, 1.0, 1.0, 1.0], "no edge at actual or zero costs"),
        ([1.0, 1.0, 4.0, 4.0], "no crossing bracketed at sampled costs"),
        ([1.0, 1.0, 1.0], "no attempts"),
    ],
)
def test_break_even_can_be_undefined(closes: list[float], status: str) -> None:
    ladder = honesty_ladder(make_spec(), make_cohort([closes], alive=[True]))
    sensitivity = ladder.cost_sensitivity
    assert sensitivity.break_even_multiple is None
    assert sensitivity.break_even_status == status


def test_break_even_search_can_miss_a_crossing_between_samples() -> None:
    cohort = make_cohort([[1.0, 1.0, 2.0199985, 2.0199995, 0.5, 2.1, 2.1]], alive=[True])
    spec = replace(make_spec(), exit=Exit(10_000, 5_000, 2), exec=Execution(1, 10_000, IMPACT, latency_bars=2))
    sensitivity = honesty_ladder(spec, cohort).cost_sensitivity
    assert sensitivity.mean_at_zero is not None
    assert sensitivity.mean_at_zero > 0.0
    assert build(spec, cohort, cost_multiplier=0.5).net_pnl_sol[0, 0] < 0.0
    assert sensitivity.mean_at_one is not None
    assert sensitivity.mean_at_one > 0.0
    assert sensitivity.break_even_multiple is None
    assert sensitivity.break_even_status == "no crossing bracketed at sampled costs"


def test_empty_cohort_still_reports_no_trade_census() -> None:
    row = make_cohort([[1.0] * 4], alive=[True])
    cohort = replace(
        row,
        n_global=0,
        pool_ids=(),
        provenance=replace(row.provenance, fingerprint=""),
        **{field: getattr(row, field)[:0] for field in COHORT_ARRAY_FIELDS},
    )
    spec = make_spec(Condition("dd", "gte", 0, n=1))
    assert build(spec, cohort).status.shape == (0, 0)
    assert evaluate(spec, cohort) == reference_v1.evaluate(spec, cohort)
    ladder = honesty_ladder(spec, cohort)
    assert ladder.no_trade_pool_count == 1
    assert all(step.decisions == step.attempts == 0 and step.mean_pnl_sol is None for step in ladder.steps)


@pytest.mark.slow
def test_engine_benchmark() -> None:
    cohort, _ = generate_cohort(
        SyntheticParams(n_pools=2_000, n_global=1_443, min_pool_bars=1, max_pool_bars=1, mayhem_share=0.25),
        seed=17,
    )
    spec = replace(
        make_spec(Condition("vol_ratio", "gte", 10_000, n=12, m=96), age=288),
        exit=Exit(10_000, 5_000, 288),
        exec=Execution(125, 2_000, IMPACT),
    )
    other = replace(spec, entry=Entry((Condition("dd", "lte", -500, n=24),)))
    start = perf_counter()
    table = build(spec, cohort)
    result = evaluate(spec, cohort, outcomes=table)
    cold = perf_counter() - start
    start = perf_counter()
    reused = evaluate(other, cohort, outcomes=table)
    warm = perf_counter() - start
    print(
        f"R {table.status.shape}, {len(result.attempts)} / {len(reused.attempts)} attempts, "
        f"build + evaluate {cold:.3f}s, reused R {warm:.3f}s"
    )
    assert result == reference_v1.evaluate(spec, cohort)
    assert reused == reference_v1.evaluate(other, cohort)
