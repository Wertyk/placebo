# ruff: noqa: PLR2004 - Literal values are the hand-worked test vectors.
from collections import Counter
from collections.abc import Iterable
from dataclasses import FrozenInstanceError, dataclass, replace
from fractions import Fraction
from itertools import product
from math import comb, copysign, fsum, sqrt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.random import PCG64, Generator

from placebo.domain.cohort.model import COHORT_ARRAY_FIELDS, Cohort, Provenance
from placebo.domain.semantics.reference_v1 import (
    Attempt,
    ReferenceResult,
    Trade,
    _entry_decision,
    _execute_entry,
    evaluate,
)
from placebo.domain.semantics.version import (
    PLACEBO_B,
    PLACEBO_COLLISION_LIMIT_PERCENT,
    PLACEBO_COLLISION_STATUS,
    PLACEBO_LAUNCH_BUCKET_BARS,
    PLACEBO_SEED,
)
from placebo.domain.spec.model import (
    FEATURES,
    Condition,
    Entry,
    Execution,
    Exit,
    Feature,
    Impact,
    Size,
    StrategySpec,
    Universe,
)
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort

type Bar = tuple[float, float, float] | tuple[float, float, float, float] | None
FLAT: Bar = (1.0, 1.0, 5.0)
DEFAULT_EXIT = Exit(2_000, 2_000, 1)
DEFAULT_EXECUTION = Execution(0, 2_000, Impact("cpmm_pool_open_k"))


def make_cohort(
    *bars: Bar,
    alive: bool = True,
    q0: int = 100_000_000_000,
    b0: int = 10_000,
    decimals: int = 2,
    window: int | None = None,
) -> Cohort:
    opening, high, low, close, volume, tradeable = [], [], [], [], [], []
    for bar in bars:
        tradeable.append(bar is not None)
        if bar is None:
            o, c, v, h = close[-1], close[-1], 0.0, close[-1]
        else:
            o, c, v = bar[:3]
            h = bar[3] if len(bar) == 4 else max(o, c)
        opening.append(o)
        high.append(h)
        low.append(min(o, c))
        close.append(c)
        volume.append(v)
    n_bars = len(bars) if window is None else window
    return Cohort(
        t0_unix=600,
        n_global=3 + n_bars,
        pool_ids=("pool-a",),
        g0=np.array([3], dtype=np.int64),
        n_bars=np.array([n_bars], dtype=np.int64),
        open=np.array([opening], dtype=np.float64),
        high=np.array([high], dtype=np.float64),
        low=np.array([low], dtype=np.float64),
        close=np.array([close], dtype=np.float64),
        volume_usd=np.array([volume], dtype=np.float64),
        tradeable=np.array([tradeable], dtype=np.bool_),
        alive_now=np.array([alive], dtype=np.bool_),
        open_q0_lamports=np.array([q0], dtype=np.int64),
        open_b0_raw=np.array([b0], dtype=np.int64),
        base_decimals=np.array([decimals], dtype=np.int64),
        mayhem=np.array([False], dtype=np.bool_),
        provenance=Provenance(synthetic=True, source="fixture", seed=None, params={}, candle_provider="fixture"),
    )


def make_spec(
    *conditions: Condition,
    age: int = 4,
    exit_rule: Exit = DEFAULT_EXIT,
    notional_lamports: int = 1_000_000_000,
    execution: Execution = DEFAULT_EXECUTION,
) -> StrategySpec:
    return StrategySpec(
        "placebo/v1",
        Universe("pumpswap_graduates", age),
        Entry(conditions or (Condition("age", "gte", 0),)),
        exit_rule,
        Size(notional_lamports),
        execution,
    )


def test_missing_bars_carry_close_and_never_fill() -> None:
    cohort = make_cohort(FLAT, None, FLAT, None, None, FLAT, FLAT)
    [trade] = evaluate(make_spec(Condition("age", "gte", 1), Condition("ret", "lte", 0, n=1)), cohort).trades
    assert cohort.volume_usd[0, 1] == 0.0
    assert cohort.open[0, 1] == cohort.high[0, 1] == cohort.low[0, 1] == cohort.close[0, 0]
    assert (trade.decision_bar, trade.entry_fill_bar, trade.exit_decision_bar, trade.exit_fill_bar) == (1, 2, 3, 5)
    assert trade.outcome == "time"


def test_gap_through_stop_and_exit_conditions_start_on_entry_bar() -> None:
    cohort = make_cohort(FLAT, (1.0, 0.7, 5.0), (0.25, 0.25, 5.0), FLAT, FLAT)
    [trade] = evaluate(make_spec(), cohort).trades
    assert (trade.entry_fill_bar, trade.exit_decision_bar, trade.exit_fill_bar) == (1, 1, 2)
    assert trade.outcome == "stop_loss"
    assert trade.exit_open == 0.25
    assert trade.exit_price is not None
    assert trade.exit_price < 0.25
    assert trade.net_pnl_sol < -0.75


def test_take_profit_takes_precedence_over_time_and_uses_close() -> None:
    cohort = make_cohort(FLAT, (1.0, 1.0, 5.0, 10.0), (1.0, 1.5, 5.0), (1.7, 1.7, 5.0))
    [trade] = evaluate(make_spec(), cohort).trades
    assert (trade.exit_decision_bar, trade.exit_fill_bar) == (2, 3)
    assert trade.outcome == "take_profit"
    assert trade.exit_open == 1.7


@pytest.mark.parametrize(("close", "outcome"), [(0.75, "stop_loss"), (1.75, "take_profit")])
def test_exit_price_thresholds_are_inclusive(close: float, outcome: str) -> None:
    spec = make_spec(
        exit_rule=Exit(4_000, 4_000, 1),
        notional_lamports=25_000_000_000,
        execution=Execution(0, 2_500, Impact("cpmm_pool_open_k")),
    )
    [trade] = evaluate(spec, make_cohort(FLAT, (1.0, close, 5.0), FLAT, FLAT)).trades
    assert trade.entry_price == 1.25
    assert trade.outcome == outcome
    assert trade.exit_decision_bar == 1


def test_written_off_dead_pool_and_alive_snapshot_is_ignored() -> None:
    cohort = make_cohort(FLAT, FLAT, (1.0, 0.01, 5.0), None, None, None, alive=False)
    spec = make_spec(execution=Execution(125, 2_000, Impact("cpmm_pool_open_k"), priority_fee_lamports=1_000_000))
    result = evaluate(spec, cohort)
    [trade] = result.trades
    assert (result.decisions, result.filled, result.written_off, result.censored) == (1, 1, 1, 0)
    assert trade.outcome == "written_off"
    assert trade.exit_decision_bar == 2
    assert trade.exit_fill_bar is trade.exit_open is trade.exit_price is None
    assert trade.entry_fee_sol == 1.0 - 1.0 / 1.0125
    assert trade.entry_base_fee_sol == 0.000005
    assert trade.entry_priority_fee_sol == 0.001
    assert trade.exit_fee_sol == trade.exit_base_fee_sol == trade.exit_priority_fee_sol == 0.0
    assert trade.net_pnl_sol == -1.0 - 0.001005
    assert (
        evaluate(
            spec, replace(cohort, alive_now=np.array([True]), provenance=replace(cohort.provenance, fingerprint=""))
        )
        == result
    )


def test_delayed_entry_beyond_nominal_horizon_is_written_off() -> None:
    result = evaluate(make_spec(), make_cohort(FLAT, None, None, FLAT))
    [trade] = result.trades
    assert (result.filled, result.written_off, result.censored) == (1, 1, 0)
    assert trade.entry_fill_bar == 3
    assert trade.exit_decision_bar is trade.exit_fill_bar is None
    assert trade.net_pnl_sol == -1.0 - 0.000005


@pytest.mark.parametrize(("window", "censored"), [(4, 1), (5, 0)])
def test_censoring_uses_decision_and_observed_length_instead_of_padding(window: int, censored: int) -> None:
    spec = make_spec(Condition("age", "gte", 1))
    cohort = make_cohort(FLAT, FLAT, None, None, None, None, window=window)
    result = evaluate(spec, cohort)
    assert (result.decisions, result.censored, result.unfilled) == (1, censored, 1 - censored)
    assert result.trades == ()
    assert len(result.attempts) == 1 - censored
    assert result.mean_pnl_sol == (None if censored else 0.0)


def test_censoring_excludes_a_trade_even_if_an_early_stop_could_fill() -> None:
    spec = make_spec(Condition("age", "gte", 1))
    bars = (FLAT, FLAT, (1.0, 0.5, 5.0), FLAT)
    censored = evaluate(spec, make_cohort(*bars))
    assert (censored.censored, censored.filled) == (1, 0)
    (trade,) = evaluate(spec, make_cohort(*bars, None)).trades
    assert (trade.entry_fill_bar, trade.exit_decision_bar, trade.exit_fill_bar) == (2, 2, 3)


def test_entry_slippage_limit_and_opening_reserve_units() -> None:
    spec = make_spec(notional_lamports=12_500_000_000, execution=Execution(0, 1_250, Impact("cpmm_pool_open_k")))
    normal = make_cohort(*([FLAT] * 5))
    smaller = make_cohort(*([FLAT] * 5), q0=1_000_000_000)
    different_decimals = make_cohort(*([FLAT] * 5), decimals=4)
    assert evaluate(spec, normal).filled == 1  # 12.5 / 100 = exactly 1,250 bp.
    fee_spec = make_spec(
        notional_lamports=18_750_000_000, execution=Execution(5_000, 1_250, Impact("cpmm_pool_open_k"))
    )
    assert evaluate(fee_spec, normal).filled == 1  # Slippage uses the same net input of 12.5 SOL.
    for cohort in (smaller, different_decimals):
        result = evaluate(spec, cohort)
        assert (result.decisions, result.slippage_rejected, result.filled) == (1, 1, 0)


def test_cpmm_trade_costs_and_prices() -> None:
    cohort = make_cohort(FLAT, FLAT, FLAT, (4.0, 4.0, 5.0), FLAT)
    spec = make_spec(execution=Execution(1_000, 1_000, Impact("cpmm_pool_open_k"), priority_fee_lamports=1_000_000))
    [trade] = evaluate(spec, cohort).trades
    curve_input = 1.0 / 1.1
    tokens = 100.0 * curve_input / (100.0 + curve_input)
    gross = 200.0 * tokens / (50.0 + tokens)
    assert trade.pool_id == "pool-a"
    assert trade.entry_open == 1.0
    assert trade.entry_price == (100.0 + curve_input) / 100.0
    assert trade.tokens == tokens
    assert trade.exit_open == 4.0
    assert trade.exit_price == gross / tokens
    assert trade.entry_fee_sol == 1.0 - curve_input
    assert trade.exit_fee_sol == gross * 0.1
    assert trade.entry_priority_fee_sol == trade.exit_priority_fee_sol == 0.001
    assert trade.net_pnl_sol == gross * 0.9 - 1.0 - 0.00201


@pytest.mark.parametrize("priority_lamports", [0, 1_000_000])
def test_zero_size_costs_only_network_fees(priority_lamports: int) -> None:
    spec = make_spec(
        execution=Execution(125, 2_000, Impact("cpmm_pool_open_k"), priority_fee_lamports=priority_lamports)
    )
    cohort = make_cohort(*([FLAT] * 5))
    # The DSL requires positive notionals. Exercise the same settlement path directly.
    trade = _execute_entry(spec, cohort, 0, 0, 0.0)
    assert not isinstance(trade, str)
    expected = -2.0 * ((5_000 + priority_lamports) / 1e9)
    assert trade.net_pnl_sol == expected
    assert copysign(1.0, trade.net_pnl_sol) == -1.0
    assert trade.tokens == trade.entry_fee_sol == trade.exit_fee_sol == 0.0
    assert trade.exit_open == trade.exit_price == 1.0


def test_first_signal_is_final_even_when_slippage_rejects_it() -> None:
    cohort = make_cohort(FLAT, (0.25, 0.25, 5.0), *([FLAT] * 5))
    spec = make_spec(execution=Execution(0, 150, Impact("cpmm_pool_open_k")))
    result = evaluate(spec, cohort)
    assert result == ReferenceResult(
        trades=(),
        decisions=1,
        filled=0,
        unfilled=0,
        slippage_rejected=1,
        written_off=0,
        censored=0,
        attempts=(Attempt("pool-a", 0, 3, "slippage_rejected"),),
    )
    [trade] = evaluate(make_spec(Condition("age", "gte", 1), execution=spec.exec), cohort).trades
    assert trade.decision_bar == 1


def test_max_age_is_inclusive_and_all_conditions_must_match() -> None:
    cohort = make_cohort(FLAT, FLAT, (1.0, 1.0, 10.0), (1.0, 1.0, 15.0), *([FLAT] * 5))
    [trade] = evaluate(make_spec(Condition("age", "gte", 2), Condition("vol", "gte", 10, n=1), age=2), cohort).trades
    assert trade.decision_bar == 2
    assert evaluate(make_spec(Condition("vol", "gte", 15, n=1), age=2), cohort).decisions == 0


def test_latency_applies_to_both_legs() -> None:
    spec = make_spec(execution=Execution(0, 2_000, Impact("cpmm_pool_open_k"), latency_bars=2))
    [trade] = evaluate(spec, make_cohort(FLAT, FLAT, None, FLAT, FLAT, FLAT, None, FLAT)).trades
    assert (trade.decision_bar, trade.entry_fill_bar, trade.exit_decision_bar, trade.exit_fill_bar) == (0, 3, 4, 7)


@pytest.mark.parametrize(
    ("condition", "decision"),
    [
        (Condition("ret", "gte", 5_000, n=2), 2),
        (Condition("vol", "gte", 15, n=2), 1),
        (Condition("vol", "lte", 15, n=2), 1),
        (Condition("vol_ratio", "gte", 15_000, n=1, m=2), 2),
        (Condition("vol_ratio", "lte", 7_000, n=2, m=1), 2),
        (Condition("dd", "lte", -2_500, n=3), 2),
        (Condition("since_launch", "gte", 2_500), 0),
    ],
)
def test_feature_windows_terms_and_inclusive_comparisons(condition: Condition, decision: int) -> None:
    cohort = make_cohort((4.0, 5.0, 10.0, 10.0), (5.0, 5.0, 5.0), (7.5, 7.5, 15.0), *([FLAT] * 5))
    [trade] = evaluate(make_spec(condition), cohort).trades
    assert trade.decision_bar == decision


def test_zero_denominator_is_undefined_but_zero_numerator_can_match() -> None:
    spec = make_spec(Condition("vol_ratio", "lte", 0, n=1, m=2))
    cohort = make_cohort((1.0, 1.0, 0.0), None, FLAT, None, FLAT, FLAT, FLAT)
    [trade] = evaluate(spec, cohort).trades
    assert trade.decision_bar == 3


def test_float64_inclusive_threshold_has_no_epsilon() -> None:
    spec = make_spec(Condition("ret", "gte", 1_000, n=1))
    cohort = make_cohort(FLAT, (1.0, 1.1, 5.0), *([FLAT] * 4))
    assert evaluate(spec, cohort).decisions == 1
    just_below = make_cohort(FLAT, (1.0, float(np.nextafter(1.1, 1.0)), 5.0), *([FLAT] * 4))
    assert evaluate(spec, just_below).decisions == 0


def test_result_is_frozen_and_rejects_inconsistent_counts_or_bars() -> None:
    result = evaluate(make_spec(), make_cohort(*([FLAT] * 5)))
    [trade] = result.trades
    with pytest.raises(FrozenInstanceError):
        setattr(result, "decisions", 0)  # noqa: B010
    with pytest.raises(FrozenInstanceError):
        setattr(trade, "entry_fill_bar", 0)  # noqa: B010
    with pytest.raises(ValueError, match="decisions"):
        replace(result, decisions=0)
    with pytest.raises(ValueError, match="bar"):
        replace(trade, exit_fill_bar=trade.exit_decision_bar)


bar_values = st.one_of(st.none(), st.tuples(st.floats(0.1, 5), st.floats(0.1, 5), st.floats(0, 50)))


@given(
    prefix=st.lists(bar_values, min_size=1, max_size=6),
    first_suffix=st.lists(bar_values, min_size=5, max_size=5),
    second_suffix=st.lists(bar_values, min_size=5, max_size=5),
    feature=st.sampled_from(FEATURES),
    latency=st.integers(1, 3),
)
def test_future_bars_cannot_change_past_decisions_and_fills_respect_latency(
    prefix: list[Bar], first_suffix: list[Bar], second_suffix: list[Bar], feature: Feature, latency: int
) -> None:
    t = len(prefix)
    n = 2 if feature in ("ret", "vol", "vol_ratio", "dd") else None
    condition = Condition(feature, "gte", 1 if feature == "age" else 0, n=n, m=3 if feature == "vol_ratio" else None)
    spec = make_spec(condition, age=t + 5, execution=Execution(0, 2_000, Impact("cpmm_pool_open_k"), latency))
    first = make_cohort(FLAT, *prefix, *first_suffix)
    second = make_cohort(FLAT, *prefix, *second_suffix)
    early = []
    for cohort in (first, second):
        decision = _entry_decision(spec, cohort, 0)
        early.append(decision if decision is not None and decision <= t else None)
        for trade in evaluate(spec, cohort).trades:
            assert trade.decision_bar == decision
            assert trade.entry_fill_bar >= trade.decision_bar + latency
            if trade.exit_fill_bar is not None:
                assert trade.exit_decision_bar is not None
                assert trade.exit_fill_bar >= trade.exit_decision_bar + latency
    assert early[0] == early[1]


def test_volume_sums_left_to_right_in_binary64() -> None:
    spec = make_spec(Condition("vol", "gte", 2**52 + 1, n=3))
    cohort = make_cohort((1.0, 1.0, float(2**52)), (1.0, 1.0, 0.5), (1.0, 1.0, 0.5), *([FLAT] * 5))
    assert evaluate(spec, cohort).decisions == 0


def test_nonfinite_feature_is_undefined_and_unrepresentable_reserves_raise() -> None:
    spec = make_spec(Condition("since_launch", "gte", 0), age=1)
    cohort = make_cohort((1e-300, 1e300, 5.0), (1e300, 1e300, 5.0), FLAT, FLAT)
    assert evaluate(spec, cohort).decisions == 0
    cohort = make_cohort(FLAT, (1e308, 1e308, 5.0), FLAT, FLAT)
    with pytest.raises(ValueError, match="CPMM reserves"):
        evaluate(make_spec(), cohort)


def test_no_entry_means_no_trades_for_statistic_or_placebo() -> None:
    cohort = make_cohort(*([FLAT] * 4))
    spec = make_spec(Condition("vol", "gte", 6, n=1))
    result = evaluate(spec, cohort)
    assert result == ReferenceResult((), 0, 0, 0, 0, 0, 0)
    assert result.mean_pnl_sol is None
    assert _placebo_trials(spec, cohort, result) == _PlaceboSample((), 0, 0)


def test_placebo_forced_entry_uses_same_execution_and_keeps_writeoffs() -> None:
    # Force age 1 by making it the first eligible age, bypassing the original signal at age 0.
    natural = make_spec()
    forced = make_spec(Condition("age", "gte", 1))
    cohort = make_cohort(FLAT, FLAT, (1.0, 0.1, 5.0), None, None, alive=False)
    (strategy_trade,) = evaluate(natural, cohort).trades
    (forced_trade,) = evaluate(forced, cohort).trades
    assert int(cohort.g0[0]) + forced_trade.decision_bar == 4
    assert strategy_trade.decision_bar == 0
    assert forced_trade.entry_fill_bar == 2
    assert forced_trade.outcome == "written_off"
    assert forced_trade.net_pnl_sol == -1.0 - 0.000005

    assert evaluate(forced, make_cohort(FLAT, FLAT, None, None, None)).unfilled == 1
    assert evaluate(forced, make_cohort(FLAT, FLAT, FLAT, FLAT)).censored == 1
    slippage_cohort = make_cohort(FLAT, FLAT, (0.001, 0.001, 5.0), FLAT, FLAT)
    assert evaluate(forced, slippage_cohort).slippage_rejected == 1


def test_h3_pumpswap_buy_fee_crosses_the_slippage_limit() -> None:
    spec = make_spec(notional_lamports=1_012_600_000, execution=Execution(125, 100, Impact("cpmm_pool_open_k")))
    cohort = make_cohort(FLAT, FLAT, FLAT, FLAT)
    result = evaluate(spec, cohort)
    assert (result.slippage_rejected, result.filled) == (1, 0)

    # S4 rounds individual on-chain fees. Its curve input is within two lamports of the model.
    s4 = replace(spec, size=Size(1_250_000_000), exec=replace(spec.exec, max_entry_slippage_bp=200))
    (trade,) = evaluate(s4, cohort).trades
    assert (1.25 - trade.entry_fee_sol) * 1e9 == pytest.approx(1_234_567_900, rel=0, abs=2)


def test_h4_base_fee_flips_a_5000_lamport_gain_to_a_loss() -> None:
    spot = 1.0201051258757174
    cohort = make_cohort(FLAT, FLAT, FLAT, (spot, spot, 5.0))
    (trade,) = evaluate(make_spec(), cohort).trades
    assert trade.net_pnl_sol * 1e9 == pytest.approx(-5_000.0, rel=0, abs=1e-6)
    assert trade.entry_base_fee_sol == trade.exit_base_fee_sol == 0.000005
    assert trade.entry_priority_fee_sol == trade.exit_priority_fee_sol == 0.0


def test_h5_five_flat_bars_at_report_cutoff_cannot_be_capped_at_four() -> None:
    report_at = 3_014
    cohort = make_cohort(FLAT, FLAT, FLAT, FLAT, FLAT)
    spec = make_spec(Condition("age", "gte", 1))
    # The five bars open at 1,500 through 2,700 and the fifth closes at 3,000.
    (trade,) = evaluate(spec, cohort).trades
    assert (trade.decision_bar, trade.entry_fill_bar, trade.exit_fill_bar) == (1, 2, 4)
    assert cohort.t_end_unix == report_at // 300 * 300

    # A capping builder can hide the fifth bar as a valid missing/padding cell.
    trailing_missing = make_cohort(FLAT, FLAT, FLAT, FLAT, None)
    with pytest.raises(ValueError, match="cutoff"):
        replace(
            trailing_missing,
            n_bars=np.array([4], dtype=np.int64),
            provenance=replace(trailing_missing.provenance, fingerprint=""),
        )


def _join_pools(rows: list[tuple[str, int, Cohort]]) -> Cohort:
    # The input rows have a common padded width with no trades beyond the shared cutoff.
    pool_ids, launches, cohorts = zip(*rows, strict=True)
    width = cohorts[0].open.shape[1]
    arrays = {field: np.concatenate([getattr(row, field) for row in cohorts]) for field in COHORT_ARRAY_FIELDS}
    arrays["g0"] = np.array(launches, dtype=np.int64)
    arrays["n_bars"] = width - arrays["g0"]
    return Cohort(
        t0_unix=0,
        n_global=width,
        pool_ids=pool_ids,
        provenance=replace(cohorts[0].provenance, fingerprint=""),
        **arrays,
    )


def test_r2_h4_candle_average_is_the_proxy_even_when_marginal_slippage_would_reject() -> None:
    # Selling 25 tokens into (100 SOL, 100 tokens) yields 20 SOL, then reserves (80, 125).
    candle_price = 20.0 / 25.0
    marginal_price = 80.0 / 125.0
    spec = make_spec(execution=Execution(0, 120, Impact("cpmm_pool_open_k")))
    proxy = make_cohort((1.0, candle_price, 5.0), *((candle_price, candle_price, 5.0),) * 3)
    marginal = make_cohort((1.0, marginal_price, 5.0), *((marginal_price, marginal_price, 5.0),) * 3)
    (trade,) = evaluate(spec, proxy).trades
    assert trade.entry_open == 0.8
    assert 10_000 * (trade.entry_price / trade.entry_open - 1) == pytest.approx(111.803398875)
    assert 10_000 / 80 == 125
    assert evaluate(spec, marginal).slippage_rejected == 1


def _audit_spec(*conditions: Condition, age: int = 4) -> StrategySpec:
    return make_spec(
        *conditions, age=age, exit_rule=Exit(10_000, 5_000, 1), execution=Execution(0, 150, Impact("cpmm_pool_open_k"))
    )


def _causal_bars(closes: tuple[float, ...], signal_age: int | None = None) -> tuple[Bar, ...]:
    return tuple(
        (closes[max(age - 1, 0)], close, 10.0 if age == signal_age else 5.0) for age, close in enumerate(closes)
    )


def _ranked_groups(spec: StrategySpec, cohort: Cohort, bucket: int, age: int) -> dict[str, tuple[str, ...]]:
    assert 0 <= age <= spec.universe.max_age_bars
    horizon = age + 2 * spec.exec.latency_bars + spec.exit.max_hold_bars
    ranked = []
    for row, pool in enumerate(cohort.pool_ids):
        if int(cohort.g0[row]) // PLACEBO_LAUNCH_BUCKET_BARS != bucket or horizon >= int(cohort.n_bars[row]):
            continue
        volume = 0.0
        for i in range(max(0, age - 11), age + 1):
            volume += float(cohort.volume_usd[row, i])
        ranked.append((volume, pool))
    pools = [pool for _, pool in sorted(ranked)]
    # The smallest tercile from floor(3r/M) has floor(M/3) members.
    if len(pools) // 3 < 10:
        group = tuple(sorted(pools))
        return dict.fromkeys(pools, group)
    terciles: list[list[str]] = [[], [], []]
    for rank, pool in enumerate(pools):
        terciles[3 * rank // len(pools)].append(pool)
    groups = {}
    for members in terciles:
        groups.update(dict.fromkeys(members, tuple(sorted(members))))
    return groups


def _stratum(attempt: Attempt) -> tuple[int, int]:
    return (attempt.global_decision_bar - attempt.decision_bar) // PLACEBO_LAUNCH_BUCKET_BARS, attempt.decision_bar


def _ranking_group(spec: StrategySpec, cohort: Cohort, attempt: Attempt) -> tuple[str, ...]:
    return _ranked_groups(spec, cohort, *_stratum(attempt))[attempt.pool_id]


def _draw_assignment(groups: Iterable[tuple[str, ...]], rng: PCG64) -> tuple[tuple[str, ...], int]:
    used: set[str] = set()
    drawn = []
    collisions = 0
    for group in groups:
        remaining = [pool for pool in group if pool not in used]
        if not remaining:
            collisions += 1
        candidates = remaining or group
        chosen = candidates[(int(rng.random_raw()) * len(candidates)) >> 64]
        used.add(chosen)
        drawn.append(chosen)
    return tuple(drawn), collisions


@dataclass(frozen=True)
class _PlaceboSample:
    means: tuple[float, ...]
    collisions: int
    n_attempts: int

    @property
    def collision_rate(self) -> float | None:
        draws = len(self.means) * self.n_attempts
        return self.collisions / draws if draws else None

    @property
    def status(self) -> str | None:
        if 100 * self.collisions > len(self.means) * self.n_attempts * PLACEBO_COLLISION_LIMIT_PERCENT:
            return PLACEBO_COLLISION_STATUS
        return None


def _placebo_trials(
    spec: StrategySpec, cohort: Cohort, result: ReferenceResult, *, replicates: int = PLACEBO_B
) -> _PlaceboSample:
    """Test-only oracle for S16 to S19, with cached strata and forced PnLs."""
    if not result.attempts:
        return _PlaceboSample((), 0, 0)
    rows = {pool: row for row, pool in enumerate(cohort.pool_ids)}
    strata = {}
    scores = {}
    groups, pnls = [], []
    for attempt in result.attempts:
        bucket, age = _stratum(attempt)
        if (bucket, age) not in strata:
            strata[bucket, age] = _ranked_groups(spec, cohort, bucket, age)
        group = strata[bucket, age][attempt.pool_id]
        if (age, group) not in scores:
            values = {}
            for pool in group:
                settlement = _execute_entry(spec, cohort, rows[pool], age, spec.size.notional_lamports / 1e9)
                assert settlement != "censored"
                values[pool] = settlement.net_pnl_sol if isinstance(settlement, Trade) else 0.0
            scores[age, group] = values
        groups.append(group)
        pnls.append(scores[age, group])
    rng = PCG64(PLACEBO_SEED)
    means = []
    collisions = 0
    for _ in range(replicates):
        drawn, count = _draw_assignment(groups, rng)
        collisions += count
        means.append(fsum(values[pool] for values, pool in zip(pnls, drawn, strict=True)) / len(groups))
    return _PlaceboSample(tuple(means), collisions, len(groups))


def _tail(observed: float, trials: _PlaceboSample) -> float:
    return (1 + sum(value >= observed for value in trials.means)) / (len(trials.means) + 1)


def test_h1_ranking_peers_are_stable_when_only_p00_stops_filling() -> None:
    spec = _audit_spec(Condition("vol", "gte", 21, n=1), Condition("vol", "lte", 21, n=1), age=1)

    def run(unfilled_pool: int | None = None) -> tuple[Trade, tuple[str, ...], float]:
        rows = []
        for i in range(30):
            exit_open = 0.5 if i < 20 else 1.0 if i == 20 else 2.0
            tail = (
                (None, None, None) if i == unfilled_pool else (FLAT, (1.0, exit_open, 5.0), (exit_open, exit_open, 5.0))
            )
            rows.append((f"p{i:02}", 0, make_cohort((1.0, 1.0, float(i + 1)), *tail)))
        cohort = _join_pools(rows)
        result = evaluate(spec, cohort)
        (trade,) = result.trades
        (attempt,) = result.attempts
        assert (_execute_entry(spec, cohort, 0, 0, 1.0) == "unfilled") is (unfilled_pool == 0)
        return (
            trade,
            _ranking_group(spec, cohort, attempt),
            _tail(trade.net_pnl_sol, _placebo_trials(spec, cohort, result)),
        )

    baseline = run()
    assert run(0) == baseline
    assert baseline[0].pool_id == "p20"
    assert baseline[1] == tuple(f"p{i:02}" for i in range(20, 30))
    assert baseline[2] == 1.0
    assert run(29)[1] == baseline[1]  # Failed executions stay in the group.


def _ab_assignment(
    spec: StrategySpec, orientation: tuple[str, ...], *, early_a_rejects: bool
) -> tuple[Cohort, ReferenceResult]:
    rows = []
    for window, first in enumerate(orientation):
        for pool in ("A", "B"):
            if pool == "A":
                first_price, early_exit, late_exit = (0.25, 1.0, 0.5) if early_a_rejects else (1.0, 2.0, 0.5)
            else:
                first_price, early_exit, late_exit = (1.0, 1.0, 2.0) if early_a_rejects else (1.0, 0.5, 2.0)
            closes = (first_price, 1.0, early_exit, early_exit, 1.0, 1.0, late_exit, late_exit)
            q0, b0 = (50_000_000_000, 20_000) if early_a_rejects and pool == "A" else (100_000_000_000, 10_000)
            bars = _causal_bars(closes, 0 if pool == first else 4)
            row = make_cohort(*bars, *([None] * (8 * (len(orientation) - 1))), q0=q0, b0=b0)
            rows.append((f"{window}{pool}", 8 * window, row))
    cohort = _join_pools(rows)
    return cohort, evaluate(spec, cohort)


def test_h2_three_fair_ab_windows_change_from_pairwise_to_age_level_assignment() -> None:
    spec = _audit_spec(Condition("vol", "gte", 10, n=1))
    means = []
    for orientation in product(("A", "B"), repeat=3):
        _, result = _ab_assignment(spec, orientation, early_a_rejects=False)
        assert (result.decisions, result.filled) == (6, 6)
        assert result.mean_pnl_sol is not None
        means.append(result.mean_pnl_sol)
    cohort, best = _ab_assignment(spec, ("A",) * 3, early_a_rejects=False)
    assert best.mean_pnl_sol == max(means)
    assert means.count(max(means)) / len(means) == 0.125
    trials = _placebo_trials(spec, cohort, best)
    # Age matching permits exchange across windows, unlike the independent fair coin in each pair.
    assert min(_tail(mean, trials) for mean in means) == pytest.approx(1 / comb(6, 3), abs=0.005)


@pytest.mark.parametrize("age", [0, 6])
def test_r2_h1_identical_ten_pool_portfolios_always_tie(age: int) -> None:
    spec = _audit_spec(Condition("age", "gte", age), age=max(1, age))
    rows = []
    for i in range(10):
        close = 1.0 if i < 7 else 0.9
        rows.append((f"p{i:02}", 0, make_cohort(*_causal_bars((1.0,) * age + (1.0, 1.0, close, close)))))
    cohort = _join_pools(rows)
    result = evaluate(spec, cohort)
    assert result.filled == 10
    assert result.mean_pnl_sol is not None
    assert all(_ranking_group(spec, cohort, attempt) == cohort.pool_ids for attempt in result.attempts)
    trials = _placebo_trials(spec, cohort, result)
    assert set(trials.means) == {result.mean_pnl_sol}
    assert _tail(result.mean_pnl_sol, trials) == 1.0


def test_r2_h2_five_staggered_pairs_keep_same_age_portfolio() -> None:
    spec = _audit_spec(Condition("age", "gte", 4))
    rows = []
    for pair in range(5):
        for pool, offset, exit_price in (("A", 4, 1.0), ("B", 0, 2.0)):
            closes = (1.0,) * 6 + (exit_price, exit_price)
            row = make_cohort(*_causal_bars(closes), *([None] * 52))
            rows.append((f"{pair}{pool}", 12 * pair + offset, row))
    cohort = _join_pools(rows)
    result = evaluate(spec, cohort)
    assert result.filled == 10
    assert result.mean_pnl_sol is not None
    groups = tuple(_ranking_group(spec, cohort, attempt) for attempt in result.attempts)
    assert groups == (cohort.pool_ids,) * 10
    trials = _placebo_trials(spec, cohort, result)
    assert set(trials.means) == {result.mean_pnl_sol}
    assert _tail(result.mean_pnl_sol, trials) == 1.0


def test_r2_h3_rejected_early_attempt_still_claims_pool_and_gives_seven_of_64_tail() -> None:
    spec = _audit_spec(Condition("vol", "gte", 10, n=1))
    cohort, observed = _ab_assignment(spec, ("B", "A", "A", "A", "A", "A"), early_a_rejects=True)
    assert (len(observed.attempts), observed.filled, observed.slippage_rejected) == (12, 7, 5)
    assert observed.mean_pnl_sol is not None
    assert observed.mean_pnl_sol == fsum(trade.net_pnl_sol for trade in observed.trades) / 12
    assert sum(attempt.net_pnl_sol == 0.0 for attempt in observed.attempts) == 5
    means = []
    for orientation in product(("A", "B"), repeat=6):
        _, result = _ab_assignment(spec, orientation, early_a_rejects=True)
        assert len(result.attempts) == 12
        assert result.mean_pnl_sol is not None
        means.append(result.mean_pnl_sol)
    assert sum(value >= observed.mean_pnl_sol for value in means) == 7
    assert sum(sum(other >= value for other in means) / 64 <= 0.05 for value in means) == 1
    trials = _placebo_trials(spec, cohort, observed)
    # Five early As or all six early As meet the observed score under the age-matched null.
    assert _tail(observed.mean_pnl_sol, trials) == pytest.approx((comb(6, 5) ** 2 + 1) / comb(12, 6), abs=0.005)


def test_placebo_draw_is_prefix_only_and_consumes_one_word_even_on_collision() -> None:
    streams = PCG64(PLACEBO_SEED), PCG64(PLACEBO_SEED)
    full, collisions = _draw_assignment((("A", "B"), ("B",)), streams[0])
    distinct, other_collisions = _draw_assignment((("A", "B"), ("A",)), streams[1])
    assert full == ("B", "B")
    assert distinct == ("B", "A")
    assert (collisions, other_collisions) == (1, 0)
    assert int(streams[0].random_raw()) == int(streams[1].random_raw()) == 8176051821686983674


def test_collision_diagnostics_flag_only_above_one_percent_and_keep_p_value() -> None:
    at_limit = _PlaceboSample((1.0,) * 100, 1, 1)
    above = replace(at_limit, collisions=2)
    assert (at_limit.collisions, at_limit.collision_rate, at_limit.status) == (1, 0.01, None)
    assert (above.collisions, above.collision_rate, above.status) == (2, 0.02, "unreliable: strata too small")
    assert _tail(1.0, above) == _tail(1.0, at_limit) == 1.0


def _blind_attempts(spec: StrategySpec, cohort: Cohort, signals: dict[int, int]) -> ReferenceResult:
    """Settle externally randomized first signals without modifying the matching candles."""
    attempts, trades = [], []
    censored = 0
    for row, age in sorted(signals.items()):
        settlement = _execute_entry(spec, cohort, row, age, spec.size.notional_lamports / 1e9)
        if settlement == "censored":
            censored += 1
            continue
        attempts.append(Attempt(cohort.pool_ids[row], age, int(cohort.g0[row]) + age, settlement))
        if isinstance(settlement, Trade):
            trades.append(settlement)
    return ReferenceResult(
        trades=tuple(trades),
        decisions=len(signals),
        filled=len(trades),
        unfilled=sum(attempt.settlement == "unfilled" for attempt in attempts),
        slippage_rejected=sum(attempt.settlement == "slippage_rejected" for attempt in attempts),
        written_off=sum(trade.outcome == "written_off" for trade in trades),
        censored=censored,
        attempts=tuple(sorted(attempts, key=lambda a: (a.global_decision_bar, a.pool_id))),
    )


def test_r3_h1_age_wide_fallback_for_28_pools_has_exact_size_below_nominal() -> None:
    spec = _audit_spec(Condition("age", "lte", 0))
    rows = []
    for i in range(28):
        exit_price = 0.5 if i < 10 else 1.0
        row = make_cohort((1.0, 1.0, float(i + 1)), *_causal_bars((1.0, 1.0, exit_price, exit_price))[1:])
        rows.append((f"p{i:02}", 0, row))
    cohort = _join_pools(rows)
    # Seven of the lower-return ten, and 13 of the higher-return 18.
    observed = _blind_attempts(spec, cohort, dict.fromkeys((*range(7), *range(10, 23)), 0))
    assert observed.mean_pnl_sol is not None
    assert all(_ranking_group(spec, cohort, attempt) == cohort.pool_ids for attempt in observed.attempts)
    total = comb(28, 20)
    cumulative = rejected = 0
    tail_at_seven = Fraction(0)
    for lower in range(2, 11):
        selections = comb(10, lower) * comb(18, 20 - lower)
        cumulative += selections
        if lower == 7:
            tail_at_seven = Fraction(cumulative, total)
        if 20 * cumulative <= total:
            rejected += selections
    assert cumulative == total == 3_108_105
    assert tail_at_seven == Fraction(2_333, 3_795)
    assert rejected / total == pytest.approx(0.011046924090402352)
    assert rejected / total <= 0.05
    assert _tail(observed.mean_pnl_sol, _placebo_trials(spec, cohort, observed)) == pytest.approx(
        float(tail_at_seven), abs=0.015
    )
    print(f"R3-H1 exact tail {float(tail_at_seven):.9f}, rejection rate {rejected}/{total} ({rejected / total:.9%})")


def test_r3_h2_staggered_launches_outside_the_exchangeability_assumption() -> None:
    spec = _audit_spec(Condition("age", "gte", 0), age=1)
    rows, signals = [], {}
    for tercile in range(3):
        for i in range(20):
            young = i >= 10
            closes = (1.0, 1.0, 1.25 if young else 1.0, 1.0, 1.0)
            bars = tuple((closes[max(age - 1, 0)], close, 10.0**tercile) for age, close in enumerate(closes))
            # Six young and four old signal early, then the remaining four young signal late.
            if young or i < 4:
                signals[len(rows)] = 0 if 10 <= i < 16 else 1
            rows.append((f"p{len(rows):02}", int(young), make_cohort(*bars, None)))
    cohort = _join_pools(rows)
    observed = _blind_attempts(spec, cohort, signals)
    assert (len(observed.attempts), observed.filled) == (42, 42)
    assert observed.mean_pnl_sol is not None
    for attempt in observed.attempts:
        offset = 20 * (int(attempt.pool_id[1:]) // 20)
        assert _ranking_group(spec, cohort, attempt) == cohort.pool_ids[offset : offset + 20]
    trials = _placebo_trials(spec, cohort, observed)
    assert _tail(observed.mean_pnl_sol, trials) == 1 / (PLACEBO_B + 1)

    # Given y young early signals, all y of the age-zero slots must draw from young pools for a tie.
    exact_tails = [Fraction(comb(10, y), comb(20, y)) for y in range(11)]
    weights = [comb(10, y) ** 2 for y in range(11)]
    total = comb(20, 10) ** 3
    reject = sum(
        weights[i] * weights[j] * weights[k]
        for i, j, k in product(range(11), repeat=3)
        if 20 * exact_tails[i] * exact_tails[j] * exact_tails[k] <= 1
    )
    reject_rate = Fraction(reject, total)
    assert exact_tails[6] ** 3 == Fraction(343, 2_156_689_088)
    assert reject_rate == Fraction(6_306_605_243_966_765, 6_306_605_327_953_216)
    assert reject_rate > Fraction(1, 20)
    print(f"R3-H2 exact tail {float(exact_tails[6] ** 3):.9g}, rejection rate {float(reject_rate):.9%}")


@pytest.mark.parametrize(
    "strategies", [pytest.param(240, id="ci"), pytest.param(1_000, marks=pytest.mark.slow, id="large")]
)
def test_blind_first_signal_calibration_on_synthetic_rug_cohorts(strategies: int) -> None:
    replicates = 499
    alpha, signal_probability = 0.05, 0.02
    n_global = 3 * PLACEBO_LAUNCH_BUCKET_BARS
    # Five-minute grid with 16 launches/hour in expectation over 18 hours and early rug hazard.
    params = SyntheticParams(
        n_pools=288,
        n_global=n_global,
        min_pool_bars=1,
        max_pool_bars=1,
        rug_probability=0.7,
        rug_timing_draws=12,
    )
    spec = _audit_spec(Condition("age", "gte", 0), age=12)
    rng = Generator(PCG64(1489))
    rejected = collisions = draws_in_replicates = flagged = 0
    for seed in range(strategies):
        cohort, _ = generate_cohort(params, seed)
        assert len({int(start) // PLACEBO_LAUNCH_BUCKET_BARS for start in cohort.g0}) == 3
        first_signals = {}
        draw_count = spec.universe.max_age_bars + 1
        draws = rng.random((params.n_pools, draw_count))
        for row in range(params.n_pools):
            for age in range(min(draw_count, int(cohort.n_bars[row]))):
                if draws[row, age] < signal_probability:
                    first_signals[row] = age
                    break
        result = _blind_attempts(spec, cohort, first_signals)
        assert result.mean_pnl_sol is not None
        trials = _placebo_trials(spec, cohort, result, replicates=replicates)
        rejected += _tail(result.mean_pnl_sol, trials) <= alpha
        collisions += trials.collisions
        draws_in_replicates += trials.n_attempts * replicates
        flagged += trials.status is not None
    rate = rejected / strategies
    empirical_se = sqrt(rate * (1 - rate) / strategies)
    null_se = sqrt(alpha * (1 - alpha) / strategies)
    print(
        f"Synthetic blind first signals: {rejected}/{strategies} ({rate:.6%}), SE={empirical_se:.6%}, "
        f"null SE={null_se:.6%}, threshold={alpha + 2 * null_se:.6%}, B={replicates}; "
        f"collisions={collisions}/{draws_in_replicates} ({collisions / draws_in_replicates:.6%}), flagged={flagged}"
    )
    assert rate <= alpha + 2 * null_se


def test_statistic_cancellation_rounds_the_exact_binary64_sum() -> None:
    (template,) = evaluate(make_spec(), make_cohort(FLAT, FLAT, FLAT, FLAT)).trades
    pnls = (1.0, 2**-53, -1.0)
    trades = tuple(replace(template, pool_id=f"p{i}", net_pnl_sol=pnl) for i, pnl in enumerate(pnls))
    attempts = tuple(Attempt(trade.pool_id, 0, 0, trade) for trade in trades)
    result = ReferenceResult(trades, 3, 3, 0, 0, 0, 0, attempts)
    assert result.mean_pnl_sol == 2**-53 / 3


def test_launch_bucket_boundary_and_singleton_fallback_respect_censoring() -> None:
    width = 76
    rows = [
        (pool, launch, make_cohort(*([FLAT] * bars), *([None] * (width - bars))))
        for pool, launch, bars in (("left-a", 70, 4), ("left-b", 71, 4), ("right", 72, 4), ("censored", 73, 3))
    ]
    cohort = _join_pools(rows)
    spec = _audit_spec(Condition("age", "lte", 0))
    result = evaluate(spec, cohort)
    assert result.censored == 1
    assert [_ranking_group(spec, cohort, attempt) for attempt in result.attempts] == [
        ("left-a", "left-b"),
        ("left-a", "left-b"),
        ("right",),
    ]
    assert set(_placebo_trials(spec, cohort, result, replicates=499).means) == {result.mean_pnl_sol}


def test_fallback_is_recomputed_when_one_stratum_age_loses_a_pool_to_censoring() -> None:
    width = 77
    rows = []
    for i in range(30):
        start = 73 if i == 29 else 72
        bars = ((1.0, 1.0, float(i + 1)),) * (width - start)
        rows.append((f"p{i:02}", start, make_cohort(*bars, *([None] * start))))
    cohort = _join_pools(rows)
    spec = _audit_spec(Condition("age", "gte", 0))
    age_zero = _ranked_groups(spec, cohort, 1, 0)
    age_one = _ranked_groups(spec, cohort, 1, 1)
    assert age_zero["p00"] == cohort.pool_ids[:10]
    assert age_zero["p29"] == cohort.pool_ids[20:]
    assert age_one == dict.fromkeys(cohort.pool_ids[:-1], cohort.pool_ids[:-1])


def _r4_fixed_schedule_cohort(heads: np.ndarray) -> Cohort:
    n_buckets, per_bucket = heads.shape
    group_size = per_bucket // 3
    within_bucket = np.tile(np.arange(per_bucket), n_buckets)
    g0 = np.repeat(np.arange(n_buckets), per_bucket) * PLACEBO_LAUNCH_BUCKET_BARS + within_bucket // 2
    width = int(g0[-1]) + 28
    n_bars = width - g0
    tradeable = np.arange(width) < n_bars[:, None]
    close = np.ones(tradeable.shape, dtype=np.float64)
    close[:, 2] += 0.2 * heads.reshape(-1)
    opening = close.copy()
    opening[:, 1:] = close[:, :-1]
    high = np.maximum(opening, close)
    high[within_bucket == 0, 0] = 3.0
    high[within_bucket < 2 * group_size, 24] = 3.0
    volume = tradeable.astype(np.float64)
    volume[:, 0] = 1.0 + within_bucket // group_size
    volume[:, 24] = np.where(
        within_bucket < group_size,
        np.where(heads.reshape(-1), 100.0, 1.0),
        np.where(within_bucket < 2 * group_size, 50.0, 25.0),
    )
    return Cohort(
        t0_unix=0,
        n_global=width,
        pool_ids=tuple(f"p{row:03}" for row in range(heads.size)),
        g0=g0,
        n_bars=n_bars,
        open=opening,
        high=high,
        low=np.minimum(opening, close),
        close=close,
        volume_usd=volume,
        tradeable=tradeable,
        alive_now=np.ones(heads.size, dtype=np.bool_),
        open_q0_lamports=np.full(heads.size, 100_000_000_000, dtype=np.int64),
        open_b0_raw=np.full(heads.size, 100, dtype=np.int64),
        base_decimals=np.zeros(heads.size, dtype=np.int64),
        mayhem=np.zeros(heads.size, dtype=np.bool_),
        provenance=Provenance(True, "fixture", None, {}, "fixture"),
    )


def _r4_early_payoffs(spec: StrategySpec) -> tuple[float, float]:
    payoffs = []
    for close in (1.0, 1.2):
        cohort = make_cohort(*_causal_bars((1.0, 1.0, close, 1.0)))
        result = _execute_entry(spec, cohort, 0, 0, 1.0)
        assert isinstance(result, Trade)
        payoffs.append(result.net_pnl_sol)
    return payoffs[0], payoffs[1]


def _r4_colliding_early_draws(
    groups: dict[str, tuple[str, ...]], late_slots: tuple[Attempt, ...], early_group: tuple[str, ...]
) -> tuple[bool, ...]:
    # Late terciles are disjoint. Only the early draw can reduce a full
    # late group's capacity and force one collision in this bucket.
    late_counts = Counter(groups[slot.pool_id] for slot in late_slots)
    assert all(count <= len(group) for group, count in late_counts.items())
    return tuple(late_counts[groups[pool]] == len(groups[pool]) for pool in early_group)


def test_r4_past_only_placebo_calibrates_the_fixed_signal_schedule() -> None:
    n_seeds, n_buckets, per_bucket = 256, 8, 30
    attempts_per_bucket, group_size = 20, 10
    n_attempts = n_buckets * attempts_per_bucket
    spec = make_spec(Condition("dd", "lte", -5_000, n=1), age=24, exit_rule=Exit(10_000, 5_000, 1))
    tail_pnl, head_pnl = _r4_early_payoffs(spec)
    # The sole age-zero draw is first in each bucket and has the full A tercile.
    # Every age-24 payoff is flat, even on collisions. With one word per slot,
    # summing only the variable payoffs at their actual raw indices is exact.
    early_slots = (
        PCG64(PLACEBO_SEED).random_raw(PLACEBO_B * n_attempts).reshape(PLACEBO_B, n_attempts)[:, ::attempts_per_bucket]
    )
    upper, lower = early_slots >> 32, early_slots & 0xFFFFFFFF
    indices = ((upper * group_size + ((lower * group_size) >> 32)) >> 32).astype(np.intp)
    means = np.array(
        [fsum([head_pnl] * count + [tail_pnl] * (n_attempts - count)) / n_attempts for count in range(n_buckets + 1)]
    )
    alpha = 0.05
    rejected = collisions = flagged = 0
    for seed in range(n_seeds):
        heads = Generator(PCG64(seed)).integers(0, 2, (n_buckets, per_bucket))
        cohort = _r4_fixed_schedule_cohort(heads)
        result = evaluate(spec, cohort)
        assert (len(result.attempts), result.filled) == (n_attempts, n_attempts)
        assert [attempt.decision_bar for attempt in result.attempts] == ([0] + [24] * 19) * n_buckets
        assert result.mean_pnl_sol == means[int(heads[:, 0].sum())]
        collision_if_chosen = np.zeros((n_buckets, group_size), dtype=np.bool_)
        for bucket, attempt in enumerate(result.attempts[::attempts_per_bucket]):
            first = bucket * per_bucket
            early_group = _ranking_group(spec, cohort, attempt)
            assert early_group == cohort.pool_ids[first : first + group_size]
            for row in range(first, first + group_size):
                forced = _execute_entry(spec, cohort, row, 0, 1.0)
                assert isinstance(forced, Trade)
                assert forced.net_pnl_sol == (head_pnl if heads[bucket, row - first] else tail_pnl)
            groups = _ranked_groups(spec, cohort, bucket, 24)
            assert all(len(group) == group_size for group in groups.values())
            late_start = bucket * attempts_per_bucket + 1
            late_slots = result.attempts[late_start : late_start + attempts_per_bucket - 1]
            collision_if_chosen[bucket] = _r4_colliding_early_draws(groups, late_slots, early_group)
        for row in range(heads.size):
            forced = _execute_entry(spec, cohort, row, 24, 1.0)
            assert isinstance(forced, Trade)
            assert forced.net_pnl_sol == tail_pnl
        assert result.mean_pnl_sol is not None
        trial_scores = means[heads[np.arange(n_buckets), indices].sum(axis=1)]
        p = (1 + int(np.count_nonzero(trial_scores >= result.mean_pnl_sol))) / (PLACEBO_B + 1)
        count = int(np.count_nonzero(collision_if_chosen[np.arange(n_buckets), indices]))
        collisions += count
        flagged += 100 * count > PLACEBO_B * n_attempts * PLACEBO_COLLISION_LIMIT_PERCENT
        if seed == 0:
            full = _placebo_trials(spec, cohort, result)
            assert np.array_equal(full.means, trial_scores)
            assert p == _tail(result.mean_pnl_sol, full) == 4_466 / 10_001
            assert full.collisions == count
            print(
                f"R4 seed 0: p={p:.9f}; collisions={full.collisions}/{PLACEBO_B * n_attempts} "
                f"({full.collision_rate:.6%})"
            )
        rejected += p <= alpha
    limit = alpha + 2 * sqrt(alpha * (1 - alpha) / n_seeds)
    draws = n_seeds * PLACEBO_B * n_attempts
    print(
        f"R4 fixed schedule: {rejected}/{n_seeds} rejected ({rejected / n_seeds:.6%}), threshold={limit:.6%}; "
        f"collisions={collisions}/{draws} ({collisions / draws:.6%}), flagged={flagged}"
    )
    assert rejected == 8
    assert rejected / n_seeds <= limit


def test_r4_whole_stratum_fallback_keeps_a_zero_pnl_slippage_rejected_attempt() -> None:
    spec = _audit_spec(Condition("vol", "gte", 1_000_000, n=1))
    rows = [(f"p{i:02}", 0, make_cohort(*_causal_bars((1.0, 1.0, 1.0, 1.0)))) for i in range(27)]
    rows.append(("p27", 0, make_cohort((1.0, 1.0, 1_000_000.0), FLAT, FLAT, FLAT, q0=1_000_000_000)))
    cohort = _join_pools(rows)
    result = evaluate(spec, cohort)
    assert (result.filled, result.slippage_rejected, len(result.attempts), result.mean_pnl_sol) == (0, 1, 1, 0.0)
    assert _ranking_group(spec, cohort, result.attempts[0]) == cohort.pool_ids
    trials = _placebo_trials(spec, cohort, result)
    assert trials.collisions == 0
    assert _tail(0.0, trials) == 357 / 10_001
