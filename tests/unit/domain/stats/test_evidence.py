# ruff: noqa: PLR2004 - Literal values describe the audit vectors.
from dataclasses import replace
from itertools import combinations

import pytest

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine import evaluate
from placebo.domain.engine.ladder import honesty_ladder
from placebo.domain.engine.outcomes import build
from placebo.domain.spec.model import Condition, Execution, Impact
from placebo.domain.stats.evidence import TrialSeries, calendar_series, summarize_evidence
from placebo.domain.stats.pbo import SettledFill, purged_probability_of_backtest_overfitting
from placebo.domain.stats.placebo import placebo_test
from tests.unit.domain.semantics.test_reference_v1 import (
    FLAT,
    _audit_spec,
    _causal_bars,
    _join_pools,
    _ranking_group,
    make_cohort,
)


def test_pnl_uses_global_entry_fill_bar() -> None:
    bars = _causal_bars((1.0, 1.0, 2.0, 2.0))
    early = make_cohort(*bars, *([bars[-1]] * 92))
    late = make_cohort(*bars, *([bars[-1]] * 45), *([None] * 47), window=49)
    cohort = _join_pools([("early", 0, early), ("late", 47, late)])
    result = evaluate(_audit_spec(age=1), cohort)
    series = calendar_series(result, cohort.n_global)
    assert series.pnl_sol == pytest.approx((0.9528439354373354, 0.9528439354373354))
    assert summarize_evidence(series, (series,), n_trials=1).psr.status == "undefined_sharpe"


def test_rejected_entries_have_no_calendar_activity() -> None:
    cohort = _join_pools([("flat", 0, make_cohort(*([FLAT] * 768)))])
    spec = _audit_spec(age=1)
    variants = [replace(spec, exec=replace(spec.exec, max_entry_slippage_bp=limit)) for limit in range(1, 11)]
    results = [evaluate(variant, cohort) for variant in variants]
    assert all(result.slippage_rejected == 1 for result in results)
    trials = tuple(calendar_series(result, cohort.n_global) for result in results)
    assert summarize_evidence(trials[0], trials, n_trials=10).pbo.status == "insufficient_activity"


def test_zero_pnl_fill_and_write_off_count_and_keep_their_intervals() -> None:
    flat = make_cohort(*([FLAT] * 49))
    stuck = make_cohort(FLAT, FLAT, *([None] * 47))
    cohort = _join_pools([("flat", 0, flat), ("stuck", 0, stuck)])
    result = evaluate(_audit_spec(age=1), cohort)
    attempts = tuple(
        replace(attempt, settlement=replace(attempt.settlement, net_pnl_sol=0.0))
        if attempt.pool_id == "flat" and not isinstance(attempt.settlement, str)
        else attempt
        for attempt in result.attempts
    )
    trades = tuple(attempt.settlement for attempt in attempts if not isinstance(attempt.settlement, str))
    series = calendar_series(replace(result, trades=trades, attempts=attempts), cohort.n_global)
    assert series.filled_counts == (2, 0)
    assert [(fill.dependency_start_bar, fill.entry_bar, fill.settlement_bar) for fill in series.fills] == [
        (0, 1, 3),
        (0, 1, 48),
    ]


def test_held_out_close_cannot_choose_is_winner() -> None:
    def panel(held_out: float) -> tuple[TrialSeries, ...]:
        n_bars = 768
        first = (1.0,) * 384 + (held_out,) + (1.0,) * 383
        second = (1.0,) * 384 + (2.0,) + (1.0,) * 183
        cohort = _join_pools(
            [
                ("early", 0, make_cohort(*_causal_bars(first))),
                ("late", 200, make_cohort(*_causal_bars(second), *([None] * 200), window=568)),
            ]
        )
        spec = _audit_spec(Condition("age", "gte", 381), age=381)
        variants = [replace(spec, exit=replace(spec.exit, max_hold_bars=hold)) for hold in range(1, 11)]
        return tuple(calendar_series(evaluate(variant, cohort), n_bars) for variant in variants)

    base, changed = panel(1.0), panel(2.0)
    # Both original IS vectors had only one nonempty bucket, so the largest PnL wins.
    assert max(range(len(base)), key=lambda index: base[index].pnl_sol[7]) == 0
    assert max(range(len(changed)), key=lambda index: changed[index].pnl_sol[7]) == 1
    for trials in (base, changed):
        # The first CSCV split trains on bars 0 through 383. Its only entry in those bars settles across the boundary.
        assert summarize_evidence(trials[0], trials, n_trials=10).pbo.logits[0] is None


def test_held_out_boundary_signal_cannot_change_is_winner() -> None:
    def pool(launch: int, closes: list[float], volumes: dict[int, float]) -> Cohort:
        padded = closes + [1.0] * (768 - launch - len(closes))
        bars = [(padded[max(0, i - 1)], close, volumes.get(i, 5.0)) for i, close in enumerate(padded)]
        return make_cohort(*bars, *([None] * launch), window=768 - launch)

    spec = _audit_spec(Condition("vol", "gte", 10, n=1), age=1)
    variants = [replace(spec, exit=replace(spec.exit, max_hold_bars=hold)) for hold in range(1, 11)]
    logits = []
    for volume in (5.0, 10.0):
        cohort = _join_pools(
            [
                ("oos", 0, pool(0, [1.0, 1.0, 1.2] + [0.8] * 11, {0: 10.0})),
                ("boundary", 382, pool(382, [1.0, 1.0, 1.0, 0.8, 1.2] + [0.8] * 10, {1: volume})),
                ("is", 530, pool(530, [1.0, 1.0, 1.2, 1.2] + [0.8] * 10, {0: 10.0})),
            ]
        )
        trials = tuple(calendar_series(evaluate(variant, cohort), 768) for variant in variants)
        assert trials[0].filled_counts[8] == (volume == 10.0)  # Book the boundary fill at bar 384.
        logits.append(summarize_evidence(trials[0], trials, n_trials=10).pbo.logits[-1])

    assert logits == pytest.approx((2.302585093, 2.302585093))


@pytest.mark.parametrize(
    ("decision_bar", "held_out_volume", "fills_in_is"), [(383, 5.0, 0), (383, 20.0, 1), (384, 5.0, 1)]
)
def test_train_half_omits_trades_depending_on_held_out_launch(
    decision_bar: int, held_out_volume: float, fills_in_is: int
) -> None:
    variants = [_audit_spec(Condition("vol", "gte", threshold, n=1), age=decision_bar) for threshold in range(10, 20)]
    bars = [FLAT] * 768
    bars[383] = (1.0, 1.0, held_out_volume)
    if decision_bar == 384:
        bars[384] = (1.0, 1.0, 20.0)
    cohort = _join_pools([("p", 0, make_cohort(*bars))])
    trials = tuple(calendar_series(evaluate(spec, cohort), 768) for spec in variants)
    assert all(trial.filled_counts[8] == fills_in_is for trial in trials)
    evidence = summarize_evidence(trials[0], trials, n_trials=10)
    assert evidence.pbo.logits[-1] is None  # IS is bars 384 through 767.
    assert evidence.pbo.status == "insufficient_activity"


@pytest.mark.parametrize("bars", [49, 721])
def test_partial_bucket_reconciles_but_does_not_count_as_period(bars: int) -> None:
    row = make_cohort(*_causal_bars((1.0, 1.0, 2.0, 2.0) + (2.0,) * (bars - 4)))
    # The fixture's first local bar starts at global bar 3. Re-anchor it for the audit lengths.
    cohort = _join_pools([("trade", 0, row)])
    series = calendar_series(evaluate(_audit_spec(age=1), cohort), bars)
    evidence = summarize_evidence(series, (series,) * 10, n_trials=10)
    assert len(series.pnl_sol) == bars // 48 + 1
    assert evidence.excluded_partial_bars == 1
    assert evidence.moments.n_periods == bars // 48
    assert evidence.pbo.status == "insufficient_periods"
    if bars == 49:
        assert evidence.psr.status == "undefined_sharpe"


def test_profitable_unit_cost_has_break_even_bracket_even_if_free_trade_is_rejected() -> None:
    cohort = make_cohort(*_causal_bars((1.0, 1.0, 1.06, 1.06, 1.06)))
    spec = replace(_audit_spec(age=1), exec=Execution(125, 99, Impact("cpmm_pool_open_k")))
    costs = honesty_ladder(spec, cohort).cost_sensitivity
    assert costs.mean_at_zero == 0.0
    assert costs.mean_at_one == pytest.approx(0.0135013, abs=1e-7)
    assert costs.mean_at_two == pytest.approx(-0.0113045, abs=1e-7)
    assert costs.break_even_multiple == pytest.approx(1.541295, abs=1e-6)


def test_break_even_requires_an_edge_below_double_cost() -> None:
    cohort = make_cohort(*_causal_bars((1.0, 1.0, 1.15, 1.15, 1.15)))
    spec = replace(_audit_spec(age=1), exec=Execution(125, 98, Impact("cpmm_pool_open_k")))
    costs = honesty_ladder(spec, cohort).cost_sensitivity
    assert costs.mean_at_zero == costs.mean_at_one == 0.0
    assert costs.mean_at_two == pytest.approx(0.07220384564913619)
    assert costs.break_even_multiple is None
    assert costs.break_even_status == "no edge at actual or zero costs"


@pytest.mark.parametrize(("close", "slippage", "profitable_multiple"), [(1.4, 96, 4), (1.5, 96, 4), (1.2, 94, 6)])
def test_break_even_excludes_profit_only_above_double_cost(
    close: float, slippage: int, profitable_multiple: int
) -> None:
    cohort = make_cohort(*_causal_bars((1.0, 1.0, close, close, close)))
    spec = replace(_audit_spec(age=1), exec=Execution(125, slippage, Impact("cpmm_pool_open_k")))
    costs = honesty_ladder(spec, cohort).cost_sensitivity
    assert costs.mean_at_zero == costs.mean_at_one == costs.mean_at_two == 0.0
    assert build(spec, cohort, cost_multiplier=profitable_multiple).net_pnl_sol[0, 0] > 0
    assert costs.break_even_multiple is None
    assert costs.break_even_status == "no edge at actual or zero costs"


@pytest.mark.parametrize(("winner_volume", "expected_p"), [(101.0, 1.0), (300.0, 302 / 10001)])
def test_s17_discloses_later_candidate_matching_windows(winner_volume: float, expected_p: float) -> None:
    closes = (1.0, 1.0, 2.0, 2.0)
    observed = make_cohort((1.0, 1.0, 100.0), *_causal_bars(closes)[1:], *([None] * 6))
    winner = make_cohort((1.0, 1.0, winner_volume), *_causal_bars(closes)[1:], *([None] * 6), window=4)
    loser = make_cohort((1.0, 1.0, 200.0), FLAT, FLAT, FLAT, *([None] * 6), window=4)
    cohort = _join_pools(
        [("observed", 0, observed), *((f"p{i:02}", 6, winner if i < 29 else loser) for i in range(89))]
    )
    spec = _audit_spec(Condition("vol", "lte", 100, n=1), age=1)
    result = placebo_test(spec, cohort, build(spec, cohort))
    assert result.n_attempts == 1
    assert result.p_value == expected_p
    assert result.later_matching_attempts == 1
    assert result.later_matching_share == 1.0


@pytest.mark.parametrize(
    ("first_late_pool", "late_volume", "expected_p", "winner"),
    [(75, 10, 349 / 10001, 35), (75, 300, 5360 / 10001, 35), (89, 1, 1.0, 29), (89, 100, 338 / 10001, 29)],
)
def test_s17_later_pools_can_change_ranks_outside_the_selected_tercile(
    first_late_pool: int, late_volume: int, expected_p: float, winner: int
) -> None:
    rows = []
    for i in range(90):
        launch = 6 if i >= first_late_pool else 0
        volume = late_volume if launch else (100 if winner == 35 else 10) + i
        winning_pool = i == winner or (45 <= i <= 59 if winner == 35 else 29 <= i <= 58)
        price = 2.0 if winning_pool else 1.0
        closes = (1.0, 1.0, price, price) + ((price if winner == 35 else 1.0),) * (6 - launch)
        bars = [(1.0, 1.0, float(volume)), *_causal_bars(closes)[1:]]
        rows.append((f"p{i:02}", launch, make_cohort(*bars, *([None] * launch), window=10 - launch)))
    cohort = _join_pools(rows)
    threshold = 135 if winner == 35 else 39
    spec = _audit_spec(Condition("vol", "gte", threshold, n=1), Condition("vol", "lte", threshold, n=1), age=1)
    strategy = evaluate(spec, cohort)
    (attempt,) = strategy.attempts
    assert attempt.global_decision_bar == 0
    assert all(pool_id < f"p{first_late_pool:02}" for pool_id in _ranking_group(spec, cohort, attempt))
    result = placebo_test(spec, cohort, build(spec, cohort), strategy)
    assert result.p_value == expected_p
    assert result.later_matching_attempts == 1
    assert result.later_matching_share == 1.0
    (stratum,) = result.strata
    assert stratum.attempts == stratum.later_matching_attempts == 1


def test_purging_requires_every_intervening_block_in_the_half() -> None:
    trials = ((SettledFill(0, 0, 96, 1.0),),) * 10
    pbo = purged_probability_of_backtest_overfitting(trials, 16, 48)
    splits = list(combinations(range(16), 8))
    # Both endpoints of the fill are in blocks held by IS. The second split leaves block 1 out.
    assert pbo.logits[splits.index((0, 1, 2, 3, 4, 5, 6, 7))] is not None
    assert pbo.logits[splits.index((0, 2, 3, 4, 5, 6, 7, 8))] is None
