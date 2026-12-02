from statistics import mean

import pytest

from placebo.domain.semantics.reference_v1 import evaluate
from placebo.domain.spec.model import Condition, Entry, Execution, Exit, Impact, Size, StrategySpec, Universe
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort


def test_full_universe_matches_analytic_rug_expectation_and_survivors_exceed_it() -> None:
    n_bars = 12
    params = SyntheticParams(
        n_pools=15_000,
        n_global=n_bars,
        min_pool_bars=n_bars,
        max_pool_bars=n_bars,
        rug_probability=0.7,
        log_volatility=0.0,
        jump_intensity=0.0,
        volume_sparsity=0.0,
    )
    cohort, truth = generate_cohort(params, seed=725)
    horizon = 10
    expected = truth.expected_buy_and_hold_return(0, horizon, n_bars)
    returns = cohort.close[:, horizon] / cohort.close[:, 0] - 1.0
    assert returns.mean() == pytest.approx(expected, abs=0.02)
    assert returns[cohort.alive_now].mean() > expected + 0.5

    spec = StrategySpec(
        "placebo/v1",
        Universe("pumpswap_graduates", 1),
        Entry((Condition("age", "gte", 0),)),
        Exit(10_000, 5_000, horizon - 1),
        Size(10_000_000),
        Execution(0, 100, Impact("cpmm_pool_open_k")),
    )
    result = evaluate(spec, cohort)
    assert result.decisions == result.filled == params.n_pools
    assert result.censored == 0
    notional = spec.size.notional_lamports / 1e9
    full_mean = mean(trade.net_pnl_sol / notional for trade in result.trades)
    survivor_mean = mean(
        trade.net_pnl_sol / notional for trade, alive in zip(result.trades, cohort.alive_now, strict=True) if alive
    )
    # Rugs through the decision bar are write-offs. On a rug at bar 11 the open is still pre-rug.
    expected_with_writeoffs = expected / (1.0 - params.rug_residual)
    assert full_mean == pytest.approx(expected_with_writeoffs, abs=0.02)
    assert survivor_mean > full_mean + 0.5
