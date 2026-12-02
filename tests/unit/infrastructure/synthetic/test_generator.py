from dataclasses import replace

import numpy as np
import pytest

from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort


def test_reproducibility_and_layout() -> None:
    params = SyntheticParams(n_pools=48, n_global=100, min_pool_bars=8, max_pool_bars=30, t0_unix=900)
    seed = 190
    cohort, truth = generate_cohort(params, seed=seed)
    repeated, repeated_truth = generate_cohort(params, seed=seed)
    another, _ = generate_cohort(params, seed=seed + 1)

    assert cohort.provenance.fingerprint == repeated.provenance.fingerprint
    assert cohort.provenance.fingerprint != another.provenance.fingerprint
    assert not np.array_equal(cohort.close, another.close)
    assert truth == repeated_truth
    assert cohort.provenance.synthetic is True
    assert cohort.provenance.source == "synthetic/v1"
    assert cohort.provenance.seed == seed
    assert cohort.provenance.params["min_pool_bars"] == params.min_pool_bars
    assert len(set(cohort.pool_ids)) == params.n_pools
    assert cohort.t0_unix == params.t0_unix
    assert cohort.n_global == params.n_global
    assert np.unique(cohort.g0).size > 1
    assert cohort.n_bars.min() >= params.min_pool_bars
    assert np.all(cohort.g0 + cohort.n_bars == cohort.n_global)
    for data in (cohort.open, cohort.high, cohort.low, cohort.close, cohort.volume_usd):
        assert data.shape == (params.n_pools, cohort.n_bars.max())
        assert data.dtype == np.float64
    assert cohort.tradeable.shape == cohort.close.shape
    assert cohort.tradeable.dtype == np.bool_
    assert np.all(cohort.tradeable[:, 0])
    fixed_launches, _ = generate_cohort(replace(params, launch_spread=0.0), seed=seed)
    assert not fixed_launches.g0.any()


@pytest.mark.parametrize(
    ("volume_sparsity", "missing_share"),
    [(1.0, 0.0), (0.0, 1.0), (0.6, 0.3)],
)
def test_missing_bars_and_padding(volume_sparsity: float, missing_share: float) -> None:
    params = SyntheticParams(
        n_pools=48,
        n_global=32,
        min_pool_bars=5,
        max_pool_bars=12,
        rug_probability=0,
        volume_sparsity=volume_sparsity,
        missing_share=missing_share,
    )
    cohort, _ = generate_cohort(params, seed=1)
    padding = np.arange(cohort.close.shape[1]) >= cohort.n_bars[:, None]
    missing = ~cohort.tradeable
    assert np.any(missing & ~padding)
    assert np.any(padding)
    assert not np.any(padding & cohort.tradeable)
    assert cohort.alive_now.all()
    assert np.all(cohort.volume_usd[missing] == 0)
    for data in (cohort.open, cohort.high, cohort.low, cohort.close):
        np.testing.assert_array_equal(data[:, 1:][missing[:, 1:]], cohort.close[:, :-1][missing[:, 1:]])


def test_rug_is_a_final_trade_followed_by_missing_bars() -> None:
    params = SyntheticParams(
        n_pools=96, n_global=30, min_pool_bars=10, max_pool_bars=16, rug_probability=0.7, volume_sparsity=0.6
    )
    cohort, _ = generate_cohort(params, seed=514)
    assert cohort.alive_now.any()
    assert not cohort.alive_now.all()
    last_trade = np.max(np.where(cohort.tradeable, np.arange(cohort.close.shape[1]), -1), axis=1)
    dead_rows = np.flatnonzero(~cohort.alive_now)
    rug_bars = last_trade[dead_rows]
    assert np.all(rug_bars > 0)
    assert np.any(rug_bars < cohort.n_bars[dead_rows] - 1)
    np.testing.assert_allclose(
        cohort.close[dead_rows, rug_bars],
        params.rug_residual * cohort.close[dead_rows, rug_bars - 1],
    )
    np.testing.assert_array_equal(
        cohort.close[dead_rows, -1],
        cohort.close[dead_rows, rug_bars],
    )
    assert np.all(cohort.volume_usd[dead_rows, rug_bars] > 0)


def test_analytic_return_matches_empirical_mean_at_launch_and_later_age() -> None:
    params = SyntheticParams(
        n_pools=30_000,
        n_global=21,
        min_pool_bars=21,
        max_pool_bars=21,
        log_volatility=0.07,
        jump_intensity=0.24,
        jump_log_mean=-0.08,
        jump_log_sigma=0.25,
        rug_probability=0.7,
        rug_timing_draws=2,
        volume_sparsity=0.2,
        missing_share=0.05,
        signal_drift=0.0,
    )
    cohort, truth = generate_cohort(params, seed=230)
    age, horizon = 0, 9
    returns = cohort.close[:, age + horizon] / cohort.close[:, age] - 1
    rug_probability = params.rug_probability * (1 - (11 / 20) ** 2)
    assert truth.expected_buy_and_hold_return(age, horizon, 21) == pytest.approx(
        rug_probability * (params.rug_residual - 1)
    )
    assert returns.mean() == pytest.approx(truth.expected_buy_and_hold_return(age, horizon, 21), abs=0.013)

    age, horizon = 5, 8
    collapsed = cohort.tradeable & (cohort.close <= 0.01 * cohort.open)
    survived = ~collapsed[:, : age + 1].any(axis=1)
    returns = cohort.close[survived, age + horizon] / cohort.close[survived, age] - 1
    assert returns.mean() == pytest.approx(truth.expected_buy_and_hold_return(age, horizon, 21), abs=0.013)


def test_planted_events_have_expected_forward_return_and_causal_volume_threshold() -> None:
    drift, horizon, lookback, threshold = 0.01, 4, 8, 6.0
    minimum_events = 200
    params = SyntheticParams(
        n_pools=650,
        n_global=90,
        min_pool_bars=90,
        max_pool_bars=90,
        log_volatility=0.0,
        jump_intensity=0.0,
        rug_probability=0.0,
        volume_sparsity=0.0,
        missing_share=0.0,
        signal_drift=drift,
        signal_horizon=horizon,
        signal_volume_lookback=lookback,
        signal_volume_multiplier=threshold,
    )
    cohort, truth = generate_cohort(params, seed=181)
    control, control_truth = generate_cohort(replace(params, signal_drift=0.0), seed=181)
    assert control_truth.planted_events == ()
    np.testing.assert_array_equal(control.volume_usd, cohort.volume_usd)
    rows, bars = np.array(truth.planted_events).T
    assert np.all(bars >= lookback)
    trailing = cohort.volume_usd[rows[:, None], bars[:, None] - np.arange(1, lookback + 1)]
    assert np.all(cohort.volume_usd[rows, bars] >= threshold * trailing.mean(axis=1))
    assert np.all(cohort.close[rows, bars] > 0)

    full_horizon = bars + horizon < params.max_pool_bars
    rows, bars = rows[full_horizon], bars[full_horizon]
    assert rows.size > minimum_events
    forward = cohort.close[rows, bars + horizon] / cohort.close[rows, bars] - 1
    unconditional = cohort.close[:, horizon:] / cohort.close[:, :-horizon] - 1
    assert forward.mean() == pytest.approx(np.expm1(drift * horizon))
    assert forward.mean() - unconditional.mean() == pytest.approx(drift * horizon, abs=0.006)


def test_one_bar_pools_never_rug() -> None:
    params = SyntheticParams(n_pools=5, n_global=1, min_pool_bars=1, max_pool_bars=1, rug_probability=1.0)
    cohort, truth = generate_cohort(params, seed=12)
    assert cohort.alive_now.all()
    assert truth.expected_buy_and_hold_return(0, 0, 1) == 0
    with pytest.raises(ValueError, match="horizon"):
        truth.expected_buy_and_hold_return(0, 1, 1)


@pytest.mark.parametrize("share", [0.0, 0.4, 1.0])
def test_opening_facts_across_mayhem_shares(share: float) -> None:
    params = SyntheticParams(n_pools=512, n_global=5, min_pool_bars=5, max_pool_bars=5, mayhem_share=share)
    cohort, _ = generate_cohort(params, seed=518)
    standard, _ = generate_cohort(replace(params, mayhem_share=0.0), seed=518)
    np.testing.assert_array_equal(cohort.volume_usd, standard.volume_usd)
    np.testing.assert_array_equal(cohort.close[~cohort.mayhem], standard.close[~cohort.mayhem])
    np.testing.assert_array_equal(cohort.n_bars, standard.n_bars)
    dead, _ = generate_cohort(replace(params, rug_probability=1.0), seed=518)
    np.testing.assert_array_equal(cohort.n_bars, dead.n_bars)
    assert cohort.mayhem.mean() == pytest.approx(share, abs=0.06 if 0 < share < 1 else 0)
    np.testing.assert_array_equal(cohort.open_q0_lamports[~cohort.mayhem], 84_990_359_056)
    mayhem_q0 = cohort.open_q0_lamports[cohort.mayhem]
    lower, upper = 60_000_000, 1_900_000_000
    assert np.all((mayhem_q0 >= lower) & (mayhem_q0 <= upper))
    np.testing.assert_array_equal(cohort.open_b0_raw, 206_900_000_000_000)
    np.testing.assert_array_equal(cohort.base_decimals, 6)


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan")])
def test_mayhem_share_is_a_probability(share: float) -> None:
    with pytest.raises(ValueError, match="mayhem_share"):
        SyntheticParams(mayhem_share=share)


def test_seed_6_flat_mayhem_spot_uses_its_opening_reserve_ratio() -> None:
    params = SyntheticParams(
        n_pools=1,
        n_global=4,
        min_pool_bars=4,
        max_pool_bars=4,
        mayhem_share=1.0,
        log_volatility=0.0,
        jump_intensity=0.0,
        rug_probability=0.0,
        volume_sparsity=0.0,
    )
    cohort, _ = generate_cohort(params, seed=6)
    quote = int(cohort.open_q0_lamports[0]) / 1e9
    base = int(cohort.open_b0_raw[0]) / 10 ** int(cohort.base_decimals[0])
    np.testing.assert_array_equal(cohort.open, quote / base)
    np.testing.assert_array_equal(cohort.close, quote / base)
