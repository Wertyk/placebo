from dataclasses import replace

import numpy as np
import pytest

from placebo.domain.cohort.builder import (
    Candle,
    forward_cutoff,
    forward_grid_start,
    index_forward_pool_candles,
    index_pool_candles,
)
from placebo.domain.cohort.model import Cohort, Provenance
from placebo.domain.semantics.reference_v1 import evaluate
from placebo.domain.spec.model import Condition, Entry, Execution, Exit, Impact, Size, StrategySpec, Universe


def _cohort(candles: list[Candle], cutoff: int, *, currency: str, t0: int = 0) -> Cohort:
    # The audit inputs are contiguous, so no gap padding is needed in this fixture builder.
    indexed = index_pool_candles(candles, t0_unix=t0, cutoff_unix=cutoff, currency=currency)
    start = min(indexed)
    bars = list(indexed.values())
    return Cohort(
        t0_unix=t0,
        n_global=(cutoff - t0) // 300,
        pool_ids=("pool",),
        g0=np.array([start], dtype=np.int64),
        n_bars=np.array([len(bars)], dtype=np.int64),
        open=np.array([[bar.open for bar in bars]]),
        high=np.array([[bar.high for bar in bars]]),
        low=np.array([[bar.low for bar in bars]]),
        close=np.array([[bar.close for bar in bars]]),
        volume_usd=np.array([[bar.volume_usd for bar in bars]]),
        tradeable=np.ones((1, len(bars)), dtype=np.bool_),
        alive_now=np.ones(1, dtype=np.bool_),
        open_q0_lamports=np.array([100_000_000_000], dtype=np.int64),
        open_b0_raw=np.array([100], dtype=np.int64),
        base_decimals=np.array([0], dtype=np.int64),
        mayhem=np.zeros(1, dtype=np.bool_),
        provenance=Provenance(True, "fixture", None, {}, candle_provider="synthetic"),
    )


def _spec(condition: Condition) -> StrategySpec:
    return StrategySpec(
        "placebo/v1",
        Universe("pumpswap_graduates", 4),
        Entry((condition,)),
        Exit(10_000, 5_000, 1),
        Size(1_000_000_000),
        Execution(0, 150, Impact("cpmm_pool_open_k")),
    )


def test_r2_h5_identical_usd_candles_cannot_supply_native_drawdown() -> None:
    token_usd = (100.0, 101.0, 100.0, 100.0)
    sol_usd_a = (100.0, 101.0, 100.0, 100.0)
    sol_usd_b = (100.0, 100.0, 101.0, 100.0)

    def aggregate(prices: tuple[float, ...]) -> Candle:
        return Candle(0, prices[0], max(prices), min(prices), prices[-1], 5.0)

    assert aggregate(token_usd) == aggregate(sol_usd_a) == aggregate(sol_usd_b)
    with pytest.raises(ValueError, match="native quote-token"):
        _cohort([aggregate(token_usd)], 300, currency="usd")

    spec = _spec(Condition("dd", "lte", -50, n=1))
    for quotes, expected in ((sol_usd_a, 0), (sol_usd_b, 1)):
        prices = tuple(token / sol for token, sol in zip(token_usd, quotes, strict=True))
        first = aggregate(prices)
        extra = [Candle(t, 1.0, 1.0, 1.0, 1.0, 5.0) for t in (300, 600, 900)]
        assert evaluate(spec, _cohort([first, *extra], 1_200, currency="token")).decisions == expected


def test_r2_h6_interim_cutoff_censors_pending_exit_instead_of_writing_it_off() -> None:
    candles = [Candle(t, 1.0, 1.0, 1.0, 1.0, 5.0) for t in range(0, 1_500, 300)]
    interim_cutoff = forward_cutoff(report_at=1_500, as_of=900)
    final_cutoff = forward_cutoff(report_at=1_500, as_of=1_500)
    assert (interim_cutoff.t_end_unix, interim_cutoff.provisional) == (900, True)
    assert (final_cutoff.t_end_unix, final_cutoff.provisional) == (1_500, False)
    assert forward_cutoff(report_at=1_500, as_of=901) == interim_cutoff
    assert forward_cutoff(report_at=1_500, as_of=1_800) == final_cutoff
    partial = _cohort(candles, interim_cutoff.t_end_unix, currency="token")
    final = _cohort(candles, final_cutoff.t_end_unix, currency="token")
    assert partial.open.shape == (1, 3)
    np.testing.assert_array_equal(partial.open, final.open[:, :3])
    spec = _spec(Condition("age", "gte", 0))
    pending = evaluate(spec, partial)
    assert (pending.decisions, pending.censored, pending.written_off, pending.mean_pnl_sol) == (1, 1, 0, None)
    assert pending.attempts == ()
    (trade,) = evaluate(spec, final).trades
    assert trade.outcome == "time"
    assert trade.net_pnl_sol == pytest.approx(-0.0196178431, rel=0, abs=1e-10)


def test_r2_timestamped_candle_maps_to_global_bar_one() -> None:
    candle = Candle(900, 1.0, 1.0, 1.0, 1.0, 5.0)
    cohort = _cohort([candle], 1_200, currency="token", t0=600)
    np.testing.assert_array_equal(cohort.g0, [1])
    assert cohort.open[0, 0] == 1.0
    with pytest.raises(ValueError, match="300-second"):
        _cohort([replace(candle, start_unix=899)], 1_200, currency="token", t0=600)


def test_r3_h3_registration_620_keeps_the_qualified_pools_600_candle() -> None:
    # The migration at 640 and its first trade at 650 are both inside the candle starting at 600.
    launch_bar = 600
    candles = [Candle(t, 1.0, 1.0, 1.0, 1.0, 15.0 if t == launch_bar else 1.0) for t in range(launch_bar, 2_100, 300)]
    start = forward_grid_start(620)
    indexed = index_forward_pool_candles(
        candles, registration_block_time=620, migration_time=640, cutoff_unix=2_100, currency="token"
    )
    assert tuple(indexed) == (0, 1, 2, 3, 4)
    assert indexed[0] == candles[0]
    cohort = _cohort(list(indexed.values()), 2_100, currency="token", t0=start)
    spec = _spec(Condition("vol", "gte", 10, n=1))
    (trade,) = evaluate(spec, cohort).trades
    assert trade.decision_bar == 0
    assert evaluate(spec, _cohort(candles, 2_100, currency="token", t0=900)).attempts == ()
    for migration_time in (619, 620):
        assert (
            index_forward_pool_candles(
                candles, registration_block_time=620, migration_time=migration_time, cutoff_unix=2_100, currency="token"
            )
            == {}
        )
