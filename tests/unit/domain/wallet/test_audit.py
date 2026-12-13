from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from math import fsum, log, sqrt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import ArrayLike, NDArray
from scipy.stats import binom

from placebo.domain.cohort.model import Cohort, Provenance
from placebo.domain.market.models import WalletTrade
from placebo.domain.universe.migration import WSOL_MINT
from placebo.domain.wallet.audit import audit_rounds, match_rounds, valid_wallet_address, wallet_statistics


def wallet_cohort(prices: ArrayLike, *, tradeable: NDArray[np.bool_] | None = None) -> Cohort:
    prices = np.asarray(prices, dtype=float)
    pools, bars = prices.shape
    active = np.ones_like(prices, dtype=bool) if tradeable is None else tradeable
    return Cohort(
        t0_unix=0,
        n_global=bars,
        pool_ids=tuple(f"pool-{row}" for row in range(pools)),
        g0=np.zeros(pools, dtype=np.int64),
        n_bars=np.full(pools, bars, dtype=np.int64),
        open=prices,
        high=prices,
        low=prices,
        close=prices,
        volume_usd=active.astype(float),
        tradeable=active,
        alive_now=np.ones(pools, dtype=bool),
        open_q0_lamports=np.full(pools, 100_000_000_000, dtype=np.int64),
        open_b0_raw=np.full(pools, 100_000_000, dtype=np.int64),
        base_decimals=np.full(pools, 6, dtype=np.int64),
        mayhem=np.zeros(pools, dtype=bool),
        provenance=Provenance(True, "synthetic-wallet", None, {}, "synthetic"),
    )


def swap(  # noqa: PLR0913
    when: int,
    tokens: float,
    *,
    buy: bool = True,
    pool: str = "pool-0",
    base: str = "base",
    sol: float = 1.0,
) -> WalletTrade:
    addresses = (WSOL_MINT, base) if buy else (base, WSOL_MINT)
    amounts = (Decimal(str(sol)), Decimal(str(tokens)))
    if not buy:
        amounts = amounts[::-1]
    return WalletTrade(
        block_number=when,
        block_timestamp=datetime.fromtimestamp(when, UTC),
        tx_hash=str(when),
        tx_from_address="irrelevant",
        kind="sell" if buy else "buy",
        volume_usd=0.0,
        from_token_address=addresses[0],
        to_token_address=addresses[1],
        from_token_amount=amounts[0],
        to_token_amount=amounts[1],
        pool_address=pool,
    )


def test_fifo_splits_lots_and_uses_next_bar() -> None:
    cohort = wallet_cohort(np.ones((1, 10)))
    result = match_rounds(
        cohort,
        [
            swap(10, 4, buy=False),
            swap(300, 10),
            swap(610, 3),
            swap(900, 4, buy=False),
            swap(1200, 7, buy=False),
            swap(3001, 2, buy=False),
        ],
        {"pool-0": "base"},
    )
    assert [(r.entry_bar, r.exit_bar, r.tokens) for r in result.rounds] == [
        (2, 4, 4),
        (2, 5, 6),
        (3, 5, 1),
    ]
    assert result.unmatched_sells == 1
    assert result.censored == 1
    assert (result.coverage.cohort_swaps, result.coverage.total_swaps) == (6, 6)


def test_coverage_requires_wsol_and_verified_base_even_outside_candle_window() -> None:
    cohort = wallet_cohort(np.ones((1, 10)))
    trades = [
        swap(300, 10, sol=2),
        swap(600, 10, buy=False, sol=2),
        swap(900, 1, base="other", sol=4),
        swap(1200, 1, pool="elsewhere", sol=2),
        replace(swap(1300, 1), from_token_address="other"),  # noqa: S106,
    ]
    matches = match_rounds(cohort, trades, {"pool-0": "base"})
    assert matches.coverage.share == pytest.approx(0.4)
    assert (matches.coverage.cohort_swaps, matches.coverage.total_swaps) == (2, 4)
    assert len(matches.rounds) == 1


@given(st.floats(0.01, 100, allow_nan=False, allow_infinity=False))
def test_round_return_reads_next_bar_and_ignores_after_exit(future: float) -> None:
    cohort = wallet_cohort([[1, 3, 1, 4, 2, 1]])
    changed = wallet_cohort([[1, 3, 1, 4, 2, future]])
    trades = [swap(301, 1), swap(901, 1, buy=False)]
    original = audit_rounds(cohort, match_rounds(cohort, trades, {"pool-0": "base"}), "wallet", replicates=32)
    revised = audit_rounds(changed, match_rounds(changed, trades, {"pool-0": "base"}), "wallet", replicates=32)
    assert original.t_obs == revised.t_obs
    assert original.t_obs == pytest.approx(0.9031797777738643, abs=1e-6)


def test_missing_bar_excluded_but_rejection_counts_zero() -> None:
    cohort = wallet_cohort(
        [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], tradeable=np.array([[True, True, False, True, True], [True] * 5])
    )
    cohort = replace(
        cohort,
        open_q0_lamports=np.array([100_000_000_000, 10_000]),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    trades = [swap(1, 1), swap(601, 1, buy=False), swap(1, 1, pool="pool-1"), swap(601, 1, buy=False, pool="pool-1")]
    result = audit_rounds(
        cohort, match_rounds(cohort, trades, dict.fromkeys(cohort.pool_ids, "base")), "wallet", replicates=32
    )
    assert (result.used, result.excluded, result.slippage_rejected, result.t_obs) == (1, 1, 1, 0)
    assert result.small_group_share == 1
    assert result.status == "unreliable: groups too small"


def _calibration(seed: int, replicates: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    cohort = wallet_cohort(np.exp(rng.normal(0, 0.35, (32, 96))))
    mints = dict.fromkeys(cohort.pool_ids, "base")

    def p_value(skill: bool) -> float:
        trades = []
        for grid_bar in rng.choice(np.arange(0, 90, 4), size=14, replace=False):
            bar = int(grid_bar)
            hold = int(rng.integers(1, 4))
            ratios = cohort.open[:, bar + 1 + hold] / cohort.open[:, bar + 1]
            row = int(ratios.argmax() if skill else rng.integers(len(ratios)))
            pool = cohort.pool_ids[row]
            trades.extend([swap(bar * 300 + 1, 1, pool=pool), swap((bar + hold) * 300 + 2, 1, buy=False, pool=pool)])
        matches = match_rounds(cohort, trades, mints)
        result = audit_rounds(cohort, matches, f"wallet-{seed}", replicates=replicates)
        p = wallet_statistics(result, 1).p_value
        assert p is not None
        return p

    return p_value(False), p_value(True)


def _scalar_return(entry: float, exit_: float) -> float:
    # The fixture has 100 SOL * 100 tokens in opening reserves for every pool.
    fee = 0.0125
    net = 1 / (1 + fee)
    quote = sqrt(10_000 * entry)
    max_slippage = 0.15
    if net / quote > max_slippage:
        return 0
    tokens = sqrt(10_000 / entry) * net / (quote + net)
    gross = sqrt(10_000 * exit_) * tokens / (sqrt(10_000 / exit_) + tokens)
    return gross * (1 - fee) - 1 - 2 * 0.001005


@pytest.mark.parametrize("prices", [[1, 1, 1], [1.5, 1.5, 0.5], [2, 0.5, 3]])
def test_wallet_placebo_smoke_matches_scalar_oracle(prices: list[float]) -> None:
    cohort = wallet_cohort([[1, 1, price, price, 1 / price] for price in prices])
    tape = [swap(10, 4), swap(310, 3, buy=False), swap(910, 1, buy=False)]
    matches = match_rounds(cohort, tape, dict.fromkeys(cohort.pool_ids, "base"))
    replicates = 63
    result = audit_rounds(cohort, matches, "oracle", replicates=replicates)
    by_pool = [fsum((0.75 * _scalar_return(1, price), 0.25 * _scalar_return(1, 1 / price))) for price in prices]
    rng = np.random.PCG64(int(result.seed, 16))
    simulated = [by_pool[(int(word) * len(prices)) >> 64] for word in rng.random_raw(replicates)]
    assert result.t_obs == by_pool[0]
    assert wallet_statistics(result, 1).p_value == (1 + sum(value >= by_pool[0] for value in simulated)) / 64


_NULL_GRID = 1000
_ALPHA = 0.05
_TAIL = 0.01
# Exact one-sided binomial quantiles at alpha=.05 and a 1% test tail.
_MAX_REJECTIONS = {200: 18, 600: 43}


def _verify_calibration(p_values: tuple[float, ...]) -> None:
    n = len(p_values)
    assert sum(p <= _ALPHA for p in p_values) <= _MAX_REJECTIONS[n]
    # One-sided DKW bound on the empirical CDF minus the finite rank-grid CDF.
    ranks = np.rint(np.asarray(p_values) * _NULL_GRID).astype(int)
    finite_cdf = np.cumsum(np.bincount(ranks, minlength=_NULL_GRID + 1)[1:]) / n
    null_cdf = np.arange(1, _NULL_GRID + 1) / _NULL_GRID
    assert np.max(finite_cdf - null_cdf) <= sqrt(log(1 / _TAIL) / (2 * n))


def test_calibration_counts_p_equal_to_production_threshold() -> None:
    assert all(int(binom.ppf(1 - _TAIL, n, _ALPHA)) == limit for n, limit in _MAX_REJECTIONS.items())
    biased = (0.01,) * 9 + (0.05,) * 20 + tuple(np.rint(np.linspace(150, 1000, 171)) / _NULL_GRID)
    with pytest.raises(AssertionError):
        _verify_calibration(biased)


@pytest.mark.slow
def test_wallet_placebo_calibration_and_power() -> None:
    random, skilled = zip(*(_calibration(seed, _NULL_GRID - 1) for seed in range(600)), strict=True)
    _verify_calibration(random[:200])
    _verify_calibration(random)
    assert sum(p < 0.01 for p in skilled) >= 540  # noqa: PLR2004


def test_solana_address_validation_checks_decoded_key_size() -> None:
    assert valid_wallet_address("1" * 32)
    assert valid_wallet_address(WSOL_MINT)
    assert not valid_wallet_address("1" * 31)
    assert not valid_wallet_address("1" * 33)
    assert not valid_wallet_address("z" * 44)
    assert not valid_wallet_address("0" * 32)


def test_pricing_unfillable_exit_counts_zero() -> None:
    cohort = wallet_cohort([[1, 1, 1, 1e308]])
    matches = match_rounds(cohort, [swap(10, 1), swap(610, 1, buy=False)], {"pool-0": "base"})
    evidence = audit_rounds(cohort, matches, "wallet", replicates=32)
    assert (evidence.used, evidence.excluded, evidence.unfilled, evidence.t_obs) == (1, 0, 1, 0)


def test_launch_bucket_boundary_and_inclusive_holding_interval() -> None:
    cohort = wallet_cohort([[1] * 78] * 12)
    start = np.array([0] * 9 + [72] * 3, dtype=np.int64)
    tradeable = np.arange(78) < (78 - start[:, None])
    cohort = replace(
        cohort,
        g0=start,
        n_bars=78 - start,
        tradeable=tradeable,
        volume_usd=tradeable.astype(float),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    tape = [swap(73 * 300 + 1, 1), swap(75 * 300 + 1, 1, buy=False)]
    matches = match_rounds(cohort, tape, dict.fromkeys(cohort.pool_ids, "base"))
    evidence = audit_rounds(cohort, matches, "wallet", replicates=32)
    assert (evidence.used, evidence.small_groups, evidence.small_group_share) == (1, 1, 1.0)


def test_wallet_verdict_uses_adjusted_p_and_sign() -> None:
    cohort = wallet_cohort([[1, 1, 1, 2]] + [[1] * 4] * 31)
    tape = [swap(10, 1), swap(610, 1, buy=False)]
    matches = match_rounds(cohort, tape, dict.fromkeys(cohort.pool_ids, "base"))
    result = audit_rounds(cohort, matches, "wallet")
    # Repeat the same round count in this verdict test while holding the estimated null fixed.
    evidence = replace(result, used=10)
    assert wallet_statistics(evidence, 1).verdict.status == "edge_survives_placebo"
    assert wallet_statistics(evidence, 10).verdict.status == "indistinguishable_from_luck"
    losing = replace(evidence, t_obs=-0.01)
    assert wallet_statistics(losing, 1).verdict.status == "beats_placebo_unprofitable"
    assert wallet_statistics(replace(evidence, coverage=0.19), 1).verdict.status == "inconclusive"
    assert wallet_statistics(evidence, 1, incomplete=True).verdict.status == "inconclusive"


def test_zero_pnl_from_rejected_wallet_lots_is_unprofitable() -> None:
    cohort = wallet_cohort([[1, 1, 1, 0.5]] * 32)
    cohort = replace(
        cohort,
        open_q0_lamports=np.array([100_000_000] * 16 + [100_000_000_000] * 16),
        provenance=replace(cohort.provenance, fingerprint=""),
    )
    tape = [
        trade for pool in cohort.pool_ids[:16] for trade in (swap(10, 1, pool=pool), swap(610, 1, buy=False, pool=pool))
    ]
    matched = match_rounds(cohort, tape, dict.fromkeys(cohort.pool_ids, "base"))
    evidence = audit_rounds(cohort, matched, "wallet")
    statistics = wallet_statistics(evidence, 1)

    assert (evidence.used, evidence.slippage_rejected, evidence.t_obs) == (16, 16, 0)
    assert statistics.adjusted_p_value == 1 / 10001
    assert statistics.verdict.status == "beats_placebo_unprofitable"


def test_splitting_an_exit_into_ten_fills_keeps_one_draw_and_verdict() -> None:
    cohort = wallet_cohort([[1, 1, 1, 2]] * 16 + [[1] * 4] * 16)
    mints = dict.fromkeys(cohort.pool_ids, "base")
    buy = swap(10, 10)
    single = match_rounds(cohort, [buy, swap(610, 10, buy=False)], mints)
    split = match_rounds(cohort, [buy, *(swap(t, 1, buy=False) for t in range(610, 620))], mints)
    first, second = [audit_rounds(cohort, matches, "wallet") for matches in (single, split)]
    assert first.used == second.used == 1
    assert {portion.lot_id for portion in split.rounds} == {single.rounds[0].lot_id}
    assert first.t_obs == second.t_obs
    assert first.histogram == second.histogram
    assert wallet_statistics(first, 1) == wallet_statistics(second, 1)
    assert wallet_statistics(second, 1).verdict.status == "inconclusive"


def test_same_slot_unordered_buy_sell_is_ambiguous_in_either_response_order() -> None:
    cohort = wallet_cohort([[1] * 5])
    mints = dict.fromkeys(cohort.pool_ids, "base")
    trades = [swap(310, 1), replace(swap(310, 1, buy=False), tx_hash="other")]
    for order in (trades, trades[::-1]):
        matched = match_rounds(cohort, order, mints)
        assert matched.ambiguous_matches == 1
        assert not matched.rounds


def test_same_slot_sell_against_older_inventory_is_unambiguous() -> None:
    cohort = wallet_cohort([[1] * 5])
    mints = dict.fromkeys(cohort.pool_ids, "base")
    trades = [swap(10, 1), swap(310, 1), replace(swap(310, 1, buy=False), tx_hash="other")]
    matched = match_rounds(cohort, trades, mints)
    assert matched.ambiguous_matches == 0
    assert [(portion.entry_bar, portion.exit_bar) for portion in matched.rounds] == [(1, 2)]


def test_simultaneous_buys_are_ambiguous_when_fifo_assigns_distinct_exit_bars() -> None:
    cohort = wallet_cohort([[1] * 6])
    mints = dict.fromkeys(cohort.pool_ids, "base")
    buys = [swap(10, 1), replace(swap(10, 1), tx_hash="other")]
    matches = match_rounds(cohort, [*buys, swap(610, 1, buy=False), swap(910, 1, buy=False)], mints)
    assert not matches.rounds
    assert matches.ambiguous_matches
    same_bar = match_rounds(cohort, [*buys, swap(610, 1, buy=False), swap(611, 1, buy=False)], mints)
    assert same_bar.ambiguous_matches == 0
    assert len(same_bar.rounds) == len(buys)


def test_execution_quality_requires_a_verified_fee_basis() -> None:
    cohort = wallet_cohort([[1] * 4])
    mints = dict.fromkeys(cohort.pool_ids, "base")
    matches = match_rounds(cohort, [swap(10, 1), swap(610, 1, buy=False)], mints)
    evidence = audit_rounds(cohort, matches, "wallet", replicates=32)
    assert evidence.used == 1
    assert evidence.execution_quality is None
    assert evidence.execution_status == "unverified (fee basis unknown)"


def test_settlement_weights_open_units_in_the_original_buy_lot() -> None:
    cohort = wallet_cohort([[1, 1, 1.5, 1, 0.5]] * 10)
    mints = dict.fromkeys(cohort.pool_ids, "base")
    matched = match_rounds(cohort, [swap(10, 4), swap(310, 3, buy=False)], mints)
    evidence = audit_rounds(cohort, matched, "wallet", replicates=32, settle_at_cutoff=True)
    assert matched.censored == evidence.used == 1
    assert matched.settlements[0].lot_id == matched.rounds[0].lot_id
    assert evidence.t_obs == fsum((0.75 * _scalar_return(1, 1.5), 0.25 * _scalar_return(1, 0.5)))


def test_order_dependent_open_exposure_cannot_confirm_cutoff_settlement() -> None:
    cohort = wallet_cohort([[1] * 5])
    trades = [swap(310, 1), replace(swap(310, 1, buy=False), tx_hash="other")]
    matched = match_rounds(cohort, trades, dict.fromkeys(cohort.pool_ids, "base"))
    evidence = audit_rounds(cohort, matched, "wallet", replicates=32, settle_at_cutoff=True)
    assert evidence.unpriced_settlements == 1


def test_last_bar_sale_with_missing_cutoff_price_counts_as_unpriced_settlement() -> None:
    tradeable = np.ones((1, 4), dtype=bool)
    tradeable[0, -1] = False
    cohort = wallet_cohort([[1] * 4], tradeable=tradeable)
    trades = [swap(10, 1), swap(910, 1, buy=False)]
    matched = match_rounds(cohort, trades, dict.fromkeys(cohort.pool_ids, "base"))
    evidence = audit_rounds(cohort, matched, "wallet", replicates=32, settle_at_cutoff=True)
    assert evidence.unpriced_settlements == 1
