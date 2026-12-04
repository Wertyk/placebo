from dataclasses import replace

import pytest

from placebo.domain.engine.execution_check import ErrorStatistics, error_statistics
from placebo.domain.engine.outcomes import build, buy_at_bar
from placebo.domain.semantics.reference_v1 import Trade
from placebo.domain.spec.model import Execution, Impact
from tests.unit.domain.semantics.test_reference_v1 import FLAT, make_cohort, make_spec


def test_p90_nearest_rank_and_signed_median() -> None:
    assert error_statistics(()) is None
    assert error_statistics((-100, -9, -8, -7, -6, -5, 4, 3, 2, 1)) == ErrorStatistics(5.5, 9.0, -5.5)
    assert error_statistics((50,)) == ErrorStatistics(50, 50, 50)


def test_given_size_prices_reuse_model_reserves_and_buy_fee() -> None:
    opening = 2.0
    cohort = make_cohort(FLAT, (opening, opening, 1.0), FLAT, FLAT, b0=1_200_000, decimals=4)
    spec = make_spec(execution=Execution(125, 1500, Impact("cpmm_pool_open_k"), priority_fee_lamports=1_000_000))
    settlement = build(spec, cohort).settlement(0, 0)
    assert isinstance(settlement, Trade)
    quote = buy_at_bar(spec, cohort, 0, settlement.entry_fill_bar, 1.0)
    assert quote.open_price == settlement.entry_open == opening
    assert quote.curve_price == settlement.entry_price
    assert quote.tokens == settlement.tokens
    assert quote.gross_price == 1.0 / settlement.tokens
    assert buy_at_bar(replace(spec, exec=replace(spec.exec, priority_fee_lamports=0)), cohort, 0, 1, 1.0) == quote
    # Quote a real-sized buy even though it would breach the strategy's slippage cap.
    assert buy_at_bar(spec, cohort, 0, 1, 30.0).gross_price > quote.gross_price
    with pytest.raises(ValueError, match="positive"):
        buy_at_bar(spec, cohort, 0, 1, 0)
