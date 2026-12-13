import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from placebo.application.ports import BuyAmounts, BuyRead, BuyRequest
from placebo.application.use_cases import run_strategy as run_module
from placebo.application.use_cases.check_execution import check_execution
from placebo.application.use_cases.run_strategy import LoadedCohort, run_strategy, unjournaled_run_provenance
from placebo.domain.cohort.model import Cohort
from placebo.domain.engine.execution_check import TapeSolMatches
from placebo.domain.engine.outcomes import OutcomeTable, build
from placebo.domain.market.models import CursorPage, PoolRef, PoolSnapshot, Trade
from placebo.domain.semantics.reference_v1 import ReferenceResult
from placebo.domain.spec.model import Execution, Impact, StrategySpec
from placebo.domain.universe.migration import WSOL_MINT
from placebo.interfaces.run_output import run_document
from tests.application.use_cases.test_run_strategy import BUILD
from tests.unit.domain.semantics.test_reference_v1 import FLAT, _join_pools, make_cohort, make_spec

SOL_IN = 2.34567
BASE_MINT = "base-mint"
OTHER_MINT = "wrong-mint"
POOL_COUNT = 3
PAGE_SIZE = 300
SPEC = make_spec(
    notional_lamports=500_000_000,
    execution=Execution(125, 1500, Impact("cpmm_pool_open_k"), priority_fee_lamports=1_000_000),
)
FILLED_AT = datetime.fromtimestamp(600, UTC)


def _buy(timestamp: datetime, error_bp: float, block: int = 1) -> Trade:
    net = SOL_IN / 1.0125
    output = 100 * net / (100 + net) * (1 + error_bp / 10_000)
    return Trade(
        block,
        timestamp,
        "private-tx-hash",
        "private-wallet",
        "buy",
        0.0,
        from_token_address=WSOL_MINT,
        to_token_address=BASE_MINT,
        from_token_amount=Decimal(str(SOL_IN)),
        to_token_amount=Decimal(str(round(output, 8))),
    )


def _cohort(count: int) -> Cohort:
    pool = make_cohort(FLAT, None, *([FLAT] * 4), b0=10_000_000_000, decimals=8)
    return _join_pools([(f"pool-{idx}", 0, pool) for idx in range(count)])


class Tape:
    def __init__(
        self,
        windows: dict[tuple[str, str | None], CursorPage[Trade]],
        *,
        wsol_listed_as_base: bool = False,
        base_mint: str = BASE_MINT,
    ) -> None:
        self.windows = windows
        self.calls: list[tuple[str, str | None]] = []
        self.attempts = 0
        self.rpc_attempts = 0
        self.last_receipt_unix: float | None = None
        self.origins: dict[tuple[str, str | None], float | None] = {}
        self.wsol_listed_as_base = wsol_listed_as_base
        self.base_mint = base_mint

    def read_buy(self, request: BuyRequest) -> BuyAmounts:
        self.rpc_attempts += 1
        assert request.trade.to_token_amount is not None
        return BuyAmounts(
            round(SOL_IN * 10**9),
            round(SOL_IN / 1.0125 * 10**9),
            round(request.trade.to_token_amount * 10**request.base_decimals),
            2_000_000,
        )

    async def pools_multi(self, network: str, pools: Sequence[str]) -> tuple[PoolSnapshot, ...]:
        base, quote = (WSOL_MINT, self.base_mint) if self.wsol_listed_as_base else (self.base_mint, WSOL_MINT)
        return tuple(PoolSnapshot(PoolRef(network, pool, "pumpswap", base, quote, FILLED_AT)) for pool in pools)

    async def pool_trades_range(  # noqa: PLR0913
        self,
        network: str,
        pool: str,
        *,
        start: datetime,
        end: datetime,
        cursor: str | None = None,
        per_page: int | None = None,
        include_anomalous: bool = False,
        required_close: datetime | None = None,
    ) -> CursorPage[Trade]:
        assert network == "solana"
        assert start == FILLED_AT
        assert end == start + timedelta(seconds=299)
        assert required_close == start + timedelta(seconds=300)
        assert per_page == PAGE_SIZE
        assert include_anomalous
        self.last_receipt_unix = self.origins.get((pool, cursor), start.timestamp() + 300)
        self.calls.append((pool, cursor))
        self.attempts += 1
        return self.windows.get((pool, cursor), CursorPage(()))


def test_measure_gross_and_curve_error_on_first_buy() -> None:
    late = FILLED_AT + timedelta(seconds=42)
    buyer = _buy(FILLED_AT, 50)
    sell = Trade(0, FILLED_AT, "sig", "maker", "sell", 0.0, from_token_address=BASE_MINT, to_token_address=WSOL_MINT)
    tape = Tape(
        {
            ("pool-0", None): CursorPage((_buy(late, 400),), "next"),
            ("pool-0", "next"): CursorPage((sell, _buy(FILLED_AT, 900, block=2), buyer)),
            ("pool-1", None): CursorPage((_buy(FILLED_AT, 0),)),
            ("pool-2", None): CursorPage((sell, _buy(FILLED_AT + timedelta(seconds=300), 500))),
        }
    )
    report = asyncio.run(check_execution(SPEC, _cohort(3), tape, sample=50, seed=0, rpc=tape))
    assert tape.calls == [("pool-0", None), ("pool-0", "next"), ("pool-1", None), ("pool-2", None)]
    assert report.coingecko_http_attempts == len(tape.calls)
    first, second, missing = report.rows
    assert (first.pool_id, first.fill_bar_time) == ("pool-0", 600)
    assert first.gross_price_error_bp == pytest.approx(50, abs=0.0001)
    assert first.curve_price_error_bp == pytest.approx(50, abs=0.0001)
    assert second.gross_price_error_bp == pytest.approx(0, abs=0.0001)
    assert second.curve_price_error_bp == pytest.approx(0, abs=0.0001)
    assert (missing.status, missing.gross_price_error_bp, missing.curve_price_error_bp) == ("no_tape", None, None)
    assert report.rpc_http_attempts == report.summary.n_verified
    assert (report.summary.n_sampled, report.summary.n_verified) == (3, 2)
    assert report.summary.coverage == 2 / 3
    assert report.summary.gross_price_error_bp is not None
    assert report.summary.gross_price_error_bp.p90_abs_bp == pytest.approx(50, abs=0.0001)


def test_sampling_is_seeded_and_zero_verified_has_no_statistics() -> None:
    data = _cohort(9)
    sample_size = 4

    def sampled(seed: int) -> tuple[str, ...]:
        tape = Tape({})
        report = asyncio.run(check_execution(SPEC, data, tape, sample=sample_size, seed=seed, rpc=tape))
        assert report.summary.n_sampled == sample_size
        assert report.summary.n_verified == report.summary.coverage == 0
        assert report.summary.gross_price_error_bp is None
        assert report.summary.curve_price_error_bp is None
        return tuple(row.pool_id for row in report.rows)

    assert sampled(12) == sampled(12)
    assert sampled(12) != sampled(13)


@pytest.mark.parametrize("origin", [899, None, float("nan")])
@pytest.mark.parametrize("stale_first_page", [False, True])
def test_each_tape_page_requires_origin_after_close(origin: float | None, stale_first_page: bool) -> None:
    tape = Tape({("pool-0", None): CursorPage((), "next")})
    tape.origins[("pool-0", None if stale_first_page else "next")] = origin
    report = asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape))
    assert report.rows[0].status == "incomplete"
    assert report.summary.n_incomplete == 1


@pytest.mark.parametrize("cursor", [None, "again"])
def test_incomplete_pagination_cannot_be_published_as_no_tape(cursor: str | None) -> None:
    tape = Tape({("pool-0", None): CursorPage((), cursor, cursor_known=cursor is not None)})
    if cursor:
        tape.windows[("pool-0", cursor)] = CursorPage((), cursor)
    report = asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape))
    assert report.rows[0].status == "incomplete"
    assert report.summary.n_incomplete == 1
    assert report.summary.n_verified == 0


@pytest.mark.parametrize("wsol_listed_as_base", [False, True])
def test_first_buy_uses_the_pool_mints_in_either_listing_orientation(wsol_listed_as_base: bool) -> None:
    buy = replace(_buy(FILLED_AT, 50, block=2), kind="sell" if wsol_listed_as_base else "buy")
    unrelated = replace(_buy(FILLED_AT, 500), to_token_address=OTHER_MINT)
    tape = Tape({("pool-0", None): CursorPage((unrelated, buy))}, wsol_listed_as_base=wsol_listed_as_base)
    report = asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape))
    assert report.summary.n_verified == 1
    assert report.rows[0].gross_price_error_bp == pytest.approx(50, abs=0.0001)


@pytest.mark.parametrize("reverse", [False, True])
def test_same_slot_first_buy_is_ambiguous_across_pages(reverse: bool) -> None:
    buys = [_buy(FILLED_AT, 0), replace(_buy(FILLED_AT, 500), tx_hash="second-swap")]
    if reverse:
        buys.reverse()
    tape = Tape({("pool-0", None): CursorPage((buys[0],), "next"), ("pool-0", "next"): CursorPage((buys[1],))})
    report = asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape))
    assert report.rows[0].status == "ambiguous"
    assert report.summary.n_ambiguous == 1
    assert report.summary.n_verified == 0


@pytest.mark.parametrize(
    ("offset", "include_buy", "expected"),
    [(-30, True, "incomplete"), (0, True, "incomplete"), (30, True, "verified"), (-30, False, "incomplete")],
)
def test_missing_counter_mint_cannot_hide_the_first_buy(offset: int, include_buy: bool, expected: str) -> None:
    later = FILLED_AT + timedelta(seconds=30)
    buy = _buy(later, 120)
    unresolved = replace(_buy(later + timedelta(seconds=offset), 0), to_token_address=None, tx_hash="unresolved-swap")
    tape = Tape(
        {
            ("pool-0", None): CursorPage((buy,) if include_buy else (), "next"),
            ("pool-0", "next"): CursorPage((unresolved,)),
        }
    )
    report = asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape))
    assert report.rows[0].status == expected


def test_repeated_tape_row_does_not_create_a_tie() -> None:
    buy = replace(_buy(FILLED_AT, 0), upstream_id="same-swap")
    tape = Tape({("pool-0", None): CursorPage((buy,), "next"), ("pool-0", "next"): CursorPage((buy,))})
    assert asyncio.run(check_execution(SPEC, _cohort(1), tape, rpc=tape)).summary.n_verified == 1


def test_reports_slippage_rejections_outside_the_sample() -> None:
    spec = replace(SPEC, exec=replace(SPEC.exec, max_entry_slippage_bp=1))
    tape = Tape({})
    report = asyncio.run(check_execution(spec, _cohort(3), tape, rpc=tape))
    assert report.summary.n_sampled == 0
    assert report.summary.n_slippage_rejected == POOL_COUNT
    assert report.summary.denominator == (
        "0 verified on-chain of 0 sampled model-accepted entries "
        "(3 entries rejected by the slippage limit were not sampled)"
    )


def test_ac3_check_keeps_outcomes_strategy_and_run_id_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    cohort = _cohort(3)
    tape = Tape({("pool-0", None): CursorPage((_buy(FILLED_AT, 0),))})
    evaluate = run_module.evaluate

    def offline_evaluation(spec: StrategySpec, data: Cohort, *, outcomes: OutcomeTable) -> ReferenceResult:
        assert spec is SPEC
        assert data is cohort
        assert isinstance(outcomes, OutcomeTable)
        return evaluate(spec, data, outcomes=outcomes)

    monkeypatch.setattr(run_module, "evaluate", offline_evaluation)

    def run() -> bytes:
        result = run_strategy(SPEC, "fixture", load_cohort=lambda _: LoadedCohort(cohort), build_info=lambda: BUILD)
        assert result.provenance.run_id == unjournaled_run_provenance(cohort, BUILD, SPEC).run_id
        return json.dumps(run_document(result), sort_keys=True).encode()

    before = run()
    outcomes_before = build(SPEC, cohort)._cells.tobytes()

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("execution check called placebo or ladder")

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "placebo_test", unexpected)
        patch.setattr(run_module, "honesty_ladder", unexpected)
        assert asyncio.run(check_execution(SPEC, cohort, tape, rpc=tape)).summary.n_verified == 1
    assert len(tape.calls) == len(cohort.pool_ids)
    assert run() == before
    assert build(SPEC, cohort)._cells.tobytes() == outcomes_before
    assert len(tape.calls) == len(cohort.pool_ids)


def test_bar_open_prediction_error_includes_a_sale_before_the_first_buy() -> None:
    sell = Trade(
        1,
        FILLED_AT,
        "earlier-sale",
        "maker",
        "sell",
        0.0,
        from_token_address=BASE_MINT,
        to_token_address=WSOL_MINT,
        from_token_amount=Decimal(25),
        to_token_amount=Decimal(20),
    )
    # The sale leaves 80 SOL and 125 tokens. A curve input of 1 SOL buys 125/81 tokens.
    buy = replace(
        _buy(FILLED_AT, 0, block=2),
        from_token_amount=Decimal(1),
        to_token_amount=Decimal(str(round(125 / 81, 8))),
    )
    spec = replace(SPEC, exec=replace(SPEC.exec, pool_fee_bp=0))
    tape = Tape({("pool-0", None): CursorPage((sell, buy))})
    rpc = Evidence({"pool-0": BuyAmounts(1_000_000_000, 1_000_000_000, 154_320_988, 0)})
    report = asyncio.run(check_execution(spec, _cohort(1), tape, rpc=rpc))
    for error in (report.rows[0].gross_price_error_bp, report.rows[0].curve_price_error_bp):
        assert error == pytest.approx((1.01 / 0.648 - 1) * 10_000, abs=0.0001)
    # A fee-free buy can match all three quantities.
    assert report.tape_sol_matches == TapeSolMatches(1, 1, 1, 0)


class Evidence:
    def __init__(self, results: dict[str, BuyRead]) -> None:
        self.results = results
        self.read_pools: list[str] = []

    @property
    def rpc_attempts(self) -> int:
        return len(self.read_pools) - self.read_pools.count("pool-7")

    def read_buy(self, request: BuyRequest) -> BuyRead:
        self.read_pools.append(request.pool_id)
        return self.results[request.pool_id]


def test_verifies_every_candidate_and_uses_chain_amounts_regardless_of_tape_sol() -> None:
    tokens = Decimal("0.99009901")
    tape_sizes = ["1.0065", "1.0000009", "1.002", "2.5", "1", "1", "1", "1"]
    buys = [replace(_buy(FILLED_AT, 0), from_token_amount=Decimal(size), to_token_amount=tokens) for size in tape_sizes]
    buys[6] = replace(buys[6], to_token_amount=tokens + Decimal("0.00000001"))
    tape = Tape({(f"pool-{i}", None): CursorPage((trade,)) for i, trade in enumerate(buys)})
    # Actual fees are 65 bp including 20 bp LP. The model still charges 125 bp.
    taken = BuyAmounts(1_006_500_000, 1_000_000_000, 99_009_901, 2_000_000)
    results: list[BuyRead] = [taken, taken, taken, taken, "unreadable", "undecodable", taken, "rpc_budget_exhausted"]
    rpc = Evidence({f"pool-{i}": result for i, result in enumerate(results)})
    report = asyncio.run(check_execution(SPEC, _cohort(len(buys)), tape, rpc=rpc))

    assert rpc.read_pools == [f"pool-{i}" for i in range(len(buys))]
    assert report.rpc_http_attempts == len(buys) - 1
    assert report.tape_sol_matches == TapeSolMatches(1, 1, 1, 1)
    assert [row.status for row in report.rows] == [
        "verified",
        "verified",
        "verified",
        "verified",
        "unreadable",
        "undecodable",
        "token_mismatch",
        "rpc_budget_exhausted",
    ]
    gross_net = 1.0065 / 1.0125
    gross_model_price = 1.0125 * (1 + gross_net / 100)
    gross_error = 10_000 * (gross_model_price / (1.0065 / float(tokens)) - 1)
    verified_count = 4
    for row in report.rows[:verified_count]:
        assert row.gross_price_error_bp == pytest.approx(gross_error)
        assert row.curve_price_error_bp == pytest.approx(0, abs=0.0001)
    for row in report.rows[verified_count:]:
        assert row.gross_price_error_bp is row.curve_price_error_bp is None
    summary = report.summary
    assert summary.n_verified == verified_count
    assert (summary.n_unreadable, summary.n_undecodable, summary.n_token_mismatch, summary.n_rpc_budget_exhausted) == (
        1,
        1,
        1,
        1,
    )
    assert summary.gross_price_error_bp is not None
    assert summary.gross_price_error_bp.median_abs_bp == pytest.approx(abs(gross_error))
