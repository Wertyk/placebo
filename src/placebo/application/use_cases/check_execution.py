"""Compare bar-open model prices with the first in-bar buy in sampled entry bars."""

from asyncio import to_thread
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched
from math import isclose, isfinite
from random import Random
from typing import Literal

from placebo.application.market_origin import valid_response_origin
from placebo.application.ports import BuyAmounts, BuyCalibrationSource, BuyRequest, ExecutionTradeTape
from placebo.application.use_cases.run_strategy import strategy_fills
from placebo.domain.cohort.model import BAR_SECONDS, Cohort
from placebo.domain.engine.execution_check import (
    Calibration,
    ExecutionSummary,
    SampleStatus,
    TapeConvention,
    price_error_bp,
    summarize_errors,
)
from placebo.domain.engine.outcomes import buy_at_bar
from placebo.domain.market.models import Trade, new_trades
from placebo.domain.spec.model import StrategySpec
from placebo.domain.universe.migration import WSOL_DECIMALS, WSOL_MINT

TRADE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/trades/range"
METRIC = "bar-open prediction error against the first in-bar buy"
SELECTION = (
    "Model-accepted fills, including entries later written off, are sorted by pool and fill bar "
    "and sampled without replacement using the seed."
)
METHOD = (
    f"{METRIC.capitalize()}. {SELECTION} "
    "Use the earliest WSOL-to-base buy by timestamp and block in the same half-open five-minute interval, "
    "including trades flagged anomalous. Exclude ambiguous first buys and incomplete tape reads. "
    "Trades between the bar open and the first buy, including sells, contribute to the error. "
    "Match the tape SOL input and tokens received against finalized PumpSwap transactions before pricing. "
    "The S9 candle open and opening product set reserves. Use the calibrated SOL input convention on both sides, "
    "excluding network and priority fees and account rent. Price the tape size and a secondary 1 SOL gross quote. "
    "Error in bp is 10,000 times (model minus actual) divided by actual. P90 uses nearest rank."
)
DEFAULT_CALIBRATE = 5
_PAGE_SIZE = 300
_POOL_BATCH_SIZE = 50
_TOLERANCE = 1e-6
_LAMPORTS_PER_SOL = 10**WSOL_DECIMALS
type UnpricedStatus = Literal["no_tape", "ambiguous", "incomplete"]


@dataclass(frozen=True, slots=True)
class ExecutionRow:
    pool_id: str
    fill_bar_time: int
    status: SampleStatus
    tape_size_sol: float | None = None
    bar_open_vs_first_in_bar_buy_error_bp: float | None = None
    one_sol_bar_open_vs_first_in_bar_buy_error_bp: float | None = None


@dataclass(frozen=True, slots=True)
class ExecutionCheck:
    seed: int
    coingecko_http_attempts: int
    rows: tuple[ExecutionRow, ...]
    summary: ExecutionSummary
    calibration: Calibration


@dataclass(frozen=True, slots=True)
class _Sample:
    row: ExecutionRow
    pool_index: int
    bar_index: int
    buy: BuyRequest | None = None


async def check_execution(  # noqa: PLR0913
    spec: StrategySpec,
    cohort: Cohort,
    ports: ExecutionTradeTape,
    sample: int = 50,
    seed: int = 0,
    *,
    rpc: BuyCalibrationSource,
    calibrate: int = DEFAULT_CALIBRATE,
) -> ExecutionCheck:
    """Sample filled entries without replacement and compare them separately from evaluation."""
    if type(sample) is not int or sample < 1:
        raise ValueError("sample must be a positive integer")
    if type(calibrate) is not int or not 1 <= calibrate <= DEFAULT_CALIBRATE:
        raise ValueError(f"calibrate must be between 1 and {DEFAULT_CALIBRATE}")
    _, strategy = strategy_fills(spec, cohort)
    entries = sorted(strategy.trades, key=lambda trade: (trade.pool_id, trade.entry_fill_bar))
    rng = Random(seed)  # noqa: S311 - reproducible statistical sampling
    sampled = [entries[index] for index in sorted(rng.sample(range(len(entries)), min(sample, len(entries))))]
    pool_rows = {pool: row for row, pool in enumerate(cohort.pool_ids)}
    attempts_before = ports.attempts
    base_mints = await _pool_base_mints(ports, [entry.pool_id for entry in sampled])
    samples = []
    for entry in sampled:
        pool, bar = entry.pool_id, entry.entry_fill_bar
        pool_row = pool_rows[pool]
        timestamp = cohort.t0_unix + BAR_SECONDS * (int(cohort.g0[pool_row]) + bar)
        base = base_mints.get(pool)
        if base is None:
            samples.append(_Sample(ExecutionRow(pool, timestamp, "incomplete"), pool_row, bar))
            continue
        first = await _first_buy(ports, pool, base, datetime.fromtimestamp(timestamp, UTC))
        if isinstance(first, Trade):
            buy = BuyRequest(pool, base, int(cohort.base_decimals[pool_row]), first)
            if min(_tape_amounts(buy)) > 0:
                samples.append(_Sample(ExecutionRow(pool, timestamp, "unverified"), pool_row, bar, buy))
                continue
            first = "incomplete"
        samples.append(_Sample(ExecutionRow(pool, timestamp, first), pool_row, bar))

    calibration = await to_thread(_calibrate, rpc, samples, calibrate)
    rows = []
    errors = []
    for candidate in samples:
        row = candidate.row
        if calibration.convention is not None and candidate.buy is not None:
            size, tokens = _tape_amounts(candidate.buy)
            error, naive = _prediction_errors(spec, cohort, candidate, calibration.convention, size=size, tokens=tokens)
            row = ExecutionRow(row.pool_id, row.fill_bar_time, "verified", float(format(size, ".3g")), error, naive)
            errors.append((error, naive))
        rows.append(row)
    summary = summarize_errors([row.status for row in rows], errors, strategy.slippage_rejected)
    return ExecutionCheck(seed, ports.attempts - attempts_before, tuple(rows), summary, calibration)


async def _pool_base_mints(tape: ExecutionTradeTape, pools: Sequence[str]) -> dict[str, str]:
    result = {}
    for batch in batched(pools, _POOL_BATCH_SIZE, strict=False):
        for snapshot in await tape.pools_multi("solana", batch):
            ref = snapshot.ref
            if ref.address in batch and ref.dex_id == "pumpswap":
                base, quote = ref.base_token_address, ref.quote_token_address
                if base == WSOL_MINT:
                    base, quote = quote, base
                if quote == WSOL_MINT and base and base != WSOL_MINT:
                    result[ref.address] = base
    return result


async def _first_buy(tape: ExecutionTradeTape, pool: str, base: str, start: datetime) -> Trade | UnpricedStatus:
    close = start + timedelta(seconds=BAR_SECONDS)
    first: Trade | None = None
    ambiguous = False
    seen: set[str] = set()
    seen_trades: set[str | Trade] = set()
    cursor = None
    while True:
        page = await tape.pool_trades_range(
            "solana",
            pool,
            start=start,
            end=close - timedelta(seconds=1),
            cursor=cursor,
            per_page=_PAGE_SIZE,
            include_anomalous=True,
            required_close=close,
        )
        origin = valid_response_origin(tape.last_receipt_unix)
        cursor = page.next_cursor
        if origin is None or origin < close.timestamp() or not page.cursor_known or cursor in seen:
            return "incomplete"
        buys = (
            trade
            for trade in page.items
            if start <= trade.block_timestamp < close
            and trade.from_token_address == WSOL_MINT
            and trade.to_token_address == base
        )
        for trade in new_trades(buys, seen_trades):
            if first is None or _order(trade) < _order(first):
                first, ambiguous = trade, False
            elif _order(trade) == _order(first):
                ambiguous = True
        if cursor is None:
            if ambiguous:
                return "ambiguous"
            return first if first is not None else "no_tape"
        seen.add(cursor)


def _order(trade: Trade) -> tuple[datetime, int]:
    return trade.block_timestamp, trade.block_number


def _tape_amounts(buy: BuyRequest) -> tuple[float, float]:
    size, tokens = buy.trade.from_token_amount, buy.trade.to_token_amount
    if size is None or tokens is None or not isfinite(size) or not isfinite(tokens):
        return 0.0, 0.0
    return float(size), float(round(tokens, buy.base_decimals))


def _match(buy: BuyRequest, amounts: BuyAmounts | None) -> TapeConvention | None:
    size, tokens = _tape_amounts(buy)
    if (
        amounts is None
        or size <= 0
        or tokens <= 0
        or not isclose(tokens, amounts.tokens_raw / 10**buy.base_decimals, rel_tol=_TOLERANCE)
    ):
        return None
    gross = isclose(size, amounts.gross_lamports / _LAMPORTS_PER_SOL, rel_tol=_TOLERANCE)
    curve = isclose(size, amounts.curve_lamports / _LAMPORTS_PER_SOL, rel_tol=_TOLERANCE)
    if gross == curve:
        return None
    return "gross_wallet_spend" if gross else "curve_input"


def _calibrate(rpc: BuyCalibrationSource, samples: Sequence[_Sample], limit: int) -> Calibration:
    buys = [sample.buy for sample in samples if sample.buy is not None][:limit]
    results = [_match(buy, rpc.read_buy(buy)) for buy in buys]
    matched = [result for result in results if result is not None]
    convention = results[0] if results and all(result == results[0] for result in results) else None
    return Calibration(convention, len(matched), len(results))


def _prediction_errors(  # noqa: PLR0913
    spec: StrategySpec, cohort: Cohort, sample: _Sample, convention: TapeConvention, *, size: float, tokens: float
) -> tuple[float, float]:
    curve_basis = convention == "curve_input"
    model_input = size * (1 + spec.exec.pool_fee_bp / 10_000) if curve_basis else size
    model = buy_at_bar(spec, cohort, sample.pool_index, sample.bar_index, model_input)
    one_sol = buy_at_bar(spec, cohort, sample.pool_index, sample.bar_index, 1.0)
    actual = size / tokens
    return (
        price_error_bp(model.curve_price if curve_basis else model.gross_price, actual),
        price_error_bp(one_sol.curve_price if curve_basis else one_sol.gross_price, actual),
    )
