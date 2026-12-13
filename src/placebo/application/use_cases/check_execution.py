"""Compare bar-open model prices with the first in-bar buy in sampled entry bars."""

from asyncio import to_thread
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import batched
from math import isclose
from random import Random
from time import time
from typing import Literal

from placebo.application.market_origin import valid_response_origin
from placebo.application.ports import BuyAmounts, BuyEvidenceSource, BuyRequest, ExecutionTradeTape
from placebo.application.use_cases.run_strategy import strategy_fills
from placebo.domain.cohort.model import BAR_SECONDS, Cohort
from placebo.domain.engine.execution_check import (
    ExecutionSummary,
    SampleStatus,
    TapeSolMatches,
    price_error_bp,
    summarize_errors,
)
from placebo.domain.engine.outcomes import buy_at_bar
from placebo.domain.market.models import Trade, new_trades
from placebo.domain.spec.model import StrategySpec
from placebo.domain.universe.migration import WSOL_DECIMALS, WSOL_MINT

TRADE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/trades/range"
METRIC = "bar-open prediction error against the first in-bar buy, amounts verified on-chain"
SELECTION = (
    "Model-accepted fills, including entries later written off, are sorted by pool and fill bar "
    "and sampled without replacement using the seed."
)
METHOD = (
    f"{METRIC.capitalize()}. {SELECTION} "
    "Use the earliest WSOL-to-base buy by timestamp and block in the same half-open five-minute interval, "
    "including trades flagged anomalous. Exclude ambiguous first buys and incomplete tape reads. "
    "Trades between the bar open and the first buy, including sells, contribute to the error. "
    "Reconcile a finalized PumpSwap transaction for each candidate and require exact tape token agreement. "
    "The S9 candle open and opening product set reserves. Gross-basis pricing uses actual swap spend and includes "
    "the difference between the modeled pool fee (125 bp for the default spec) and the pool's actual fees. "
    "Swap spend includes curve input, LP, protocol and creator fees and excludes network and priority fees and rent. "
    "Curve-basis pricing matches the actual curve input to measure price-model error. "
    "Tape SOL matches are independent counts of verified samples at relative tolerance 1e-6. "
    "Error in bp is 10,000 times (model minus actual) divided by actual. P90 uses nearest rank."
)
_PAGE_SIZE = 300
POOL_METADATA_BATCH_SIZE = 50
_TOLERANCE = 1e-6
_LAMPORTS_PER_SOL = 10**WSOL_DECIMALS
type UnpricedStatus = Literal["no_tape", "ambiguous", "incomplete"]


@dataclass(frozen=True, slots=True)
class ExecutionRow:
    pool_id: str
    fill_bar_time: int
    status: SampleStatus
    gross_price_error_bp: float | None = None
    curve_price_error_bp: float | None = None


@dataclass(frozen=True, slots=True)
class ExecutionCheck:
    seed: int
    coingecko_http_attempts: int
    rpc_http_attempts: int
    rows: tuple[ExecutionRow, ...]
    summary: ExecutionSummary
    tape_sol_matches: TapeSolMatches


async def check_execution(  # noqa: PLR0913
    spec: StrategySpec,
    cohort: Cohort,
    ports: ExecutionTradeTape,
    sample: int = 50,
    seed: int = 0,
    *,
    rpc: BuyEvidenceSource,
    clock: Callable[[], float] = time,
) -> ExecutionCheck:
    """Sample filled entries without replacement and compare them separately from evaluation."""
    if type(sample) is not int or sample < 1:
        raise ValueError("sample must be a positive integer")
    cohort.provenance.require_current_coingecko(clock())
    _, strategy = strategy_fills(spec, cohort)
    entries = sorted(strategy.trades, key=lambda trade: (trade.pool_id, trade.entry_fill_bar))
    rng = Random(seed)  # noqa: S311 - reproducible statistical sampling
    sampled = [entries[index] for index in sorted(rng.sample(range(len(entries)), min(sample, len(entries))))]
    pool_rows = {pool: row for row, pool in enumerate(cohort.pool_ids)}
    attempts_before = ports.attempts
    rpc_before = rpc.rpc_attempts
    base_mints = await _pool_base_mints(ports, [entry.pool_id for entry in sampled])
    cohort.provenance.require_current_coingecko(clock())
    rows = []
    errors = []
    tape_matches: Counter[str] = Counter()
    for entry in sampled:
        pool, bar = entry.pool_id, entry.entry_fill_bar
        pool_row = pool_rows[pool]
        timestamp = cohort.t0_unix + BAR_SECONDS * (int(cohort.g0[pool_row]) + bar)
        base = base_mints.get(pool)
        if base is None:
            rows.append(ExecutionRow(pool, timestamp, "incomplete"))
            continue
        first = await _first_buy(ports, pool, base, datetime.fromtimestamp(timestamp, UTC))
        cohort.provenance.require_current_coingecko(clock())
        if not isinstance(first, Trade):
            rows.append(ExecutionRow(pool, timestamp, first))
            continue
        decimals = int(cohort.base_decimals[pool_row])
        read = await to_thread(rpc.read_buy, BuyRequest(pool, base, decimals, first))
        cohort.provenance.require_current_coingecko(clock())
        if isinstance(read, str):
            rows.append(ExecutionRow(pool, timestamp, read))
            continue
        tokens = Decimal(read.tokens_raw).scaleb(-decimals)
        tape_tokens = first.to_token_amount
        if tape_tokens is None or not tape_tokens.is_finite() or tape_tokens != tokens:
            rows.append(ExecutionRow(pool, timestamp, "token_mismatch"))
            continue
        gross, curve = _prediction_errors(spec, cohort, pool_row, bar, read, tokens=float(tokens))
        rows.append(ExecutionRow(pool, timestamp, "verified", gross, curve))
        errors.append((gross, curve))
        tape_matches.update(_matching_tape_sol(first.from_token_amount, read))
    summary = summarize_errors([row.status for row in rows], errors, strategy.slippage_rejected)
    return ExecutionCheck(
        seed,
        ports.attempts - attempts_before,
        rpc.rpc_attempts - rpc_before,
        tuple(rows),
        summary,
        TapeSolMatches(
            tape_matches["gross"], tape_matches["curve"], tape_matches["curve_plus_lp_fee"], tape_matches["none"]
        ),
    )


async def _pool_base_mints(tape: ExecutionTradeTape, pools: Sequence[str]) -> dict[str, str]:
    result = {}
    for batch in batched(pools, POOL_METADATA_BATCH_SIZE, strict=False):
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
    unresolved: tuple[datetime, int] | None = None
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
        buys = []
        for trade in page.items:
            if not start <= trade.block_timestamp < close:
                continue
            source, target = trade.from_token_address, trade.to_token_address
            if source == WSOL_MINT and target == base:
                buys.append(trade)
            elif source in (None, "", WSOL_MINT) and target in (None, "", base):
                order = _order(trade)
                unresolved = min(unresolved, order) if unresolved is not None else order
        for trade in new_trades(buys, seen_trades):
            if first is None or _order(trade) < _order(first):
                first, ambiguous = trade, False
            elif _order(trade) == _order(first):
                ambiguous = True
        if cursor is None:
            if unresolved is not None and (first is None or unresolved <= _order(first)):
                return "incomplete"
            if ambiguous:
                return "ambiguous"
            return first if first is not None else "no_tape"
        seen.add(cursor)


def _order(trade: Trade) -> tuple[datetime, int]:
    return trade.block_timestamp, trade.block_number


def _matching_tape_sol(tape_sol: Decimal | None, amounts: BuyAmounts) -> tuple[str, ...]:
    if tape_sol is None or not tape_sol.is_finite():
        return ("none",)
    size = float(tape_sol)
    quantities = (
        ("gross", amounts.gross_lamports),
        ("curve", amounts.curve_lamports),
        ("curve_plus_lp_fee", amounts.curve_lamports + amounts.lp_lamports),
    )
    return tuple(
        name for name, lamports in quantities if isclose(size, lamports / _LAMPORTS_PER_SOL, rel_tol=_TOLERANCE)
    ) or ("none",)


def _prediction_errors(  # noqa: PLR0913
    spec: StrategySpec, cohort: Cohort, pool: int, bar: int, amounts: BuyAmounts, *, tokens: float
) -> tuple[float, float]:
    gross_sol = amounts.gross_lamports / _LAMPORTS_PER_SOL
    curve_sol = amounts.curve_lamports / _LAMPORTS_PER_SOL
    gross = buy_at_bar(spec, cohort, pool, bar, gross_sol)
    curve = buy_at_bar(spec, cohort, pool, bar, curve_sol * (1 + spec.exec.pool_fee_bp / 10_000))
    return (
        price_error_bp(gross.gross_price, gross_sol / tokens),
        price_error_bp(curve.curve_price, curve_sol / tokens),
    )
