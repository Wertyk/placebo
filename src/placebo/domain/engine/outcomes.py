"""The S8-S13 outcome table R, indexed by cohort row and local decision age."""

from dataclasses import dataclass, field
from enum import IntEnum
from math import isfinite
from operator import index
from typing import Literal, Self, SupportsIndex

import numpy as np
from numpy.typing import NDArray

from placebo.domain.cohort.model import Cohort
from placebo.domain.engine.features import decision_width
from placebo.domain.semantics.reference_v1 import Trade
from placebo.domain.semantics.version import BASE_FEE_LAMPORTS
from placebo.domain.spec.model import Execution, Exit, Size, StrategySpec

_BP = 10_000
_LAMPORTS_PER_SOL = 1_000_000_000
_POOL_CHUNK = 32
_EXIT_COMPARISONS = 262_144
type Settlement = Trade | Literal["censored", "unfilled", "slippage_rejected"]
type _Indices = tuple[NDArray[np.int64], NDArray[np.int64]]


class Status(IntEnum):
    PADDING = 0
    CENSORED = 1
    UNFILLED = 2
    SLIPPAGE_REJECTED = 3
    STOP_LOSS = 4
    TAKE_PROFIT = 5
    TIME = 6
    WRITTEN_OFF = 7


_CELL_DTYPE = np.dtype(
    [
        ("status", np.uint8),
        ("net_pnl_sol", np.float64),
        ("entry_fill_bar", np.int64),
        ("exit_decision_bar", np.int64),
        ("exit_fill_bar", np.int64),
        ("entry_open", np.float64),
        ("entry_price", np.float64),
        ("tokens", np.float64),
        ("exit_open", np.float64),
        ("exit_price", np.float64),
        ("exit_fee_sol", np.float64),
    ],
    align=True,
)


@dataclass(frozen=True, slots=True)
class _Pricing:
    exit: Exit
    latency: int
    notional: float
    fee: float
    base_fee: float
    priority_fee: float
    network_fee: float
    net_input: float
    slippage_limit: float

    @property
    def censoring_horizon(self) -> int:
        return 2 * self.latency + self.exit.max_hold_bars

    @classmethod
    def from_spec(cls, spec: StrategySpec, multiplier: float) -> _Pricing:
        if not isfinite(multiplier) or multiplier < 0:
            raise ValueError("cost multiplier must be finite and nonnegative")
        execution = spec.exec
        notional = spec.size.notional_lamports / _LAMPORTS_PER_SOL
        fee = (execution.pool_fee_bp / _BP) * multiplier
        return cls(
            exit=spec.exit,
            latency=execution.latency_bars,
            notional=notional,
            fee=fee,
            base_fee=(BASE_FEE_LAMPORTS / _LAMPORTS_PER_SOL) * multiplier,
            priority_fee=(execution.priority_fee_lamports / _LAMPORTS_PER_SOL) * multiplier,
            network_fee=((BASE_FEE_LAMPORTS + execution.priority_fee_lamports) / _LAMPORTS_PER_SOL) * multiplier,
            net_input=_net_buy_input(notional, fee),
            slippage_limit=execution.max_entry_slippage_bp / _BP,
        )


@dataclass(frozen=True, slots=True, eq=False)
class OutcomeTable:
    """Immutable R. Status.PADDING is outside a row's observed ages.

    Read net_pnl_sol for vectorized sampling over uncensored cells. Use
    settlement(pool, age) for a single status or complete reference Trade.
    """

    cohort_fingerprint: str
    exit: Exit
    size: Size
    execution: Execution
    cost_multiplier: float
    _pool_ids: tuple[str, ...] = field(repr=False)
    _pricing: _Pricing = field(repr=False)
    _cells: NDArray[np.void] = field(repr=False)

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, _memo: dict[int, object]) -> Self:
        return self

    @property
    def status(self) -> NDArray[np.uint8]:
        return self._cells["status"]

    @property
    def net_pnl_sol(self) -> NDArray[np.float64]:
        """Net SOL at each observed age. Censored cells and padding use NaN."""
        return self._cells["net_pnl_sol"]

    def settlement(self, pool: SupportsIndex, age: SupportsIndex) -> Settlement:
        pool, age = index(pool), index(age)
        if not (0 <= pool < self._cells.shape[0] and 0 <= age < self._cells.shape[1]):
            raise IndexError("pool or decision age outside outcome table")
        return _settlement(self._cells[pool, age], self._pool_ids[pool], age, self._pricing)


def build(spec: StrategySpec, cohort: Cohort, cost_multiplier: float = 1.0) -> OutcomeTable:
    """Build R for all observed ages through max_age_bars, independent of entry rules.

    Scale the binary64 pool fee rate and both per-leg network fees by the finite
    nonnegative cost multiplier. For PnL, scale the combined network fee after
    adding the fees in integer lamports and converting to SOL. Multiplication by
    1.0 preserves the frozen operations. Impact, latency and slippage limits keep
    their spec values. Even above a 100% pool fee, use the same pricing formulas.
    """
    multiplier = float(cost_multiplier)
    pricing = _Pricing.from_spec(spec, multiplier)
    ages = np.arange(decision_width(spec, cohort), dtype=np.int64)
    grid = np.broadcast_to(ages, (len(cohort.pool_ids), len(ages)))
    cells = _build_cells(cohort, grid, pricing)
    immutable = np.frombuffer(cells.tobytes(), dtype=_CELL_DTYPE).reshape(cells.shape)
    return OutcomeTable(
        cohort.provenance.fingerprint, spec.exit, spec.size, spec.exec, multiplier, cohort.pool_ids, pricing, immutable
    )


def _settlement(cell: np.void, pool_id: str, age: int, pricing: _Pricing) -> Settlement:
    status = Status(cell["status"])
    if status == Status.PADDING:
        raise IndexError("decision age falls in cohort padding")
    if status == Status.CENSORED:
        return "censored"
    if status == Status.UNFILLED:
        return "unfilled"
    if status == Status.SLIPPAGE_REJECTED:
        return "slippage_rejected"

    outcome = {
        Status.STOP_LOSS: "stop_loss",
        Status.TAKE_PROFIT: "take_profit",
        Status.TIME: "time",
        Status.WRITTEN_OFF: "written_off",
    }[status]
    exit_bar = int(cell["exit_decision_bar"])
    sold = status != Status.WRITTEN_OFF
    return Trade(
        pool_id=pool_id,
        decision_bar=age,
        entry_fill_bar=int(cell["entry_fill_bar"]),
        exit_decision_bar=exit_bar if exit_bar >= 0 else None,
        exit_fill_bar=int(cell["exit_fill_bar"]) if sold else None,
        entry_open=float(cell["entry_open"]),
        entry_price=float(cell["entry_price"]),
        exit_open=float(cell["exit_open"]) if sold else None,
        exit_price=float(cell["exit_price"]) if sold else None,
        tokens=float(cell["tokens"]),
        entry_fee_sol=pricing.notional - pricing.net_input,
        exit_fee_sol=float(cell["exit_fee_sol"]) if sold else 0.0,
        entry_base_fee_sol=pricing.base_fee,
        exit_base_fee_sol=pricing.base_fee if sold else 0.0,
        entry_priority_fee_sol=pricing.priority_fee,
        exit_priority_fee_sol=pricing.priority_fee if sold else 0.0,
        net_pnl_sol=float(cell["net_pnl_sol"]),
        outcome=outcome,
    )


def _build_cells(cohort: Cohort, grid: NDArray[np.int64], pricing: _Pricing) -> NDArray[np.void]:
    """Settle a dense grid or just the column of first signal ages."""
    cells = np.zeros(grid.shape, dtype=_CELL_DTYPE)
    cells["net_pnl_sol"] = np.nan
    horizon = pricing.censoring_horizon
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, grid.shape[0], _POOL_CHUNK):
            chunk = slice(start, start + _POOL_CHUNK)
            ages = grid[chunk]
            lengths = cohort.n_bars[chunk, None]
            observed = (ages >= 0) & (ages < lengths)
            chunk_cells = cells[chunk]
            chunk_cells["status"][observed] = Status.CENSORED
            rows, columns = np.nonzero(observed & (ages < lengths - horizon))
            if rows.size:
                chunk_cells[rows, columns] = _execute(cohort, chunk, (rows, ages[rows, columns]), pricing)
    return cells


def _opening_products(cohort: Cohort, chunk: slice | NDArray[np.intp]) -> NDArray[np.float64]:
    # Python int division rounds each integer ratio just once, including int64 reserves above 2**53.
    return np.fromiter(
        (
            (int(q) / _LAMPORTS_PER_SOL) * (int(b) / 10 ** int(decimals))
            for q, b, decimals in zip(
                cohort.open_q0_lamports[chunk], cohort.open_b0_raw[chunk], cohort.base_decimals[chunk], strict=True
            )
        ),
        dtype=np.float64,
    )


def _reserves(
    product: NDArray[np.float64], opening: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    quote, base = _reserve_values(product, opening)
    if not np.all(_valid_reserves(quote, base)):
        raise ValueError("CPMM reserves must be finite and positive")
    return quote, base


def _reserve_values(
    product: NDArray[np.float64], opening: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.sqrt(product * opening), np.sqrt(product / opening)


def _valid_reserves(quote: NDArray[np.float64], base: NDArray[np.float64]) -> NDArray[np.bool_]:
    return np.isfinite(quote) & np.isfinite(base) & (quote > 0.0) & (base > 0.0)


def _net_buy_input(gross_sol: float, fee_rate: float) -> float:
    return gross_sol / (1.0 + fee_rate)


def _buy(
    opening: NDArray[np.float64], quote: NDArray[np.float64], base: NDArray[np.float64], net_input: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    total_quote = quote + net_input
    return base * net_input / total_quote, opening * total_quote / quote


@dataclass(frozen=True, slots=True)
class BuyQuote:
    open_price: float
    tokens: float
    curve_price: float
    gross_price: float


def buy_at_bar(spec: StrategySpec, cohort: Cohort, pool: int, bar: int, gross_sol: float) -> BuyQuote:
    """Price a positive gross SOL input at an observed candle open under S9 to S11.

    The quote includes the modeled pool fee in gross_price. Network fees and the
    strategy's entry-slippage gate do not apply to a quote for a trade that took place.
    """
    if not isfinite(gross_sol) or gross_sol <= 0.0:
        raise ValueError("buy size must be finite and positive")
    if not (0 <= pool < len(cohort.pool_ids) and 0 <= bar < cohort.n_bars[pool] and cohort.tradeable[pool, bar]):
        raise ValueError("buy quote requires a tradeable observed bar")
    product = _opening_products(cohort, slice(pool, pool + 1))
    opening = cohort.open[pool, bar : bar + 1]
    quote, base = _reserves(product, opening)
    net_input = _net_buy_input(gross_sol, spec.exec.pool_fee_bp / _BP)
    tokens, curve_price = _buy(opening, quote, base, net_input)
    received = float(tokens[0])
    if not isfinite(received) or received <= 0.0:
        raise ValueError("modeled buy must return finite positive tokens")
    return BuyQuote(float(opening[0]), received, float(curve_price[0]), gross_sol / received)


def round_returns_at_bars(
    spec: StrategySpec, cohort: Cohort, rows: NDArray[np.intp], entries: NDArray[np.int64], exits: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Price scheduled round trips at exact, prevalidated tradeable local bars."""
    pricing = _Pricing.from_spec(spec, 1.0)
    products = _opening_products(cohort, rows)
    opens = cohort.open[rows, entries]
    status = np.full(rows.shape, Status.UNFILLED, dtype=np.uint8)
    returns = np.zeros(rows.shape, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        quote, base = _reserve_values(products, opens)
        usable_entry = _valid_reserves(quote, base)
        slippage_ok = pricing.net_input / quote <= pricing.slippage_limit
        status[usable_entry & ~slippage_ok] = Status.SLIPPAGE_REJECTED
        exit_quote, exit_base = _reserve_values(products, cohort.open[rows, exits])
        fillable = usable_entry & slippage_ok & _valid_reserves(exit_quote, exit_base)
        trades = np.zeros(int(fillable.sum()), dtype=_CELL_DTYPE)
        trades["tokens"], entry_price = _buy(opens[fillable], quote[fillable], base[fillable], pricing.net_input)
        trades = _sell(cohort, (rows[fillable], exits[fillable]), products[fillable], trades, pricing)
        valid = (
            np.isfinite(trades["net_pnl_sol"])
            & np.isfinite(entry_price)
            & (entry_price > 0)
            & np.isfinite(trades["tokens"])
            & (trades["tokens"] > 0)
            & np.isfinite(trades["exit_price"])
            & (trades["exit_price"] > 0)
        )
        status[fillable] = np.where(valid, Status.TIME, Status.UNFILLED)
        returns[fillable] = np.where(valid, trades["net_pnl_sol"] / pricing.notional, 0)
    return returns, status


def _execute(cohort: Cohort, chunk: slice, candidates: _Indices, pricing: _Pricing) -> NDArray[np.void]:
    rows, ages = candidates
    width = int(cohort.n_bars[chunk].max())
    tradeable = cohort.tradeable[chunk, :width]
    open_bars = np.where(tradeable, np.arange(width, dtype=np.int64), width)
    next_open = np.minimum.accumulate(open_bars[:, ::-1], axis=1)[:, ::-1]
    entry_fill = next_open[rows, ages + pricing.latency]

    cells = np.zeros(ages.shape, dtype=_CELL_DTYPE)
    cells["status"] = Status.UNFILLED
    found = np.flatnonzero(entry_fill < width)
    entry_fill = entry_fill[found]
    rows = rows[found]
    global_rows = rows + chunk.start
    product = _opening_products(cohort, chunk)[rows]
    entry_open = cohort.open[global_rows, entry_fill]
    quote, base = _reserves(product, entry_open)

    accepted = pricing.net_input / quote <= pricing.slippage_limit
    cells["status"][found[~accepted]] = Status.SLIPPAGE_REJECTED
    filled = found[accepted]
    if not filled.size:
        return cells

    trades = cells[filled]
    trades["entry_fill_bar"] = entry_fill[accepted]
    trades["entry_open"] = entry_open[accepted]
    trades["tokens"], trades["entry_price"] = _buy(
        trades["entry_open"], quote[accepted], base[accepted], pricing.net_input
    )
    trade_rows = global_rows[accepted]
    exit_bar, status = _exit_decisions(
        cohort, (trade_rows, trades["entry_fill_bar"]), trades["entry_price"], pricing.exit
    )
    trades["exit_decision_bar"] = exit_bar

    earliest_exit = exit_bar + pricing.latency
    exit_fill = next_open[rows[accepted], np.minimum(earliest_exit, width - 1)]
    sold = np.flatnonzero((exit_bar >= 0) & (earliest_exit < width) & (exit_fill < width))
    trades["status"] = Status.WRITTEN_OFF
    trades["net_pnl_sol"] = -pricing.notional - pricing.network_fee
    trades["status"][sold] = status[sold]
    trades[sold] = _sell(cohort, (trade_rows[sold], exit_fill[sold]), product[accepted][sold], trades[sold], pricing)
    _validate_trades(trades, pricing)
    cells[filled] = trades
    return cells


def _sell(
    cohort: Cohort, fills: _Indices, product: NDArray[np.float64], trades: NDArray[np.void], pricing: _Pricing
) -> NDArray[np.void]:
    opening = cohort.open[fills]
    quote, base = _reserves(product, opening)
    tokens = trades["tokens"]
    gross = quote * tokens / (base + tokens)
    trades["exit_fill_bar"] = fills[1]
    trades["exit_open"] = opening
    trades["exit_price"] = np.divide(gross, tokens, out=opening.copy(), where=tokens != 0.0)
    trades["exit_fee_sol"] = gross * pricing.fee
    trades["net_pnl_sol"] = gross * (1.0 - pricing.fee) - pricing.notional - 2.0 * pricing.network_fee
    return trades


def _validate_trades(trades: NDArray[np.void], pricing: _Pricing) -> None:
    sold = trades["status"] != Status.WRITTEN_OFF
    entry_price = trades["entry_price"]
    exit_price = trades["exit_price"][sold]
    if not np.all(np.isfinite(entry_price) & (entry_price > 0.0)):
        raise ValueError("entry prices must be finite and positive")
    if not np.all(np.isfinite(exit_price) & (exit_price > 0.0)):
        raise ValueError("exit prices must be finite and positive")
    if not (
        np.all(np.isfinite(trades["net_pnl_sol"]))
        and np.all(np.isfinite(trades["tokens"]) & (trades["tokens"] >= 0.0))
        and np.all(np.isfinite(trades["exit_fee_sol"]) & (trades["exit_fee_sol"] >= 0.0))
        and isfinite(pricing.priority_fee)
    ):
        raise ValueError("trade amounts must be finite, and tokens and fees must be nonnegative")


def _exit_decisions(
    cohort: Cohort,
    entries: _Indices,
    entry_price: NDArray[np.float64],
    rule: Exit,
    *,
    include_entry_close: bool = True,
) -> _Indices:
    """Return the first close-based exit decision and its S12 classification."""
    rows, entry_bar = entries
    first_bar = entry_bar if include_entry_close else entry_bar + 1
    deadline = entry_bar + rule.max_hold_bars
    last_bar = np.minimum(deadline, cohort.n_bars[rows] - 1)
    n_offsets = int((last_bar - first_bar + 1).max(initial=0))
    offsets = np.arange(n_offsets, dtype=np.int64)
    stop = entry_price * (1.0 - rule.sl_bp / _BP)
    target = entry_price * (1.0 + rule.tp_bp / _BP)
    decisions = np.full(rows.shape, -1, dtype=np.int64)
    status = np.full(rows.shape, Status.WRITTEN_OFF, dtype=np.int64)

    batch_size = max(1, _EXIT_COMPARISONS // max(1, n_offsets))
    for start in range(0, rows.size, batch_size):
        batch = slice(start, start + batch_size)
        bars = first_bar[batch, None] + offsets
        closes = cohort.close[rows[batch, None], np.minimum(bars, last_bar[batch, None])]
        stops = closes <= stop[batch, None]
        targets = closes >= target[batch, None]
        hits = (stops | targets | (bars == deadline[batch, None])) & (bars <= last_bar[batch, None])
        first = hits.argmax(axis=1)
        batch_rows = np.arange(first.size)
        found = hits[batch_rows, first]
        decisions[batch] = np.where(found, first_bar[batch] + first, -1)
        status[batch] = np.where(
            found,
            np.where(
                stops[batch_rows, first],
                Status.STOP_LOSS,
                np.where(targets[batch_rows, first], Status.TAKE_PROFIT, Status.TIME),
            ),
            Status.WRITTEN_OFF,
        )
    return decisions, status
