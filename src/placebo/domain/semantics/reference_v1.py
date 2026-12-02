"""Scalar reference for SEMANTICS_v1.md. Bar indices in the result are pool-local."""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from typing import Literal

from placebo.domain.cohort.model import Cohort
from placebo.domain.semantics.version import BASE_FEE_LAMPORTS
from placebo.domain.spec.model import Condition, Exit, StrategySpec

_BP = 10_000
_LAMPORTS_PER_SOL = 1_000_000_000

type Outcome = Literal["stop_loss", "take_profit", "time", "written_off"]
type _Unfilled = Literal["unfilled", "slippage_rejected"]
type _Excluded = Literal["censored"] | _Unfilled


@dataclass(frozen=True, slots=True)
class Trade:
    """Candle-open references and pre-fee execution prices are SOL per token. Fees are SOL."""

    pool_id: str
    decision_bar: int
    entry_fill_bar: int
    exit_decision_bar: int | None
    exit_fill_bar: int | None
    entry_open: float
    entry_price: float
    exit_open: float | None
    exit_price: float | None
    tokens: float
    entry_fee_sol: float
    exit_fee_sol: float
    entry_base_fee_sol: float
    exit_base_fee_sol: float
    entry_priority_fee_sol: float
    exit_priority_fee_sol: float
    net_pnl_sol: float
    outcome: Outcome

    def __post_init__(self) -> None:
        if type(self.pool_id) is not str or not self.pool_id:
            raise ValueError("a trade requires a nonempty pool ID")
        if self.outcome not in ("stop_loss", "take_profit", "time", "written_off"):
            raise ValueError("invalid trade outcome")
        if (
            type(self.decision_bar) is not int
            or type(self.entry_fill_bar) is not int
            or not 0 <= self.decision_bar < self.entry_fill_bar
        ):
            raise ValueError("entry fill bar must follow the entry decision bar")
        if self.exit_decision_bar is not None and (
            type(self.exit_decision_bar) is not int or self.exit_decision_bar < self.entry_fill_bar
        ):
            raise ValueError("exit decision bar must be at or after the entry fill bar")
        if not all(isfinite(price) and price > 0.0 for price in (self.entry_open, self.entry_price)):
            raise ValueError("entry prices must be finite and positive")
        amounts = (
            self.tokens,
            self.entry_fee_sol,
            self.exit_fee_sol,
            self.entry_base_fee_sol,
            self.exit_base_fee_sol,
            self.entry_priority_fee_sol,
            self.exit_priority_fee_sol,
        )
        if not all(isfinite(amount) and amount >= 0.0 for amount in amounts) or not isfinite(self.net_pnl_sol):
            raise ValueError("trade amounts must be finite, and tokens and fees must be nonnegative")
        if self.outcome == "written_off":
            if any(value is not None for value in (self.exit_fill_bar, self.exit_open, self.exit_price)):
                raise ValueError("written-off trades cannot have exit fill details")
            if self.exit_fee_sol or self.exit_base_fee_sol or self.exit_priority_fee_sol:
                raise ValueError("written-off trades cannot have exit fees")
            return
        if (
            self.exit_decision_bar is None
            or type(self.exit_fill_bar) is not int
            or self.exit_fill_bar <= self.exit_decision_bar
        ):
            raise ValueError("exit fill bar must follow the exit decision bar")
        exit_prices = (self.exit_open, self.exit_price)
        if not all(price is not None and isfinite(price) and price > 0.0 for price in exit_prices):
            raise ValueError("exit prices must be finite and positive")


@dataclass(frozen=True, slots=True)
class Attempt:
    """An uncensored first decision and its settlement, including failed execution."""

    pool_id: str
    decision_bar: int
    global_decision_bar: int
    settlement: Trade | _Unfilled

    def __post_init__(self) -> None:
        if not self.pool_id or not 0 <= self.decision_bar <= self.global_decision_bar:
            raise ValueError("attempt requires a pool ID and valid local and global bars")
        if isinstance(self.settlement, Trade):
            if (self.pool_id, self.decision_bar) != (self.settlement.pool_id, self.settlement.decision_bar):
                raise ValueError("attempt and trade must refer to the same decision")
        elif self.settlement not in ("unfilled", "slippage_rejected"):
            raise ValueError("attempt without a trade must have a failed execution outcome")

    @property
    def net_pnl_sol(self) -> float:
        return self.settlement.net_pnl_sol if isinstance(self.settlement, Trade) else 0.0


@dataclass(frozen=True, slots=True)
class ReferenceResult:
    """Every entry decision has one classification. Written-offs are filled trades."""

    trades: tuple[Trade, ...]
    decisions: int
    filled: int
    unfilled: int
    slippage_rejected: int
    written_off: int
    censored: int
    attempts: tuple[Attempt, ...] = ()

    def __post_init__(self) -> None:
        counts = (self.decisions, self.filled, self.unfilled, self.slippage_rejected, self.written_off, self.censored)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("counters must be nonnegative integers")
        if self.decisions != self.filled + self.unfilled + self.slippage_rejected + self.censored:
            raise ValueError("decisions must equal the sum of their classifications")
        if type(self.trades) is not tuple or len(self.trades) != self.filled:
            raise ValueError("filled must equal the number of trades in the tuple")
        if len({trade.pool_id for trade in self.trades}) != self.filled:
            raise ValueError("only one trade per pool is allowed")
        if self.written_off != sum(trade.outcome == "written_off" for trade in self.trades):
            raise ValueError("written_off must equal the number of written-off trades")
        self._validate_attempts()

    def _validate_attempts(self) -> None:
        if type(self.attempts) is not tuple or len(self.attempts) != self.decisions - self.censored:
            raise ValueError("attempts must cover every uncensored decision")
        keys = [(attempt.global_decision_bar, attempt.pool_id) for attempt in self.attempts]
        if keys != sorted(keys) or len({pool for _, pool in keys}) != len(keys):
            raise ValueError("attempts must have unique pool IDs and follow global decision order")
        attempt_trades = {attempt.settlement for attempt in self.attempts if isinstance(attempt.settlement, Trade)}
        if attempt_trades != set(self.trades):
            raise ValueError("attempt settlements must cover the trade records")
        if sum(attempt.settlement == "unfilled" for attempt in self.attempts) != self.unfilled:
            raise ValueError("unfilled counter must match the attempt outcomes")
        if sum(attempt.settlement == "slippage_rejected" for attempt in self.attempts) != self.slippage_rejected:
            raise ValueError("slippage_rejected counter must match the attempt outcomes")

    @property
    def mean_pnl_sol(self) -> float | None:
        """Mean per uncensored attempt, including zero PnL for failed executions."""
        if not self.attempts:
            return None
        return fsum(attempt.net_pnl_sol for attempt in self.attempts) / len(self.attempts)


def _volume(cohort: Cohort, pool: int, t: int, n: int) -> float:
    # Use ordinary binary64 addition in chronological order, including for large windows.
    total = 0.0
    for bar in range(t - n + 1, t + 1):
        total += float(cohort.volume_usd[pool, bar])
    return total


def _feature(condition: Condition, cohort: Cohort, pool: int, t: int) -> float | None:  # noqa: PLR0911
    """Keep the formula and minimum history for each feature together."""
    feature, n, m = condition.f, condition.n, condition.m
    if feature == "age":
        return float(t)
    if feature == "since_launch":
        return _BP * (float(cohort.close[pool, t]) / float(cohort.open[pool, 0]) - 1.0)
    # The DSL enforces these window parameters when constructing the condition.
    if n is None:
        raise ValueError("missing feature window")
    if feature == "ret":
        if t < n:
            return None
        return _BP * (float(cohort.close[pool, t]) / float(cohort.close[pool, t - n]) - 1.0)
    if t < n - 1:
        return None
    if feature == "vol":
        return _volume(cohort, pool, t, n)
    if feature == "dd":
        peak = max(float(cohort.high[pool, bar]) for bar in range(t - n + 1, t + 1))
        return _BP * (float(cohort.close[pool, t]) / peak - 1.0)
    if m is None or t < m - 1:
        return None
    denominator = _volume(cohort, pool, t, m) / m
    if denominator == 0.0 or not isfinite(denominator):
        return None
    return _BP * ((_volume(cohort, pool, t, n) / n) / denominator)


def _matches(condition: Condition, cohort: Cohort, pool: int, t: int) -> bool:
    value = _feature(condition, cohort, pool, t)
    if value is None or not isfinite(value):
        return False
    threshold = float(condition.v)
    return value >= threshold if condition.op == "gte" else value <= threshold


def _entry_decision(spec: StrategySpec, cohort: Cohort, pool: int) -> int | None:
    end = min(int(cohort.n_bars[pool]), spec.universe.max_age_bars + 1)
    for t in range(end):
        if all(_matches(condition, cohort, pool, t) for condition in spec.entry.all):
            return t
    return None


def _next_open(cohort: Cohort, pool: int, earliest: int) -> int | None:
    for bar in range(earliest, int(cohort.n_bars[pool])):
        if cohort.tradeable[pool, bar]:
            return bar
    return None


def _reserves(product: float, reference_price: float) -> tuple[float, float]:
    # Candle open is a last-trade price proxy, so these are model reserves.
    quote = sqrt(product * reference_price)
    base = sqrt(product / reference_price)
    if not (isfinite(quote) and isfinite(base) and quote > 0.0 and base > 0.0):
        raise ValueError("CPMM reserves must be finite and positive")
    return quote, base


def _exit_decision(
    rule: Exit, cohort: Cohort, pool: int, entry_fill: int, entry_price: float
) -> tuple[int | None, Outcome]:
    stop = entry_price * (1.0 - rule.sl_bp / _BP)
    target = entry_price * (1.0 + rule.tp_bp / _BP)
    deadline = entry_fill + rule.max_hold_bars
    for bar in range(entry_fill, min(deadline + 1, int(cohort.n_bars[pool]))):
        close = float(cohort.close[pool, bar])
        if close <= stop:
            return bar, "stop_loss"
        if close >= target:
            return bar, "take_profit"
        if bar == deadline:
            return bar, "time"
    return None, "written_off"


def _execute_entry(spec: StrategySpec, cohort: Cohort, pool: int, t: int, notional_sol: float) -> Trade | _Excluded:
    latency = spec.exec.latency_bars
    if t + 2 * latency + spec.exit.max_hold_bars >= int(cohort.n_bars[pool]):
        return "censored"
    entry_fill = _next_open(cohort, pool, t + latency)
    if entry_fill is None:
        return "unfilled"

    product = (int(cohort.open_q0_lamports[pool]) / _LAMPORTS_PER_SOL) * (
        int(cohort.open_b0_raw[pool]) / 10 ** int(cohort.base_decimals[pool])
    )
    fee = spec.exec.pool_fee_bp / _BP
    base_fee = BASE_FEE_LAMPORTS / _LAMPORTS_PER_SOL
    priority = spec.exec.priority_fee_lamports / _LAMPORTS_PER_SOL
    network_fee = (BASE_FEE_LAMPORTS + spec.exec.priority_fee_lamports) / _LAMPORTS_PER_SOL
    entry_open = float(cohort.open[pool, entry_fill])
    quote, base = _reserves(product, entry_open)
    net_input = notional_sol / (1.0 + fee)
    if net_input / quote > spec.exec.max_entry_slippage_bp / _BP:
        return "slippage_rejected"
    tokens = base * net_input / (quote + net_input)
    entry_price = entry_open * (quote + net_input) / quote

    exit_bar, outcome = _exit_decision(spec.exit, cohort, pool, entry_fill, entry_price)
    exit_fill = None if exit_bar is None else _next_open(cohort, pool, exit_bar + latency)
    exit_open = exit_price = None
    exit_fee = exit_base_fee = exit_priority = 0.0
    if exit_fill is None:
        pnl = -notional_sol - network_fee
        outcome = "written_off"
    else:
        exit_open = float(cohort.open[pool, exit_fill])
        exit_quote, exit_base = _reserves(product, exit_open)
        gross = exit_quote * tokens / (exit_base + tokens)
        exit_price = gross / tokens if tokens else exit_open
        exit_fee = gross * fee
        exit_base_fee = base_fee
        exit_priority = priority
        pnl = gross * (1.0 - fee) - notional_sol - 2.0 * network_fee

    return Trade(
        pool_id=cohort.pool_ids[pool],
        decision_bar=t,
        entry_fill_bar=entry_fill,
        exit_decision_bar=exit_bar,
        exit_fill_bar=exit_fill,
        entry_open=entry_open,
        entry_price=entry_price,
        exit_open=exit_open,
        exit_price=exit_price,
        tokens=tokens,
        entry_fee_sol=notional_sol - net_input,
        exit_fee_sol=exit_fee,
        entry_base_fee_sol=base_fee,
        exit_base_fee_sol=exit_base_fee,
        entry_priority_fee_sol=priority,
        exit_priority_fee_sol=exit_priority,
        net_pnl_sol=pnl,
        outcome=outcome,
    )


def evaluate(spec: StrategySpec, cohort: Cohort) -> ReferenceResult:
    """Evaluate the first signal per pool, with trades in cohort row order."""
    trades: list[Trade] = []
    attempts: list[Attempt] = []
    decisions = written_off = 0
    excluded: dict[_Excluded, int] = {"censored": 0, "unfilled": 0, "slippage_rejected": 0}
    notional = spec.size.notional_lamports / _LAMPORTS_PER_SOL
    for pool in range(len(cohort.pool_ids)):
        t = _entry_decision(spec, cohort, pool)
        if t is None:
            continue
        decisions += 1
        result = _execute_entry(spec, cohort, pool, t, notional)
        if isinstance(result, Trade):
            trades.append(result)
            written_off += result.outcome == "written_off"
        else:
            excluded[result] += 1
        if result != "censored":
            attempts.append(Attempt(cohort.pool_ids[pool], t, int(cohort.g0[pool]) + t, result))

    attempts.sort(key=lambda attempt: (attempt.global_decision_bar, attempt.pool_id))
    return ReferenceResult(
        trades=tuple(trades),
        decisions=decisions,
        filled=len(trades),
        unfilled=excluded["unfilled"],
        slippage_rejected=excluded["slippage_rejected"],
        written_off=written_off,
        censored=excluded["censored"],
        attempts=tuple(attempts),
    )
