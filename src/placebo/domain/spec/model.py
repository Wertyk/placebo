"""Immutable values for the placebo/v1 strategy DSL."""

from dataclasses import dataclass
from typing import Literal

from placebo.domain.spec.errors import SpecError, field_path

type Feature = Literal["age", "ret", "vol", "vol_ratio", "dd", "since_launch"]
type Operator = Literal["gte", "lte"]

DSL_V1: Literal["placebo/v1"] = "placebo/v1"
FEATURES: tuple[Feature, ...] = ("age", "ret", "vol", "vol_ratio", "dd", "since_launch")
OPERATORS: tuple[Operator, ...] = ("gte", "lte")
WINDOW_FEATURES = frozenset({"ret", "vol", "vol_ratio", "dd"})

MAX_SAFE_INTEGER = 2**53 - 1
MIN_CONDITIONS = 1
MAX_CONDITIONS = 8
MAX_RAW_CONDITIONS = 32
MAX_NAME_LENGTH = 80
DEFAULT_LATENCY_BARS = 1
DEFAULT_PRIORITY_FEE_LAMPORTS = 0


def require_integer(
    value: object, path: str, *, minimum: int = -MAX_SAFE_INTEGER, maximum: int = MAX_SAFE_INTEGER
) -> int:
    if type(value) is not int:
        raise SpecError(path, "expected an integer")
    if not minimum <= value <= maximum:
        raise SpecError(path, f"must be between {minimum} and {maximum}")
    return value


def require_literal[T: str](value: object, path: str, choices: tuple[T, ...]) -> T:
    for choice in choices:
        if type(value) is str and value == choice:
            return choice
    raise SpecError(path, f"expected one of {', '.join(choices)}")


def require_parameter(value: object, path: str, *, present: bool, required: bool) -> int | None:
    if present:
        if not required:
            raise SpecError(path, "parameter is not allowed for this feature")
        return require_integer(value, path, minimum=1)
    if required:
        raise SpecError(path, "parameter is required for this feature")
    return None


def require_raw_condition_count(count: int) -> None:
    if not MIN_CONDITIONS <= count <= MAX_RAW_CONDITIONS:
        raise SpecError(
            "entry.all", f"expected {MIN_CONDITIONS} to {MAX_RAW_CONDITIONS} conditions before normalization"
        )


def require_name(value: object) -> str:
    if type(value) is not str:
        raise SpecError("name", "expected a string")
    if len(value) > MAX_NAME_LENGTH:
        raise SpecError("name", f"expected at most {MAX_NAME_LENGTH} characters")
    if any("\ud800" <= character <= "\udfff" for character in value):
        raise SpecError("name", "expected Unicode scalar values")
    return value


def require_execution_pricing(pool_fee_bp: object, max_entry_slippage_bp: object) -> None:
    require_integer(pool_fee_bp, "exec.pool_fee_bp", minimum=0, maximum=10_000)
    require_integer(max_entry_slippage_bp, "exec.max_entry_slippage_bp", minimum=1)


def _require_type(value: object, expected: type, path: str) -> None:
    if type(value) is not expected:
        raise SpecError(path, f"expected {expected.__name__}")


@dataclass(frozen=True, slots=True)
class Universe:
    kind: Literal["pumpswap_graduates"]
    max_age_bars: int

    def __post_init__(self) -> None:
        require_literal(self.kind, "universe.kind", ("pumpswap_graduates",))
        require_integer(self.max_age_bars, "universe.max_age_bars", minimum=1)


@dataclass(frozen=True, slots=True)
class Condition:
    """Threshold units are bars for age, whole USD for vol, and basis points otherwise."""

    f: Feature
    op: Operator
    v: int
    n: int | None = None
    m: int | None = None

    def __post_init__(self) -> None:
        require_literal(self.f, "f", FEATURES)
        require_literal(self.op, "op", OPERATORS)
        require_integer(self.v, "v")
        require_parameter(self.n, "n", present=self.n is not None, required=self.f in WINDOW_FEATURES)
        require_parameter(self.m, "m", present=self.m is not None, required=self.f == "vol_ratio")


def _condition_key(condition: Condition) -> tuple[str, int, int, str, int]:
    # Window sizes are positive, so zero represents an absent parameter.
    return (condition.f, condition.n or 0, condition.m or 0, condition.op, condition.v)


def _reduce_conditions(conditions: tuple[Condition, ...], max_age_bars: int = MAX_SAFE_INTEGER) -> list[Condition]:
    _require_type(conditions, tuple, "entry.all")
    require_raw_condition_count(len(conditions))
    groups: dict[tuple[Feature, int | None, int | None], dict[Operator, Condition]] = {}
    for i, condition in enumerate(conditions):
        path = f"entry.all[{i}]"
        _require_type(condition, Condition, path)
        try:
            condition.__post_init__()
        except SpecError as error:
            raise SpecError(field_path(path, error.path), error.message) from error
        bounds = groups.setdefault((condition.f, condition.n, condition.m), {})
        current = bounds.get(condition.op)
        if current is None or (condition.v > current.v if condition.op == "gte" else condition.v < current.v):
            bounds[condition.op] = condition

    retained: list[Condition] = []
    for (feature, n, m), bounds in groups.items():
        lower = bounds.get("gte")
        upper = bounds.get("lte")
        if feature == "age":
            earliest = max(0, lower.v) if lower is not None else 0
            latest = min(max_age_bars, upper.v) if upper is not None else max_age_bars
            if earliest > latest:
                raise SpecError("entry.all", "contradictory bounds for age() given universe.max_age_bars")
        elif lower is not None and upper is not None and lower.v > upper.v:
            windows = ",".join(str(window) for window in (n, m) if window is not None)
            raise SpecError("entry.all", f"contradictory bounds for {feature}({windows})")
        retained.extend(bounds.values())
    return retained


def _is_effective(condition: Condition, max_age_bars: int) -> bool:
    if condition.f != "age":
        return True
    return condition.v > 0 if condition.op == "gte" else condition.v < max_age_bars


def normalize_conditions(conditions: tuple[Condition, ...], max_age_bars: int) -> tuple[Condition, ...]:
    require_integer(max_age_bars, "universe.max_age_bars", minimum=1)
    reduced = _reduce_conditions(conditions, max_age_bars)
    retained = [condition for condition in reduced if _is_effective(condition, max_age_bars)]
    if not retained:
        return (Condition("age", "gte", 0),)
    if len(retained) > MAX_CONDITIONS:
        raise SpecError("entry.all", f"expected {MIN_CONDITIONS} to {MAX_CONDITIONS} conditions after normalization")
    return tuple(sorted(retained, key=_condition_key))


@dataclass(frozen=True, slots=True)
class Entry:
    all: tuple[Condition, ...]

    def __post_init__(self) -> None:
        # StrategySpec checks the final count once the universe age range is known.
        _reduce_conditions(self.all)


@dataclass(frozen=True, slots=True)
class Exit:
    tp_bp: int
    sl_bp: int
    max_hold_bars: int

    def __post_init__(self) -> None:
        require_integer(self.tp_bp, "exit.tp_bp", minimum=1)
        require_integer(self.sl_bp, "exit.sl_bp", minimum=1, maximum=10_000)
        require_integer(self.max_hold_bars, "exit.max_hold_bars", minimum=1)


@dataclass(frozen=True, slots=True)
class Size:
    notional_lamports: int

    def __post_init__(self) -> None:
        require_integer(self.notional_lamports, "size.notional_lamports", minimum=1)


@dataclass(frozen=True, slots=True)
class Impact:
    """The impact model reads each pool's opening reserves from the cohort's on-chain migration data."""

    model: Literal["cpmm_pool_open_k"]

    def __post_init__(self) -> None:
        require_literal(self.model, "exec.impact.model", ("cpmm_pool_open_k",))


@dataclass(frozen=True, slots=True)
class Execution:
    pool_fee_bp: int
    max_entry_slippage_bp: int
    impact: Impact
    latency_bars: int = DEFAULT_LATENCY_BARS
    priority_fee_lamports: int = DEFAULT_PRIORITY_FEE_LAMPORTS

    def __post_init__(self) -> None:
        require_execution_pricing(self.pool_fee_bp, self.max_entry_slippage_bp)
        _require_type(self.impact, Impact, "exec.impact")
        require_integer(self.latency_bars, "exec.latency_bars", minimum=1)
        require_integer(self.priority_fee_lamports, "exec.priority_fee_lamports", minimum=0)


@dataclass(frozen=True, slots=True)
class StrategySpec:
    dsl: Literal["placebo/v1"]
    universe: Universe
    entry: Entry
    exit: Exit
    size: Size
    exec: Execution
    name: str | None = None

    def __post_init__(self) -> None:
        require_literal(self.dsl, "dsl", (DSL_V1,))
        if self.name is not None:
            require_name(self.name)
        _require_type(self.universe, Universe, "universe")
        _require_type(self.entry, Entry, "entry")
        _require_type(self.exit, Exit, "exit")
        _require_type(self.size, Size, "size")
        _require_type(self.exec, Execution, "exec")
        normalize_conditions(self.entry.all, self.universe.max_age_bars)
