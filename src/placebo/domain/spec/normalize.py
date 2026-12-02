"""Validate placebo/v1 inputs and normalize them for canonical serialization.

The only execution defaults are latency_bars=1 and priority_fee_lamports=0.
Parsing fills both fields so every normalized spec carries explicit values.

Eligible decision ages are 0..universe.max_age_bars, inclusive. An empty
intersection with explicit age bounds is invalid. If every entry condition is
implied by this range, the canonical form uses age >= 0 to enter every eligible pool.
The 32-condition raw cap bounds the work performed before normalization.

Hash identity is a syntactic canonical form based on cheap bound reductions.
Cross-window dominance and general semantic equivalence are outside that form.
The placebo seed is independent of the spec hash. Equivalent rewrites with
distinct hashes share the seed and add trials to the journal, making the
multiple-testing correction stricter.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from placebo.domain.spec.errors import UNKNOWN_FIELD, SpecError, field_path
from placebo.domain.spec.model import (
    DSL_V1,
    FEATURES,
    OPERATORS,
    WINDOW_FEATURES,
    Condition,
    Entry,
    Execution,
    Exit,
    Impact,
    Size,
    StrategySpec,
    Universe,
    normalize_conditions,
    require_execution_pricing,
    require_integer,
    require_literal,
    require_name,
    require_parameter,
    require_raw_condition_count,
)


def _object(
    value: object, path: str, *, required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SpecError(path, "expected an object")
    allowed = set(required) | set(optional)
    for key in value:
        if not isinstance(key, str) or key not in allowed:
            raise SpecError(field_path(path, UNKNOWN_FIELD), "unknown field")
    for key in required:
        if key not in value:
            raise SpecError(field_path(path, key), "field is required")
    # Constructors validate the raw values after the object shape is checked.
    return cast("Mapping[str, Any]", value)


def _parse_universe(value: object) -> Universe:
    raw = _object(value, "universe", required=("kind", "max_age_bars"))
    return Universe(**raw)


def _parse_condition(value: object, path: str) -> Condition:
    raw = _object(value, path, required=("f", "op", "v"), optional=("n", "m"))
    feature = require_literal(raw["f"], field_path(path, "f"), FEATURES)
    return Condition(
        f=feature,
        op=require_literal(raw["op"], field_path(path, "op"), OPERATORS),
        v=require_integer(raw["v"], field_path(path, "v")),
        n=require_parameter(
            raw.get("n"), field_path(path, "n"), present="n" in raw, required=feature in WINDOW_FEATURES
        ),
        m=require_parameter(raw.get("m"), field_path(path, "m"), present="m" in raw, required=feature == "vol_ratio"),
    )


def _parse_entry(value: object) -> Entry:
    raw = _object(value, "entry", required=("all",))
    conditions = raw["all"]
    if not isinstance(conditions, list):
        raise SpecError("entry.all", "expected an array")
    require_raw_condition_count(len(conditions))
    return Entry(all=tuple(_parse_condition(condition, f"entry.all[{i}]") for i, condition in enumerate(conditions)))


def _parse_exit(value: object) -> Exit:
    raw = _object(value, "exit", required=("tp_bp", "sl_bp", "max_hold_bars"))
    return Exit(**raw)


def _parse_size(value: object) -> Size:
    raw = _object(value, "size", required=("notional_lamports",))
    return Size(**raw)


def _parse_impact(value: object) -> Impact:
    raw = _object(value, "exec.impact", required=("model",))
    return Impact(**raw)


def _parse_execution(value: object) -> Execution:
    raw = _object(
        value,
        "exec",
        required=("pool_fee_bp", "max_entry_slippage_bp", "impact"),
        optional=("latency_bars", "priority_fee_lamports"),
    )
    # Keep pricing errors ahead of errors in the nested impact object.
    require_execution_pricing(raw["pool_fee_bp"], raw["max_entry_slippage_bp"])
    fields = dict(raw)
    fields["impact"] = _parse_impact(raw["impact"])
    return Execution(**fields)


def parse_spec(raw: Mapping[str, object]) -> StrategySpec:
    """Validate a decoded JSON object and materialize execution defaults."""
    raw = _object(raw, "$", required=("dsl", "universe", "entry", "exit", "size", "exec"), optional=("name",))
    name = require_name(raw["name"]) if "name" in raw else None
    return StrategySpec(
        dsl=require_literal(raw["dsl"], "dsl", (DSL_V1,)),
        name=name,
        universe=_parse_universe(raw["universe"]),
        entry=_parse_entry(raw["entry"]),
        exit=_parse_exit(raw["exit"]),
        size=_parse_size(raw["size"]),
        exec=_parse_execution(raw["exec"]),
    )


def normalize(spec: StrategySpec) -> StrategySpec:
    """Revalidate the whole spec and retain the strongest bound for each feature and operator."""
    if type(spec) is not StrategySpec:
        raise SpecError("$", "expected StrategySpec")
    try:
        # Object restoration can bypass dataclass construction, including nested validation.
        spec.__post_init__()
        spec.universe.__post_init__()
        conditions = normalize_conditions(spec.entry.all, spec.universe.max_age_bars)
        spec.exit.__post_init__()
        spec.size.__post_init__()
        spec.exec.__post_init__()
        spec.exec.impact.__post_init__()
        return replace(spec, entry=Entry(all=conditions))
    except AttributeError as error:
        raise SpecError("$", "incomplete StrategySpec") from error
