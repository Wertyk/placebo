from collections.abc import Callable
from dataclasses import fields, replace
from typing import Any

import pytest

from placebo.domain.spec.canonical import canonical_bytes, spec_sha256
from placebo.domain.spec.errors import SpecError
from placebo.domain.spec.model import Condition, Size, StrategySpec
from placebo.domain.spec.normalize import parse_spec

AGE = Condition("age", "gte", 6)

INTEGER_FIELDS = (
    ("universe", "max_age_bars", "universe.max_age_bars"),
    ("ratio", "v", "v"),
    ("ratio", "n", "n"),
    ("ratio", "m", "m"),
    ("exit", "tp_bp", "exit.tp_bp"),
    ("exit", "sl_bp", "exit.sl_bp"),
    ("exit", "max_hold_bars", "exit.max_hold_bars"),
    ("size", "notional_lamports", "size.notional_lamports"),
    ("exec", "latency_bars", "exec.latency_bars"),
    ("exec", "pool_fee_bp", "exec.pool_fee_bp"),
    ("exec", "priority_fee_lamports", "exec.priority_fee_lamports"),
    ("exec", "max_entry_slippage_bp", "exec.max_entry_slippage_bp"),
)


class _IntSubclass(int):
    pass


@pytest.mark.parametrize(
    ("component", "field", "path", "value"),
    [
        *(
            (component, field, path, value)
            for component, field, path in INTEGER_FIELDS
            for value in (True, 1.0, "1", _IntSubclass(1), -(2**53), 2**53)
        ),
        ("spec", "dsl", "dsl", "placebo/v0"),
        ("spec", "name", "name", 42),
        ("spec", "name", "name", "\ud800"),
        ("spec", "name", "name", "x" * 81),
        ("spec", "universe", "universe", {}),
        ("spec", "entry", "entry", {}),
        ("spec", "exit", "exit", {}),
        ("spec", "size", "size", {}),
        ("spec", "exec", "exec", {}),
        ("universe", "kind", "universe.kind", "other"),
        ("universe", "max_age_bars", "universe.max_age_bars", 0),
        ("ratio", "f", "f", "rsi"),
        ("ratio", "op", "op", "gt"),
        ("ratio", "n", "n", None),
        ("ratio", "m", "m", None),
        ("ratio", "n", "n", 0),
        ("ratio", "m", "m", -1),
        ("age", "n", "n", 1),
        ("age", "m", "m", 1),
        ("ret", "n", "n", None),
        ("ret", "m", "m", 1),
        ("entry", "all", "entry.all", [AGE]),
        ("entry", "all", "entry.all", ()),
        ("entry", "all", "entry.all", (AGE,) * 33),
        ("entry", "all", "entry.all", (AGE, Condition("age", "lte", 5))),
        ("entry", "all", "entry.all[1]", (AGE, {"f": "age", "op": "gte", "v": 6})),
        ("exit", "tp_bp", "exit.tp_bp", 0),
        ("exit", "sl_bp", "exit.sl_bp", 0),
        ("exit", "sl_bp", "exit.sl_bp", 10_001),
        ("exit", "max_hold_bars", "exit.max_hold_bars", 0),
        ("size", "notional_lamports", "size.notional_lamports", -5),
        ("exec", "latency_bars", "exec.latency_bars", -1),
        ("exec", "latency_bars", "exec.latency_bars", 0),
        ("exec", "pool_fee_bp", "exec.pool_fee_bp", -1),
        ("exec", "pool_fee_bp", "exec.pool_fee_bp", 10_001),
        ("exec", "priority_fee_lamports", "exec.priority_fee_lamports", -1),
        ("exec", "max_entry_slippage_bp", "exec.max_entry_slippage_bp", 0),
        ("exec", "impact", "exec.impact", {}),
        ("impact", "model", "exec.impact.model", "cpmm_const_k"),
        ("impact", "model", "exec.impact.model", "other"),
    ],
)
def test_direct_construction_rejects_invalid_fields(
    spike_raw: dict[str, Any], component: str, field: str, path: str, value: object
) -> None:
    spec = parse_spec(spike_raw)
    conditions = {condition.f: condition for condition in spec.entry.all}
    sample = {
        "spec": spec,
        "universe": spec.universe,
        "entry": spec.entry,
        "age": conditions["age"],
        "ratio": conditions["vol_ratio"],
        "ret": conditions["ret"],
        "exit": spec.exit,
        "size": spec.size,
        "exec": spec.exec,
        "impact": spec.exec.impact,
    }[component]
    arguments = {item.name: getattr(sample, item.name) for item in fields(sample)}
    arguments[field] = value

    with pytest.raises(SpecError) as error:
        type(sample)(**arguments)

    assert error.value.path == path


class _UncheckedSpec(StrategySpec):
    def __post_init__(self) -> None:
        pass


@pytest.mark.parametrize("hash_function", [canonical_bytes, spec_sha256])
def test_hashing_rejects_a_spec_subclass_that_bypasses_validation(
    spike_raw: dict[str, Any], hash_function: Callable[[StrategySpec], bytes | str]
) -> None:
    spec = parse_spec(spike_raw)
    arguments = {item.name: getattr(spec, item.name) for item in fields(spec)}
    arguments["size"] = {"notional_lamports": -5}
    unchecked = _UncheckedSpec(**arguments)

    with pytest.raises(SpecError, match="expected StrategySpec") as error:
        hash_function(unchecked)

    assert error.value.path == "$"


@pytest.mark.parametrize("hash_function", [canonical_bytes, spec_sha256])
def test_hashing_revalidates_a_nested_value_restored_without_init(
    spike_raw: dict[str, Any], hash_function: Callable[[StrategySpec], bytes | str]
) -> None:
    restored: Any = object.__new__(Size)
    restored.__setstate__([-5])
    spec = replace(parse_spec(spike_raw), size=restored)

    with pytest.raises(SpecError) as error:
        hash_function(spec)

    assert error.value.path == "size.notional_lamports"
