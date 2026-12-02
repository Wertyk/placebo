from typing import Any

import pytest

from placebo.domain.spec.errors import SpecError
from placebo.domain.spec.model import Condition, Impact
from placebo.domain.spec.normalize import parse_spec

INTEGER_PATHS = (
    "universe.max_age_bars",
    "entry.all[0].v",
    "entry.all[1].n",
    "entry.all[1].m",
    "exit.tp_bp",
    "exit.sl_bp",
    "exit.max_hold_bars",
    "size.notional_lamports",
    "exec.latency_bars",
    "exec.pool_fee_bp",
    "exec.priority_fee_lamports",
    "exec.max_entry_slippage_bp",
)

REQUIRED_PATHS = (
    "dsl",
    "universe",
    "universe.kind",
    "entry",
    "entry.all",
    "entry.all[0].f",
    "entry.all[0].op",
    "entry.all[2].n",
    "exit",
    "size",
    "exec",
    "exec.impact",
    "exec.impact.model",
    *(
        path
        for path in INTEGER_PATHS
        if not path.endswith(".m") and path not in {"exec.latency_bars", "exec.priority_fee_lamports"}
    ),
)


def _parent_and_key(raw: dict[str, Any], path: str) -> tuple[dict[str, Any], str]:
    *parents, key = path.replace("[", ".").replace("]", "").split(".")
    parent: Any = raw
    for part in parents:
        parent = parent[int(part)] if part.isdigit() else parent[part]
    return parent, key


@pytest.mark.parametrize("path", INTEGER_PATHS)
@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, -(2**53), 2**53])
def test_rejects_non_integers_and_unsafe_integers(spike_raw: dict[str, Any], path: str, value: object) -> None:
    parent, key = _parent_and_key(spike_raw, path)
    parent[key] = value

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    assert error.value.path == path
    assert error.value.message


@pytest.mark.parametrize("path", REQUIRED_PATHS)
def test_rejects_missing_required_field(spike_raw: dict[str, Any], path: str) -> None:
    parent, key = _parent_and_key(spike_raw, path)
    del parent[key]

    with pytest.raises(SpecError, match="required") as error:
        parse_spec(spike_raw)

    assert error.value.path == path


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("unexpected", True),
        ("dsl", "placebo/v0"),
        ("name", None),
        ("name", 12),
        ("name", "\ud800"),
        ("name", "a" * 81),
        ("universe", []),
        ("universe.unexpected", True),
        ("universe.kind", "all"),
        ("universe.max_age_bars", 0),
        ("entry", None),
        ("entry.unexpected", True),
        ("entry.all", {}),
        ("entry.all", []),
        ("entry.all", [{"f": "ret", "n": n, "op": "gte", "v": 0} for n in range(1, 10)]),
        ("entry.all", [{"f": "age", "op": "gte", "v": 6}] * 33),
        ("entry.all[0].unexpected", True),
        ("entry.all[0].f", "rsi"),
        ("entry.all[0].op", "gt"),
        ("entry.all[0].n", 1),
        ("entry.all[0].m", None),
        ("entry.all[1].n", 0),
        ("entry.all[1].m", -1),
        ("entry.all[2].m", 1),
        ("exit", []),
        ("exit.unexpected", True),
        ("exit.tp_bp", 0),
        ("exit.sl_bp", 0),
        ("exit.sl_bp", 10_001),
        ("exit.max_hold_bars", 0),
        ("size", []),
        ("size.unexpected", True),
        ("size.notional_lamports", 0),
        ("size.notional_lamports", -1),
        ("exec", []),
        ("exec.unexpected", True),
        ("exec.latency_bars", -1),
        ("exec.latency_bars", 0),
        ("exec.pool_fee_bp", -1),
        ("exec.pool_fee_bp", 10_001),
        ("exec.priority_fee_lamports", -1),
        ("exec.max_entry_slippage_bp", 0),
        ("exec.impact", []),
        ("exec.impact.unexpected", True),
        ("exec.impact.model", "cpmm_const_k"),
        ("exec.impact.model", "other"),
    ],
)
def test_rejects_invalid_values_with_paths(spike_raw: dict[str, Any], path: str, value: object) -> None:
    parent, key = _parent_and_key(spike_raw, path)
    parent[key] = value

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    expected_path = path
    if key == "unexpected":
        parent_path, _, _ = path.rpartition(".")
        expected_path = f'{parent_path or "$"}["<unknown>"]'
    assert error.value.path == expected_path
    assert str(error.value).startswith(expected_path)


def test_rejects_non_object_condition(spike_raw: dict[str, Any]) -> None:
    spike_raw["entry"]["all"][1] = None

    with pytest.raises(SpecError, match=r"entry\.all\[1\].*object"):
        parse_spec(spike_raw)


def test_requires_m_for_the_volume_ratio_condition(spike_raw: dict[str, Any]) -> None:
    index, condition = next(
        (i, condition) for i, condition in enumerate(spike_raw["entry"]["all"]) if condition["f"] == "vol_ratio"
    )
    del condition["m"]

    with pytest.raises(SpecError, match="required") as error:
        parse_spec(spike_raw)

    assert error.value.path == f"entry.all[{index}].m"


@pytest.mark.parametrize("with_explicit_max", [False, True])
def test_rejects_age_bounds_outside_the_universe(spike_raw: dict[str, Any], with_explicit_max: bool) -> None:
    spike_raw["universe"]["max_age_bars"] = 6
    spike_raw["entry"]["all"] = [{"f": "age", "op": "gte", "v": 7}]
    if with_explicit_max:
        spike_raw["entry"]["all"].append({"f": "age", "op": "lte", "v": 6})

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    assert error.value.path == "entry.all"
    assert error.value.message == "contradictory bounds for age() given universe.max_age_bars"


def test_rejects_contradictory_entry_bounds(spike_raw: dict[str, Any]) -> None:
    spike_raw["entry"]["all"] = [
        {"f": "vol_ratio", "n": 1, "m": 12, "op": "gte", "v": 3},
        {"f": "vol_ratio", "n": 1, "m": 12, "op": "lte", "v": 2},
    ]

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    assert error.value.path == "entry.all"
    assert error.value.message == "contradictory bounds for vol_ratio(1,12)"


def test_entry_limit_counts_normalized_conditions(spike_raw: dict[str, Any]) -> None:
    condition = {"f": "age", "op": "gte", "v": 6}
    spike_raw["entry"]["all"] = [condition] * 32

    spec = parse_spec(spike_raw)

    assert spec.entry.all == (Condition("age", "gte", 6),) * 32


@pytest.mark.parametrize("field", ["q0_lamports", "b0_raw"])
def test_rejects_removed_impact_reserve_fields(spike_raw: dict[str, Any], field: str) -> None:
    spike_raw["exec"]["impact"][field] = 0

    with pytest.raises(SpecError, match="unknown field") as error:
        parse_spec(spike_raw)

    assert error.value.path == 'exec.impact["<unknown>"]'


def test_unknown_field_with_punctuation_is_redacted(spike_raw: dict[str, Any]) -> None:
    spike_raw["exec"]["impact"]["extra.key"] = 0

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    assert error.value.path == 'exec.impact["<unknown>"]'


@pytest.mark.parametrize(
    ("condition", "parameter"),
    [
        ({"f": "vol"}, "n"),
        ({"f": "dd"}, "n"),
        ({"f": "vol_ratio", "m": 1}, "n"),
        ({"f": "since_launch", "n": 1}, "n"),
        ({"f": "since_launch", "m": 1}, "m"),
        ({"f": "vol", "n": 1, "m": 1}, "m"),
        ({"f": "dd", "n": 1, "m": 1}, "m"),
    ],
)
def test_feature_specific_parameter_errors(
    spike_raw: dict[str, Any], condition: dict[str, object], parameter: str
) -> None:
    spike_raw["entry"]["all"] = [{**condition, "op": "gte", "v": 0}]

    with pytest.raises(SpecError) as error:
        parse_spec(spike_raw)

    assert error.value.path == f"entry.all[0].{parameter}"


def test_accepts_all_features_and_inclusive_boundaries(spike_raw: dict[str, Any]) -> None:
    largest = 2**53 - 1
    max_basis_points = 10_000
    spike_raw["name"] = "🐈" * 80
    spike_raw["entry"]["all"] = [
        {"f": "age", "op": "gte", "v": 0},
        {"f": "ret", "n": 1, "op": "gte", "v": -largest},
        {"f": "vol", "n": largest, "op": "gte", "v": largest},
        {"f": "vol_ratio", "n": 1, "m": 1, "op": "gte", "v": 0},
        {"f": "dd", "n": 1, "op": "lte", "v": -400},
        {"f": "since_launch", "op": "lte", "v": 0},
        {"f": "age", "op": "lte", "v": 6},
        {"f": "age", "op": "gte", "v": 6},
    ]
    spike_raw["exit"] = {"tp_bp": largest, "sl_bp": max_basis_points, "max_hold_bars": 1}
    spike_raw["exec"].update(latency_bars=1, pool_fee_bp=max_basis_points, priority_fee_lamports=0)

    spec = parse_spec(spike_raw)

    assert spec.name == spike_raw["name"]
    assert spec.entry.all == (
        Condition(f="age", op="gte", v=0),
        Condition(f="ret", n=1, op="gte", v=-largest),
        Condition(f="vol", n=largest, op="gte", v=largest),
        Condition(f="vol_ratio", n=1, m=1, op="gte", v=0),
        Condition(f="dd", n=1, op="lte", v=-400),
        Condition(f="since_launch", op="lte", v=0),
        Condition(f="age", op="lte", v=6),
        Condition(f="age", op="gte", v=6),
    )
    assert spec.exit.sl_bp == spec.exec.pool_fee_bp == max_basis_points
    assert spec.exec.latency_bars == 1
    assert spec.exec.priority_fee_lamports == 0
    assert spec.exec.impact == Impact(model="cpmm_pool_open_k")
