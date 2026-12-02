import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from placebo.domain.spec.canonical import canonical_bytes, spec_sha256
from placebo.domain.spec.normalize import normalize, parse_spec
from placebo.interfaces.spec_input import parse_spec_json
from placebo.interfaces.strict_json import loads

EXAMPLES = Path(__file__).resolve().parents[4] / "specs" / "examples"
SAFE_MAX = 2**53 - 1
EXAMPLE_POOL_FEE_BP = 125


def _example(name: str) -> dict[str, Any]:
    raw = loads((EXAMPLES / f"{name}.json").read_bytes())
    assert isinstance(raw, dict)
    return raw


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("spike", "5c98b00f16a8ba735f7a61e1b803206815e0c193e0e33fafed0da53b33a708c8"),
        ("dip_buy", "3655781e437d27d15d27025ef76018638a592df6e071c367b6f3729f6f2ccb30"),
        ("launch_momentum", "c8d08b5c38cff46f7b4baefd109fce9efa94a9324124e5595ae93f4f30eb33f9"),
        ("control", "9a66302002b6076dcb483a6026ae4aa459cba7374a14999d58e6307bf8a03e00"),
    ],
)
def test_example_golden_hash(name: str, digest: str) -> None:
    spec = parse_spec_json((EXAMPLES / f"{name}.json").read_bytes())
    assert spec.exec.pool_fee_bp == EXAMPLE_POOL_FEE_BP
    assert spec_sha256(spec) == digest


def test_control_enters_at_exactly_age_six() -> None:
    conditions = normalize(parse_spec(_example("control"))).entry.all
    bounds = {(condition.f, condition.op): condition.v for condition in conditions}
    assert bounds == {("age", "gte"): 6, ("age", "lte"): 6}
    assert [age for age in (5, 6, 7) if bounds["age", "gte"] <= age <= bounds["age", "lte"]] == [6]


def test_unconditional_entry_has_a_single_canonical_condition(spike_raw: dict[str, Any]) -> None:
    max_age = spike_raw["universe"]["max_age_bars"]
    canonical_condition = {"f": "age", "op": "gte", "v": 0}
    spike_raw["entry"]["all"] = [canonical_condition]
    original = parse_spec(spike_raw)

    spike_raw["entry"]["all"] = [{"f": "age", "op": "lte", "v": max_age}]
    upper_only = parse_spec(spike_raw)
    spike_raw["entry"]["all"].append({"f": "age", "op": "gte", "v": -1})
    both_implied = parse_spec(spike_raw)
    wire = canonical_bytes(both_implied)
    reparsed = parse_spec_json(wire)

    assert json.loads(wire)["entry"]["all"] == [canonical_condition]
    assert canonical_bytes(reparsed) == wire
    assert spec_sha256(upper_only) == spec_sha256(original) == spec_sha256(reparsed)


@pytest.mark.parametrize(("operator", "threshold"), [("lte", 5), ("gte", 1)])
def test_universe_implied_age_bounds_do_not_change_the_hash(
    spike_raw: dict[str, Any], operator: str, threshold: int
) -> None:
    spike_raw["universe"]["max_age_bars"] = 6
    spike_raw["entry"]["all"] = [
        {"f": "age", "op": operator, "v": threshold},
        *({"f": "ret", "n": n, "op": "gte", "v": 0} for n in range(1, 8)),
    ]
    original = parse_spec(spike_raw)
    assert normalize(original).entry.all[0].v == threshold

    spike_raw["entry"]["all"].extend(
        {"f": "age", "op": bound_operator, "v": bound_threshold}
        for bound_operator, bound_threshold in (("gte", 0), ("gte", -1), ("lte", 6), ("lte", 7))
    )

    with_implied_bounds = parse_spec(spike_raw)
    assert canonical_bytes(with_implied_bounds) == canonical_bytes(original)
    assert spec_sha256(with_implied_bounds) == spec_sha256(original)


def test_normalization_materializes_defaults_and_deduplicates(spike_raw: dict[str, Any]) -> None:
    del spike_raw["exec"]["latency_bars"]
    del spike_raw["exec"]["priority_fee_lamports"]
    spike_raw["entry"]["all"].append(dict(spike_raw["entry"]["all"][0]))
    spec = parse_spec(spike_raw)

    normalized = normalize(spec)

    assert normalized == normalize(normalized)
    assert normalized.name == "grad-vol-spike"
    assert [condition.f for condition in spec.entry.all] == ["age", "vol_ratio", "ret", "age"]
    assert [condition.f for condition in normalized.entry.all] == ["age", "ret", "vol_ratio"]
    assert normalized.exec.latency_bars == 1
    assert normalized.exec.priority_fee_lamports == 0

    wire = canonical_bytes(spec)
    raw = json.loads(wire)
    assert "name" not in raw
    assert raw["exec"]["latency_bars"] == 1
    assert raw["exec"]["priority_fee_lamports"] == 0
    assert raw["exec"]["impact"] == {"model": "cpmm_pool_open_k"}
    assert raw["entry"]["all"][0] == {"f": "age", "op": "gte", "v": 3}
    assert raw["entry"]["all"][1] == {"f": "ret", "n": 1, "op": "gte", "v": 0}
    assert canonical_bytes(parse_spec({**raw, "name": "renamed"})) == wire
    assert spec_sha256(parse_spec(raw)) == spec_sha256(spec)


def test_sort_order_breaks_ties_at_every_field(spike_raw: dict[str, Any]) -> None:
    spike_raw["entry"]["all"] = [
        {"f": "vol_ratio", "n": 2, "m": 1, "op": "gte", "v": -1},
        {"f": "vol_ratio", "n": 1, "m": 2, "op": "gte", "v": 0},
        {"f": "vol_ratio", "n": 1, "m": 1, "op": "lte", "v": 1},
        {"f": "vol_ratio", "n": 1, "m": 1, "op": "gte", "v": 0},
        {"f": "vol_ratio", "n": 1, "m": 1, "op": "gte", "v": -1},
        {"f": "ret", "n": 3, "op": "gte", "v": 1},
    ]

    original = spike_raw["entry"]["all"]
    assert json.loads(canonical_bytes(parse_spec(spike_raw)))["entry"]["all"] == [original[i] for i in (5, 3, 2, 1, 0)]


@st.composite
def _conditions(draw: st.DrawFn) -> dict[str, str | int]:
    feature = draw(st.sampled_from(("age", "ret", "vol", "vol_ratio", "dd", "since_launch")))
    operator = draw(st.sampled_from(("gte", "lte")))
    # Age bounds admit age six. Other bounds admit zero for their respective feature.
    if feature == "age":
        thresholds = st.integers(1, 6) if operator == "gte" else st.integers(6, 287)
    else:
        thresholds = st.integers(-SAFE_MAX, 0) if operator == "gte" else st.integers(0, SAFE_MAX)
    condition: dict[str, str | int] = {"f": feature, "op": operator, "v": draw(thresholds)}
    if feature in {"ret", "vol", "vol_ratio", "dd"}:
        condition["n"] = draw(st.integers(1, SAFE_MAX))
    if feature == "vol_ratio":
        condition["m"] = draw(st.integers(1, SAFE_MAX))
    return condition


def _shuffle_keys(value: object, data: st.DataObject) -> object:
    if isinstance(value, dict):
        return {key: _shuffle_keys(value[key], data) for key in data.draw(st.permutations(tuple(value)))}
    if isinstance(value, list):
        return [_shuffle_keys(item, data) for item in value]
    return value


@given(st.lists(_conditions(), min_size=1, max_size=7), st.text(max_size=80), st.data())
def test_canonical_invariants(conditions: list[dict[str, str | int]], name: str, data: st.DataObject) -> None:
    raw = _example("spike")
    raw["entry"]["all"] = conditions
    original = parse_spec(raw)
    duplicates = data.draw(st.lists(st.sampled_from(conditions), min_size=1, max_size=8 - len(conditions)))
    raw["entry"]["all"] = data.draw(st.permutations(conditions + duplicates))
    raw["name"] = name
    shuffled = _shuffle_keys(raw, data)
    assert isinstance(shuffled, dict)

    wire = canonical_bytes(parse_spec(shuffled))

    assert wire == canonical_bytes(original)
    assert spec_sha256(parse_spec(shuffled)) == spec_sha256(original)
    assert wire.isascii()
    decoded = json.loads(wire.decode("ascii"))
    assert canonical_bytes(parse_spec(decoded)) == wire
    assert json.dumps(decoded, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8") == wire


@given(_conditions(), st.integers(-SAFE_MAX, SAFE_MAX), st.data())
def test_adding_a_weaker_bound_never_changes_canonical_bytes(
    condition: dict[str, str | int], threshold: int, data: st.DataObject
) -> None:
    raw = _example("control")
    if condition["f"] == "age":
        threshold = min(raw["universe"]["max_age_bars"], max(0, threshold))
    raw["entry"]["all"] = [condition | {"v": threshold}]
    original = canonical_bytes(parse_spec(raw))

    weaker_values = st.integers(-SAFE_MAX, threshold) if condition["op"] == "gte" else st.integers(threshold, SAFE_MAX)
    implied = condition | {"v": data.draw(weaker_values)}
    raw["entry"]["all"].append(implied)
    raw["entry"]["all"] = data.draw(st.permutations(raw["entry"]["all"]))

    assert canonical_bytes(parse_spec(raw)) == original
