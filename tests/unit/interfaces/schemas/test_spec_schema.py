import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.spec.errors import SpecError
from placebo.domain.spec.model import StrategySpec
from placebo.interfaces.schemas.spec import StrategySpecSchema
from placebo.interfaces.spec_input import parse_spec_json
from placebo.interfaces.strict_json import loads

EXAMPLES = Path(__file__).resolve().parents[4] / "specs" / "examples"
NAME_LENGTH_LIMIT = 80


def test_json_schema_encodes_the_contract() -> None:
    schema = StrategySpecSchema.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["dsl"]["const"] == "placebo/v1"
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["name"]["maxLength"] == NAME_LENGTH_LIMIT
    assert "name" not in schema["required"]

    definitions = schema["$defs"]
    entry = definitions["EntrySchema"]["properties"]["all"]
    assert (entry["minItems"], entry["maxItems"]) == (1, 32)
    discriminator = entry["items"]["discriminator"]
    assert discriminator["propertyName"] == "f"
    assert set(discriminator["mapping"]) == {"age", "ret", "vol", "vol_ratio", "dd", "since_launch"}

    ratio = definitions[discriminator["mapping"]["vol_ratio"].split("/")[-1]]
    age = definitions[discriminator["mapping"]["age"].split("/")[-1]]
    assert set(ratio["required"]) == {"f", "n", "m", "op", "v"}
    assert set(age["properties"]) == {"f", "op", "v"}
    assert age["additionalProperties"] is False
    assert ratio["properties"]["n"]["minimum"] == 1
    assert ratio["properties"]["v"]["minimum"] == -(2**53 - 1)
    assert ratio["properties"]["v"]["maximum"] == 2**53 - 1

    execution = definitions["ExecutionSchema"]["properties"]
    assert execution["latency_bars"]["default"] == 1
    assert execution["latency_bars"]["minimum"] == 1
    assert execution["priority_fee_lamports"]["default"] == 0

    impact = definitions["ImpactSchema"]
    assert impact["type"] == "object"
    assert impact["additionalProperties"] is False
    assert set(impact["properties"]) == {"model"}
    assert impact["required"] == ["model"]
    assert impact["properties"]["model"]["const"] == "cpmm_pool_open_k"


@pytest.mark.parametrize("name", ["spike", "dip_buy", "launch_momentum", "control"])
def test_editor_schema_and_registration_parser_accept_examples(name: str) -> None:
    raw = (EXAMPLES / f"{name}.json").read_bytes()

    validated = StrategySpecSchema.model_validate(loads(raw))
    spec = parse_spec_json(raw)

    assert validated.dsl == spec.dsl
    assert [condition.f for condition in validated.entry.all] == [condition.f for condition in spec.entry.all]


def test_editor_schema_and_registration_parser_agree_on_optional_fields(spike_raw: dict[str, Any]) -> None:
    del spike_raw["name"]
    del spike_raw["exec"]["latency_bars"]
    del spike_raw["exec"]["priority_fee_lamports"]

    validated = StrategySpecSchema.model_validate(spike_raw)
    spec = parse_spec_json(json.dumps(spike_raw).encode())

    assert validated.exec.latency_bars == spec.exec.latency_bars == 1
    assert validated.exec.priority_fee_lamports == spec.exec.priority_fee_lamports == 0


@pytest.mark.parametrize(
    ("override", "path"),
    [
        ({"dsl": "other"}, "dsl"),
        ({"name": None}, "name"),
        ({"name": "a" * 81}, "name"),
        ({"extra": None}, '$["<unknown>"]'),
        ({"size": {"notional_lamports": True}}, "size.notional_lamports"),
        ({"size": {"notional_lamports": 1.0}}, "size.notional_lamports"),
        ({"size": {"notional_lamports": "1"}}, "size.notional_lamports"),
        ({"size": {"notional_lamports": -1}}, "size.notional_lamports"),
        ({"size": {"notional_lamports": 2**53}}, "size.notional_lamports"),
        ({"entry": {"all": []}}, "entry.all"),
        ({"entry": {"all": [{"f": "age", "op": "gte", "v": 6}] * 33}}, "entry.all"),
        ({"entry": {"all": [{"f": "unknown", "op": "gte", "v": 0}]}}, "entry.all[0].f"),
        ({"entry": {"all": [{"f": "vol_ratio", "op": "gte", "v": 0, "n": 1}]}}, "entry.all[0].m"),
        ({"entry": {"all": [{"f": "age", "op": "gte", "v": 0, "n": None}]}}, "entry.all[0].n"),
        ({"entry": {"all": [{"f": "ret", "op": "gte", "v": 0, "n": 1, "extra": 0}]}}, 'entry.all[0]["<unknown>"]'),
    ],
)
def test_editor_schema_matches_structural_rejections(
    spike_raw: dict[str, Any], override: dict[str, object], path: str
) -> None:
    invalid = {**spike_raw, **override}

    with pytest.raises(SpecError) as error:
        parse_spec_json(json.dumps(invalid).encode())
    assert error.value.path == path
    with pytest.raises(ValidationError):
        StrategySpecSchema.model_validate(invalid)


def test_editor_model_objects_cannot_enter_registration() -> None:
    schema = StrategySpecSchema.model_construct()

    with pytest.raises(SpecError, match="expected JSON bytes"):
        parse_spec_json(cast("bytes", schema))
    with pytest.raises(SpecError, match="expected StrategySpec"):
        spec_sha256(cast("StrategySpec", schema))
