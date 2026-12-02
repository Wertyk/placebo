import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import SecretStr

from placebo.infrastructure.coingecko.credentials import CredentialGuard
from placebo.infrastructure.coingecko.scrub import address_fingerprints, scrub_response, write_fixture

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "coingecko"


@given(st.one_of(st.integers(), st.floats(allow_nan=False, allow_infinity=False), st.text()))
def test_scrub_always_changes_strings_and_numbers(value: str | int | float) -> None:
    result, _ = scrub_response({"data": [value]})
    assert type(result["data"][0]) is type(value)
    assert result["data"][0] != value
    assert scrub_response({"data": [value]})[0] == result


def test_scrub_preserves_shape_and_links() -> None:
    address = "A" * 44
    attributes = {"address": address, "volume_in_usd": "0.001", "is_anomalous": False}
    source = {
        "data": [{"id": f"solana_{address}", "attributes": attributes}],
        "meta": {"next_cursor": "opaque+value", "base": {"name": None}},
    }
    result, denylist = scrub_response(source)
    entry = result["data"][0]
    fields = entry["attributes"]
    assert list(result) == list(source)
    assert list(fields) == list(attributes)
    assert entry["id"].endswith("_" + fields["address"])
    assert len(fields["address"]) == len(address)
    assert fields["address"] != address
    assert float(fields["volume_in_usd"]) != float(attributes["volume_in_usd"])
    assert isinstance(fields["is_anomalous"], bool)
    assert result["meta"]["next_cursor"] != "opaque+value"
    assert result["meta"]["base"]["name"] is None
    assert denylist
    assert address_fingerprints(result).isdisjoint(denylist)


def test_all_committed_fixtures_exclude_recorded_addresses() -> None:
    fixtures = sorted(FIXTURES.glob("*.json"))
    assert fixtures
    denylist: set[str] = set()
    for fixture in fixtures:
        denylist.update(fixture.with_suffix(".denylist").read_text().splitlines())
    assert denylist
    for fixture in fixtures:
        payload = json.loads(fixture.read_text())
        assert address_fingerprints(payload).isdisjoint(denylist), fixture.name


def test_synthetic_timestamps_and_flags_depend_on_shape_alone() -> None:
    def source(date: str, epoch: int, flagged: bool) -> dict[str, object]:
        return {
            "data": [
                {"attributes": {"block_timestamp": date, "is_anomalous": flagged}},
                {"attributes": {"block_timestamp": date, "is_anomalous": flagged}},
                {"attributes": {"ohlcv_list": [[epoch, 10.1, 22.2, 3.3, 5.5, 6.6]]}},
            ],
        }

    first, _ = scrub_response(source("2026-03-01T09:00:00Z", 1_779_926_400, True))
    other, _ = scrub_response(source("2025-08-03T22:15:00Z", 1_758_821_000, False))
    assert first == other
    assert first["data"][0]["attributes"]["block_timestamp"] != first["data"][1]["attributes"]["block_timestamp"]
    assert first["data"][0]["attributes"]["is_anomalous"] != first["data"][1]["attributes"]["is_anomalous"]


def test_dynamic_member_names_and_configured_secret_are_checked_before_writes(tmp_path: Path) -> None:
    sentinel = "CG-example-credential"
    source = {"data": {sentinel: {"address": "A" * 44}}}
    result, _ = scrub_response(source)
    assert sentinel not in json.dumps(result)
    assert len(result["data"]) == 1
    # A configured value colliding with an allowlisted field cannot be written.
    output = tmp_path / "fixture.json"
    with pytest.raises(ValueError, match="credential"):
        write_fixture(
            {"data": {"attributes": {"address": "A" * 44}}}, output, credential=CredentialGuard(SecretStr("address"))
        )
    assert not output.exists()
    assert not output.with_suffix(".denylist").exists()


def test_committed_fixture_dates_are_synthetic() -> None:
    utc_start = datetime(2001, 1, 1, tzinfo=UTC)
    utc_end = datetime(2003, 1, 1, tzinfo=UTC)

    def validate(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"pool_created_at", "block_timestamp", "last_updated", "completed_at"} and isinstance(
                    child, str
                ):
                    assert utc_start <= datetime.fromisoformat(child) < utc_end
                elif key == "ohlcv_list":
                    for bar in child:
                        assert utc_start <= datetime.fromtimestamp(bar[0], tz=UTC) < utc_end
                else:
                    validate(child)
        elif isinstance(value, list):
            for item in value:
                validate(item)

    for fixture in FIXTURES.glob("*.json"):
        validate(json.loads(fixture.read_text()))


def test_dynamic_maps_remap_even_documented_names_outside_their_schema_path() -> None:
    source = {
        "meta": {
            "base": {"name": "base token"},
            "network_breakdown": {"base": {"address": "public"}, "arbitrum": {"quote": "dynamic"}},
        },
        "data": {"attributes": {"unknown_map": {"address": 3, "id": 4}}},
    }
    result, _ = scrub_response(source)
    assert list(result["meta"]["base"]) == ["name"]
    assert list(result["meta"]["fixture_field_1"]) == ["fixture_field_0", "fixture_field_1"]
    assert list(result["meta"]["fixture_field_1"]["fixture_field_0"]) == ["fixture_field_0"]
    assert list(result["data"]["attributes"]["fixture_field_0"]) == ["fixture_field_0", "fixture_field_1"]


def test_fixture_decimals_and_percentages_are_in_range() -> None:
    max_decimals, max_percent = 18, 100
    token = json.loads((FIXTURES / "token_info.json").read_text())["data"]["attributes"]
    assert 0 <= token["decimals"] <= max_decimals
    assert 0 <= float(token["holders"]["distribution_percentage"]["top_10"]) <= max_percent

    def validate(value: object, *, percent: bool = False) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                validate(child, percent=percent or "percentage" in key)
        elif isinstance(value, list):
            for child in value:
                validate(child, percent=percent)
        elif percent and isinstance(value, int | float | str):
            assert 0 <= float(value) <= max_percent

    for fixture in FIXTURES.glob("*.json"):
        validate(json.loads(fixture.read_text()))


def test_holder_distribution_sums_to_100_percent_in_scrubber_and_fixture() -> None:
    source = {
        "data": {
            "attributes": {
                "holders": {
                    "distribution_percentage": {
                        "top_10": "40.0",
                        "11_20": "20.0",
                        "21_40": "10.0",
                        "rest": "30.0",
                    }
                }
            }
        }
    }
    updated, _ = scrub_response(source)
    recorded = json.loads((FIXTURES / "token_info.json").read_text())
    for data in (updated, recorded):
        buckets = data["data"]["attributes"]["holders"]["distribution_percentage"]
        assert sum(map(float, buckets.values())) == pytest.approx(100, abs=0.02)


def test_same_synthetic_signature_has_one_block_and_time_with_distinct_swap_ids() -> None:
    def swap(identity: str, slot: int, ts: str) -> dict[str, object]:
        return {"id": identity, "attributes": {"tx_hash": "A" * 88, "block_number": slot, "block_timestamp": ts}}

    source = {"data": [swap("first", 11, "2024-01-01T10:00:00Z"), swap("second", 22, "2024-10-01T10:00:00Z")]}
    updated, _ = scrub_response(source)
    recorded = json.loads((FIXTURES / "pool_trades.json").read_text())
    for data in (updated, recorded):
        first, second = data["data"]
        assert first["id"] != second["id"]
        for field in ("tx_hash", "block_number", "block_timestamp"):
            assert first["attributes"][field] == second["attributes"][field]
