import json
from copy import deepcopy
from dataclasses import asdict
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from placebo.application.use_cases.check_execution import METHOD
from placebo.domain.engine.execution_check import summarize_errors
from placebo.interfaces.execution_report import REPORT_PATH
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.limits import Limits
from placebo.interfaces.http.rate_limit import Rate

ERROR = "gross_price_error_bp"
CURVE = "curve_price_error_bp"


@pytest.fixture
def document() -> dict:
    provenance = json.loads(REPORT_PATH.read_bytes())["provenance"]
    return {
        "kind": "placebo_execution_check",
        "version": 3,
        "method": METHOD,
        "seed": 0,
        "provenance": {**provenance, "coingecko_http_attempts": 3, "rpc_http_attempts": 1},
        "tape_sol_matches": {"gross": 1, "curve": 0, "curve_plus_lp_fee": 0, "none": 0},
        "rows": [
            {
                "pool_id": "1" * 32,
                "fill_bar_time": 600,
                "status": "verified",
                ERROR: 50.0,
                CURVE: -75.0,
            },
            {
                "pool_id": "2" * 32,
                "fill_bar_time": 600,
                "status": "no_tape",
                ERROR: None,
                CURVE: None,
            },
        ],
        "summary": asdict(summarize_errors(["verified", "no_tape"], [(50.0, -75.0)], 49)),
    }


def test_execution_check_missing_and_read_rate_limited(tmp_path: Path) -> None:
    app = create_app(execution_check_path=tmp_path / "missing", limits=Limits(rates={"read": Rate(1, 1)}))
    with TestClient(app) as client:
        assert client.get("/api/execution-check").json() == {"available": False}
        assert client.get("/api/spec/examples").status_code == HTTPStatus.TOO_MANY_REQUESTS


def test_execution_check_serves_attributed_verified_and_zero_verified_reports(tmp_path: Path, document: dict) -> None:
    path = tmp_path / "execution-check.json"
    with TestClient(create_app(execution_check_path=path)) as client:
        path.write_text(json.dumps(document))
        response = client.get("/api/execution-check")
        assert response.status_code == HTTPStatus.OK
        assert response.headers["Cache-Control"] == "no-store"
        payload = response.json()
        assert payload["available"]
        assert payload["summary"] == document["summary"]
        assert payload["attribution"][0]["text"] == "Powered by CoinGecko API"
        assert payload["attribution"][1]["text"] == "On-chain data provided by GeckoTerminal"

        document["rows"][0].update(status="unreadable", **{ERROR: None, CURVE: None})
        document["tape_sol_matches"]["gross"] = 0
        document["summary"] = asdict(summarize_errors(["unreadable", "no_tape"], [], 49))
        path.write_text(json.dumps(document))
        payload = client.get("/api/execution-check").json()
        assert payload["available"]
        assert payload["summary"]["status"] == "not_verified"
        assert payload["summary"]["message"] == "No samples verified on-chain for this window"
        assert payload["summary"][ERROR] is payload["summary"][CURVE] is None


@pytest.mark.parametrize(
    ("target", "field", "value"),
    [
        (("rows", 0), "tx_hash", "no-leak"),
        (("rows", 0), "tape_size_sol", 2.345),
        (("rows", 0), ERROR, 51),
        (("rows", 1), CURVE, 1),
        (("summary", ERROR), "p90_abs_bp", 49.0),
        (("summary", CURVE), "bias_bp", 75),
        (("summary",), "n_sampled", 3),
        (("summary",), "n_verified", 2),
        (("summary",), "coverage", 1),
        (("summary",), "n_ambiguous", 1),
        (("summary",), "denominator", "1 of 2"),
        (("tape_sol_matches",), "none", 1),
        (("tape_sol_matches",), "gross", 0),
        (("summary",), "n_unreadable", 1),
        ((), "version", 2),
        (("provenance",), "dirty", True),
        (("provenance",), "coingecko_http_attempts", "2"),
        (("provenance",), "rpc_http_attempts", 0),
        ((), "raw_tape", "no-leak"),
    ],
)
def test_execution_check_rejects_bad_schema_or_inconsistent_summary(
    tmp_path: Path, document: dict, target: tuple[str | int, ...], field: str, value: object
) -> None:
    path = tmp_path / "execution-check.json"
    modified = deepcopy(document)
    section = modified
    for key in target:
        section = section[key]
    section[field] = value
    path.write_text(json.dumps(modified))
    with TestClient(create_app(execution_check_path=path)) as client:
        response = client.get("/api/execution-check")
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "no-leak" not in response.text


def test_execution_check_rejects_repeated_pool_with_different_fill_bar(tmp_path: Path, document: dict) -> None:
    path = tmp_path / "execution.json"
    document["rows"][1].update(pool_id=document["rows"][0]["pool_id"], fill_bar_time=900)
    path.write_text(json.dumps(document))
    with TestClient(create_app(execution_check_path=path)) as client:
        assert client.get("/api/execution-check").status_code == HTTPStatus.INTERNAL_SERVER_ERROR


def test_execution_check_accepts_published_snapshot() -> None:
    with TestClient(create_app(execution_check_path=REPORT_PATH)) as client:
        response = client.get("/api/execution-check")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["available"]
    expected = json.loads(REPORT_PATH.read_bytes())
    assert response.json()["summary"] == expected["summary"]


@pytest.mark.parametrize(
    ("field", "value"), [("run_id", "0" * 64), ("source_sha256", "0" * 64), ("coingecko_http_attempts", 0)]
)
def test_execution_check_rejects_impossible_published_provenance(tmp_path: Path, field: str, value: str | int) -> None:
    path = tmp_path / "execution.json"
    document = json.loads(REPORT_PATH.read_bytes())
    document["provenance"][field] = value
    path.write_text(json.dumps(document))
    with TestClient(create_app(execution_check_path=path)) as client:
        assert client.get("/api/execution-check").status_code == HTTPStatus.INTERNAL_SERVER_ERROR
