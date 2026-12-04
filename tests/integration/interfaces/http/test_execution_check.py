import json
from copy import deepcopy
from dataclasses import asdict
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from placebo.application.use_cases.check_execution import METHOD, TRADE_ENDPOINT
from placebo.domain.engine.execution_check import summarize_errors
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.limits import Limits
from placebo.interfaces.http.rate_limit import Rate

ERROR = "bar_open_vs_first_in_bar_buy_error_bp"
ONE_SOL = "one_sol_bar_open_vs_first_in_bar_buy_error_bp"


@pytest.fixture
def document() -> dict:
    return {
        "kind": "placebo_execution_check",
        "version": 2,
        "method": METHOD,
        "seed": 0,
        "provenance": {
            "run_id": "a" * 64,
            "spec_sha256": "b" * 64,
            "cohort_fingerprint": "c" * 64,
            "evaluation_fingerprint": "d" * 64,
            "git_sha": "e" * 40,
            "dirty": False,
            "source_sha256": "f" * 64,
            "coingecko_endpoint": TRADE_ENDPOINT,
            "coingecko_http_attempts": 2,
            "computed_at": 1_800_000_000,
        },
        "calibration": {"convention": "gross_wallet_spend", "n_matched": 1, "n_read": 1},
        "rows": [
            {
                "pool_id": "1" * 32,
                "fill_bar_time": 600,
                "status": "verified",
                "tape_size_sol": 2.35,
                ERROR: 50.0,
                ONE_SOL: -75.0,
            },
            {
                "pool_id": "2" * 32,
                "fill_bar_time": 600,
                "status": "no_tape",
                "tape_size_sol": None,
                ERROR: None,
                ONE_SOL: None,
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

        document["rows"][0].update(status="unverified", tape_size_sol=None, **{ERROR: None, ONE_SOL: None})
        document["calibration"].update(convention=None, n_matched=0)
        document["summary"] = asdict(summarize_errors(["unverified", "no_tape"], [], 49))
        path.write_text(json.dumps(document))
        payload = client.get("/api/execution-check").json()
        assert payload["available"]
        assert payload["summary"]["status"] == "not_verified"
        assert payload["summary"]["message"] == "not verified: tape fee convention could not be reconciled"
        assert payload["summary"][ERROR] is payload["summary"][ONE_SOL] is None


@pytest.mark.parametrize(
    ("target", "field", "value"),
    [
        (("rows", 0), "tx_hash", "no-leak"),
        (("rows", 0), "tape_size_sol", 2.345),
        (("rows", 0), ERROR, 51),
        (("rows", 1), ONE_SOL, 1),
        (("summary", ERROR), "p90_abs_bp", 49.0),
        (("summary", ONE_SOL), "bias_bp", 75),
        (("summary",), "n_sampled", 3),
        (("summary",), "n_verified", 2),
        (("summary",), "coverage", 1),
        (("summary",), "n_ambiguous", 1),
        (("summary",), "denominator", "1 of 2"),
        (("calibration",), "convention", None),
        (("calibration",), "n_matched", 0),
        (("provenance",), "dirty", True),
        (("provenance",), "coingecko_http_attempts", "2"),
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
