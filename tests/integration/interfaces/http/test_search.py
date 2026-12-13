import json
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.domain.stats.verdict import verdict
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.limits import Limits
from placebo.interfaces.http.rate_limit import Rate

ROOT = Path(__file__).resolve().parents[4]
ROUTE = "/api/search/batch-2"


def test_public_search_preserves_file_and_source_provenance() -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    response = TestClient(create_app()).get(ROUTE)

    assert response.status_code == HTTPStatus.OK
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body.pop("provenance") == {
        "computed_by": "Placebo",
        "semantics_version": saved["semantics"]["semantics_version"],
        "git_sha": saved["git_sha"],
        "dirty": saved["dirty"],
    }
    assert {credit["text"] for credit in body.pop("attribution")} == {
        "Powered by CoinGecko API",
        "On-chain data provided by GeckoTerminal",
    }
    assert body.pop("selected_verdict")["text"] == (
        "The result is indistinguishable from luck at 5% after the Šidák adjustment."
    )
    assert body == saved


def test_search_zero_pnl_uses_the_same_verdict_text_as_the_evaluator(tmp_path: Path) -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    digest = saved["selected"]["spec_sha256"]
    p_value = 1 / (PLACEBO_B + 1)
    adjusted = sidak_adjusted_p_value(p_value, saved["n_trials"])
    for row in saved["variants"]:
        if row["spec_sha256"] == digest:
            row.update(
                t_obs=0.0,
                realistic_mean_net_return=0.0,
                p_value=p_value,
                adjusted_p_value=adjusted,
                verdict_status="beats_placebo_unprofitable",
            )
            saved["selected"] = row
        elif row["t_obs"] is not None:
            row["t_obs"] = -abs(row["t_obs"]) - 0.1
    expected = verdict(
        n_attempts=saved["selected"]["uncensored_attempts"],
        degenerate_null=False,
        status="ok",
        adjusted_significance_unattainable=False,
        adjusted_p_value=adjusted,
        t_obs=0.0,
    )
    path = tmp_path / "batch-2.json"
    path.write_text(json.dumps(saved))
    response = TestClient(create_app(search_path=path)).get(ROUTE)
    assert response.status_code == HTTPStatus.OK
    assert response.json()["selected_verdict"]["text"] == expected.text


def test_search_missing_and_rate_limited_in_the_read_group(tmp_path: Path) -> None:
    client = TestClient(create_app(search_path=tmp_path / "missing.json", limits=Limits(rates={"read": Rate(1, 1)})))
    response = client.get(ROUTE)
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.json()["detail"] == "Batch 2 search unavailable."
    assert response.json()["attribution"] == []
    assert client.get("/api/spec/examples").status_code == HTTPStatus.TOO_MANY_REQUESTS


def test_malformed_search_uses_sanitized_errors(tmp_path: Path) -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    extra_variant: dict[str, Any] = {**saved["variants"][0], "internal_key": "do not leak"}
    documents = [
        b"the file is not JSON",
        json.dumps({**saved, "n_trials": str(saved["n_trials"])}).encode(),
        json.dumps({**saved, "variants": [extra_variant, *saved["variants"][1:]]}).encode(),
        json.dumps({**saved, "selected": {**saved["selected"], "p_value": 1.5}}).encode(),
        json.dumps({**saved, "grid": {**saved["grid"], "max_hold_bars": []}}).encode(),
        json.dumps({**saved, "variants": saved["variants"][:-1]}).encode(),
        json.dumps(saved).replace('"dirty": false', '"dirty": true, "dirty": false').encode(),
    ]
    path = tmp_path / "batch-2.json"
    client = TestClient(create_app(search_path=path))
    for raw in documents:
        path.write_bytes(raw)
        response = client.get(ROUTE)
        assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert response.json()["detail"] == "Internal server error."
        assert set(response.json()) == {"detail", "provenance", "attribution"}


@pytest.mark.parametrize("field", ["dirty", "diagnostic", "replicates"])
def test_search_rejects_nonpublication_runs(tmp_path: Path, field: str) -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    saved[field] = 1 if field == "replicates" else True
    path = tmp_path / "batch-2.json"
    path.write_text(json.dumps(saved))
    assert TestClient(create_app(search_path=path)).get(ROUTE).status_code == HTTPStatus.INTERNAL_SERVER_ERROR


@pytest.mark.parametrize(
    "offsets",
    [
        (-1, 200, 300),
        (-1.25, 200, 300),
        (0, 200, -1.25),
        (100, 100, 300),
        (200, 100, 300),
        (0, 301, 300),
        (0, 200, 301),
    ],
)
def test_search_rejects_invalid_cohort_windows(tmp_path: Path, offsets: tuple[float, float, float]) -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    saved["cohort_window"] = dict(
        zip(("migration_start_unix", "migration_end_unix", "cutoff_unix"), offsets, strict=True)
    )
    path = tmp_path / "batch-2.json"
    path.write_text(json.dumps(saved))
    assert TestClient(create_app(search_path=path)).get(ROUTE).status_code == HTTPStatus.INTERNAL_SERVER_ERROR


def test_search_enforces_selection_and_hash_tie_break(tmp_path: Path) -> None:
    saved = json.loads((ROOT / "registry/search/batch-2.json").read_bytes())
    winner = saved["selected"]
    loser = next(row for row in saved["variants"] if row["t_obs"] < winner["t_obs"])
    path = tmp_path / "batch-2.json"
    client = TestClient(create_app(search_path=path))
    for selected in (loser, None):
        path.write_text(json.dumps({**saved, "selected": selected}))
        assert client.get(ROUTE).status_code == HTTPStatus.INTERNAL_SERVER_ERROR

    tied = [row for row in saved["variants"] if row["name"] in {winner["name"], loser["name"]}]
    for row in tied:
        row.update(t_obs=winner["t_obs"], status="ok", uncensored_attempts=30)
    preferred, other = sorted(tied, key=lambda row: row["spec_sha256"])
    for selected, status in ((other, HTTPStatus.INTERNAL_SERVER_ERROR), (preferred, HTTPStatus.OK)):
        path.write_text(json.dumps({**saved, "selected": selected}))
        assert client.get(ROUTE).status_code == status


@pytest.mark.parametrize(
    ("route", "module", "heading"),
    [
        ("/", "landing.js", "Edge<br>or luck?"),
        ("/lab.html", "app.js", 'x-data="strategyLab"'),
        ("/search.html", "search.js", "Our search"),
        ("/registry.html", "registry.js", "Every claim,"),
    ],
)
def test_dark_pages_are_served_with_csp(route: str, module: str, heading: str) -> None:
    response = TestClient(create_app()).get(route)
    assert response.status_code == HTTPStatus.OK
    assert heading in response.text
    assert f'src="/{module}"' in response.text
    assert response.headers["content-security-policy"] == (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    )
