import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from http import HTTPStatus
from os import utime
from pathlib import Path
from threading import Barrier, Event
from time import time
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from solders.keypair import Keypair
from solders.signature import Signature
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.run_strategy import LoadedCohort, RunResult
from placebo.domain.cohort.model import BAR_SECONDS, COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort, Provenance
from placebo.domain.errors import PlaceboError
from placebo.domain.journal.chain import GENESIS_HASH, verify
from placebo.domain.semantics.version import PLACEBO_B, SEMANTICS_VERSION
from placebo.infrastructure.storage import run_cohort_loader
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.cli.main import app as cli
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.limits import MAX_DEMO_BYTES, MAX_RUN_BYTES, Limits
from placebo.interfaces.http.rate_limit import Rate
from placebo.interfaces.http.routers import lab as lab_routes
from placebo.interfaces.http.run_store import RunStore
from placebo.interfaces.http.schemas import TradeLedger
from placebo.interfaces.journal_input import MAX_JOURNAL_BYTES, parse_journal_json
from placebo.interfaces.spec_input import MAX_SPEC_BYTES, parse_spec_json

if TYPE_CHECKING:
    from tests.integration.interfaces.conftest import RegistryRpcMock

ROOT = Path(__file__).resolve().parents[4]
CONTROL = ROOT / "specs/examples/control.json"
RUN = "/api/run"
NORMALIZE = "/api/spec/normalize"
VALIDATE = "/api/journal/validate"
STATUS = "/api/status"
RECORDED = "/api/demo/recorded"
CONTENT_TYPE = {"Content-Type": "application/json"}
REAL_CREDITS = [
    {"text": "Powered by CoinGecko API", "url": "https://www.coingecko.com/en/api"},
    {"text": "On-chain data provided by GeckoTerminal", "url": "https://www.geckoterminal.com"},
]


class Clock:
    def __init__(self) -> None:
        self.now = time()

    def __call__(self) -> float:
        return self.now


@dataclass
class Lab:
    client: TestClient
    clock: Clock
    archive: Path
    cohort: Cohort
    demo: Path


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    clock = Clock()
    cohort, _ = generate_cohort(SyntheticParams(n_pools=12, n_global=96, min_pool_bars=64, max_pool_bars=96), seed=12)
    cohort_dir = tmp_path / "cohorts"
    cohort_dir.mkdir()
    archive = cohort_dir / (cohort.provenance.fingerprint + ".npz")
    bootstrap.save_cohort(archive, cohort)
    demo = tmp_path / "demo.json"
    app = create_app(cohort_dir=cohort_dir, demo_path=demo, clock=clock)
    return Lab(TestClient(app), clock, archive, cohort, demo)


@pytest.fixture
def spec() -> dict[str, Any]:
    value = json.loads(CONTROL.read_bytes())
    value["exit"]["max_hold_bars"] = 4
    value["exec"]["max_entry_slippage_bp"] = 10000
    return value


def _wire(response: Response, status: HTTPStatus = HTTPStatus.OK, *, real: bool = False) -> dict[str, Any]:
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    provenance = data["provenance"]
    assert provenance["computed_by"] == "Placebo"
    assert provenance["semantics_version"] == SEMANTICS_VERSION
    assert len(provenance["git_sha"]) == 40  # noqa: PLR2004
    assert type(provenance["dirty"]) is bool
    assert data["attribution"] == (REAL_CREDITS if real else [])
    if status >= HTTPStatus.BAD_REQUEST:
        assert set(data) == {"detail", "provenance", "attribution"}
    return data


def _request(spec: dict[str, Any], archive: Path) -> dict[str, Any]:
    return {"spec": spec, "cohort": {"fingerprint": archive.stem}}


def _real_format_archive(lab: Lab) -> Path:
    cohort = replace(
        lab.cohort,
        provenance=Provenance(False, "test-fixture", None, {}, "coingecko", acquired_at_unix=lab.clock.now - 1),
    )
    path = lab.archive.with_name(cohort.provenance.fingerprint + ".npz")
    bootstrap.save_cohort(path, cohort)
    return path


def test_status_schema_examples_and_normalize(lab: Lab, spec: dict[str, Any]) -> None:
    client = lab.client
    status = _wire(client.get(STATUS))
    assert status["PLACEBO_B"] == PLACEBO_B
    assert status["coingecko_calls"] == 0
    assert "calls CoinGecko only for wallet audits" in status["note"]
    assert status["limits"]["rates"]["run"] == {"per_minute": 10, "burst": 3}
    assert status["cohorts"] == [
        {
            "fingerprint": lab.archive.stem,
            "label": "synthetic",
            "window_start": lab.cohort.t0_unix,
            "window_end": lab.cohort.t_end_unix,
            "acquired_at": None,
            "expires_at": None,
            "pools_with_candles": len(lab.cohort.pool_ids),
            "survivors": int(lab.cohort.alive_now.sum()),
            "dead": None,
            "no_trade_pools": lab.cohort.provenance.no_trade_pool_count,
        }
    ]
    assert _wire(client.get("/api/spec/schema"))["schema"] == json.loads(
        (ROOT / "schemas/spec-v1.schema.json").read_bytes()
    )
    examples = _wire(client.get("/api/spec/examples"))["examples"]
    assert [item["file"] for item in examples] == sorted(p.name for p in (ROOT / "specs/examples").glob("*.json"))
    for item in examples:
        assert item["spec"] == json.loads((ROOT / "specs/examples" / item["file"]).read_bytes())
        assert item["name"] == item["spec"]["name"]

    spec["name"] = "<img onerror=unsafe>"
    checked = _wire(client.post(NORMALIZE, json=spec))
    assert checked["spec"]["name"] == checked["spec_name"] == spec["name"]
    assert "name" not in json.loads(checked["canonical_bytes"])
    assert checked["semantics"] == status["semantics"]
    spec["size"]["notional_lamports"] = 0
    invalid = _wire(client.post(NORMALIZE, json=spec), HTTPStatus.UNPROCESSABLE_CONTENT)
    assert invalid["detail"]["path"] == "size.notional_lamports"


def test_run_ledger_times_pages_and_ttl(lab: Lab, spec: dict[str, Any]) -> None:
    run = _wire(lab.client.post(RUN, json=_request(spec, lab.archive)))
    assert run["placebo"]["replicates"] == PLACEBO_B
    assert run["placebo"]["sidak_journal_anchor"] == run["evidence"]["dsr_journal_anchor"] == "none"
    assert "replicate_means" not in run["placebo"]
    assert set(run["placebo"]["strata"]) == {"count", "fallback_count", "fallback_strata", "truncated"}
    assert run["ladder"]["steps"][0]["assumptions"][0]["source"] == "cohort"
    expected = bootstrap.run_evidence(parse_spec_json(json.dumps(spec).encode()), str(lab.archive))
    assert run["placebo"]["seed"] == str(expected.placebo.seed)
    assert run["ladder"]["steps"][0]["mean_fraction_of_notional"] == expected.ladder.steps[0].mean_pnl_sol
    url = run["trades"]["url"]
    first = _wire(lab.client.get(url, params={"limit": 1}))
    second = _wire(lab.client.get(url, params={"limit": 1, "offset": 1}))
    last = _wire(lab.client.get(url, params={"offset": run["trades"]["count"]}))
    assert first["total"] == second["total"] == run["counts"]["filled"] == run["trades"]["count"] > 1
    assert first["offset"] == 0
    assert second["offset"] == 1
    assert last["rows"] == []
    a, b = first["rows"][0], second["rows"][0]
    assert a["entry_fill_time"] <= b["entry_fill_time"]
    assert a["pool_id"] != b["pool_id"]
    assert a["geckoterminal_url"] is None
    assert a["execution_prices_computed_by"] == "Placebo"
    assert set(a).isdisjoint({"entry_open", "exit_open", "open", "close", "high", "low"})
    assert "entry_open" not in json.dumps(run)
    modeled = next(trade for trade in expected.strategy.trades if trade.pool_id == a["pool_id"])
    launch = int(lab.cohort.g0[lab.cohort.pool_ids.index(a["pool_id"])])
    assert datetime.fromisoformat(a["entry_fill_time"]) == datetime.fromtimestamp(
        lab.cohort.t0_unix + (launch + modeled.entry_fill_bar) * BAR_SECONDS, UTC
    )
    assert modeled.exit_fill_bar is not None
    assert datetime.fromisoformat(a["exit_fill_time"]) == datetime.fromtimestamp(
        lab.cohort.t0_unix + (launch + modeled.exit_fill_bar) * BAR_SECONDS, UTC
    )
    assert a["entry_price"] == modeled.entry_price
    assert a["net_pnl_sol"] == modeled.net_pnl_sol
    for query in ("?offset=-1", "?limit=0", "?limit=201", "?limit=sensitive"):
        bad = _wire(lab.client.get(url + query), HTTPStatus.UNPROCESSABLE_CONTENT)
        assert "sensitive" not in repr(bad)
    lab.clock.now += 3600
    assert _wire(lab.client.get(url), HTTPStatus.NOT_FOUND)["detail"] == "run expired, run it again"


def test_journal_round_trips_into_cli_and_validates_import(lab: Lab, spec: dict[str, Any], tmp_path: Path) -> None:
    request = _request(spec, lab.archive)
    first = _wire(lab.client.post(RUN, json=request))
    journal = first["journal_out"]
    assert set(journal) == {"entries", "specs"}
    assert journal["entries"][0]["prev_hash"] == GENESIS_HASH
    assert first["evidence"]["n_trials"] == 1
    second = _wire(lab.client.post(RUN, json={**request, "journal": journal}))
    assert second["journal_out"] == journal
    assert second["provenance"]["journal_anchor"] == "self_reported"
    variant = json.loads(json.dumps(spec))
    variant["exit"]["max_hold_bars"] += 1
    third = _wire(lab.client.post(RUN, json={**request, "spec": variant, "journal": journal}))
    assert third["evidence"]["n_trials"] == third["placebo"]["n_trials"] == 2  # noqa: PLR2004
    assert third["journal_out"]["specs"][first["spec_sha256"]] == journal["specs"][first["spec_sha256"]]
    wire = json.dumps(third["journal_out"], separators=(",", ":"))
    parsed = parse_journal_json(wire.encode())
    assert verify(parsed.entries) is None
    assert set(parsed.specs) == {first["spec_sha256"], third["spec_sha256"]}
    assert _wire(lab.client.post(VALIDATE, content=wire, headers=CONTENT_TYPE))["journal_out"] == third["journal_out"]
    damaged = journal["entries"][0] | {"entry_hash": GENESIS_HASH}
    assert (
        "hash chain"
        in _wire(lab.client.post(VALIDATE, json={"entries": [damaged]}), HTTPStatus.UNPROCESSABLE_CONTENT)["detail"]
    )
    journal_file, spec_file = (tmp_path / name for name in ("journal.json", "spec.json"))
    journal_file.write_text(wire)
    spec_file.write_text(json.dumps(variant))
    result = CliRunner().invoke(
        cli, ["run", "--spec", str(spec_file), "--cohort", str(lab.archive), "--journal", str(journal_file)]
    )
    assert result.exit_code == 0, result.output
    assert "N=2, recomputed=2" in result.output


def test_real_format_archive_summary_expires_and_carries_credits(lab: Lab, spec: dict[str, Any]) -> None:
    archive = _real_format_archive(lab)
    status = _wire(lab.client.get(STATUS), real=True)
    real = next(item for item in status["cohorts"] if item["label"] == "real")
    assert real["fingerprint"] == archive.stem
    assert real["dead"] is None  # The legacy format may not distinguish dead pools from unknown snapshots.
    assert real["expires_at"] == real["acquired_at"] + COINGECKO_COHORT_MAX_AGE_SECONDS
    run = _wire(lab.client.post(RUN, json=_request(spec, archive)), real=True)
    ledger = _wire(lab.client.get(run["trades"]["url"]), real=True)
    for row in ledger["rows"]:
        assert row["geckoterminal_url"] == "https://www.geckoterminal.com/solana/pools/" + row["pool_id"]
    lab.clock.now = real["expires_at"] + 1
    assert all(item["label"] == "synthetic" for item in _wire(lab.client.get(STATUS))["cohorts"])
    _wire(lab.client.post(RUN, json=_request(spec, archive)), HTTPStatus.NOT_FOUND)
    assert not archive.exists()
    assert all(key[0] != archive for key in run_cohort_loader._summary_cache)


def test_cohort_summary_excludes_unknown_snapshots_from_dead_pools(lab: Lab, spec: dict[str, Any]) -> None:
    missing = tuple(pool for pool, alive in zip(lab.cohort.pool_ids, lab.cohort.alive_now, strict=True) if not alive)[
        :3
    ]
    assert missing
    provenance = replace(lab.cohort.provenance, fingerprint="", snapshot_missing_pool_ids=missing)
    cohort = replace(lab.cohort, provenance=provenance)
    archive = lab.archive.with_name(cohort.provenance.fingerprint + ".npz")
    bootstrap.save_cohort(archive, cohort)
    summary = next(row for row in _wire(lab.client.get(STATUS))["cohorts"] if row["fingerprint"] == archive.stem)
    run = _wire(lab.client.post(RUN, json=_request(spec, archive)))
    assert summary["dead"] == run["counts"]["pools_with_candles"] - run["counts"]["survivors"] - len(missing)
    assert run["counts"]["unknown_snapshots"] == len(missing)


@pytest.mark.parametrize("cached", [False, True])
def test_run_removes_expired_archive(lab: Lab, spec: dict[str, Any], *, cached: bool) -> None:
    archive = _real_format_archive(lab)
    if cached:
        _wire(lab.client.get(STATUS), real=True)
    lab.clock.now += COINGECKO_COHORT_MAX_AGE_SECONDS
    _wire(lab.client.post(RUN, json=_request(spec, archive)), HTTPStatus.NOT_FOUND)
    assert not archive.exists()


def test_real_ledger_expires_with_its_source_cohort(lab: Lab, spec: dict[str, Any]) -> None:
    archive = _real_format_archive(lab)
    lab.clock.now += COINGECKO_COHORT_MAX_AGE_SECONDS - 2
    run = _wire(lab.client.post(RUN, json=_request(spec, archive)), real=True)
    url = run["trades"]["url"]
    _wire(lab.client.get(url), real=True)
    lab.clock.now = run["provenance"]["expires_at"]
    _wire(lab.client.get(url), HTTPStatus.NOT_FOUND)


def test_run_rejects_expiry_at_ledger_publication(
    lab: Lab, spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _real_format_archive(lab)
    put = RunStore.put

    def expire_then_put(
        store: RunStore, run_id: str, ledger: TradeLedger, *, cohort_expires_at: float | None = None
    ) -> bool:
        assert cohort_expires_at is not None
        lab.clock.now = cohort_expires_at
        return put(store, run_id, ledger, cohort_expires_at=cohort_expires_at)

    monkeypatch.setattr(RunStore, "put", expire_then_put)
    response = _wire(lab.client.post(RUN, json=_request(spec, archive)), HTTPStatus.CONFLICT)
    assert response["detail"] == "The cohort expired during the run; run again on the new cohort."


def test_run_resolves_journal_anchor_before_loading_real_cohort(
    lab: Lab, spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = _wire(lab.client.post(RUN, json=_request(spec, lab.archive)))["journal_out"]
    archive = _real_format_archive(lab)

    def expire_while_resolving(_entry_hash: str) -> str:
        lab.clock.now += COINGECKO_COHORT_MAX_AGE_SECONDS
        return "self_reported"

    original_load = bootstrap.load_run_cohort
    start = lab.clock.now

    def load_after_resolution(
        reference: str | int, *, cohort_dir: Path | None = None, clock: Callable[[], float] | None = None
    ) -> LoadedCohort:
        assert lab.clock.now > start
        return original_load(reference, cohort_dir=cohort_dir, clock=clock)

    monkeypatch.setattr(bootstrap, "load_run_cohort", load_after_resolution)
    monkeypatch.setattr(lab_routes, "journal_anchor", expire_while_resolving)
    _wire(lab.client.post(RUN, json={**_request(spec, archive), "journal": journal}), HTTPStatus.NOT_FOUND)


def test_dirty_supervisor_checkout_reports_registration_reason(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "Wallet registration requires a clean Git checkout."
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION_DISABLED_REASON", reason)
    assert lab.client.get("/healthz").status_code == HTTPStatus.OK
    status = _wire(lab.client.get(STATUS))
    assert status["wallet_registration"] is False
    assert status["wallet_registration_reason"] == reason


def test_status_reads_refresher_state(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = lab.archive.parent.parent
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(directory))
    states = ("building", None), ("idle", None), ("skipped", "reserve"), ("disabled", "no key"), ("failed", "OSError")
    for state, reason in states:
        payload = {"status": state, "reason": reason, "updated_at": lab.clock.now}
        (directory / "cohort-refresh-status.json").write_text(json.dumps(payload))
        assert _wire(lab.client.get(STATUS))["cohort_refresh"] == payload


def test_status_expires_an_archive_during_a_slow_scan(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = _real_format_archive(lab)
    _wire(lab.client.get(STATUS), real=True)
    original = run_cohort_loader._archive_summary

    def scan(path: Path, mtime: int, size: int, clock: Clock) -> run_cohort_loader.CohortSummary:
        if path == lab.archive:
            lab.clock.now += COINGECKO_COHORT_MAX_AGE_SECONDS
        return original(path, mtime, size, clock)

    monkeypatch.setattr(run_cohort_loader, "_archive_summary", scan)
    monkeypatch.setattr(Path, "glob", lambda _path, _pattern: iter((archive, lab.archive)))
    assert [row["fingerprint"] for row in _wire(lab.client.get(STATUS))["cohorts"]] == [lab.archive.stem]
    assert not archive.exists()


@pytest.mark.parametrize("real", [False, True])
def test_recorded_demo_matches_aggregates(lab: Lab, spec: dict[str, Any], real: bool) -> None:
    _wire(lab.client.get(RECORDED), HTTPStatus.NOT_FOUND)
    archive = _real_format_archive(lab) if real else lab.archive
    result = bootstrap.run_evidence(parse_spec_json(json.dumps(spec).encode()), str(archive))
    bootstrap.record_demo(result, lab.demo, clock=lab.clock)
    data = _wire(lab.client.get(RECORDED), real=real)
    assert data["recorded"] is True
    assert data["spec_name"] == spec["name"]
    assert data["spec_sha256"] == result.provenance.spec_sha256
    assert data["spec"] == spec
    assert datetime.fromisoformat(data["recorded_at"]) == datetime.fromtimestamp(lab.clock(), UTC)
    assert data["ladder"]["steps"][0]["assumptions"]
    assert data["placebo"]["seed"] == str(result.placebo.seed)
    assert data["verdict"]["text"]
    assert "trades" not in data
    assert "replicate_means" not in data["placebo"]
    if real:
        mislabeled = json.loads(lab.demo.read_bytes())
        mislabeled["provenance"]["label"] = "synthetic"
        lab.demo.write_text(json.dumps(mislabeled))
        assert _wire(lab.client.get(RECORDED), HTTPStatus.UNPROCESSABLE_CONTENT)["detail"] == "Invalid recorded demo."
    lab.demo.write_bytes(b" " * (MAX_DEMO_BYTES + 1))
    assert _wire(lab.client.get(RECORDED), HTTPStatus.UNPROCESSABLE_CONTENT)["detail"] == "Invalid recorded demo."
    lab.demo.write_text("{malformed}")
    _wire(lab.client.get(RECORDED), HTTPStatus.UNPROCESSABLE_CONTENT)


@pytest.mark.parametrize(
    ("fields", "value"),
    [
        (("auxiliary",), {"open": [0.12, 0.13]}),
        (("spec", "exec", "impact", "open"), [0.12, 0.13]),
        (("evidence", "pbo", "logits"), [0.12, 0.13]),
        (("placebo", "degenerate_null"), "false"),
        (("placebo", "t_obs"), float("inf")),
        (("placebo", "replicates"), 2),
        (("provenance", "diagnostic"), True),
        (("provenance", "status"), "diagnostic — not reportable"),
        (("provenance", "label"), "real"),
        (("recorded_at",), "yesterday"),
    ],
)
def test_recorded_demo_rejects_fields_outside_its_contract(
    lab: Lab, spec: dict[str, Any], fields: tuple[str, ...], value: object
) -> None:
    result = bootstrap.run_evidence(parse_spec_json(json.dumps(spec).encode()), str(lab.archive))
    bootstrap.record_demo(result, lab.demo, clock=lab.clock)
    document = json.loads(lab.demo.read_bytes())
    target = document
    for field in fields[:-1]:
        target = target[field]
    target[fields[-1]] = value
    lab.demo.write_text(json.dumps(document))
    assert _wire(lab.client.get(RECORDED), HTTPStatus.UNPROCESSABLE_CONTENT)["detail"] == "Invalid recorded demo."


def test_recorded_demo_rejects_a_full_diagnostic_cli_report(lab: Lab, spec: dict[str, Any]) -> None:
    spec_path = lab.demo.with_name("spec.json")
    spec_path.write_text(json.dumps(spec))
    result = CliRunner().invoke(
        cli,
        [
            "run",
            "--spec",
            str(spec_path),
            "--cohort",
            str(lab.archive),
            "--diagnostic",
            "--replicates",
            "2",
            "--json",
            str(lab.demo),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(lab.demo.read_bytes())
    assert report["strategy"]
    assert report["placebo"]["replicate_means"]
    assert _wire(lab.client.get(RECORDED), HTTPStatus.UNPROCESSABLE_CONTENT)["detail"] == "Invalid recorded demo."


def test_no_coingecko_reachability(
    lab: Lab, spec: dict[str, Any], registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("HTTP invoked a CoinGecko adapter or build/probe")

    for name in ("coingecko", "run_cohort_build", "run_probe", "CoinGecko", "CoinGeckoClient"):
        monkeypatch.setattr(bootstrap, name, forbidden)
    _wire(lab.client.get(STATUS))
    _wire(lab.client.get("/api/spec/schema"))
    _wire(lab.client.get("/api/spec/examples"))
    _wire(lab.client.post(NORMALIZE, json=spec))
    _wire(lab.client.post(VALIDATE, json={"entries": [], "specs": {}}))
    run = _wire(lab.client.post(RUN, json=_request(spec, lab.archive)))
    _wire(lab.client.get(run["trades"]["url"]))
    result = bootstrap.run_evidence(parse_spec_json(json.dumps(spec).encode()), str(lab.archive))
    bootstrap.record_demo(result, lab.demo, clock=lab.clock)
    _wire(lab.client.get(RECORDED))
    payload = json.loads((ROOT / "web/spike/demo-payload.json").read_bytes())
    _wire(lab.client.post("/api/registry/unsigned", json={"payer": str(Keypair().pubkey()), "payload": payload}))
    _wire(lab.client.get(f"/api/registry/{Signature.new_unique()}/status"))
    assert registry_rpc.methods == ["getGenesisHash", "getLatestBlockhash", "getGenesisHash", "getTransaction"]


@pytest.mark.parametrize(
    "cohort",
    [
        {"fingerprint": "../private.npz"},
        {"fingerprint": "/archives/private.npz"},
        {"path": "/archives/private.npz"},
        {"synthetic_seed": -1},
        {"synthetic_seed": 2**32},
        {"synthetic_seed": True},
        {"synthetic_seed": "123"},
        {"fingerprint": "a" * 64, "synthetic_seed": 123},
        "/archives/private.npz",
    ],
)
def test_invalid_cohort_rejected(lab: Lab, spec: dict[str, Any], cohort: object) -> None:
    checked = _wire(lab.client.post(RUN, json={"spec": spec, "cohort": cohort}), HTTPStatus.UNPROCESSABLE_CONTENT)
    assert "private.npz" not in repr(checked)


def test_unknown_fingerprint_and_journal_error(lab: Lab, spec: dict[str, Any]) -> None:
    _wire(lab.client.post(RUN, json={"spec": spec, "cohort": {"fingerprint": "a" * 64}}), HTTPStatus.NOT_FOUND)
    request = _request(spec, lab.archive)
    info = _wire(lab.client.post(RUN, json={**request, "journal": {"entries": 5}}), HTTPStatus.UNPROCESSABLE_CONTENT)
    assert info["detail"] == "journal entries must be a JSON array"
    recorded = _wire(lab.client.post(RUN, json=request))["journal_out"]
    recorded["entries"][0]["entry_hash"] = GENESIS_HASH
    lab.clock.now += 6
    invalid_chain = _wire(lab.client.post(RUN, json={**request, "journal": recorded}), HTTPStatus.UNPROCESSABLE_CONTENT)
    assert invalid_chain["detail"] == "journal hash chain is invalid at entry 0"


@pytest.mark.parametrize("field", ["replicates", "diagnostic"])
def test_run_rejects_control_of_replicates(lab: Lab, spec: dict[str, Any], field: str) -> None:
    _wire(lab.client.post(RUN, json={**_request(spec, lab.archive), field: 10}), HTTPStatus.UNPROCESSABLE_CONTENT)


@pytest.mark.parametrize(
    ("route", "limit"), [(NORMALIZE, MAX_SPEC_BYTES), (RUN, MAX_RUN_BYTES), (VALIDATE, MAX_JOURNAL_BYTES)]
)
def test_streaming_and_content_length_body_caps(lab: Lab, route: str, limit: int) -> None:
    for body in (b" " * (limit + 1), iter((b" " * limit, b" "))):
        _wire(lab.client.post(route, content=body, headers=CONTENT_TYPE), HTTPStatus.CONTENT_TOO_LARGE)


def test_nested_limits_apply_after_compact_serialization(lab: Lab, spec: dict[str, Any]) -> None:
    request = _request(spec, lab.archive)
    too_big_spec = {**spec, "name": "a" * MAX_SPEC_BYTES}
    too_big_journal = {"entries": [], "specs": {"a" * 64: "a" * MAX_JOURNAL_BYTES}}
    invalid_spec = _wire(lab.client.post(RUN, json={**request, "spec": too_big_spec}), HTTPStatus.UNPROCESSABLE_CONTENT)
    assert invalid_spec["detail"]["message"] == f"spec exceeds {MAX_SPEC_BYTES} bytes"
    invalid_journal = _wire(
        lab.client.post(RUN, json={**request, "journal": too_big_journal}), HTTPStatus.UNPROCESSABLE_CONTENT
    )
    assert invalid_journal["detail"] == f"journal exceeds {MAX_JOURNAL_BYTES} bytes"


@pytest.mark.parametrize("route", [NORMALIZE, RUN, VALIDATE, "/api/registry/unsigned"])
def test_posts_require_json_and_reject_duplicate_keys_and_nan(lab: Lab, route: str) -> None:
    _wire(lab.client.post(route, content="{}"), HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
    for document in ('{"sensitive":1,"sensitive":2}', '{"sensitive":NaN}'):
        invalid = _wire(
            lab.client.post(route, content=document, headers=CONTENT_TYPE), HTTPStatus.UNPROCESSABLE_CONTENT
        )
        assert "sensitive" not in repr(invalid)


def test_non_finite_evidence_is_null_with_status(
    lab: Lab, spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = bootstrap.run_evidence(parse_spec_json(json.dumps(spec).encode()), str(lab.archive), record_run=True)
    moments = replace(result.evidence.moments, sharpe=float("nan"), skewness=float("inf"))
    histogram = replace(result.placebo.histogram, bin_edges=(-1.0, float("inf")))
    with_non_finite = replace(
        result,
        evidence=replace(result.evidence, moments=moments),
        placebo=replace(result.placebo, histogram=histogram),
    )

    def unexpected_non_finite(*_args: object, **_kwargs: object) -> RunResult:
        return with_non_finite

    monkeypatch.setattr(bootstrap, "run_evidence", unexpected_non_finite)
    response = lab.client.post(RUN, json=_request(spec, lab.archive))
    data = _wire(response)
    assert data["evidence"]["moments"]["sharpe"] is None
    assert data["evidence"]["moments"]["skewness"] is None
    assert data["placebo"]["histogram"]["bin_edges"] == [-1.0, None]
    assert data["non_finite"] == {
        "evidence.moments.sharpe": "non_finite",
        "evidence.moments.skewness": "non_finite",
        "placebo.histogram.bin_edges[1]": "non_finite",
    }
    assert "NaN" not in response.text
    assert "Infinity" not in response.text


def test_security_headers_on_static_json_and_errors(lab: Lab) -> None:
    for url in (
        "/",
        "/app.js",
        "/spike/",
        "/spike/app.css",
        "/terms.html",
        "/privacy.html",
        STATUS,
        "/api/missing",
        "/missing",
    ):
        response = lab.client.get(url)
        if url in {"/terms.html", "/privacy.html"}:
            assert response.status_code == HTTPStatus.OK
            assert response.headers["content-type"].startswith("text/html")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"
        csp = response.headers["content-security-policy"]
        assert "script-src 'self'" in csp
        assert "style-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "form-action 'self'" in csp
        assert "unsafe-eval" not in csp
        assert "unsafe-inline" not in csp
    _wire(lab.client.get("/api/missing"), HTTPStatus.NOT_FOUND)


def test_rate_groups_burst_refill_and_ip_isolation(lab: Lab, spec: dict[str, Any]) -> None:
    rate = Rate(60, 2)
    limits = Limits(rates={"normalize": rate, "registry_status": rate, "registry_unsigned": rate, "read": rate})
    app = create_app(clock=lab.clock, cohort_dir=lab.archive.parent, limits=limits)
    ip1 = TestClient(app, client=("192.0.2.1", 5000))
    ip2 = TestClient(app, client=("192.0.2.2", 5000))
    for _ in range(2):
        _wire(ip1.post(NORMALIZE, json=spec))
    throttled = ip1.post(NORMALIZE, json=spec, headers={"X-Forwarded-For": "192.0.2.2"})
    _wire(throttled, HTTPStatus.TOO_MANY_REQUESTS)
    assert throttled.headers["retry-after"] == "1"
    _wire(ip2.post(NORMALIZE, json=spec))
    _wire(ip1.get(STATUS))
    for _ in range(2):
        _wire(ip1.get("/api/registry/invalid/status"), HTTPStatus.UNPROCESSABLE_CONTENT)
        _wire(ip1.post("/api/registry/unsigned", json={}), HTTPStatus.UNPROCESSABLE_CONTENT)
    _wire(ip1.get(f"/api/registry/{Signature.default()}/status"), HTTPStatus.TOO_MANY_REQUESTS)
    _wire(ip1.post("/api/registry/unsigned", json={}), HTTPStatus.TOO_MANY_REQUESTS)
    lab.clock.now += 1
    _wire(ip1.post(NORMALIZE, json=spec))


@pytest.mark.parametrize("trust_proxy", [False, True])
def test_fly_header_only_keys_rate_limits_when_enabled(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, *, trust_proxy: bool
) -> None:
    monkeypatch.setenv("PLACEBO_TRUST_FLY_PROXY", str(trust_proxy).lower())
    app = create_app(cohort_dir=lab.archive.parent, clock=lab.clock, limits=Limits(rates={"read": Rate(1, 1)}))
    proxy = TestClient(app, client=("192.0.2.1", 5000))
    api = "/api/spec/examples"
    first = {"Fly-Client-IP": "2001:db8::1"}
    second = {"Fly-Client-IP": "2001:db8::2"}
    assert proxy.get(api, headers=first).status_code == HTTPStatus.OK
    assert proxy.get(api, headers=first).status_code == HTTPStatus.TOO_MANY_REQUESTS
    assert proxy.get(api, headers=second).status_code == (
        HTTPStatus.OK if trust_proxy else HTTPStatus.TOO_MANY_REQUESTS
    )
    if trust_proxy:
        assert proxy.get(api, headers={"Fly-Client-IP": "2001:db8:0::1"}).status_code == HTTPStatus.TOO_MANY_REQUESTS
        assert proxy.get(api, headers={"Fly-Client-IP": "invalid"}).status_code == HTTPStatus.OK
        assert proxy.get(api, headers={"Fly-Client-IP": "also invalid"}).status_code == HTTPStatus.TOO_MANY_REQUESTS


def test_healthz_requires_neither_archives_nor_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the liveness check should not consult dependencies")

    monkeypatch.setattr(bootstrap, "read_cohort_summaries", forbidden)
    monkeypatch.setattr(bootstrap, "read_build_info", forbidden)
    response = TestClient(create_app()).get("/healthz")
    assert response.status_code == HTTPStatus.OK
    assert response.text == "ok"


def test_run_slots_are_shared_across_apps(lab: Lab, spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    entered = Barrier(3)
    release = Event()

    def busy(*_args: object, **_kwargs: object) -> None:
        entered.wait(timeout=10)
        release.wait(timeout=10)
        raise PlaceboError("test run ended")

    monkeypatch.setattr(bootstrap, "run_evidence", busy)
    limits = Limits(run_wait_seconds=0.05)
    other_client = TestClient(create_app(cohort_dir=lab.archive.parent, clock=lab.clock, limits=limits))
    request = _request(spec, lab.archive)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lab.client.post, RUN, json=request)
        second = pool.submit(other_client.post, RUN, json=request)
        try:
            entered.wait(timeout=10)
            blocked = other_client.post(RUN, json=request)
            assert blocked.headers["retry-after"] == "1"
            _wire(blocked, HTTPStatus.SERVICE_UNAVAILABLE)
            _wire(other_client.get(STATUS))
        finally:
            release.set()
        for response in (first.result(timeout=10), second.result(timeout=10)):
            error = _wire(response, HTTPStatus.UNPROCESSABLE_CONTENT)
            assert error["detail"] == "The request could not be processed."


@pytest.mark.parametrize("failure", [RuntimeError, ValueError])
def test_internal_errors_have_envelope(lab: Lab, monkeypatch: pytest.MonkeyPatch, failure: type[Exception]) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise failure("test-only internal path /private/example")

    monkeypatch.setattr(bootstrap, "read_cohort_summaries", fail)
    error = _wire(lab.client.get(STATUS), HTTPStatus.INTERNAL_SERVER_ERROR)
    assert error["detail"] == "Internal server error."


def test_build_info_failure_keeps_json_error_and_security_headers(lab: Lab) -> None:
    def fail() -> None:
        raise RuntimeError("build-info could not be read")

    lab.client.app.state.build_info = fail
    response = TestClient(lab.client.app, raise_server_exceptions=False).get(STATUS)
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "detail": "Internal server error.",
        "provenance": {
            "computed_by": "Placebo",
            "semantics_version": SEMANTICS_VERSION,
            "git_sha": None,
            "dirty": None,
        },
        "attribution": [],
    }


def test_synthetic_seed_mode_reports_no_attempts_as_null(lab: Lab, spec: dict[str, Any]) -> None:
    spec["exit"]["max_hold_bars"] = 2048
    request = {"spec": spec, "cohort": {"synthetic_seed": 123}}
    response = lab.client.post(RUN, json=request)
    result = _wire(response)
    assert result["label"] == "synthetic"
    assert result["placebo"]["n_attempts"] == 0
    assert result["placebo"]["t_obs"] is None
    assert result["placebo"]["p_value"] is None
    assert result["placebo"]["adjusted_p_value"] is None
    assert result["verdict"]["status"] == "inconclusive"
    assert result["verdict"]["reason"] == "The strategy produced no uncensored attempts."
    assert result["evidence"]["dsr"]["status"] == "undefined_sharpe"
    assert "NaN" not in response.text
    assert "Infinity" not in response.text


def test_summary_cache_refreshes_when_archive_changes(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = run_cohort_loader.load_run_cohort

    def track(reference: str, *, cohort_dir: Path, clock: Clock) -> object:
        calls.append(reference)
        return original(reference, cohort_dir=cohort_dir, clock=clock)

    monkeypatch.setattr(run_cohort_loader, "load_run_cohort", track)
    stamps = lab.archive.stat()
    for _ in range(2):
        _wire(lab.client.get(STATUS))
    assert calls == [lab.archive.stem]
    utime(lab.archive, ns=(stamps.st_atime_ns, stamps.st_mtime_ns + 1_000_000_000))
    _wire(lab.client.get(STATUS))
    assert calls == [lab.archive.stem, lab.archive.stem]
    with lab.archive.open("ab") as archive:
        archive.write(b"\n")
    utime(lab.archive, ns=(stamps.st_atime_ns, stamps.st_mtime_ns + 1_000_000_000))
    _wire(lab.client.get(STATUS))
    assert calls == [lab.archive.stem, lab.archive.stem, lab.archive.stem]
