import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import CohortBuilder
from placebo.application.use_cases.forward_evaluate import (
    ForwardCohort,
    ForwardCounts,
    ForwardRegistration,
    ForwardResult,
    ForwardRowStatus,
    ForwardSpec,
)
from placebo.application.use_cases.run_strategy import BuildInfo, SemanticsManifest
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.domain.stats.verdict import conclusive_verdict, inconclusive_verdict
from placebo.domain.universe.migration import WSOL_MINT
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.routers import registry_browser
from placebo.interfaces.http.schemas import RegistryDetailResponse
from placebo.interfaces.published_forward import parse_forward, publish_forward
from tests.application.use_cases.test_forward_evaluate import BLOCK, T0, Chain

_CHECKOUT = Path(__file__).resolve().parents[4]


@pytest.fixture
def publication(tmp_path: Path) -> tuple[RegistrationPayload, Chain, ForwardResult, Path]:
    raw = (_CHECKOUT / "registry/batch-2.json").read_bytes()
    payload = RegistrationPayload.from_json(raw)
    chain = Chain(payload)
    path = tmp_path / "registry" / "forward" / f"{payload.batch}.json"
    path.parent.mkdir(parents=True)
    (path.parent.parent / f"{payload.batch}.json").write_bytes(raw)
    result = ForwardResult(
        batch=payload.batch,
        payload_sha256=payload.sha256(),
        registration=ForwardRegistration(chain.tx.signature, chain.tx.slot, BLOCK),
        as_of=payload.report_at,
        report_at=payload.report_at,
        t_end=payload.t_end,
        cutoff_unix=payload.t_end,
        status="final",
        n_trials=payload.n_trials,
        replicates=PLACEBO_B,
        cohort=ForwardCohort(
            "c" * 64,
            "d" * 64,
            T0,
            BLOCK,
            payload.t_end,
            42,
            0,
            (),
            "coingecko",
            ("authority",),
            (),
            CohortBuilder("a" * 40, False, "b" * 64),
        ),
        provenance=BuildInfo(SemanticsManifest(**payload.semantics), "a" * 40, False, "b" * 64),
        specs=tuple(
            ForwardSpec(
                h,
                "A failed spec",
                "failed",
                reason="fixture failure",
                verdict=inconclusive_verdict("The strategy could not be evaluated."),
            )
            for h in payload.specs
        ),
    )
    return payload, chain, result, path


def _provisional(result: ForwardResult) -> ForwardResult:
    cutoff = result.t_end - 300
    return replace(
        result,
        as_of=result.report_at - 1,
        status="provisional",
        cutoff_unix=cutoff,
        cohort=replace(result.cohort, migration_end_unix=cutoff),
        specs=tuple(replace(row, verdict=None) for row in result.specs),
    )


def test_publish_forward_canonical_and_monotonic(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    publish_forward(path, replace(result, as_of=result.as_of + 60))
    raw = path.read_bytes()
    assert parse_forward(raw).model_dump(mode="json") == json.loads(raw)
    assert raw == json.dumps(json.loads(raw), sort_keys=True, indent=2, allow_nan=False).encode("ascii") + b"\n"
    with pytest.raises(ValueError, match="older as_of"):
        publish_forward(path, result)
    with pytest.raises(ValueError, match="provisional"):
        publish_forward(path, _provisional(result))
    assert path.read_bytes() == raw


def test_publish_forward_round_trips_exclusions_and_reads_legacy_results(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    publish_forward(path, result)
    legacy = json.loads(path.read_bytes())
    legacy["version"] = 1
    del legacy["cohort"]["coingecko_unindexed_pool_ids"]
    del legacy["cohort"]["coingecko_unindexed_pool_count"]
    parsed = parse_forward(json.dumps(legacy).encode())
    assert parsed.cohort.coingecko_unindexed_pool_ids == []
    assert parsed.cohort.coingecko_unindexed_pool_count == 0

    cohort = replace(
        result.cohort,
        pools_with_candles=195,
        no_trade_pools=3,
        coingecko_unindexed_pool_ids=("1" * 32, WSOL_MINT),
        coingecko_unindexed_pool_count=2,
    )
    publish_forward(path, replace(result, cohort=cohort))
    parsed = parse_forward(path.read_bytes())
    current_version = 2
    assert parsed.version == current_version
    assert parsed.cohort.coingecko_unindexed_pool_ids == ["1" * 32, WSOL_MINT]
    assert parsed.cohort.coingecko_unindexed_pool_count == len(cohort.coingecko_unindexed_pool_ids)
    assert parsed.model_dump(mode="json") == json.loads(path.read_bytes())

    with pytest.raises(ValidationError, match="too_many_unindexed"):
        publish_forward(path, replace(result, cohort=replace(cohort, pools_with_candles=194)))
    with pytest.raises(ValidationError, match="Inconsistent CoinGecko unindexed census"):
        publish_forward(path, replace(result, cohort=replace(cohort, coingecko_unindexed_pool_count=1)))


@pytest.mark.parametrize("stripped", [("ids",), ("count",), ("ids", "count")])
def test_current_publication_rejects_stripped_disclosure(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], stripped: tuple[str, ...]
) -> None:
    _, _, result, path = publication
    cohort = replace(
        result.cohort,
        pools_with_candles=99,
        coingecko_unindexed_pool_ids=(WSOL_MINT,),
        coingecko_unindexed_pool_count=1,
    )
    publish_forward(path, replace(result, cohort=cohort))
    document = json.loads(path.read_bytes())
    for field in stripped:
        del document["cohort"][f"coingecko_unindexed_pool_{field}"]
    with pytest.raises(ValidationError, match="Field required"):
        parse_forward(json.dumps(document).encode())


@pytest.mark.parametrize("version", [1, 2])
def test_publication_rejects_pool_lookup_provenance_with_zero_exclusions(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], version: int
) -> None:
    _, _, result, path = publication
    cohort = replace(
        result.cohort,
        pools_with_candles=99,
        coingecko_endpoints=("/onchain/networks/solana/pools/{pool}",),
        coingecko_unindexed_pool_ids=(WSOL_MINT,),
        coingecko_unindexed_pool_count=1,
    )
    publish_forward(path, replace(result, cohort=cohort))
    document = json.loads(path.read_bytes())
    document["version"] = version
    assert parse_forward(json.dumps(document).encode()).cohort.coingecko_unindexed_pool_count == 1
    if version == 1:
        del document["cohort"]["coingecko_unindexed_pool_ids"]
        del document["cohort"]["coingecko_unindexed_pool_count"]
    else:
        document["cohort"].update(coingecko_unindexed_pool_ids=[], coingecko_unindexed_pool_count=0)
    with pytest.raises(ValidationError, match="Pool lookup provenance requires a CoinGecko exclusion"):
        parse_forward(json.dumps(document).encode())


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "ids",
    [("",), (" ",), ("0" * 32,), ("1" * 31,), ("1" * 33,), (WSOL_MINT, WSOL_MINT)],
)
def test_published_exclusion_ids_are_unique_canonical_solana_public_keys(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], version: int, ids: tuple[str, ...]
) -> None:
    _, _, result, path = publication
    publish_forward(path, result)
    document = json.loads(path.read_bytes())
    document["version"] = version
    document["cohort"].update(
        pools_with_candles=198, coingecko_unindexed_pool_ids=ids, coingecko_unindexed_pool_count=len(ids)
    )
    with pytest.raises(ValidationError, match=r"Solana public key|Inconsistent CoinGecko unindexed census"):
        parse_forward(json.dumps(document).encode())


def test_publish_forward_refuses_dirty_and_diagnostic(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    with pytest.raises(ValueError, match="dirty"):
        publish_forward(path, replace(result, provenance=replace(result.provenance, dirty=True)))
    with pytest.raises(ValueError, match="diagnostic"):
        publish_forward(path, replace(result, replicates=PLACEBO_B - 1))
    assert not path.exists()


@pytest.fixture
def forward_client(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    payload, chain, _, path = publication

    @contextmanager
    def registry_chain() -> Generator[Chain]:
        yield chain

    monkeypatch.setattr(bootstrap, "solana_registry_chain", registry_chain)
    monkeypatch.setattr(registry_browser, "_PAYLOADS", path.parent.parent)
    monkeypatch.setattr(registry_browser, "_FORWARD", path.parent)
    return TestClient(create_app(clock=lambda: payload.report_at + 100))


@pytest.mark.parametrize("provisional", [True, False])
def test_registry_shows_matching_forward(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    provisional: bool,
) -> None:
    payload, _, result, path = publication
    if provisional:
        result = _provisional(result)
    publish_forward(path, result)
    response = forward_client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert data["s15_verified"]
    assert data["forward"] == json.loads(path.read_bytes())
    step = next(s for s in data["steps"] if s["id"] == "forward")
    assert step["status"] == "pass"
    if provisional:
        assert step["detail"] == (
            "Provisional forward result as of 2026-12-12 23:59:59 UTC; the verdict is fixed at 2026-12-13 00:00:00 UTC"
        )
    else:
        assert step["detail"] == "Final forward result (cutoff 2026-12-13 00:00:00 UTC)"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("batch", "other"),
        ("payload_sha256", "a" * 64),
        ("registration.signature", "different-signature"),
        ("registration.slot", 500000000),
        ("registration.block_time", BLOCK + 1),
        ("report_at", 1797000000),
        ("t_end", 1797000000),
        ("specs.0.spec_sha256", "1" * 64),
        ("n_trials", 1),
        ("provenance.semantics.reference_sha256", "f" * 64),
        ("cutoff_unix", 1798000200),
        ("status", "provisional"),
        ("as_of", BLOCK),
        ("cohort.migration_start_unix", BLOCK + 1),
        ("cohort.candle_provider", "fixture"),
        ("cohort.builder.source_sha256", "9" * 64),
        ("cohort.builder.dirty", True),
        ("cohort.uncovered_authorities", ["authority"]),
    ],
)
def test_registry_refuses_mismatching_forward(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    field: str,
    value: object,
) -> None:
    payload, _, result, path = publication
    publish_forward(path, result)
    document = json.loads(path.read_bytes())
    parent = document
    parts = field.split(".")
    for part in parts[:-1]:
        parent = parent[int(part) if part.isdigit() else part]
    parent[parts[-1]] = value
    path.write_text(json.dumps(document))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["forward"] is None
    step = next(s for s in data["steps"] if s["id"] == "forward")
    assert step["status"] == "fail"
    assert step["detail"] == "Published forward result does not match this registration"


def test_registry_hides_forward_for_unverified_authority(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
) -> None:
    payload, chain, result, path = publication
    chain.activation += 1
    publish_forward(path, result)
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert not data["s15_verified"]
    assert data["forward"] is None
    assert next(s for s in data["steps"] if s["id"] == "forward")["detail"].startswith(
        "No forward result has been published"
    )


def test_registry_hides_forward_when_s15_provenance_fails(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient
) -> None:
    payload, chain, result, path = publication
    unverified = replace(payload, git_commit="e" * 40)
    chain.tx = Chain(unverified).tx
    (path.parent.parent / path.name).write_bytes(unverified.canonical_bytes())
    publish_forward(path, replace(result, payload_sha256=unverified.sha256()))
    response = forward_client.get(f"/api/registry/{unverified.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert not data["s15_verified"]
    assert data["forward"] is None
    assert next(s for s in data["steps"] if s["id"] == "onchain_memo")["status"] == "pass"


@pytest.mark.parametrize("malformed", ["duplicate", "unknown", "missing", "wrong_type", "bad_utf8"])
def test_registry_hides_malformed_forward(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    malformed: str,
) -> None:
    payload, _, result, path = publication
    publish_forward(path, result)
    raw = path.read_bytes()
    doc = json.loads(raw)
    match malformed:
        case "duplicate":
            raw = b'{"batch":"duplicate",' + raw[1:]
        case "unknown":
            doc["specs"][0]["raw_candles"] = []
        case "missing":
            del doc["provenance"]["dirty"]
        case "wrong_type":
            doc["registration"]["slot"] = True
        case "bad_utf8":
            raw = b"\xff"
    if malformed in {"missing", "unknown", "wrong_type"}:
        raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    response = forward_client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["forward"] is None


@pytest.mark.parametrize("provisional", [True, False])
def test_registry_rejects_forward_ahead_of_application_clock(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient, provisional: bool
) -> None:
    payload, _, result, path = publication
    if provisional:
        result = _provisional(result)
    publish_forward(path, result)
    forward_client.app.state.clock = lambda: result.as_of - 1
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["forward"] is None
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "fail"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "\ud800"),
        ("p_value", 0.1),
        ("reason", ""),
        ("low_trades", True),
        ("unreliable", True),
        ("status", "ok"),
        ("verdict", {"status": "inconclusive", "reason": None, "text": "Forged."}),
    ],
)
def test_registry_rejects_inconsistent_or_unencodable_rows(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    field: str,
    value: object,
) -> None:
    payload, _, result, path = publication
    publish_forward(path, result)
    document = json.loads(path.read_bytes())
    document["specs"][0][field] = value
    path.write_text(json.dumps(document))
    response = forward_client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert data["forward"] is None
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "fail"


def test_registry_detail_models_are_strict(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
) -> None:
    payload, _, _, _ = publication
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    for changes in (
        {"records": [{}]},
        {"steps": [dict(data["steps"][0], status="invalid")]},
        {"s15_verified": "true"},
        {"extra": True},
    ):
        with pytest.raises(ValidationError):
            RegistryDetailResponse.model_validate({**data, **changes})


def test_registry_marks_unknown_evaluator_code_self_reported(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient
) -> None:
    payload, _, result, path = publication
    publish_forward(path, result)
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["evaluator_code"] == "self_reported"


@pytest.mark.parametrize("matches", [True, False])
def test_registry_verifies_evaluator_commit_and_source_together(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient, matches: bool
) -> None:
    payload, _, result, path = publication
    # Derived from the src/placebo Python files in a Git archive of the registered batch-2 commit.
    source = "1f3dbb6dfdf0b175644c552be4e564a4aff78205172a182b69ac2b4ab557ea8b" if matches else "b" * 64
    publish_forward(
        path,
        replace(
            result,
            provenance=replace(result.provenance, git_sha=payload.git_commit, source_sha256=source),
            cohort=replace(result.cohort, builder=replace(result.cohort.builder, source_sha256=source)),
        ),
    )
    response = forward_client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert data["s15_verified"]
    assert data["evaluator_code"] == ("verified" if matches else "self_reported")
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "pass"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "no_trades"),
        ("status", "censored"),
        ("status", "no_signal"),
        ("p_value", -0.01),
        ("adjusted_p_value", 0.001),
        ("collision_rate", 0.017),
        ("unreliable", True),
        ("low_trades", False),
        (
            "counts",
            {
                "decisions": 3,
                "attempts": 2,
                "filled": 0,
                "unfilled": 1,
                "slippage_rejected": 0,
                "written_off": 0,
                "censored": 0,
            },
        ),
    ],
)
def test_registry_recomputes_successful_forward_rows(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    field: str,
    value: object,
) -> None:
    payload, _, result, path = publication
    stats = ForwardSpec(
        payload.specs[0],
        "Two attempts",
        "ok",
        counts=ForwardCounts(3, 2, 1, 1, 0, 0, 1),
        t_obs=0.1,
        realistic_mean_net_return=0.1,
        p_value=0.2,
        adjusted_p_value=sidak_adjusted_p_value(0.2, result.n_trials),
        sidak_fraction_of_notional=0.3,
        collisions=200,
        collision_rate=0.01,
        low_trades=True,
        verdict=conclusive_verdict("indistinguishable_from_luck"),
    )
    publish_forward(path, replace(result, specs=(stats, *result.specs[1:])))
    document = json.loads(path.read_bytes())
    document["specs"][0][field] = value
    path.write_text(json.dumps(document))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["forward"] is None
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "fail"


def test_new_forward_publication_can_replace_legacy_provisional(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    publish_forward(path, _provisional(result))
    previous = json.loads(path.read_bytes())
    previous["version"] = 1
    previous["cohort"].pop("builder")
    previous["cohort"].pop("candle_provider")
    previous["cohort"]["survivors"] = 42
    path.write_text(json.dumps(previous))
    publish_forward(path, result)
    assert parse_forward(path.read_bytes()).status == "final"


@pytest.mark.parametrize(
    ("status", "counts"),
    [("censored", ForwardCounts(12, 0, 0, 0, 0, 0, 12)), ("no_signal", ForwardCounts(0, 0, 0, 0, 0, 0, 0))],
)
def test_registry_accepts_consistent_rows_without_attempts(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    status: ForwardRowStatus,
    counts: ForwardCounts,
) -> None:
    payload, _, result, path = publication
    row = ForwardSpec(
        payload.specs[0],
        "No settled attempts",
        status,
        counts=counts,
        collisions=0,
        low_trades=True,
        verdict=inconclusive_verdict("The strategy produced no uncensored attempts."),
    )
    publish_forward(path, replace(result, specs=(row, *result.specs[1:])))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["forward"]["specs"][0]["status"] == status


def test_registry_accepts_no_trades_with_uncensored_unfilled_attempts(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
) -> None:
    payload, _, result, path = publication
    row = ForwardSpec(
        payload.specs[0],
        "Unfilled",
        "no_trades",
        counts=ForwardCounts(2, 2, 0, 1, 1, 0, 0),
        collisions=0,
        collision_rate=0.0,
        low_trades=True,
        t_obs=0.0,
        realistic_mean_net_return=0.0,
        p_value=1.0,
        adjusted_p_value=1.0,
        verdict=inconclusive_verdict("The placebo distribution has no spread."),
    )
    publish_forward(path, replace(result, specs=(row, *result.specs[1:])))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["forward"]["specs"][0]["status"] == "no_trades"
