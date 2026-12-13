import json
from collections import OrderedDict
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from placebo import bootstrap
from placebo.application.use_cases.build_cohort import COINGECKO_POOL_LOOKUP_ENDPOINT, CohortBuilder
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
from placebo.domain.stats.verdict import Verdict, conclusive_verdict, inconclusive_verdict
from placebo.domain.universe.migration import WSOL_MINT
from placebo.interfaces.http import registry_verification
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.routers import registry_browser
from placebo.interfaces.http.schemas import RegistryDetailResponse
from placebo.interfaces.published_forward import parse_forward, publish_forward
from placebo.interfaces.registry_provenance import committed_spec_preimages
from placebo.interfaces.spec_input import parse_spec_json
from tests.application.use_cases.test_forward_evaluate import BLOCK, T0, Chain

_CHECKOUT = Path(__file__).resolve().parents[4]
_CANDLE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/ohlcv/minute"
_LISTING_ENDPOINT = "/onchain/pools/megafilter"
_TRADE_ENDPOINT = "/onchain/networks/solana/pools/{pool}/trades/range"
_PUBLIC_EVALUATOR = "28c8334bfbefea4bc57feeacc33e96cb853410e1"
_SAME_SOURCE_BUILDER = "01121d507ea5b50a03211dc9b2b7255dc05968e1"
_PUBLISHED_REGISTRATIONS = {
    # Finalized transaction metadata from registry/README.md, independent of the forward aggregates.
    "batch-1": (
        "63WmHRzZiis411XF8RJQWZxPcxeuzWQDdHp2By8e4AT4NMy6QYKtMn8Fb2yDuyGKPpJsYzWc1b3CNorydb9rvBNB",
        476980423,
        1796302946,
    ),
    "batch-2": (
        "2HGqY2Rozt7baxEz9eyxur47iuihPPoBEFSLgHDEWvYFfK5BN8mxpk8J9LSKsW4f9eo6EsDpVZqRCvZbn5D3CC3p",
        477349226,
        1796382016,
    ),
}


@pytest.fixture
def publication(
    tmp_path: Path, registered_names: dict[str, str | None]
) -> tuple[RegistrationPayload, Chain, ForwardResult, Path]:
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
            (_CANDLE_ENDPOINT, _LISTING_ENDPOINT),
            "coingecko",
            ("authority",),
            (),
            CohortBuilder("a" * 40, False, "b" * 64),
        ),
        provenance=BuildInfo(SemanticsManifest(**payload.semantics), "a" * 40, False, "b" * 64),
        specs=tuple(
            ForwardSpec(
                h,
                registered_names[h],
                "failed",
                reason="fixture failure",
                verdict=inconclusive_verdict("The strategy could not be evaluated."),
            )
            for h in payload.specs
        ),
    )
    return payload, chain, result, path


@pytest.fixture(scope="module")
def registered_names() -> dict[str, str | None]:
    payload = RegistrationPayload.from_json((_CHECKOUT / "registry/batch-2.json").read_bytes())
    preimages = committed_spec_preimages(payload.git_commit, set(payload.specs), cwd=_CHECKOUT, original_blobs=True)
    return {digest: parse_spec_json(raw.encode("utf-8")).name for digest, raw in preimages.items()}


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
        coingecko_endpoints=(COINGECKO_POOL_LOOKUP_ENDPOINT, _CANDLE_ENDPOINT, _TRADE_ENDPOINT, _LISTING_ENDPOINT),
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
        coingecko_endpoints=(COINGECKO_POOL_LOOKUP_ENDPOINT, _CANDLE_ENDPOINT, _LISTING_ENDPOINT),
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
        coingecko_endpoints=(COINGECKO_POOL_LOOKUP_ENDPOINT, _CANDLE_ENDPOINT, _LISTING_ENDPOINT),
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


def test_publish_forward_refuses_dirty_diagnostic_or_mismatched_builder(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    with pytest.raises(ValueError, match="dirty"):
        publish_forward(path, replace(result, provenance=replace(result.provenance, dirty=True)))
    with pytest.raises(ValueError, match="diagnostic"):
        publish_forward(path, replace(result, replicates=PLACEBO_B - 1))
    cohort = replace(result.cohort, builder=replace(result.cohort.builder, source_sha256="9" * 64))
    with pytest.raises(ValueError, match="builder source_sha256 differs"):
        publish_forward(path, replace(result, cohort=cohort))
    assert not path.exists()


def test_publish_forward_accepts_builder_at_different_commit_with_same_source(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
) -> None:
    _, _, result, path = publication
    builder = CohortBuilder(
        _SAME_SOURCE_BUILDER, False, bootstrap.committed_source_digest(_SAME_SOURCE_BUILDER, cwd=_CHECKOUT)
    )
    provenance = replace(
        result.provenance,
        git_sha=_PUBLIC_EVALUATOR,
        source_sha256=bootstrap.committed_source_digest(_PUBLIC_EVALUATOR, cwd=_CHECKOUT),
    )
    publish_forward(path, replace(result, cohort=replace(result.cohort, builder=builder), provenance=provenance))
    assert parse_forward(path.read_bytes()).cohort.builder.git_sha == builder.git_sha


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


@pytest.mark.parametrize("path", sorted((_CHECKOUT / "registry/forward").glob("*.json")), ids=lambda path: path.stem)
def test_registry_verifies_committed_forward_publications(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = RegistrationPayload.from_json((path.parent.parent / path.name).read_bytes())
    signature, slot, block_time = _PUBLISHED_REGISTRATIONS[payload.batch]
    chain = Chain(payload)
    chain.tx = replace(chain.tx, signature=signature, slot=slot, block_time=block_time)

    @contextmanager
    def registry_chain() -> Generator[Chain]:
        yield chain

    monkeypatch.setattr(bootstrap, "solana_registry_chain", registry_chain)
    monkeypatch.setattr(registry_browser, "_PAYLOADS", path.parent.parent)
    monkeypatch.setattr(registry_browser, "_FORWARD", path.parent)
    document = json.loads(path.read_bytes())
    client = TestClient(create_app(clock=lambda: max(payload.report_at, document["as_of"])))
    response = client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert data["s15_verified"]
    assert all(step["status"] == "pass" for step in data["steps"]), data["steps"]
    assert data["forward"] == document
    assert data["evaluator_code"] == "verified"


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
        ("specs.0.name", "grad-age-6-control"),
        ("specs.0.name", None),
        ("n_trials", 1),
        ("provenance.semantics.reference_sha256", "f" * 64),
        ("cutoff_unix", 1798000200),
        ("status", "provisional"),
        ("as_of", BLOCK),
        ("cohort.migration_start_unix", BLOCK + 1),
        ("cohort.candle_provider", "fixture"),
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


def test_registry_accepts_an_omitted_name_for_an_unnamed_committed_spec(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, _, result, path = publication
    blobs = bootstrap.committed_json_blobs
    digest = payload.specs[0]
    original = committed_spec_preimages(payload.git_commit, {digest}, cwd=_CHECKOUT, original_blobs=True)

    def unnamed_blobs(
        commit: str, pathspec: str, *, recursive: bool = False, cwd: Path | None = None
    ) -> Iterator[bytes]:
        for raw in blobs(commit, pathspec, recursive=recursive, cwd=cwd):
            if pathspec == "specs/" and raw == original[digest].encode("utf-8"):
                document = json.loads(raw)
                del document["name"]
                yield json.dumps(document).encode()
            else:
                yield raw

    monkeypatch.setattr(bootstrap, "committed_json_blobs", unnamed_blobs)
    monkeypatch.setattr(registry_verification, "_published", OrderedDict())
    row = replace(result.specs[0], name=None)
    publish_forward(path, replace(result, specs=(row, *result.specs[1:])))
    document = json.loads(path.read_bytes())
    del document["specs"][0]["name"]
    path.write_text(json.dumps(document))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["forward"]["specs"][0]["name"] is None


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
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "pass"


@pytest.mark.parametrize("mutation", [None, "evaluator_digest", "evaluator_commit"])
def test_registry_verifies_evaluator_commit_and_source_together(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    mutation: str | None,
) -> None:
    payload, _, result, path = publication
    # Derived from the src/placebo Python files in a Git archive of the registered batch-2 commit.
    source = "1f3dbb6dfdf0b175644c552be4e564a4aff78205172a182b69ac2b4ab557ea8b"
    publish_forward(
        path,
        replace(
            result,
            provenance=replace(result.provenance, git_sha=payload.git_commit, source_sha256=source),
            cohort=replace(result.cohort, builder=CohortBuilder(payload.git_commit, False, source)),
        ),
    )
    document = json.loads(path.read_bytes())
    if mutation == "evaluator_digest":
        document["provenance"]["source_sha256"] = "b" * 64
    elif mutation == "evaluator_commit":
        document["provenance"]["git_sha"] = "39995506f02ad9ffce9f239e542ccd8b8772d434"
    path.write_text(json.dumps(document))
    response = forward_client.get(f"/api/registry/{payload.sha256()}")
    assert response.status_code == HTTPStatus.OK
    data = response.json()
    assert data["s15_verified"]
    step = next(step for step in data["steps"] if step["id"] == "forward")
    matches = mutation is None
    assert step["status"] == ("pass" if matches else "fail")
    assert data["evaluator_code"] == ("verified" if matches else None)
    if not matches:
        assert data["forward"] is None
        assert "digest does not match" in step["detail"]


@pytest.mark.parametrize(
    ("builder_commit", "source_override", "expected_code"),
    [
        (_SAME_SOURCE_BUILDER, None, "verified"),
        ("0" * 40, None, "self_reported"),
        (None, None, None),
        (_PUBLIC_EVALUATOR, "9" * 64, None),
    ],
    ids=["same-source", "unavailable-builder", "different-source", "conflicting-digests"],
)
def test_registry_resolves_cohort_builder_provenance(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    builder_commit: str | None,
    source_override: str | None,
    expected_code: str | None,
) -> None:
    payload, _, result, path = publication
    source = bootstrap.committed_source_digest(_PUBLIC_EVALUATOR, cwd=_CHECKOUT)
    result = replace(
        result,
        provenance=replace(result.provenance, git_sha=_PUBLIC_EVALUATOR, source_sha256=source),
        cohort=replace(result.cohort, builder=CohortBuilder(_PUBLIC_EVALUATOR, False, source)),
    )
    publish_forward(path, result)
    document = json.loads(path.read_bytes())
    document["cohort"]["builder"].update(
        git_sha=builder_commit or payload.git_commit, source_sha256=source_override or source
    )
    path.write_text(json.dumps(document))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    step = next(step for step in data["steps"] if step["id"] == "forward")
    assert data["evaluator_code"] == expected_code
    if expected_code is not None:
        assert data["forward"] == document
        assert step["status"] == "pass"
        return
    assert data["forward"] is None
    assert step["status"] == "fail"
    assert "Cohort builder" in step["detail"]


@pytest.mark.parametrize(
    ("omitted_endpoint", "pool_counts", "excluded"),
    [
        (_LISTING_ENDPOINT, (99, 0), False),
        (_CANDLE_ENDPOINT, (99, 0), False),
        (_CANDLE_ENDPOINT, (0, 1), False),
        (_TRADE_ENDPOINT, (99, 1), False),
        (COINGECKO_POOL_LOOKUP_ENDPOINT, (99, 0), True),
    ],
    ids=["listing", "candles", "candles-no-trade", "trade-range", "pool-lookup"],
)
def test_registry_requires_coingecko_endpoints(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path],
    forward_client: TestClient,
    omitted_endpoint: str,
    pool_counts: tuple[int, int],
    excluded: bool,
) -> None:
    payload, _, result, path = publication
    pools_with_candles, no_trade_pools = pool_counts
    endpoints = (_CANDLE_ENDPOINT, _LISTING_ENDPOINT)
    if no_trade_pools:
        endpoints = (_TRADE_ENDPOINT, *endpoints)
    if excluded:
        endpoints = (COINGECKO_POOL_LOOKUP_ENDPOINT, *endpoints)
    cohort = replace(
        result.cohort,
        pools_with_candles=pools_with_candles,
        no_trade_pools=no_trade_pools,
        coingecko_endpoints=endpoints,
        coingecko_unindexed_pool_ids=(WSOL_MINT,) if excluded else (),
        coingecko_unindexed_pool_count=int(excluded),
    )
    publish_forward(path, replace(result, cohort=cohort))
    document = json.loads(path.read_bytes())
    document["cohort"]["coingecko_endpoints"].remove(omitted_endpoint)
    path.write_text(json.dumps(document))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["s15_verified"]
    assert data["forward"] is None
    assert next(step for step in data["steps"] if step["id"] == "forward")["status"] == "fail"


def test_registry_accepts_empty_forward_census_with_only_listing_endpoint(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient
) -> None:
    payload, _, result, path = publication
    cohort = replace(result.cohort, pools_with_candles=0, coingecko_endpoints=(_LISTING_ENDPOINT,))
    rows = tuple(
        ForwardSpec(
            row.spec_sha256,
            row.name,
            "no_signal",
            counts=ForwardCounts(0, 0, 0, 0, 0, 0, 0),
            collisions=0,
            low_trades=True,
            verdict=inconclusive_verdict("The strategy produced no uncensored attempts."),
        )
        for row in result.specs
    )
    publish_forward(path, replace(result, cohort=cohort, specs=rows))
    data = forward_client.get(f"/api/registry/{payload.sha256()}").json()
    assert data["forward"] == json.loads(path.read_bytes())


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
    p_value = 2000 / (PLACEBO_B + 1)
    stats = ForwardSpec(
        payload.specs[0],
        result.specs[0].name,
        "ok",
        counts=ForwardCounts(3, 2, 1, 1, 0, 0, 1),
        t_obs=0.1,
        realistic_mean_net_return=0.1,
        p_value=p_value,
        adjusted_p_value=sidak_adjusted_p_value(p_value, result.n_trials),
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


@pytest.mark.parametrize(
    "mutation",
    ["zero_p", "off_grid_p", "excess_decisions", "contradictory_return", "zero_fills", "all_fills_written_off"],
)
def test_registry_rejects_impossible_statistics_when_dependent_fields_agree(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient, mutation: str
) -> None:
    payload, _, result, path = publication
    p_value = 1 / (PLACEBO_B + 1)
    row = ForwardSpec(
        payload.specs[0],
        result.specs[0].name,
        "ok",
        counts=ForwardCounts(30, 30, 15, 15, 0, 15, 0),
        t_obs=-0.1,
        realistic_mean_net_return=-0.1,
        p_value=p_value,
        adjusted_p_value=sidak_adjusted_p_value(p_value, result.n_trials),
        sidak_fraction_of_notional=0.3,
        collisions=0,
        collision_rate=0.0,
        verdict=conclusive_verdict("beats_placebo_unprofitable"),
    )
    publish_forward(path, replace(result, specs=(row, *result.specs[1:])))
    endpoint = f"/api/registry/{payload.sha256()}"
    assert forward_client.get(endpoint).json()["forward"] is not None
    document = json.loads(path.read_bytes())
    stats = document["specs"][0]
    if mutation == "zero_p":
        stats.update(p_value=0, adjusted_p_value=0)
    elif mutation == "off_grid_p":
        stats.update(
            p_value=0.2,
            adjusted_p_value=sidak_adjusted_p_value(0.2, result.n_trials),
            verdict=asdict(conclusive_verdict("indistinguishable_from_luck")),
        )
    elif mutation == "excess_decisions":
        stats["counts"].update(decisions=43, censored=13)
    elif mutation == "contradictory_return":
        stats.update(t_obs=0.1, verdict=asdict(conclusive_verdict("edge_survives_placebo")))
    else:
        stats.update(
            t_obs=0.1, realistic_mean_net_return=0.1, verdict=asdict(conclusive_verdict("edge_survives_placebo"))
        )
        if mutation == "zero_fills":
            stats["counts"].update(filled=0, unfilled=0, slippage_rejected=30, written_off=0)
            stats["status"] = "no_trades"
    path.write_text(json.dumps(document))
    data = forward_client.get(endpoint).json()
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
        result.specs[0].name,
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
        result.specs[0].name,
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


def test_registry_accepts_public_evaluator_zero_pnl_verdict(
    publication: tuple[RegistrationPayload, Chain, ForwardResult, Path], forward_client: TestClient
) -> None:
    payload, _, result, path = publication
    p_value = 1 / (PLACEBO_B + 1)
    row = ForwardSpec(
        payload.specs[0],
        result.specs[0].name,
        "no_trades",
        counts=ForwardCounts(28, 28, 0, 0, 28, 0, 0),
        t_obs=0.0,
        realistic_mean_net_return=0.0,
        p_value=p_value,
        adjusted_p_value=sidak_adjusted_p_value(p_value, result.n_trials),
        sidak_fraction_of_notional=0.3,
        collisions=0,
        collision_rate=0.0,
        low_trades=True,
        verdict=Verdict(
            "beats_placebo_unprofitable",
            "The strategy beats the placebo at 5% after the Šidák adjustment but still loses money.",
        ),
    )
    # Submit the public evaluator's wording directly, bypassing the current publisher.
    document = {"kind": "placebo/forward", "version": 2, **asdict(replace(result, specs=(row, *result.specs[1:])))}
    path.write_text(json.dumps(document))
    assert forward_client.get(f"/api/registry/{payload.sha256()}").json()["forward"] == json.loads(path.read_bytes())
