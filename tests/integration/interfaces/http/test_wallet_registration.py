import concurrent.futures
import json
from base64 import b64decode
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from http import HTTPStatus
from pathlib import Path
from subprocess import CompletedProcess
from threading import Event
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from solders.keypair import Keypair
from solders.signature import Signature
from solders.transaction import Transaction

from placebo import bootstrap
from placebo.application.ports_registry import RegistryChain
from placebo.application.use_cases.read_registry import RegistryIssue, RegistryRead
from placebo.application.use_cases.run_strategy import BuildInfo, SemanticsManifest
from placebo.domain.journal.chain import append_entry
from placebo.domain.registry.payload import (
    MEMO_PROGRAM_ADDRESS,
    REGISTRY_ACTIVATION_SLOT,
    REGISTRY_ADDRESS,
    RegistrationPayload,
)
from placebo.domain.spec.canonical import spec_sha256
from placebo.infrastructure import git_provenance
from placebo.interfaces.http import registry_cache
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.routers import registry_browser
from placebo.interfaces.spec_input import parse_spec_json

if TYPE_CHECKING:
    from tests.integration.interfaces.conftest import RegistryRpcMock

ROOT = Path(__file__).resolve().parents[4]
PUBLISHED = RegistrationPayload.from_json((ROOT / "registry/batch-1.json").read_bytes())
NOW = 1796227470
URL = "/api/registry"
STEP_IDS = (
    "onchain_memo",
    "payload_hash",
    "spec_preimages",
    "journal",
    "semantics",
    "canonicalizer",
    "before_t_end",
    "forward",
)


@pytest.fixture
def submission() -> dict[str, Any]:
    raw = (ROOT / "specs/examples/spike.json").read_bytes()
    spec = json.loads(raw)
    digest = spec_sha256(parse_spec_json(raw))
    entry = append_entry(
        None,
        spec_sha256=digest,
        status="ok",
        cohort_fingerprint="a" * 64,
        semantics_hash="b" * 64,
    )
    return {
        "payer": str(Keypair().pubkey()),
        "label": "my-strategy",
        "report_at": NOW + 7200,
        "specs": [spec],
        "journal": {"entries": [asdict(entry)], "specs": {digest: spec}},
    }


@pytest.fixture
def clean_build(monkeypatch: pytest.MonkeyPatch) -> BuildInfo:
    commit, manifest = bootstrap.frozen_manifest("HEAD", cwd=ROOT)
    build = BuildInfo(SemanticsManifest(**manifest), commit, False, "c" * 64)
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_kwargs: build)
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "true")
    return build


def test_registration_disabled(monkeypatch: pytest.MonkeyPatch, submission: dict[str, Any]) -> None:
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    client = TestClient(create_app(clock=lambda: NOW))
    availability = client.get("/api/status").json()["wallet_registration"]
    assert availability["enabled"] is False
    response = client.post(f"{URL}/payload", json=submission)
    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert response.json()["attribution"] == []


@pytest.mark.parametrize(
    ("value", "reason"), [("", "disabled"), ("maybe", "invalid server setting"), ("1", "invalid server setting")]
)
def test_registration_flag_overrides_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_build: BuildInfo, value: str, reason: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PLACEBO_WALLET_REGISTRATION=true\n", encoding="utf-8")
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", value)
    availability = TestClient(create_app(clock=lambda: NOW)).get("/api/status").json()["wallet_registration"]
    assert availability["enabled"] is False
    assert reason in availability["reason"]


@pytest.mark.parametrize(
    "input_change",
    [
        {"label": "batch-24"},
        {"label": "demo-other"},
        {"label": "My-label"},
        {"report_at": NOW + 3599},
        {"report_at": NOW + 366 * 86400 + 1},
        {"report_at": str(NOW + 3600)},
        {"specs": []},
        {"specs": [{}] * 17},
        {"journal": {"entries": [], "specs": {}}},
        {"payer": REGISTRY_ADDRESS},
        {"extra": "must not echo"},
    ],
)
@pytest.mark.usefixtures("clean_build")
def test_bad_submission_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    submission: dict[str, Any],
    input_change: dict[str, Any],
) -> None:
    def no_rpc() -> None:
        pytest.fail("invalid inputs should not reach RPC")

    monkeypatch.setattr(bootstrap, "solana_registry_chain", no_rpc)
    response = TestClient(create_app(clock=lambda: NOW)).post(f"{URL}/payload", json=submission | input_change)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.json()["attribution"] == []


@pytest.mark.parametrize("reason", ["dirty", "manifest", "canonicalizer"])
def test_unfit_build(
    monkeypatch: pytest.MonkeyPatch,
    submission: dict[str, Any],
    clean_build: BuildInfo,
    reason: str,
) -> None:
    if reason == "dirty":
        monkeypatch.setattr(bootstrap, "read_build_info", lambda **_kwargs: replace(clean_build, dirty=True))
    elif reason == "manifest":
        real_manifest = bootstrap.frozen_manifest

        def changed_head(revision: str, *, cwd: Path) -> tuple[str, dict[str, str]]:
            commit, manifest = real_manifest(revision, cwd=cwd)
            return commit, manifest | {"reference_sha256": "f" * 64}

        monkeypatch.setattr(bootstrap, "frozen_manifest", changed_head)
    else:
        monkeypatch.setattr(bootstrap, "canonicalizer_digest", lambda _sources: "f" * 64)
    client = TestClient(create_app(clock=lambda: NOW))
    availability = client.get("/api/status").json()["wallet_registration"]
    assert availability["enabled"] is False
    assert availability["reason"]
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.SERVICE_UNAVAILABLE


def test_prepare_user_registration(
    registry_rpc: RegistryRpcMock,
    submission: dict[str, Any],
    clean_build: BuildInfo,
) -> None:
    client = TestClient(create_app(clock=lambda: NOW))
    response = client.post(f"{URL}/payload", json=submission)
    assert response.status_code == HTTPStatus.OK, response.text
    result = response.json()
    payload = RegistrationPayload.from_json(result["canonical_payload"].encode())
    assert payload.git_commit == clean_build.git_sha
    assert payload.semantics == PUBLISHED.semantics
    assert payload.specs == tuple(result["spec_preimages"])
    assert payload.n_trials == 1
    assert payload.journal_head == submission["journal"]["entries"][0]["entry_hash"]
    assert result["journal"] == submission["journal"]
    assert result["provenance"]["blockhash_commitment"] == "confirmed"
    assert "commitment" not in result["provenance"]
    tx = Transaction.from_bytes(b64decode(result["transaction_base64"], validate=True))
    tx.sanitize()
    assert tx.signatures == [Signature.default()]
    assert tx.message.recent_blockhash == registry_rpc.blockhash
    keys = tx.message.account_keys
    assert str(keys[0]) == submission["payer"]
    memo, transfer = tx.message.instructions
    assert str(keys[memo.program_id_index]) == MEMO_PROGRAM_ADDRESS
    assert memo.data == payload.memo().encode("ascii")
    assert memo.accounts == b""
    assert bytes(transfer.data) == b"\x02" + bytes(11)
    assert [str(keys[index]) for index in transfer.accounts] == [submission["payer"], REGISTRY_ADDRESS]
    assert "sendTransaction" not in registry_rpc.methods


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.usefixtures("clean_build")
def test_already_finalized_payload(
    registry_rpc: RegistryRpcMock,
    submission: dict[str, Any],
    *,
    warm: bool,
) -> None:
    payer = Keypair()
    submission["payer"] = str(payer.pubkey())
    client = TestClient(create_app(clock=lambda: NOW))
    prepared = TestClient(create_app(clock=lambda: NOW)).post(f"{URL}/payload", json=submission).json()
    tx = Transaction.from_bytes(b64decode(prepared["transaction_base64"]))
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    if warm:
        assert client.get(URL).json()["records"][0]["memo_hash"] == prepared["payload_sha256"]
    registry_rpc.methods.clear()
    response = client.post(f"{URL}/payload", json=submission)
    assert response.status_code == HTTPStatus.CONFLICT
    assert "getLatestBlockhash" not in registry_rpc.methods
    if warm:
        assert registry_rpc.methods == []


@pytest.mark.usefixtures("clean_build")
def test_new_finality_expires_preexisting_index(
    registry_rpc: RegistryRpcMock,
    submission: dict[str, Any],
) -> None:
    payer = Keypair()
    submission["payer"] = str(payer.pubkey())
    app = create_app(clock=lambda: NOW)
    client = TestClient(app)
    assert client.get(URL).json()["records"] == []
    prepared = client.post(f"{URL}/payload", json=submission).json()
    tx = Transaction.from_bytes(b64decode(prepared["transaction_base64"]))
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    signature = str(tx.signatures[0])
    assert client.get(f"{URL}/{signature}/status").json()["registration"]
    finish_refresh(app.state.registry_cache)
    assert client.get(f"{URL}/{prepared['payload_sha256']}").json()["records"][0]["signature"] == signature


@pytest.mark.parametrize(
    ("part", "expected_failure"),
    [
        ("good", None),
        ("spec", "spec_preimages"),
        ("journal", "journal"),
        ("payload", "onchain_memo"),
        ("unknown commit", None),
        ("pre-freeze", "semantics"),
    ],
)
@pytest.mark.usefixtures("clean_build")
def test_bundle_reveal(
    registry_rpc: RegistryRpcMock,
    submission: dict[str, Any],
    part: str,
    expected_failure: str | None,
) -> None:
    payer = Keypair()
    submission["payer"] = str(payer.pubkey())
    client = TestClient(create_app(clock=lambda: NOW))
    prepared = client.post(f"{URL}/payload", json=submission).json()
    payload = RegistrationPayload.from_json(prepared["canonical_payload"].encode())
    if part in {"unknown commit", "pre-freeze"}:
        if part == "unknown commit":
            payload = replace(payload, git_commit="e" * 40)
        else:
            commit, manifest = bootstrap.frozen_manifest("64dda6b", cwd=ROOT)
            assert manifest["canonicalizer_sha256"] == PUBLISHED.semantics["canonicalizer_sha256"]
            payload = replace(payload, git_commit=commit, semantics=manifest)
        wire = bootstrap.build_unsigned_registration(str(payer.pubkey()), str(registry_rpc.blockhash), payload.memo())
    else:
        wire = b64decode(prepared["transaction_base64"])
    tx = Transaction.from_bytes(wire)
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)

    reveal = {
        "payload": json.loads(payload.canonical_bytes()),
        "specs": [json.loads(raw) for raw in prepared["spec_preimages"].values()],
        "journal": prepared["journal"],
    }
    if part == "payload":
        reveal["payload"]["batch"] = "altered"
    elif part == "spec":
        reveal["specs"] = [json.loads((ROOT / "specs/examples/control.json").read_bytes())]
    elif part == "journal":
        reveal["journal"]["entries"][0]["entry_hash"] = "1" * 64
    response = TestClient(create_app(clock=lambda: NOW)).post(f"{URL}/verify", json=reveal)
    assert response.status_code == HTTPStatus.OK, response.text
    result = response.json()
    expected = dict.fromkeys(STEP_IDS, "pass")
    expected["forward"] = "unknown"
    if expected_failure:
        expected[expected_failure] = "fail"
    if part == "payload":
        expected.update(payload_hash="unknown", before_t_end="unknown")
        assert result["records"] == []
    else:
        assert result["records"][0]["signature"] == str(tx.signatures[0])
    if part == "unknown commit":
        expected["semantics"] = "unknown"
    if part == "pre-freeze":
        assert "not the frozen v1 semantics" in result["steps"][4]["detail"]
    assert {step["id"]: step["status"] for step in result["steps"]} == expected
    assert tuple(step["id"] for step in result["steps"]) == STEP_IDS
    assert "sendTransaction" not in registry_rpc.methods


def test_published_batch_verification(registry_rpc: RegistryRpcMock) -> None:
    payer = Keypair()
    for key in (payer, Keypair()):
        wire = bootstrap.build_unsigned_registration(str(key.pubkey()), str(registry_rpc.blockhash), PUBLISHED.memo())
        tx = Transaction.from_bytes(wire)
        tx.sign([key], registry_rpc.blockhash)
        registry_rpc.transactions.append(tx)

    client = TestClient(create_app(clock=lambda: NOW))
    response = client.get(f"{URL}/{PUBLISHED.sha256()}")
    assert response.status_code == HTTPStatus.OK, response.text
    result = response.json()
    assert result["payload"] == PUBLISHED.canonical_bytes().decode("ascii")
    assert result["provenance"]["commitment"] == "finalized"
    assert "blockhash_commitment" not in result["provenance"]
    assert set(result["spec_preimages"]) == set(PUBLISHED.specs)
    records = result["records"]
    first = min(str(tx.signatures[0]) for tx in registry_rpc.transactions)
    assert records[0]["signature"] == first
    assert records[1]["duplicate_of"] == first
    assert records[0]["published"] == {"batch": "batch-1", "verification": "verified", "reason": None}
    assert [step["status"] for step in result["steps"]] == ["pass"] * 7 + ["unknown"]
    assert "2026-12-13 00:00:00 UTC" in result["steps"][-1]["detail"]
    assert client.get(f"{URL}/{'A' * 64}").status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert client.get(f"{URL}/{'0' * 64}").status_code == HTTPStatus.NOT_FOUND
    assert "sendTransaction" not in registry_rpc.methods


def test_index_identifies_exact_batch_2_publication_without_extra_rpc(
    registry_rpc: RegistryRpcMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry_browser, "_PAYLOADS", tmp_path)
    batch = replace(PUBLISHED, batch="batch-2")
    payer = Keypair()
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(payer.pubkey()), str(registry_rpc.blockhash), batch.memo())
    )
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    client = TestClient(create_app(clock=lambda: NOW))

    (tmp_path / "other.json").write_bytes(batch.canonical_bytes())
    index = client.get(URL).json()
    assert index["batch_2"] is None
    assert index["records"][0]["memo_hash"] == batch.sha256()
    calls = registry_rpc.methods.copy()

    (tmp_path / "batch-2.json").write_bytes(batch.canonical_bytes() + b"\n")
    assert client.get(URL).json()["batch_2"] is None

    (tmp_path / "batch-2.json").write_bytes(batch.canonical_bytes())
    index = client.get(URL).json()
    assert index["batch_2"] == {
        "payload_sha256": batch.sha256(),
        "report_at": batch.report_at,
        "journal_head": batch.journal_head,
        "n_trials": batch.n_trials,
        "specs": list(batch.specs),
        "index_complete": True,
    }
    assert index["records"][0]["signature"] == str(tx.signatures[0])
    assert registry_rpc.methods == calls


def finish_refresh(cache: registry_cache.RegistryCache) -> None:
    flight = cache._flight
    if flight is not None:
        flight.result(timeout=5)


def test_batch_2_absence_requires_activation_history(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(registry_browser, "_PAYLOADS", tmp_path)
    batch = replace(PUBLISHED, batch="batch-2")
    (tmp_path / "batch-2.json").write_bytes(batch.canonical_bytes())
    for first_available in (0, REGISTRY_ACTIVATION_SLOT + 1):
        registry_rpc.first_available_block = first_available
        index = TestClient(create_app(clock=lambda: NOW)).get(URL).json()
        assert index["records"] == []
        assert index["batch_2"]["index_complete"] is (first_available == 0)


def test_registry_index_ttl_and_stale_fallback(registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch) -> None:
    now = NOW
    app = create_app(clock=lambda: now)
    client = TestClient(app)
    first = client.get(URL).json()
    assert first["provenance"]["commitment"] == "finalized"
    assert first["stale"] is False
    assert first["refreshing"] is False
    assert first["fetched_at"] == NOW
    assert first["scanned"] == 0
    assert first["attribution"] == []
    registry_rpc.genesis, normal_genesis = "private upstream error", registry_rpc.genesis
    registry_rpc.methods.clear()
    now += 59
    assert client.get(URL).json() == first
    assert registry_rpc.methods == []

    scanning, release = Event(), Event()
    chain_factory = bootstrap.solana_registry_chain

    @contextmanager
    def slow_chain() -> Generator[RegistryChain]:
        scanning.set()
        assert release.wait(5)
        with chain_factory() as chain:
            yield chain

    monkeypatch.setattr(bootstrap, "solana_registry_chain", slow_chain)
    now += 1
    try:
        assert client.get(URL).json() == first | {"refreshing": True}
        assert scanning.wait(5)
        lookup = client.get(f"{URL}/{'0' * 64}")
        assert lookup.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert lookup.headers["Retry-After"]
        assert client.get(URL).json() == first | {"refreshing": True}
    finally:
        release.set()
    finish_refresh(app.state.registry_cache)
    assert client.get(URL).json() == first | {"stale": True}
    assert client.get(f"{URL}/{'0' * 64}").status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert registry_rpc.methods == ["getGenesisHash"]
    now = NOW + 600
    assert client.get(URL).json() == first | {"refreshing": True}
    finish_refresh(app.state.registry_cache)
    now += 1
    failure = client.get(URL)
    assert failure.status_code == HTTPStatus.BAD_GATEWAY
    assert "private upstream error" not in failure.text
    assert TestClient(create_app(clock=lambda: now)).get(URL).status_code == HTTPStatus.BAD_GATEWAY
    registry_rpc.genesis = normal_genesis
    recovered = client.get(URL).json()
    assert recovered["stale"] is False
    assert recovered["fetched_at"] == now


def test_finality_notifications_are_coalesced(registry_rpc: RegistryRpcMock) -> None:
    now = NOW
    cache = registry_cache.RegistryCache(lambda: now)
    cache.get()
    initial_and_first, including_third, after_expiry = 2, 3, 4
    first, second = "a" * 64, "b" * 64
    cache.note_finalized(first)
    finish_refresh(cache)
    assert registry_rpc.methods.count("getFirstAvailableBlock") == initial_and_first

    now += 5
    cache.note_finalized(first)
    cache.note_finalized(second)
    finish_refresh(cache)
    assert registry_rpc.methods.count("getFirstAvailableBlock") == initial_and_first

    now += 5
    cache.note_finalized(second)
    cache.note_finalized("c" * 64)
    finish_refresh(cache)
    assert registry_rpc.methods.count("getFirstAvailableBlock") == including_third
    now += 10
    cache.note_finalized(first)
    cache.note_finalized(second)
    finish_refresh(cache)
    assert registry_rpc.methods.count("getFirstAvailableBlock") == including_third

    now = NOW + 60
    cache.note_finalized(first)
    finish_refresh(cache)
    assert registry_rpc.methods.count("getFirstAvailableBlock") == after_expiry


@pytest.mark.parametrize("waiter", ["reader", "preparation"])
@pytest.mark.usefixtures("clean_build")
def test_registry_index_shares_one_inflight_scan(
    registry_rpc: RegistryRpcMock,
    monkeypatch: pytest.MonkeyPatch,
    submission: dict[str, Any],
    waiter: str,
) -> None:
    scanning, release, joined = Event(), Event(), Event()
    chain_factory = bootstrap.solana_registry_chain
    future_result = concurrent.futures.Future.result

    @contextmanager
    def slow_chain() -> Generator[RegistryChain]:
        with chain_factory() as chain:
            scanning.set()
            assert release.wait(5)
            yield chain

    class ObservedFuture(concurrent.futures.Future[registry_cache.RegistrySnapshot]):
        def result(self, timeout: float | None = None) -> registry_cache.RegistrySnapshot:
            if not self.done():
                joined.set()
            return future_result(self, timeout=timeout)

    monkeypatch.setattr(bootstrap, "solana_registry_chain", slow_chain)
    monkeypatch.setattr(registry_cache, "Future", ObservedFuture)
    client = TestClient(create_app(clock=lambda: NOW))
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(client.get, URL)
        try:
            assert scanning.wait(5)
            if waiter == "preparation":
                second = workers.submit(client.post, f"{URL}/payload", json=submission)
            else:
                second = workers.submit(client.get, URL)
            assert joined.wait(5)
        finally:
            release.set()
        assert first.result().status_code == second.result().status_code == HTTPStatus.OK
        if waiter == "reader":
            assert first.result().json() == second.result().json()
    assert registry_rpc.methods.count("getFirstAvailableBlock") == 1
    assert registry_rpc.methods.count("getSignaturesForAddress") == 1


@pytest.mark.usefixtures("clean_build")
def test_preparations_populate_and_reuse_index(registry_rpc: RegistryRpcMock, submission: dict[str, Any]) -> None:
    client = TestClient(create_app(clock=lambda: NOW))
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.OK
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.OK
    assert client.get(URL).status_code == HTTPStatus.OK
    assert registry_rpc.methods.count("getFirstAvailableBlock") == 1
    assert registry_rpc.methods.count("getSignaturesForAddress") == 1


def test_reveal_payload_spec_limit_checked_before_index(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_scan(_cache: registry_cache.RegistryCache) -> None:
        pytest.fail("oversized reveal must not read the index")

    monkeypatch.setattr(registry_cache.RegistryCache, "get", no_scan)
    payload = replace(PUBLISHED, specs=tuple(f"{i:064x}" for i in range(17)), n_trials=17)
    response = TestClient(create_app()).post(
        f"{URL}/verify", json={"payload": json.loads(payload.canonical_bytes()), "specs": [], "journal": None}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_incomplete_index_cannot_confirm_absence(monkeypatch: pytest.MonkeyPatch) -> None:
    issue = RegistryIssue("signature", "missing", unresolved_slot=REGISTRY_ACTIVATION_SLOT, unresolved_hash="a" * 64)
    index = RegistryRead((), (issue,), REGISTRY_ACTIVATION_SLOT)
    monkeypatch.setattr(registry_cache.RegistryCache, "get", lambda _cache: registry_cache.RegistrySnapshot(index, NOW))
    client = TestClient(create_app(clock=lambda: NOW))
    response = client.get(f"{URL}/{'a' * 64}")
    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert response.headers["Retry-After"]
    assert response.json()["detail"] == "The registry index is incomplete; retry shortly."
    assert response.json()["attribution"] == []
    assert client.get(f"{URL}/{'b' * 64}").status_code == HTTPStatus.NOT_FOUND


@pytest.mark.usefixtures("clean_build")
def test_warm_registry_and_status_reuse_git_checks(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, submission: dict[str, Any], tmp_path: Path
) -> None:
    payload = replace(PUBLISHED, batch="warm-git-test")
    (tmp_path / "warm-git-test.json").write_bytes(payload.canonical_bytes())
    monkeypatch.setattr(registry_browser, "_PAYLOADS", tmp_path)
    key = Keypair()
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(key.pubkey()), str(registry_rpc.blockhash), payload.memo())
    )
    tx.sign([key], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    calls = []
    git = git_provenance._git

    def counted_git(*args: str, cwd: Path | None = None) -> CompletedProcess[bytes]:
        calls.append(args)
        return git(*args, cwd=cwd)

    monkeypatch.setattr(git_provenance, "_git", counted_git)
    now = NOW
    client = TestClient(create_app(clock=lambda: now))
    detail = client.get(f"{URL}/{payload.sha256()}")
    assert detail.json()["records"][0]["published"]["verification"] == "verified"
    assert sum(args[0] == "rev-parse" for args in calls) == 1
    assert client.get("/api/status").json()["wallet_registration"]["enabled"]
    assert calls
    calls.clear()
    assert client.get(URL).status_code == HTTPStatus.OK
    assert client.get(f"{URL}/{payload.sha256()}").status_code == HTTPStatus.OK
    assert client.get("/api/status").json()["wallet_registration"]["enabled"]
    assert calls == []
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    assert client.get("/api/status").json()["wallet_registration"]["enabled"]
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.SERVICE_UNAVAILABLE
    now += 30
    assert not client.get("/api/status").json()["wallet_registration"]["enabled"]


def test_published_pre_freeze_manifest_fails(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commit, manifest = bootstrap.frozen_manifest("64dda6b", cwd=ROOT)
    payload = replace(PUBLISHED, batch="pre-freeze", git_commit=commit, semantics=manifest)
    (tmp_path / "pre-freeze.json").write_bytes(payload.canonical_bytes())
    monkeypatch.setattr(registry_browser, "_PAYLOADS", tmp_path)
    key = Keypair()
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(key.pubkey()), str(registry_rpc.blockhash), payload.memo())
    )
    tx.sign([key], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    result = TestClient(create_app(clock=lambda: NOW)).get(f"{URL}/{payload.sha256()}").json()
    steps = {step["id"]: step for step in result["steps"]}
    assert steps["semantics"]["status"] == "fail"
    assert "not the frozen v1 semantics" in steps["semantics"]["detail"]
    assert result["records"][0]["published"]["verification"] == "provenance-unverified"


@pytest.mark.usefixtures("clean_build")
def test_preparation_does_not_wait_for_two_scans(registry_rpc: RegistryRpcMock, submission: dict[str, Any]) -> None:
    registry_rpc.first_available_block = REGISTRY_ACTIVATION_SLOT + 1
    client = TestClient(create_app(clock=lambda: NOW))
    first = client.post(f"{URL}/payload", json=submission)
    assert first.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert first.headers["Retry-After"]
    assert registry_rpc.methods.count("getSignaturesForAddress") == 1
    assert "getLatestBlockhash" not in registry_rpc.methods

    registry_rpc.methods.clear()
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.OK
    assert registry_rpc.methods.count("getSignaturesForAddress") == 1
    assert "getFirstAvailableBlock" not in registry_rpc.methods
    assert client.get(f"{URL}/{'f' * 64}").status_code == HTTPStatus.SERVICE_UNAVAILABLE


@pytest.mark.parametrize("publication", ["demo", "batch-1"])
def test_legacy_unsigned_works_with_lab_flag_disabled(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, publication: str, submission: dict[str, Any]
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    client = TestClient(create_app(clock=lambda: NOW))
    selected = ROOT / ("registry/batch-1.json" if publication == "batch-1" else "web/spike/demo-payload.json")
    response = client.post(
        f"{URL}/unsigned", json={"payer": submission["payer"], "payload": json.loads(selected.read_bytes())}
    )
    assert response.status_code == HTTPStatus.OK
    assert response.json()["demo"] is (publication == "demo")
    assert client.get("/spike/").status_code == HTTPStatus.OK
    assert "sendTransaction" not in registry_rpc.methods
