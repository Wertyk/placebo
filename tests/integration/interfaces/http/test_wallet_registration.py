import concurrent.futures
import json
from base64 import b64decode
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from http import HTTPStatus
from pathlib import Path
from shutil import which
from subprocess import CompletedProcess, run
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
from placebo.domain.journal.chain import TrialEntry, append_entry
from placebo.domain.registry.payload import (
    MEMO_PROGRAM_ADDRESS,
    REGISTRY_ACTIVATION_SLOT,
    REGISTRY_ADDRESS,
    RegistrationPayload,
)
from placebo.domain.spec.canonical import spec_sha256
from placebo.infrastructure import git_provenance
from placebo.interfaces import registry_provenance
from placebo.interfaces.http import registry_cache, registry_verification
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.registry_input import RegistrationBuild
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


def _pre_freeze_entries() -> list[TrialEntry]:
    entries: list[TrialEntry] = []
    for digest in PUBLISHED.specs:
        entries.append(
            append_entry(
                entries[-1] if entries else None,
                spec_sha256=digest,
                status="ok",
                cohort_fingerprint="a" * 64,
                semantics_hash="b" * 64,
            )
        )
    return entries


@pytest.fixture
def pre_freeze_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, dict[str, str]]:
    repo = tmp_path / "pre-freeze-source"
    repo.mkdir()
    git = which("git")
    assert git is not None

    def git_run(*args: str) -> str:
        return run(  # noqa: S603
            [
                git,
                "-C",
                str(repo),
                "-c",
                "user.name=Registry Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git_run("init", "--quiet")
    for path in [
        "SEMANTICS_v1.md",
        "src/placebo/domain/semantics/reference_v1.py",
        "src/placebo/domain/semantics/version.py",
        "schemas/spec-v1.schema.json",
        "registry/batch-1.json",
        *[str(item.relative_to(ROOT)) for item in (ROOT / "specs/examples").glob("*.json")],
        *[
            str(Path(module.__file__).relative_to(ROOT))
            for module in registry_provenance._CANONICALIZER
            if module.__file__ is not None
        ],
    ]:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())
    entries = _pre_freeze_entries()
    journal = repo / "registry" / "journals" / f"{entries[-1].entry_hash}.json"
    journal.parent.mkdir()
    journal.write_text(json.dumps([asdict(entry) for entry in entries]))
    semantics = repo / "SEMANTICS_v1.md"
    semantics.write_bytes(semantics.read_bytes() + b"\nPrior draft.\n")
    git_run("add", ".")
    git_run("commit", "--quiet", "--no-gpg-sign", "-m", "Earlier semantics draft")
    commit, manifest = bootstrap.frozen_manifest("HEAD", cwd=repo)
    assert manifest["canonicalizer_sha256"] == PUBLISHED.semantics["canonicalizer_sha256"]
    assert {key for key, value in manifest.items() if value != PUBLISHED.semantics[key]} == {"semantics_sha256"}
    monkeypatch.setattr(registry_verification, "CHECKOUT", repo)
    return repo, commit, manifest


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
    assert result["s15_ready"] is False
    assert result["missing_spec_preimages"] == 0
    assert result["journal_missing"] is True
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


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("committed", (True, 0, False, False)),
        ("earlier commit", (False, 51, True, False)),
        ("new journal strategy", (False, 1, True, False)),
        ("invalid committed journal", (False, 0, False, True)),
    ],
)
def test_s15_preparation_checks_payload_commit_and_every_trial(
    registry_rpc: RegistryRpcMock,
    monkeypatch: pytest.MonkeyPatch,
    submission: dict[str, Any],
    scenario: str,
    expected: tuple[bool, int, bool, bool],
) -> None:
    batch = RegistrationPayload.from_json((ROOT / "registry/batch-2.json").read_bytes())
    journal_path = f"registry/journals/{batch.journal_head}.json"
    entries = json.loads((ROOT / journal_path).read_bytes())
    specs = registry_provenance.committed_spec_preimages(
        batch.git_commit, {row["spec_sha256"] for row in entries}, cwd=ROOT
    )
    preimages = {digest: json.loads(raw) for digest, raw in specs.items()}
    selected = [preimages[digest] for digest in batch.specs]
    revision = PUBLISHED.git_commit if scenario == "earlier commit" else batch.git_commit
    _, manifest = bootstrap.frozen_manifest(revision, cwd=ROOT)
    monkeypatch.setattr(registry_browser, "registration_build", lambda: RegistrationBuild(revision, manifest))
    if scenario == "new journal strategy":
        spec = selected[0] | {"exit": selected[0]["exit"] | {"max_hold_bars": 73}}
        digest = spec_sha256(parse_spec_json(json.dumps(spec).encode()))
        entries.append(
            asdict(
                append_entry(
                    TrialEntry(**entries[-1]),
                    spec_sha256=digest,
                    status="ok",
                    cohort_fingerprint="a" * 64,
                    semantics_hash="b" * 64,
                )
            )
        )
        preimages[digest] = spec
        # Leave the selected strategy unchanged. Every journal spec must count.
    if scenario == "invalid committed journal":
        committed_blobs = bootstrap.committed_json_blobs

        def malformed_journal(
            commit: str, pathspec: str, *, recursive: bool = False, cwd: Path | None = None
        ) -> Generator[bytes]:
            if commit == revision and pathspec == journal_path:
                yield b"{}"
            else:
                yield from committed_blobs(commit, pathspec, recursive=recursive, cwd=cwd)

        monkeypatch.setattr(bootstrap, "committed_json_blobs", malformed_journal)
    body = submission | {"specs": selected, "journal": {"entries": entries, "specs": preimages}}
    response = TestClient(create_app(clock=lambda: NOW)).post(f"{URL}/payload", json=body)
    assert response.status_code == HTTPStatus.OK, response.text
    result = response.json()
    assert json.loads(result["canonical_payload"])["git_commit"] == revision
    ready, missing_specs, missing_journal, invalid_journal = expected
    assert result["s15_ready"] is ready
    assert result["missing_spec_preimages"] == missing_specs
    assert result["journal_missing"] is missing_journal
    assert result["journal_invalid"] is invalid_journal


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
        ("spec", "revealed_specs"),
        ("journal", "revealed_journal"),
        ("payload", "onchain_memo"),
        ("unknown commit", None),
        ("pre-freeze", "semantics"),
    ],
)
@pytest.mark.usefixtures("clean_build")
def test_bundle_reveal(
    registry_rpc: RegistryRpcMock,
    request: pytest.FixtureRequest,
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
            _, commit, manifest = request.getfixturevalue("pre_freeze_revision")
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
    expected = dict.fromkeys((*STEP_IDS, "revealed_specs", "revealed_journal"), "pass")
    expected.update(journal="fail", spec_preimages="unknown", forward="unknown")
    assert result["s15_verified"] is False
    assert {step["label"] for step in result["steps"]} >= {
        "Revealed specs match the payload",
        "Revealed journal matches the commitment",
    }
    if expected_failure:
        expected[expected_failure] = "fail"
    if part == "payload":
        expected.update(payload_hash="unknown", before_t_end="unknown")
        assert result["records"] == []
    else:
        assert result["records"][0]["signature"] == str(tx.signatures[0])
    if part == "unknown commit":
        expected.update(semantics="unknown", journal="unknown", spec_preimages="unknown")
    if part == "pre-freeze":
        assert "not the frozen v1 semantics" in next(
            step["detail"] for step in result["steps"] if step["id"] == "semantics"
        )
    assert {step["id"]: step["status"] for step in result["steps"]} == expected
    assert "sendTransaction" not in registry_rpc.methods


@pytest.mark.parametrize("committed", [True, False])
def test_revealed_batch_requires_committed_journal_and_preimages(
    registry_rpc: RegistryRpcMock,
    committed: bool,
) -> None:
    batch = RegistrationPayload.from_json((ROOT / "registry/batch-2.json").read_bytes())
    assert batch.journal_head is not None
    entries = json.loads((ROOT / f"registry/journals/{batch.journal_head}.json").read_bytes())
    wanted = {row["spec_sha256"] for row in entries}
    specs = registry_provenance.committed_spec_preimages(batch.git_commit, wanted, cwd=ROOT)
    payload = batch if committed else replace(batch, git_commit=PUBLISHED.git_commit)
    key = Keypair()
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(key.pubkey()), str(registry_rpc.blockhash), payload.memo())
    )
    tx.sign([key], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    response = TestClient(create_app(clock=lambda: NOW)).post(
        f"{URL}/verify",
        json={
            "payload": json.loads(payload.canonical_bytes()),
            "specs": [json.loads(specs[digest]) for digest in payload.specs],
            "journal": {"entries": entries, "specs": {digest: json.loads(raw) for digest, raw in specs.items()}},
        },
    )
    assert response.status_code == HTTPStatus.OK, response.text
    result = response.json()
    steps = {step["id"]: step["status"] for step in result["steps"]}
    assert steps["revealed_specs"] == steps["revealed_journal"] == "pass"
    assert steps["journal"] == steps["spec_preimages"] == ("pass" if committed else "fail")
    assert result["s15_verified"] is committed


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
    assert result["s15_verified"] is True
    assert result["steps"][-1]["detail"].startswith("No forward result has been published")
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


def _with_flags(index: dict[str, Any], **flags: bool) -> dict[str, Any]:
    """Expect the same index view with new freshness flags; batch-2 finality needs a fresh, complete index."""
    view = index | flags
    if index["batch_2"] is not None and any(flags.values()):
        view["batch_2"] = index["batch_2"] | {"index_complete": False}
    return view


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
        assert client.get(URL).json() == _with_flags(first, refreshing=True)
        assert scanning.wait(5)
        lookup = client.get(f"{URL}/{'0' * 64}")
        assert lookup.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert lookup.headers["Retry-After"]
        assert client.get(URL).json() == _with_flags(first, refreshing=True)
    finally:
        release.set()
    finish_refresh(app.state.registry_cache)
    assert client.get(URL).json() == _with_flags(first, stale=True)
    assert client.get(f"{URL}/{'0' * 64}").status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert registry_rpc.methods == ["getGenesisHash"]
    now = NOW + 600
    assert client.get(URL).json() == _with_flags(first, refreshing=True)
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
    expected_checks = 1 if waiter == "reader" else 2
    assert registry_rpc.methods.count("getFirstAvailableBlock") == expected_checks
    assert registry_rpc.methods.count("getSignaturesForAddress") == expected_checks


@pytest.mark.usefixtures("clean_build")
def test_preparations_populate_and_reuse_index(registry_rpc: RegistryRpcMock, submission: dict[str, Any]) -> None:
    client = TestClient(create_app(clock=lambda: NOW))
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.OK
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.OK
    index_scan_and_two_preflight_checks = 3
    assert registry_rpc.methods.count("getFirstAvailableBlock") == index_scan_and_two_preflight_checks
    assert registry_rpc.methods.count("getSignaturesForAddress") == index_scan_and_two_preflight_checks
    registry_rpc.methods.clear()
    assert client.get(URL).status_code == HTTPStatus.OK
    assert not registry_rpc.methods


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
    registry_rpc: RegistryRpcMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pre_freeze_revision: tuple[Path, str, dict[str, str]],
) -> None:
    _, commit, manifest = pre_freeze_revision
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


@pytest.mark.parametrize("supplied", [False, True])
def test_shared_provenance_rejects_an_earlier_semantics_manifest(
    pre_freeze_revision: tuple[Path, str, dict[str, str]],
    supplied: bool,
) -> None:
    repo, commit, manifest = pre_freeze_revision
    payload = replace(PUBLISHED, batch="pre-freeze", git_commit=commit, semantics=manifest)
    with pytest.raises(ValueError, match="frozen v1"):
        registry_provenance.verify_provenance(payload, manifest if supplied else None, cwd=repo)


def test_journal_anchor_rejects_pre_freeze_manifest(
    pre_freeze_revision: tuple[Path, str, dict[str, str]],
    registry_rpc: RegistryRpcMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, commit, manifest = pre_freeze_revision
    head = _pre_freeze_entries()[-1].entry_hash
    payload = replace(PUBLISHED, batch="pre-freeze-anchor", git_commit=commit, semantics=manifest, journal_head=head)
    monkeypatch.setattr(registry_provenance, "_CHECKOUT", repo)
    monkeypatch.setattr(bootstrap, "registered_payload_blobs", lambda: iter((payload.canonical_bytes(),)))
    payer = Keypair()
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(payer.pubkey()), str(registry_rpc.blockhash), payload.memo())
    )
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    anchor = registry_provenance.journal_anchor(head)
    assert (anchor.label, anchor.reason) == ("self_reported", "registration_unverified")
    assert not registry_rpc.methods


def test_published_provenance_retries_after_git_becomes_available(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = replace(PUBLISHED, batch="retry-git-objects")
    frozen_manifest = bootstrap.frozen_manifest

    def missing_commit(*_args: str, **_kwargs: Path) -> tuple[str, dict[str, str]]:
        raise bootstrap.GitCommitUnavailableError("missing commit")

    monkeypatch.setattr(bootstrap, "frozen_manifest", missing_commit)
    assert registry_verification._published_provenance(payload).semantics["status"] == "unknown"
    monkeypatch.setattr(bootstrap, "frozen_manifest", frozen_manifest)
    assert registry_verification._published_provenance(payload).semantics["status"] == "pass"


@pytest.mark.parametrize("missing_body", [False, True])
@pytest.mark.usefixtures("clean_build")
def test_preparation_rechecks_new_finalized_signatures(
    registry_rpc: RegistryRpcMock,
    submission: dict[str, Any],
    missing_body: bool,
) -> None:
    payer = Keypair()
    submission["payer"] = str(payer.pubkey())
    now = NOW
    client = TestClient(create_app(clock=lambda: now))
    # Keep one unrelated, already checked transaction in the cached snapshot.
    other = replace(PUBLISHED, batch="other")
    tx = Transaction.from_bytes(
        bootstrap.build_unsigned_registration(str(payer.pubkey()), str(registry_rpc.blockhash), other.memo())
    )
    tx.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    first = client.post(f"{URL}/payload", json=submission)
    assert first.status_code == HTTPStatus.OK
    tx = Transaction.from_bytes(b64decode(first.json()["transaction_base64"]))
    tx.sign([payer], registry_rpc.blockhash)
    if missing_body:
        registry_rpc.newer_signatures.append(str(tx.signatures[0]))
    else:
        registry_rpc.transactions.append(tx)
    now += 20
    registry_rpc.methods.clear()
    response = client.post(f"{URL}/payload", json=submission)
    assert response.status_code == (HTTPStatus.SERVICE_UNAVAILABLE if missing_body else HTTPStatus.CONFLICT)
    assert registry_rpc.methods.count("getTransaction") == 1
    assert "getLatestBlockhash" not in registry_rpc.methods
    assert "transaction_base64" not in response.json()


@pytest.mark.usefixtures("clean_build")
def test_preparation_remains_unavailable_when_activation_history_is_pruned(
    registry_rpc: RegistryRpcMock, submission: dict[str, Any]
) -> None:
    registry_rpc.first_available_block = REGISTRY_ACTIVATION_SLOT + 1
    client = TestClient(create_app(clock=lambda: NOW))
    first = client.post(f"{URL}/payload", json=submission)
    assert first.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert first.headers["Retry-After"]
    assert registry_rpc.methods.count("getSignaturesForAddress") == 1
    assert "getLatestBlockhash" not in registry_rpc.methods

    registry_rpc.methods.clear()
    assert client.post(f"{URL}/payload", json=submission).status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert "getLatestBlockhash" not in registry_rpc.methods
    assert client.get(f"{URL}/{'f' * 64}").status_code == HTTPStatus.SERVICE_UNAVAILABLE


@pytest.mark.parametrize("publication", ["demo", "batch-1"])
def test_legacy_unsigned_works_with_lab_flag_disabled(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, publication: str, submission: dict[str, Any]
) -> None:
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


@pytest.mark.parametrize("expired", [False, True], ids=["open-window", "expired-window"])
def test_legacy_unsigned_rejects_already_finalized_published_payload(
    registry_rpc: RegistryRpcMock, monkeypatch: pytest.MonkeyPatch, expired: bool
) -> None:
    now = PUBLISHED.t_end + 300 if expired else NOW
    monkeypatch.setattr(bootstrap, "time", lambda: float(now))
    payer = Keypair()
    wire = bootstrap.build_unsigned_registration(str(payer.pubkey()), str(registry_rpc.blockhash), PUBLISHED.memo())
    transaction = Transaction.from_bytes(wire)
    transaction.sign([payer], registry_rpc.blockhash)
    registry_rpc.transactions.append(transaction)
    response = TestClient(create_app(clock=lambda: now)).post(
        f"{URL}/unsigned", json={"payer": str(payer.pubkey()), "payload": json.loads(PUBLISHED.canonical_bytes())}
    )
    assert response.status_code == HTTPStatus.CONFLICT
    assert "getLatestBlockhash" not in registry_rpc.methods


def test_legacy_unsigned_rejects_unpublished_payload(
    registry_rpc: RegistryRpcMock,
    monkeypatch: pytest.MonkeyPatch,
    submission: dict[str, Any],
) -> None:
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    payload = replace(PUBLISHED, batch="unpublished-user-label")
    client = TestClient(create_app(clock=lambda: NOW))
    response = client.post(
        f"{URL}/unsigned",
        json={
            "payer": submission["payer"],
            "payload": json.loads(payload.canonical_bytes()),
        },
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "/api/registry/payload" in response.json()["detail"]
    assert not registry_rpc.methods
