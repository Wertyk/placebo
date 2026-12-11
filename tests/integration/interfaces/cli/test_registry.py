import json
import runpy
import subprocess
import sys
from base64 import b64decode
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from http import HTTPStatus
from pathlib import Path
from shutil import which
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from solders.compute_budget import set_compute_unit_limit
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import ID, TransferParams, transfer
from solders.transaction import Transaction
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.domain.journal.chain import append_entry
from placebo.domain.registry.payload import MEMO_PROGRAM_ADDRESS, REGISTRY_ADDRESS, RegistrationPayload, memo_text
from placebo.domain.registry.record import RegistrationRecord, verify_registration
from placebo.domain.spec.canonical import spec_sha256
from placebo.infrastructure.solana.rpc import SolanaRpc
from placebo.interfaces.cli.main import app
from placebo.interfaces.http.app import create_app
from placebo.interfaces.http.routers import registry as legacy_registry
from placebo.interfaces.spec_input import parse_spec_json

if TYPE_CHECKING:
    from tests.integration.interfaces.conftest import RegistryRpcMock

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "specs" / "examples" / "control.json"
BLOCK_TIME = 1796227470
REPORT_AT = BLOCK_TIME + 300
SLOT = 476628960
SEND = ["register", "--payload", "input.json", "--send", "--yes"]
MANIFEST = {
    "semantics_version": "placebo/semantics/v1",
    "semantics_sha256": "a" * 64,
    "reference_sha256": "b" * 64,
    "version_sha256": "c" * 64,
    "spec_schema_sha256": "d" * 64,
    "canonicalizer_sha256": "e" * 64,
}


def git(*args: str) -> str:
    executable = which("git")
    assert executable is not None
    result = subprocess.run(  # noqa: S603
        [
            executable,
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.name=Registry Test",
            "-c",
            "user.email=test@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def rpc(registry_rpc: RegistryRpcMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RegistryRpcMock:
    git("init", "--quiet", "--initial-branch=test-development")
    monkeypatch.setattr(legacy_registry, "_PUBLISHED_PAYLOADS", tmp_path / "registry")
    (tmp_path / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    return registry_rpc


@pytest.fixture
def payload(tmp_path: Path, frozen_checkout: str, exported_manifest: dict[str, str]) -> RegistrationPayload:
    spec = EXAMPLE.read_bytes()
    registration = RegistrationPayload(
        "batch-1",
        (spec_sha256(parse_spec_json(spec)),),
        exported_manifest,
        frozen_checkout,
        REPORT_AT,
        REPORT_AT // 300 * 300,
        1,
        None,
    )
    (tmp_path / "input.json").write_bytes(registration.canonical_bytes())
    return registration


def publish_test_payload(payload: RegistrationPayload) -> None:
    path = Path("registry") / f"{payload.batch}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(payload.canonical_bytes())


def mock_keypair_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, contents: str) -> None:
    (tmp_path / ".env").write_text("SOLANA_KEYPAIR_PATH=wallet.keypair.json\n", encoding="utf-8")
    original = Path.read_text

    def read_text(
        path: Path, encoding: str | None = None, errors: str | None = None, newline: str | None = None
    ) -> str:
        if path.resolve() == tmp_path / "wallet.keypair.json":
            return contents
        return original(path, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "read_text", read_text)


def configure_signer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Keypair:
    signer = Keypair()
    mock_keypair_read(monkeypatch, tmp_path, signer.to_json())
    return signer


def test_default_dry_run_prints_wallet_serialization(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload
) -> None:
    payer = Keypair().pubkey()
    result = CliRunner().invoke(app, ["register", "--payload", "input.json", "--payer", str(payer)])
    assert result.exit_code == 0, result.output
    canonical, digest, memo, registry_line, wire = result.stdout.splitlines()
    assert canonical.encode("ascii") == payload.canonical_bytes()
    assert digest == f"sha256={payload.sha256()}"
    assert memo == f"memo={payload.memo()}"
    assert registry_line == f"registry={REGISTRY_ADDRESS}"
    tx = Transaction.from_bytes(b64decode(wire.split("=", 1)[1]))
    assert tx.message.account_keys[0] == payer
    assert tx.signatures == [Signature.default()]
    assert rpc.methods == ["getGenesisHash", "getFirstAvailableBlock", "getSignaturesForAddress", "getLatestBlockhash"]
    assert not (tmp_path / "registry").exists()


def test_h6_send_and_read_back_without_persisting_key_material(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload, monkeypatch: pytest.MonkeyPatch
) -> None:
    signer = configure_signer(monkeypatch, tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, SEND)
    assert result.exit_code == 0, result.output
    (tx,) = rpc.transactions
    signature = str(tx.signatures[0])
    assert f"signature={signature}" in result.stdout
    assert signer.to_json() not in result.output
    assert not list(tmp_path.rglob("*.keypair.json"))
    assert tx.message.account_keys[0] == signer.pubkey()
    assert (tmp_path / "registry" / "batch-1.json").read_bytes() == payload.canonical_bytes()

    listed = runner.invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    assert (data["scanned"], data["failed"], data["unparseable"]) == (1, 0, 0)
    (record,) = data["records"]
    assert record["verification"] == "verified"
    assert record["signature"] == signature
    assert record["memo_hash"] == payload.sha256()
    assert record["block_time"] == BLOCK_TIME
    assert record["payer"] == str(signer.pubkey())

    (tmp_path / "specs" / "examples" / "control.json").unlink()
    git("add", "-u")
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Delete working spec from HEAD")
    listed = runner.invoke(app, ["registry", "list", "--limit", "1"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == "verified"


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (("--send",), "--send requires --yes and conflicts with --dry-run"),
        (("--yes",), "--yes requires --send"),
        (("--send", "--yes", "--dry-run"), "--send requires --yes and conflicts with --dry-run"),
    ],
)
def test_low_send_flag_guards_with_valid_inputs(  # noqa: PLR0913
    rpc: RegistryRpcMock,
    tmp_path: Path,
    payload: RegistrationPayload,
    monkeypatch: pytest.MonkeyPatch,
    *,
    flags: tuple[str, ...],
    reason: str,
) -> None:
    configure_signer(monkeypatch, tmp_path)
    # Rich wraps usage errors in a box sized to the terminal; pin a wide, plain console so the
    # message is not split across lines on narrow terminals (e.g. 80-column CI runners).
    plain = {"COLUMNS": "400", "NO_COLOR": "1", "TERM": "dumb"}
    result = CliRunner().invoke(app, ["register", "--payload", "input.json", *flags], env=plain)
    assert result.exit_code != 0
    assert reason in " ".join(result.stderr.replace("│", " ").split())
    assert not rpc.methods


def test_send_requires_dotenv_key_and_mainnet(
    rpc: RegistryRpcMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: RegistrationPayload
) -> None:
    monkeypatch.setenv("SOLANA_KEYPAIR_PATH", "ignored.keypair.json")
    runner = CliRunner()
    args = SEND
    result = runner.invoke(app, args)
    assert result.exit_code != 0
    assert "SOLANA_KEYPAIR_PATH in .env" in result.stderr
    assert not rpc.methods

    configure_signer(monkeypatch, tmp_path)
    rpc.genesis = "other-cluster"
    result = runner.invoke(app, args)
    assert result.exit_code != 0
    assert "Solana mainnet genesis" in result.stderr
    assert rpc.methods == ["getGenesisHash"]
    assert not (tmp_path / "registry").exists()


def test_invalid_key_contents_are_not_echoed(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_keypair_read(monkeypatch, tmp_path, "test-only-invalid-key-material")
    result = CliRunner().invoke(app, SEND)
    assert result.exit_code != 0
    assert "valid Solana keypair" in result.stderr
    assert "test-only-invalid-key-material" not in result.output
    assert not rpc.methods


FROZEN_PATHS = {
    "semantics_sha256": "SEMANTICS_v1.md",
    "reference_sha256": "src/placebo/domain/semantics/reference_v1.py",
    "version_sha256": "src/placebo/domain/semantics/version.py",
    "spec_schema_sha256": "schemas/spec-v1.schema.json",
}
CANONICALIZER = (
    "src/placebo/domain/spec/errors.py",
    "src/placebo/domain/spec/model.py",
    "src/placebo/domain/spec/normalize.py",
    "src/placebo/domain/spec/canonical.py",
    "src/placebo/interfaces/strict_json.py",
    "src/placebo/interfaces/spec_input.py",
)


@pytest.fixture
def frozen_checkout(tmp_path: Path, rpc: RegistryRpcMock) -> str:
    files = (
        *((path, (ROOT / path).read_bytes()) for path in FROZEN_PATHS.values()),
        *((f"specs/examples/{path.name}", path.read_bytes()) for path in sorted(EXAMPLE.parent.glob("*.json"))),
        *((path, (ROOT / path).read_bytes()) for path in CANONICALIZER),
    )
    for path, contents in files:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(contents)
    git("add", ".gitignore", "SEMANTICS_v1.md", "src", "schemas", "specs")
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Freeze test evaluation sources")
    return git("rev-parse", "HEAD")


@pytest.fixture
def exported_manifest(tmp_path: Path) -> dict[str, str]:
    sources = [(ROOT / path).read_bytes() for path in CANONICALIZER]
    manifest = {
        "semantics_version": "placebo/semantics/v1",
        **{key: sha256((ROOT / path).read_bytes()).hexdigest() for key, path in FROZEN_PATHS.items()},
        "canonicalizer_sha256": sha256(b"".join(len(blob).to_bytes(8, "big") + blob for blob in sources)).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def build_args(batch: str = "built") -> list[str]:
    return [
        "register",
        "--batch",
        batch,
        "--spec",
        str(EXAMPLE),
        "--spec",
        str(EXAMPLE),
        "--report-at",
        str(REPORT_AT),
        "--payer",
        str(Keypair().pubkey()),
    ]


@pytest.mark.parametrize("manifest_option", [[], ["--semantics-manifest", "manifest.json"]])
def test_h5_build_payload_from_committed_artifacts(
    frozen_checkout: str, exported_manifest: dict[str, str], manifest_option: list[str]
) -> None:
    result = CliRunner().invoke(app, [*build_args(), *manifest_option])
    assert result.exit_code == 0, result.output
    registration = RegistrationPayload.from_json(result.stdout.splitlines()[0].encode("ascii"))
    assert registration.specs == (spec_sha256(parse_spec_json(EXAMPLE.read_bytes())),)
    assert registration.semantics == exported_manifest
    assert registration.git_commit == frozen_checkout
    assert registration.n_trials == 1
    assert registration.t_end == REPORT_AT // 300 * 300


@pytest.mark.parametrize("spec_in_selected_commit", [True, False])
def test_batch_uses_named_public_revision_for_manifest_and_spec_preimages(
    rpc: RegistryRpcMock, frozen_checkout: str, exported_manifest: dict[str, str], spec_in_selected_commit: bool
) -> None:
    git("update-ref", "refs/heads/public-main", frozen_checkout)
    head_spec = Path("specs/examples/control.json")
    document = json.loads(head_spec.read_bytes())
    document["size"]["notional_lamports"] += 1
    head_spec.write_text(json.dumps(document), encoding="utf-8")
    Path("SEMANTICS_v1.md").write_text("# Different semantics at HEAD\n", encoding="utf-8")
    git("add", "--update")
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Change spec and semantics on the development branch")
    assert git("rev-parse", "HEAD") != frozen_checkout

    args = build_args()
    if not spec_in_selected_commit:
        args = [str(head_spec) if arg == str(EXAMPLE) else arg for arg in args]
    result = CliRunner().invoke(app, [*args, "--git-commit", "public-main"])
    if spec_in_selected_commit:
        assert result.exit_code == 0, result.output
        payload = RegistrationPayload.from_json(result.stdout.splitlines()[0].encode("ascii"))
        assert payload.git_commit == frozen_checkout
        assert payload.semantics == exported_manifest
        assert payload.specs == (spec_sha256(parse_spec_json(EXAMPLE.read_bytes())),)
    else:
        assert result.exit_code == 1, result.output
        assert "no committed spec preimage" in result.stderr
        assert frozen_checkout in result.stderr
        assert not rpc.methods


def test_h5_refuses_manifest_from_frozen_artifacts_absent_at_head(
    rpc: RegistryRpcMock, exported_manifest: dict[str, str]
) -> None:
    git("add", ".gitignore")
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Create test revision without semantics")
    result = CliRunner().invoke(app, [*build_args(), "--semantics-manifest", "manifest.json"])
    assert result.exit_code != 0
    assert "frozen artifact absent at Git commit" in result.stderr
    assert "SEMANTICS_v1.md" in result.stderr
    assert not rpc.methods


@pytest.mark.parametrize("key", MANIFEST)
def test_h5_refuses_manifest_that_disagrees_with_head(
    rpc: RegistryRpcMock, tmp_path: Path, frozen_checkout: str, exported_manifest: dict[str, str], key: str
) -> None:
    exported_manifest[key] = "placebo/semantics/v2" if key == "semantics_version" else "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(exported_manifest), encoding="utf-8")
    result = CliRunner().invoke(app, [*build_args(), "--semantics-manifest", "manifest.json"])
    assert result.exit_code != 0
    assert f"supplied semantics manifest does not match Git commit {frozen_checkout}" in result.stderr
    assert not rpc.methods


@pytest.mark.parametrize("path", [*FROZEN_PATHS.values(), CANONICALIZER[-1]])
def test_registration_hashes_the_commit_even_when_checkout_differs(
    rpc: RegistryRpcMock, tmp_path: Path, frozen_checkout: str, exported_manifest: dict[str, str], path: str
) -> None:
    artifact = tmp_path / path
    artifact.write_bytes(artifact.read_bytes() + b"\n# Modified after the commit\n")
    git("add", path)
    result = CliRunner().invoke(app, build_args())
    assert result.exit_code == 0, result.output
    payload = RegistrationPayload.from_json(result.stdout.splitlines()[0].encode("ascii"))
    assert payload.semantics == exported_manifest
    assert payload.git_commit == frozen_checkout


def test_refuses_to_replace_a_registered_batch(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_signer(monkeypatch, tmp_path)
    (tmp_path / "registry").mkdir()
    destination = tmp_path / "registry" / "batch-1.json"
    previous = replace(payload, report_at=payload.report_at + 1).canonical_bytes()
    destination.write_bytes(previous)
    result = CliRunner().invoke(app, SEND)
    assert result.exit_code != 0
    assert "different published payload" in result.stderr
    assert destination.read_bytes() == previous
    assert not rpc.transactions


def test_h1_send_and_list_require_the_publication_raw_bytes(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_signer(monkeypatch, tmp_path)
    runner = CliRunner()
    sent = runner.invoke(app, SEND)
    assert sent.exit_code == 0, sent.output

    publication = tmp_path / "registry" / "batch-1.json"
    reformatted = publication.read_bytes() + b"\n"
    assert RegistrationPayload.from_json(reformatted) == payload
    assert sha256(reformatted).hexdigest() != payload.sha256()
    publication.write_bytes(reformatted)

    refused = runner.invoke(app, SEND)
    assert refused.exit_code != 0
    assert "already has a finalized registration" in refused.stderr
    assert rpc.methods.count("sendTransaction") == 1
    assert publication.read_bytes() == reformatted

    listed = runner.invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    (record,) = data["records"]
    assert record["verification"] == "payload-missing"
    assert record["memo_hash"] == payload.sha256()
    (error,) = data["local_errors"]
    assert "exact canonical payload bytes" in error["reason"]


def mock_finalized_registration(rpc: RegistryRpcMock, wire: bytes, shape: str = "valid") -> None:
    payer = Keypair()
    memo = Instruction(
        Pubkey.from_string(MEMO_PROGRAM_ADDRESS),
        memo_text(sha256(wire).hexdigest()).encode("ascii"),
        [AccountMeta(payer.pubkey(), True, False)] if shape == "memo-account" else [],
    )
    payment = transfer(
        TransferParams(
            from_pubkey=payer.pubkey(),
            to_pubkey=Pubkey.from_string(REGISTRY_ADDRESS),
            lamports=1_000_000_000 if shape == "nonzero" else 0,
        )
    )
    instructions = [memo, payment]
    if shape == "reversed":
        instructions.reverse()
    if shape == "compute-budget":
        instructions.append(set_compute_unit_limit(100_000))
    if shape == "second-memo":
        instructions.append(memo)
    if shape == "second-transfer":
        instructions.append(payment)
    if shape == "unknown":
        instructions.append(Instruction(Pubkey.new_unique(), b"", []))
    rpc.transactions.append(Transaction.new_signed_with_payer(instructions, payer.pubkey(), [payer], rpc.blockhash))
    Path("registry").mkdir(exist_ok=True)
    Path("registry/batch-1.json").write_bytes(wire)


@pytest.mark.parametrize(
    ("shape", "reason"),
    [
        ("nonzero", "transfer exactly 0 lamports"),
        ("second-memo", "expected exactly"),
        ("second-transfer", "expected exactly"),
        ("unknown", "expected exactly"),
        ("memo-account", "account-free Memo v2"),
    ],
)
def test_h2_list_rejects_non_registration_instruction_sequences(
    rpc: RegistryRpcMock, payload: RegistrationPayload, shape: str, reason: str
) -> None:
    mock_finalized_registration(rpc, payload.canonical_bytes(), shape)
    listed = CliRunner().invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    assert data["records"] == []
    assert data["local_errors"] == []
    (issue,) = data["issues"]
    assert reason in issue["reason"]


@pytest.mark.parametrize("shape", ["reversed", "compute-budget"])
def test_list_accepts_allowed_wallet_instruction_sequences(
    rpc: RegistryRpcMock, payload: RegistrationPayload, shape: str
) -> None:
    mock_finalized_registration(rpc, payload.canonical_bytes(), shape)
    listed = CliRunner().invoke(app, ["registry", "list"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == "verified"


@pytest.mark.parametrize(
    ("body_time", "index_time", "status", "reason"),
    [
        (1796213985, BLOCK_TIME, "finalized", "block times disagree"),
        (BLOCK_TIME, BLOCK_TIME, "processed", "'processed' contradicts finalized"),
        (BLOCK_TIME, BLOCK_TIME, "confirmed", "'confirmed' contradicts finalized"),
        (BLOCK_TIME, None, "finalized", "must both provide a block time"),
    ],
)
def test_h3_list_reports_contradictory_or_missing_index_evidence(  # noqa: PLR0913
    rpc: RegistryRpcMock,
    payload: RegistrationPayload,
    body_time: int,
    index_time: int | None,
    *,
    status: str,
    reason: str,
) -> None:
    mock_finalized_registration(rpc, payload.canonical_bytes())
    rpc.transaction_block_time = body_time
    rpc.index_block_time = index_time
    rpc.index_status = status
    listed = CliRunner().invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    assert data["records"] == []
    assert data["unparseable"] == 1
    (issue,) = data["issues"]
    assert issue["signature"] == str(rpc.transactions[0].signatures[0])
    assert reason in issue["reason"]


@pytest.mark.parametrize("manifest", [{"semantics_version": "v1"}, {**MANIFEST, "reference_sha256": "pending"}])
def test_h4_list_refuses_a_payload_without_a_valid_semantics_commitment(
    rpc: RegistryRpcMock, payload: RegistrationPayload, manifest: dict[str, str]
) -> None:
    document = {**json.loads(payload.canonical_bytes()), "semantics": manifest}
    mock_finalized_registration(rpc, json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii"))
    listed = CliRunner().invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    (record,) = data["records"]
    assert record["verification"] == "payload-missing"
    (error,) = data["local_errors"]
    assert "semantics." in error["reason"]


def test_medium_list_refuses_an_empty_spec_batch(rpc: RegistryRpcMock, payload: RegistrationPayload) -> None:
    document = {**json.loads(payload.canonical_bytes()), "specs": [], "n_trials": 0}
    mock_finalized_registration(rpc, json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii"))
    listed = CliRunner().invoke(app, ["registry", "list"])
    assert listed.exit_code == 0, listed.output
    data = json.loads(listed.stdout)
    (record,) = data["records"]
    assert record["verification"] == "payload-missing"
    (error,) = data["local_errors"]
    assert "specs must contain at least one" in error["reason"]


@pytest.mark.parametrize("payer", [str(ID), MEMO_PROGRAM_ADDRESS, REGISTRY_ADDRESS])
def test_medium_dry_run_refuses_program_or_off_curve_payers(
    rpc: RegistryRpcMock, payload: RegistrationPayload, payer: str
) -> None:
    result = CliRunner().invoke(app, ["register", "--payload", "input.json", "--payer", payer])
    assert result.exit_code != 0
    assert "Solana fee payer must be a signable" in result.stderr
    assert "unsigned_transaction_base64" not in result.output
    assert "sendTransaction" not in rpc.methods


@pytest.mark.parametrize("failure", ["pending", "wrong-signature", "lost-response"])
def test_medium_submission_requires_a_matching_receipt_and_reports_the_local_signature(
    rpc: RegistryRpcMock, tmp_path: Path, payload: RegistrationPayload, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    configure_signer(monkeypatch, tmp_path)
    expected_submissions = 1
    if failure == "lost-response":
        rpc.lose_send_response = True
        retries = 2
        monkeypatch.setattr(bootstrap, "SolanaRpc", partial(SolanaRpc, max_retries=retries, sleep=lambda _: None))
        expected_submissions += retries
    else:
        rpc.send_receipt = "pending" if failure == "pending" else str(Signature.new_unique())

    result = CliRunner().invoke(app, SEND)
    assert result.exit_code != 0
    assert rpc.methods.count("sendTransaction") == len(rpc.transactions) == expected_submissions
    first = rpc.transactions[0]
    assert all(bytes(tx) == bytes(first) for tx in rpc.transactions)
    assert f"submission uncertain for local signature {first.signatures[0]}" in result.stderr
    assert "signature=" not in result.stdout
    assert (tmp_path / "registry" / "batch-1.json").read_bytes() == payload.canonical_bytes()


@pytest.mark.usefixtures("payload")
@pytest.mark.parametrize(
    ("data", "blockhash_missing"),
    [
        ({"err": "BlockhashNotFound"}, True),
        ({"err": "BlockhashNotFound MOCK_PROVIDER_DETAIL"}, False),
        ({"err": {"InstructionError": [0, "BlockhashNotFound"]}}, False),
        ("BlockhashNotFound", False),
        (None, False),
    ],
)
def test_send_reports_structured_blockhash_rejection(
    rpc: RegistryRpcMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: object,
    *,
    blockhash_missing: bool,
) -> None:
    configure_signer(monkeypatch, tmp_path)
    rpc.send_error = {"code": -32002, "message": "BlockhashNotFound MOCK_PROVIDER_DETAIL", "data": data}

    result = CliRunner().invoke(app, SEND)

    assert result.exit_code == 1
    assert "signature=" not in result.stdout
    assert rpc.methods.count("sendTransaction") == 1
    assert rpc.rejected_transaction is not None
    signature = str(rpc.rejected_transaction.signatures[0])
    assert signature in result.stderr
    assert "MOCK_PROVIDER_DETAIL" not in result.output
    if blockhash_missing:
        assert "BlockhashNotFound" in result.stderr
        assert "prepare and sign again" in result.stderr.lower()
    else:
        assert f"submission uncertain for local signature {signature}" in result.stderr
        assert "prepare and sign again" not in result.stderr.lower()


@pytest.mark.parametrize("batch", ["id", "wallet.keypair"])
def test_low_rejects_git_ignored_publication_paths(rpc: RegistryRpcMock, frozen_checkout: str, batch: str) -> None:
    result = CliRunner().invoke(app, build_args(batch))
    assert result.exit_code != 0
    assert f"Git ignores publication path registry/{batch}.json" in result.stderr
    assert not rpc.methods


def test_verification_rejects_modified_commitments(payload: RegistrationPayload) -> None:
    record = RegistrationRecord("signature", SLOT, BLOCK_TIME, "payer", payload.memo())
    assert verify_registration(record, payload, payload.specs) == ()
    with pytest.raises(ValueError, match="authoritative"):
        verify_registration(replace(record, duplicate_of="earliest"), payload, payload.specs)
    with pytest.raises(ValueError, match="not listed"):
        verify_registration(record, payload, ("b" * 64,))
    modified = replace(payload, report_at=payload.report_at + 1)
    with pytest.raises(ValueError, match="does not match"):
        verify_registration(record, modified, modified.specs)


def test_low_index_check_script_follows_the_before_cursor(
    rpc: RegistryRpcMock,
    tmp_path: Path,
    payload: RegistrationPayload,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_signer(monkeypatch, tmp_path)
    sent = CliRunner().invoke(app, SEND)
    assert sent.exit_code == 0, sent.output
    (tx,) = rpc.transactions
    signature = str(tx.signatures[0])
    script = ROOT / "scripts" / "check_registry_index.py"
    monkeypatch.setattr(sys, "argv", [str(script), signature])
    rpc.methods.clear()
    rpc.cursors.clear()
    rpc.newer_signatures = [f"newer-{index}" for index in range(1000)]

    runpy.run_path(str(script), run_name="__main__")

    stdout = capsys.readouterr().out
    assert f"signature={signature}" in stdout
    assert "Finalized zero-lamport registration is indexed." in stdout
    assert rpc.methods == ["getGenesisHash", "getTransaction", "getSignaturesForAddress", "getSignaturesForAddress"]
    assert rpc.cursors == [None, "newer-999"]


@pytest.mark.parametrize("defect", ["commit", "manifest", "spec", "pre-freeze"])
def test_payload_provenance_is_required_before_signing_and_when_listing(
    rpc: RegistryRpcMock, payload: RegistrationPayload, defect: str
) -> None:
    changes = {
        "commit": {"git_commit": "a" * 40},
        "manifest": {"semantics": {**payload.semantics, "reference_sha256": "0" * 64}},
        "spec": {"specs": ("0" * 64,)},
    }
    if defect == "pre-freeze":
        semantics = Path("SEMANTICS_v1.md")
        semantics.write_bytes(semantics.read_bytes() + b"\nPrior draft.\n")
        git("add", str(semantics))
        git("commit", "--quiet", "--no-gpg-sign", "-m", "Earlier semantics draft")
        commit, manifest = bootstrap.frozen_manifest("HEAD")
        changes[defect] = {"git_commit": commit, "semantics": manifest}
    invalid = replace(payload, **changes[defect])
    Path("input.json").write_bytes(invalid.canonical_bytes())
    prepared = CliRunner().invoke(app, SEND)
    assert prepared.exit_code == 1
    assert {"commit": "commit", "manifest": "manifest", "spec": "preimage", "pre-freeze": "frozen v1"}[
        defect
    ] in prepared.stderr
    assert not rpc.methods
    mock_finalized_registration(rpc, invalid.canonical_bytes())
    listed = CliRunner().invoke(app, ["registry", "list"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == "provenance-unverified"
    assert record["reason"]
    if defect == "pre-freeze":
        assert "frozen v1" in record["reason"]


def test_batch_rejects_an_uncommitted_spec(rpc: RegistryRpcMock, frozen_checkout: str) -> None:
    original = EXAMPLE.read_bytes()
    changed = json.loads(original)
    changed["size"]["notional_lamports"] += 1
    Path("unpublished.json").write_text(json.dumps(changed), encoding="utf-8")
    args = ["unpublished.json" if arg == str(EXAMPLE) else arg for arg in build_args()]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "preimage" in result.stderr
    assert not rpc.methods


def test_registry_rejects_a_window_ending_on_the_registration_bar(
    rpc: RegistryRpcMock, payload: RegistrationPayload
) -> None:
    invalid = replace(payload, report_at=BLOCK_TIME, t_end=BLOCK_TIME // 300 * 300)
    mock_finalized_registration(rpc, invalid.canonical_bytes())
    listed = CliRunner().invoke(app, ["registry", "list"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == "invalid-window"


@pytest.mark.parametrize(
    "defect", [None, "count", "chain", "bare-head", "payload-with-journal", "missing-spec", "uncommitted"]
)
def test_registration_derives_trials_from_the_verified_journal(
    rpc: RegistryRpcMock, frozen_checkout: str, defect: str | None
) -> None:
    spec_digest = spec_sha256(parse_spec_json(EXAMPLE.read_bytes())) if defect != "missing-spec" else "1" * 64
    first = append_entry(
        None, spec_sha256=spec_digest, status="failed", cohort_fingerprint="a" * 64, semantics_hash="b" * 64
    )
    spike = Path("specs/examples/spike.json").read_bytes()
    second = append_entry(
        first,
        spec_sha256=spec_sha256(parse_spec_json(spike)),
        status="no_trades",
        cohort_fingerprint="a" * 64,
        semantics_hash="b" * 64,
    )
    third = append_entry(
        second, spec_sha256=first.spec_sha256, status="ok", cohort_fingerprint="a" * 64, semantics_hash="b" * 64
    )
    tail = replace(third, entry_hash="3" * 64) if defect == "chain" else third
    wire = json.dumps([asdict(entry) for entry in (first, second, tail)])
    Path("journal.json").write_text(wire, encoding="utf-8")
    if defect != "uncommitted":
        committed = Path("registry/journals") / f"{third.entry_hash}.json"
        committed.parent.mkdir(parents=True)
        committed.write_text(wire, encoding="utf-8")
        alias = Path("specs/control-display.json")
        document = json.loads(EXAMPLE.read_bytes())
        document["name"] = "Another display name"
        alias.write_text(json.dumps(document, indent=4), encoding="utf-8")
        assert spec_sha256(parse_spec_json(alias.read_bytes())) == spec_sha256(parse_spec_json(EXAMPLE.read_bytes()))
        git("add", str(committed), str(alias))
        git("commit", "--quiet", "--no-gpg-sign", "-m", "Publish trial journal")
    args = [*build_args(), "--journal", "journal.json"]
    if defect == "count":
        args.extend(["--n-trials", "3"])
    elif defect == "bare-head":
        args = [*build_args(), "--journal-head", third.entry_hash]
    elif defect == "payload-with-journal":
        prepared = CliRunner().invoke(app, args)
        assert prepared.exit_code == 0, prepared.output
        Path("input.json").write_bytes(prepared.stdout.splitlines()[0].encode("ascii"))
        args = ["register", "--payload", "input.json", "--payer", str(Keypair().pubkey()), "--journal", "journal.json"]
        rpc.methods.clear()
    result = CliRunner().invoke(app, args)
    if defect in {None, "payload-with-journal"}:
        assert result.exit_code == 0, result.output
        payload = RegistrationPayload.from_json(result.stdout.splitlines()[0].encode("ascii"))
        assert (payload.n_trials, payload.journal_head) == (2, third.entry_hash)
    else:
        assert result.exit_code != 0
        assert "journal" in result.stderr
        assert not rpc.methods


def test_list_refuses_a_matching_manifest_with_an_unrecognized_canonicalizer(
    rpc: RegistryRpcMock, payload: RegistrationPayload
) -> None:
    source = Path(CANONICALIZER[-1])
    source.write_bytes(source.read_bytes() + b"\n# Different parser source\n")
    git("add", str(source))
    git("commit", "--quiet", "--no-gpg-sign", "-m", "Change parser")
    cli = CliRunner()
    exported = cli.invoke(app, ["semantics", "manifest"])
    assert exported.exit_code == 0, exported.output
    invalid = replace(payload, git_commit=git("rev-parse", "HEAD"), semantics=json.loads(exported.stdout))
    mock_finalized_registration(rpc, invalid.canonical_bytes())
    listed = cli.invoke(app, ["registry", "list"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == "provenance-unverified"
    assert "installed canonicalizer differs" in record["reason"]


@pytest.mark.parametrize(
    "defect",
    [
        "absent",
        "wrong-path",
        "wrong-count",
        "wrong-head",
        "tampered",
        "missing-spec",
        "unknown-spec",
        "raw-spec-digest",
        None,
    ],
)
def test_committed_journal_is_required_for_preparation_and_readback(
    rpc: RegistryRpcMock, payload: RegistrationPayload, defect: str | None
) -> None:
    digest = payload.specs[0] if defect != "missing-spec" else "b" * 64
    entry = append_entry(None, spec_sha256=digest, status="ok", cohort_fingerprint="a" * 64, semantics_hash="c" * 64)
    entries = [entry]
    if defect in {"unknown-spec", "raw-spec-digest"}:
        extra_digest = "2" * 64 if defect == "unknown-spec" else sha256(EXAMPLE.read_bytes()).hexdigest()
        entries.append(
            append_entry(
                entry, spec_sha256=extra_digest, status="failed", cohort_fingerprint="a" * 64, semantics_hash="c" * 64
            )
        )
    head = "d" * 64 if defect == "wrong-head" else entries[-1].entry_hash
    journal_path = Path("registry/journals") / f"{head}.json"
    if defect == "wrong-path":
        journal_path /= "nested.json"
    journal_path.parent.mkdir(parents=True)
    if defect == "tampered":
        entries[0] = replace(entry, status="failed")
    journal_path.write_text(json.dumps([asdict(row) for row in entries]), encoding="utf-8")
    if defect != "absent":
        git("add", str(journal_path))
        git("commit", "--quiet", "--no-gpg-sign", "-m", "Publish audit journal")
    registration = replace(
        payload,
        git_commit=git("rev-parse", "HEAD"),
        journal_head=head,
        n_trials=2 if defect in {"wrong-count", "unknown-spec", "raw-spec-digest"} else 1,
    )
    Path("input.json").write_bytes(registration.canonical_bytes())
    args = ["register", "--payload", "input.json", "--payer", str(Keypair().pubkey())]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == int(defect is not None), result.output
    if defect is not None:
        assert "journal" in result.stderr
        assert not rpc.methods
    publish_test_payload(registration)
    response = TestClient(create_app()).post(
        "/api/registry/unsigned",
        json={"payer": str(Keypair().pubkey()), "payload": json.loads(registration.canonical_bytes())},
    )
    assert response.status_code == (HTTPStatus.OK if defect is None else HTTPStatus.UNPROCESSABLE_ENTITY)
    mock_finalized_registration(rpc, registration.canonical_bytes())
    listed = runner.invoke(app, ["registry", "list"])
    (record,) = json.loads(listed.stdout)["records"]
    assert record["verification"] == ("verified" if defect is None else "provenance-unverified")
    if defect is not None:
        assert "journal" in record["reason"]


@pytest.mark.parametrize("expired", [False, True])
def test_wallet_prepares_real_payload_with_verified_provenance(
    rpc: RegistryRpcMock, payload: RegistrationPayload, expired: bool
) -> None:
    if expired:
        payload = replace(payload, report_at=BLOCK_TIME, t_end=BLOCK_TIME // 300 * 300)
    publish_test_payload(payload)
    response = TestClient(create_app()).post(
        "/api/registry/unsigned",
        json={"payer": str(Keypair().pubkey()), "payload": json.loads(payload.canonical_bytes())},
    )
    if expired:
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
        assert "t_end" in response.json()["detail"]
        assert "getLatestBlockhash" not in rpc.methods
    else:
        assert response.status_code == HTTPStatus.OK
        assert response.json()["demo"] is False
        assert response.json()["payload_sha256"] == payload.sha256()


@pytest.mark.parametrize("first_available_block", [SLOT, None])
def test_registry_list_reports_unverified_activation_history(
    rpc: RegistryRpcMock, payload: RegistrationPayload, first_available_block: int | None
) -> None:
    rpc.first_available_block = first_available_block
    mock_finalized_registration(rpc, payload.canonical_bytes())
    mock_finalized_registration(rpc, payload.canonical_bytes())
    listed = CliRunner().invoke(app, ["registry", "list"])
    data = json.loads(listed.stdout)
    assert data["first_available_block"] == first_available_block
    assert len(data["records"]) == len(rpc.transactions)
    assert any(record["duplicate_of"] for record in data["records"])
    for record in data["records"]:
        assert record["verification"] == "authority-unverified"
        assert "activation slot" in record["reason"]


@pytest.mark.parametrize("entry_point", ["batch", "payload", "wallet", "list"])
def test_null_journal_cannot_inflate_the_four_spec_batch_trial_count(
    rpc: RegistryRpcMock, payload: RegistrationPayload, entry_point: str
) -> None:
    paths = sorted(Path("specs/examples").glob("*.json"))
    hashes = tuple(sorted(spec_sha256(parse_spec_json(path.read_bytes())) for path in paths))
    invalid = {**json.loads(payload.canonical_bytes()), "specs": hashes, "n_trials": len(hashes) + 1}
    runner = CliRunner()
    if entry_point == "batch":
        args = ["register", "--batch", payload.batch, "--report-at", str(REPORT_AT), "--n-trials", "5"]
        for path in paths:
            args.extend(["--spec", str(path)])
        result = runner.invoke(app, [*args, "--payer", str(Keypair().pubkey())])
        assert result.exit_code == 1, result.output
        assert "n_trials" in result.stderr
        assert not rpc.methods
    elif entry_point == "wallet":
        response = TestClient(create_app()).post(
            "/api/registry/unsigned", json={"payer": str(Keypair().pubkey()), "payload": invalid}
        )
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
        assert not rpc.methods
    else:
        wire = json.dumps(invalid, sort_keys=True, separators=(",", ":")).encode("ascii")
        if entry_point == "payload":
            Path("input.json").write_bytes(wire)
            result = runner.invoke(app, ["register", "--payload", "input.json", "--payer", str(Keypair().pubkey())])
            assert result.exit_code == 1, result.output
            assert "n_trials" in result.stderr
            assert not rpc.methods
        else:
            mock_finalized_registration(rpc, wire)
            report = json.loads(runner.invoke(app, ["registry", "list"]).stdout)
            (record,) = report["records"]
            assert record["verification"] != "verified"
            assert "n_trials" in report["local_errors"][0]["reason"]


@pytest.mark.parametrize("entry_point", ["send", "payer", "wallet"])
def test_preparation_refuses_an_already_finalized_payload(
    rpc: RegistryRpcMock,
    tmp_path: Path,
    payload: RegistrationPayload,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
) -> None:
    mock_finalized_registration(rpc, payload.canonical_bytes())
    if entry_point in {"send", "payer"}:
        if entry_point == "send":
            configure_signer(monkeypatch, tmp_path)
            args = SEND
        else:
            args = ["register", "--payload", "input.json", "--payer", str(Keypair().pubkey())]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1, result.output
        assert "already has a finalized registration" in result.stderr
        assert "signature=" not in result.stdout
        assert "unsigned_transaction_base64=" not in result.stdout
    else:
        publish_test_payload(payload)
        response = TestClient(create_app()).post(
            "/api/registry/unsigned",
            json={"payer": str(Keypair().pubkey()), "payload": json.loads(payload.canonical_bytes())},
        )
        assert response.status_code == HTTPStatus.CONFLICT
        assert "already has a finalized registration" in response.json()["detail"]
        assert "transaction_base64" not in response.json()
    assert rpc.methods == ["getGenesisHash", "getFirstAvailableBlock", "getSignaturesForAddress", "getTransaction"]
    (tx,) = rpc.transactions
    assert tx.signatures[0] != Signature.default()


@pytest.mark.parametrize("shape", ["failed", "nonzero", "another-hash"])
def test_only_a_finalized_matching_registration_blocks_wallet_preparation(
    rpc: RegistryRpcMock, payload: RegistrationPayload, shape: str
) -> None:
    indexed = replace(payload, batch="another-batch") if shape == "another-hash" else payload
    mock_finalized_registration(rpc, indexed.canonical_bytes(), "nonzero" if shape == "nonzero" else "valid")
    if shape == "failed":
        rpc.index_error = rpc.transaction_error = {"InstructionError": [0, "GenericError"]}
    publish_test_payload(payload)
    response = TestClient(create_app()).post(
        "/api/registry/unsigned",
        json={"payer": str(Keypair().pubkey()), "payload": json.loads(payload.canonical_bytes())},
    )
    assert response.status_code == HTTPStatus.OK
    assert response.json()["payload_sha256"] == payload.sha256()
    assert "getTransaction" in rpc.methods
    assert "sendTransaction" not in rpc.methods


@pytest.mark.parametrize("failed_response", ["index", "body"])
def test_wallet_preparation_refuses_contradictory_status_for_matching_memo(
    rpc: RegistryRpcMock, payload: RegistrationPayload, failed_response: str
) -> None:
    mock_finalized_registration(rpc, payload.canonical_bytes())
    error = {"InstructionError": [0, "GenericError"]}
    if failed_response == "index":
        rpc.index_error = error
    else:
        rpc.transaction_error = error

    publish_test_payload(payload)
    response = TestClient(create_app()).post(
        "/api/registry/unsigned",
        json={"payer": str(Keypair().pubkey()), "payload": json.loads(payload.canonical_bytes())},
    )

    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert "transaction_base64" not in response.json()
    assert rpc.methods == ["getGenesisHash", "getFirstAvailableBlock", "getSignaturesForAddress", "getTransaction"]
