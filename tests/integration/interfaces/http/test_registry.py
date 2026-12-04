import json
from base64 import b64decode
from dataclasses import replace
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from solders.compute_budget import set_compute_unit_limit, set_compute_unit_price
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import ID, TransferParams, transfer
from solders.transaction import Transaction

from placebo import bootstrap
from placebo.application.ports_registry import WalletInstruction
from placebo.domain.registry.payload import MEMO_PROGRAM_ADDRESS, REGISTRY_ADDRESS, RegistrationPayload
from placebo.interfaces.http.app import create_app

if TYPE_CHECKING:
    from tests.integration.interfaces.conftest import RegistryRpcMock

UNSIGNED_URL = "/api/registry/unsigned"
JSON_HEADERS = {"content-type": "application/json"}
PAYER = Keypair()
BLOCK_TIME = 1796227470
SLOT = 476628960
LAST_VALID_HEIGHT = 431355322
WEB = Path(__file__).resolve().parents[4] / "web"


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _assert_error(response: Response, detail: str) -> None:
    document = response.json()
    assert set(document) == {"detail", "provenance", "attribution"}
    assert document["detail"] == detail
    assert document["provenance"]["computed_by"] == "Placebo"
    assert document["attribution"] == []


@pytest.fixture
def payload() -> RegistrationPayload:
    return RegistrationPayload.from_json((WEB / "spike" / "demo-payload.json").read_bytes())


def test_prepare_demo_registration(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload
) -> None:
    response = client.post(
        UNSIGNED_URL, json={"payer": str(PAYER.pubkey()), "payload": json.loads(payload.canonical_bytes())}
    )
    assert response.status_code == HTTPStatus.OK
    result = response.json()
    assert result["demo"] is True
    assert result["provenance"]["blockhash_commitment"] == "confirmed"
    assert "commitment" not in result["provenance"]
    assert result["last_valid_block_height"] == LAST_VALID_HEIGHT
    assert result["canonical_payload"] == payload.canonical_bytes().decode("ascii")
    assert result["payload_sha256"] == payload.sha256()
    assert result["memo"] == payload.memo()
    assert result["registry"] == REGISTRY_ADDRESS
    tx = Transaction.from_bytes(b64decode(result["transaction_base64"], validate=True))
    tx.sanitize()
    assert tx.signatures == [Signature.default()]
    assert tx.message.recent_blockhash == registry_rpc.blockhash
    keys = tx.message.account_keys
    assert keys[0] == PAYER.pubkey()
    memo, transfer_instruction = tx.message.instructions
    assert keys[memo.program_id_index] == Pubkey.from_string(MEMO_PROGRAM_ADDRESS)
    assert memo.accounts == b""
    assert memo.data == payload.memo().encode("ascii")
    assert keys[transfer_instruction.program_id_index] == ID
    assert [str(keys[index]) for index in transfer_instruction.accounts] == [str(PAYER.pubkey()), REGISTRY_ADDRESS]
    assert transfer_instruction.data == b"\x02\x00\x00\x00" + bytes(8)
    assert registry_rpc.methods == ["getGenesisHash", "getLatestBlockhash"]

    tx.sign([PAYER], registry_rpc.blockhash)
    registry_rpc.transactions.append(tx)
    registry_rpc.methods.clear()
    repeated = client.post(
        UNSIGNED_URL, json={"payer": str(PAYER.pubkey()), "payload": json.loads(payload.canonical_bytes())}
    )
    assert repeated.status_code == HTTPStatus.OK
    assert repeated.json()["demo"] is True
    assert registry_rpc.methods == ["getGenesisHash", "getLatestBlockhash"]


@pytest.mark.parametrize("payer", ["invalid-payer", REGISTRY_ADDRESS])
def test_rejects_bad_payer_without_rpc(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload, payer: str
) -> None:
    response = client.post(UNSIGNED_URL, json={"payer": payer, "payload": json.loads(payload.canonical_bytes())})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    _assert_error(response, "Invalid Solana fee payer.")
    assert registry_rpc.methods == []


@pytest.mark.parametrize(
    "body", [b'{"payer":"sensitive","payload":{}}', b'{"payer":"sensitive","payer":"other"}', b"[" * 5000]
)
def test_rejects_bad_payload_without_echo(client: TestClient, registry_rpc: RegistryRpcMock, body: bytes) -> None:
    response = client.post(UNSIGNED_URL, content=body, headers=JSON_HEADERS)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    _assert_error(response, "Invalid registration payload or request.")
    assert registry_rpc.methods == []


@pytest.mark.parametrize("chunked", [False, True])
def test_rejects_oversize_body(client: TestClient, registry_rpc: RegistryRpcMock, chunked: bool) -> None:
    chunk = b" " * 8193
    body = iter([chunk, chunk]) if chunked else chunk * 2
    response = client.post(UNSIGNED_URL, content=body, headers=JSON_HEADERS)
    assert response.status_code == HTTPStatus.CONTENT_TOO_LARGE
    _assert_error(response, "Registration request exceeds 16 KiB.")
    assert registry_rpc.methods == []


def test_refuses_non_mainnet_rpc(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload
) -> None:
    registry_rpc.genesis = "other-genesis-hash"
    response = client.post(
        UNSIGNED_URL, json={"payer": str(PAYER.pubkey()), "payload": json.loads(payload.canonical_bytes())}
    )
    assert response.status_code == HTTPStatus.BAD_GATEWAY
    _assert_error(response, "Solana mainnet RPC is unavailable or returned invalid data.")
    assert registry_rpc.methods == ["getGenesisHash"]


def test_rejects_invalid_upstream_block_height(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload
) -> None:
    registry_rpc.last_valid_block_height = -1
    response = client.post(
        UNSIGNED_URL, json={"payer": str(PAYER.pubkey()), "payload": json.loads(payload.canonical_bytes())}
    )
    assert response.status_code == HTTPStatus.BAD_GATEWAY


def test_status_waits_for_finality(client: TestClient, registry_rpc: RegistryRpcMock) -> None:
    response = client.get(f"/api/registry/{Signature.new_unique()}/status")
    assert response.status_code == HTTPStatus.OK
    assert response.json()["finalized"] is False
    assert response.json()["registration"] is False
    assert response.json()["block_time"] is None
    assert response.json()["fee_lamports"] is None
    assert response.json()["payer"] is None
    assert response.json()["provenance"]["commitment"] == "finalized"
    assert "blockhash_commitment" not in response.json()["provenance"]
    assert registry_rpc.methods == ["getGenesisHash", "getTransaction"]


def test_rejects_invalid_signature_without_rpc(client: TestClient, registry_rpc: RegistryRpcMock) -> None:
    response = client.get("/api/registry/sensitive-invalid/status")
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    _assert_error(response, "Invalid Solana transaction signature.")
    assert registry_rpc.methods == []


@pytest.mark.parametrize("kind", ["valid", "phantom", "unknown", "failed", "extra-account", "trailing-byte"])
def test_status_parses_finalized_transaction(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload, kind: str
) -> None:
    payer = PAYER.pubkey()
    instructions = [
        Instruction(Pubkey.from_string(MEMO_PROGRAM_ADDRESS), payload.memo().encode("ascii"), []),
        transfer(TransferParams(from_pubkey=payer, to_pubkey=Pubkey.from_string(REGISTRY_ADDRESS), lamports=0)),
    ]
    if kind == "phantom":
        instructions[:0] = [set_compute_unit_limit(100_000), set_compute_unit_price(20)]
        # Lighthouse IDL AssertAccountInfo, Silent, Lamports >= 0 (Borsh).
        instructions.append(
            Instruction(
                Pubkey.from_string(WalletInstruction.LIGHTHOUSE.value),
                bytes((5, 0, 0)) + bytes(8) + bytes((4,)),
                [AccountMeta(payer, False, False)],
            )
        )
    if kind == "extra-account":
        payment = instructions[1]
        instructions[1] = Instruction(
            ID, payment.data, [*payment.accounts, AccountMeta(Pubkey.new_unique(), False, False)]
        )
    if kind == "trailing-byte":
        payment = instructions[1]
        instructions[1] = Instruction(ID, payment.data + b"\0", payment.accounts)
    if kind == "unknown":
        instructions.append(Instruction(Pubkey.new_unique(), b"", []))
    tx = Transaction.new_signed_with_payer(instructions, payer, [PAYER], registry_rpc.blockhash)
    signature = str(tx.signatures[0])
    registry_rpc.transactions.append(tx)
    if kind == "failed":
        registry_rpc.transaction_error = {"InstructionError": [0, "GenericError"]}
    response = client.get(f"/api/registry/{signature}/status")
    assert response.status_code == HTTPStatus.OK
    result = response.json()
    assert result["finalized"] is True
    assert result["block_time"] == BLOCK_TIME
    assert result["slot"] == SLOT
    assert result["fee_lamports"] == registry_rpc.transaction_fee
    assert result["payer"] == str(payer)
    valid = kind in {"valid", "phantom"}
    assert result["registration"] is valid
    assert result["failed"] is (kind == "failed")
    assert result["payload_sha256"] == (payload.sha256() if valid else None)
    assert registry_rpc.methods == ["getGenesisHash", "getTransaction"]


def test_serves_spike_and_local_esm(client: TestClient, registry_rpc: RegistryRpcMock) -> None:
    response = client.get("/spike/")
    assert response.status_code == HTTPStatus.OK
    assert "DEMO" in response.text
    for path in ("/spike/app.js", "/vendor/wallet-standard/app/index.js", "/vendor/wallet-standard/app/wallets.js"):
        response = client.get(path)
        assert response.status_code == HTTPStatus.OK
        assert "javascript" in response.headers["content-type"]
    assert registry_rpc.methods == []


@pytest.mark.parametrize("batch", ["batch-1", "DEMO-phantom-spike"])
def test_unsigned_rejects_modified_publication_payloads(
    client: TestClient, registry_rpc: RegistryRpcMock, payload: RegistrationPayload, batch: str
) -> None:
    forged = replace(payload, batch=batch, git_commit="a" * 40)
    response = client.post(
        UNSIGNED_URL, json={"payer": str(PAYER.pubkey()), "payload": json.loads(forged.canonical_bytes())}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "/api/registry/payload" in response.json()["detail"]
    assert not registry_rpc.methods


def test_default_app_paths_are_isolated_from_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def list_cohorts(directory: Path, **_kwargs: object) -> tuple[()]:
        assert directory.resolve() == tmp_path / ".cache/cohorts"
        return ()

    monkeypatch.setattr(bootstrap, "read_cohort_summaries", list_cohorts)
    client = TestClient(create_app())
    assert client.get("/api/status").status_code == HTTPStatus.OK
    assert Path("demo/recorded-run.json").resolve() == tmp_path / "demo/recorded-run.json"
