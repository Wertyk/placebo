"""Mock Solana JSON-RPC evidence shared by the CLI and HTTP registry tests."""

import json
from base64 import b64decode, b64encode
from pathlib import Path

import httpx
import pytest
from solders.hash import Hash
from solders.transaction import Transaction

from placebo import bootstrap
from placebo.domain.registry.payload import REGISTRY_ADDRESS
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH

BLOCK_TIME = 1796227470
SLOT = 476628960


class RegistryRpcMock:
    def __init__(self) -> None:
        self.genesis = MAINNET_GENESIS_HASH
        self.first_available_block: int | None = 0
        self.transactions: list[Transaction] = []
        self.methods: list[str] = []
        self.blockhash = Hash.new_unique()
        self.last_valid_block_height = 431355322
        self.transaction_fee = 5000
        self.transaction_error: object = None
        self.transaction_block_time = BLOCK_TIME
        self.index_error: object = None
        self.index_block_time: int | None = BLOCK_TIME
        self.index_status: str | None = "finalized"
        self.newer_signatures: list[str] = []
        self.cursors: list[str | None] = []
        self.send_receipt: str | None = None
        self.lose_send_response = False
        self.send_error: dict[str, object] | None = None
        self.rejected_transaction: Transaction | None = None

    def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.methods.append(body["method"])
        result = self.result(body["method"], body["params"])
        if body["method"] == "sendTransaction" and self.send_error is not None:
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "error": self.send_error})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

    def result(self, method: str, params: list) -> object:  # noqa: PLR0911
        match method:
            case "getGenesisHash":
                return self.genesis
            case "getFirstAvailableBlock":
                assert params == []
                return self.first_available_block
            case "getLatestBlockhash":
                assert params == [{"commitment": "confirmed"}]
                return {
                    "value": {"blockhash": str(self.blockhash), "lastValidBlockHeight": self.last_valid_block_height}
                }
            case "sendTransaction":
                encoded, options = params
                assert options == {"encoding": "base64", "skipPreflight": False, "preflightCommitment": "confirmed"}
                tx = Transaction.from_bytes(b64decode(encoded))
                tx.verify()
                assert tx.message.recent_blockhash == self.blockhash
                if self.send_error is not None:
                    self.rejected_transaction = tx
                    return None
                self.transactions.append(tx)
                if self.lose_send_response:
                    raise httpx.ReadError("connection closed after submission")
                return self.send_receipt or str(tx.signatures[0])
            case "getSignaturesForAddress":
                address, config = params
                assert address == REGISTRY_ADDRESS
                assert config["commitment"] == "finalized"
                before = config.get("before")
                self.cursors.append(before)
                signatures = [*self.newer_signatures, *(str(tx.signatures[0]) for tx in reversed(self.transactions))]
                start = 0 if before is None else signatures.index(before) + 1
                return [
                    {
                        "signature": signature,
                        "slot": SLOT,
                        "err": self.index_error,
                        "blockTime": self.index_block_time,
                        "confirmationStatus": self.index_status,
                    }
                    for signature in signatures[start : start + config["limit"]]
                ]
            case "getTransaction":
                signature, config = params
                assert config == {"commitment": "finalized", "encoding": "base64", "maxSupportedTransactionVersion": 1}
                tx = next((tx for tx in self.transactions if str(tx.signatures[0]) == signature), None)
                if tx is None:
                    return None
                return {
                    "blockTime": self.transaction_block_time,
                    "slot": SLOT,
                    "meta": {"err": self.transaction_error, "fee": self.transaction_fee},
                    "transaction": [b64encode(bytes(tx)).decode("ascii"), "base64"],
                }
            case _:
                raise AssertionError(f"unexpected RPC method {method}")


@pytest.fixture
def registry_rpc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RegistryRpcMock:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bootstrap, "time", lambda: float(BLOCK_TIME))
    monkeypatch.setenv("SOLANA_RPC_MIN_INTERVAL_SECONDS", "0")
    endpoint = RegistryRpcMock()
    client = httpx.Client

    def fake_client(*, timeout: int) -> httpx.Client:
        return client(timeout=timeout, transport=httpx.MockTransport(endpoint.respond))

    monkeypatch.setattr(bootstrap.httpx, "Client", fake_client)
    return endpoint
