import json
from base64 import b64decode, b64encode
from pathlib import Path

import httpx
import pytest
from solders.address_lookup_table_account import AddressLookupTableAccount
from solders.hash import Hash
from solders.instruction import Instruction
from solders.keypair import Keypair
from solders.message import MessageV0, MessageV1
from solders.pubkey import Pubkey
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

from placebo.application.ports_registry import MemoV2, RecentBlockhash, SystemTransfer, WalletInstruction
from placebo.application.use_cases.read_registry import registration_record
from placebo.domain.registry.payload import MEMO_PROGRAM_ADDRESS, REGISTRY_ADDRESS, memo_text
from placebo.infrastructure.solana.registry_adapter import SolanaRegistryChain, decode_registry_transaction
from placebo.infrastructure.solana.rpc import SolanaRpc

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "solana" / "memo_v2_transfer.json"
SIGNATURE = "2wur4ezJRqkZGNnjV8gBjAEs72WYif2mf4f2rufgsAGZwykjo34LR3X4cjoXrU14aMZuLW8FdJABZ3bcQPuqgmvy"
# Reconstructed from the recorded jsonParsed response and checked against its original signature.
WIRE = (
    "AWFeyouFHbrY14JwvibGBqBBoTXZje+E+RMU+GiEpN/ZVEoD0cF2A+DXuGPlAMrv2UIGZ8jTEbgW1W7/jU72XAKAAQADBUrHFt9p"
    "WB1PQeil0X3FkpN2BAG56AZAtIDXVSKDlV2nbUL+8NKuqWUXFGBDFBUAjn+zLaH0EHcL5L8RX1l7YsIDBkZv5SEXMv/srbpyw5vn"
    "vIzlu8X3EmssQ5s6QAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABUpTWpkpIQZNJOhxYNo4fHw1td28kruB5B+oQ"
    "EEFRI1ZlgqE80q6KUklnU3Mv3CvOC4e9B4byTHEtN3b27O2QwQCAAkD2LgFAAAAAAACAAUCQA0DAAMCAAEMAgAAACB1OAAAAAAAB"
    "AA6c29scHVtcDp0cmFuc2Zlcjp2MTo3YTQ4MDEzNy04NWE4LTRmYWYtYTNhZi00NzYxMjIzZjAxYWY6MQA="
)


def test_latest_blockhash_uses_confirmed_commitment() -> None:
    blockhash = str(Hash.new_unique())
    height = 431355322

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["method"] == "getLatestBlockhash"
        assert body["params"] == [{"commitment": "confirmed"}]
        return httpx.Response(200, json={"result": {"value": {"blockhash": blockhash, "lastValidBlockHeight": height}}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chain = SolanaRegistryChain(SolanaRpc(client, "https://rpc.example"))
        assert chain.latest_blockhash() == RecentBlockhash(blockhash, height)


def test_send_raw_transaction_uses_confirmed_preflight() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["method"] == "sendTransaction"
        assert body["params"] == [
            WIRE,
            {"encoding": "base64", "skipPreflight": False, "preflightCommitment": "confirmed"},
        ]
        return httpx.Response(200, json={"result": SIGNATURE})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chain = SolanaRegistryChain(SolanaRpc(client, "https://rpc.example"))
        assert chain.send_raw_transaction(b64decode(WIRE)) == SIGNATURE


def test_finalized_public_memo_and_transfer_from_original_rpc_response() -> None:
    fixture = json.loads(FIXTURE.read_bytes())
    wire = VersionedTransaction.from_bytes(b64decode(WIRE))
    assert str(wire.signatures[0]) == SIGNATURE
    assert wire.verify_with_results() == [True]
    parsed_transfer, parsed_memo = fixture["result"]["transaction"]["message"]["instructions"][-2:]
    fixture["result"]["transaction"] = [WIRE, "base64"]

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["method"] == "getTransaction"
        assert body["params"] == [
            SIGNATURE,
            {"commitment": "finalized", "encoding": "base64", "maxSupportedTransactionVersion": 1},
        ]
        return httpx.Response(200, json=fixture)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chain = SolanaRegistryChain(SolanaRpc(client, "https://rpc.example"))
        tx = chain.get_transaction(SIGNATURE)
    assert tx is not None
    assert (tx.slot, tx.block_time, tx.payer) == (
        476582942,
        1796217585,
        "62uFE4VDe484gjGmWWifCxbJVHpU5UEoDJC5WAfUNubk",
    )
    assert tx.instructions == (
        WalletInstruction.COMPUTE_BUDGET,
        WalletInstruction.COMPUTE_BUDGET,
        SystemTransfer(**parsed_transfer["parsed"]["info"]),
        MemoV2(parsed_memo["parsed"], False),
    )
    with pytest.raises(ValueError, match="Placebo v1 prefix"):
        registration_record(tx)


@pytest.mark.parametrize("use_lookup_table", [True, False], ids=["v0-lookup", "v1"])
@pytest.mark.parametrize(
    ("fee", "expected_fee"),
    [(5000, 5000), (0, 0), (None, None), ("5000", None), (-1, None), (True, None), (2**64, None)],
)
def test_h2_reader_preserves_the_registration_pair_in_versioned_messages(
    *, use_lookup_table: bool, fee: object, expected_fee: int | None
) -> None:
    payer = Keypair()
    registry = Pubkey.from_string(REGISTRY_ADDRESS)
    memo = memo_text("a" * 64)
    instructions = [
        Instruction(Pubkey.from_string(MEMO_PROGRAM_ADDRESS), memo.encode("ascii"), []),
        transfer(TransferParams(from_pubkey=payer.pubkey(), to_pubkey=registry, lamports=0)),
    ]
    blockhash = Hash.new_unique()
    meta = {"err": None, "fee": fee}
    if use_lookup_table:
        table = AddressLookupTableAccount(Pubkey.new_unique(), [registry])
        message = MessageV0.try_compile(payer.pubkey(), instructions, [table], blockhash)
        assert message.address_table_lookups
        meta["loadedAddresses"] = {"writable": [REGISTRY_ADDRESS], "readonly": []}
    else:
        message = MessageV1.try_compile(payer.pubkey(), instructions, blockhash)
    signed = VersionedTransaction(message, [payer])
    signature = str(signed.signatures[0])
    result = {
        "transaction": [b64encode(bytes(signed)).decode("ascii"), "base64"],
        "slot": 476628959,
        "blockTime": 1796217585,
        "meta": meta,
    }
    decoded = decode_registry_transaction(result, signature=signature)
    assert registration_record(decoded).memo == memo
    assert decoded.fee_lamports == expected_fee
