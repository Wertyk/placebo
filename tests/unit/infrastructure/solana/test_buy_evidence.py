import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import httpx
import pytest
from solders.pubkey import Pubkey

from placebo.application.ports import BuyAmounts, BuyRequest
from placebo.domain.market.models import Trade
from placebo.domain.universe.migration import WSOL_MINT
from placebo.infrastructure.solana import decode
from placebo.infrastructure.solana.buy_evidence import SolanaBuyEvidence
from placebo.infrastructure.solana.rpc import SolanaRpc

BUY = bytes.fromhex("66063d1201daebea")
BUY_EXACT_QUOTE = bytes.fromhex("c62e1552b4d9e870")
BUY_V2 = bytes.fromhex("b817ee6167c5d33d")
BUY_EXACT_QUOTE_V2 = bytes.fromhex("c2ab1c46684d5b2f")
SPL_PROGRAM_ID = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
TIME = 600


def _key(number: int) -> str:
    return str(Pubkey.from_bytes(bytes([number]) * 32))


def _encode(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    digits = []
    while number:
        number, remainder = divmod(number, 58)
        digits.append(BASE58[remainder])
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + "".join(reversed(digits))


def _synthetic_buy(
    discriminator: bytes,
    *,
    bad_fee: bool = False,
    bad_vault: bool = False,
    pool_id: str | None = None,
    signature: str = "2" * 87,
) -> dict:

    curve, lp, protocol, creator = 1_000_000_000, 200_000, 9_300_000, 3_000_000
    gross, tokens = curve + lp + protocol + creator, 9_900_990
    version_two = discriminator in (BUY_V2, BUY_EXACT_QUOTE_V2)
    exact_quote = discriminator in (BUY_EXACT_QUOTE, BUY_EXACT_QUOTE_V2)
    buyback = protocol // 2 if version_two else 0
    vault_gain = gross - buyback if version_two else curve + lp
    keys = [_key(i) for i in range(1, 21)]
    keys[0] = pool_id if pool_id is not None else keys[0]
    keys[4] = WSOL_MINT
    keys[18] = SPL_PROGRAM_ID
    keys[19] = str(decode.PUMP_SWAP)
    account_positions = list(range(17 if version_two else 18))
    authority_index = 15
    keys[authority_index] = str(Pubkey.find_program_address([b"__event_authority"], decode.PUMP_SWAP)[0])
    payload = struct.pack(
        "<q13Q",
        TIME,
        tokens,
        gross,
        0,
        gross,
        100_000_000,
        20_000_000_000,
        gross if exact_quote else curve,
        2,
        lp,
        93,
        protocol,
        curve + lp,
        curve if exact_quote else gross,
    )
    payload += b"".join(bytes(Pubkey.from_string(keys[i])) for i in (0, 1, 5, 6, 9, 10, 17))
    payload += struct.pack("<QQ", 30, creator)
    name = {
        BUY: b"buy",
        BUY_V2: b"buy_v2",
        BUY_EXACT_QUOTE: b"buy_exact_quote_in",
        BUY_EXACT_QUOTE_V2: b"buy_exact_quote_in_v2",
    }[discriminator]
    payload += bytes(41) + struct.pack("<I", len(name)) + name
    payload += struct.pack("<4Q", 0, 0, 5000 if version_two else 0, buyback)
    prefix = bytes.fromhex("e445a52e51cb9a1d67f4521f2cf57777")

    def instruction(program: int, accounts: list[int], data: bytes, height: int) -> dict:
        return {"programIdIndex": program, "accounts": accounts, "data": _encode(data), "stackHeight": height}

    def transfer(source: int, dest: int, authority: int, amount: int) -> dict:
        return instruction(18, [source, dest, authority], struct.pack("<BQ", 3, amount), 2)

    def balance(index: int, mint: int, amount: int, decimals: int) -> dict:
        return {
            "accountIndex": index,
            "mint": keys[mint],
            "uiTokenAmount": {"amount": str(amount), "decimals": decimals},
        }

    fees = (
        [transfer(6, 14, 1, buyback - bad_fee)]
        if version_two
        else [
            transfer(6, 10, 1, protocol - bad_fee),
            transfer(6, 17, 1, creator),
        ]
    )
    return {
        "slot": 100,
        "blockTime": TIME,
        "meta": {
            "err": None,
            "fee": 505_000,
            "preTokenBalances": [balance(7, 3, 100_000_000, 6), balance(8, 4, 20_000_000_000, 9)],
            "postTokenBalances": [
                balance(7, 3, 100_000_000 - tokens, 6),
                balance(8, 4, 20_000_000_000 + vault_gain - bad_vault, 9),
                balance(5, 3, tokens, 6),
            ],
            "innerInstructions": [
                {
                    "index": 0,
                    "instructions": [
                        transfer(7, 5, 0, tokens),
                        transfer(6, 8, 1, vault_gain),
                        *fees,
                        instruction(19, [authority_index], prefix + payload, 2),
                    ],
                }
            ],
        },
        "transaction": {
            "signatures": [signature],
            "message": {
                "accountKeys": keys,
                "instructions": [
                    instruction(19, account_positions, discriminator + bytes(16), 1),
                ],
            },
        },
    }


@pytest.mark.parametrize("discriminator", [BUY, BUY_EXACT_QUOTE, BUY_V2, BUY_EXACT_QUOTE_V2])
@pytest.mark.parametrize("inconsistent", [None, "fee", "vault", "token_output"])
def test_finalized_pumpswap_buy_reconciles_spend_vault_fees_and_output(
    discriminator: bytes,
    inconsistent: str | None,
) -> None:
    value = _synthetic_buy(discriminator, bad_fee=inconsistent == "fee", bad_vault=inconsistent == "vault")
    if inconsistent == "token_output":
        value["meta"]["innerInstructions"][0]["instructions"][0]["data"] = _encode(struct.pack("<BQ", 3, 1))
    trade = Trade(100, datetime.fromtimestamp(TIME, UTC), "2" * 87, _key(2), "sell", 0.0)

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        assert call["method"] == "getTransaction"
        assert call["params"][0] == trade.tx_hash
        assert call["params"][1]["commitment"] == "finalized"
        return httpx.Response(200, json={"result": value})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        rpc = SolanaRpc(client, "https://rpc.example.test")
        amounts = SolanaBuyEvidence(rpc).read_buy(BuyRequest(_key(1), _key(4), 6, trade))
    if inconsistent:
        assert amounts == "undecodable"
    else:
        assert isinstance(amounts, BuyAmounts)
        assert amounts == BuyAmounts(1_012_500_000, 1_000_000_000, 9_900_990, 200_000)


def test_known_exact_quote_v2_swap_with_wrapped_then_closed_wsol() -> None:
    fixture = Path(__file__).resolve().parents[3] / "fixtures/solana/pumpswap_buy_exact_quote_in_v2.json"
    value = json.loads(fixture.read_text())["result"]
    keys = value["transaction"]["message"]["accountKeys"]
    accounts = value["transaction"]["message"]["instructions"][6]["accounts"]
    pool, trader, base = (keys[accounts[i]] for i in (0, 1, 3))
    trade = Trade(
        value["slot"],
        datetime.fromtimestamp(value["blockTime"], UTC),
        value["transaction"]["signatures"][0],
        trader,
        "buy",
        0.0,
    )
    amounts = decode.decode_buy_amounts(value, BuyRequest(pool, base, 6, trade))
    assert amounts is not None
    assert (amounts.gross_lamports, amounts.curve_lamports, amounts.tokens_raw) == (
        1_250_000_000,
        1_234_567_900,
        10_705_213_701_459,
    )


def _recorded_buy(name: str) -> tuple[dict, BuyRequest]:
    fixture = Path(__file__).resolve().parents[3] / f"fixtures/solana/pumpswap_buy_{name}.json"
    transaction = json.loads(fixture.read_text())["result"]
    keys = decode._account_keys(transaction)
    roots = decode._invocations(transaction, keys)
    (swap,) = (
        node
        for root in roots
        for node in root.walk()
        if node.program == str(decode.PUMP_SWAP) and node.discriminator in decode._BUY_FORMS
    )
    trade = Trade(
        transaction["slot"],
        datetime.fromtimestamp(transaction["blockTime"], UTC),
        transaction["transaction"]["signatures"][0],
        swap.accounts[1],
        "buy",
        0.0,
    )
    (base_vault_balance,) = (
        row for row in transaction["meta"]["preTokenBalances"] if keys[row["accountIndex"]] == swap.accounts[7]
    )
    return transaction, BuyRequest(
        swap.accounts[0], swap.accounts[3], base_vault_balance["uiTokenAmount"]["decimals"], trade
    )


def test_read_requests_finalized_version_one_transaction() -> None:
    transaction, buy = _recorded_buy("v1")
    assert transaction["version"] == 1

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        assert call["method"] == "getTransaction"
        assert call["params"] == [
            buy.trade.tx_hash,
            {"commitment": "finalized", "encoding": "json", "maxSupportedTransactionVersion": 1},
        ]
        return httpx.Response(200, json={"result": transaction})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        amounts = SolanaBuyEvidence(SolanaRpc(client, "https://rpc.example.test")).read_buy(buy)
    assert amounts == BuyAmounts(16_000_000, 15_841_583, 2_481_861_283, 31_684)


@pytest.mark.parametrize(
    "reply",
    [{"error": {"code": -32015}}, {"error": {"code": -32603}}, {"result": None}, {"result": {"version": 2}}],
)
def test_rpc_errors_and_null_are_unreadable(reply: dict) -> None:
    _, buy = _recorded_buy("v1")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    with httpx.Client(transport=transport) as client:
        assert SolanaBuyEvidence(SolanaRpc(client, "https://rpc.example.test")).read_buy(buy) == "unreadable"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("event_clock", (16_620_248, 16_415_057, 742_334_427_228)),
        ("router_exact_quote", (72_253_366, 72_037_253, 12_766_172)),
        ("router_buy", (6_667_390_408, 6_647_448_061, 34_109_923_658)),
        ("router_v1", (25_950_696, 25_630_316, 1_249_076_644_933)),
        ("split_v1", (201_878_810, 199_386_477, 980_693_901_429)),
        ("split_legacy", (28_717_272, 28_531_814, 653_537_175)),
    ],
)
def test_finalized_buy_fixtures(name: str, expected: tuple[int, int, int]) -> None:
    transaction, buy = _recorded_buy(name)
    amounts = decode.decode_buy_amounts(transaction, buy)
    assert amounts is not None
    assert (amounts.gross_lamports, amounts.curve_lamports, amounts.tokens_raw) == expected


@pytest.mark.parametrize(("offset", "decoded"), [(-3, False), (-2, True), (2, True), (3, False)])
def test_event_clock_tolerance_is_inclusive_and_block_time_stays_exact(offset: int, decoded: bool) -> None:
    transaction = _synthetic_buy(BUY)
    event = transaction["meta"]["innerInstructions"][0]["instructions"][-1]
    child = decode._read_instruction(event, transaction["transaction"]["message"]["accountKeys"])
    event["data"] = _encode(child.data[:16] + struct.pack("<q", TIME + offset) + child.data[24:])
    trade = Trade(100, datetime.fromtimestamp(TIME, UTC), "2" * 87, _key(2), "buy", 0.0)
    buy = BuyRequest(_key(1), _key(4), 6, trade)
    assert (decode.decode_buy_amounts(transaction, buy) is not None) is decoded
    transaction["blockTime"] += 1
    assert decode.decode_buy_amounts(transaction, buy) is None


def test_rejects_offsetting_vault_transfers_outside_the_swap() -> None:
    transaction = _synthetic_buy(BUY)
    trade = Trade(100, datetime.fromtimestamp(TIME, UTC), "2" * 87, _key(2), "buy", 0.0)
    buy = BuyRequest(_key(1), _key(4), 6, trade)
    for accounts in ([7, 5, 0], [5, 7, 1]):
        transaction["transaction"]["message"]["instructions"].append(
            {"programIdIndex": 18, "accounts": accounts, "data": _encode(struct.pack("<BQ", 3, 1)), "stackHeight": 1}
        )
    assert decode.decode_buy_amounts(transaction, buy) is None


@pytest.mark.parametrize(
    ("declared", "fee_change"), [(True, "total"), (True, "allocation"), (False, "total"), (False, None)]
)
def test_split_protocol_fee_must_reconcile_to_the_lamport(declared: bool, fee_change: str | None) -> None:
    transaction, buy = _recorded_buy("split_v1")
    keys = decode._account_keys(cast("decode._Result", transaction))
    buyback, recipient_fee = 927_147, 927_148
    changes = {buyback: 1} if fee_change is not None else {}
    if fee_change == "allocation":
        changes[recipient_fee] = -1
    edits = 0
    for group in transaction["meta"]["innerInstructions"]:
        for instruction in group["instructions"]:
            node = decode._read_instruction(instruction, keys)
            if (
                not declared
                and node.program == str(decode.PUMP_SWAP)
                and node.data.startswith(decode._EVENT_TAG + decode._BUY_EVENT)
            ):
                # Retain the fields through buyback_fee_basis_points.
                length = 16 + decode._BUY_IX_NAME_OFFSET + 4 + len("buy_exact_quote_in") + 24
                instruction["data"] = _encode(node.data[:length])
                edits += 1
            elif node.program == SPL_PROGRAM_ID and node.data[:1] == b"\x0c":
                (amount,) = struct.unpack_from("<Q", node.data, 1)
                if amount in changes:
                    instruction["data"] = _encode(
                        node.data[:1] + struct.pack("<Q", amount + changes[amount]) + node.data[9:]
                    )
                    edits += 1
    assert edits == len(changes) + int(not declared)
    assert (decode.decode_buy_amounts(transaction, buy) is None) == (fee_change is not None)


def test_buy_read_attempt_budget_counts_transient_retries() -> None:
    _, buy = _recorded_buy("v1")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"error": {"code": -32005}}))
    sleeps: list[float] = []
    limit = 2
    with httpx.Client(transport=transport) as client:
        rpc = SolanaRpc(client, "https://rpc.example.test", min_interval=0, max_calls=limit, sleep=sleeps.append)
        source = SolanaBuyEvidence(rpc)
        assert source.read_buy(buy) == "unreadable"
        assert source.read_buy(buy) == "rpc_budget_exhausted"
        assert rpc.calls == limit
        assert len(sleeps) == 1
