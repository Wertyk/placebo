import base64
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from solders.pubkey import Pubkey

from placebo.infrastructure.solana import decode as decoder
from placebo.infrastructure.solana.decode import (
    PUMP,
    PUMP_SWAP,
    WSOL,
    decode_transaction,
    is_canonical_pool,
    read_withdraw_authority,
)

FIXTURES = Path(__file__).parents[3] / "fixtures" / "solana"
M2_SWAP_PROGRAM_INDEX = 28
M2_BOOST_EVENT_PREFIX = bytes.fromhex("e445a52e51cb9a1dae7c4af90451f611")
INIT_BOOST = bytes.fromhex("8ce9215e845ac28f")
MIGRATION_EVENT_PREFIX = bytes.fromhex("e445a52e51cb9a1dbde95db95c94ea94")
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        (
            "v2",
            (
                "8yAuxMjL5a2rHf96LdULooUDGKwVrahAXmxFUxqDMhZg",
                84_990_359_056,
                206_900_000_000_000,
                "standard",
                "migrate_v2",
            ),
        ),
        (
            "legacy",
            (
                "78NwZQYMgSZiCfCZvrNpjpRD34W4A3YVjMzWTmm87498",
                84_990_359_190,
                206_900_000_000_001,
                "standard",
                "migrate",
            ),
        ),
        (
            "mayhem",
            ("BbRGNDAguY7VdXzeZVNM7namyjkyym4s2JbL2Xc4Fnb5", 60_483_747, 206_900_000_000_000, "mayhem", "migrate_v2"),
        ),
    ],
)
def test_migration_fixture(fixture: str, expected: tuple[str, int, int, str, str]) -> None:
    tx = _read_fixture(fixture)
    result = decode_transaction(tx)
    (migration,) = result.pools
    assert (
        migration.pool_address,
        migration.q0_lamports,
        migration.b0_raw,
        migration.mode,
        migration.instruction,
    ) == expected
    assert (migration.base_decimals, migration.quote_decimals) == (6, 9)
    assert migration.quote_mint == str(WSOL)
    assert migration.migration_signature == tx["transaction"]["signatures"][0]
    assert migration.slot == tx["slot"]
    assert migration.block_time == datetime.fromtimestamp(tx["blockTime"], UTC)
    assert not result.non_wsol_pools
    assert not result.decode_failures


@pytest.mark.parametrize("fixture", ["legacy", "v2", "mayhem"])
def test_missing_vault_balances_leave_a_retryable_opening_gap(fixture: str) -> None:
    tx = _read_fixture(fixture)
    del tx["meta"]["preTokenBalances"]
    del tx["meta"]["postTokenBalances"]

    result = decode_transaction(tx)

    assert result.pools == ()
    assert result.decode_failures == 1
    assert not result.non_wsol_pools


@pytest.mark.parametrize(("fixture", "quote_amount"), [("legacy", "84990359190"), ("v2", "67405853768")])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("phase", ["preTokenBalances", "postTokenBalances"])
@pytest.mark.parametrize("field", ["amount", "decimals"])
def test_conflicting_vault_balances_leave_a_decode_gap(
    fixture: str, quote_amount: str, reverse: bool, phase: str, field: str
) -> None:
    tx = _read_fixture(fixture)
    create, _ = _creation_instructions(tx)
    vault_index = create["accounts"][10]
    original = next(row for row in tx["meta"]["postTokenBalances"] if row["accountIndex"] == vault_index)
    assert original["uiTokenAmount"]["amount"] == quote_amount
    duplicate = deepcopy(original)
    duplicate["uiTokenAmount"][field] = str(int(quote_amount) + 1) if field == "amount" else 8
    rows = [row for row in tx["meta"][phase] if row["accountIndex"] != vault_index]
    tx["meta"][phase] = rows + ([duplicate, original] if reverse else [original, duplicate])

    result = decode_transaction(tx)

    assert result.pools == ()
    assert result.decode_failures == 1
    assert not result.non_wsol_pools


@pytest.mark.parametrize("invalid", [84990359190.75, 84990359190.0, "+84990359190", " 84990359190 ", "84_990_359_190"])
def test_non_integer_wire_amount_cannot_match_final_quote_balance(invalid: int | float | str) -> None:
    tx = _read_fixture("legacy")
    create, _ = _creation_instructions(tx)
    rows = tx["meta"]["postTokenBalances"]
    duplicate = deepcopy(next(row for row in rows if row["accountIndex"] == create["accounts"][10]))
    duplicate["uiTokenAmount"]["amount"] = invalid
    rows.append(duplicate)

    result = decode_transaction(tx)

    assert not result.pools
    assert result.decode_failures == 1


@pytest.mark.parametrize("fixture", ["legacy", "v2", "mayhem"])
def test_missing_final_quote_amount_reaches_quote_reconciliation(fixture: str, monkeypatch: pytest.MonkeyPatch) -> None:
    tx = _read_fixture(fixture)
    create, _ = _creation_instructions(tx)
    vault_index = create["accounts"][10]
    quote_balance = next(row for row in tx["meta"]["postTokenBalances"] if row["accountIndex"] == vault_index)
    del quote_balance["uiTokenAmount"]["amount"]
    effective_quote = decoder._effective_quote
    reached = False

    def observe_reconciliation(
        migrate: decoder._Invocation,
        create: decoder._Invocation,
        identity: tuple[str, str, str, str],
        deposit: int,
        context: decoder._MigrationContext,
    ) -> int:
        nonlocal reached
        with pytest.raises(ValueError, match="final quote vault balance is missing") as error:
            effective_quote(migrate, create, identity, deposit, context)
        reached = True
        raise error.value

    monkeypatch.setattr(decoder, "_effective_quote", observe_reconciliation)
    result = decode_transaction(tx)

    assert reached
    assert result.pools == ()
    assert result.decode_failures == 1
    assert not result.non_wsol_pools


def test_transfer_fee_quote_is_counted_as_non_wsol() -> None:
    result = decode_transaction(_read_fixture("fee_quote"))
    assert result.pools == ()
    assert result.non_wsol_pools == 1
    assert result.decode_failures == 0


def test_transfer_fee_quote_migration_event_must_report_the_gross_deposit() -> None:
    tx = _read_fixture("fee_quote")
    _, creation = _creation_instructions(tx)
    completion = next(
        ix
        for group in tx["meta"]["innerInstructions"]
        for ix in group["instructions"]
        if _decode58(ix["data"]).startswith(MIGRATION_EVENT_PREFIX)
    )
    net_quote_offset = 16 + 132
    deposit_quote_offset = 16 + 72
    net_quote = _decode58(creation["data"])[net_quote_offset : net_quote_offset + 8]
    data = _decode58(completion["data"])
    completion["data"] = _encode58(data[:deposit_quote_offset] + net_quote + data[deposit_quote_offset + 8 :])
    _set_trace_logs(tx)

    result = decode_transaction(tx)
    assert result.pools == ()
    assert result.non_wsol_pools == 0
    assert result.decode_failures == 1


def test_wsol_pool_quote_reserve_must_match_the_instruction_input() -> None:
    tx = _read_fixture("legacy")
    create, event = _creation_instructions(tx)
    data = bytearray(_decode58(event["data"]))
    data[16 + 132] ^= 1  # Change the credited quote without changing either event's input amounts.
    event["data"] = _encode58(bytes(data))
    _set_trace_logs(tx)
    # Keep final vault evidence consistent with the altered reserve so the deposit check must catch it.
    _set_final_quote_balance(tx, create, int.from_bytes(data[16 + 132 : 16 + 140], "little"))

    result = decode_transaction(tx)
    assert result.pools == ()
    assert result.decode_failures == 1


def test_no_op_and_failed_transactions() -> None:
    tx = json.loads((FIXTURES / "pump_migration_no_op.json").read_text())["result"]
    assert "Program log: Bonding curve already migrated" in tx["meta"]["logMessages"]
    result = decode_transaction(tx)
    assert not result.pools
    assert not result.decode_failures
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    tx["meta"]["err"] = {"InstructionError": [0, "Custom"]}
    tx["meta"]["innerInstructions"] = []
    tx["meta"]["logMessages"] = [f"Program {PUMP} invoke [1]", f"Program {PUMP} failed: custom"]
    result = decode_transaction(tx)
    assert not result.pools
    assert not result.decode_failures


def test_canonical_pool_requires_pump_creator_and_index_zero() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    keys = tx["transaction"]["message"]["accountKeys"]
    keys += tx["meta"]["loadedAddresses"]["writable"] + tx["meta"]["loadedAddresses"]["readonly"]
    swap = next(
        ix for ix in tx["meta"]["innerInstructions"][0]["instructions"] if ix["programIdIndex"] == M2_SWAP_PROGRAM_INDEX
    )
    pool, creator, base, quote = (Pubkey.from_string(keys[swap["accounts"][i]]) for i in (0, 2, 3, 4))
    assert is_canonical_pool(pool, 0, creator, base, quote)
    index_one_pool, _ = Pubkey.find_program_address(
        [b"pool", bytes((1, 0)), bytes(creator), bytes(base), bytes(quote)], PUMP_SWAP
    )
    assert not is_canonical_pool(index_one_pool, 1, creator, base, quote)
    permissionless = Pubkey.new_unique()
    rogue_pool, _ = Pubkey.find_program_address(
        [b"pool", bytes(2), bytes(permissionless), bytes(base), bytes(quote)], PUMP_SWAP
    )
    assert not is_canonical_pool(rogue_pool, 0, permissionless, base, quote)


def test_nested_migration_and_unrelated_create_pool() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    outer = tx["transaction"]["message"]["instructions"]
    group = tx["meta"]["innerInstructions"][0]
    migrate = outer[0]
    migrate["stackHeight"] = 2
    for inner in group["instructions"]:
        inner["stackHeight"] += 1
    group["instructions"].insert(0, migrate)
    outer[0] = {"programIdIndex": 18, "accounts": [], "data": "", "stackHeight": 1}
    _set_trace_logs(tx)
    direct = decode_transaction(tx)
    assert len(direct.pools) == 1
    assert direct.decode_failures == 0

    # Leave the completion CPI in the migrate subtree and append create_pool
    # afterwards as a sibling invocation under the wrapper.
    queue = group["instructions"]
    create_at = next(i for i, ix in enumerate(queue) if ix["programIdIndex"] == M2_SWAP_PROGRAM_INDEX)
    child_height = queue[create_at]["stackHeight"]
    create_end = next(i for i in range(create_at + 1, len(queue)) if queue[i]["stackHeight"] <= child_height)
    create_subtree = queue[create_at:create_end]
    del queue[create_at:create_end]
    completion = next(ix for ix in queue if _decode58(ix["data"]).startswith(MIGRATION_EVENT_PREFIX))
    assert completion["stackHeight"] == migrate["stackHeight"] + 1
    assert all(ix["stackHeight"] > migrate["stackHeight"] for ix in queue[1:])
    for ix in create_subtree:
        ix["stackHeight"] -= 1
    queue.extend(create_subtree)
    # Isolate ancestry matching from boost and log reconciliation.
    queue[:] = _without_boost(queue)
    _set_final_quote_balance(tx, create_subtree[0])
    _set_trace_logs(tx)

    keys = decoder._account_keys(tx)
    parsed_migrate = next(
        ix for root in decoder._invocations(tx, keys) for ix in root.walk() if decoder._is_migration(ix)
    )
    assert tuple(decoder._events(parsed_migrate, MIGRATION_EVENT_PREFIX[8:])) == (_decode58(completion["data"])[16:],)
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


@pytest.mark.parametrize(
    ("defect", "expected_modes"),
    [
        (None, {"mayhem", "standard"}),
        ("short_pubkey", {"standard"}),
        ("missing_event_accounts", {"standard"}),
        ("conflicting_balance", {"mayhem"}),
        ("nonnumeric_balance", {"mayhem"}),
    ],
)
def test_multiple_migrations_in_one_transaction(defect: str | None, expected_modes: set[str]) -> None:
    m2 = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    m3 = json.loads((FIXTURES / "pump_migration_mayhem.json").read_text())["result"]
    first = m2["transaction"]["message"]
    second = m3["transaction"]["message"]
    for tx in (m2, m3):
        keys = tx["transaction"]["message"]["accountKeys"]
        loaded = tx["meta"].pop("loadedAddresses")
        keys.extend(loaded["writable"] + loaded["readonly"])
    offset = len(first["accountKeys"])
    first["accountKeys"].extend(second["accountKeys"])
    for kind in ("preTokenBalances", "postTokenBalances"):
        m2["meta"][kind].extend(
            dict(balance, accountIndex=balance["accountIndex"] + offset) for balance in m3["meta"][kind]
        )
    first_count = len(first["instructions"])
    first["instructions"].extend(second["instructions"])
    group_end = []
    for group in m3["meta"]["innerInstructions"]:
        group["index"] += first_count
        group_end.extend(group["instructions"])
        m2["meta"]["innerInstructions"].append(group)
    for ix in second["instructions"] + group_end:
        ix["programIdIndex"] += offset
        ix["accounts"] = [index + offset for index in ix["accounts"]]

    m2["meta"]["logMessages"].extend(m3["meta"]["logMessages"])
    completion = next(ix for ix in group_end if _decode58(ix["data"]).startswith(MIGRATION_EVENT_PREFIX))
    if defect == "short_pubkey":
        completion["data"] = _encode58(_decode58(completion["data"])[: 16 + 128 + 31])
    elif defect == "missing_event_accounts":
        del completion["accounts"]
    elif defect in ("conflicting_balance", "nonnumeric_balance"):
        create, _ = _creation_instructions(m2)
        rows = m2["meta"]["postTokenBalances"]
        duplicate = deepcopy(next(row for row in rows if row["accountIndex"] == create["accounts"][10]))
        amount = duplicate["uiTokenAmount"]["amount"]
        duplicate["uiTokenAmount"]["amount"] = str(int(amount) + 1) if defect == "conflicting_balance" else "invalid"
        rows.append(duplicate)

    result = decode_transaction(m2)
    assert {pool.mode for pool in result.pools} == expected_modes
    assert result.decode_failures == int(defect is not None)


def test_missing_inner_metadata_is_a_decode_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    tx["meta"]["innerInstructions"] = None
    assert decode_transaction(tx).decode_failures == 1


def test_invalid_mode_is_a_decode_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    create = next(
        ix for ix in tx["meta"]["innerInstructions"][0]["instructions"] if ix["programIdIndex"] == M2_SWAP_PROGRAM_INDEX
    )
    data = bytearray(_decode58(create["data"]))
    data[58] = 1  # Disagrees with the authenticated CreatePoolEvent.
    create["data"] = _encode58(bytes(data))
    assert decode_transaction(tx).decode_failures == 1


@pytest.mark.parametrize("offset", [-123, 123, -67_405_853_768])
def test_effective_quote_uses_post_boost_real_quote_and_signed_offset(offset: int) -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    for ix in tx["meta"]["innerInstructions"][0]["instructions"]:
        if ix["programIdIndex"] == M2_SWAP_PROGRAM_INDEX:
            data = _decode58(cast("str", ix["data"]))
            if data.startswith(M2_BOOST_EVENT_PREFIX):
                ix["data"] = _encode58(data[:120] + offset.to_bytes(16, "little", signed=True) + data[136:])
                break
    for index, log in enumerate(tx["meta"]["logMessages"]):
        if _is_boost_event_log(log):
            data = base64.b64decode(log.removeprefix("Program data: "))
            tx["meta"]["logMessages"][index] = (
                "Program data: "
                + base64.b64encode(data[:112] + offset.to_bytes(16, "little", signed=True) + data[128:]).decode()
            )
    result = decode_transaction(tx)
    expected = 67_405_853_768 + offset
    if expected > 0:
        assert [pool.q0_lamports for pool in result.pools] == [expected]
    else:
        assert not result.pools
        assert result.decode_failures == 1


def _decode58(data: str) -> bytes:
    number = 0
    for digit in data:
        number = number * len(BASE58) + BASE58.index(digit)
    return bytes(len(data) - len(data.lstrip("1"))) + number.to_bytes((number.bit_length() + 7) // 8, "big")


def _encode58(data: bytes) -> str:
    number = int.from_bytes(data, "big")
    digits = []
    while number:
        number, digit = divmod(number, len(BASE58))
        digits.append(BASE58[digit])
    return "1" * (len(data) - len(data.lstrip(b"\x00"))) + "".join(reversed(digits))


@pytest.mark.parametrize("keep_completion_event", [True, False])
def test_creation_evidence_without_create_cpi_is_a_gap(keep_completion_event: bool) -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    if keep_completion_event:
        prefix = bytes.fromhex("e445a52e51cb9a1dbde95db95c94ea94")
        group = tx["meta"]["innerInstructions"][0]
        group["instructions"] = [ix for ix in group["instructions"] if _decode58(ix["data"]).startswith(prefix)]
        tx["meta"]["logMessages"] = None
    else:
        tx["meta"]["innerInstructions"] = []
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def test_unrelated_swap_log_is_not_creation_evidence() -> None:
    tx = json.loads((FIXTURES / "pump_migration_no_op.json").read_text())["result"]
    swap_index = decoder._account_keys(tx).index(str(PUMP_SWAP))
    tx["transaction"]["message"]["instructions"].append(
        {"programIdIndex": swap_index, "accounts": [], "data": "", "stackHeight": 1}
    )
    tx["meta"]["logMessages"].extend(
        [f"Program {PUMP_SWAP} invoke [1]", "Program log: Instruction: Buy", f"Program {PUMP_SWAP} success"]
    )
    assert not decode_transaction(tx).decode_failures


@pytest.mark.parametrize(
    ("fixture", "ix_len", "event_len", "accepted"),
    [
        ("legacy", 26, 293, True),
        ("legacy", 58, 293, False),
        ("mayhem", 58, 325, False),
        ("mayhem", 26, 293, False),
        ("v2", 61, 336, False),
    ],
)
def test_exact_creation_layouts(fixture: str, ix_len: int, event_len: int, accepted: bool) -> None:
    tx = json.loads((FIXTURES / f"pump_migration_{fixture}.json").read_text())["result"]
    create, event = _creation_instructions(tx)
    create["data"] = _encode58(_decode58(create["data"])[:ix_len])
    event["data"] = _encode58(_decode58(event["data"])[: 16 + event_len])
    _set_trace_logs(tx)
    result = decode_transaction(tx)
    assert [pool.mode for pool in result.pools] == (["standard"] if accepted else [])
    assert result.decode_failures == int(not accepted)


def test_short_pubkey_in_creation_event_is_a_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    _, event = _creation_instructions(tx)
    event["data"] = _encode58(_decode58(event["data"])[: 16 + 165 + 31])
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def test_short_global_authority_raises_value_error() -> None:
    data = bytes.fromhex("a7e8e8b1c86c727f") + bytes(105 + 31)
    with pytest.raises(ValueError, match="32 bytes"):
        read_withdraw_authority(str(PUMP), data)


@pytest.mark.parametrize(("byte_offset", "decimals"), [(107, 6), (106, 7)])
def test_creation_decimals_require_wsol_and_match_vault_metadata(byte_offset: int, decimals: int) -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    _, event = _creation_instructions(tx)
    data = bytearray(_decode58(event["data"]))
    data[16 + byte_offset] = decimals
    event["data"] = _encode58(bytes(data))
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def _creation_instructions(tx: Any) -> tuple[dict[str, str], dict[str, str]]:  # noqa: ANN401
    instructions = [ix for group in tx["meta"]["innerInstructions"] for ix in group["instructions"]]
    prefixes = bytes.fromhex("e992d18ecf6840bc"), bytes.fromhex("e445a52e51cb9a1db1310cd2a076a774")
    create, event = (next(ix for ix in instructions if _decode58(ix["data"]).startswith(prefix)) for prefix in prefixes)
    return create, event


def _set_final_quote_balance(tx: dict[str, Any], create: dict[str, Any], amount: int | None = None) -> None:
    vault_index = create["accounts"][10]
    balance = next(b for b in tx["meta"]["postTokenBalances"] if b["accountIndex"] == vault_index)
    if amount is None:
        amount = int.from_bytes(_decode58(create["data"])[18:26], "little")
    balance["uiTokenAmount"]["amount"] = str(amount)


@pytest.mark.parametrize(("slot", "expected"), [(379_632_031, "standard"), (379_632_032, None)])
def test_legacy_requires_slot_before_first_observed_flag(slot: int, expected: str | None) -> None:
    tx = json.loads((FIXTURES / "pump_migration_legacy.json").read_text())["result"]
    tx["slot"] = slot
    _set_trace_logs(tx)
    result = decode_transaction(tx)
    assert [pool.mode for pool in result.pools] == ([expected] if expected else [])
    assert result.decode_failures == int(expected is None)


@pytest.mark.parametrize("instruction_size", [59, 60])
def test_older_flagged_layouts_are_supported(instruction_size: int) -> None:
    tx = json.loads((FIXTURES / "pump_migration_mayhem.json").read_text())["result"]
    create, event = _creation_instructions(tx)
    create["data"] = _encode58(_decode58(create["data"])[:instruction_size])
    event["data"] = _encode58(_decode58(event["data"])[: 16 + 326])
    _set_trace_logs(tx)
    result = decode_transaction(tx)
    assert [pool.mode for pool in result.pools] == ["mayhem"]
    assert not result.decode_failures


def test_record_authority_comes_from_migrate_account() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    message = tx["transaction"]["message"]
    authority = str(Pubkey.new_unique())
    message["accountKeys"][message["instructions"][0]["accounts"][1]] = authority
    (row,) = decode_transaction(tx).pools
    assert row.withdraw_authority == authority


def test_success_without_creation_trace_or_affirmative_noop_is_a_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    tx["meta"]["innerInstructions"] = []
    tx["meta"]["logMessages"] = None
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


@pytest.mark.parametrize("boost_evidence", ["instruction_log", "event_log", "truncated_event_log", "both"])
def test_missing_boost_cpi_never_uses_unboosted_deposit(boost_evidence: str) -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    group = tx["meta"]["innerInstructions"][0]
    group["instructions"] = _without_boost(group["instructions"])
    create, _ = _creation_instructions(tx)
    _set_final_quote_balance(tx, create)  # Only the logs indicate that a boost took place.
    logs = tx["meta"]["logMessages"]
    if boost_evidence == "instruction_log":
        logs[:] = [log for log in logs if not _is_boost_event_log(log)]
    if boost_evidence in ("event_log", "truncated_event_log"):
        logs.remove("Program log: Instruction: InitBoost")
    if boost_evidence == "truncated_event_log":
        logs[:] = [log[:-1] if _is_boost_event_log(log) else log for log in logs]
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def test_cpi_index_conflicting_with_authenticated_creation_is_a_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    create, _ = _creation_instructions(tx)
    data = _decode58(create["data"])
    create["data"] = _encode58(data[:8] + bytes((1, 0)) + data[10:])
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def _is_boost_event_log(log: str) -> bool:
    prefix = "Program data: "
    return log.startswith(prefix) and base64.b64decode(log[len(prefix) :]).startswith(M2_BOOST_EVENT_PREFIX[8:])


def _without_boost(instructions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    start = next(i for i, ix in enumerate(instructions) if _decode58(ix["data"]).startswith(INIT_BOOST))
    depth = instructions[start]["stackHeight"]
    end = next(i for i in range(start + 1, len(instructions)) if instructions[i]["stackHeight"] <= depth)
    return instructions[:start] + instructions[end:]


def test_quote_vault_change_is_evidence_when_both_boost_traces_are_missing() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    group = tx["meta"]["innerInstructions"][0]
    group["instructions"] = _without_boost(group["instructions"])
    tx["meta"]["logMessages"] = None
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1


def test_missing_wrapper_trace_and_logs_are_a_gap() -> None:
    tx = json.loads((FIXTURES / "pump_migration_v2.json").read_text())["result"]
    msg = tx["transaction"]["message"]
    msg["instructions"][0] = {"programIdIndex": 18, "accounts": [], "data": "", "stackHeight": 1}
    tx["meta"]["innerInstructions"] = None
    tx["meta"]["logMessages"] = None
    assert decode_transaction(tx).decode_failures == 1


def _read_fixture(name: str) -> Any:  # noqa: ANN401
    return json.loads((FIXTURES / f"pump_migration_{name}.json").read_bytes())["result"]


def _set_trace_logs(tx: Any, messages: dict[int, list[str]] | None = None) -> None:  # noqa: ANN401
    """Make synthetic, structurally complete logs for tests that edit a trace."""
    keys = decoder._account_keys(tx)
    groups = {g["index"]: g["instructions"] for g in tx["meta"]["innerInstructions"]}
    logs: list[str] = []
    stack: list[str] = []
    for i, outer in enumerate(tx["transaction"]["message"]["instructions"]):
        for ix, depth in [(outer, 1), *((ix, ix["stackHeight"]) for ix in groups.get(i, []))]:
            while len(stack) >= depth:
                logs.append(f"Program {stack.pop()} success")
            program = keys[ix["programIdIndex"]]
            stack.append(program)
            logs.append(f"Program {program} invoke [{depth}]")
            logs.extend((messages or {}).get(id(ix), []))
    while stack:
        logs.append(f"Program {stack.pop()} success")
    tx["meta"]["logMessages"] = logs


@pytest.mark.parametrize("orphan_events", [False, True])
def test_r3_h2_missing_nested_migrate_is_retryable(orphan_events: bool) -> None:
    tx = _read_fixture("mayhem")
    keys = decoder._account_keys(tx)
    message = tx["transaction"]["message"]
    group = next(
        g
        for g in tx["meta"]["innerInstructions"]
        if keys[message["instructions"][g["index"]]["programIdIndex"]] == str(PUMP)
    )
    migrate = message["instructions"][group["index"]]
    message["instructions"][group["index"]] = {
        "programIdIndex": keys.index("11111111111111111111111111111111"),
        "accounts": [],
        "data": "",
        "stackHeight": 1,
    }
    unrelated = dict(message["instructions"][group["index"]], stackHeight=2)
    if orphan_events:
        group["instructions"].insert(0, unrelated)
        _set_trace_logs(tx)
    else:
        for ix in group["instructions"]:
            ix["stackHeight"] += 1
        migrate["stackHeight"] = 2
        group["instructions"][:0] = [unrelated, migrate]
        _set_trace_logs(tx, {id(migrate): ["Program log: Instruction: MigrateV2"]})
        assert len(decode_transaction(tx).pools) == 1
        logs = tx["meta"]["logMessages"]
        logs[logs.index(f"Program {PUMP} invoke [2]") + 1 :] = ["Log truncated"]
        group["instructions"][:] = [unrelated]
    prepared = decoder.prepare_transaction(tx)
    assert not prepared.openings
    assert prepared.evidence_gaps == 1


def test_r3_h3_equal_trace_counts_do_not_hide_wrong_completion_pool() -> None:
    tx = _read_fixture("v2")
    other = _read_fixture("mayhem")
    prefix = MIGRATION_EVENT_PREFIX[8:]

    def is_completion(log: str) -> bool:
        return log.startswith("Program data: ") and base64.b64decode(log.removeprefix("Program data: ")).startswith(
            prefix
        )

    other_log = next(log for log in other["meta"]["logMessages"] if is_completion(log))
    logs = tx["meta"]["logMessages"]
    logs[:] = [other_log if is_completion(log) else log for log in logs]
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures >= 1


def test_r3_h3_preceding_nested_noop_cannot_suppress_creation() -> None:
    tx = _read_fixture("v2")
    group = tx["meta"]["innerInstructions"][0]
    message = tx["transaction"]["message"]
    migrate = message["instructions"][0]
    message["instructions"][0] = {"programIdIndex": 18, "accounts": [], "data": "", "stackHeight": 1}
    preceding_pump = dict(migrate, stackHeight=2, data=_encode58(bytes(8)))
    migrate["stackHeight"] = 2
    for ix in group["instructions"]:
        ix["stackHeight"] += 1
    group["instructions"][:0] = [preceding_pump, migrate]
    _set_trace_logs(
        tx,
        {
            id(preceding_pump): ["Program log: Bonding curve already migrated"],
            id(migrate): ["Program log: Instruction: MigrateV2"],
        },
    )
    result = decode_transaction(tx)
    assert len(result.pools) == 1
    assert result.decode_failures == 1  # The unrelated Pump frame lacks a matching migrate discriminator.


def test_r3_h4_retained_vault_debit_requires_decoded_boost() -> None:
    tx = _read_fixture("v2")
    group = tx["meta"]["innerInstructions"][0]
    create, _ = _creation_instructions(tx)
    vault_index = create["accounts"][10]
    keys = decoder._account_keys(tx)
    transfer = next(
        ix
        for ix in group["instructions"]
        if keys[ix["programIdIndex"]] == "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
        and ix["accounts"][:1] == [vault_index]
        and _decode58(ix["data"])[:1] == bytes((12,))
    )
    boost_start = next(i for i, ix in enumerate(group["instructions"]) if _decode58(ix["data"]).startswith(INIT_BOOST))
    retained = _without_boost(group["instructions"])
    retained.insert(boost_start, dict(transfer, stackHeight=2))
    group["instructions"] = retained
    _set_final_quote_balance(tx, create)  # Reconciliation would pass if the unexplained debit were ignored.
    _set_trace_logs(tx)
    result = decoder.prepare_transaction(tx)
    assert not result.openings
    assert result.evidence_gaps == 1


def test_r3_m1_cutoff_reconciles_later_swap_with_truncated_logs() -> None:
    tx = _read_fixture("cutoff")
    assert "Log truncated" in tx["meta"]["logMessages"]
    result = decode_transaction(tx)
    assert not result.decode_failures
    assert [(row.slot, row.mode, row.q0_lamports) for row in result.pools] == [(379_632_032, "mayhem", 84_990_359_059)]


def test_r3_m1_cutoff_missing_later_swap_cpis_is_never_reusable() -> None:
    tx = _read_fixture("cutoff")
    assert "Log truncated" in tx["meta"]["logMessages"]
    later_swap_index = 5
    tx["meta"]["innerInstructions"] = [
        group for group in tx["meta"]["innerInstructions"] if group["index"] != later_swap_index
    ]
    result = decoder.prepare_transaction(tx)
    assert not result.openings
    assert result.evidence_gaps == 1


def test_dec1_runtime_truncation_preserves_verified_creation() -> None:
    tx = json.loads((FIXTURES / "pump_migration_dec1.json").read_bytes())
    assert "Log truncated" in tx["meta"]["logMessages"]
    result = decode_transaction(tx)
    assert result.decode_failures == 0
    (row,) = result.pools
    # create_pool and both authenticated CPI events agree on the opening
    # deposit. The boost debits and offsets the same 17,584,505,288 lamports.
    assert (row.pool_address, row.q0_lamports, row.b0_raw, row.mode) == (
        "BDBy7jTZzyyJNXBLUddv1aqn3nCYXZRzc2NjekhxVP6D",
        93_022_037_033,
        189_035_908_584_084,
        "standard",
    )


@pytest.mark.parametrize("logs", [None, ["Log truncated"]])
def test_unavailable_log_prefix_allows_creation_but_cannot_prove_noop(logs: list[str] | None) -> None:
    migration = _read_fixture("v2")
    migration["meta"]["logMessages"] = logs
    result = decode_transaction(migration)
    assert len(result.pools) == 1
    assert not result.decode_failures

    noop = _read_fixture("no_op")
    noop["meta"]["logMessages"] = logs
    result = decode_transaction(noop)
    assert not result.pools
    assert result.decode_failures == 1


@pytest.mark.parametrize("prefix_entry", [f"Program {PUMP_SWAP} invoke [2]", f"Program {PUMP} success"])
def test_log_truncation_does_not_allow_a_mismatched_prefix(prefix_entry: str) -> None:
    tx = _read_fixture("v2")
    tx["meta"]["logMessages"] = [f"Program {PUMP} invoke [1]", prefix_entry, "Log truncated"]
    result = decode_transaction(tx)
    assert not result.pools
    assert result.decode_failures == 1
