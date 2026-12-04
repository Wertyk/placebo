"""Decode Pump migration instructions and authenticated Anchor event CPIs."""

import base64
import re
import struct
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import NotRequired, TypedDict, cast

from solders.pubkey import Pubkey

from placebo.application.ports import BuyAmounts, BuyRequest
from placebo.application.ports_onchain import TransactionMigrations
from placebo.domain.market.models import PoolRef
from placebo.domain.universe.migration import WSOL_DECIMALS, WSOL_MINT, Migration, MigrationInstruction, MigrationMode

PUMP = Pubkey.from_string("6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P")
PUMP_SWAP = Pubkey.from_string("pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA")
WSOL = Pubkey.from_string(WSOL_MINT)
GLOBAL, _ = Pubkey.find_program_address([b"global"], PUMP)
_GLOBAL_DISCRIMINATOR = bytes.fromhex("a7e8e8b1c86c727f")

_PUMP = str(PUMP)
_PUMP_SWAP = str(PUMP_SWAP)
_CREATE_POOL = bytes.fromhex("e992d18ecf6840bc")
_INIT_BOOST = bytes.fromhex("8ce9215e845ac28f")
_EVENT_TAG = bytes.fromhex("e445a52e51cb9a1d")
_CREATE_EVENT = bytes.fromhex("b1310cd2a076a774")
_MIGRATION_EVENT = bytes.fromhex("bde95db95c94ea94")
_BOOST_EVENT = bytes.fromhex("ae7c4af90451f611")
_EVENT_LOG_PREFIX_CHARS = 12  # base64 prefix sufficient to identify the 8-byte discriminator
_EVENT_AUTHORITIES = {
    str(program): str(Pubkey.find_program_address([b"__event_authority"], program)[0]) for program in (PUMP, PUMP_SWAP)
}
_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58 = {character: digit for digit, character in enumerate(_BASE58_ALPHABET)}
_FIRST_CPI_DEPTH = 2
_TOKEN_PROGRAMS = {
    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
    "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",
}
_TRANSFER_DESTINATION = {3: 1, 12: 2}  # SPL Transfer, TransferChecked
_CHECKED_TRANSFER = 12
_UNSUPPORTED_VAULT_MOVEMENTS = {7, 8, 9, 14, 15, 17}  # Mint, burn, close, checked variants, SyncNative
_ALREADY_MIGRATED = "Program log: Bonding curve already migrated"
_MIGRATE_LOGS = {"migrate": "Program log: Instruction: Migrate", "migrate_v2": "Program log: Instruction: MigrateV2"}
_CREATE_LOG = "Program log: Instruction: CreatePool"
_BOOST_LOG = "Program log: Instruction: InitBoost"
_MAX_BASE_DECIMALS = 18

# Positions for pool, creator, mint pair, LP mint, funding accounts and pool vaults.
_CREATE_ACCOUNTS = (0, 2, 3, 4, 5, 6, 7, 9, 10)
_MIGRATE_ACCOUNTS = (9, 10, 2, 14, 15, 11, 12, 17, 18)
_MIGRATE_V2_ACCOUNTS = (10, 11, 2, 3, 15, 12, 13, 17, 18)
_MIGRATIONS: dict[bytes, tuple[MigrationInstruction, tuple[int, ...], int]] = {
    bytes.fromhex("9beae792ec9ea21e"): ("migrate", _MIGRATE_ACCOUNTS, 3),
    bytes.fromhex("bbcb121fceedfe29"): ("migrate_v2", _MIGRATE_V2_ACCOUNTS, 4),
}

# Offsets in CreatePoolEvent after the CPI tag and event discriminator.
_CREATE_EVENT_POOL_OFFSET = 165
_CREATE_EVENT_MODE_OFFSET = 325
# create_pool args preceding is_mayhem_mode are index, two amounts and coin_creator.
_CREATE_MODE_OFFSET = 8 + 2 + 8 + 8 + 32
# First observed canonical Mayhem-capable creation, documented in onchain-constants.md.
_MAYHEM_CUTOFF_SLOT = 379_632_032
_LEGACY_CREATE_LAYOUTS = {(26, 293), (58, 325)}
_MAYHEM_CREATE_LAYOUTS = {(59, 326), (60, 326), (70, 336)}
_INVOKE_LOG = re.compile(r"Program (\w+) invoke \[(\d+)\]")
_RETURN_LOG = re.compile(r"Program (\w+) (?:success|failed:.*)")

_DECODE_ERRORS = (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError, OverflowError, struct.error)


class CompiledInstruction(TypedDict):
    programIdIndex: int
    accounts: list[int]
    data: str
    stackHeight: NotRequired[int | None]


class _Message(TypedDict):
    accountKeys: list[str]
    instructions: list[CompiledInstruction]


class _Transaction(TypedDict):
    signatures: list[str]
    message: _Message


class _LoadedAddresses(TypedDict):
    writable: list[str]
    readonly: list[str]


class _InnerGroup(TypedDict):
    index: int
    instructions: list[CompiledInstruction]


class _Meta(TypedDict):
    err: object
    loadedAddresses: NotRequired[_LoadedAddresses | None]
    innerInstructions: list[_InnerGroup] | None
    logMessages: NotRequired[list[str] | None]
    preTokenBalances: NotRequired[list[_TokenBalance] | None]
    postTokenBalances: NotRequired[list[_TokenBalance] | None]


class _TokenAmount(TypedDict):
    decimals: int
    amount: NotRequired[str]


class _TokenBalance(TypedDict):
    accountIndex: int
    mint: str
    uiTokenAmount: _TokenAmount


class _Result(TypedDict):
    slot: int
    blockTime: NotRequired[int | None]
    meta: _Meta
    transaction: _Transaction


@dataclass(slots=True)
class _Invocation:
    program: str
    accounts: tuple[str, ...]
    data: bytes
    children: list[_Invocation] = field(default_factory=list)
    damaged: bool = False
    logs: list[str] = field(default_factory=list)
    start: int = 0
    stop: int = 0

    @property
    def discriminator(self) -> bytes:
        return self.data[:8]

    def walk(self) -> Iterator[_Invocation]:
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(frozen=True, slots=True)
class _MigrationContext:
    slot: int
    instructions: tuple[_Invocation, ...]
    vault_decimals: dict[str, set[tuple[str, int]]]
    post_amounts: dict[str, int]
    conflicted_accounts: set[str]


@dataclass(frozen=True, slots=True)
class _Opening:
    pool: str
    base: str
    q0: int
    b0: int
    base_decimals: int
    mode: MigrationMode
    instruction: MigrationInstruction
    authority: str


@dataclass(slots=True)
class PreparedTransaction:
    """Finalized body status and validated migration evidence before applying slot time."""

    block_time: datetime | None = None
    signature: str = ""
    slot: int = 0
    failed: bool | None = None
    openings: tuple[_Opening, ...] = ()
    non_wsol_pools: int = 0
    evidence_gaps: int = 0

    def decode(self, block_time: datetime | None) -> TransactionMigrations:
        pools = ()
        if block_time is not None:
            pools = tuple(
                Migration(
                    opening.pool,
                    opening.base,
                    WSOL_MINT,
                    self.signature,
                    self.slot,
                    block_time,
                    opening.q0,
                    opening.b0,
                    opening.base_decimals,
                    WSOL_DECIMALS,
                    opening.mode,
                    opening.instruction,
                    opening.authority,
                )
                for opening in self.openings
            )
        return TransactionMigrations(block_time, pools, self.non_wsol_pools if block_time else 0, self.evidence_gaps)


def read_withdraw_authority(owner: str, data: bytes) -> str:
    """Read the withdrawal authority at byte 113 of the Pump Global account."""
    if owner != _PUMP or not data.startswith(_GLOBAL_DISCRIMINATOR):
        raise ValueError("invalid Pump Global owner or discriminator")
    return _pubkey(data, 113)


def _pool_authority(base: Pubkey) -> Pubkey:
    return Pubkey.find_program_address([b"pool-authority", bytes(base)], PUMP)[0]


def is_canonical_pool(pool: Pubkey, index: int, creator: Pubkey, base: Pubkey, quote: Pubkey) -> bool:
    if index != 0:
        return False
    expected_creator = _pool_authority(base)
    expected_pool, _ = Pubkey.find_program_address(
        [b"pool", index.to_bytes(2, "little"), bytes(creator), bytes(base), bytes(quote)], PUMP_SWAP
    )
    return creator == expected_creator and pool == expected_pool


def is_canonical_pumpswap_ref(ref: PoolRef) -> bool:
    """Check that the listed address is the index-zero Pump-authority WSOL PDA."""
    base_mint, quote_mint = ref.base_token_address, ref.quote_token_address
    if base_mint == WSOL_MINT:
        base_mint, quote_mint = quote_mint, base_mint
    if quote_mint != WSOL_MINT or base_mint == WSOL_MINT:
        return False
    try:
        pool = Pubkey.from_string(ref.address)
        base = Pubkey.from_string(base_mint)
    except ValueError:
        return False
    return is_canonical_pool(pool, 0, _pool_authority(base), base, WSOL)


def decode_transaction(
    value: object,
    fallback_time: datetime | None = None,
    *,
    expected_signature: str | None = None,
    expected_slot: int | None = None,
) -> TransactionMigrations:
    """Decode each canonical creation independently and count incomplete evidence."""
    prepared = prepare_transaction(value, expected_signature=expected_signature, expected_slot=expected_slot)
    return prepared.decode(prepared.block_time or fallback_time)


def prepare_transaction(
    value: object, *, expected_signature: str | None = None, expected_slot: int | None = None
) -> PreparedTransaction:
    """Validate identity and required metadata before a body can be cached."""
    result = cast("_Result", value)
    block_time = None
    failed = None
    try:
        slot, signature = result["slot"], result["transaction"]["signatures"][0]
        if (
            type(slot) is not int
            or slot < 0
            or not isinstance(signature, str)
            or not signature
            or (expected_slot is not None and slot != expected_slot)
            or (expected_signature is not None and signature != expected_signature)
        ):
            raise ValueError("transaction identity does not match signature page")
        if (unix_time := result.get("blockTime")) is not None:
            if type(unix_time) is not int:
                raise ValueError("block time must be an integer")
            block_time = datetime.fromtimestamp(unix_time, UTC)
        meta = result["meta"]
        failed = meta["err"] is not None
        keys = _account_keys(result)
        roots = _invocations(result, keys)
        trace = _ordered_trace(roots)
        logs = meta.get("logMessages")
        if logs is not None and (not isinstance(logs, list) or not _bind_logs(trace, logs)):
            evidence_gaps = _incomplete_gaps(trace, logs if isinstance(logs, list) else [])
            return PreparedTransaction(block_time, failed=failed, evidence_gaps=evidence_gaps)
        if failed:
            return PreparedTransaction(block_time, failed=True)
        vault_decimals, post_amounts, conflicts = _vault_balances(meta, keys)
        context = _MigrationContext(slot, tuple(node for node, _ in trace), vault_decimals, post_amounts, conflicts)
    except _DECODE_ERRORS:
        return PreparedTransaction(block_time, failed=failed, evidence_gaps=1)

    prepared = PreparedTransaction(block_time, signature, slot, False)
    _decode_migrations(prepared, roots, context)
    return prepared


def _decode_migrations(
    prepared: PreparedTransaction, roots: tuple[_Invocation, ...], context: _MigrationContext
) -> None:
    openings = []
    unresolved_pools: set[str] = set()
    for migrate in (ix for ix in context.instructions if _is_migration(ix)):
        try:
            opening, non_wsol = _decode_migration(migrate, context)
        except _DECODE_ERRORS:
            prepared.evidence_gaps += 1
            if (pool := _migration_pool(migrate)) is not None:
                unresolved_pools.add(pool)
            continue
        prepared.non_wsol_pools += non_wsol
        if opening is not None:
            openings.append(opening)
    for root in roots:
        orphaned = set(_orphan_evidence(root))
        prepared.evidence_gaps += len(orphaned - unresolved_pools)
    prepared.openings = tuple(openings)


def _orphan_evidence(invocation: _Invocation, *, in_migration: bool = False) -> Iterator[str | int]:
    if _is_migration(invocation):
        in_migration = True
    elif _is_migration_log(invocation) or (
        not in_migration and (invocation.damaged or _is_creation_evidence(invocation) or _is_completion(invocation))
    ):
        yield _evidence_pool(invocation) or invocation.start
    for child in invocation.children:
        yield from _orphan_evidence(child, in_migration=in_migration)


def _migration_pool(invocation: _Invocation) -> str | None:
    positions = _MIGRATIONS[invocation.discriminator][1]
    pool_index = positions[0]
    return invocation.accounts[pool_index] if pool_index < len(invocation.accounts) else None


def _incomplete_gaps(trace: tuple[tuple[_Invocation, int], ...], logs: list[str]) -> int:
    migrations = tuple(ix for ix, _ in trace if _is_migration(ix))
    pools = {pool for ix, _ in trace if (pool := _evidence_pool(ix)) is not None}
    logged_migrations = 0
    for line in logs:
        if line in _MIGRATE_LOGS.values():
            logged_migrations += 1
        if (event := _event_log(line)) is not None and (pool := _logged_pool(event)) is not None:
            pools.add(pool)
    return max(1, len(migrations), logged_migrations, len(pools))


def _evidence_pool(invocation: _Invocation) -> str | None:
    if _is_migration(invocation):
        return _migration_pool(invocation)
    if invocation.program == _PUMP_SWAP and invocation.discriminator == _CREATE_POOL:
        return invocation.accounts[0] if invocation.accounts else None
    if invocation.program in (_PUMP, _PUMP_SWAP):
        if (
            invocation.data.startswith(_EVENT_TAG)
            and (pool := _logged_pool(invocation.data[len(_EVENT_TAG) :])) is not None
        ):
            return pool
        for line in invocation.logs:
            if (data := _event_log(line)) is not None and (pool := _logged_pool(data)) is not None:
                return pool
    return None


def _logged_pool(event: bytes) -> str | None:
    for discriminator, offset in ((_CREATE_EVENT, _CREATE_EVENT_POOL_OFFSET), (_MIGRATION_EVENT, 128)):
        start = len(discriminator) + offset
        if event.startswith(discriminator) and len(event) >= start + Pubkey.LENGTH:
            return _pubkey(event, start)
    return None


def _swap_creations(invocation: _Invocation) -> Iterator[_Invocation]:
    for child in _migration_descendants(invocation):
        if child.program == _PUMP_SWAP and child.discriminator == _CREATE_POOL:
            yield child


def _migration_descendants(invocation: _Invocation) -> Iterator[_Invocation]:
    for child in invocation.children:
        if _is_migration(child):
            continue
        yield child
        yield from _migration_descendants(child)


def _is_migration(invocation: _Invocation) -> bool:
    return invocation.program == _PUMP and invocation.discriminator in _MIGRATIONS


def _is_migration_log(invocation: _Invocation) -> bool:
    return invocation.program == _PUMP and any(
        line == _ALREADY_MIGRATED or line in _MIGRATE_LOGS.values() for line in invocation.logs
    )


def _logged_events(invocation: _Invocation, discriminator: bytes) -> Iterator[bytes]:
    for line in invocation.logs:
        if (event := _event_log(line)) is not None and event.startswith(discriminator):
            yield event[len(discriminator) :]


def _event_cpi(invocation: _Invocation, program: str, discriminator: bytes) -> bool:
    return (
        invocation.program == program
        and invocation.accounts[:1] == (_EVENT_AUTHORITIES[program],)
        and invocation.data.startswith(_EVENT_TAG + discriminator)
    )


def _is_creation_evidence(invocation: _Invocation) -> bool:
    return invocation.program == _PUMP_SWAP and (
        invocation.discriminator == _CREATE_POOL
        or _CREATE_LOG in invocation.logs
        or _event_cpi(invocation, _PUMP_SWAP, _CREATE_EVENT)
        or next(_logged_events(invocation, _CREATE_EVENT), None) is not None
    )


def _is_completion(invocation: _Invocation) -> bool:
    return invocation.program == _PUMP and (
        _event_cpi(invocation, _PUMP, _MIGRATION_EVENT)
        or next(_logged_events(invocation, _MIGRATION_EVENT), None) is not None
    )


def _event_log(line: str) -> bytes | None:
    prefix = "Program data: "
    if not line.startswith(prefix):
        return None
    encoded = line.removeprefix(prefix)
    try:
        return base64.b64decode(encoded, validate=True)
    except ValueError:
        # A truncated payload can still identify a program event that must be reconciled.
        try:
            return base64.b64decode(encoded[:_EVENT_LOG_PREFIX_CHARS], validate=True)
        except ValueError:
            return None


def _decode_migration(migrate: _Invocation, context: _MigrationContext) -> tuple[_Opening | None, bool]:
    descendants = tuple(_migration_descendants(migrate))
    if any(ix.damaged for ix in descendants):
        raise ValueError("migration contains an unreadable instruction")
    instruction, positions, curve_position = _MIGRATIONS[migrate.discriminator]
    if any(line in _MIGRATE_LOGS.values() and line != _MIGRATE_LOGS[instruction] for line in migrate.logs):
        raise ValueError("migration instruction and invocation log disagree")

    creations = tuple(_swap_creations(migrate))
    if _ALREADY_MIGRATED in migrate.logs:
        if (
            creations
            or _is_completion(migrate)
            or any(_is_creation_evidence(ix) or _is_completion(ix) or _is_boost(ix) for ix in descendants)
        ):
            raise ValueError("creation contradicts already-migrated log")
        return None, False
    (create,) = creations
    index, base_in, quote_in = struct.unpack_from("<HQQ", create.data, 8)
    accounts = tuple(create.accounts[i] for i in _CREATE_ACCOUNTS)
    pool, creator, base, quote = map(Pubkey.from_string, accounts[:4])
    if tuple(migrate.accounts[i] for i in positions) != accounts:
        raise ValueError("migrate and create_pool accounts differ")
    _check_evidence_scopes(migrate, create, descendants)
    inputs = (base_in, quote_in)
    mode, base_decimals, quote_decimals, b0, q0 = _creation_event(create, index, inputs, context.slot)
    curve = migrate.accounts[curve_position]
    # The completion event reports gross deposits, which can differ from the credited reserves.
    _check_migration_event(migrate, str(pool), str(base), curve, inputs)
    if not is_canonical_pool(pool, index, creator, base, quote):
        return None, False
    if quote != WSOL:
        return None, True

    if (b0, q0) != inputs:
        raise ValueError("CreatePoolEvent reserves differ from WSOL pool inputs")
    if context.conflicted_accounts.intersection(accounts[-2:]):
        raise ValueError("conflicting token balance evidence for migration vault")
    _check_vault_decimals(context.vault_decimals, accounts, (base_decimals, quote_decimals))
    quote_vault = accounts[-1]
    q0 = _effective_quote(migrate, create, (str(pool), str(base), curve, quote_vault), q0, context)
    if base == quote or not 0 <= base_decimals <= _MAX_BASE_DECIMALS or min(b0, q0) <= 0:
        raise ValueError("invalid opening reserves or base mint")
    return _Opening(
        str(pool), str(base), q0, b0, base_decimals, mode, instruction, str(Pubkey.from_string(migrate.accounts[1]))
    ), False


def _check_evidence_scopes(migrate: _Invocation, create: _Invocation, descendants: tuple[_Invocation, ...]) -> None:
    for node in descendants:
        if (
            _is_creation_evidence(node)
            and node is not create
            and not (_event_cpi(node, _PUMP_SWAP, _CREATE_EVENT) and any(node is child for child in create.children))
        ):
            raise ValueError("creation evidence is outside its create_pool invocation")
        if _is_completion(node) and not (
            _event_cpi(node, _PUMP, _MIGRATION_EVENT) and any(node is child for child in migrate.children)
        ):
            raise ValueError("completion evidence is outside its migrate invocation")


def _creation_event(
    create: _Invocation, index: int, inputs: tuple[int, int], slot: int
) -> tuple[MigrationMode, int, int, int, int]:
    event = _validated_event(create, _CREATE_EVENT)
    pool_id = _pubkey(event, _CREATE_EVENT_POOL_OFFSET)
    event_accounts = (pool_id, *(_pubkey(event, offset) for offset in (10, 42, 74, 197, 229, 261)))
    if event_accounts != tuple(create.accounts[i] for i in _CREATE_ACCOUNTS[:7]):
        raise ValueError("CreatePoolEvent accounts differ from create_pool")
    if struct.unpack_from("<H", event, 8)[0] != index:
        raise ValueError("CreatePoolEvent index differs from create_pool")
    decimals_base, decimals_quote, event_base_in, event_quote_in, b0, q0 = struct.unpack_from("<BBQQQQ", event, 106)
    if (event_base_in, event_quote_in) != inputs:
        raise ValueError("CreatePoolEvent inputs differ from create_pool")
    return _mode(create.data, event, slot), decimals_base, decimals_quote, b0, q0


def _mode(instruction: bytes, event: bytes, slot: int) -> MigrationMode:
    layout = (len(instruction), len(event))
    if layout in _LEGACY_CREATE_LAYOUTS and slot < _MAYHEM_CUTOFF_SLOT:
        return "standard"
    if layout not in _MAYHEM_CREATE_LAYOUTS:
        raise ValueError("unknown or ambiguous create_pool layout at this slot")
    flag = instruction[_CREATE_MODE_OFFSET]
    if flag not in (0, 1) or event[_CREATE_EVENT_MODE_OFFSET] != flag:
        raise ValueError("create_pool and CreatePoolEvent Mayhem flags disagree or are invalid")
    return "mayhem" if flag else "standard"


def _check_migration_event(migrate: _Invocation, pool: str, base: str, curve: str, deposits: tuple[int, int]) -> None:
    event = _validated_event(migrate, _MIGRATION_EVENT)
    if (_pubkey(event, 128), _pubkey(event, 32), _pubkey(event, 88)) != (pool, base, curve) or struct.unpack_from(
        "<QQ", event, 64
    ) != deposits:
        raise ValueError("CompletePumpAmmMigrationEvent disagrees with creation")


def _validated_event(invocation: _Invocation, discriminator: bytes) -> bytes:
    (event,) = _events(invocation, discriminator)
    if any(logged != event for logged in _logged_events(invocation, discriminator)):
        raise ValueError("event CPI and invocation-scoped event log disagree")
    return event


def _is_boost(invocation: _Invocation) -> bool:
    return invocation.program == _PUMP_SWAP and (
        invocation.discriminator == _INIT_BOOST
        or _BOOST_LOG in invocation.logs
        or _event_cpi(invocation, _PUMP_SWAP, _BOOST_EVENT)
        or next(_logged_events(invocation, _BOOST_EVENT), None) is not None
    )


def _effective_quote(
    migrate: _Invocation,
    create: _Invocation,
    identity: tuple[str, str, str, str],
    deposit: int,
    context: _MigrationContext,
) -> int:
    pool, base, curve, vault = identity
    traces = tuple(child for child in _migration_descendants(migrate) if _is_boost(child))
    opening_moves = [
        (node, delta)
        for node in context.instructions[create.stop : migrate.stop]
        if (delta := _vault_delta(node, vault))
    ]
    virtual = 0
    real = deposit
    if traces:
        (boost,) = (child for child in traces if child.discriminator == _INIT_BOOST)
        if boost.accounts[0] != pool or boost.start < create.stop:
            raise ValueError("init_boost pool or timing differs from creation")
        if any(
            node is not boost
            and not (_event_cpi(node, _PUMP_SWAP, _BOOST_EVENT) and any(node is child for child in boost.children))
            for node in traces
        ):
            raise ValueError("boost evidence is outside its init_boost invocation")
        event = _validated_event(boost, _BOOST_EVENT)
        virtual = int.from_bytes(event[104:120], "little", signed=True)
        (real,) = struct.unpack_from("<Q", event, 120)
        if (_pubkey(event, 8), _pubkey(event, 40), _pubkey(event, 72)) != (base, curve, pool):
            raise ValueError("InitBoostEvent disagrees with creation")
        if deposit + sum(delta for _, delta in opening_moves) != real:
            raise ValueError("init_boost transfers do not reconcile the real quote balance")
        opening_moves = [(node, delta) for node, delta in opening_moves if not boost.start < node.start < boost.stop]
    if opening_moves:
        raise ValueError("unexplained quote-vault movement during migration")

    later_delta = sum(_vault_delta(node, vault) for node in context.instructions[migrate.stop :])
    post_quote = context.post_amounts.get(vault)
    if post_quote is None:
        raise ValueError("final quote vault balance is missing")
    if real + later_delta != post_quote:
        raise ValueError("quote vault balance does not reconcile with later transfers")
    return real + virtual


def _vault_delta(node: _Invocation, vault: str) -> int:
    if node.program not in _TOKEN_PROGRAMS:
        return 0
    if node.damaged and (not node.accounts or vault in node.accounts):
        raise ValueError("unreadable token instruction could affect quote vault")
    if vault not in node.accounts:
        return 0
    tag = node.data[0]
    if tag in _UNSUPPORTED_VAULT_MOVEMENTS:
        raise ValueError("unsupported token balance mutation for quote vault")
    if (destination := _TRANSFER_DESTINATION.get(tag)) is None:
        return 0
    checked = tag == _CHECKED_TRANSFER
    if len(node.data) != 1 + struct.calcsize("<Q") + checked:
        raise ValueError("invalid token transfer data")
    if checked and (node.accounts[1] != WSOL_MINT or node.data[-1] != WSOL_DECIMALS):
        raise ValueError("quote vault transfer disagrees with WSOL mint or decimals")
    (amount,) = struct.unpack_from("<Q", node.data, 1)
    return amount * (int(node.accounts[destination] == vault) - int(node.accounts[0] == vault))


def _events(invocation: _Invocation, discriminator: bytes) -> Iterator[bytes]:
    authority = _EVENT_AUTHORITIES[invocation.program]
    prefix = _EVENT_TAG + discriminator
    for child in invocation.children:
        if child.program == invocation.program and child.accounts[:1] == (authority,) and child.data.startswith(prefix):
            yield child.data[len(prefix) :]


def _pubkey(data: bytes, offset: int) -> str:
    raw = data[offset : offset + Pubkey.LENGTH]
    if len(raw) != Pubkey.LENGTH:
        raise ValueError("public key field must contain exactly 32 bytes")
    return str(Pubkey.from_bytes(raw))


def _account_keys(result: _Result) -> list[str]:
    static = result["transaction"]["message"]["accountKeys"]
    if not isinstance(static, list) or not static:
        raise ValueError("transaction account keys are unavailable")
    keys = list(static)
    if (loaded := result["meta"].get("loadedAddresses")) is not None:
        keys.extend(loaded["writable"])
        keys.extend(loaded["readonly"])
    return keys


def _vault_balances(meta: _Meta, keys: list[str]) -> tuple[dict[str, set[tuple[str, int]]], dict[str, int], set[str]]:
    balances: dict[str, set[tuple[str, int]]] = {}
    post_amounts: dict[str, int] = {}
    conflicts: set[str] = set()
    for rows, amounts in ((meta.get("preTokenBalances"), {}), (meta.get("postTokenBalances"), post_amounts)):
        for balance in rows or []:
            vault = _account(keys, balance["accountIndex"])
            try:
                token_amount = balance["uiTokenAmount"]
                mint, decimals = balance["mint"], token_amount["decimals"]
                if not isinstance(mint, str) or type(decimals) is not int:
                    raise ValueError("invalid token balance mint or decimals")
                identities = balances.setdefault(vault, set())
                identities.add((mint, decimals))
                if len(identities) > 1:
                    conflicts.add(vault)
                if "amount" in token_amount:
                    raw_amount = token_amount["amount"]
                    if not isinstance(raw_amount, str) or not raw_amount.isascii() or not raw_amount.isdecimal():
                        raise ValueError("token balance amount must be an unsigned integer string")
                    amount = int(raw_amount)
                    if amounts.setdefault(vault, amount) != amount:
                        conflicts.add(vault)
            except KeyError, TypeError, ValueError:
                conflicts.add(vault)
    return balances, post_amounts, conflicts


def _check_vault_decimals(
    balances: dict[str, set[tuple[str, int]]], accounts: tuple[str, ...], decimals: tuple[int, int]
) -> None:
    if decimals[1] != WSOL_DECIMALS:
        raise ValueError("WSOL creation must use nine quote decimals")
    for vault, mint, precision in zip(accounts[-2:], accounts[2:4], decimals, strict=True):
        if balances.get(vault) != {(mint, precision)}:
            raise ValueError("CreatePoolEvent decimals or mint differ from vault balance metadata")


def _invocations(result: _Result, keys: list[str]) -> tuple[_Invocation, ...]:
    meta = result["meta"]
    instructions = result["transaction"]["message"]["instructions"]
    groups = meta["innerInstructions"]
    if not isinstance(instructions, list) or not isinstance(groups, list):
        raise ValueError("instruction or CPI metadata is missing")
    if isinstance(meta["err"], dict) and (error := meta["err"].get("InstructionError")) is not None:
        (index, _) = error
        if type(index) is not int or not 0 <= index < len(instructions):
            raise ValueError("invalid failed instruction index")
        instructions = instructions[: index + 1]
    inners = {group["index"]: group["instructions"] for group in groups}
    if len(inners) != len(groups) or any(
        type(index) is not int or not 0 <= index < len(instructions) for index in inners
    ):
        raise ValueError("invalid inner-instruction group index")
    return tuple(_invocation_tree(ix, inners.get(i, []), keys) for i, ix in enumerate(instructions))


def _invocation_tree(
    instruction: CompiledInstruction, group: list[CompiledInstruction], keys: list[str]
) -> _Invocation:
    if instruction.get("stackHeight") not in (None, 1):
        raise ValueError("invalid outer instruction stack height")
    outer = _read_instruction(instruction, keys)
    stack = [outer]
    for inner in group:
        depth = inner.get("stackHeight")
        if type(depth) is not int or not _FIRST_CPI_DEPTH <= depth <= len(stack) + 1:
            raise ValueError("inner instruction stack height is missing or invalid")
        child = _read_instruction(inner, keys)
        stack[depth - 2].children.append(child)
        stack[depth - 1 :] = [child]
    return outer


def _ordered_trace(roots: tuple[_Invocation, ...]) -> tuple[tuple[_Invocation, int], ...]:
    trace: list[tuple[_Invocation, int]] = []

    def visit(node: _Invocation, depth: int) -> None:
        node.start = len(trace)
        trace.append((node, depth))
        for child in node.children:
            visit(child, depth + 1)
        node.stop = len(trace)

    for root in roots:
        visit(root, 1)
    return tuple(trace)


def _bind_logs(trace: tuple[tuple[_Invocation, int], ...], logs: list[str]) -> bool:
    stack: list[_Invocation] = []
    expected = iter(trace)
    consumed = 0
    for line in logs:
        if line == "Log truncated":
            # The runtime can retain short lines after the marker. Only the
            # prefix before the first dropped line has reliable scope.
            return True
        if (match := _INVOKE_LOG.fullmatch(line)) is not None:
            if (frame := next(expected, None)) is None:
                return False
            node, depth = frame
            if (node.program, depth) != (match[1], int(match[2])) or depth != len(stack) + 1:
                return False
            stack.append(node)
            consumed += 1
        elif (match := _RETURN_LOG.fullmatch(line)) is not None:
            if not stack or stack[-1].program != match[1] or stack[-1].stop != consumed:
                return False
            stack.pop()
        elif stack:
            stack[-1].logs.append(line)
    return not stack and next(expected, None) is None


def _read_instruction(instruction: CompiledInstruction, keys: list[str]) -> _Invocation:
    program = _account(keys, instruction["programIdIndex"])
    accounts: tuple[str, ...] = ()
    try:
        accounts = tuple(_account(keys, index) for index in instruction["accounts"])
        encoded = instruction["data"]
        number = 0
        for digit in encoded:
            number = number * 58 + _BASE58[digit]
        leading_zeroes = len(encoded) - len(encoded.lstrip("1"))
        data = bytes(leading_zeroes) + number.to_bytes((number.bit_length() + 7) // 8, "big")
    except _DECODE_ERRORS:
        return _Invocation(program, accounts, b"", damaged=True)
    return _Invocation(program, accounts, data)


def _account(keys: list[str], index: int) -> str:
    if type(index) is not int or index < 0:
        raise ValueError("invalid instruction account index")
    return keys[index]


# PumpSwap IDL instruction and BuyEvent discriminators. The swap accounts share positions 0 through 8.
_BUY = bytes.fromhex("66063d1201daebea")
_BUY_EXACT_QUOTE = bytes.fromhex("c62e1552b4d9e870")
_BUY_V2 = bytes.fromhex("b817ee6167c5d33d")
_BUY_EXACT_QUOTE_V2 = bytes.fromhex("c2ab1c46684d5b2f")
_BUY_V2_FORMS = {_BUY_V2, _BUY_EXACT_QUOTE_V2}
_BUY_EXACT_QUOTE_FORMS = {_BUY_EXACT_QUOTE, _BUY_EXACT_QUOTE_V2}
_BUY_FORMS = {_BUY, _BUY_EXACT_QUOTE, *_BUY_V2_FORMS}
_BUY_EVENT = bytes.fromhex("67f4521f2cf57777")
_BUY_EVENT_KEYS = struct.calcsize("<q13Q")
_CREATOR_FEE_OFFSET = _BUY_EVENT_KEYS + 7 * Pubkey.LENGTH
_BUY_IX_NAME_OFFSET = _CREATOR_FEE_OFFSET + 16 + struct.calcsize("<?3QqQ")
# PumpSwap v2 has emitted an event timestamp one second before the finalized RPC blockTime.
_BUY_EVENT_CLOCK_TOLERANCE_SECONDS = 2
_LEGACY_SPLIT_BUY_ACCOUNTS = 26


def decode_buy_amounts(value: object, request: BuyRequest) -> BuyAmounts | None:
    """Match one swap and reconcile its authenticated event against SPL transfers and vault balances."""
    try:
        result = cast("_Result", value)
        meta = result["meta"]
        if (
            meta["err"] is not None
            or result["slot"] != request.trade.block_number
            or result.get("blockTime") != request.trade.block_timestamp.timestamp()
            or result["transaction"]["signatures"][:1] != [request.trade.tx_hash]
        ):
            return None
        keys = _account_keys(result)
        roots = _invocations(result, keys)
        trace = _ordered_trace(roots)
        (swap,) = (
            node
            for node, _ in trace
            if node.program == _PUMP_SWAP
            and node.discriminator in _BUY_FORMS
            and node.accounts[:1] == (request.pool_id,)
        )
        if swap.damaged or swap.accounts[3:5] != (request.base_mint, WSOL_MINT):
            return None
        _check_vault_isolation(swap, trace)
        events = tuple(_events(swap, _BUY_EVENT))
        if not events and (logs := meta.get("logMessages")) and _bind_logs(trace, logs):
            # Some legacy swaps emit this event through program logs.
            events = tuple(_logged_events(swap, _BUY_EVENT))
        (event,) = events
        return _reconcile_buy(swap, event, meta, keys, request)
    except _DECODE_ERRORS:
        return None


@dataclass(frozen=True, slots=True)
class _SwapTransfer:
    source: str
    destination: str
    authority: str
    amount: int
    mint_precision: tuple[str, int]


def _check_vault_isolation(swap: _Invocation, trace: tuple[tuple[_Invocation, int], ...]) -> None:
    vaults = set(swap.accounts[7:9])
    for node, _ in (*trace[: swap.start], *trace[swap.stop :]):
        if node.program in _TOKEN_PROGRAMS and (
            vaults.intersection(node.accounts) or (node.damaged and not node.accounts)
        ):
            raise ValueError("token instruction touches a swap vault outside the swap")


def _reconcile_buy(swap: _Invocation, event: bytes, meta: _Meta, keys: list[str], request: BuyRequest) -> BuyAmounts:
    timestamp, tokens, _, _, _, _, _, quote_in, _, lp, _, protocol, with_lp, _ = struct.unpack_from("<q13Q", event)
    _, creator = struct.unpack_from("<QQ", event, _CREATOR_FEE_OFFSET)
    event_accounts = tuple(_pubkey(event, _BUY_EVENT_KEYS + n * Pubkey.LENGTH) for n in range(4))
    pool, trader, _, base_mint, _, user_base, user_quote, base_vault, quote_vault = swap.accounts[:9]
    if abs(
        timestamp - request.trade.block_timestamp.timestamp()
    ) > _BUY_EVENT_CLOCK_TOLERANCE_SECONDS or event_accounts != (pool, trader, user_base, user_quote):
        raise ValueError("BuyEvent identity differs from the swap")
    curve = with_lp - lp if swap.discriminator in _BUY_EXACT_QUOTE_FORMS else quote_in
    gross = curve + lp + protocol + creator
    if curve <= 0 or tokens <= 0 or with_lp != curve + lp:
        raise ValueError("BuyEvent amounts do not reconcile")

    quote_precision = (WSOL_MINT, WSOL_DECIMALS)
    base_precision = (base_mint, request.base_decimals)
    transfers = _buy_transfers(swap, base_precision)
    fees = _buy_fee_transfers(swap, event, transfers, protocol, creator)
    vault_gain = gross - sum(amount for _, amount in fees)
    expected: Counter[_SwapTransfer] = Counter(
        [
            _SwapTransfer(base_vault, user_base, pool, tokens, base_precision),
            _SwapTransfer(user_quote, quote_vault, trader, vault_gain, quote_precision),
        ]
    )
    expected.update(
        _SwapTransfer(user_quote, destination, trader, amount, quote_precision)
        for destination, amount in fees
        if amount
    )
    if transfers != expected:
        raise ValueError("BuyEvent does not agree with the swap transfers")
    # Routers can forward the user's output and close the account in the same transaction.
    # The swap transfers prove the user side while the vault deltas must reconcile across the whole transaction.
    for account, precision, delta in (
        (quote_vault, quote_precision, vault_gain),
        (base_vault, base_precision, -tokens),
    ):
        before = _swap_token_balance(meta.get("preTokenBalances"), keys, account, precision)
        after = _swap_token_balance(meta.get("postTokenBalances"), keys, account, precision)
        if before is None or after is None or after - before != delta:
            raise ValueError("BuyEvent does not agree with token balances")
    return BuyAmounts(gross, curve, tokens, lp)


def _buy_fee_transfers(
    swap: _Invocation, event: bytes, transfers: Counter[_SwapTransfer], protocol: int, creator: int
) -> tuple[tuple[str, int], ...]:
    if swap.discriminator in _BUY_V2_FORMS:
        # V2 retains protocol and creator accruals in the vault, less the protocol buyback.
        buyback = _declared_buyback(event)
        if buyback is None or buyback > protocol:
            raise ValueError("invalid v2 buyback fee")
        return ((swap.accounts[14], buyback),)
    # Legacy buys pay protocol and creator separately, leaving the LP fee in the vault.
    recipient, creator_vault = swap.accounts[10], swap.accounts[17]
    if swap.discriminator != _BUY_EXACT_QUOTE or len(swap.accounts) != _LEGACY_SPLIT_BUY_ACCOUNTS:
        return ((recipient, protocol), (creator_vault, creator))
    buyback_account = swap.accounts[25]
    buyback = _declared_buyback(event)
    if buyback is None:
        # Older events can omit the buyback field. The checked swap transfer set then
        # requires the two WSOL payments to accounts 10 and 25 to sum to the protocol fee.
        buyback = sum(
            transfer.amount * count for transfer, count in transfers.items() if transfer.destination == buyback_account
        )
    if buyback > protocol:
        raise ValueError("buyback exceeds protocol fee")
    return ((recipient, protocol - buyback), (buyback_account, buyback), (creator_vault, creator))


def _declared_buyback(event: bytes) -> int | None:
    if len(event) <= _BUY_IX_NAME_OFFSET:
        return None
    (name_size,) = struct.unpack_from("<I", event, _BUY_IX_NAME_OFFSET)
    tail = _BUY_IX_NAME_OFFSET + 4 + name_size
    first_buyback_byte = tail + struct.calcsize("<3Q")  # Cashback bps, cashback, buyback bps, then buyback.
    if tail <= len(event) <= first_buyback_byte and (len(event) - tail) % 8 == 0:
        return None
    return struct.unpack_from("<Q", event, first_buyback_byte)[0]


def _buy_transfers(swap: _Invocation, base_precision: tuple[str, int]) -> Counter[_SwapTransfer]:
    user_base, user_quote, base_vault, quote_vault = swap.accounts[5:9]
    base_accounts = {user_base, base_vault}
    relevant = base_accounts | {user_quote, quote_vault}
    transfers: Counter[_SwapTransfer] = Counter()
    for node in swap.walk():
        if node.program not in _TOKEN_PROGRAMS or not relevant.intersection(node.accounts):
            continue
        if node.damaged or not node.data:
            raise ValueError("unreadable transfer in swap")
        destination = _TRANSFER_DESTINATION.get(node.data[0])
        if destination is None:
            if node.data[0] in _UNSUPPORTED_VAULT_MOVEMENTS:
                raise ValueError("unsupported swap token movement")
            continue
        source, target, authority = node.accounts[0], node.accounts[destination], node.accounts[destination + 1]
        precision = base_precision if base_accounts.intersection((source, target)) else (WSOL_MINT, WSOL_DECIMALS)
        checked = node.data[0] == _CHECKED_TRANSFER
        if len(node.data) != 9 + checked or (checked and (node.accounts[1], node.data[-1]) != precision):
            raise ValueError("swap transfer amount or mint cannot be read")
        (amount,) = struct.unpack_from("<Q", node.data, 1)
        if amount:
            transfers[_SwapTransfer(source, target, authority, amount, precision)] += 1
    return transfers


def _swap_token_balance(
    balances: list[_TokenBalance] | None, keys: list[str], account: str, precision: tuple[str, int]
) -> int | None:
    if balances is None:
        raise ValueError("swap token balances are missing")
    matching = [row for row in balances if _account(keys, row["accountIndex"]) == account]
    if not matching:
        return None
    (row,) = matching
    tokens = row["uiTokenAmount"]
    raw = tokens["amount"]
    if (row["mint"], tokens["decimals"]) != precision or not raw.isascii() or not raw.isdecimal():
        raise ValueError("invalid swap balance")
    return int(raw)
