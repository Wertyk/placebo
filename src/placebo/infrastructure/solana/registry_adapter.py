"""Finalized registry reads and transaction submission over the shared Solana RPC."""

from base64 import b64decode, b64encode
from typing import cast

from solders.hash import Hash
from solders.instruction import CompiledInstruction
from solders.message import MessageV0
from solders.signature import Signature
from solders.transaction import SanitizeError, VersionedTransaction

from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import (
    REGISTRATION_BLOCKHASH_COMMITMENT,
    MemoV2,
    RecentBlockhash,
    RegistryInstruction,
    RegistrySignature,
    RegistryTransaction,
    SystemTransfer,
    WalletInstruction,
)
from placebo.domain.registry.payload import MEMO_PROGRAM_ADDRESS
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH
from placebo.infrastructure.solana.rpc import RpcBlockhashNotFoundError, SolanaRpc

_SYSTEM_PROGRAM_ADDRESS = "11111111111111111111111111111111"
_TRANSFER_DISCRIMINANT = b"\x02\x00\x00\x00"
_TRANSFER_DATA_SIZE = 12
_TRANSFER_ACCOUNT_COUNT = 2
_MAX_U64 = (1 << 64) - 1
_FINALIZED = {"commitment": "finalized"}


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected an RPC object")
    return cast("dict[str, object]", value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected an RPC array")
    return cast("list[object]", value)


def _string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("expected a non-empty RPC string")
    return value


def _uint(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected an unsigned RPC integer")
    return value


def _block_time(value: object) -> int | None:
    if value is not None and type(value) is not int:
        raise ValueError("expected an RPC block time integer or null")
    return value


def _decode_instruction(instruction: CompiledInstruction, keys: list[str]) -> RegistryInstruction:
    program = keys[instruction.program_id_index]
    if program == MEMO_PROGRAM_ADDRESS:
        try:
            return MemoV2(instruction.data.decode("ascii"), bool(instruction.accounts))
        except UnicodeDecodeError:
            return None
    if (
        program == _SYSTEM_PROGRAM_ADDRESS
        and len(instruction.accounts) == _TRANSFER_ACCOUNT_COUNT
        and len(instruction.data) == _TRANSFER_DATA_SIZE
        and instruction.data.startswith(_TRANSFER_DISCRIMINANT)
    ):
        source, destination = instruction.accounts
        return SystemTransfer(keys[source], keys[destination], int.from_bytes(instruction.data[4:], "little"))
    if program in (WalletInstruction.COMPUTE_BUDGET.value, WalletInstruction.LIGHTHOUSE.value):
        return WalletInstruction(program)
    return None


def _decode_wire(value: object) -> VersionedTransaction:
    encoded, encoding = _array(value)
    if encoding != "base64":
        raise ValueError("expected a base64 transaction")
    tx = VersionedTransaction.from_bytes(b64decode(_string(encoded), validate=True))
    tx.sanitize()
    return tx


def _account_keys(tx: VersionedTransaction, meta: dict[str, object]) -> list[str]:
    message = tx.message
    keys = [str(key) for key in message.account_keys]
    if isinstance(message, MessageV0) and message.address_table_lookups:
        loaded = _object(meta["loadedAddresses"])
        writable = _array(loaded["writable"])
        readonly = _array(loaded["readonly"])
        if len(writable) != sum(len(lookup.writable_indexes) for lookup in message.address_table_lookups) or len(
            readonly
        ) != sum(len(lookup.readonly_indexes) for lookup in message.address_table_lookups):
            raise ValueError("lookup table account counts do not match the transaction")
        keys.extend(map(_string, (*writable, *readonly)))
    return keys


def decode_registry_transaction(value: object, *, signature: str) -> RegistryTransaction:
    """Extract ordered instructions from the finalized transaction's compiled message."""
    try:
        result = _object(value)
        slot = _uint(result["slot"])
        block_time = _block_time(result.get("blockTime"))
        tx = _decode_wire(result["transaction"])
        if str(tx.signatures[0]) != signature:
            raise ValueError("signature mismatch")
        meta = _object(result["meta"])
        keys = _account_keys(tx, meta)
        instructions = tuple(_decode_instruction(instruction, keys) for instruction in tx.message.instructions)
        fee = meta.get("fee")
        return RegistryTransaction(
            signature,
            slot,
            block_time,
            keys[0],
            instructions,
            failed=meta["err"] is not None,
            fee_lamports=fee if type(fee) is int and 0 <= fee <= _MAX_U64 else None,
        )
    except IndexError, KeyError, SanitizeError, ValueError:
        raise OnchainReadError("getTransaction returned invalid registry transaction evidence") from None


class SolanaRegistryChain:
    def __init__(self, rpc: SolanaRpc) -> None:
        self._rpc = rpc

    def require_mainnet(self) -> None:
        if self._rpc.call("getGenesisHash", []) != MAINNET_GENESIS_HASH:
            raise OnchainReadError("RPC must report the Solana mainnet genesis hash")

    def first_available_block(self) -> int:
        result = self._rpc.call("getFirstAvailableBlock", [])
        try:
            return _uint(result)
        except ValueError:
            raise OnchainReadError("getFirstAvailableBlock returned an invalid slot") from None

    def latest_blockhash(self) -> RecentBlockhash:
        result = self._rpc.call("getLatestBlockhash", [{"commitment": REGISTRATION_BLOCKHASH_COMMITMENT}])
        try:
            value = _object(_object(result)["value"])
            blockhash = _string(value["blockhash"])
            Hash.from_string(blockhash)
            return RecentBlockhash(blockhash, _uint(value["lastValidBlockHeight"]))
        except KeyError, ValueError:
            raise OnchainReadError("getLatestBlockhash returned invalid blockhash or expiry data") from None

    def send_raw_transaction(self, signed_transaction: bytes) -> str:
        try:
            tx = VersionedTransaction.from_bytes(signed_transaction)
            tx.sanitize()
            first = tx.signatures[0]
            if first == Signature.default():
                raise ValueError("missing signature")
        except IndexError, SanitizeError, ValueError:
            raise ValueError("expected a signed Solana transaction") from None
        signature = str(first)
        try:
            result = self._rpc.call(
                "sendTransaction",
                [
                    b64encode(signed_transaction).decode("ascii"),
                    {
                        "encoding": "base64",
                        "skipPreflight": False,
                        "preflightCommitment": REGISTRATION_BLOCKHASH_COMMITMENT,
                    },
                ],
            )
            if result != signature:
                raise OnchainReadError("RPC result does not match the signed transaction signature")
        except RpcBlockhashNotFoundError:
            raise OnchainReadError(
                f"RPC preflight reported BlockhashNotFound for local signature {signature}. "
                "Check this signature before retrying. If needed, prepare and sign again with a fresh blockhash."
            ) from None
        except OnchainReadError as error:
            raise OnchainReadError(f"submission uncertain for local signature {signature}: {error}") from None
        return signature

    def signatures_for_address(
        self, address: str, *, before: str | None = None, limit: int = 1000
    ) -> tuple[RegistrySignature, ...]:
        config: dict[str, object] = {**_FINALIZED, "limit": limit}
        if before is not None:
            config["before"] = before
        result = self._rpc.call("getSignaturesForAddress", [address, config])
        try:
            return tuple(
                RegistrySignature(
                    _string(hit["signature"]),
                    _uint(hit["slot"]),
                    hit["err"] is not None,
                    _block_time(hit.get("blockTime")),
                    None if (status := hit.get("confirmationStatus")) is None else _string(status),
                )
                for hit in map(_object, _array(result))
            )
        except KeyError, ValueError:
            raise OnchainReadError("getSignaturesForAddress returned an invalid signature page") from None

    def get_transaction(self, signature: str) -> RegistryTransaction | None:
        result = self._rpc.call(
            "getTransaction", [signature, {**_FINALIZED, "encoding": "base64", "maxSupportedTransactionVersion": 1}]
        )
        return None if result is None else decode_registry_transaction(result, signature=signature)
