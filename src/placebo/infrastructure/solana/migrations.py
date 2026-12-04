"""Read the Pump Global index and finalized migration transactions."""

import base64
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import TypedDict, cast

from solders.pubkey import Pubkey

from placebo.application.ports_onchain import FinalizedHead, OnchainReadError, SignatureHit
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH
from placebo.infrastructure.solana.cache import SolanaCache
from placebo.infrastructure.solana.decode import (
    GLOBAL,
    PreparedTransaction,
    prepare_transaction,
    read_withdraw_authority,
)
from placebo.infrastructure.solana.rpc import RpcResponseError, SolanaRpc

_PAGE_LIMIT = 50
_CREATION_PAGE_LIMIT = 1000
_CREATION_PAGE_CAP = 10
_BLOCK_STATUS_NOT_AVAILABLE_YET = -32014
_UNAVAILABLE_BLOCK = {-32001, -32004, -32007, -32009, _BLOCK_STATUS_NOT_AVAILABLE_YET}
# SolanaRpc already retries -32014 with backoff as a transient error; the other codes are retried here.
_RETRIED_BY_SOURCE = _UNAVAILABLE_BLOCK - {_BLOCK_STATUS_NOT_AVAILABLE_YET}
_UNSUPPORTED_TRANSACTION_VERSION = -32015
_TRANSACTION_ATTEMPTS = 3
_TRANSACTION_BACKOFF_SECONDS = 0.75


class _Signature(TypedDict):
    signature: str
    slot: int
    blockTime: int | None
    err: object


class SolanaMigrationSource:
    def __init__(self, rpc: SolanaRpc, cache_root: Path) -> None:
        self._rpc = rpc
        self._cache_root = cache_root
        self._pages_used: dict[str, set[tuple[str, ...]]] = {}

    @cached_property
    def _cache(self) -> SolanaCache:
        genesis = self._rpc.call("getGenesisHash", [])
        if genesis != MAINNET_GENESIS_HASH:
            raise OnchainReadError("RPC must report the Solana mainnet genesis hash")
        return SolanaCache(self._cache_root, MAINNET_GENESIS_HASH)

    @property
    def rpc_calls(self) -> int:
        return self._rpc.calls

    def finalized_head(self) -> FinalizedHead:
        cache = self._cache
        slot = self._rpc.call("getSlot", [{"commitment": "finalized"}])
        if type(slot) is not int or slot < 0:
            raise OnchainReadError("getSlot returned an invalid finalized slot")
        return FinalizedHead(slot, self._get_block_time(cache, slot))

    def withdraw_authority(self) -> str:
        value = self._rpc.call("getAccountInfo", [str(GLOBAL), {"commitment": "finalized", "encoding": "base64"}])
        try:
            account = cast("dict[str, dict[str, object]]", value)["value"]
            encoded, encoding = cast("list[str]", account["data"])
            if encoding != "base64":
                raise ValueError("unexpected account encoding")
            return read_withdraw_authority(cast("str", account["owner"]), base64.b64decode(encoded, validate=True))
        except KeyError, TypeError, ValueError:
            raise OnchainReadError("getAccountInfo did not return a valid Pump Global account") from None

    def signature_page(
        self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
    ) -> tuple[SignatureHit, ...]:
        if before is None:
            try:
                Pubkey.from_string(authority)
            except ValueError:
                raise OnchainReadError("--authority must be a Solana public key") from None
        cache_key = (authority, "head", end.isoformat()) if before is None else (authority, "before", before)
        cacheable = before is not None or (head.block_time is not None and head.block_time >= end)
        if cacheable:
            self._pages_used.setdefault(authority, set()).add(cache_key)
            if (cached := self._cache.get("signature-pages", *cache_key)) is not None:
                if (hits := _signature_hits(cached)) and _reusable_page(hits):
                    return hits
                self._cache.discard("signature-pages", *cache_key)

        config: dict[str, int | str] = {"commitment": "finalized", "limit": _PAGE_LIMIT}
        if before is None:
            config["minContextSlot"] = head.slot
        else:
            config["before"] = before
        value = self._rpc.call("getSignaturesForAddress", [authority, config])
        hits = _signature_hits(value)
        if cacheable and _reusable_page(hits):
            self._cache.put(value, "signature-pages", *cache_key)
        return hits

    def discard_signature_pages(self, authority: str) -> None:
        for key in self._pages_used.pop(authority, ()):
            self._cache.discard("signature-pages", *key)

    def block_time(self, slot: int) -> datetime | None:
        return self._get_block_time(self._cache, slot)

    def pool_creation_time(self, pool: str) -> datetime | None:
        for hit in self._pool_history(pool):
            transaction = self.transaction(hit)
            if transaction is None or transaction.failed is None or transaction.evidence_gaps:
                return None
            # Reading an address can put it in the index before it is created.
            if transaction.failed or not any(opening.pool == pool for opening in transaction.openings):
                continue
            slot_time = self.block_time(hit.slot)
            body_time = transaction.block_time
            if slot_time is None or slot_time != body_time or slot_time != hit.block_time:
                self.discard_transaction_evidence(hit)
                return None
            return slot_time
        return None

    def _pool_history(self, pool: str) -> tuple[SignatureHit, ...]:
        head = self.finalized_head()
        config: dict[str, int | str] = {
            "commitment": "finalized",
            "limit": _CREATION_PAGE_LIMIT,
            "minContextSlot": head.slot,
        }
        seen: set[str] = set()
        history: list[SignatureHit] = []
        last_slot: int | None = None
        for _ in range(_CREATION_PAGE_CAP):
            page = _signature_hits(self._rpc.call("getSignaturesForAddress", [pool, config]))
            if not page:
                return tuple(reversed(history))
            for hit in page:
                if hit.signature in seen or (last_slot is not None and hit.slot > last_slot):
                    return ()
                seen.add(hit.signature)
                last_slot = hit.slot
                history.append(hit)
            config["before"] = page[-1].signature
        return ()

    def _get_block_time(self, cache: SolanaCache, slot: int) -> datetime | None:
        key = str(slot)
        value = cache.get("block-times", key)
        if value is not None:
            return _utc_time(value)
        try:
            value = self._rpc.call("getBlockTime", [slot])
        except RpcResponseError as exc:
            if exc.code in _UNAVAILABLE_BLOCK:
                return None
            raise
        block_time = _utc_time(value)
        if block_time is not None:
            cache.put(value, "block-times", key)
        return block_time

    def transaction(self, hit: SignatureHit) -> PreparedTransaction | None:
        value = self._cache.get("transactions", hit.signature)
        if value is not None:
            prepared = prepare_transaction(value, expected_signature=hit.signature, expected_slot=hit.slot)
            if _reusable_transaction(prepared):
                return prepared
            self._cache.discard("transactions", hit.signature)
        params: list[object] = [
            hit.signature,
            {"commitment": "finalized", "encoding": "json", "maxSupportedTransactionVersion": 1},
        ]
        for attempt in range(_TRANSACTION_ATTEMPTS):
            if attempt:
                self._rpc.sleep(_TRANSACTION_BACKOFF_SECONDS * attempt)
            try:
                # Count unavailable-block responses against the same limit as null results.
                value = self._rpc.call("getTransaction", params, raise_on_codes=_RETRIED_BY_SOURCE)
            except RpcResponseError as exc:
                if exc.code == _UNSUPPORTED_TRANSACTION_VERSION:
                    return PreparedTransaction(evidence_gaps=1)
                if exc.code == _BLOCK_STATUS_NOT_AVAILABLE_YET:
                    return None  # SolanaRpc exhausted its transient retries.
                if exc.code not in _UNAVAILABLE_BLOCK:
                    raise
                continue
            if value is not None:
                prepared = prepare_transaction(value, expected_signature=hit.signature, expected_slot=hit.slot)
                if _reusable_transaction(prepared):
                    self._cache.put(value, "transactions", hit.signature)
                return prepared
        return None

    def discard_transaction_evidence(self, hit: SignatureHit) -> None:
        self._cache.discard("transactions", hit.signature)
        self._cache.discard("block-times", str(hit.slot))


def _reusable_page(hits: tuple[SignatureHit, ...]) -> bool:
    return bool(hits) and all(hit.block_time is not None for hit in hits)


def _reusable_transaction(transaction: PreparedTransaction) -> bool:
    return not transaction.evidence_gaps and transaction.block_time is not None


def _signature_hits(value: object) -> tuple[SignatureHit, ...]:
    try:
        if not isinstance(value, list):
            raise ValueError("expected a signature page")
        hits = []
        for entry in cast("list[_Signature]", value):
            signature, slot = entry["signature"], entry["slot"]
            if not isinstance(signature, str) or not signature or type(slot) is not int or slot < 0:
                raise ValueError("invalid signature or slot")
            hits.append(SignatureHit(signature, slot, _utc_time(entry.get("blockTime")), entry["err"] is not None))
        return tuple(hits)
    except KeyError, TypeError, ValueError:
        raise OnchainReadError("getSignaturesForAddress returned an invalid signature page") from None


def _utc_time(value: object) -> datetime | None:
    if value is None:
        return None
    try:
        if type(value) is int:
            return datetime.fromtimestamp(value, UTC)
    except OSError, OverflowError, ValueError:
        pass
    raise OnchainReadError("RPC returned an invalid block time")
