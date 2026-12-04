import base64
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from solders.hash import Hash
from solders.pubkey import Pubkey

from placebo.application.ports_onchain import OnchainReadError, SignatureHit
from placebo.application.use_cases.scan_migrations import MigrationScan, scan_migrations
from placebo.domain.market.models import PoolRef
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH, WSOL_MINT
from placebo.infrastructure.solana.cache import SolanaCache
from placebo.infrastructure.solana.decode import GLOBAL, PUMP, is_canonical_pumpswap_ref
from placebo.infrastructure.solana.migrations import SolanaMigrationSource
from placebo.infrastructure.solana.rpc import SolanaRpc

FIXTURE = Path(__file__).parents[3] / "fixtures" / "solana" / "pump_migration_v2.json"
DEC1_SLOT = 476174039
TX_CONFIG = {"commitment": "finalized", "encoding": "json", "maxSupportedTransactionVersion": 1}


class Ledger:
    def __init__(self, path: Path, fixture: Path = FIXTURE) -> None:
        document = json.loads(fixture.read_text())
        self.body: dict[str, Any] = document.get("result", document)
        self.signature: str = self.body["transaction"]["signatures"][0]
        self.start = datetime.fromtimestamp(self.body["blockTime"], UTC)
        self.end = self.start + timedelta(hours=1)
        self.tip = self.body["slot"] + 100
        self.tip_time = int(self.end.timestamp())
        self.untimed = False
        self.index_block_time: int | None = None
        self.slot_time_missing = False
        self.slot_time_unavailable = False
        self.slot_times: dict[int, int] = {}
        self.newer_body: dict[str, Any] | None = None
        self.interrupt = False
        self.null_hit = False
        self.authority = str(Pubkey.new_unique())
        self.genesis = MAINNET_GENESIS_HASH
        self.index_defect = ""
        self.index_failed = False
        self.requests: list[tuple[str, list[Any]]] = []
        self.path = path

    def scan(self) -> MigrationScan:
        with httpx.Client(transport=httpx.MockTransport(self.response)) as client:
            source = SolanaMigrationSource(
                SolanaRpc(client, "https://rpc.example", min_interval=0, max_retries=0, sleep=lambda _: None), self.path
            )
            return scan_migrations(source, self.start, self.end)

    def response(self, request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        method, params = call["method"], call["params"]
        self.requests.append((method, params))
        if method == "getBlockTime" and self.slot_time_unavailable and params[0] == self.body["slot"]:
            return httpx.Response(503, json={"error": "unavailable"})
        match method:
            case "getGenesisHash":
                result = self.genesis
            case "getSlot":
                assert params == [{"commitment": "finalized"}]
                result = self.tip
            case "getBlockTime":
                result = self.slot_time(params[0])
            case "getAccountInfo":
                assert params == [str(GLOBAL), {"commitment": "finalized", "encoding": "base64"}]
                data = bytes.fromhex("a7e8e8b1c86c727f") + bytes(105) + bytes(Pubkey.from_string(self.authority))
                result = {"value": {"owner": str(PUMP), "data": [base64.b64encode(data).decode(), "base64"]}}
            case "getSignaturesForAddress":
                assert params[0] == self.authority
                result = self.page(params[1])
            case "getTransaction":
                assert params[1] == TX_CONFIG
                if params[0] == "gap" and self.interrupt:
                    raise httpx.ReadTimeout("interrupted")
                result = self.body if params[0] == self.signature else None
                if self.newer_body is not None and params[0] == self.newer_body["transaction"]["signatures"][0]:
                    result = self.newer_body
            case _:
                raise AssertionError(method)
        return httpx.Response(200, json={"result": result})

    def slot_time(self, slot: int) -> int | None:
        if slot == self.tip:
            return self.tip_time
        if slot == self.body["slot"]:
            return None if self.slot_time_missing else self.slot_times.get(slot, self.body["blockTime"])
        return int(self.start.timestamp()) - {4: 1}.get(slot, 2)

    def page(self, config: dict[str, str | int]) -> list[dict[str, object]]:
        before = config.get("before")
        if self.index_defect == "empty" or (self.index_defect == "short" and before is not None):
            return []
        if self.index_defect == "short":
            return [{"signature": "tip", "slot": self.tip, "blockTime": self.tip_time, "err": None}]
        assert config["commitment"] == "finalized"
        limit = 50
        assert config["limit"] == limit
        start = int(self.start.timestamp())
        match before:
            case None:
                assert config["minContextSlot"] == self.tip
                hits = [
                    {
                        "signature": self.signature,
                        "slot": self.body["slot"],
                        "blockTime": None if self.untimed else (self.index_block_time or start),
                    }
                ]
                if self.newer_body is not None:
                    hits.insert(
                        0,
                        {
                            "signature": self.newer_body["transaction"]["signatures"][0],
                            "slot": self.newer_body["slot"],
                            "blockTime": self.newer_body["blockTime"],
                        },
                    )
                if self.null_hit:
                    hits.append({"signature": "gap", "slot": self.body["slot"], "blockTime": start})
                hits.append({"signature": "before", "slot": 4, "blockTime": start - 1})
            case "before":
                hits = [{"signature": "older", "slot": 3, "blockTime": start - 2}]
            case _:
                hits = []
        return [
            dict(
                hit,
                err={"InstructionError": [0, "Custom"]}
                if self.index_failed and hit["signature"] == self.signature
                else None,
            )
            for hit in hits
        ]

    def methods(self) -> list[str]:
        return [method for method, _ in self.requests]


def test_resume_replays_cached_pages_and_transactions(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.null_hit = ledger.interrupt = True
    with pytest.raises(OnchainReadError, match="getTransaction request failed"):
        ledger.scan()
    assert ledger.methods().count("getGenesisHash") == 1

    ledger.interrupt = False
    ledger.requests.clear()
    result = ledger.scan()
    assert result.rpc_calls == len(ledger.requests)
    assert ledger.methods() == [
        "getGenesisHash",
        "getSlot",
        "getAccountInfo",
        "getTransaction",
        "getTransaction",
        "getTransaction",
        "getSignaturesForAddress",
        "getBlockTime",
    ]
    assert ledger.requests[-2][1][1] == {"commitment": "finalized", "limit": 50, "before": "before"}
    assert ledger.requests[-5:-2] == [("getTransaction", ["gap", TX_CONFIG])] * 3
    assert (result.null_transactions, result.decode_failures) == (1, 0)
    assert [row.q0_lamports for row in result.pools] == [84_990_359_056]

    ledger.requests.clear()
    ledger.scan()
    assert ledger.methods() == ["getGenesisHash", "getSlot", "getAccountInfo", *(["getTransaction"] * 3)]


@pytest.mark.parametrize("unavailable_code", [None, -32004])
@pytest.mark.parametrize(("misses", "exhausted"), [(1, False), (3, True)])
def test_transaction_retries_unavailable_bodies_and_caches_only_success(
    tmp_path: Path, unavailable_code: int | None, misses: int, exhausted: bool
) -> None:
    ledger = Ledger(tmp_path)
    hit = SignatureHit(ledger.signature, ledger.body["slot"], ledger.start)
    unavailable = {"result": None} if unavailable_code is None else {"error": {"code": unavailable_code}}
    responses = iter([unavailable] * misses + [{"result": ledger.body}])
    sleeps: list[float] = []

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        if call["method"] == "getGenesisHash":
            return httpx.Response(200, json={"result": MAINNET_GENESIS_HASH})
        assert (call["method"], call["params"]) == ("getTransaction", [hit.signature, TX_CONFIG])
        return httpx.Response(200, json=next(responses))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        rpc = SolanaRpc(http, "https://rpc.example", min_interval=0, sleep=sleeps.append)
        source = SolanaMigrationSource(rpc, tmp_path)
        first = source.transaction(hit)
        assert (first is None) == exhausted
        assert source.rpc_calls == (4 if exhausted else 3)  # Includes the genesis check.
        assert len(sleeps) == (2 if exhausted else 1)

        cached = source.transaction(hit)
        assert cached is not None
        assert cached.signature == hit.signature
        assert cached.evidence_gaps == 0
        assert source.transaction(hit) == cached
        assert source.rpc_calls == (5 if exhausted else 3)


@pytest.mark.parametrize(("misses", "recovered"), [(3, True), (6, False)])
def test_block_status_not_available_yet_uses_the_rpc_retry_policy(
    tmp_path: Path, misses: int, *, recovered: bool
) -> None:
    ledger = Ledger(tmp_path)
    hit = SignatureHit(ledger.signature, ledger.body["slot"], ledger.start)
    responses = iter([{"error": {"code": -32014}}] * misses + [{"result": ledger.body}])

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        if call["method"] == "getGenesisHash":
            return httpx.Response(200, json={"result": MAINNET_GENESIS_HASH})
        return httpx.Response(200, json=next(responses))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        rpc = SolanaRpc(http, "https://rpc.example", min_interval=0, sleep=lambda _: None)
        source = SolanaMigrationSource(rpc, tmp_path)
        result = source.transaction(hit)
        # Default max_retries=5: six RPC attempts, then a gap without source-level retries.
        assert (result is not None) == recovered
        assert source.rpc_calls == 1 + (misses + 1 if recovered else misses)


@pytest.mark.parametrize(
    "case",
    [
        "agreement",
        "index_conflict",
        "slot_conflict",
        "missing_body_time",
        "missing_index_time",
        "missing_slot",
        "older_reference",
        "older_missing_body",
    ],
)
def test_creation_lookup_proves_the_finalized_migration(tmp_path: Path, case: str) -> None:
    ledger = Ledger(tmp_path)
    (pool,) = ledger.scan().pools
    ledger.path = tmp_path / "lookup"
    start = int(ledger.start.timestamp())
    listed_time = None if case == "missing_index_time" else start - int(case == "index_conflict")
    if case == "missing_body_time":
        ledger.body["blockTime"] = None
    older_body = deepcopy(ledger.body)
    older_body.update(slot=pool.slot - 1, blockTime=start - 1)
    older_body["transaction"]["signatures"] = ["older"]
    older_body["transaction"]["message"]["instructions"] = []
    older_body["meta"].update(innerInstructions=[], logMessages=[])
    lookups: list[str] = []
    slot_reads: list[int] = []
    slot_time = None if case == "missing_slot" else start + int(case == "slot_conflict")

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        if call["method"] == "getBlockTime" and call["params"] == [pool.slot]:
            slot_reads.append(pool.slot)
            return httpx.Response(200, json={"result": slot_time})
        if call["method"] == "getTransaction":
            signature = call["params"][0]
            lookups.append(signature)
            if signature == "older" and case == "older_reference":
                return httpx.Response(200, json={"result": older_body})
        if call["method"] != "getSignaturesForAddress":
            return ledger.response(request)
        address, config = call["params"]
        assert address == pool.pool_address
        assert config["commitment"] == "finalized"
        match config.get("before"):
            case None:
                page = [{"signature": "later", "slot": pool.slot + 1, "blockTime": start + 2, "err": None}]
            case "later":
                page = [{"signature": ledger.signature, "slot": pool.slot, "blockTime": listed_time, "err": None}]
            case cursor if cursor == ledger.signature and case.startswith("older_"):
                page = [{"signature": "older", "slot": pool.slot - 1, "blockTime": start - 1, "err": None}]
            case _:
                page = []
        return httpx.Response(200, json={"result": page})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        source = SolanaMigrationSource(
            SolanaRpc(http, "https://rpc.example", min_interval=0, sleep=lambda _: None), ledger.path
        )
        expected = ledger.start if case in ("agreement", "older_reference") else None
        assert source.pool_creation_time(pool.pool_address) == expected
        assert slot_reads == ([] if case == "older_missing_body" else [pool.slot])
        if case == "older_reference":
            assert lookups == ["older", ledger.signature]
        elif case == "older_missing_body":
            assert lookups == ["older", "older", "older"]
        elif case == "slot_conflict":
            slot_time = start
            assert source.pool_creation_time(pool.pool_address) == ledger.start
            assert lookups == [ledger.signature, ledger.signature]
            assert slot_reads == [pool.slot, pool.slot]


def test_canonical_listing_uses_wsol_as_quote_in_pda_derivation(tmp_path: Path) -> None:
    (pool,) = Ledger(tmp_path).scan().pools
    listing = PoolRef("solana", pool.pool_address, "pumpswap", WSOL_MINT, pool.base_mint, pool.block_time)
    assert is_canonical_pumpswap_ref(listing)
    assert not is_canonical_pumpswap_ref(replace(listing, address=str(Pubkey.new_unique())))
    assert not is_canonical_pumpswap_ref(replace(listing, quote_token_address=WSOL_MINT))


def test_partial_index_head_uses_minimum_context_and_is_not_checkpointed(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.tip_time -= 10
    result = ledger.scan()
    assert result.uncovered_tail_start == ledger.end - timedelta(seconds=10)
    assert result.reached_start_boundary
    assert "getSignaturesForAddress" in ledger.methods()

    ledger.tip += 1
    ledger.tip_time = int(ledger.end.timestamp())
    ledger.requests.clear()
    result = ledger.scan()
    assert result.uncovered_tail_start is None
    assert ledger.methods().count("getSignaturesForAddress") == 1


@pytest.mark.parametrize("namespace", ["signature-pages", "block-times", "transactions"])
def test_cache_entries_from_other_genesis_are_ignored(tmp_path: Path, namespace: str) -> None:
    ledger = Ledger(tmp_path)
    ledger.untimed = True
    other = SolanaCache(tmp_path, str(Hash.new_unique()))
    match namespace:
        case "signature-pages":
            other.put([], namespace, ledger.authority, "head", ledger.end.isoformat())
        case "block-times":
            other.put(int(ledger.start.timestamp()) - 100, namespace, str(ledger.body["slot"]))
        case _:
            no_op = deepcopy(ledger.body)
            no_op["meta"]["innerInstructions"] = []
            no_op["meta"]["logMessages"] = []
            other.put(no_op, namespace, ledger.signature)

    result = ledger.scan()
    assert [pool.migration_signature for pool in result.pools] == [ledger.signature]
    assert ledger.methods().count("getGenesisHash") == 1
    assert ("getBlockTime", [ledger.body["slot"]]) in ledger.requests


@pytest.mark.parametrize("defect", ["meta", "required_field", "signature", "creation_event"])
def test_incomplete_or_mismatched_bodies_are_refetched(tmp_path: Path, defect: str) -> None:
    ledger = Ledger(tmp_path)
    original = deepcopy(ledger.body)
    match defect:
        case "meta":
            ledger.body["meta"] = None
        case "required_field":
            del ledger.body["meta"]["innerInstructions"]
        case "creation_event":
            inner = ledger.body["meta"]["innerInstructions"][0]["instructions"]
            swap_idx = 28
            event_depth = 3
            event = next(ix for ix in inner if ix["programIdIndex"] == swap_idx and ix["stackHeight"] == event_depth)
            inner.remove(event)
        case _:
            ledger.body["transaction"]["signatures"][0] = "mismatched"
    cache = SolanaCache(tmp_path, ledger.genesis)

    result = ledger.scan()
    assert not result.pools
    assert result.decode_failures == 1
    assert cache.get("transactions", ledger.signature) is None

    cache.put(ledger.body, "transactions", ledger.signature)
    ledger.body = original
    ledger.requests.clear()
    result = ledger.scan()
    assert not result.decode_failures
    assert [pool.migration_signature for pool in result.pools] == [ledger.signature]
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests


def test_wrong_cluster_is_rejected_before_fetching_any_cohort_data(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.genesis = str(Hash.new_unique())
    with pytest.raises(OnchainReadError, match="mainnet genesis"):
        ledger.scan()
    assert ledger.methods() == ["getGenesisHash"]


@pytest.mark.parametrize("defect", ["empty", "previously_cached_empty", "short"])
def test_resume_refetches_an_uncovered_index(tmp_path: Path, defect: str) -> None:
    ledger = Ledger(tmp_path)
    ledger.index_defect = "empty" if defect == "previously_cached_empty" else defect
    cache = SolanaCache(tmp_path, ledger.genesis)
    head_key = ("signature-pages", ledger.authority, "head", ledger.end.isoformat())
    if defect == "previously_cached_empty":
        cache.put([], *head_key)
    result = ledger.scan()
    assert "getSignaturesForAddress" in ledger.methods()
    assert not result.reached_start_boundary
    assert result.uncovered_authorities == (ledger.authority,)
    assert cache.get(*head_key) is None

    ledger.index_defect = ""
    ledger.requests.clear()
    result = ledger.scan()
    assert "getSignaturesForAddress" in ledger.methods()
    assert [pool.migration_signature for pool in result.pools] == [ledger.signature]
    assert result.reached_start_boundary


def test_missing_timestamp_is_refetched_from_body_on_resume(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.untimed = ledger.slot_time_missing = True
    block_time = ledger.body["blockTime"]
    ledger.body["blockTime"] = None
    result = ledger.scan()
    assert result.missing_block_times == 1
    assert not result.pools

    ledger.body["blockTime"] = block_time
    ledger.requests.clear()
    result = ledger.scan()
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests
    assert not result.missing_block_times
    assert [row.migration_signature for row in result.pools] == [ledger.signature]


def test_index_reports_failure_but_finalized_m2_body_authorizes_creation(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.index_failed = True
    result = ledger.scan()
    assert [row.migration_signature for row in result.pools] == [ledger.signature]
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests
    assert (result.null_transactions, result.decode_failures) == (0, 0)


@pytest.mark.parametrize("unavailable_cursor", [False, True])
def test_r3_h1_paging_discards_checkpoints_before_scan_can_abort(tmp_path: Path, unavailable_cursor: bool) -> None:
    ledger = Ledger(tmp_path)
    other = str(Pubkey.new_unique())
    head_key = ("signature-pages", ledger.authority, "head", ledger.end.isoformat())
    broken = True

    def respond(request: httpx.Request) -> httpx.Response:
        call = json.loads(request.content)
        if call["method"] != "getSignaturesForAddress":
            return ledger.response(request)
        authority, config = call["params"]
        if not broken:
            value = (
                ledger.page(config)
                if authority == ledger.authority
                else [{"signature": "older-b", "slot": 2, "blockTime": int(ledger.start.timestamp()) - 2, "err": None}]
                if "before" not in config
                else []
            )
            return httpx.Response(200, json={"result": value})
        if "before" not in config:
            slot = ledger.tip + int(authority == ledger.authority)
            return httpx.Response(
                200,
                json={
                    "result": [
                        {"signature": f"head-{authority}", "slot": slot, "blockTime": ledger.tip_time, "err": None}
                    ],
                },
            )
        if authority != ledger.authority:
            raise httpx.ReadTimeout("second index failed after the first exhausted")
        if unavailable_cursor:
            return httpx.Response(200, json={"error": {"code": -32020}})
        return httpx.Response(200, json={"result": []})

    authorities = () if unavailable_cursor else (other,)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source = SolanaMigrationSource(
            SolanaRpc(client, "https://rpc.example", min_interval=0, max_retries=0), tmp_path
        )
        with pytest.raises(OnchainReadError):
            scan_migrations(source, ledger.start, ledger.end, additional_authorities=authorities)
        assert SolanaCache(tmp_path, ledger.genesis).get(*head_key) is None
        broken = False
        source = SolanaMigrationSource(
            SolanaRpc(client, "https://rpc.example", min_interval=0, max_retries=0), tmp_path
        )
        result = scan_migrations(source, ledger.start, ledger.end, additional_authorities=authorities)
        assert [row.migration_signature for row in result.pools] == [ledger.signature]
        assert result.reached_start_boundary


def test_r3_h5_untimed_failed_body_is_refetched_to_time_successful_sibling(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.untimed = ledger.slot_time_missing = True
    block_time = ledger.body["blockTime"]
    slot = ledger.body["slot"]
    ledger.body["blockTime"] = None
    sibling = "failed-sibling"
    system_program = "11111111111111111111111111111111"
    original_page = ledger.page
    restored = False
    sibling_reads = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal sibling_reads
        call = json.loads(request.content)
        if call["method"] == "getSignaturesForAddress":
            config = call["params"][1]
            hits = original_page(config)
            if "before" not in config:
                hits.insert(1, {"signature": sibling, "slot": slot, "blockTime": None, "err": "failed"})
            return httpx.Response(200, json={"result": hits})
        if call["method"] != "getTransaction" or call["params"][0] != sibling:
            return ledger.response(request)
        sibling_reads += 1
        return httpx.Response(
            200,
            json={
                "result": {
                    "slot": slot,
                    "blockTime": block_time if restored else None,
                    "transaction": {
                        "signatures": [sibling],
                        "message": {
                            "accountKeys": [system_program],
                            "instructions": [{"programIdIndex": 0, "accounts": [], "data": ""}],
                        },
                    },
                    "meta": {
                        "err": {"InstructionError": [0, "Custom"]},
                        "innerInstructions": [],
                        "logMessages": [
                            f"Program {system_program} invoke [1]",
                            f"Program {system_program} failed: custom",
                        ],
                    },
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source = SolanaMigrationSource(SolanaRpc(client, "https://rpc.example", min_interval=0), tmp_path)
        result = scan_migrations(source, ledger.start, ledger.end)
        assert result.missing_block_times == 1
        assert not result.pools
        restored = True
        source = SolanaMigrationSource(SolanaRpc(client, "https://rpc.example", min_interval=0), tmp_path)
        result = scan_migrations(source, ledger.start, ledger.end)
        assert not result.missing_block_times
        assert [row.migration_signature for row in result.pools] == [ledger.signature]
    assert sibling_reads == 2  # noqa: PLR2004


@pytest.mark.parametrize("with_marker", [False, True])
def test_r3_h2_incomplete_invocation_log_is_refetched_on_resume(tmp_path: Path, with_marker: bool) -> None:
    ledger = Ledger(tmp_path)
    complete = deepcopy(ledger.body)
    logs = ledger.body["meta"]["logMessages"]
    start = logs.index(f"Program {PUMP} invoke [1]")
    logs[start + 1 :] = ["Log truncated"] if with_marker else []
    if with_marker:
        # A marked prefix is valid. The missing creation CPIs are the gap.
        ledger.body["meta"]["innerInstructions"] = []
    cache = SolanaCache(tmp_path, ledger.genesis)
    cache.put(ledger.body, "transactions", ledger.signature)

    first = ledger.scan()
    assert not first.pools
    assert first.decode_failures == 1
    assert cache.get("transactions", ledger.signature) is None

    ledger.body = complete
    ledger.requests.clear()
    resumed = ledger.scan()
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests
    assert [row.migration_signature for row in resumed.pools] == [ledger.signature]
    assert not resumed.decode_failures


def test_dec1_migration_time_conflict_is_a_coverage_gap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    # The body predates registration, while the signature index places it inside the window.
    ledger.start += timedelta(seconds=1)
    ledger.index_block_time = int(ledger.start.timestamp()) + 1
    result = ledger.scan()
    assert not result.pools
    assert result.conflicting_block_times == 1
    assert not result.complete

    ledger.index_block_time = ledger.body["blockTime"]
    ledger.requests.clear()
    retried = ledger.scan()
    assert "getSignaturesForAddress" in ledger.methods()
    assert retried.complete
    assert not retried.pools


@pytest.mark.parametrize("boundary", ["start", "end"])
@pytest.mark.parametrize("has_body_time", [True, False])
def test_dec1_outside_slot_time_with_null_index_needs_body_confirmation(
    tmp_path: Path, boundary: str, has_body_time: bool
) -> None:
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    slot = ledger.body["slot"]
    block_time = ledger.body["blockTime"]
    assert slot == DEC1_SLOT
    ledger.end = ledger.start + timedelta(seconds=110)
    ledger.untimed = True
    ledger.slot_times[slot] = block_time - 1 if boundary == "start" else int(ledger.end.timestamp())
    if not has_body_time:
        ledger.body["blockTime"] = None
    if boundary == "end":
        no_op = Ledger(tmp_path, FIXTURE.with_name("pump_migration_no_op.json")).body
        ledger.newer_body = {**no_op, "slot": slot + 1, "blockTime": block_time + 1}

    result = ledger.scan()

    assert not result.complete
    assert not result.pools
    assert result.conflicting_block_times == int(has_body_time)
    assert result.unconfirmed_boundary_slots == int(not has_body_time)
    assert result.monotonicity_fallbacks == int(boundary == "end")
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests
    assert ("getBlockTime", [4]) in ledger.requests
    assert result.reached_start_boundary

    ledger.slot_times[slot] = ledger.body["blockTime"] = block_time
    retried = ledger.scan()
    assert retried.complete
    assert [(row.slot, row.block_time) for row in retried.pools] == [(slot, ledger.start)]


def test_dec1_null_index_time_and_unavailable_slot_time_never_trust_the_body_alone(tmp_path: Path) -> None:
    # Re-audit of fix 5: with no index time and an exhausted getBlockTime, a body time at the exclusive end must not
    # silently exclude a migration that actually happened at the window start.
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    slot = ledger.body["slot"]
    block_time = ledger.body["blockTime"]
    ledger.end = ledger.start + timedelta(seconds=110)
    ledger.untimed = True
    ledger.slot_time_unavailable = True
    ledger.body["blockTime"] = int(ledger.end.timestamp())
    no_op = Ledger(tmp_path, FIXTURE.with_name("pump_migration_no_op.json")).body
    ledger.newer_body = {**no_op, "slot": slot + 1, "blockTime": block_time + 1}

    with pytest.raises(OnchainReadError):
        ledger.scan()

    ledger.slot_time_unavailable = False
    ledger.body["blockTime"] = block_time
    retried = ledger.scan()
    assert retried.complete
    assert [(row.slot, row.block_time) for row in retried.pools] == [(slot, ledger.start)]


@pytest.mark.parametrize("slot_confirmation", ["agree", "disagree", "missing"])
def test_dec1_in_window_index_time_with_null_body_needs_slot_confirmation(
    tmp_path: Path, slot_confirmation: str
) -> None:
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    slot = ledger.body["slot"]
    block_time = ledger.body["blockTime"]
    ledger.start += timedelta(seconds=1)
    ledger.index_block_time = block_time + 1
    ledger.body["blockTime"] = None
    ledger.slot_times[slot] = block_time if slot_confirmation == "disagree" else ledger.index_block_time
    ledger.slot_time_missing = slot_confirmation == "missing"

    result = ledger.scan()

    assert ("getBlockTime", [slot]) in ledger.requests
    assert result.reached_start_boundary
    if slot_confirmation == "agree":
        assert result.complete
        assert [(row.slot, row.block_time) for row in result.pools] == [(slot, ledger.start)]
    else:
        assert not result.complete
        assert not result.pools
        assert result.conflicting_block_times == int(slot_confirmation == "disagree")
        assert result.missing_block_times == int(slot_confirmation == "missing")


@pytest.mark.parametrize("boundary", ["start", "end"])
@pytest.mark.parametrize("has_slot_time", [True, False])
def test_dec1_outside_index_time_must_be_confirmed(tmp_path: Path, boundary: str, has_slot_time: bool) -> None:
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    ledger.start -= timedelta(seconds=1)
    ledger.index_block_time = int(ledger.start.timestamp()) - 1 if boundary == "start" else int(ledger.end.timestamp())
    ledger.slot_time_missing = not has_slot_time
    result = ledger.scan()
    assert result.conflicting_block_times == 1
    assert not result.complete
    expected = [(ledger.signature, ledger.start + timedelta(seconds=1))] if boundary == "end" else []
    assert [(row.migration_signature, row.block_time) for row in result.pools] == expected
    assert ("getBlockTime", [ledger.body["slot"]]) in ledger.requests
    body_reads = ledger.requests.count(("getTransaction", [ledger.signature, TX_CONFIG]))
    assert body_reads == int(boundary == "end" or not has_slot_time)
    assert result.boundary_rpc_calls == 2 + body_reads

    ledger.index_block_time = ledger.body["blockTime"]
    ledger.requests.clear()
    retried = ledger.scan()
    assert retried.complete
    assert [row.migration_signature for row in retried.pools] == [ledger.signature]
    assert ("getBlockTime", [ledger.body["slot"]]) not in ledger.requests


def test_unconfirmed_boundary_keeps_paging_and_reports_a_gap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path, FIXTURE.with_name("pump_migration_dec1.json"))
    ledger.index_block_time = ledger.body["blockTime"] - 1
    ledger.body["blockTime"] = None
    ledger.slot_time_missing = True
    result = ledger.scan()
    assert not result.complete
    assert not result.pools
    assert result.unconfirmed_boundary_slots >= 1
    assert ("getTransaction", [ledger.signature, TX_CONFIG]) in ledger.requests
    assert ledger.methods().count("getSignaturesForAddress") > 1
