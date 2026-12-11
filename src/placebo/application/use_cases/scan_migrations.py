"""Enumerate canonical pool openings within a half-open UTC window."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from heapq import merge
from itertools import chain, groupby

from placebo.application.ports_onchain import (
    FinalizedHead,
    MigrationSource,
    MigrationTransaction,
    OnchainReadError,
    SignatureHit,
    TransactionMigrations,
)
from placebo.domain.universe.migration import Migration

_SCAN_PROGRESS_INTERVAL = 500
type ScanProgress = Callable[[datetime | None, int], None]


@dataclass(frozen=True, slots=True)
class MigrationScan:
    pools: tuple[Migration, ...]
    rpc_calls: int
    null_transactions: int
    missing_block_times: int
    decode_failures: int
    non_wsol_pools: int
    duplicate_pools: int
    reached_start_boundary: bool
    authorities: tuple[str, ...]
    uncovered_tail_start: datetime | None
    uncovered_authorities: tuple[str, ...]
    conflicting_block_times: int = 0
    unconfirmed_boundary_slots: int = 0
    boundary_rpc_calls: int = 0
    monotonicity_fallbacks: int = 0
    authority_history_verified: bool = False

    @property
    def complete(self) -> bool:
        return self.reached_start_boundary and not (
            self.uncovered_tail_start is not None
            or self.null_transactions
            or self.missing_block_times
            or self.decode_failures
            or self.conflicting_block_times
            or self.unconfirmed_boundary_slots
        )


@dataclass(slots=True)
class _Coverage:
    pools: dict[str, Migration] = field(default_factory=dict)
    null_transactions: int = 0
    missing_block_times: int = 0
    conflicting_block_times: int = 0
    unconfirmed_boundary_slots: int = 0
    boundary_rpc_calls: int = 0
    monotonicity_fallbacks: int = 0
    decode_failures: int = 0
    non_wsol_pools: int = 0
    duplicate_pools: int = 0
    confirmed_times: list[tuple[int, datetime]] = field(default_factory=list)

    def observe_time(self, slot: int, block_time: datetime | None) -> None:
        if block_time is None or self.monotonicity_fallbacks:
            return
        # Descending slots make the regular scan append. The buffered tail can probe in reverse.
        position = bisect_left(self.confirmed_times, -slot, key=lambda evidence: evidence[0])
        if position < len(self.confirmed_times) and self.confirmed_times[position][0] == -slot:
            return  # Same-slot disagreements are accounted for separately.
        if (position and self.confirmed_times[position - 1][1] < block_time) or (
            position < len(self.confirmed_times) and self.confirmed_times[position][1] > block_time
        ):
            self.monotonicity_fallbacks = 1
        else:
            self.confirmed_times.insert(position, (-slot, block_time))

    def add(self, transaction: TransactionMigrations) -> None:
        self.decode_failures += transaction.decode_failures
        self.non_wsol_pools += transaction.non_wsol_pools
        for pool in transaction.pools:
            previous = self.pools.get(pool.pool_address)
            if previous is not None:
                self.duplicate_pools += 1
                if (previous.slot, previous.migration_signature) <= (pool.slot, pool.migration_signature):
                    continue
            self.pools[pool.pool_address] = pool


@dataclass(slots=True)
class _AuthorityIndex:
    authority: str
    reached_start: bool = False
    discarded: bool = False

    def discard(self, source: MigrationSource) -> None:
        if not self.discarded:
            source.discard_signature_pages(self.authority)
            self.discarded = True


def scan_migrations(
    source: MigrationSource,
    start: datetime,
    end: datetime,
    *,
    additional_authorities: tuple[str, ...] = (),
    progress: ScanProgress | None = None,
) -> MigrationScan:
    """Scan through the whole first slot below start and retain the earliest record per pool."""
    if start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0) or start >= end:
        raise ValueError("use timezone-aware UTC bounds with --from earlier than --to")

    calls_before = source.rpc_calls
    head = source.finalized_head()
    scanned_to = head.block_time
    next_progress = _SCAN_PROGRESS_INTERVAL
    authorities = tuple(dict.fromkeys((source.withdraw_authority(), *additional_authorities)))
    indices = {authority: _AuthorityIndex(authority) for authority in authorities}
    bounds = (start, end)
    signature_streams = (_signature_hits(source, index, bounds, head) for index in indices.values())
    signatures = merge(*signature_streams, key=_slot, reverse=True)
    coverage = _Coverage()
    coverage.observe_time(head.slot, head.block_time)
    buffered: list[tuple[SignatureHit, ...]] = []
    inferred: list[tuple[SignatureHit, ...]] = []
    for _, group in groupby(signatures, _slot):
        attempts = source.rpc_calls - calls_before
        if progress is not None and attempts >= next_progress:
            progress(scanned_to, attempts)
            next_progress = attempts + _SCAN_PROGRESS_INTERVAL
        indexed = tuple((authority, hit) for authority, hit in group if not indices[authority].reached_start)
        if not indexed:
            continue
        hits = tuple(hit for _, hit in indexed)
        if all(hit.block_time is not None and hit.block_time >= end for hit in hits):
            buffered.append(hits)
            continue
        _flush_newer_slots(source, buffered, inferred, bounds, coverage)
        block_time = _scan_slot(source, hits, bounds, coverage)
        if block_time is not None:
            scanned_to = block_time
        if block_time is not None and block_time < start:
            for authority, _ in indexed:
                indices[authority].reached_start = True
            if all(index.reached_start for index in indices.values()):
                break
    _flush_newer_slots(source, buffered, inferred, bounds, coverage)

    uncovered_authorities = tuple(authority for authority, index in indices.items() if not index.reached_start)
    for index in indices.values():
        if not index.reached_start or coverage.conflicting_block_times or coverage.unconfirmed_boundary_slots:
            index.discard(source)

    attempts = source.rpc_calls - calls_before
    if progress is not None:
        progress(scanned_to, attempts)
    return MigrationScan(
        tuple(sorted(coverage.pools.values(), key=lambda pool: (pool.slot, pool.pool_address))),
        attempts,
        coverage.null_transactions,
        coverage.missing_block_times,
        coverage.decode_failures,
        coverage.non_wsol_pools,
        coverage.duplicate_pools,
        not uncovered_authorities,
        authorities,
        max(start, head.block_time or start) if head.block_time is None or head.block_time < end else None,
        uncovered_authorities,
        coverage.conflicting_block_times,
        coverage.unconfirmed_boundary_slots,
        coverage.boundary_rpc_calls,
        coverage.monotonicity_fallbacks,
    )


def _slot(indexed: tuple[str, SignatureHit]) -> int:
    return indexed[1].slot


def _signature_hits(
    source: MigrationSource, index: _AuthorityIndex, bounds: tuple[datetime, datetime], head: FinalizedHead
) -> Iterator[tuple[str, SignatureHit]]:
    start, end = bounds
    before = None
    seen: set[str] = set()
    last_slot: int | None = None
    saw_possible_lower_boundary = False
    try:
        while not index.reached_start:
            page = source.signature_page(index.authority, before, end=end, head=head)
            if not page:
                # The merged iterator may exhaust this index before the caller confirms its last slot.
                if not saw_possible_lower_boundary:
                    index.discard(source)
                return
            cursor = page[-1].signature
            if cursor in seen:
                raise OnchainReadError("signature cursor did not advance")
            for hit in page:
                if hit.signature in seen:
                    continue
                if last_slot is not None and hit.slot > last_slot:
                    raise OnchainReadError("signature pages returned out-of-order slots")
                seen.add(hit.signature)
                last_slot = hit.slot
                saw_possible_lower_boundary |= hit.block_time is not None and hit.block_time < start
                yield index.authority, hit
            before = cursor
    except Exception:
        index.discard(source)
        raise


def _scan_slot(
    source: MigrationSource, hits: tuple[SignatureHit, ...], bounds: tuple[datetime, datetime], coverage: _Coverage
) -> datetime | None:
    start, end = bounds
    if any(hit.block_time is not None and not start <= hit.block_time < end for hit in hits):
        return _confirm_boundary_slot(source, hits, bounds, coverage)

    index_time = _agreed_time(hit.block_time for hit in hits)
    if index_time is not None:
        return _read_slot(source, hits, None, bounds, coverage, index_time=index_time)

    calls_before = source.rpc_calls
    try:
        block_time = source.block_time(hits[0].slot)
    except OnchainReadError:
        # A prospective lower boundary remains a gap even when the finalized time lookup fails.
        try:
            transactions = _slot_transactions(source, hits)
        finally:
            _unconfirmed_boundary(source, hits, coverage)
        body_time = _agreed_time(tx.block_time for tx in transactions.values() if tx is not None)
        if body_time is not None and body_time < start:
            coverage.boundary_rpc_calls += source.rpc_calls - calls_before
            return None
        raise
    coverage.observe_time(hits[0].slot, block_time)
    if block_time is not None and not start <= block_time < end:
        confirmed = _corroborate_boundary_with_bodies(source, hits, block_time, coverage)
        coverage.boundary_rpc_calls += source.rpc_calls - calls_before
        return confirmed
    gaps_before = coverage.unconfirmed_boundary_slots
    result = _read_slot(source, hits, block_time, bounds, coverage)
    if coverage.unconfirmed_boundary_slots > gaps_before:
        coverage.boundary_rpc_calls += source.rpc_calls - calls_before
    return result


def _probe_slot_time(source: MigrationSource, slot: int, coverage: _Coverage) -> datetime | None:
    try:
        block_time = source.block_time(slot)
    except OnchainReadError:
        return None  # The finalized bodies may still be available.
    coverage.observe_time(slot, block_time)
    return block_time


def _flush_newer_slots(
    source: MigrationSource,
    buffered: list[tuple[SignatureHit, ...]],
    inferred: list[tuple[SignatureHit, ...]],
    bounds: tuple[datetime, datetime],
    coverage: _Coverage,
) -> None:
    while buffered:
        block_time = _confirm_boundary_slot(source, buffered.pop(), bounds, coverage, recover_newer=True)
        if block_time is not None and block_time >= bounds[1] and not coverage.monotonicity_fallbacks:
            # Keep the inferred exclusions available in case later evidence disproves slot ordering.
            inferred.extend(buffered)
            buffered.clear()
    if coverage.monotonicity_fallbacks:
        while inferred:
            _confirm_boundary_slot(source, inferred.pop(), bounds, coverage, recover_newer=True)


def _confirm_boundary_slot(
    source: MigrationSource,
    hits: tuple[SignatureHit, ...],
    bounds: tuple[datetime, datetime],
    coverage: _Coverage,
    *,
    recover_newer: bool = False,
) -> datetime | None:
    calls_before = source.rpc_calls
    start, end = bounds
    try:
        fallbacks = coverage.monotonicity_fallbacks
        block_time = _probe_slot_time(source, hits[0].slot, coverage)
        if block_time is not None:
            outside = not start <= block_time < end
            triggered_fallback = coverage.monotonicity_fallbacks != fallbacks
            if outside and (triggered_fallback or _agreed_time(hit.block_time for hit in hits) is None):
                return _corroborate_boundary_with_bodies(source, hits, block_time, coverage)
            if not triggered_fallback and (not recover_newer or outside):
                conflict = _report_index_time_conflicts(source, hits, block_time, coverage)
                if conflict and not recover_newer:
                    return None
                if outside:
                    return block_time
        try:
            return _read_slot(
                source, hits, block_time, bounds, coverage, confirm_time=True, recover_newer=recover_newer
            )
        except OnchainReadError:
            if recover_newer and block_time is not None:
                _report_index_time_conflicts(source, hits, block_time, coverage)
            _unconfirmed_boundary(source, hits, coverage)
            return None
    finally:
        coverage.boundary_rpc_calls += source.rpc_calls - calls_before


def _report_index_time_conflicts(
    source: MigrationSource, hits: tuple[SignatureHit, ...], block_time: datetime, coverage: _Coverage
) -> bool:
    conflicts = {hit.signature: hit for hit in hits if hit.block_time is not None and hit.block_time != block_time}
    coverage.conflicting_block_times += len(conflicts)
    for hit in conflicts.values():
        source.discard_transaction_evidence(hit)
    return bool(conflicts)


def _unconfirmed_boundary(source: MigrationSource, hits: tuple[SignatureHit, ...], coverage: _Coverage) -> None:
    coverage.unconfirmed_boundary_slots += 1
    for hit in {hit.signature: hit for hit in hits}.values():
        source.discard_transaction_evidence(hit)


def _corroborate_boundary_with_bodies(
    source: MigrationSource, hits: tuple[SignatureHit, ...], block_time: datetime, coverage: _Coverage
) -> datetime | None:
    try:
        transactions = _slot_transactions(source, hits)
    except OnchainReadError:
        _unconfirmed_boundary(source, hits, coverage)
        return None
    if _report_slot_time_conflicts(source, hits, block_time, transactions, coverage):
        return None
    if not any(tx is not None and tx.block_time == block_time for tx in transactions.values()):
        _unconfirmed_boundary(source, hits, coverage)
        return None
    return block_time


def _slot_transactions(
    source: MigrationSource, hits: tuple[SignatureHit, ...]
) -> dict[str, MigrationTransaction | None]:
    unique = {hit.signature: hit for hit in hits}
    return {signature: source.transaction(hit) for signature, hit in unique.items()}


def _read_slot(  # noqa: PLR0913
    source: MigrationSource,
    hits: tuple[SignatureHit, ...],
    block_time: datetime | None,
    bounds: tuple[datetime, datetime],
    coverage: _Coverage,
    *,
    index_time: datetime | None = None,
    confirm_time: bool = False,
    recover_newer: bool = False,
) -> datetime | None:
    start, end = bounds
    finalized_time = block_time
    transactions = _slot_transactions(source, hits)
    body_times = {tx.block_time for tx in transactions.values() if tx is not None}
    body_time = _agreed_time(body_times)
    coverage.observe_time(hits[0].slot, body_time)
    if index_time is not None:
        # A slot time can corroborate an index time when bodies omit it.
        block_time = index_time if index_time in body_times else _probe_slot_time(source, hits[0].slot, coverage)
        if block_time is None:
            conflicts = _report_slot_time_conflicts(source, hits, index_time, transactions, coverage)
            _record_slot_migrations(hits, transactions, conflicts, None, coverage, time_unconfirmed=True)
            return None
    if block_time is None and confirm_time:
        block_time = body_time
        if block_time is None:
            _unconfirmed_boundary(source, hits, coverage)
            return None
    conflicts = _report_slot_time_conflicts(source, hits, block_time, transactions, coverage)
    if recover_newer:
        # A wrong upper-bound index time still counts as a gap. Use the finalized time for
        # migrations whose transaction bodies are consistent with it.
        rejected = {
            signature
            for signature, tx in transactions.items()
            if tx is not None and tx.block_time is not None and tx.block_time != block_time
        }
    else:
        rejected = conflicts
    if not recover_newer and (block_time is None or conflicts):
        block_time = _agreed_time(
            chain(
                (hit.block_time for hit in hits if hit.signature not in conflicts),
                (
                    tx.block_time
                    for signature, tx in transactions.items()
                    if signature not in conflicts and tx is not None
                ),
            )
        )
    if (
        block_time is not None
        and block_time < start
        and not (block_time == finalized_time or any(hit.block_time == block_time for hit in hits))
    ):
        _unconfirmed_boundary(source, hits, coverage)
        return None
    if block_time is None or start <= block_time < end:
        _record_slot_migrations(hits, transactions, rejected, block_time, coverage)
    return None if conflicts and not recover_newer else block_time


def _record_slot_migrations(  # noqa: PLR0913
    hits: tuple[SignatureHit, ...],
    transactions: dict[str, MigrationTransaction | None],
    rejected: set[str],
    block_time: datetime | None,
    coverage: _Coverage,
    *,
    time_unconfirmed: bool = False,
) -> None:
    indexed_successes = {hit.signature for hit in hits if not hit.failed}
    for signature, transaction in transactions.items():
        if signature in rejected:
            continue
        status = transaction.failed if transaction is not None else None
        might_succeed = status is False or (status is None and signature in indexed_successes)
        if time_unconfirmed or (block_time is None and might_succeed):
            coverage.missing_block_times += 1
        if status is True and transaction is not None:
            coverage.decode_failures += transaction.decode(block_time).decode_failures
            continue
        if transaction is None:
            coverage.null_transactions += 1
        else:
            coverage.add(transaction.decode(block_time))


def _report_slot_time_conflicts(
    source: MigrationSource,
    hits: tuple[SignatureHit, ...],
    block_time: datetime | None,
    transactions: dict[str, MigrationTransaction | None],
    coverage: _Coverage,
) -> set[str]:
    indexed_times: dict[str, set[datetime]] = defaultdict(set)
    for hit in hits:
        if hit.block_time is not None:
            indexed_times[hit.signature].add(hit.block_time)
    conflicts: set[str] = set()
    for signature, transaction in transactions.items():
        times = indexed_times[signature]
        if block_time is not None:
            times.add(block_time)
        if transaction is not None and transaction.block_time is not None:
            times.add(transaction.block_time)
        if len(times) > 1:
            conflicts.add(signature)
    coverage.conflicting_block_times += len(conflicts)
    for hit in {hit.signature: hit for hit in hits if hit.signature in conflicts}.values():
        source.discard_transaction_evidence(hit)
    return conflicts


def _agreed_time(times: Iterable[datetime | None]) -> datetime | None:
    known = {value for value in times if value is not None}
    return known.pop() if len(known) == 1 else None
