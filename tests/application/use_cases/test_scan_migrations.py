from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from placebo.application.ports_onchain import (
    FinalizedHead,
    MigrationTransaction,
    OnchainReadError,
    SignatureHit,
    TransactionMigrations,
)
from placebo.application.use_cases.scan_migrations import scan_migrations
from placebo.domain.universe.migration import WSOL_MINT, Migration


def at(seconds: int) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


MISSING_SIGNATURE_TIME_SLOT = 8


@dataclass(frozen=True)
class Evidence:
    block_time: datetime | None
    read: Callable[[datetime | None], TransactionMigrations]
    failed: bool | None = False

    def decode(self, block_time: datetime | None) -> TransactionMigrations:
        return self.read(block_time)


class Source:
    rpc_calls = 0

    def __init__(self) -> None:
        self.cursors: list[str | None] = []
        self.reads: list[str] = []
        self.slots: list[int] = []
        self.discarded: list[str] = []

    def discard_signature_pages(self, authority: str) -> None:
        self.discarded.append(authority)

    def finalized_head(self) -> FinalizedHead:
        self.rpc_calls += 1
        return FinalizedHead(12, at(20))

    def withdraw_authority(self) -> str:
        self.rpc_calls += 1
        return "authority"

    def signature_page(
        self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
    ) -> tuple[SignatureHit, ...]:
        assert authority == "authority"
        assert end == at(20)
        assert head == FinalizedHead(12, at(20))
        self.rpc_calls += 1
        self.cursors.append(before)
        match before:
            case None:
                return (
                    SignatureHit("end", 11, at(20)),
                    SignatureHit("duplicate", 10, at(19)),
                    SignatureHit("no-time", 9, None),
                )
            case "no-time":
                return (
                    SignatureHit("no-tx", 8, None),
                    SignatureHit("bad", 7, at(17)),
                    SignatureHit("failed", 6, at(16), failed=True),
                    SignatureHit("start", 5, at(10)),
                )
            case "start":
                return (
                    SignatureHit("same-start-slot", 5, None),
                    SignatureHit("older", 4, at(9)),
                )
            case "older":
                return (
                    SignatureHit("same-older-slot", 4, None),
                    SignatureHit("stop", 3, at(8)),
                )
            case _:
                raise AssertionError(before)

    def discard_transaction_evidence(self, hit: SignatureHit) -> None:
        pass

    def block_time(self, slot: int) -> datetime | None:
        self.rpc_calls += 1
        self.slots.append(slot)
        known = {4: at(9), 6: at(16), MISSING_SIGNATURE_TIME_SLOT: at(18), 10: at(17), 11: at(20), 14: at(21)}
        return known.get(slot)

    def transaction(self, hit: SignatureHit) -> MigrationTransaction | None:
        self.rpc_calls += 1
        self.reads.append(hit.signature)
        if hit.signature == "failed":
            return Evidence(None, TransactionMigrations, failed=True)
        if hit.signature == "no-tx":
            return None
        if hit.signature == "bad":
            return Evidence(at(17), lambda time: TransactionMigrations(time, decode_failures=1, non_wsol_pools=1))
        return Evidence(hit.block_time, lambda time: _pool(hit, time))


def _pool(hit: SignatureHit, block_time: datetime | None) -> TransactionMigrations:
    if block_time is None:
        return TransactionMigrations(None)
    pool = "other" if hit.signature == "same-start-slot" else "canonical"
    migration = Migration(
        pool, "base", WSOL_MINT, hit.signature, hit.slot, block_time, 20, 10, 6, 9, "standard", "migrate", "authority"
    )
    return TransactionMigrations(block_time, (migration,))


@pytest.mark.parametrize("slot_time_error", [False, True])
def test_body_time_alone_cannot_end_the_scan(slot_time_error: bool) -> None:
    untimed_slot = 3

    class ThreeSlots(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            return (
                (
                    SignatureHit("untimed", untimed_slot, None),
                    SignatureHit("migration", 2, at(12)),
                    SignatureHit("old", 1, at(8)),
                )
                if before is None
                else ()
            )

        def block_time(self, slot: int) -> datetime | None:
            if slot == untimed_slot and slot_time_error:
                raise OnchainReadError("slot time unavailable")
            return {1: at(8), untimed_slot: None}[slot]

        def transaction(self, hit: SignatureHit) -> MigrationTransaction:
            self.reads.append(hit.signature)
            body_time = at(9) if hit.signature == "untimed" else hit.block_time
            return Evidence(body_time, lambda time: _pool(hit, time))

    source = ThreeSlots()
    result = scan_migrations(source, at(10), at(20))

    assert source.reads == ["untimed", "migration"]
    assert [row.migration_signature for row in result.pools] == ["migration"]
    assert result.reached_start_boundary
    assert result.unconfirmed_boundary_slots == 1
    assert not result.complete


def test_window_pages_through_boundary_slot_and_reports_gaps() -> None:
    source = Source()
    result = scan_migrations(source, at(10), at(20))

    assert source.cursors == [None, "no-time", "start", "older"]
    assert source.reads == ["duplicate", "no-time", "no-tx", "bad", "failed", "start", "same-start-slot"]
    assert source.slots == [11, 9, 8, 6, 4]
    boundary_checks = 2
    assert result.boundary_rpc_calls == boundary_checks
    assert {row.migration_signature for row in result.pools} == {"start", "same-start-slot"}
    assert result.rpc_calls == 2 + len(source.cursors) + len(source.slots) + len(source.reads)
    assert result.reached_start_boundary
    assert result.uncovered_tail_start is None
    assert result.null_transactions == 1
    assert result.missing_block_times == 1
    assert result.decode_failures == 1
    assert result.non_wsol_pools == 1
    assert result.duplicate_pools == 1


def test_migration_scan_reports_progress_before_finishing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("placebo.application.use_cases.scan_migrations._SCAN_PROGRESS_INTERVAL", 3)
    source = Source()
    updates: list[tuple[datetime | None, int]] = []
    result = scan_migrations(source, at(10), at(20), progress=lambda time, calls: updates.append((time, calls)))

    minimum_updates = 3
    assert len(updates) >= minimum_updates
    assert updates[-1] == (at(9), result.rpc_calls)
    assert updates[0][1] < result.rpc_calls
    assert [calls for _, calls in updates] == sorted({calls for _, calls in updates})
    assert at(10) in (time for time, _ in updates)


@pytest.mark.parametrize("reverse", [True, False])
def test_slot_time_from_sibling_body_is_independent_of_order(reverse: bool) -> None:
    class SameSlot(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            hits = (SignatureHit("untimed-migration", 9, None), SignatureHit("timed-no-op", 9, None))
            return (*(hits[::-1] if reverse else hits), SignatureHit("older", 4, at(9)))

        def transaction(self, hit: SignatureHit) -> MigrationTransaction | None:
            if hit.signature == "untimed-migration":
                return Evidence(None, lambda time: _pool(hit, time))
            return Evidence(at(17), TransactionMigrations)

    result = scan_migrations(SameSlot(), at(10), at(20))
    assert [(row.migration_signature, row.block_time) for row in result.pools] == [("untimed-migration", at(17))]
    assert not result.missing_block_times


def test_additional_authority_and_uncovered_finalized_tail() -> None:
    class Rotated(Source):
        def finalized_head(self) -> FinalizedHead:
            return FinalizedHead(12, at(19))

        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            assert head == FinalizedHead(12, at(19))
            older = SignatureHit("older", 4, at(9))
            if authority == "historical":
                return SignatureHit("migration", 10, at(17)), older
            return (older,)

        def transaction(self, hit: SignatureHit) -> MigrationTransaction | None:
            return Evidence(None, lambda time: _pool(hit, time))

    result = scan_migrations(Rotated(), at(10), at(20), additional_authorities=("historical", "historical"))
    assert [row.migration_signature for row in result.pools] == ["migration"]
    assert result.authorities == ("authority", "historical")
    assert result.uncovered_tail_start == at(19)


def test_each_authority_must_reach_lower_boundary() -> None:
    class IncompleteIndex(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            if authority == "authority":
                return (SignatureHit("older", 4, at(9)),)
            return (SignatureHit("newer", 14, at(21)),)

    source = IncompleteIndex()
    result = scan_migrations(source, at(10), at(20), additional_authorities=("historical",))
    assert not result.reached_start_boundary
    assert result.uncovered_authorities == ("historical",)
    assert source.discarded == ["historical"]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("body_failed", [False, True, None])
def test_conflicting_index_statuses_use_body_in_both_authority_orders(reverse: bool, body_failed: bool | None) -> None:
    class ConflictingIndices(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            older = SignatureHit("older", 4, at(9))
            if authority == "authority":
                return (older,)
            return SignatureHit("conflicted", 10, at(17), failed=authority == "b"), older

        def transaction(self, hit: SignatureHit) -> MigrationTransaction | None:
            self.reads.append(hit.signature)
            if body_failed is None:
                return None
            return Evidence(None, lambda time: _pool(hit, time), failed=body_failed)

    source = ConflictingIndices()
    result = scan_migrations(source, at(10), at(20), additional_authorities=("b", "a") if reverse else ("a", "b"))
    assert [row.migration_signature for row in result.pools] == (["conflicted"] if body_failed is False else [])
    assert result.null_transactions == int(body_failed is None)
    assert source.reads == ["conflicted"]


def test_unknown_time_of_body_confirmed_failure_is_not_counted() -> None:
    class UntimedFailure(Source):
        def signature_page(
            self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
        ) -> tuple[SignatureHit, ...]:
            if before is not None:
                return ()
            return SignatureHit("failed", 6, None, failed=True), SignatureHit("older", 4, at(9))

    source = UntimedFailure()
    result = scan_migrations(source, at(10), at(20))
    assert result.missing_block_times == 0
    assert source.reads == ["failed"]


class NewerTail(Source):
    def __init__(self, count: int, *, include_window: bool = True) -> None:
        super().__init__()
        self.newer_slots = range(100, 100 + count)
        self.times: dict[int, datetime | None] = dict.fromkeys(self.newer_slots, at(21))
        self.times.update({90: at(17), 89: at(16), 80: at(9)})
        hits = [SignatureHit(str(slot), slot, at(21)) for slot in reversed(self.newer_slots)]
        if include_window:
            hits.extend(SignatureHit(str(slot), slot, self.times[slot]) for slot in (90, 89, 80))
        self.hits = tuple(hits)

    def finalized_head(self) -> FinalizedHead:
        self.rpc_calls += 1
        return FinalizedHead(self.newer_slots.stop, at(25))

    def signature_page(
        self, authority: str, before: str | None, *, end: datetime, head: FinalizedHead
    ) -> tuple[SignatureHit, ...]:
        self.rpc_calls += 1
        self.cursors.append(before)
        offset = 0 if before is None else next(i + 1 for i, hit in enumerate(self.hits) if hit.signature == before)
        return self.hits[offset : offset + 50]

    def block_time(self, slot: int) -> datetime | None:
        self.rpc_calls += 1
        self.slots.append(slot)
        return self.times[slot]

    def transaction(self, hit: SignatureHit) -> MigrationTransaction:
        self.rpc_calls += 1
        self.reads.append(hit.signature)
        observed = self.times[hit.slot]
        if hit.slot in self.newer_slots:
            return Evidence(observed, lambda time: _pool(hit, time))
        return Evidence(observed, TransactionMigrations)


@pytest.mark.parametrize("include_window", [True, False])
def test_newer_tail_checks_one_slot_across_multiple_pages(*, include_window: bool) -> None:
    source = NewerTail(500, include_window=include_window)
    report = scan_migrations(source, at(10), at(20))

    expected_checks = [100, 80] if include_window else [100]
    assert source.slots == expected_checks
    assert report.boundary_rpc_calls == len(expected_checks)
    assert not report.conflicting_block_times
    assert report.complete is include_window


def test_newer_tail_recovers_misplaced_in_window_migration() -> None:
    source = NewerTail(100)
    source.times[100] = at(18)
    report = scan_migrations(source, at(10), at(20))

    assert source.slots == [100, 101, 80]
    assert "100" in source.reads
    assert [(pool.slot, pool.block_time) for pool in report.pools] == [(100, at(18))]
    assert report.conflicting_block_times == 1
    assert not report.unconfirmed_boundary_slots
    assert not report.complete


def test_observed_nonmonotonic_times_recheck_previously_inferred_newer_slots() -> None:
    source = NewerTail(7)
    source.times[89] = at(18)
    source.hits = tuple(
        SignatureHit(hit.signature, hit.slot, source.times[hit.slot]) if hit.signature == "89" else hit
        for hit in source.hits
    )
    source.times[104] = at(19)
    report = scan_migrations(source, at(10), at(20))

    assert sorted(source.slots) == [80, *source.newer_slots]
    assert report.monotonicity_fallbacks == 1
    assert [(pool.slot, pool.block_time) for pool in report.pools] == [(104, at(19))]
    assert report.conflicting_block_times == 1


def test_newer_tail_reads_the_body_of_the_slot_that_triggers_fallback() -> None:
    class DisputedBoundary(NewerTail):
        def transaction(self, hit: SignatureHit) -> MigrationTransaction:
            evidence = super().transaction(hit)
            if hit.slot == self.newer_slots.start:
                return Evidence(at(19), evidence.decode)
            return evidence

    source = DisputedBoundary(7)
    triggering_slot = source.newer_slots.start
    source.times[triggering_slot] = at(26)  # Later than the finalized head.
    source.hits = tuple(
        SignatureHit(hit.signature, hit.slot, at(26)) if hit.slot == triggering_slot else hit for hit in source.hits
    )

    report = scan_migrations(source, at(10), at(20))

    assert sorted(source.slots) == [80, *source.newer_slots]
    assert str(triggering_slot) in source.reads
    assert report.monotonicity_fallbacks == 1
    assert report.conflicting_block_times == 1
    assert not report.complete


def test_newer_tail_requires_bodies_when_index_times_disagree() -> None:
    source = NewerTail(7)
    slot = source.newer_slots.start
    split = len(source.newer_slots)
    source.hits = (*source.hits[:split], SignatureHit("conflicting", slot, at(22)), *source.hits[split:])

    report = scan_migrations(source, at(10), at(20))

    assert source.slots == [slot, slot + 1, 80]
    assert source.reads[:2] == [str(slot), "conflicting"]
    assert report.conflicting_block_times == 1
    assert not report.complete


def test_newer_tail_does_not_infer_from_an_unconfirmed_slot() -> None:
    source = NewerTail(100)
    source.times[100] = None
    report = scan_migrations(source, at(10), at(20))

    assert source.slots == [100, 101, 80]
    assert "100" in source.reads
    assert report.unconfirmed_boundary_slots == 1
    assert not report.conflicting_block_times
    assert not report.pools
    assert not report.complete


def test_newer_tail_rejects_migration_when_finalized_slot_and_body_disagree() -> None:
    class DisputedBody(NewerTail):
        def transaction(self, hit: SignatureHit) -> MigrationTransaction:
            evidence = super().transaction(hit)
            if hit.slot == self.newer_slots.start:
                return Evidence(at(19), evidence.decode)
            return evidence

    source = DisputedBody(100)
    source.times[100] = at(18)
    report = scan_migrations(source, at(10), at(20))

    assert source.slots == [100, 101, 80]
    assert "100" in source.reads
    assert report.conflicting_block_times == 1
    assert not report.pools
    assert not report.complete
