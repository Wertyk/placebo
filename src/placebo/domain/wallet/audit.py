"""FIFO wallet rounds and the conditional, pool-matched wallet placebo."""

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from hashlib import sha256
from itertools import groupby
from math import fsum, isfinite
from typing import Final

import numpy as np
from numpy.random import PCG64
from numpy.typing import NDArray

from placebo.domain.cohort.model import BAR_SECONDS, Cohort
from placebo.domain.engine.execution_check import ErrorStatistics
from placebo.domain.engine.outcomes import Status, round_returns_at_bars
from placebo.domain.market.models import WalletTrade
from placebo.domain.semantics.version import PLACEBO_B, PLACEBO_LAUNCH_BUCKET_BARS
from placebo.domain.spec.model import DSL_V1, Condition, Entry, Execution, Exit, Impact, Size, StrategySpec, Universe
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.domain.stats.placebo import PlaceboHistogram, _histogram, _multiply_high, _replicate_means
from placebo.domain.stats.verdict import Verdict, inconclusive_verdict, verdict
from placebo.domain.universe.migration import WSOL_MINT

MIN_LOTS = 10
MIN_COVERAGE = 0.20
MIN_GROUP = 10
GROUP_WARNING = "unreliable: groups too small"
METHOD_VERSION = "placebo/wallet-audit/v2"
_ADDRESS_BYTES = 32
_MAX_ADDRESS_CHARS = 44
_MAX_TOKEN_UNITS = (1 << 64) - 1
_MAX_TOKEN_MAGNITUDE = 19
_ALPHA = 0.05
_BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_EXECUTION_SPEC: Final = StrategySpec(
    DSL_V1,
    Universe("pumpswap_graduates", 1),
    Entry((Condition("age", "gte", 0),)),
    Exit(10_000, 4_000, 1),
    Size(1_000_000_000),
    Execution(125, 1500, Impact("cpmm_pool_open_k"), priority_fee_lamports=1_000_000),
)
EXECUTION_UNVERIFIED = "unverified (fee basis unknown)"
UNREALIZED_REASON = "conclusion depends on unrealized positions"
METHOD = (
    "FIFO within each pool uses the mint's integer base units. Order-dependent buy lots in tied slots "
    "are counted and excluded. Each swap leg uses the next bar's open. The cutoff variant settles any units "
    "still exposed under that model at the last cohort bar's open. "
    "Both variants require observed, tradeable bars throughout each lot.",
    "Each hold models 1 SOL using the S9 to S13 opening-product curve, a 125 bp pool fee, "
    "5,000 base plus 1,000,000 priority lamports per leg, and a 1,500 bp entry slippage limit. "
    "Rejected or unfilled holds return zero.",
    "Each buy lot contributes equal weight. Its return weights exits by their share of that lot's matched "
    "entry SOL, allocated pro rata by integer token units. Fills in the same model bar are combined.",
    "Each replicate redraws one pool per buy lot, with replacement, from its 72-bar launch bucket. "
    "The original pool is eligible. Every exit of a lot uses that pool at its own exit bar. Timing and holds "
    "are fixed, so the comparison measures pool selection conditional on when the wallet traded.",
    "PCG64 seed is the first 8 bytes, big-endian, of SHA-256 over the method version followed by a NUL byte, "
    "the ASCII cohort fingerprint and the SHA-256 bytes of the ASCII wallet address. Each buy lot consumes "
    "one uint64 per replicate in replicate-major order. Lots follow buy order and pools follow cohort row order. "
    "The high 64 bits of word times group size select the pool index.",
    "The statistic is the fsum mean of lot returns. The upper tail counts ties and uses (1 + tail) / (B + 1). "
    "The percentile is the share of placebo means strictly below the observed mean. Šidák adjusts for K "
    "screened wallets and assumes independent tests.",
    "Coverage is the cohort share of known wallet WSOL volume across the requested 30 days, including after "
    "the cohort cutoff. Unclassified swaps still contribute any known WSOL volume and flag the audit incomplete.",
    "Fewer than 10 used buy lots, coverage below 20%, incomplete trade data or any eligible group under 10 pools "
    "makes the verdict inconclusive. A significant closed-lot result requires significant cutoff-settled results "
    "of the same sign and priceable open exposure to support a wallet-wide conclusion.",
    "Execution quality requires a verified fee basis for the wallet tape and is separate from the placebo.",
)


def valid_wallet_address(address: str) -> bool:
    if not _ADDRESS_BYTES <= len(address) <= _MAX_ADDRESS_CHARS:
        return False
    value = 0
    for character in address:
        digit = _BASE58.find(character)
        if digit < 0:
            return False
        value = value * 58 + digit
    leading = len(address) - len(address.lstrip("1"))
    return leading + (value.bit_length() + 7) // 8 == _ADDRESS_BYTES


@dataclass(frozen=True, slots=True)
class Coverage:
    cohort_swaps: int
    total_swaps: int
    cohort_sol: float
    total_sol: float
    share: float
    swaps_missing_sol: int
    unresolved_swaps: int


@dataclass(frozen=True, slots=True)
class Round:
    lot_id: int
    pool: str
    entry_bar: int
    exit_bar: int
    token_units: int
    base_decimals: int

    @property
    def tokens(self) -> Decimal:
        return Decimal(self.token_units).scaleb(-self.base_decimals)


@dataclass(frozen=True, slots=True)
class MatchedRounds:
    rounds: tuple[Round, ...]
    settlements: tuple[Round, ...]
    coverage: Coverage
    censored: int
    unmatched_sells: int
    swaps_missing_tokens: int
    ambiguous_matches: int
    swaps_without_bars: int
    ambiguous_open_lots: int


@dataclass(frozen=True, slots=True)
class _Swap:
    lot_id: int
    bar: int
    units: int
    buy: bool


@dataclass(frozen=True, slots=True)
class _Slot:
    bar: int
    buys: tuple[_Swap, ...]
    sells: tuple[int, ...]

    @property
    def units(self) -> int:
        return sum(buy.units for buy in self.buys)


def _token_units(amount: Decimal | None, decimals: int) -> int:
    if amount is None or not amount.is_finite() or amount <= 0:
        return 0
    if not 0 <= amount.adjusted() + decimals <= _MAX_TOKEN_MAGNITUDE:
        return 0
    with localcontext() as context:
        context.prec = max(context.prec, len(amount.as_tuple().digits))
        scaled = amount.scaleb(decimals)
    return int(scaled) if scaled == scaled.to_integral_value() and scaled <= _MAX_TOKEN_UNITS else 0


def _known_sol(amount: Decimal | None) -> float:
    return float(amount) if amount is not None and isfinite(amount) and amount > 0 else 0.0


def _slot_flows(slots: list[_Slot], cutoff: int, *, buys_first: bool) -> tuple[list[dict[int, int]], int]:
    """Bracket the cumulative FIFO consumption of each unordered block of buys."""
    inventory: deque[tuple[int, int]] = deque()
    exits: list[dict[int, int]] = [defaultdict(int) for _ in slots]
    unmatched = 0
    for index, slot in enumerate(slots):
        if buys_first and slot.buys:
            inventory.append((index, slot.units))
        for sell in slot.sells:
            units = sell
            while units and inventory:
                opened, remaining = inventory.popleft()
                matched = min(units, remaining)
                # The sale consumes tape inventory immediately. Its modeled exit may be beyond the cohort.
                if slot.bar <= cutoff:
                    exits[opened][slot.bar] += matched
                units -= matched
                if remaining > matched:
                    inventory.appendleft((opened, remaining - matched))
            unmatched += units > 0
        if not buys_first and slot.buys:
            inventory.append((index, slot.units))
    return exits, unmatched


@dataclass(frozen=True, slots=True)
class _PoolMatches:
    rounds: tuple[Round, ...]
    settlements: tuple[Round, ...]
    unmatched: int
    ambiguous: int
    ambiguous_open: int


def _match_pool(slots: list[_Slot], pool: str, decimals: int, cutoff: int) -> _PoolMatches:
    early, unmatched = _slot_flows(slots, cutoff, buys_first=True)
    # When a slot is one-sided, its inventory flow is already unique.
    late = _slot_flows(slots, cutoff, buys_first=False)[0] if any(slot.buys and slot.sells for slot in slots) else early
    rounds = []
    settlements = []
    ambiguous = ambiguous_open = 0
    for slot, exits, alternative in zip(slots, early, late, strict=True):
        sold = sum(exits.values())
        # The flow histories bound cumulative units sold. Within an unordered
        # buy batch, each lot is identifiable when all units share one exit
        # or all remain open. Exclude lots whose assignment can vary.
        if exits != alternative or (len(slot.buys) > 1 and exits and (len(exits) != 1 or sold != slot.units)):
            ambiguous += len(slot.buys)
            if sum(alternative.values()) < slot.units:
                ambiguous_open += len(slot.buys)
            continue
        for lot in slot.buys:
            left = lot.units
            for bar, units in exits.items():
                matched = min(units, left)
                rounds.append(Round(lot.lot_id, pool, lot.bar, bar, matched, decimals))
                left -= matched
            if left:
                settlements.append(Round(lot.lot_id, pool, lot.bar, cutoff, left, decimals))
    return _PoolMatches(tuple(rounds), tuple(settlements), unmatched, ambiguous, ambiguous_open)


def match_rounds(cohort: Cohort, trades: Iterable[WalletTrade], base_mints: Mapping[str, str]) -> MatchedRounds:
    decimals = dict(zip(cohort.pool_ids, map(int, cohort.base_decimals), strict=True))
    cohort_pools = set(decimals) | set(cohort.provenance.no_trade_pool_ids)
    slots: dict[str, list[_Slot]] = defaultdict(list)
    cohort_sol: list[float] = []
    all_sol: list[float] = []
    missing_sol = missing_tokens = unresolved = without_bars = 0
    chronological = sorted(
        trades,
        key=lambda trade: (
            trade.block_timestamp,
            trade.block_number,
            trade.pool_address,
            trade.tx_hash,
            trade.upstream_id or "",
        ),
    )
    for _, same_slot in groupby(
        enumerate(chronological), key=lambda item: (item[1].block_timestamp, item[1].block_number)
    ):
        pool_swaps: dict[str, list[_Swap]] = defaultdict(list)
        for lot_id, trade in same_slot:
            source, target = trade.from_token_address, trade.to_token_address
            buy = source == WSOL_MINT
            if buy or target == WSOL_MINT:
                sol = _known_sol(trade.from_token_amount if buy else trade.to_token_amount)
                all_sol.append(sol)
                missing_sol += sol == 0
            else:
                sol = 0.0
            if source in (None, "") or target in (None, "") or (buy and target == WSOL_MINT):
                unresolved += 1
                continue
            pool = trade.pool_address
            base = target if buy else source
            if (not buy and target != WSOL_MINT) or pool not in cohort_pools or base != base_mints.get(pool):
                continue
            cohort_sol.append(sol)
            ts = trade.block_timestamp.timestamp()
            if ts >= cohort.t_end_unix:
                continue
            if pool not in decimals:
                without_bars += 1
                continue
            units = _token_units(trade.to_token_amount if buy else trade.from_token_amount, decimals[pool])
            if not units:
                missing_tokens += 1
                continue
            bar = int((ts - cohort.t0_unix) // BAR_SECONDS) + 1
            pool_swaps[pool].append(_Swap(lot_id, bar, units, buy))
        for pool, swaps in pool_swaps.items():
            slots[pool].append(
                _Slot(
                    swaps[0].bar,
                    tuple(swap for swap in swaps if swap.buy),
                    tuple(sorted(swap.units for swap in swaps if not swap.buy)),
                )
            )

    rounds: list[Round] = []
    settlements: list[Round] = []
    unmatched = ambiguous = ambiguous_open = 0
    for pool, batches in slots.items():
        matched = _match_pool(batches, pool, decimals[pool], cohort.n_global - 1)
        rounds.extend(matched.rounds)
        settlements.extend(matched.settlements)
        unmatched += matched.unmatched
        ambiguous += matched.ambiguous
        ambiguous_open += matched.ambiguous_open
    included, total = fsum(cohort_sol), fsum(all_sol)
    return MatchedRounds(
        tuple(sorted(rounds, key=lambda portion: (portion.exit_bar, portion.lot_id))),
        tuple(settlements),
        Coverage(
            len(cohort_sol), len(all_sol), included, total, included / total if total else 0.0, missing_sol, unresolved
        ),
        len(settlements),
        unmatched,
        missing_tokens,
        ambiguous,
        without_bars,
        ambiguous_open,
    )


@dataclass(frozen=True, slots=True)
class WalletEvidence:
    t_obs: float | None
    used: int
    excluded: int
    slippage_rejected: int
    unfilled: int
    small_groups: int
    small_group_share: float | None
    status: str | None
    coverage: float
    replicates: int
    seed: str
    tail: int | None
    percentile: float | None
    degenerate_null: bool
    histogram: PlaceboHistogram
    execution_samples: int
    execution_quality: ErrorStatistics | None
    execution_status: str
    unpriced_settlements: int


@dataclass(frozen=True, slots=True)
class WalletStatistics:
    k: int
    p_value: float | None
    adjusted_p_value: float | None
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class _Group:
    rows: NDArray[np.intp]
    returns: NDArray[np.float64]
    statuses: NDArray[np.uint8]


def _group(cohort: Cohort, missing: NDArray[np.int32], bucket_rows: NDArray[np.intp], entry: int, exit: int) -> _Group:
    starts = cohort.g0[bucket_rows]
    end = exit - starts
    start = entry - starts
    inside = (start >= 0) & (end < cohort.n_bars[bucket_rows])
    rows, start, end = bucket_rows[inside], start[inside], end[inside]
    gaps = missing[rows, end] - np.where(start > 0, missing[rows, np.maximum(start - 1, 0)], 0)
    active = gaps == 0
    rows = rows[active]
    returns, status = round_returns_at_bars(_EXECUTION_SPEC, cohort, rows, start[active], end[active])
    return _Group(rows, returns, status)


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("Wallet pricing cancelled")


def _sample(
    groups: list[NDArray[np.float64]], replicates: int, seed: int, cancelled: Callable[[], bool] | None
) -> tuple[float, ...]:
    rng = PCG64(seed)
    sizes = np.asarray([len(group) for group in groups], dtype=np.uint64)
    means = []
    for start in range(0, replicates, 128):
        _check_cancelled(cancelled)
        words = rng.random_raw((min(128, replicates - start), len(groups)))
        indices = _multiply_high(words, sizes)
        returns = np.column_stack([group[indices[:, i]] for i, group in enumerate(groups)])
        means.extend(_replicate_means(returns))
    return tuple(means)


@dataclass(frozen=True, slots=True)
class _PricedLot:
    group: _Group
    position: int
    rejected: bool
    unfilled: bool


def _price_lot(row: int, exits: Mapping[int, int], groups: Mapping[int, _Group]) -> _PricedLot | None:
    group = groups[max(exits)]
    position = int(group.rows.searchsorted(row))
    if position == len(group.rows) or group.rows[position] != row:
        return None
    if len(exits) == 1:
        return _PricedLot(
            group,
            position,
            bool(group.statuses[position] == Status.SLIPPAGE_REJECTED),
            bool(group.statuses[position] == Status.UNFILLED),
        )

    # The longest interval is the intersection of eligibility across every exit.
    units = sum(exits.values())
    weighted = []
    rejected = unfilled = False
    for bar, amount in sorted(exits.items()):
        leg = groups[bar]
        take = leg.rows.searchsorted(group.rows)
        weighted.append(leg.returns[take] * (amount / units))
        rejected |= bool(leg.statuses[take[position]] == Status.SLIPPAGE_REJECTED)
        unfilled |= bool(leg.statuses[take[position]] == Status.UNFILLED)
    returns = np.fromiter((fsum(values) for values in zip(*weighted, strict=True)), dtype=np.float64)
    return _PricedLot(_Group(group.rows, returns, group.statuses), position, rejected, unfilled)


def audit_rounds(  # noqa: PLR0913 - replication and settlement are independent controls
    cohort: Cohort,
    matched: MatchedRounds,
    address: str,
    *,
    replicates: int = PLACEBO_B,
    settle_at_cutoff: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> WalletEvidence:
    if not 1 <= replicates <= PLACEBO_B:
        raise ValueError("Invalid wallet placebo replicate count")
    _check_cancelled(cancelled)
    seed = sha256(
        METHOD_VERSION.encode("ascii")
        + b"\0"
        + cohort.provenance.fingerprint.encode("ascii")
        + sha256(address.encode("ascii")).digest()
    ).digest()[:8]
    pool_rows = {pool: row for row, pool in enumerate(cohort.pool_ids)}
    buckets = cohort.g0 // PLACEBO_LAUNCH_BUCKET_BARS
    bucket_rows = {int(bucket): np.flatnonzero(buckets == bucket) for bucket in np.unique(buckets)}
    settlements = frozenset(portion.lot_id for portion in matched.settlements) if settle_at_cutoff else frozenset()
    portions = matched.rounds + matched.settlements if settle_at_cutoff else matched.rounds
    missing = np.cumsum(~cohort.tradeable, axis=1, dtype=np.int32) if portions else np.empty((0, 0), np.int32)
    groups: dict[tuple[int, int, int], _Group] = {}
    observed, choices = [], []
    rejected = unfilled = small = excluded = 0
    unpriced = matched.ambiguous_open_lots if settle_at_cutoff else 0
    lot_order = sorted(portions, key=lambda portion: portion.lot_id)
    for lot_id, lot in groupby(lot_order, key=lambda portion: portion.lot_id):
        _check_cancelled(cancelled)
        portions_for_lot = tuple(lot)
        first = portions_for_lot[0]
        row = pool_rows[first.pool]
        exits: dict[int, int] = {}
        for portion in portions_for_lot:
            exits[portion.exit_bar] = exits.get(portion.exit_bar, 0) + portion.token_units
        entry = first.entry_bar
        priced = None
        if int(cohort.g0[row]) <= entry <= min(exits) <= max(exits) < cohort.n_global:
            bucket = int(buckets[row])
            lot_groups = {}
            for bar in exits:
                key = (bucket, entry, bar)
                if key not in groups:
                    _check_cancelled(cancelled)
                    groups[key] = _group(cohort, missing, bucket_rows[bucket], entry, bar)
                lot_groups[bar] = groups[key]
            priced = _price_lot(row, exits, lot_groups)
        if priced is None:
            excluded += 1
            unpriced += lot_id in settlements
            continue
        observed.append(float(priced.group.returns[priced.position]))
        choices.append(priced.group.returns)
        rejected += priced.rejected
        unfilled += priced.unfilled
        small += len(priced.group.rows) < MIN_GROUP

    used = len(observed)
    t_obs = fsum(observed) / used if used else None
    means = _sample(choices, replicates, int.from_bytes(seed, "big"), cancelled) if used else ()
    tail = sum(mean >= t_obs for mean in means) if t_obs is not None else None
    return WalletEvidence(
        t_obs,
        used,
        excluded,
        rejected,
        unfilled,
        small,
        small / used if used else None,
        GROUP_WARNING if small else None,
        matched.coverage.share,
        replicates,
        seed.hex(),
        tail,
        (replicates - tail) / replicates if tail is not None else None,
        bool(means) and min(means) == max(means),
        _histogram(means) if means else PlaceboHistogram((), ()),
        0,
        None,
        EXECUTION_UNVERIFIED,
        unpriced,
    )


def wallet_statistics(evidence: WalletEvidence, k: int, *, incomplete: bool = False) -> WalletStatistics:
    if type(k) is not int or k < 1:
        raise ValueError("K must be a positive integer.")
    p = (1 + evidence.tail) / (evidence.replicates + 1) if evidence.tail is not None else None
    # Above this K even the smallest supported positive p adjusts to exactly 1 in binary64.
    trials = min(k, 1_000_000_000)
    adjusted = sidak_adjusted_p_value(p, trials) if p is not None else None
    resolution = sidak_adjusted_p_value(1 / (evidence.replicates + 1), trials)
    reasons = []
    if incomplete:
        reasons.append("Wallet trades or pool metadata are incomplete.")
    if evidence.used < MIN_LOTS:
        reasons.append("Too few independent buy lots (at least 10 are required).")
    if evidence.coverage < MIN_COVERAGE:
        reasons.append("Coverage is below 20%.")
    if evidence.status == GROUP_WARNING:
        reasons.append("Eligible placebo groups are too small.")
    if reasons:
        decision = inconclusive_verdict(" ".join(reasons))
    else:
        decision = verdict(
            n_attempts=evidence.used,
            degenerate_null=evidence.degenerate_null,
            status=evidence.status,
            adjusted_significance_unattainable=resolution > _ALPHA,
            adjusted_p_value=adjusted,
            t_obs=evidence.t_obs,
        )
    if decision.status == "beats_placebo_unprofitable":
        decision = replace(decision, text=decision.text.replace("The strategy", "The wallet", 1))
    return WalletStatistics(k, p, adjusted, decision)


def confirmed_wallet_statistics(
    evidence: WalletEvidence, settled: WalletEvidence, k: int, *, incomplete: bool
) -> tuple[WalletStatistics, WalletStatistics]:
    closed = wallet_statistics(evidence, k, incomplete=incomplete)
    cutoff = wallet_statistics(settled, k, incomplete=incomplete)
    if settled.unpriced_settlements:
        cutoff = replace(cutoff, verdict=inconclusive_verdict("Some open positions could not be priced at cutoff."))
    rejecting = {"edge_survives_placebo", "beats_placebo_unprofitable"}
    if closed.verdict.status in rejecting and (
        cutoff.verdict.status != closed.verdict.status
        or evidence.t_obs is None
        or settled.t_obs is None
        or (evidence.t_obs > 0) - (evidence.t_obs < 0) != (settled.t_obs > 0) - (settled.t_obs < 0)
    ):
        closed = replace(closed, verdict=inconclusive_verdict(UNREALIZED_REASON))
    return closed, cutoff
