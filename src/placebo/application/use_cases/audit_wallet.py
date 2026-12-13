"""Read a budget-limited wallet tape and audit it against an unexpired CoinGecko cohort."""

from asyncio import CancelledError, create_task, shield, to_thread
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import batched
from json import loads
from threading import Event

from placebo.application.ports import WalletAuditTape
from placebo.domain.cohort.model import Cohort
from placebo.domain.errors import CallBudgetExceeded, PlaceboError
from placebo.domain.market.models import Trade, WalletTrade, new_trades
from placebo.domain.universe.migration import WSOL_MINT
from placebo.domain.wallet.audit import (
    METHOD,
    METHOD_VERSION,
    Coverage,
    MatchedRounds,
    WalletEvidence,
    WalletStatistics,
    audit_rounds,
    confirmed_wallet_statistics,
    match_rounds,
    valid_wallet_address,
)

NO_DAILY_COHORT = "No daily cohort is available yet"
MAX_AUDIT_CALLS = 20
WALLET_MINTS_PARAM = "wallet_pool_mints"
_PAGE_SIZE = 300
_POOL_BATCH_SIZE = 50
_TRADE_WINDOW = timedelta(days=30)


@dataclass(frozen=True, slots=True)
class WalletAudit:
    cohort_fingerprint: str
    cohort_start_unix: int
    cohort_end_unix: int
    trades_start_unix: int
    trades_end_unix: int
    coingecko_http_attempts: int
    incomplete_reasons: tuple[str, ...]
    coverage: Coverage
    censored: int
    unmatched_sells: int
    swaps_missing_tokens: int
    evidence: WalletEvidence
    statistics: WalletStatistics
    incomplete: bool
    settled_evidence: WalletEvidence
    settled_statistics: WalletStatistics
    ambiguous_matches: int
    swaps_without_bars: int
    method_version: str = METHOD_VERSION
    method: tuple[str, ...] = METHOD

    def for_k(self, k: int) -> WalletAudit:
        closed, cutoff = confirmed_wallet_statistics(
            self.evidence, self.settled_evidence, k, incomplete=self.incomplete
        )
        return replace(self, statistics=closed, settled_statistics=cutoff)


def validate_wallet_inputs(address: str, k: int) -> None:
    if not valid_wallet_address(address):
        raise ValueError("Enter a base58 Solana wallet address that decodes to 32 bytes.")
    if type(k) is not int or k < 1:
        raise ValueError("K must be a positive integer.")


def _require_real_cohort(cohort: Cohort, now: float) -> None:
    if not cohort.provenance.is_current_coingecko(now):
        raise ValueError(NO_DAILY_COHORT)


async def _read_trades(
    address: str, ports: WalletAuditTape, left: Callable[[], int], start: datetime, end: datetime
) -> tuple[list[WalletTrade], str | None]:
    trades = []
    seen_trades: set[str | Trade] = set()
    seen_cursors: set[str] = set()
    cursor = None
    while left() > 0:
        try:
            page = await ports.wallet_trades(
                address, start=start, end=end, cursor=cursor, per_page=_PAGE_SIZE, include_anomalous=True
            )
        except PlaceboError as error:
            if cursor is None:
                raise
            if isinstance(error, CallBudgetExceeded) or left() <= 0:
                break
            return trades, "CoinGecko could not return a later trade page."
        trades.extend(new_trades((trade for trade in page.items if start <= trade.block_timestamp <= end), seen_trades))
        cursor = page.next_cursor
        if not page.cursor_known or cursor in seen_cursors:
            return trades, "CoinGecko did not confirm the end of pagination."
        if cursor is None:
            return trades, None
        seen_cursors.add(cursor)
    return trades, "The CoinGecko attempt budget ended before the last trade page."


async def _read_mints(
    ports: WalletAuditTape, cohort: Cohort, trades: list[WalletTrade], left: Callable[[], int]
) -> tuple[dict[str, str], bool]:
    candidates = (set(cohort.pool_ids) | set(cohort.provenance.no_trade_pool_ids)) & {
        trade.pool_address for trade in trades if WSOL_MINT in (trade.from_token_address, trade.to_token_address)
    }
    encoded = cohort.provenance.params.get(WALLET_MINTS_PARAM)
    mints: dict[str, str] = {}
    if isinstance(encoded, str):
        recorded = loads(encoded)
        mints.update({pool: recorded[pool] for pool in candidates if pool in recorded})
    for batch in batched(sorted(candidates - mints.keys()), _POOL_BATCH_SIZE, strict=False):
        if left() <= 0:
            break
        try:
            snapshots = await ports.pools_multi("solana", batch)
        except PlaceboError:
            break
        for snapshot in snapshots:
            pool = snapshot.ref
            if pool.network != "solana" or pool.address not in batch or pool.dex_id != "pumpswap":
                continue
            base, quote = pool.base_token_address, pool.quote_token_address
            if base == WSOL_MINT:
                base, quote = quote, base
            if quote == WSOL_MINT and base and base != WSOL_MINT:
                mints[pool.address] = base
    return mints, candidates <= mints.keys()


async def _price(
    cohort: Cohort, matched: MatchedRounds, address: str, clock: Callable[[], float]
) -> tuple[WalletEvidence, WalletEvidence]:
    cancelled = Event()

    def check_cancelled() -> bool:
        _require_real_cohort(cohort, clock())
        return cancelled.is_set()

    def price() -> tuple[WalletEvidence, WalletEvidence]:
        closed = audit_rounds(cohort, matched, address, cancelled=check_cancelled)
        cutoff = closed
        if matched.settlements or matched.ambiguous_open_lots:
            cutoff = audit_rounds(cohort, matched, address, settle_at_cutoff=True, cancelled=check_cancelled)
        return closed, cutoff

    worker = create_task(to_thread(price))
    try:
        return await shield(worker)
    except CancelledError:
        cancelled.set()
        # The public job can expire while the pricing thread is winding down.
        # Keep the caller's worker slot until the thread has actually stopped.
        while not worker.done():
            try:
                await shield(worker)
            except CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()
        raise


async def audit_wallet(  # noqa: PLR0913, PLR0917 - public use-case contract
    address: str, k: int, cohort: Cohort, ports: WalletAuditTape, budget: int, clock: Callable[[], float]
) -> WalletAudit:
    validate_wallet_inputs(address, k)
    now = clock()
    _require_real_cohort(cohort, now)
    if type(budget) is not int or not 1 <= budget <= MAX_AUDIT_CALLS:
        raise ValueError(f"Max calls must be between 1 and {MAX_AUDIT_CALLS}.")
    initial = ports.task_attempts

    def left() -> int:
        return budget - (ports.task_attempts - initial)

    end = datetime.fromtimestamp(int(now), UTC)
    start = end - _TRADE_WINDOW
    with ports.limit_attempts(budget):
        tape, trade_issue = await _read_trades(address, ports, left, start, end)
        _require_real_cohort(cohort, clock())
        mints, have_mints = await _read_mints(ports, cohort, tape, left)
    _require_real_cohort(cohort, clock())
    matched = match_rounds(cohort, tape, mints)
    evidence, settled = await _price(cohort, matched, address, clock)
    issues = []
    if trade_issue is not None:
        issues.append(trade_issue)
    if not have_mints:
        issues.append("The base mint could not be verified for every traded cohort pool.")
    if matched.swaps_missing_tokens or matched.coverage.swaps_missing_sol:
        issues.append("Some returned swaps lacked usable amounts.")
    if matched.swaps_without_bars:
        issues.append("Some returned swaps matched cohort pools without price bars.")
    if matched.coverage.unresolved_swaps:
        issues.append("Some returned swaps could not be classified. Coverage uses known WSOL volume.")
    statistics, settled_statistics = confirmed_wallet_statistics(evidence, settled, k, incomplete=bool(issues))
    _require_real_cohort(cohort, clock())
    return WalletAudit(
        cohort.provenance.fingerprint,
        cohort.t0_unix,
        cohort.t_end_unix,
        int(start.timestamp()),
        int(end.timestamp()),
        ports.task_attempts - initial,
        tuple(issues),
        matched.coverage,
        matched.censored,
        matched.unmatched_sells,
        matched.swaps_missing_tokens,
        evidence,
        statistics,
        bool(issues),
        settled,
        settled_statistics,
        matched.ambiguous_matches,
        matched.swaps_without_bars,
    )
