"""Read and atomically publish aggregate forward evaluations."""

import json
from dataclasses import asdict
from math import isclose
from os import O_RDONLY, close, fsync
from os import open as open_fd
from pathlib import Path
from tempfile import NamedTemporaryFile

from placebo.application.use_cases.build_cohort import (
    COINGECKO_CANDLE_ENDPOINT,
    COINGECKO_LISTING_ENDPOINT,
    COINGECKO_POOL_LOOKUP_ENDPOINT,
    COINGECKO_TRADE_RANGE_ENDPOINT,
)
from placebo.application.use_cases.forward_evaluate import (
    MAX_FORWARD_FALLBACK_STRATA,
    MIN_FORWARD_ATTEMPTS,
    ForwardResult,
    forward_row_status,
    require_publishable_builder,
)
from placebo.domain.cohort.builder import forward_cutoff, forward_grid_start
from placebo.domain.registry.payload import RegistrationPayload, report_cutoff
from placebo.domain.registry.record import RegistrationRecord
from placebo.domain.semantics.version import PLACEBO_B, PLACEBO_COLLISION_LIMIT_PERCENT, PLACEBO_COLLISION_STATUS
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.domain.stats.verdict import Verdict, inconclusive_verdict, verdict
from placebo.interfaces.http.schemas import (
    FORWARD_PUBLICATION_VERSION,
    ForwardPublication,
    ForwardSpecResponse,
    unique_report_fields,
)

_RELATIVE_TOLERANCE = 1e-12
_ALPHA = 0.05
_COLLISION_RATE_LIMIT = PLACEBO_COLLISION_LIMIT_PERCENT / 100


def _document(raw: bytes) -> object:
    document = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_report_fields)
    # JSON escape syntax can decode to a lone surrogate even when the file itself is valid UTF-8.
    json.dumps(document, ensure_ascii=False).encode("utf-8")
    return document


def parse_forward(raw: bytes) -> ForwardPublication:
    """Parse UTF-8 JSON with unique keys, a strict schema and internally consistent rows."""
    result = ForwardPublication.model_validate(_document(raw))
    cohort = result.cohort
    endpoints = cohort.coingecko_endpoints
    migration_count = cohort.pools_with_candles + cohort.no_trade_pools + cohort.coingecko_unindexed_pool_count
    if (
        COINGECKO_LISTING_ENDPOINT not in endpoints
        or (migration_count and COINGECKO_CANDLE_ENDPOINT not in endpoints)
        or (cohort.no_trade_pools and COINGECKO_TRADE_RANGE_ENDPOINT not in endpoints)
        or (cohort.coingecko_unindexed_pool_ids and COINGECKO_POOL_LOOKUP_ENDPOINT not in endpoints)
    ):
        raise ValueError("Forward cohort is missing required CoinGecko endpoints")
    for row in result.specs:
        expected = _row_verdict(row, result.n_trials, result.replicates, cohort.pools_with_candles)
        expected_document = asdict(expected) if result.status == "final" else None
        actual = row.verdict.model_dump() if row.verdict is not None else None
        if actual != expected_document:
            raise ValueError(f"Inconsistent forward verdict for {row.spec_sha256}")
    return result


def _row_verdict(row: ForwardSpecResponse, n_trials: int, replicates: int, pools_with_candles: int) -> Verdict:
    statistics = (row.t_obs, row.realistic_mean_net_return, row.p_value, row.adjusted_p_value, row.collision_rate)
    counts = row.counts
    if row.status == "failed":
        if (
            counts is not None
            or not (row.reason and row.reason.strip())
            or any(value is not None for value in (*statistics, row.sidak_fraction_of_notional, row.collisions))
            or row.unreliable
            or row.low_trades
            or row.fallback_attempts
            or row.fallback_strata
        ):
            raise ValueError("A failed forward row requires a reason only")
        return inconclusive_verdict("The strategy could not be evaluated.")

    if (
        counts is None
        or row.reason is not None
        or counts.decisions > pools_with_candles
        or counts.attempts != counts.filled + counts.unfilled + counts.slippage_rejected
        or counts.decisions != counts.attempts + counts.censored
        or counts.written_off > counts.filled
        or row.status != forward_row_status(decisions=counts.decisions, attempts=counts.attempts, filled=counts.filled)
        or row.low_trades != (counts.attempts < MIN_FORWARD_ATTEMPTS)
    ):
        raise ValueError("Inconsistent forward counts or status")

    adjusted = None
    if counts.attempts:
        if (
            row.t_obs is None
            or row.realistic_mean_net_return is None
            or row.collisions is None
            or row.collision_rate is None
            or row.p_value is None
            or row.adjusted_p_value is None
        ):
            raise ValueError("Uncensored attempts require placebo statistics")
        if not counts.filled and (row.t_obs != 0 or row.realistic_mean_net_return != 0):
            raise ValueError("Forward rows without fills must report zero observed PnL and return")
        if counts.filled and counts.written_off == counts.filled and row.t_obs >= 0:
            raise ValueError("Forward rows with only written-off fills must report negative observed PnL")
        denominator = replicates + 1
        tail_count = round(row.p_value * denominator)
        if not 1 <= tail_count <= denominator or not isclose(
            row.p_value, tail_count / denominator, rel_tol=_RELATIVE_TOLERANCE
        ):
            raise ValueError("Forward p-value is outside the Monte Carlo grid")
        n_draws = counts.attempts * replicates
        adjusted = sidak_adjusted_p_value(row.p_value, n_trials)
        rate = row.collisions / n_draws
        if (
            row.collisions > n_draws
            or not isclose(row.collision_rate, rate, rel_tol=_RELATIVE_TOLERANCE)
            or (row.collision_rate > _COLLISION_RATE_LIMIT) != (rate > _COLLISION_RATE_LIMIT)
            or not isclose(row.adjusted_p_value, adjusted, rel_tol=_RELATIVE_TOLERANCE)
        ):
            raise ValueError("Inconsistent forward probabilities or collision count")
    elif any(value is not None for value in (*statistics, row.sidak_fraction_of_notional)) or row.collisions != 0:
        raise ValueError("No statistics are defined without uncensored attempts")

    unreliable = row.collision_rate is not None and row.collision_rate > _COLLISION_RATE_LIMIT
    if row.unreliable != unreliable:
        raise ValueError("Inconsistent forward reliability flag")
    _validate_fallback(row, counts.attempts)
    return verdict(
        n_attempts=counts.attempts,
        degenerate_null=bool(counts.attempts) and row.sidak_fraction_of_notional is None,
        status=PLACEBO_COLLISION_STATUS if unreliable else None,
        adjusted_significance_unattainable=sidak_adjusted_p_value(1 / (replicates + 1), n_trials) > _ALPHA,
        adjusted_p_value=adjusted,
        t_obs=row.t_obs,
    )


def _validate_fallback(row: ForwardSpecResponse, attempts: int) -> None:
    strata = row.fallback_strata
    shown = sum(s.attempts for s in strata)
    if (
        not shown <= row.fallback_attempts <= attempts
        or (len(strata) < MAX_FORWARD_FALLBACK_STRATA and shown != row.fallback_attempts)
        or len({(s.launch_bucket, s.age) for s in strata}) != len(strata)
        or any(sum(s.tercile_sizes) != s.population_size for s in strata)
    ):
        raise ValueError("Inconsistent forward fallback disclosure")


def matches_registration(
    result: ForwardPublication,
    payload: RegistrationPayload,
    authority: RegistrationRecord,
    committed_specs: dict[str, StrategySpec],
    *,
    now: float,
) -> bool:
    registration = result.registration
    return (
        result.as_of <= now
        and (result.status != "final" or now >= result.report_at)
        and result.batch == payload.batch
        and result.payload_sha256 == authority.memo_hash
        and (registration.signature, registration.slot, registration.block_time)
        == (authority.signature, authority.slot, authority.block_time)
        and (result.report_at, result.t_end, result.n_trials) == (payload.report_at, payload.t_end, payload.n_trials)
        and tuple(sorted(row.spec_sha256 for row in result.specs)) == payload.specs
        and result.provenance.semantics.model_dump() == payload.semantics
        and result.cohort.candle_provider == "coingecko"
        and _valid_snapshot(result)
        and _matches_registered_specs(result, committed_specs)
    )


def _matches_registered_specs(result: ForwardPublication, committed_specs: dict[str, StrategySpec]) -> bool:
    for row in result.specs:
        spec = committed_specs[row.spec_sha256]
        if row.name != spec.name:
            return False
        if row.t_obs is None:
            continue
        expected = row.t_obs / (spec.size.notional_lamports / 1e9)
        if row.realistic_mean_net_return is None or not isclose(
            row.realistic_mean_net_return, expected, rel_tol=_RELATIVE_TOLERANCE
        ):
            return False
    return True


def _valid_snapshot(result: ForwardPublication) -> bool:
    cutoff = forward_cutoff(report_at=result.report_at, as_of=result.as_of)
    start = result.registration.block_time
    cohort = result.cohort
    return (
        not result.provenance.dirty
        and not cohort.builder.dirty
        and not cohort.uncovered_authorities
        and (result.status == "provisional") == cutoff.provisional
        and all((row.verdict is None) == cutoff.provisional for row in result.specs)
        and cohort.t0_unix == forward_grid_start(start)
        and result.t_end == report_cutoff(result.report_at)
        and result.cutoff_unix == cutoff.t_end_unix
        and cohort.t0_unix < result.cutoff_unix <= result.t_end
        and cohort.migration_start_unix == start
        and cohort.migration_end_unix == result.cutoff_unix
    )


def publish_forward(path: Path, result: ForwardResult) -> None:
    from fcntl import LOCK_EX, flock  # noqa: PLC0415

    if result.provenance.dirty:
        raise ValueError("Cannot publish a forward result from a dirty checkout.")
    require_publishable_builder(result.cohort.builder, result.provenance, result.cohort.uncovered_authorities)
    if result.cohort.candle_provider != "coingecko":
        raise ValueError("Cannot publish a forward result without real CoinGecko candles.")
    if result.replicates != PLACEBO_B:
        raise ValueError("Cannot publish a forward result with diagnostic replicates.")
    raw = (
        json.dumps(
            {"kind": "placebo/forward", "version": FORWARD_PUBLICATION_VERSION, **asdict(result)},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("ascii")
        + b"\n"
    )
    current = parse_forward(raw)
    if not _valid_snapshot(current):
        raise ValueError("The forward result has an inconsistent observation window, status, or verdict.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lock the directory so concurrent writers serialize the comparison and atomic replace without a sidecar file.
    directory = open_fd(path.parent, O_RDONLY)
    try:
        flock(directory, LOCK_EX)
        try:
            previous = _previous_window(path.read_bytes(), current.batch)
        except FileNotFoundError:
            previous = None
        if previous is not None:
            if previous[0] == "final" and current.status == "provisional":
                raise ValueError("Cannot replace a final forward result with a provisional result.")
            if current.as_of < previous[1]:
                raise ValueError("Cannot replace a published forward result with an older as_of.")
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as staged:
            staged.write(raw)
            staged.flush()
            fsync(staged.fileno())
            Path(staged.name).replace(path)
    finally:
        close(directory)


def _previous_window(raw: bytes, batch: str) -> tuple[str, int]:
    # Earlier forward publications lack the new cohort provenance and row fields.
    previous = _document(raw)
    if isinstance(previous, dict):
        status, as_of = previous.get("status"), previous.get("as_of")
        if (
            previous.get("kind") == "placebo/forward"
            and previous.get("batch") == batch
            and isinstance(status, str)
            and status in ("final", "provisional")
            and type(as_of) is int
            and as_of >= 0
        ):
            return status, as_of
    raise ValueError("Cannot establish the observation time of the prior forward publication.")
