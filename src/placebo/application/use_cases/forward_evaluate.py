"""Evaluate every spec in an authoritative registration on its observed forward window."""

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from re import fullmatch
from typing import Literal, cast

from placebo.application.ports_onchain import OnchainReadError
from placebo.application.ports_registry import RegistryChain
from placebo.application.use_cases.build_cohort import CohortBuilder, CohortWindow, ForwardCohortContext
from placebo.application.use_cases.read_registry import read_registry
from placebo.application.use_cases.run_strategy import BuildInfo, BuildInfoReader, LoadedCohort, run_strategy
from placebo.domain.cohort.builder import forward_cutoff, forward_grid_start
from placebo.domain.cohort.model import BAR_SECONDS, CandleProvider
from placebo.domain.errors import ExpiredCoinGeckoArchiveError, PlaceboError
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.registry.record import RegistrationRecord, verify_registration_commitment
from placebo.domain.semantics.version import PLACEBO_B, PLACEBO_COLLISION_STATUS
from placebo.domain.spec.model import StrategySpec
from placebo.domain.stats.verdict import Verdict, inconclusive_verdict, verdict

DEFAULT_MAX_CALLS = 40_000
_INDEXING_LAG_SECONDS = 15 * 60
MIN_FORWARD_ATTEMPTS = 30
MAX_FORWARD_FALLBACK_STRATA = 50

type ForwardRowStatus = Literal["ok", "no_trades", "no_signal", "censored", "failed"]


class ForwardError(ValueError):
    """A forward evaluation could not be completed."""


class ForwardPayloadError(ForwardError):
    """The published payload is invalid."""


class ForwardAuthorityError(ForwardError):
    """The finalized chain does not establish an authoritative registration."""


class ForwardProvenanceError(ForwardError):
    """The committed registration provenance could not be verified."""


class ForwardSemanticsError(ForwardError):
    """The evaluation code does not establish the registered semantics."""


class ForwardTimeError(ForwardError):
    """The requested observation time does not establish a forward window."""


class ForwardEvaluationError(ForwardError):
    """The batch could not finish evaluating its strategies."""


class ForwardCohortError(ForwardError):
    """The forward cohort could not be built or the archive could not be reused."""


@dataclass(frozen=True, slots=True)
class ForwardPorts:
    chain: RegistryChain
    verify_preimages: Callable[[RegistrationPayload], Mapping[str, StrategySpec]]
    build_cohort: Callable[[CohortWindow], Awaitable[LoadedCohort]]
    load_cohort: Callable[[str], LoadedCohort]
    build_info: BuildInfoReader
    clock: Callable[[], float]


@dataclass(frozen=True, slots=True)
class ForwardRegistration:
    signature: str
    slot: int
    block_time: int


@dataclass(frozen=True, slots=True)
class ForwardCohort:
    fingerprint: str
    evaluation_fingerprint: str
    t0_unix: int
    migration_start_unix: int
    migration_end_unix: int
    pools_with_candles: int
    no_trade_pools: int
    coingecko_endpoints: tuple[str, ...]
    candle_provider: CandleProvider
    withdraw_authorities: tuple[str, ...]
    uncovered_authorities: tuple[str, ...]
    builder: CohortBuilder
    coingecko_unindexed_pool_ids: tuple[str, ...] = ()
    coingecko_unindexed_pool_count: int = 0


@dataclass(frozen=True, slots=True)
class ForwardCounts:
    decisions: int
    attempts: int
    filled: int
    unfilled: int
    slippage_rejected: int
    written_off: int
    censored: int


def forward_row_status(*, decisions: int, attempts: int, filled: int) -> ForwardRowStatus:
    if decisions == 0:
        return "no_signal"
    if attempts == 0:
        return "censored"
    return "ok" if filled else "no_trades"


@dataclass(frozen=True, slots=True)
class ForwardFallbackStratum:
    launch_bucket: int
    age: int
    population_size: int
    tercile_sizes: tuple[int, int, int]
    attempts: int


@dataclass(frozen=True, slots=True)
class ForwardSpec:
    spec_sha256: str
    name: str | None
    status: ForwardRowStatus
    reason: str | None = None
    counts: ForwardCounts | None = None
    t_obs: float | None = None
    realistic_mean_net_return: float | None = None
    p_value: float | None = None
    adjusted_p_value: float | None = None
    sidak_fraction_of_notional: float | None = None
    collisions: int | None = None
    collision_rate: float | None = None
    unreliable: bool = False
    low_trades: bool = False
    verdict: Verdict | None = None
    fallback_attempts: int = 0
    fallback_strata: tuple[ForwardFallbackStratum, ...] = ()


@dataclass(frozen=True, slots=True)
class ForwardResult:
    batch: str
    payload_sha256: str
    registration: ForwardRegistration
    as_of: int
    report_at: int
    t_end: int
    cutoff_unix: int
    status: Literal["provisional", "final"]
    n_trials: int
    replicates: int
    cohort: ForwardCohort
    provenance: BuildInfo
    specs: tuple[ForwardSpec, ...]


async def forward_evaluate(  # noqa: PLR0913
    raw: bytes,
    ports: ForwardPorts,
    *,
    as_of: int | None = None,
    cohort_fingerprint: str | None = None,
    for_publication: bool = False,
    additional_authorities: tuple[str, ...] = (),
) -> ForwardResult:
    """Verify chain and source commitments before acquiring data."""
    payload = _payload(raw)
    digest = sha256(raw).hexdigest()
    registration = _registration(ports.chain, payload, digest)
    try:
        if type(registration.block_time) is not int:
            raise ValueError("the authoritative registration must have an integer Unix block time")
        verify_registration_commitment(registration, payload)
        specs = ports.verify_preimages(payload)
        if set(specs) != set(payload.specs):
            raise ValueError("the verified preimages must include every registered spec")
    except (OSError, ValueError, RecursionError) as error:
        raise ForwardProvenanceError(f"Registration provenance could not be verified: {error}") from error

    provenance = _build_info(ports.build_info, payload)
    now = ports.clock()
    observed = int((now - _INDEXING_LAG_SECONDS) // BAR_SECONDS) * BAR_SECONDS if as_of is None else as_of
    if type(observed) is not int or observed > now:
        raise ForwardTimeError("as_of must be integer Unix seconds and cannot be in the future")
    cutoff = forward_cutoff(report_at=payload.report_at, as_of=observed)
    t0 = forward_grid_start(registration.block_time)
    if t0 >= cutoff.t_end_unix:
        raise ForwardTimeError("as_of must allow at least one closed five-minute bar after the forward grid start")
    try:
        datetime.fromtimestamp(payload.report_at, UTC)
        datetime.fromtimestamp(observed, UTC)
        end = datetime.fromtimestamp(cutoff.t_end_unix, UTC)
        context = ForwardCohortContext(
            digest,
            registration.signature,
            CohortBuilder(provenance.git_sha, provenance.dirty, provenance.source_sha256),
        )
        window = CohortWindow(datetime.fromtimestamp(registration.block_time, UTC), end, end, True, context)
    except (OSError, OverflowError, ValueError) as error:
        raise ForwardTimeError("registration and observation bounds must be representable UTC times") from error

    loaded = await _load(ports, window, cohort_fingerprint)
    data = loaded.cohort
    params = data.provenance.params
    builder = _cohort_builder(params)
    uncovered = _authorities(params, "uncovered_authorities")
    scanned = _authorities(params, "withdraw_authorities")
    if cohort_fingerprint is not None and (missing := sorted(set(additional_authorities).difference(scanned))):
        raise ForwardCohortError(f"Reused cohort is missing requested withdraw authorities: {', '.join(missing)}")
    if for_publication:
        require_publishable_builder(builder, provenance, uncovered)
        if not loaded.coingecko_endpoints_complete:
            raise ForwardCohortError("Cannot publish a cohort with incomplete CoinGecko endpoint history. Rebuild it.")
    cohort = ForwardCohort(
        data.provenance.fingerprint,
        data.evaluation_fingerprint,
        t0,
        registration.block_time,
        cutoff.t_end_unix,
        len(data.pool_ids),
        data.provenance.no_trade_pool_count,
        loaded.coingecko_endpoints,
        data.provenance.candle_provider,
        scanned,
        uncovered,
        builder,
        coingecko_unindexed_pool_ids=data.provenance.coingecko_unindexed_pool_ids,
        coingecko_unindexed_pool_count=data.provenance.coingecko_unindexed_pool_count,
    )
    rows = _evaluate_rows(payload, specs, loaded, provenance, ports.clock, provisional=cutoff.provisional)
    return ForwardResult(
        batch=payload.batch,
        payload_sha256=digest,
        registration=ForwardRegistration(registration.signature, registration.slot, registration.block_time),
        as_of=observed,
        report_at=payload.report_at,
        t_end=payload.t_end,
        cutoff_unix=cutoff.t_end_unix,
        status="provisional" if cutoff.provisional else "final",
        n_trials=payload.n_trials,
        replicates=PLACEBO_B,
        cohort=cohort,
        provenance=provenance,
        specs=rows,
    )


def _payload(raw: bytes) -> RegistrationPayload:
    try:
        payload = RegistrationPayload.from_json(raw)
        if raw != payload.canonical_bytes():
            raise ValueError("expected the exact canonical payload bytes")
    except (ValueError, RecursionError) as error:
        raise ForwardPayloadError(f"Invalid published registration payload: {error}") from error
    return payload


def _registration(chain: RegistryChain, payload: RegistrationPayload, digest: str) -> RegistrationRecord:
    try:
        index = read_registry(chain)
    except (OnchainReadError, ValueError) as error:
        raise ForwardAuthorityError(f"Could not read the finalized registry: {error}") from error
    for registration in index.authoritative_records:
        if registration.memo_hash == digest:
            return registration
    raise ForwardAuthorityError(f"No authoritative finalized registration could be established for {payload.batch}.")


def _build_info(reader: BuildInfoReader, payload: RegistrationPayload) -> BuildInfo:
    try:
        info = reader()
    except (OSError, ValueError) as error:
        raise ForwardSemanticsError(f"Could not read this checkout's semantics: {error}") from error
    manifest = asdict(info.semantics)
    differs = sorted(
        key for key in manifest.keys() | payload.semantics.keys() if manifest.get(key) != payload.semantics.get(key)
    )
    if differs:
        fields = ", ".join(differs)
        verb = "differs" if len(differs) == 1 else "differ"
        raise ForwardSemanticsError(
            f"This checkout's {fields} {verb} from the registered semantics. "
            "Check out code with the frozen v1 semantics."
        )
    return info


async def _load(ports: ForwardPorts, window: CohortWindow, fingerprint: str | None) -> LoadedCohort:
    if fingerprint is not None and not fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise ForwardCohortError("Expected a 64-character lowercase hexadecimal cohort fingerprint")
    try:
        loaded = await ports.build_cohort(window) if fingerprint is None else ports.load_cohort(fingerprint)
    except ForwardCohortError:
        raise
    except (OnchainReadError, OSError, PlaceboError, ValueError) as error:
        raise ForwardCohortError(f"Could not acquire the forward cohort: {error}") from error
    data = loaded.cohort
    if data.provenance.synthetic or not data.provenance.is_coingecko:
        raise ForwardCohortError("Forward evaluation requires real CoinGecko candles")
    actual = data.provenance.params
    differs = [
        key
        for key, value in window.forward_params().items()
        if type(actual.get(key)) is not type(value) or actual[key] != value
    ]
    if data.t0_unix != int(window.t0.timestamp()) or data.t_end_unix != int(window.t_end.timestamp()):
        differs.append("candle grid")
    if differs:
        raise ForwardCohortError(f"Cohort does not match the registration and cutoff: {', '.join(differs)}")
    if fingerprint is not None and data.provenance.fingerprint != fingerprint:
        raise ForwardCohortError("Requested cohort fingerprint does not match the archive")
    return loaded


def _cohort_builder(params: Mapping[str, int | float | str]) -> CohortBuilder:
    git_sha = params.get("builder_git_sha")
    source_sha = params.get("builder_source_sha256")
    dirty = params.get("builder_dirty")
    if (
        not isinstance(git_sha, str)
        or not fullmatch(r"[a-f0-9]{40}", git_sha)
        or not isinstance(source_sha, str)
        or not fullmatch(r"[a-f0-9]{64}", source_sha)
        or type(dirty) is not int
        or dirty not in (0, 1)
    ):
        raise ForwardCohortError("Cohort lacks valid builder provenance. Rebuild the forward cohort.")
    return CohortBuilder(git_sha, bool(dirty), source_sha)


def _authorities(params: Mapping[str, int | float | str], key: str) -> tuple[str, ...]:
    raw = params.get(key)
    try:
        authorities = json.loads(raw) if isinstance(raw, str) else None
    except ValueError, RecursionError:
        authorities = None
    if (
        not isinstance(authorities, list)
        or any(type(authority) is not str or not authority.strip() for authority in authorities)
        or (not authorities and key == "withdraw_authorities")
        or len(set(authorities)) != len(authorities)
    ):
        raise ForwardCohortError(f"Cohort lacks valid {key}. Rebuild the forward cohort.")
    return tuple(cast("list[str]", authorities))


def require_publishable_builder(builder: CohortBuilder, evaluator: BuildInfo, uncovered: tuple[str, ...]) -> None:
    if uncovered:
        raise ForwardCohortError(f"Cannot publish with uncovered withdraw authorities: {', '.join(uncovered)}")
    if builder.dirty:
        raise ForwardCohortError("Cannot publish a cohort from a dirty builder. Rebuild from a clean checkout.")
    if builder.source_sha256 != evaluator.source_sha256:
        raise ForwardCohortError(
            "Cannot publish: cohort builder source_sha256 differs from the evaluator. Rebuild with this evaluator."
        )


def _evaluate_rows(  # noqa: PLR0913
    payload: RegistrationPayload,
    specs: Mapping[str, StrategySpec],
    loaded: LoadedCohort,
    provenance: BuildInfo,
    clock: Callable[[], float],
    *,
    provisional: bool,
) -> tuple[ForwardSpec, ...]:
    """Check the archive's 24-hour ceiling before each spec and after the batch."""
    rows = []
    try:
        for spec_hash in payload.specs:
            loaded.cohort.provenance.require_current_coingecko(clock())
            rows.append(
                _evaluate(spec_hash, specs[spec_hash], loaded, provenance, payload.n_trials, provisional=provisional)
            )
        loaded.cohort.provenance.require_current_coingecko(clock())
    except ExpiredCoinGeckoArchiveError as error:
        raise ForwardCohortError(str(error)) from error
    except (Exception, KeyboardInterrupt) as error:
        raise ForwardEvaluationError(f"{payload.batch} evaluation aborted: {type(error).__name__}: {error}") from error
    return tuple(rows)


def _evaluate(  # noqa: PLR0913
    spec_hash: str, spec: StrategySpec, loaded: LoadedCohort, provenance: BuildInfo, n_trials: int, *, provisional: bool
) -> ForwardSpec:
    try:
        result = run_strategy(
            spec,
            loaded.cohort.provenance.fingerprint,
            load_cohort=lambda _: loaded,
            build_info=lambda: provenance,
            replicates=PLACEBO_B,
            verified_n_trials=n_trials,
        )
    except (PlaceboError, ValueError) as error:
        # Invalid strategy inputs or data for this spec may fail independently.
        return ForwardSpec(
            spec_hash,
            spec.name,
            "failed",
            reason=str(error) or type(error).__name__,
            verdict=None if provisional else inconclusive_verdict("The strategy could not be evaluated."),
        )
    placebo = result.placebo
    counts = result.counts
    outcome = (
        None
        if provisional
        else verdict(
            n_attempts=counts.attempts,
            degenerate_null=placebo.degenerate_null,
            status=placebo.status,
            adjusted_significance_unattainable=placebo.adjusted_significance_unattainable,
            adjusted_p_value=placebo.adjusted_p_value,
            t_obs=placebo.t_obs,
        )
    )
    mean = result.ladder.steps[-1].mean_pnl_sol
    fallback = tuple(stratum for stratum in placebo.strata if stratum.used_fallback)
    return ForwardSpec(
        spec_sha256=spec_hash,
        name=spec.name,
        status=forward_row_status(decisions=counts.decisions, attempts=counts.attempts, filled=counts.filled),
        counts=ForwardCounts(
            counts.decisions,
            counts.attempts,
            counts.filled,
            counts.unfilled,
            counts.slippage_rejected,
            counts.written_off,
            counts.censored,
        ),
        t_obs=placebo.t_obs,
        realistic_mean_net_return=None if mean is None else mean / (spec.size.notional_lamports / 1e9),
        p_value=placebo.p_value,
        adjusted_p_value=placebo.adjusted_p_value,
        sidak_fraction_of_notional=placebo.mde.sidak_fraction_of_notional if placebo.mde is not None else None,
        collisions=placebo.collisions,
        collision_rate=placebo.collision_rate,
        unreliable=placebo.status == PLACEBO_COLLISION_STATUS,
        low_trades=counts.attempts < MIN_FORWARD_ATTEMPTS,
        verdict=outcome,
        fallback_attempts=sum(stratum.attempts for stratum in fallback),
        fallback_strata=tuple(
            ForwardFallbackStratum(s.launch_bucket, s.age, s.population_size, s.tercile_sizes, s.attempts)
            for s in fallback[:MAX_FORWARD_FALLBACK_STRATA]
        ),
    )
