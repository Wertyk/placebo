"""Composition root for wiring infrastructure adapters into application use cases."""

import asyncio
import logging
import re
import sqlite3
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from functools import partial
from os import getenv
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time

import httpx
from pydantic import ValidationError
from solders.signature import Signature

from placebo.application.ports_onchain import CohortMigrationSource, OnchainReadError
from placebo.application.ports_registry import RegistryChain, RegistryTransaction
from placebo.application.use_cases.audit_wallet import MAX_AUDIT_CALLS, NO_DAILY_COHORT, WalletAudit, audit_wallet
from placebo.application.use_cases.build_cohort import CandleProgress, CohortBuild, CohortWindow, build_cohort
from placebo.application.use_cases.check_execution import ExecutionCheck, check_execution
from placebo.application.use_cases.prepare_registration import PreparedRegistration, prepare_registration
from placebo.application.use_cases.probe_data import DEFAULT_PAGE_CAP, probe_data
from placebo.application.use_cases.record_demo import record_demo as record_demo_use_case
from placebo.application.use_cases.refresh_cohort import (
    RefreshPolicy,
    RefreshState,
    purge_expired,
    purge_periodically,
    refresh_cohort,
)
from placebo.application.use_cases.run_strategy import (
    JournalAnchorResolver,
    JournalInput,
    RunProvenance,
    RunResult,
    run_strategy,
    unjournaled_run_provenance,
)
from placebo.application.use_cases.scan_migrations import ScanProgress
from placebo.domain.cohort.model import Cohort
from placebo.domain.errors import UpstreamError
from placebo.domain.market.models import ApiUsageSnapshot
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.model import StrategySpec
from placebo.infrastructure import git_provenance
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, local_cache_path, purge_responses
from placebo.infrastructure.cache.sqlite_ttl import cache_directory as configured_cache_directory
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.credentials import CredentialGuard
from placebo.infrastructure.coingecko.endpoints import CoinGecko
from placebo.infrastructure.coingecko.scrub import scrub_file, write_fixture
from placebo.infrastructure.settings import (
    CohortRefreshSettings,
    Settings,
    SolanaCacheSettings,
    WalletAuditSettings,
    WalletRegistrationSettings,
)
from placebo.infrastructure.solana.buy_evidence import SolanaBuyEvidence
from placebo.infrastructure.solana.cache import prune_solana_cache
from placebo.infrastructure.solana.decode import is_canonical_pumpswap_ref
from placebo.infrastructure.solana.migrations import SolanaMigrationSource
from placebo.infrastructure.solana.registry_adapter import SolanaRegistryChain
from placebo.infrastructure.solana.rpc import SolanaRpc
from placebo.infrastructure.solana.settings import SolanaSettings, SolanaSigningSettings
from placebo.infrastructure.solana.tx_builder import (
    LocalRegistrationSigner,
    build_unsigned_registration,
    registration_payer,
)
from placebo.infrastructure.storage.cohort_refresh_state import CohortRefreshStorage
from placebo.infrastructure.storage.evidence_json import write_evidence_json
from placebo.infrastructure.storage.npz_cohort_store import (
    check_projected_archive_size,
    purge_coingecko_archives,
    save_cohort,
)
from placebo.infrastructure.storage.run_cohort_loader import (
    CohortSummary,
    load_run_cohort,
)
from placebo.infrastructure.storage.run_cohort_loader import (
    CohortUnavailableError as ArchiveUnavailableError,
)
from placebo.infrastructure.storage.run_cohort_loader import (
    describe_run_cohort as describe_archive,
)
from placebo.infrastructure.storage.run_cohort_loader import (
    read_cohort_summaries as summarize_archives,
)
from placebo.infrastructure.storage.wallet_audit_quota import WalletAuditQuota
from placebo.infrastructure.storage.wallet_audit_quota import WalletQuotaError as AuditQuotaExceeded

CohortUnavailableError = ArchiveUnavailableError
WalletQuotaError = AuditQuotaExceeded
describe_run_cohort = describe_archive
GitCommitUnavailableError = git_provenance.GitCommitUnavailableError
read_build_info = git_provenance.read_build_info
read_forward_build_info = git_provenance.read_forward_build_info
committed_source_digest = git_provenance.committed_source_digest
canonicalizer_digest = git_provenance.canonicalizer_digest
committed_json_blobs = git_provenance.committed_json_blobs
frozen_manifest = git_provenance.frozen_manifest
registered_payload_blobs = git_provenance.registered_payload_blobs
require_publishable_path = git_provenance.require_publishable_path
cache_directory = configured_cache_directory
_LOG = logging.getLogger(__name__)


@asynccontextmanager
async def coingecko(  # noqa: PLR0913
    settings: Settings | None = None,
    *,
    fresh: bool = False,
    max_calls: int | None = None,
    reserve_usage: bool = False,
    fresh_snapshots: bool = False,
    cache_responses: bool = True,
    before_attempt: Callable[[], Callable[[], None] | None] | None = None,
) -> AsyncGenerator[CoinGecko]:
    config = Settings() if settings is None else settings
    mode = config.coingecko_cache_mode
    secret = config.coingecko_api_key
    if mode != "replay" and secret is None:
        raise UpstreamError("COINGECKO_API_KEY is required")
    cache = (
        SQLiteTTLCache(
            cache_directory() / "coingecko.sqlite3",
            ttl_seconds=config.coingecko_cache_ttl_seconds,
            read_only=mode == "replay",
        )
        if cache_responses
        else None
    )
    async with CoinGeckoClient(
        secret,
        rpm=config.coingecko_rpm,
        timeout_seconds=config.coingecko_timeout_seconds,
        max_attempts=config.coingecko_max_attempts,
        cache=cache,
        mode=mode,
        fresh=fresh,
        max_calls=max_calls,
        reserve_usage=reserve_usage,
        before_attempt=before_attempt,
    ) as client:
        yield CoinGecko(client, fresh_snapshots=fresh_snapshots)


def scrub_recording(source: Path, destination: Path, *, request_key: str | None = None) -> None:
    config = Settings()
    credential = CredentialGuard(config.coingecko_api_key)
    if request_key is None:
        scrub_file(source, destination, credential=credential)
        return
    source = local_cache_path(source)
    if re.fullmatch(r"[a-f0-9]{64}", request_key) is None:
        raise UpstreamError("Invalid SQLite recording key")
    if source.resolve() in {destination.resolve(), destination.with_suffix(".denylist").resolve()}:
        raise UpstreamError("Use a separate output path for the scrubbed fixture")
    cache = SQLiteTTLCache(source, ttl_seconds=config.coingecko_cache_ttl_seconds, read_only=True)
    try:
        payload = cache.get(request_key)
    except sqlite3.Error:
        payload = None
    if payload is None:
        raise UpstreamError("SQLite recording missing or expired")
    write_fixture(payload, destination, credential=credential)


async def run_probe(max_calls: int, *, page_cap: int = DEFAULT_PAGE_CAP) -> str:
    config = Settings()
    if config.coingecko_cache_mode == "replay":
        raise UpstreamError("The data probe requires live or record mode")
    async with coingecko(config, fresh=True, max_calls=max_calls, reserve_usage=True) as adapter:
        report = await probe_data(
            adapter, adapter, adapter, max_calls=max_calls, page_cap=page_cap, http_attempts=lambda: adapter.attempts
        )
    if CredentialGuard(config.coingecko_api_key).contains(report):
        raise UpstreamError("Refusing to write a report containing a credential")
    return report


@contextmanager
def solana_migration_source() -> Generator[CohortMigrationSource]:
    settings = SolanaSettings()
    with httpx.Client(timeout=30) as client:
        rpc = SolanaRpc(client, settings.rpc_url.get_secret_value(), min_interval=settings.rpc_min_interval_seconds)
        yield SolanaMigrationSource(rpc, cache_directory() / "solana")


async def run_cohort_build(  # noqa: PLR0913
    window: CohortWindow,
    *,
    max_calls: int,
    additional_authorities: tuple[str, ...] = (),
    candle_concurrency: int = 1,
    progress: CandleProgress | None = None,
    scan_progress: ScanProgress | None = None,
    daily_refresh: bool = False,
) -> CohortBuild:
    started = monotonic()
    async with coingecko(max_calls=max_calls, fresh=daily_refresh, fresh_snapshots=not window.forward) as market:
        with solana_migration_source() as source:
            attempts: dict[str, int] = {}
            result = None
            try:
                result = await build_cohort(
                    source,
                    market,
                    window,
                    is_canonical_pool=is_canonical_pumpswap_ref,
                    clock=lambda: datetime.now(UTC),
                    sleep=asyncio.sleep,
                    additional_authorities=additional_authorities,
                    check_archive_size=check_projected_archive_size if window.forward or daily_refresh else None,
                    candle_concurrency=candle_concurrency,
                    progress=progress,
                    scan_progress=scan_progress,
                    attempt_counter=lambda: market.task_attempts,
                    endpoint_attempts=attempts,
                    include_wallet_mints=daily_refresh,
                )
                return result
            finally:
                if daily_refresh:
                    _LOG.info(
                        "Cohort build counts: HTTP attempts=%d by endpoint=%s, "
                        "RPC attempts=%d, pools=%s, duration=%.1fs",
                        market.attempts,
                        dict(sorted(attempts.items())),
                        source.rpc_calls,
                        len(result.report.scan.pools) if result is not None else "unknown",
                        monotonic() - started,
                    )


def save_built_cohort(cohort: Cohort) -> Path:
    path = local_cache_path(cache_directory() / "cohorts" / f"{cohort.provenance.fingerprint}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_cohort(path, cohort)
    return path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path


class _DailyCohortPorts(CohortRefreshStorage):
    def __init__(self, settings: Settings, directory: Path) -> None:
        super().__init__(directory)
        self._settings = settings

    def newest_origin(self) -> float | None:
        return next(
            (
                row.acquired_at
                for row in read_cohort_summaries(self._directory / "cohorts", clock=time)
                if row.label == "real"
            ),
            None,
        )

    async def api_usage(self) -> ApiUsageSnapshot:
        async with coingecko(self._settings, max_calls=1, reserve_usage=True) as adapter:
            try:
                return await adapter.api_usage()
            finally:
                _LOG.info("Cohort budget check: /key HTTP attempts=%d", adapter.attempts)

    async def build(self, window: CohortWindow, *, max_calls: int) -> CohortBuild:
        return await run_cohort_build(window, max_calls=max_calls, daily_refresh=True, candle_concurrency=8)

    def publish(self, cohort: Cohort) -> None:
        save_built_cohort(cohort)


async def _refresh_daily(policy: RefreshPolicy, ports: _DailyCohortPorts, *, once: bool) -> bool:
    while True:
        with ports.lock():
            state = ports.read_state()
            if state is not None and state.status == "building":
                ports.set_state("failed", time(), "interrupted build")
            outcome = await refresh_cohort(ports, policy, clock=time)
        if once:
            return not outcome.failed
        delay = outcome.check_again_in
        # A separate CLI process can clear a reserve hold while the daemon is running.
        await asyncio.sleep(min(delay, policy.retry_seconds) if outcome.budget_paused else delay)


def _refresh_config(directory: Path) -> tuple[RefreshPolicy, Settings] | None:
    prefix = ""
    try:
        settings = Settings()
        prefix = "PLACEBO_COHORT_"
        policy = CohortRefreshSettings().policy()
    except ValidationError as error:
        fields = [
            (prefix + ".".join(str(part).upper() for part in item["loc"]) if item["loc"] else "cohort window")
            + f" ({item['msg']})"
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        ]
        reason = "invalid settings: " + ", ".join(fields)
    else:
        if settings.coingecko_api_key is not None and settings.coingecko_cache_mode != "replay":
            return policy, settings
        reason = "no key" if settings.coingecko_api_key is None else "replay mode"

    _LOG.warning("Cohort builds disabled: %s", reason)
    storage = CohortRefreshStorage(directory)
    with storage.lock():
        storage.set_state("disabled", time(), reason)
    return None


def _purge_refresh_cache(directory: Path) -> tuple[int, int]:
    try:
        return purge_market_cache(directory)
    finally:
        try:
            config = SolanaCacheSettings()
        except ValidationError:
            _LOG.warning("Invalid Solana cache retention settings; using defaults")
            config = SolanaCacheSettings.model_construct()
        removed = prune_solana_cache(
            directory / "solana", now=time(), max_age_seconds=config.max_age_seconds, max_bytes=config.max_bytes
        )
        level = logging.INFO if removed else logging.DEBUG
        _LOG.log(level, "Solana cache purge: entries=%d", removed)


def read_cohort_refresh_state() -> RefreshState | None:
    return CohortRefreshStorage(cache_directory()).read_state()


def reset_cohort_refresh_budget() -> None:
    storage = CohortRefreshStorage(cache_directory())
    with storage.lock():
        storage.reset_budget()
        state = storage.read_state()
        if state is not None and state.status != "disabled":
            storage.set_state("idle", time())
    _LOG.info("Cohort refresh budget reset")


def run_cohort_refresh(*, once: bool) -> bool:
    directory = cache_directory()
    purge = partial(_purge_refresh_cache, directory)
    if once:
        purged = purge_expired(purge)
        config = _refresh_config(directory)
        if config is None:
            return purged
        policy, settings = config
        refreshed = asyncio.run(_refresh_daily(policy, _DailyCohortPorts(settings, directory), once=True))
        return purged and refreshed
    stopped = Event()
    purger = Thread(
        target=purge_periodically, args=(purge, stopped.wait), kwargs={"clock": monotonic}, name="market-cache-purge"
    )
    purger.start()
    try:
        if (config := _refresh_config(directory)) is not None:
            policy, settings = config
            return asyncio.run(_refresh_daily(policy, _DailyCohortPorts(settings, directory), once=False))
        stopped.wait()
        return True
    finally:
        stopped.set()
        purger.join()


def run_evidence(  # noqa: PLR0913
    spec: StrategySpec,
    cohort: str | int,
    *,
    journal: JournalInput | None = None,
    replicates: int = PLACEBO_B,
    diagnostic: bool = False,
    resolve_journal_anchor: JournalAnchorResolver | None = None,
    record_run: bool = False,
    cohort_dir: Path | None = None,
    clock: Callable[[], float] | None = None,
) -> RunResult:
    return run_strategy(
        spec,
        cohort,
        load_cohort=partial(load_run_cohort, cohort_dir=cohort_dir, clock=clock),
        build_info=git_provenance.read_build_info,
        journal=journal,
        replicates=replicates,
        diagnostic=diagnostic,
        resolve_journal_anchor=resolve_journal_anchor,
        record_run=record_run,
    )


def read_cohort_summaries(cohort_dir: Path, *, clock: Callable[[], float] = time) -> tuple[CohortSummary, ...]:
    return summarize_archives(cohort_dir, clock=clock)


def select_wallet_cohort(directory: Path, clock: Callable[[], float], reference: str | None = None) -> CohortSummary:
    for row in read_cohort_summaries(directory, clock=clock):
        if row.label == "real" and (reference is None or row.fingerprint == reference):
            return row
    raise ValueError(NO_DAILY_COHORT)


def _wallet_coingecko_settings() -> Settings:
    try:
        config = Settings()
    except ValidationError:
        raise ValueError("Invalid CoinGecko settings.") from None
    if config.coingecko_api_key is None or config.coingecko_cache_mode == "replay":
        raise ValueError("Wallet audits require live CoinGecko API access.")
    return config


def wallet_audit_quota(directory: Path, clock: Callable[[], float]) -> WalletAuditQuota:
    _wallet_coingecko_settings()
    try:
        return WalletAuditQuota(
            directory,
            clock,
            daily_calls=WalletAuditSettings().daily_calls,
            reserve=CohortRefreshSettings().reserve_calls,
        )
    except ValidationError:
        raise ValueError("Invalid wallet audit quota settings.") from None


async def run_wallet_audit(  # noqa: PLR0913
    address: str,
    k: int,
    reference: str,
    directory: Path,
    clock: Callable[[], float],
    *,
    max_calls: int = MAX_AUDIT_CALLS,
    before_attempt: Callable[[], Callable[[], None] | None] | None = None,
) -> WalletAudit:
    config = _wallet_coingecko_settings()
    cohort = (await asyncio.to_thread(load_run_cohort, reference, cohort_dir=directory, clock=clock)).cohort
    async with coingecko(config, fresh=True, cache_responses=False, before_attempt=before_attempt) as market:
        return await audit_wallet(address, k, cohort, market, max_calls, clock)


async def run_execution_check(  # noqa: PLR0913
    spec: StrategySpec, reference: str, *, sample: int, seed: int, max_calls: int, max_rpc: int
) -> tuple[RunProvenance, ExecutionCheck]:
    build = read_build_info(refresh_status=True)
    if build.dirty:
        raise ValueError("execution check publication requires a clean Git checkout")
    cohort = load_run_cohort(reference).cohort
    identity = unjournaled_run_provenance(cohort, build, spec)
    if identity.label != "real":
        raise ValueError("execution check publication requires a real CoinGecko cohort")
    try:
        config = Settings()
    except ValidationError:
        raise ValueError("invalid CoinGecko settings") from None
    if config.coingecko_cache_mode == "replay":
        raise ValueError("execution check requires live or record CoinGecko access")
    try:
        solana = SolanaSettings()
    except ValidationError:
        raise ValueError("invalid Solana RPC settings") from None
    with httpx.Client(timeout=30) as client:
        rpc = SolanaRpc(
            client,
            solana.rpc_url.get_secret_value(),
            min_interval=solana.rpc_min_interval_seconds,
            max_calls=max_rpc,
        )
        async with coingecko(config, fresh=True, max_calls=max_calls, cache_responses=False) as tape:
            result = await check_execution(spec, cohort, tape, sample, seed, rpc=SolanaBuyEvidence(rpc), clock=time)
    if read_build_info(refresh_status=True) != build:
        raise ValueError("checkout changed during the execution check")
    return identity, result


def record_demo(result: RunResult, path: Path, *, clock: Callable[[], float] = time) -> None:
    record_demo_use_case(result, path, write=write_evidence_json, clock=clock)


@contextmanager
def solana_registry_chain() -> Generator[RegistryChain]:
    try:
        settings = SolanaSettings()
    except ValidationError:
        raise OnchainReadError("Invalid Solana RPC settings") from None
    with httpx.Client(timeout=30) as client:
        rpc = SolanaRpc(client, settings.rpc_url.get_secret_value(), min_interval=settings.rpc_min_interval_seconds)
        chain = SolanaRegistryChain(rpc)
        chain.require_mainnet()
        yield chain


def solana_registration_signer() -> LocalRegistrationSigner:
    path = SolanaSigningSettings().keypair_path
    if path is None:
        raise ValueError("set SOLANA_KEYPAIR_PATH in .env to use a local signing key")
    return LocalRegistrationSigner.from_file(path)


def prepare_solana_registration(  # noqa: PLR0913
    payload: RegistrationPayload,
    payer: str,
    chain: RegistryChain,
    *,
    reject_duplicates: bool = False,
    checked_through: str | None = None,
    clock: Callable[[], float] | None = None,
) -> PreparedRegistration:
    return prepare_registration(
        payload,
        payer,
        chain,
        build_unsigned_registration,
        clock=clock or time,
        reject_duplicates=reject_duplicates,
        checked_through=checked_through,
    )


def purge_cohort_cache(directory: Path, *, all_ages: bool = False) -> int:
    return purge_coingecko_archives(directory, all_ages=all_ages)


def purge_coingecko_response_cache(directory: Path, *, all_ages: bool = False) -> int:
    return purge_responses(directory / "coingecko.sqlite3", all_ages=all_ages)


def purge_market_cache(directory: Path, *, all_ages: bool = False) -> tuple[int, int]:
    return purge_cohort_cache(directory, all_ages=all_ages), purge_coingecko_response_cache(
        directory, all_ages=all_ages
    )


def wallet_registration_enabled() -> bool:
    return WalletRegistrationSettings().placebo_wallet_registration


def wallet_registration_disabled_reason() -> str | None:
    return getenv("PLACEBO_WALLET_REGISTRATION_DISABLED_REASON")


def validate_registration_payer(payer: str) -> None:
    registration_payer(payer)


def prepare_wallet_registration(
    payload: RegistrationPayload,
    payer: str,
    *,
    reject_duplicates: bool = True,
    checked_through: str | None = None,
    clock: Callable[[], float] | None = None,
) -> PreparedRegistration:
    registration_payer(payer)
    with solana_registry_chain() as chain:
        return prepare_solana_registration(
            payload,
            payer,
            chain,
            reject_duplicates=reject_duplicates,
            checked_through=checked_through,
            clock=clock,
        )


def read_solana_registration_transaction(signature: str) -> RegistryTransaction | None:
    Signature.from_string(signature)
    with solana_registry_chain() as chain:
        return chain.get_transaction(signature)
