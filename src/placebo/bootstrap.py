"""Composition root for wiring infrastructure adapters into application use cases."""

import asyncio
import re
import sqlite3
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import time

import httpx
from pydantic import ValidationError
from solders.signature import Signature

from placebo.application.ports_onchain import CohortMigrationSource, OnchainReadError
from placebo.application.ports_registry import RegistryChain, RegistryTransaction
from placebo.application.use_cases.build_cohort import CandleProgress, CohortBuild, CohortWindow, build_cohort
from placebo.application.use_cases.prepare_registration import PreparedRegistration, prepare_registration
from placebo.application.use_cases.probe_data import DEFAULT_PAGE_CAP, probe_data
from placebo.application.use_cases.record_demo import record_demo as record_demo_use_case
from placebo.application.use_cases.run_strategy import JournalAnchorResolver, JournalInput, RunResult, run_strategy
from placebo.domain.cohort.model import Cohort
from placebo.domain.errors import UpstreamError
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.model import StrategySpec
from placebo.infrastructure import git_provenance
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, local_cache_path, purge_responses
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.credentials import CredentialGuard
from placebo.infrastructure.coingecko.endpoints import CoinGecko
from placebo.infrastructure.coingecko.scrub import scrub_file, write_fixture
from placebo.infrastructure.settings import Settings, WalletRegistrationSettings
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

CohortUnavailableError = ArchiveUnavailableError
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


@asynccontextmanager
async def coingecko(
    settings: Settings | None = None,
    *,
    fresh: bool = False,
    max_calls: int | None = None,
    reserve_usage: bool = False,
    fresh_snapshots: bool = False,
) -> AsyncGenerator[CoinGecko]:
    config = Settings() if settings is None else settings
    mode = config.coingecko_cache_mode
    secret = config.coingecko_api_key
    if mode != "replay" and secret is None:
        raise UpstreamError("COINGECKO_API_KEY is required")
    cache_path = Path(".cache/coingecko.sqlite3")
    cache = SQLiteTTLCache(cache_path, ttl_seconds=config.coingecko_cache_ttl_seconds, read_only=mode == "replay")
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
        yield SolanaMigrationSource(rpc, Path(".cache/solana"))


async def run_cohort_build(
    window: CohortWindow,
    *,
    max_calls: int,
    additional_authorities: tuple[str, ...] = (),
    candle_concurrency: int = 1,
    progress: CandleProgress | None = None,
) -> CohortBuild:
    async with coingecko(max_calls=max_calls, fresh_snapshots=not window.forward) as market:
        with solana_migration_source() as source:
            return await build_cohort(
                source,
                market,
                window,
                is_canonical_pool=is_canonical_pumpswap_ref,
                clock=lambda: datetime.now(UTC),
                sleep=asyncio.sleep,
                additional_authorities=additional_authorities,
                check_archive_size=check_projected_archive_size if window.forward else None,
                candle_concurrency=candle_concurrency,
                progress=progress,
                attempt_counter=lambda: market.task_attempts,
            )


def save_built_cohort(cohort: Cohort) -> Path:
    path = local_cache_path(Path(".cache/cohorts") / f"{cohort.provenance.fingerprint}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_cohort(path, cohort)
    return path.relative_to(Path.cwd())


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


def wallet_registration_enabled() -> bool:
    return WalletRegistrationSettings().placebo_wallet_registration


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
