"""Composition root for wiring infrastructure adapters into application use cases."""

import re
import sqlite3
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import time

import httpx
from pydantic import ValidationError
from solders.signature import Signature

from placebo.application.ports_onchain import CohortMigrationSource, OnchainReadError
from placebo.application.ports_registry import RegistryChain, RegistryTransaction
from placebo.application.use_cases.build_cohort import CohortBuild, CohortWindow, build_cohort
from placebo.application.use_cases.prepare_registration import PreparedRegistration, prepare_registration
from placebo.application.use_cases.probe_data import DEFAULT_PAGE_CAP, probe_data
from placebo.domain.cohort.model import Cohort
from placebo.domain.errors import UpstreamError
from placebo.domain.registry.payload import RegistrationPayload
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, local_cache_path
from placebo.infrastructure.coingecko.client import CoinGeckoClient
from placebo.infrastructure.coingecko.credentials import CredentialGuard
from placebo.infrastructure.coingecko.endpoints import CoinGecko
from placebo.infrastructure.coingecko.scrub import scrub_file, write_fixture
from placebo.infrastructure.settings import Settings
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
from placebo.infrastructure.storage.npz_cohort_store import purge_expired_coingecko_archives, save_cohort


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
    window: CohortWindow, *, max_calls: int, additional_authorities: tuple[str, ...] = ()
) -> CohortBuild:
    async with coingecko(max_calls=max_calls, fresh_snapshots=True) as market:
        with solana_migration_source() as source:
            return await build_cohort(
                source,
                market,
                window,
                is_canonical_pool=is_canonical_pumpswap_ref,
                clock=lambda: datetime.now(UTC),
                additional_authorities=additional_authorities,
            )


def save_built_cohort(cohort: Cohort) -> Path:
    path = local_cache_path(Path(".cache/cohorts") / f"{cohort.provenance.fingerprint}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_cohort(path, cohort)
    return path.relative_to(Path.cwd())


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


def prepare_solana_registration(
    payload: RegistrationPayload, payer: str, chain: RegistryChain, *, reject_duplicates: bool = False
) -> PreparedRegistration:
    return prepare_registration(
        payload, payer, chain, build_unsigned_registration, clock=time, reject_duplicates=reject_duplicates
    )


def purge_cohort_cache(directory: Path) -> int:
    return purge_expired_coingecko_archives(directory)


def prepare_wallet_registration(
    payload: RegistrationPayload, payer: str, *, reject_duplicates: bool = True
) -> PreparedRegistration:
    registration_payer(payer)
    with solana_registry_chain() as chain:
        return prepare_solana_registration(payload, payer, chain, reject_duplicates=reject_duplicates)


def read_solana_registration_transaction(signature: str) -> RegistryTransaction | None:
    Signature.from_string(signature)
    with solana_registry_chain() as chain:
        return chain.get_transaction(signature)
