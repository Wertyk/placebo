import asyncio
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Never
from unittest.mock import Mock

import pytest

from placebo.application.ports_registry import MemoV2, RegistrySignature, RegistryTransaction, SystemTransfer
from placebo.application.use_cases import forward_evaluate as forward_use_case
from placebo.application.use_cases import run_strategy as strategy_use_case
from placebo.application.use_cases.build_cohort import (
    COINGECKO_CANDLE_ENDPOINT,
    COINGECKO_LISTING_ENDPOINT,
    COINGECKO_POOL_LOOKUP_ENDPOINT,
    COINGECKO_TRADE_RANGE_ENDPOINT,
    CohortWindow,
)
from placebo.application.use_cases.forward_evaluate import (
    ForwardAuthorityError,
    ForwardCohortError,
    ForwardEvaluationError,
    ForwardPorts,
    ForwardResult,
    ForwardSemanticsError,
    ForwardTimeError,
    forward_evaluate,
)
from placebo.application.use_cases.run_strategy import BuildInfo, LoadedCohort, SemanticsManifest
from placebo.domain.cohort.model import COINGECKO_COHORT_MAX_AGE_SECONDS, Cohort
from placebo.domain.engine.outcomes import OutcomeTable
from placebo.domain.registry.payload import REGISTRY_ACTIVATION_SLOT, REGISTRY_ADDRESS, RegistrationPayload
from placebo.domain.semantics.reference_v1 import ReferenceResult
from placebo.domain.semantics.version import PLACEBO_B
from placebo.domain.spec.canonical import spec_sha256
from placebo.domain.spec.model import Condition, StrategySpec
from placebo.domain.stats.multiple_testing import sidak_adjusted_p_value
from placebo.domain.stats.placebo import PlaceboResult
from placebo.infrastructure.storage.run_cohort_loader import describe_run_cohort
from placebo.infrastructure.synthetic.generator import SyntheticParams, generate_cohort
from placebo.interfaces.spec_input import parse_spec_json

T0 = 1796302800
BLOCK = T0 + 26
T_END = T0 + 60 * 300
REPORT = T_END + 42
NOW = REPORT + 600
N_TRIALS = 54
MANIFEST = SemanticsManifest("placebo/v1", *("a" * 64,) * 5)


class Chain:
    def __init__(self, payload: RegistrationPayload) -> None:
        self.tx = RegistryTransaction(
            "signature",
            REGISTRY_ACTIVATION_SLOT + 1,
            BLOCK,
            "payer",
            (MemoV2(payload.memo(), False), SystemTransfer("payer", REGISTRY_ADDRESS, 0)),
        )
        self.activation = REGISTRY_ACTIVATION_SLOT
        self.empty = False

    def first_available_block(self) -> int:
        return self.activation

    def signatures_for_address(
        self, address: str, *, before: str | None = None, limit: int = 1000
    ) -> tuple[RegistrySignature, ...]:
        if before is not None or self.empty:
            return ()
        return (RegistrySignature(self.tx.signature, self.tx.slot, False, self.tx.block_time, "finalized"),)

    def get_transaction(self, signature: str) -> RegistryTransaction | None:
        return self.tx

    def latest_blockhash(self) -> Never:
        raise AssertionError("read only")

    def send_raw_transaction(self, signed_transaction: bytes) -> Never:
        raise AssertionError("read only")


class Harness:
    def __init__(self) -> None:
        control_path = Path(__file__).resolve().parents[3] / "specs/examples/control.json"
        control = parse_spec_json(control_path.read_bytes())
        control = replace(control, exit=replace(control.exit, max_hold_bars=12))
        no_trades = replace(
            control, name="No entries", entry=replace(control.entry, all=(Condition("vol", "gte", 10**12, n=1),))
        )
        failed = replace(control, name="Broken", size=replace(control.size, notional_lamports=2))
        self.specs = {spec_sha256(spec): spec for spec in (control, no_trades, failed)}
        self.payload = RegistrationPayload(
            "batch-test", tuple(sorted(self.specs)), asdict(MANIFEST), "a" * 40, REPORT, T_END, N_TRIALS, "b" * 64
        )
        self.chain = Chain(self.payload)
        self.info = BuildInfo(MANIFEST, "c" * 40, False, "d" * 64)
        self.now = NOW
        self.market_calls = 0
        self.pools = 30
        self.no_trade_pool_ids: tuple[str, ...] = ()
        self.unindexed_pool_ids: tuple[str, ...] = ()
        self.archive_delta = 0
        self.archive_overrides: dict[str, str | int] = {}
        self.synthetic = False
        self.provider = "coingecko"
        self.builder_sha = self.info.source_sha256
        self.builder_dirty = False

    def preimages(self, payload: RegistrationPayload) -> Mapping[str, StrategySpec]:
        assert payload == self.payload
        return self.specs

    def make_cohort(self, end: int) -> LoadedCohort:
        cohort, _ = generate_cohort(
            SyntheticParams(
                n_pools=self.pools,
                n_global=(end - T0) // 300,
                t0_unix=T0,
                min_pool_bars=1,
                max_pool_bars=1,
                launch_spread=0,
                rug_probability=0,
                volume_sparsity=0,
            ),
            19,
        )
        metadata = replace(
            cohort.provenance,
            fingerprint="",
            synthetic=self.synthetic,
            source="test-market-fixture",
            candle_provider=self.provider,
            acquired_at_unix=float(NOW) if self.provider == "coingecko" else None,
            no_trade_pool_ids=self.no_trade_pool_ids,
            coingecko_unindexed_pool_ids=self.unindexed_pool_ids,
            params={
                "forward": 1,
                "registration_block_time": BLOCK,
                "migration_start_unix": BLOCK,
                "migration_end_unix": end + self.archive_delta,
                "cutoff_unix": end,
                "payload_sha256": self.payload.sha256(),
                "signature": self.chain.tx.signature,
                "builder_git_sha": self.info.git_sha,
                "builder_dirty": int(self.builder_dirty),
                "builder_source_sha256": self.builder_sha,
                "withdraw_authorities": '["authority"]',
                "uncovered_authorities": "[]",
                **self.archive_overrides,
            },
        )
        endpoints = [COINGECKO_CANDLE_ENDPOINT, COINGECKO_LISTING_ENDPOINT]
        if self.no_trade_pool_ids:
            endpoints.append(COINGECKO_TRADE_RANGE_ENDPOINT)
        if self.unindexed_pool_ids:
            endpoints.append(COINGECKO_POOL_LOOKUP_ENDPOINT)
        return LoadedCohort(replace(cohort, provenance=metadata), tuple(sorted(endpoints)))

    async def build(self, window: CohortWindow) -> LoadedCohort:
        self.market_calls += 1
        assert window.forward
        assert int(window.start.timestamp()) == BLOCK
        return self.make_cohort(int(window.t_end.timestamp()))

    def load(self, fingerprint: str) -> LoadedCohort:
        loaded = self.make_cohort(T_END)
        assert fingerprint == loaded.cohort.provenance.fingerprint or self.archive_delta
        return loaded

    def run(
        self, *, as_of: int | None = None, cohort_fingerprint: str | None = None, for_publication: bool = False
    ) -> ForwardResult:
        return asyncio.run(
            forward_evaluate(
                self.payload.canonical_bytes(),
                ForwardPorts(self.chain, self.preimages, self.build, self.load, lambda: self.info, lambda: self.now),
                as_of=as_of,
                cohort_fingerprint=cohort_fingerprint,
                for_publication=for_publication,
            )
        )


def test_forward_cohort_expires_while_awaiting_market(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()
    build = harness.build

    async def delayed_build(window: CohortWindow) -> LoadedCohort:
        loaded = await build(window)
        harness.now = NOW + COINGECKO_COHORT_MAX_AGE_SECONDS + 1
        return loaded

    monkeypatch.setattr(harness, "build", delayed_build)
    with pytest.raises(ForwardCohortError, match="24-hour ceiling"):
        harness.run()


def test_forward_cohort_expires_during_last_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()
    evaluate = Mock(wraps=forward_use_case._evaluate)
    monkeypatch.setattr(forward_use_case, "_evaluate", evaluate)
    deadline = NOW + COINGECKO_COHORT_MAX_AGE_SECONDS

    def clock() -> float:
        return deadline + 1 if evaluate.call_count == len(harness.specs) else deadline - 1

    ports = ForwardPorts(harness.chain, harness.preimages, harness.build, harness.load, lambda: harness.info, clock)
    with pytest.raises(ForwardCohortError, match="24-hour ceiling"):
        asyncio.run(forward_evaluate(harness.payload.canonical_bytes(), ports, as_of=REPORT))
    assert evaluate.call_count == len(harness.specs)


def test_forward_checkout_semantics_guard_precedes_market() -> None:
    harness = Harness()
    harness.info = replace(harness.info, semantics=replace(MANIFEST, reference_sha256="b" * 64))
    with pytest.raises(ForwardSemanticsError, match=r"This checkout's reference_sha256 differs.*frozen v1 semantics"):
        harness.run()
    assert harness.market_calls == 0


@pytest.mark.parametrize("empty", [False, True])
def test_forward_requires_authoritative_finalized_registration(empty: bool) -> None:
    harness = Harness()
    harness.chain.activation += 1
    harness.chain.empty = empty
    with pytest.raises(ForwardAuthorityError, match="authoritative finalized registration"):
        harness.run()
    assert harness.market_calls == 0


@pytest.mark.parametrize(
    ("as_of", "status", "cutoff"),
    [
        (REPORT - 1, "provisional", T_END),
        (REPORT, "final", T_END),
        (NOW, "final", T_END),
        (None, "provisional", (NOW - 900) // 300 * 300),
    ],
)
def test_forward_observation_boundary(as_of: int | None, status: str, cutoff: int) -> None:
    result = Harness().run(as_of=as_of)
    assert result.status == status
    assert result.as_of == (as_of if as_of is not None else cutoff)
    assert result.cutoff_unix == cutoff
    assert result.t_end == T_END
    assert all((row.verdict is None) == (status == "provisional") for row in result.specs)


@pytest.mark.parametrize("as_of", [NOW + 1, T0 + 299])
def test_forward_rejects_future_or_empty_window(as_of: int) -> None:
    harness = Harness()
    with pytest.raises(ForwardTimeError, match=r"future|closed five-minute bar"):
        harness.run(as_of=as_of)
    assert harness.market_calls == 0


def test_forward_archive_requires_exact_migration_bounds() -> None:
    harness = Harness()
    fingerprint = harness.make_cohort(T_END).cohort.provenance.fingerprint
    assert harness.run(as_of=REPORT, cohort_fingerprint=fingerprint).cohort.fingerprint == fingerprint
    harness.archive_delta = 1
    with pytest.raises(ForwardCohortError, match="migration_end_unix"):
        harness.run(as_of=REPORT, cohort_fingerprint=fingerprint)


def test_forward_refuses_publication_with_incomplete_endpoint_history(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()
    archive = harness.make_cohort(T_END).cohort
    loaded = describe_run_cohort(archive)
    assert loaded.coingecko_endpoints == ()
    assert not loaded.coingecko_endpoints_complete
    monkeypatch.setattr(harness, "load", lambda _: loaded)
    fingerprint = archive.provenance.fingerprint
    assert harness.run(as_of=REPORT, cohort_fingerprint=fingerprint).status == "final"
    with pytest.raises(ForwardCohortError, match="incomplete CoinGecko endpoint history"):
        harness.run(as_of=REPORT, cohort_fingerprint=fingerprint, for_publication=True)
    assert harness.market_calls == 0


@pytest.mark.parametrize(("pools", "low_trades"), [(29, True), (30, False)])
def test_forward_reports_all_specs_and_uses_verified_sidak_count(
    pools: int, low_trades: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness()
    harness.pools = pools
    build = strategy_use_case.build

    def selective_failure(spec: StrategySpec, cohort: Cohort) -> OutcomeTable:
        if spec.name == "Broken":
            raise ValueError("invalid test outcome")
        return build(spec, cohort)

    monkeypatch.setattr(strategy_use_case, "build", selective_failure)
    placebo = Mock(wraps=strategy_use_case.placebo_test)
    monkeypatch.setattr(strategy_use_case, "placebo_test", placebo)
    result = harness.run(as_of=REPORT - 1)
    assert tuple(row.spec_sha256 for row in result.specs) == harness.payload.specs
    rows = {row.status: row for row in result.specs}
    assert rows["failed"].reason == "invalid test outcome"
    assert rows["no_signal"].counts is not None
    assert rows["no_signal"].counts.attempts == 0
    assert rows["no_signal"].p_value is None
    control = rows["ok"]
    assert control.counts is not None
    assert control.counts.attempts == pools
    assert control.low_trades == low_trades
    assert result.n_trials == N_TRIALS
    assert {(call.kwargs["n_trials"], call.kwargs["replicates"]) for call in placebo.call_args_list} == {
        (N_TRIALS, PLACEBO_B)
    }
    assert control.p_value is not None
    assert control.adjusted_p_value == sidak_adjusted_p_value(control.p_value, N_TRIALS)
    assert all(row.verdict is None for row in result.specs)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize(("synthetic", "provider"), [(True, "synthetic"), (False, "fixture")])
def test_forward_rejects_non_market_cohort(reuse: bool, synthetic: bool, provider: str) -> None:
    harness = Harness()
    harness.synthetic = synthetic
    harness.provider = provider
    fingerprint = harness.make_cohort(T_END).cohort.provenance.fingerprint if reuse else None
    with pytest.raises(ForwardCohortError, match="real CoinGecko"):
        harness.run(as_of=REPORT, cohort_fingerprint=fingerprint)


@pytest.mark.parametrize("key", ["payload_sha256", "signature"])
def test_forward_reuse_requires_registration_identity(key: str) -> None:
    harness = Harness()
    harness.archive_overrides[key] = "unrelated"
    fingerprint = harness.make_cohort(T_END).cohort.provenance.fingerprint
    with pytest.raises(ForwardCohortError, match=key):
        harness.run(as_of=REPORT, cohort_fingerprint=fingerprint)


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt, RuntimeError])
def test_forward_aborts_on_unexpected_evaluation_failure(
    error: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(strategy_use_case, "build", Mock(side_effect=error("evaluation interrupted")))
    with pytest.raises(ForwardEvaluationError, match="evaluation interrupted"):
        Harness().run(as_of=REPORT)


def test_forward_reports_all_censored_and_empty_signal_rows() -> None:
    harness = Harness()
    result = harness.run(as_of=T0 + 9 * 300)
    censored = next(row for row in result.specs if row.name == "grad-age-6-control")
    no_signal = next(row for row in result.specs if row.name == "No entries")
    assert censored.status == "censored"
    assert censored.counts
    assert censored.counts.decisions == censored.counts.censored == harness.pools
    assert censored.counts.attempts == 0
    assert no_signal.status == "no_signal"


def test_forward_discloses_fallback_attempts_and_strata() -> None:
    harness = Harness()
    harness.pools = 29
    row = next(row for row in harness.run(as_of=REPORT).specs if row.name == "grad-age-6-control")
    assert row.fallback_attempts == harness.pools
    assert len(row.fallback_strata) == 1
    assert row.fallback_strata[0].population_size == harness.pools
    assert row.fallback_strata[0].tercile_sizes == (10, 10, 9)


def test_forward_caps_fallback_strata_but_preserves_attempt_total(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()
    harness.pools = 29
    placebo_test = strategy_use_case.placebo_test

    def split_fallback(  # noqa: PLR0913
        spec: StrategySpec,
        cohort: Cohort,
        outcomes: OutcomeTable,
        strategy: ReferenceResult,
        *,
        n_trials: int,
        replicates: int,
    ) -> PlaceboResult:
        result = placebo_test(spec, cohort, outcomes, strategy, n_trials=n_trials, replicates=replicates)
        if not result.strata:
            return result
        stratum = result.strata[0]
        return replace(
            result,
            strata=(
                replace(stratum, attempts=1),
                replace(stratum, launch_bucket=stratum.launch_bucket + 1, attempts=stratum.attempts - 1),
            ),
        )

    monkeypatch.setattr(forward_use_case, "MAX_FORWARD_FALLBACK_STRATA", 1)
    monkeypatch.setattr(strategy_use_case, "placebo_test", split_fallback)
    row = next(row for row in harness.run(as_of=REPORT).specs if row.name == "grad-age-6-control")
    assert len(row.fallback_strata) == 1
    assert row.fallback_attempts == harness.pools
