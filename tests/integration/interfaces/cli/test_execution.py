import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from datetime import datetime
from http import HTTPStatus
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.read_registry import RegistryRead
from placebo.application.use_cases.run_strategy import BuildInfo, LoadedCohort
from placebo.domain.cohort.model import Cohort
from placebo.domain.errors import CallBudgetExceeded
from placebo.domain.market.models import CursorPage, PoolRef, PoolSnapshot, Trade
from placebo.domain.universe.migration import WSOL_MINT
from placebo.interfaces import execution_report
from placebo.interfaces.cli import execution, registry
from placebo.interfaces.cli.main import app
from placebo.interfaces.http.app import create_app
from tests.application.use_cases.test_check_execution import BASE_MINT, FILLED_AT, Tape, _buy
from tests.application.use_cases.test_run_strategy import BUILD
from tests.unit.domain.semantics.test_reference_v1 import FLAT, make_cohort

POOL = "1" * 32
FILL_TIME = 3600  # t0=600, g0=3, age 6, latency 1.
CALL_LIMIT = 3


def _real(data: Cohort) -> Cohort:
    return replace(
        data,
        pool_ids=(POOL,),
        provenance=replace(
            data.provenance, synthetic=False, candle_provider="coingecko", acquired_at_unix=300, fingerprint=""
        ),
    )


@pytest.mark.parametrize(
    ("dirty", "real", "message"),
    [
        (True, True, "clean Git checkout"),
        (False, False, "real CoinGecko cohort"),
    ],
)
def test_execution_check_refuses_publication_before_tape_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dirty: bool, real: bool, message: str
) -> None:
    data = make_cohort(*([FLAT] * 300))
    loaded = _real(data) if real else data
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: replace(BUILD, dirty=dirty))
    monkeypatch.setattr(bootstrap, "load_run_cohort", lambda _: LoadedCohort(loaded))

    def unexpected(**_kwargs: object) -> None:
        pytest.fail("invalid publication reached the CoinGecko adapter")

    monkeypatch.setattr(bootstrap, "coingecko", unexpected)
    destination = tmp_path / "execution-check.json"
    result = CliRunner().invoke(app, ["execution", "check", "--cohort", "cohort.npz", "--out", str(destination)])
    assert result.exit_code == 1, result.output
    assert message in result.output
    assert not destination.exists()


class CliTape:
    def __init__(self) -> None:
        self.requests = 0
        self.attempts = 0
        self.last_receipt_unix: float | None = None

    async def pools_multi(self, network: str, addresses: tuple[str, ...]) -> tuple[PoolSnapshot, ...]:
        assert addresses == (POOL,)
        self.attempts += 1
        return (PoolSnapshot(PoolRef(network, POOL, "pumpswap", WSOL_MINT, BASE_MINT, FILLED_AT)),)

    async def pool_trades_range(self, _network: str, _pool: str, /, **kwargs: object) -> CursorPage[Trade]:
        start = kwargs["start"]
        assert isinstance(start, datetime)
        assert start.timestamp() == FILL_TIME
        self.last_receipt_unix = start.timestamp() + 300
        self.requests += 1
        self.attempts += 2  # A retry consumed an extra upstream attempt.
        return CursorPage((_buy(start, 0),))


@pytest.mark.parametrize("fails", [False, True])
def test_cli_canonical_report_and_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fails: bool) -> None:
    data = _real(make_cohort(*([FLAT] * 300), b0=10_000_000_000, decimals=8))
    tape = CliTape()

    def build_info(*, refresh_status: bool) -> BuildInfo:
        assert refresh_status
        return BUILD

    @asynccontextmanager
    async def coingecko(
        _config: object, *, fresh: bool, max_calls: int, cache_responses: bool
    ) -> AsyncGenerator[CliTape]:
        assert fresh
        assert not cache_responses
        assert max_calls == CALL_LIMIT
        if fails:
            raise CallBudgetExceeded("CoinGecko call budget exhausted")
        yield tape

    monkeypatch.setattr(bootstrap, "coingecko", coingecko)
    monkeypatch.setattr(bootstrap, "SolanaBuyCalibration", lambda _: Tape({}))
    monkeypatch.setattr(bootstrap, "load_run_cohort", lambda _: LoadedCohort(data))
    monkeypatch.setattr(bootstrap, "read_build_info", build_info)
    monkeypatch.setenv("COINGECKO_CACHE_MODE", "live")
    monkeypatch.chdir(tmp_path)
    destination = Path("execution-check.json")
    destination.write_text("prior report")
    result = CliRunner().invoke(
        app,
        [
            "execution",
            "check",
            "--cohort",
            "cohort.npz",
            "--max-calls",
            "3",
            "--calibrate",
            "1",
            "--out",
            str(destination),
        ],
    )
    if fails:
        assert result.exit_code == 1
        assert destination.read_text() == "prior report"
        return
    assert result.exit_code == 0, (result.output, result.exception)
    assert "1 verified of 1 sampled model-accepted entries" in result.output
    assert "Bar-open prediction error against the first in-bar buy" in result.output
    assert "1 matched of 1 read" in result.output
    assert "Powered by CoinGecko API" in result.output
    assert tape.requests == 1
    raw = destination.read_text()
    report = json.loads(raw)
    assert raw == json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    assert report["provenance"]["coingecko_http_attempts"] == CALL_LIMIT
    assert report["summary"]["n_verified"] == 1
    assert "private-tx-hash" not in raw
    assert "private-wallet" not in raw
    assert report["calibration"] == {"convention": "gross_wallet_spend", "n_matched": 1, "n_read": 1}
    assert set(report["rows"][0]) == {
        "pool_id",
        "fill_bar_time",
        "status",
        "tape_size_sol",
        "bar_open_vs_first_in_bar_buy_error_bp",
        "one_sol_bar_open_vs_first_in_bar_buy_error_bp",
    }
    with TestClient(create_app(execution_check_path=destination)) as client:
        assert client.get("/api/execution-check").status_code == HTTPStatus.OK


def test_default_report_stays_outside_registration_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    default = execution_report.REPORT_PATH
    relative = default.relative_to(Path(__file__).resolve().parents[4]) if default.is_absolute() else default
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text('{"kind":"placebo_execution_check"}')
    assert set((tmp_path / "registry").glob("*.json")) == set()
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(bootstrap, "solana_registry_chain", nullcontext)
    monkeypatch.setattr(registry, "read_registry", lambda *_args, **_kwargs: RegistryRead((), (), None))
    result = CliRunner().invoke(app, ["registry", "list"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["local_errors"] == []


def test_cli_and_http_share_checkout_default_and_explicit_out_is_relative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    cli_default = signature(execution.check).parameters["out"].default
    http_default = signature(create_app).parameters["execution_check_path"].default
    assert cli_default == http_default == Path(__file__).resolve().parents[4] / "registry/checks/execution.json"
    monkeypatch.setattr(bootstrap, "read_build_info", lambda **_: replace(BUILD, dirty=True))
    spec = tmp_path / "spec.json"
    spec.write_text("{}")
    result = CliRunner().invoke(
        app, ["execution", "check", "--cohort", "cohort.npz", "--spec", "spec.json", "--out", "spec.json"]
    )
    assert result.exit_code == 1
    assert "output path matches an input file" in result.output


def test_size_limit_applies_to_the_bytes_actually_written(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A model-canonical float uses e-7, while the existing evidence writer uses e-07.
    document = {"value": 1e-7}
    cutoff = len(b'{"value":1e-7}\n')
    monkeypatch.setattr(execution_report, "MAX_REPORT_BYTES", cutoff)
    monkeypatch.setattr(execution, "execution_document", lambda *_: document)
    monkeypatch.setattr(execution, "parse_spec_json", lambda _: object())

    async def check_stub(*_args: object, **_kwargs: object) -> tuple[None, SimpleNamespace]:
        return None, SimpleNamespace(
            coingecko_http_attempts=1,
            summary=SimpleNamespace(n_verified=0, n_sampled=1, coverage=0.0, error=None),
        )

    monkeypatch.setattr(bootstrap, "run_execution_check", check_stub)
    path = tmp_path / "report.json"
    path.write_bytes(b"prior report")
    result = CliRunner().invoke(app, ["execution", "check", "--cohort", "cohort.npz", "--out", str(path)])
    assert result.exit_code == 1, (result.output, result.exception)
    assert "report exceeds" in result.output
    assert path.read_bytes() == b"prior report"
