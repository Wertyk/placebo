import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any, Never

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from solders.pubkey import Pubkey

from placebo import bootstrap
from placebo.application.use_cases.audit_wallet import WalletAudit, audit_wallet
from placebo.application.use_cases.refresh_cohort import RefreshBudget
from placebo.domain.cohort.model import Cohort, Provenance
from placebo.domain.market.models import CursorPage, WalletTrade
from placebo.infrastructure.storage import npz_cohort_store
from placebo.infrastructure.storage.cohort_refresh_state import CohortRefreshStorage
from placebo.interfaces.http.app import create_app
from tests.application.use_cases.test_audit_wallet import ADDRESS, Tape
from tests.unit.domain.wallet.test_audit import swap, wallet_cohort

PATH = "/api/wallet-audit"
NOW = datetime(2026, 12, 4, tzinfo=UTC).timestamp()


type Service = tuple[FastAPI, list[float], Cohort]


def _address(index: int) -> str:
    return str(Pubkey.from_bytes(index.to_bytes(32, "big")))


def _until(client: TestClient, identifier: str, status: str) -> dict[str, Any]:
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = client.get(f"{PATH}/{identifier}")
        if response.json().get("status") == status:
            return response.json()
        sleep(0.01)
    pytest.fail(f"Job did not reach {status}")


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Service:
    monkeypatch.setenv("COINGECKO_API_KEY", "fake-test-key")
    monkeypatch.setenv("PLACEBO_TRUST_FLY_PROXY", "true")
    now = [NOW]
    directory = tmp_path / "cohorts"
    directory.mkdir()
    fixture = wallet_cohort([[1, 1, 1, 2, 2, 2]] + [[1] * 6] * 10)
    cohort = replace(
        fixture,
        t0_unix=int(NOW) - 1800,
        open=fixture.close[:, [0, 0, 1, 2, 3, 4]],
        low=fixture.close[:, [0, 0, 1, 2, 3, 4]],
        provenance=Provenance(
            False,
            "coingecko",
            None,
            {"wallet_pool_mints": json.dumps(dict.fromkeys(fixture.pool_ids, "base"))},
            "coingecko",
            acquired_at_unix=NOW,
        ),
    )
    monkeypatch.setattr(npz_cohort_store, "time", lambda: now[0])
    bootstrap.save_cohort(directory / f"{cohort.provenance.fingerprint}.npz", cohort)
    CohortRefreshStorage(tmp_path).save_budget(RefreshBudget(1, NOW, False, 100_000, NOW))
    return create_app(cohort_dir=directory, clock=lambda: now[0]), now, cohort


def test_schema_async_cache_k_and_expiration(service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    app, now, cohort = service
    calls = []
    release = Event()

    async def run(
        address: str,
        k: int,
        reference: str,
        _directory: Path,
        clock: Callable[[], float],
        *,
        before_attempt: Callable[[], None],
    ) -> WalletAudit:
        calls.append(reference)
        before_attempt()
        await asyncio.to_thread(release.wait, 5)
        tape = Tape(
            {
                None: CursorPage(
                    (
                        swap(cohort.t0_unix + 901, 1, buy=False),
                        swap(cohort.t0_unix + 601, 1),
                    )
                ),
            }
        )
        return await audit_wallet(address, k, cohort, tape, 20, clock)

    monkeypatch.setattr(bootstrap, "run_wallet_audit", run)
    with TestClient(app) as client:
        for index, body in enumerate(
            [{"address": "O" * 32}, {"address": ADDRESS, "k": True}, {"address": ADDRESS, "k": 0}]
        ):
            assert (
                client.post(PATH, json=body, headers={"Fly-Client-IP": f"10.0.0.{index + 1}"}).status_code
                == HTTPStatus.UNPROCESSABLE_CONTENT
            )
        response = client.post(PATH, json={"address": ADDRESS, "k": 2})
        assert response.status_code == HTTPStatus.ACCEPTED
        job = response.json()["id"]
        _until(client, job, "running")
        release.set()
        done = _until(client, job, "done")
        assert done["result"]["coingecko_http_attempts"] == 1
        assert (done["result"]["statistics"]["k"], len(done["attribution"])) == (2, 2)
        assert ADDRESS not in str(done)
        second = client.post(PATH, json={"address": ADDRESS, "k": 4}).json()["id"]
        cached = _until(client, second, "done")
        assert (cached["result"]["statistics"]["k"], cached["cache_hit"]) == (4, True)
        assert cached["result"]["coingecko_http_attempts"] == 0
        assert cached["cache_hit"]
        observed = done["result"]["statistics"]
        adjusted = cached["result"]["statistics"]
        assert observed["p_value"] == adjusted["p_value"]
        assert adjusted["adjusted_p_value"] > observed["adjusted_p_value"]
        assert len(calls) == 1
        now[0] += 3600
        assert client.get(f"{PATH}/{job}").status_code == HTTPStatus.NOT_FOUND
        third = client.post(PATH, json={"address": ADDRESS}).json()["id"]
        assert _until(client, third, "done")["result"]["coingecko_http_attempts"] == 0
        now[0] += 86_400 - 3600
        assert client.post(PATH, json={"address": ADDRESS}).json()["detail"] == "No daily cohort is available yet"


def test_queue_rollover_rate_limit_and_safe_failure(
    service: Service, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, now, _ = service
    release = Event()

    async def run(address: str, *_args: object, **_kwargs: object) -> Never:
        await asyncio.to_thread(release.wait, 5)
        raise ValueError(f"untrusted provider response {address}")

    monkeypatch.setattr(bootstrap, "run_wallet_audit", run)
    with TestClient(app) as client:
        first = client.post(PATH, json={"address": ADDRESS})
        _until(client, first.json()["id"], "running")
        queued = []
        for index in range(1, 6):
            post = client.post(PATH, json={"address": _address(index)}, headers={"Fly-Client-IP": f"10.0.0.{index}"})
            assert post.status_code == HTTPStatus.ACCEPTED
            queued.append(post.json()["id"])
        _until(client, queued[-1], "queued")
        assert client.post(PATH, json={"address": _address(7)}).status_code == HTTPStatus.TOO_MANY_REQUESTS
        release.set()
        failed = _until(client, queued[-1], "failed")
        assert "untrusted" not in failed["detail"]
        assert ADDRESS not in caplog.text
        fourth = client.post(PATH, json={"address": _address(8)})
        assert fourth.status_code == HTTPStatus.ACCEPTED
        limited = client.post(PATH, json={"address": _address(9)})
        assert limited.status_code == HTTPStatus.TOO_MANY_REQUESTS
        now[0] += 1200
        assert client.post(PATH, json={"address": ADDRESS}).status_code == HTTPStatus.TOO_MANY_REQUESTS
        now[0] += 2400
        assert client.post(PATH, json={"address": ADDRESS}).status_code == HTTPStatus.ACCEPTED


def test_refuses_synthetic_cohort_and_monthly_reserve(service: Service, tmp_path: Path) -> None:
    app, _, _ = service
    storage = CohortRefreshStorage(tmp_path)
    storage.save_budget(RefreshBudget(1, NOW, False, 79_999, NOW))
    with TestClient(app) as client:
        response = client.post(PATH, json={"address": ADDRESS})
        assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
        assert "monthly" in response.json()["detail"]
    directory = tmp_path / "synthetic"
    directory.mkdir()
    cohort = wallet_cohort([[1] * 10])
    bootstrap.save_cohort(directory / f"{cohort.provenance.fingerprint}.npz", cohort)
    with TestClient(create_app(cohort_dir=directory, clock=lambda: NOW)) as client:
        assert client.post(PATH, json={"address": ADDRESS}).json()["detail"] == "No daily cohort is available yet"


def test_first_page_quota_refusal_is_public_and_never_cached(
    service: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, now, cohort = service
    storage = CohortRefreshStorage(tmp_path)
    attempts = 0

    async def run(
        address: str, k: int, *_args: object, before_attempt: Callable[[], Callable[[], None]]
    ) -> WalletAudit:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            storage.save_budget(RefreshBudget(1, NOW, False, 79_999, NOW))

        class GuardedTape(Tape):
            async def wallet_trades(  # noqa: PLR0913
                self,
                address: str,
                *,
                start: datetime | None = None,
                end: datetime | None = None,
                cursor: str | None = None,
                per_page: int | None = None,
                include_anomalous: bool = False,
            ) -> CursorPage[WalletTrade]:
                confirm = before_attempt()
                confirm()
                return await super().wallet_trades(
                    address, start=start, end=end, cursor=cursor, per_page=per_page, include_anomalous=include_anomalous
                )

        return await audit_wallet(address, k, cohort, GuardedTape({None: CursorPage(())}), 20, lambda: now[0])

    monkeypatch.setattr(bootstrap, "run_wallet_audit", run)
    with TestClient(app) as client:
        first = client.post(PATH, json={"address": ADDRESS}).json()["id"]
        refused = _until(client, first, "refused")
        assert "monthly" in refused["detail"]
        storage.save_budget(RefreshBudget(1, NOW, False, 100_000, NOW))
        second = client.post(PATH, json={"address": ADDRESS}).json()["id"]
        done = _until(client, second, "done")
        assert done["cache_hit"] is False
        assert attempts == 2  # noqa: PLR2004


def test_expiring_job_hides_result_and_holds_worker_until_pricing_exits(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    from placebo.application.use_cases import audit_wallet as use_case  # noqa: PLC0415
    from placebo.interfaces.http.routers import wallet_audit as router  # noqa: PLC0415

    app, now, cohort = service
    entered, successor, release, acknowledged = Event(), Event(), Event(), Event()

    def price(*_args: object, cancelled: Callable[[], bool] = lambda: False) -> Never:
        entered.set()
        try:
            while not release.wait(0.005):
                if cancelled():
                    acknowledged.set()
        finally:
            raise ValueError("pricing stopped")

    async def run(address: str, k: int, *_args: object, **_kwargs: object) -> WalletAudit:
        if address != ADDRESS:
            successor.set()
        return await audit_wallet(address, k, cohort, Tape({None: CursorPage(())}), 20, lambda: now[0])

    monkeypatch.setattr(use_case, "audit_rounds", price)
    monkeypatch.setattr(bootstrap, "run_wallet_audit", run)
    monkeypatch.setattr(router, "_JOB_TTL", 0.2)
    with TestClient(app) as client:
        try:
            first = client.post(PATH, json={"address": ADDRESS}).json()["id"]
            assert entered.wait(1)
            monkeypatch.setattr(router, "_JOB_TTL", 2)
            second = client.post(PATH, json={"address": _address(2)}).json()["id"]
            assert acknowledged.wait(1)
            assert client.get(f"{PATH}/{first}").status_code == HTTPStatus.NOT_FOUND
            assert client.get(f"{PATH}/{second}").json()["status"] == "queued"
            assert not successor.is_set()
        finally:
            release.set()
        assert successor.wait(1)


def test_wallet_ip_capacity_preserves_active_admissions_and_reclaims_expired_clients() -> None:
    from placebo.interfaces.http.rate_limit import DEFAULT_RATES, TokenBuckets  # noqa: PLC0415

    now = [0.0]
    limiter = TokenBuckets(DEFAULT_RATES, lambda: now[0], capacity=2)
    for _ in range(3):
        assert limiter.wallet_retry_after("first") is None
    offset, hour = 100, 3600
    now[0] = offset
    assert limiter.wallet_retry_after("second") is None
    assert limiter.wallet_retry_after("third") == hour - offset
    assert limiter.wallet_retry_after("first") == hour - offset
    now[0] = hour
    assert limiter.wallet_retry_after("third") is None
    assert limiter.wallet_retry_after("first") == offset
