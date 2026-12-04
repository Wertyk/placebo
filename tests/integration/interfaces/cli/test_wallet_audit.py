import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.application.use_cases.audit_wallet import WalletAudit, audit_wallet
from placebo.domain.market.models import CursorPage
from placebo.infrastructure.storage import npz_cohort_store
from placebo.interfaces.cli import wallet
from placebo.interfaces.cli.main import app
from tests.application.use_cases.test_audit_wallet import ADDRESS, Tape, real_cohort
from tests.unit.domain.wallet.test_audit import swap


def test_wallet_cli_selects_real_archive_and_writes_derived_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "cohorts"
    directory.mkdir()
    cohort = real_cohort()
    reference = cohort.provenance.fingerprint
    monkeypatch.setenv("PLACEBO_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(wallet, "time", lambda: 3100.0)
    monkeypatch.setattr(npz_cohort_store, "time", lambda: 3100.0)
    bootstrap.save_cohort(directory / f"{reference}.npz", cohort)

    async def run(  # noqa: PLR0913
        address: str, k: int, fingerprint: str, cohort_dir: Path, clock: Callable[[], float], *, max_calls: int
    ) -> WalletAudit:
        assert fingerprint == reference
        assert cohort_dir == directory
        assert max_calls == 2  # noqa: PLR2004
        return await audit_wallet(address, k, cohort, Tape({None: CursorPage((swap(400, 1),))}), max_calls, clock)

    monkeypatch.setattr(bootstrap, "run_wallet_audit", run)
    out = tmp_path / "result.json"
    result = CliRunner().invoke(
        app, ["wallet", "audit", ADDRESS, "--k", "5", "--cohort", reference, "--max-calls", "2", "--json", str(out)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_bytes())
    assert report["statistics"]["k"] == 5  # noqa: PLR2004
    assert report["cohort_fingerprint"] == reference
    assert report["censored"] == 1
    assert report["attribution"][0]["text"] == "Powered by CoinGecko API"
    assert ADDRESS not in out.read_text()
    assert ADDRESS not in result.output
