import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo.application.ports_onchain import MigrationSource
from placebo.application.use_cases.scan_migrations import MigrationScan
from placebo.domain.universe.migration import MAINNET_GENESIS_HASH, WSOL_MINT, Migration
from placebo.interfaces.cli import migrations
from placebo.interfaces.cli.main import app

CURRENT = "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg"
HISTORICAL = "11111111111111111111111111111111"
OTHER_HISTORICAL = "So11111111111111111111111111111111111111112"


@pytest.mark.parametrize("allow_partial", [False, True])
@pytest.mark.parametrize("gap", ["unfinalized-tail", "conflicting-time", "unconfirmed-boundary"])
def test_coverage_gap_requires_opt_in_and_reports_authority_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, allow_partial: bool, gap: str
) -> None:
    has_tail = gap == "unfinalized-tail"

    def fake_scan(
        source: MigrationSource, start: datetime, end: datetime, *, additional_authorities: tuple[str, ...]
    ) -> MigrationScan:
        assert additional_authorities == (HISTORICAL, OTHER_HISTORICAL)
        assert start == datetime.fromisoformat("2026-12-02T09:00Z")
        assert end == datetime.fromisoformat("2026-12-02T10:00Z")
        row = Migration(
            "pool", "base", WSOL_MINT, "signature", 1, start, 20, 10, 6, 9, "standard", "migrate", HISTORICAL
        )
        return MigrationScan(
            pools=(row,),
            rpc_calls=1,
            null_transactions=0,
            missing_block_times=0,
            decode_failures=0,
            non_wsol_pools=0,
            duplicate_pools=0,
            reached_start_boundary=not has_tail,
            uncovered_authorities=(OTHER_HISTORICAL,) if has_tail else (),
            authorities=(CURRENT, *additional_authorities),
            uncovered_tail_start=datetime.fromisoformat("2026-12-02T09:59:50Z") if has_tail else None,
            conflicting_block_times=int(gap == "conflicting-time"),
            unconfirmed_boundary_slots=int(gap == "unconfirmed-boundary"),
            boundary_rpc_calls=int(not has_tail),
            monotonicity_fallbacks=int(gap == "unconfirmed-boundary"),
        )

    monkeypatch.setattr(migrations, "solana_migration_source", nullcontext)
    monkeypatch.setattr(migrations, "scan_migrations", fake_scan)
    out = tmp_path / "pools.jsonl"
    chain_out = tmp_path / f"pools_{MAINNET_GENESIS_HASH}.jsonl"
    chain_out.write_text("previous output\n", encoding="utf-8")
    args = [
        "migrations",
        "scan",
        "--from",
        "2026-12-02T09:00Z",
        "--to",
        "2026-12-02T10:00Z",
        "--out",
        str(out),
        "--authority",
        HISTORICAL,
        "--authority",
        OTHER_HISTORICAL,
    ]
    if allow_partial:
        args.append("--allow-partial")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == int(not allow_partial)
    if has_tail:
        assert "Coverage gap: unverified finalized tail [2026-12-02T09:59:50Z, 2026-12-02T10:00:00Z)" in result.stdout
        assert f"Coverage gap: signature index for {OTHER_HISTORICAL} exhausted" in result.stdout
    elif gap == "conflicting-time":
        assert "conflicting block times=1" in result.stdout
    else:
        assert "unconfirmed boundary slots=1" in result.stdout
        assert "boundary RPC calls=1" in result.stdout
        assert "monotonicity fallbacks=1" in result.stdout
    assert f"Withdrawal authorities scanned: {CURRENT}, {HISTORICAL}, {OTHER_HISTORICAL}" in result.stdout
    assert "authority_history_verified=0" in result.stdout
    assert "WARNING: Withdrawal authority history for this window is unverified." in result.stderr
    assert not out.exists()
    if allow_partial:
        row = json.loads(chain_out.read_text())
        assert row["withdraw_authority"] == HISTORICAL
        assert row["genesis_hash"] == MAINNET_GENESIS_HASH
    else:
        assert chain_out.read_text() == "previous output\n"
