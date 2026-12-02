import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo import bootstrap
from placebo.infrastructure.cache.sqlite_ttl import SQLiteTTLCache, request_key
from placebo.interfaces.cli.main import app


def test_probe_writes_markdown_to_requested_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = "# Probe\n\nMarket coverage.\n"
    budget = 17
    cap = 9

    async def run_probe(max_calls: int, *, page_cap: int) -> str:
        assert max_calls == budget
        assert page_cap == cap
        return report

    monkeypatch.setattr(bootstrap, "run_probe", run_probe)
    output = tmp_path / "report" / "data-probe.md"
    result = CliRunner().invoke(
        app, ["probe", "--max-calls", str(budget), "--page-cap", str(cap), "--out", str(output)]
    )
    assert result.exit_code == 0
    assert output.read_text() == report


def test_scrub_reads_json_and_local_sqlite_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    local_dir = tmp_path / ".cache"
    local_dir.mkdir()
    raw = {"data": {"attributes": {"address": "A" * 44, "reserve_in_usd": 123.45}}}
    source = local_dir / "recording.json"
    source.write_text(json.dumps(raw))
    database = local_dir / "coingecko.sqlite3"
    key = request_key("GET", "/pools", {})
    SQLiteTTLCache(database, ttl_seconds=300).put(key, raw)
    json_output = tmp_path / "scrubbed.json"
    db_output = tmp_path / "scrubbed-db.json"
    runner = CliRunner()
    assert runner.invoke(app, ["dev", "scrub", str(source), str(json_output)]).exit_code == 0
    assert runner.invoke(app, ["dev", "scrub", str(database), str(db_output), "--request-key", key]).exit_code == 0
    assert json_output.read_bytes() == db_output.read_bytes()
    assert json_output.read_text().find(raw["data"]["attributes"]["address"]) == -1
    assert json_output.with_suffix(".denylist").stat().st_size > 0


def test_scrub_cli_checks_configured_key_before_either_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COINGECKO_API_KEY", "address")
    raw = tmp_path / "input.json"
    raw.write_text(json.dumps({"data": {"attributes": {"address": "A" * 44}}}))
    destination = tmp_path / "output.json"
    result = CliRunner().invoke(app, ["dev", "scrub", str(raw), str(destination)])
    assert result.exit_code == 1
    assert "containing a credential" in result.output
    assert not destination.exists()
    assert not destination.with_suffix(".denylist").exists()


def test_probe_rejects_encoded_reflection_before_writing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sentinel = "synthetic-credential"
    monkeypatch.setenv("COINGECKO_API_KEY", sentinel)

    @asynccontextmanager
    async def coingecko(*_args: object, **_kwargs: object) -> AsyncGenerator[object]:
        yield object()

    async def probe_data(*_args: object, **_kwargs: object) -> str:
        return "# Probe\n" + sentinel.encode().hex().upper()

    monkeypatch.setattr(bootstrap, "coingecko", coingecko)
    monkeypatch.setattr(bootstrap, "probe_data", probe_data)
    output = tmp_path / "report.md"
    result = CliRunner().invoke(app, ["probe", "--out", str(output)])
    assert result.exit_code == 1
    assert "containing a credential" in result.output
    assert not output.exists()
