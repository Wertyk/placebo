import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from placebo.domain.spec.canonical import canonical_bytes, spec_sha256
from placebo.domain.spec.normalize import parse_spec
from placebo.interfaces.cli.main import app

INVALID_INPUT = 2


def test_cli_normalize_prints_bytes_then_digest(tmp_path: Path, spike_raw: dict[str, Any]) -> None:
    path = tmp_path / "strategy.json"
    path.write_text(json.dumps(spike_raw), encoding="utf-8")
    spec = parse_spec(spike_raw)

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == 0
    assert result.stdout_bytes == canonical_bytes(spec) + b"\n" + spec_sha256(spec).encode("ascii") + b"\n"
    assert json.loads(result.stdout.splitlines()[0])["exec"]["impact"] == {"model": "cpmm_pool_open_k"}
    assert result.stderr == ""


def test_cli_stdout_bytes_ignore_python_text_encoding(tmp_path: Path, spike_raw: dict[str, Any]) -> None:
    path = tmp_path / "strategy.json"
    path.write_text(json.dumps(spike_raw), encoding="utf-8")
    result = subprocess.run(  # noqa: S603 - Python and the command are fixed by the test.
        [
            sys.executable,
            "-c",
            "from placebo.interfaces.cli.main import app\napp()",
            "spec",
            "normalize",
            str(path),
        ],
        env={**os.environ, "PYTHONIOENCODING": "utf-16-le"},
        capture_output=True,
        check=True,
        timeout=30,
    )

    wire, digest, end = result.stdout.split(b"\n")
    assert wire == canonical_bytes(parse_spec(spike_raw))
    assert sha256(wire).hexdigest().encode("ascii") == digest
    assert end == result.stderr == b""


def test_cli_reports_domain_error_path(tmp_path: Path, spike_raw: dict[str, Any]) -> None:
    path = tmp_path / "strategy.json"
    index, condition = next(
        (i, condition) for i, condition in enumerate(spike_raw["entry"]["all"]) if condition["f"] == "vol_ratio"
    )
    condition["n"] = 0
    path.write_text(json.dumps(spike_raw), encoding="utf-8")

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert f"entry.all[{index}].n: must be between 1 and" in result.stderr


@pytest.mark.parametrize(
    ("encoding", "message"),
    [
        ("utf-8-sig", "expected UTF-8 without a BOM"),
        ("utf-16", "expected UTF-8 without a BOM"),
        ("utf-16-le", "control character NUL is not allowed"),
    ],
)
def test_cli_rejects_non_utf8_json_or_bom(
    tmp_path: Path, spike_raw: dict[str, Any], encoding: str, message: str
) -> None:
    path = tmp_path / "strategy.json"
    path.write_bytes(json.dumps(spike_raw).encode(encoding))

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert f"$: {message}" in result.stderr


def test_cli_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "strategy.json"
    path.write_bytes(rb'{"entry":{"all":[{"f":"vol_ratio","n":2,"\u006e":1,"m":12,"op":"gte","v":50000}]}}')

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert "entry.all[0].n: duplicate key" in result.stderr


@pytest.mark.parametrize(
    ("data", "diagnostic"),
    [
        (b'{"audit-marker-only":1}', '$["<unknown>"]: unknown field'),
        (
            b'{"exec":{"impact":{"audit-marker-only":1,"audit-marker-only":2}}}',
            'exec.impact["<unknown>"]: duplicate key',
        ),
    ],
)
def test_cli_redacts_unknown_property_names(tmp_path: Path, data: bytes, diagnostic: str) -> None:
    path = tmp_path / "strategy.json"
    path.write_bytes(data)

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert result.stderr.strip() == diagnostic


@pytest.mark.parametrize("field", ["q0_lamports", "b0_raw"])
def test_cli_rejects_removed_impact_reserve_fields(tmp_path: Path, spike_raw: dict[str, Any], field: str) -> None:
    path = tmp_path / "strategy.json"
    spike_raw["exec"]["impact"][field] = 0
    path.write_text(json.dumps(spike_raw), encoding="utf-8")

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert 'exec.impact["<unknown>"]: unknown field' in result.stderr


def test_cli_reports_path_for_an_integer_too_large_to_decode(tmp_path: Path, spike_raw: dict[str, Any]) -> None:
    path = tmp_path / "strategy.json"
    spike_raw["size"]["notional_lamports"] = "OVERSIZED"
    path.write_text(json.dumps(spike_raw).replace('"OVERSIZED"', "9" * 5_000), encoding="utf-8")

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert "size.notional_lamports" in result.stderr


@pytest.mark.parametrize("contents", [b'{"invalid"', b"[]", b"\xff", None])
def test_cli_reports_invalid_file(tmp_path: Path, contents: bytes | None) -> None:
    path = tmp_path / "strategy.json"
    if contents is not None:
        path.write_bytes(contents)

    result = CliRunner().invoke(app, ["spec", "normalize", str(path)])

    assert result.exit_code == INVALID_INPUT
    assert result.stdout == ""
    assert "$:" in result.stderr
