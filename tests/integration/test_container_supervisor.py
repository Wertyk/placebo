import os
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / "scripts" / "run-container.py"


def test_fly_restarts_after_a_clean_web_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    placebo = tmp_path / "placebo"
    placebo.write_text("#!/bin/sh\nexit 0\n")
    placebo.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "false")
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(SUPERVISOR)], capture_output=True, check=False, timeout=5, text=True
    )
    assert result.returncode != 0, result.stdout
    assert tomllib.loads((ROOT / "fly.toml").read_text())["restart"] == [{"policy": "always"}]


def test_supervisor_reports_dirty_paths_and_sets_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    git = shutil.which("git")
    assert git is not None
    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)  # noqa: S603
    dirty = tmp_path / "changed-file"
    dirty.write_text("changed")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLACEBO_WALLET_REGISTRATION", "true")
    runpy.run_path(str(SUPERVISOR))["check_registration"]()
    assert "?? changed-file" in capsys.readouterr().out
    assert os.environ["PLACEBO_WALLET_REGISTRATION"] == "false"
    assert "clean Git checkout" in os.environ["PLACEBO_WALLET_REGISTRATION_DISABLED_REASON"]
