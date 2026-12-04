"""Run the browser-journal tests in Node so they execute with the Python suite."""

import shutil
import subprocess
from pathlib import Path

import pytest

NODE_TESTS = Path(__file__).with_name("test_web_journal.cjs")


def test_browser_journal_under_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    completed = subprocess.run(  # noqa: S603
        [node, "--test", str(NODE_TESTS)], capture_output=True, text=True, timeout=120, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
