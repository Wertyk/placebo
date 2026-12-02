"""Smoke tests for the package and CLI."""

from importlib import import_module
from importlib.metadata import version

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

import placebo
from placebo.interfaces.cli.main import app


@pytest.mark.parametrize(
    "module",
    ["placebo.domain", "placebo.application", "placebo.infrastructure", "placebo.interfaces", "placebo.bootstrap"],
)
def test_layer_imports(module: str) -> None:
    assert import_module(module).__name__ == module


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == placebo.__version__ == version("placebo")


@given(st.text())
def test_utf8_round_trip(value: str) -> None:
    assert value.encode("utf-8").decode("utf-8") == value
