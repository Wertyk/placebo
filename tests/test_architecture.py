"""Exercise the actual import contracts on isolated package copies."""

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def package_copy(tmp_path: Path) -> Path:
    return shutil.copytree(
        PROJECT_ROOT / "src" / "placebo",
        tmp_path / "placebo",
        ignore=shutil.ignore_patterns("__pycache__"),
    )


def run_import_linter(package: Path) -> subprocess.CompletedProcess[str]:
    executable = shutil.which("lint-imports", path=sysconfig.get_path("scripts"))
    assert executable is not None
    return subprocess.run(
        [executable, "--no-cache", "--no-logo", str(PROJECT_ROOT / "pyproject.toml")],
        cwd=package.parent,
        env={**os.environ, "PYTHONPATH": str(package.parent)},
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )


def test_clean_imports_pass(package_copy: Path) -> None:
    result = run_import_linter(package_copy)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("module_path", "imported_module", "contract"),
    [
        ("domain/__init__.py", "placebo.infrastructure", "Dependencies point inward"),
        ("domain/__init__.py", "pydantic", "Domain is independent of frameworks and adapters"),
        ("application/__init__.py", "httpx", "Application is independent of interfaces and adapters"),
        ("application/ports.py", "pydantic", "Application is independent of interfaces and adapters"),
        ("application/ports.py", "pydantic_settings", "Application is independent of interfaces and adapters"),
        ("interfaces/cli/main.py", "placebo.infrastructure", "Interfaces reach infrastructure through bootstrap"),
    ],
)
def test_forbidden_imports_fail(package_copy: Path, module_path: str, imported_module: str, contract: str) -> None:
    (package_copy / module_path).write_text(f"import {imported_module}\n", encoding="utf-8")

    result = run_import_linter(package_copy)

    assert result.returncode != 0
    assert f"{contract} BROKEN" in result.stdout


def test_bootstrap_is_required_on_indirect_paths(package_copy: Path) -> None:
    (package_copy / "interfaces/cli/main.py").write_text("import placebo.wiring\n", encoding="utf-8")
    (package_copy / "bootstrap.py").write_text("import placebo.infrastructure\n", encoding="utf-8")
    wiring = package_copy / "wiring.py"
    wiring.write_text("import placebo.bootstrap\n", encoding="utf-8")

    result = run_import_linter(package_copy)
    assert result.returncode == 0, result.stdout + result.stderr

    wiring.write_text("import placebo.infrastructure\n", encoding="utf-8")

    result = run_import_linter(package_copy)
    assert result.returncode != 0
    assert "Interfaces reach infrastructure through bootstrap BROKEN" in result.stdout
