import subprocess
import sys
from pathlib import Path
from shutil import copytree, ignore_patterns
from unittest.mock import Mock

import pytest

from placebo import _source_digest
from placebo.infrastructure import git_provenance

ROOT = Path(__file__).resolve().parents[3]


def test_build_info_is_cached_until_sources_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "evaluator.py"
    source.write_text("VERSION = 1\n")
    monkeypatch.setattr(git_provenance, "_PACKAGE", tmp_path)
    monkeypatch.setattr(git_provenance, "_IMPORTED_SOURCE_SHA256", _source_digest(tmp_path))
    monkeypatch.setattr(git_provenance, "_build_info", None)
    manifest = dict.fromkeys(git_provenance._ARTIFACTS, "a" * 64)
    manifest.update(semantics_version="v1", canonicalizer_sha256="b" * 64)
    read_manifest = Mock(return_value=("c" * 40, manifest))
    read_status = Mock(return_value=b"")
    monkeypatch.setattr(git_provenance, "frozen_manifest", read_manifest)
    monkeypatch.setattr(git_provenance, "_git_output", read_status)
    assert git_provenance.read_build_info() is git_provenance.read_build_info()
    read_manifest.assert_called_once()
    read_status.assert_called_once()
    source.write_text("VERSION = 22\n")
    with pytest.raises(ValueError, match=r"sources changed.*restart"):
        git_provenance.read_build_info()


@pytest.mark.parametrize("module", ["placebo", "placebo.domain.engine.ladder"])
def test_first_run_rejects_source_change_after_package_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    copytree(ROOT / "src/placebo", tmp_path / "placebo", ignore=ignore_patterns("__pycache__"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    script = r"""
import importlib
import sys
from pathlib import Path

module = importlib.import_module(sys.argv[1])
root = Path(sys.argv[2])
ladder = Path.cwd() / "placebo/domain/engine/ladder.py"
ladder.write_bytes(ladder.read_bytes() + b"\n# Source changed before the first run.\n")

from placebo import bootstrap
from placebo.infrastructure import git_provenance
from placebo.interfaces.spec_input import parse_spec_json

manifest = git_provenance.frozen_manifest(cwd=root)
git_provenance.frozen_manifest = lambda **kwargs: manifest
git_provenance._git_output = lambda *args, **kwargs: b""
spec = parse_spec_json((root / "specs/examples/control.json").read_bytes())
try:
    bootstrap.run_evidence(spec, 123, diagnostic=True, replicates=1)
except ValueError as error:
    print(error)
else:
    raise SystemExit("accepted changed evaluator sources before the first run")
"""
    result = subprocess.run(  # noqa: S603 - Run this fixed regression script in a temporary source tree.
        [sys.executable, "-c", script, module, str(ROOT)], cwd=tmp_path, check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "sources changed" in result.stdout
    assert "restart" in result.stdout
