import ast
import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from placebo.interfaces.cli.main import app
from placebo.interfaces.schemas.spec import StrategySpecSchema

MISSING_INPUT = 2
ROOT = Path(__file__).resolve().parents[4]
ARTIFACTS = {
    "semantics_sha256": "SEMANTICS_v1.md",
    "reference_sha256": "src/placebo/domain/semantics/reference_v1.py",
    "version_sha256": "src/placebo/domain/semantics/version.py",
    "spec_schema_sha256": "schemas/spec-v1.schema.json",
}
CANONICALIZER = (
    "src/placebo/domain/spec/errors.py",
    "src/placebo/domain/spec/model.py",
    "src/placebo/domain/spec/normalize.py",
    "src/placebo/domain/spec/canonical.py",
    "src/placebo/interfaces/strict_json.py",
    "src/placebo/interfaces/spec_input.py",
)


def _git(checkout: Path, *args: str) -> str:
    git = shutil.which("git")
    assert git is not None
    result = subprocess.run(  # noqa: S603
        [git, "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "core.hooksPath=/dev/null", *args],
        cwd=checkout,
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    for path in (".gitattributes", *ARTIFACTS.values(), *CANONICALIZER):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes() if (ROOT / path).exists() else b"{}")
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "--quiet", "--no-gpg-sign", "-m", "Test snapshot")
    return tmp_path


def test_semantics_manifest_is_canonical_and_recomputes_each_hash(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(checkout)
    sources = [(checkout / path).read_bytes() for path in CANONICALIZER]
    combined = b"".join(len(blob).to_bytes(8, "big") + blob for blob in sources)
    expected = {
        "semantics_version": "placebo/semantics/v1",
        **{name: sha256((checkout / path).read_bytes()).hexdigest() for name, path in ARTIFACTS.items()},
        "canonicalizer_sha256": sha256(combined).hexdigest(),
    }
    result = CliRunner().invoke(app, ["semantics", "manifest"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout_bytes == json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def test_semantics_manifest_fails_outside_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["semantics", "manifest"])
    assert result.exit_code == MISSING_INPUT
    assert not result.stdout_bytes
    assert "Git commit" in result.stderr


def _cli(checkout: Path, script: str, *args: str, optimize: str = "0") -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", script + "from placebo.interfaces.cli.main import app; app()", *args],
        cwd=checkout,
        env={**os.environ, "PYTHONOPTIMIZE": optimize},
        capture_output=True,
        check=False,
        timeout=30,
    )


def test_manifest_ignores_checkout_line_endings_and_python_optimization(checkout: Path) -> None:
    before = _cli(checkout, "", "semantics", "manifest")
    assert before.returncode == 0, before.stderr
    _git(checkout, "config", "core.autocrlf", "true")
    for path in ARTIFACTS.values():
        assert _git(checkout, "check-attr", "eol", "--", path).endswith(": lf")
        artifact = checkout / path
        artifact.write_bytes(artifact.read_bytes().replace(b"\n", b"\r\n") + b"\r\n")
    after = _cli(checkout, "", "semantics", "manifest", optimize="2")
    assert after.returncode == 0, after.stderr
    assert after.stdout == before.stdout


@pytest.mark.parametrize("field", ["version_sha256", "canonicalizer_sha256"])
def test_manifest_changes_when_a_committed_source_changes(checkout: Path, field: str) -> None:
    before = _cli(checkout, "", "semantics", "manifest")
    assert before.returncode == 0, before.stderr
    revision = _git(checkout, "rev-parse", "HEAD")
    path = checkout / (CANONICALIZER[-1] if field == "canonicalizer_sha256" else ARTIFACTS[field])
    path.write_bytes(path.read_bytes() + b"# Change one committed source\n")
    _git(checkout, "add", ".")
    _git(checkout, "commit", "--quiet", "--no-gpg-sign", "-m", "Change one source")
    after = _cli(checkout, "", "semantics", "manifest")
    assert after.returncode == 0, after.stderr
    old, new = json.loads(before.stdout), json.loads(after.stdout)
    assert new[field] != old[field]
    assert {**new, field: old[field]} == old
    historic = _cli(checkout, "", "semantics", "manifest", "--commit", revision)
    assert historic.returncode == 0, historic.stderr
    assert historic.stdout == before.stdout


def test_frozen_schema_matches_runtime_export() -> None:
    canonical = json.dumps(
        StrategySpecSchema.model_json_schema(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    assert (ROOT / ARTIFACTS["spec_schema_sha256"]).read_bytes() == canonical


def test_frozen_schema_matches_runtime_export_without_docstrings() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-OO",
            "-c",
            "import json; "
            "from placebo.interfaces.schemas.spec import StrategySpecSchema; "
            "schema = StrategySpecSchema.model_json_schema(); "
            "print(json.dumps(schema, sort_keys=True, separators=(',', ':'), allow_nan=False))",
        ],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.rstrip(b"\n") == (ROOT / ARTIFACTS["spec_schema_sha256"]).read_bytes()


def test_verification_commands_start_without_fcntl(checkout: Path) -> None:
    script = "import sys; sys.modules['fcntl'] = None; "
    for args in (("spec", "normalize", str(ROOT / "specs/examples/control.json")), ("semantics", "manifest")):
        result = _cli(checkout, script, *args)
        assert result.returncode == 0, result.stderr


def test_s1_contract_requires_both_candle_series_and_timestamp_coverage() -> None:
    semantics = (ROOT / "SEMANTICS_v1.md").read_text(encoding="utf-8")
    s1 = semantics.split("### S1. ", 1)[1].split("### S2. ", 1)[0]
    assert "currency=token" in s1
    assert "currency=usd" in s1
    assert "join by interval start" in s1
    assert "coverage gap" in s1


@pytest.mark.parametrize("path", CANONICALIZER)
def test_canonicalizer_imports_only_frozen_sources_or_stdlib(path: str) -> None:
    allowed = {source.removeprefix("src/").removesuffix(".py").replace("/", ".") for source in CANONICALIZER}
    for node in ast.walk(ast.parse((ROOT / path).read_bytes())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}:{node.lineno} must use an absolute import"
            assert node.module is not None
            modules = [node.module]
        else:
            continue
        for module in modules:
            assert module in allowed or module.split(".", 1)[0] in sys.stdlib_module_names, (
                f"{path}:{node.lineno} imports unfrozen module {module}"
            )


@pytest.mark.parametrize("filename", ["SEMANTICS_v1.md", "README.md"])
def test_public_documents_have_no_internal_docs_references(filename: str) -> None:
    document = (ROOT / filename).read_text(encoding="utf-8")
    assert "docs/" not in re.sub(r"https://[^\s)>]+", "", document)


def test_readme_explains_registry_verification() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    _, heading, rest = readme.partition("## Verify a registration\n")
    assert heading
    verification = rest.split("\n## ", 1)[0]
    assert "placebo semantics manifest --commit <git_commit>" in verification
    assert "placebo registry list" in verification
    assert "`verified`" in verification


def test_frozen_registration_wire_and_payload_contract() -> None:
    semantics = (ROOT / "SEMANTICS_v1.md").read_text(encoding="utf-8")
    s2 = semantics.split("### S2. ", 1)[1].split("### S3. ", 1)[0]
    assert "12 bytes" in s2
    assert "u32" in s2
    assert "two account indexes" in s2
    assert "ASCII" in s2
    assert "476628959" in s2
    s15 = semantics.split("### S15. ", 1)[1].split("### S16. ", 1)[0]
    rows = (line.split("|")[1].strip() for line in s15.splitlines() if line.startswith("| `"))
    assert set(rows) >= {
        f"`{key}`"
        for key in (
            "kind",
            "version",
            "batch",
            "specs",
            "semantics",
            "git_commit",
            "report_at",
            "t_end",
            "n_trials",
            "journal_head",
        )
    }
    assert "registry/journals/<journal_head>.json" in s15


def test_frozen_adjustment_and_archive_contract() -> None:
    semantics = (ROOT / "SEMANTICS_v1.md").read_text(encoding="utf-8")
    s2 = semantics.split("### S2. ", 1)[1].split("### S3. ", 1)[0]
    assert "complete-history archive" in s2
    assert "submits each payload once" in s2
    assert "earlier duplicate invisible" in s2
    s18 = semantics.split("### S18. ", 1)[1].split("### S19. ", 1)[0]
    assert "Šidák" in s18
    assert "126/10001" in s18
    assert "0.04945" in s18
