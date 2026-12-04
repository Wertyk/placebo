"""Read frozen manifest and code provenance from the Git checkout."""

import ast
import subprocess
from collections.abc import Iterator
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from shutil import which
from threading import Lock

from placebo import _IMPORTED_SOURCE_SHA256, _source_digest
from placebo.application.use_cases.run_strategy import BuildInfo, SemanticsManifest

_VERSION_PATH = "src/placebo/domain/semantics/version.py"
_ARTIFACTS = {
    "semantics_sha256": "SEMANTICS_v1.md",
    "reference_sha256": "src/placebo/domain/semantics/reference_v1.py",
    "version_sha256": _VERSION_PATH,
    "spec_schema_sha256": "schemas/spec-v1.schema.json",
}
_CANONICALIZER = (
    "src/placebo/domain/spec/errors.py",
    "src/placebo/domain/spec/model.py",
    "src/placebo/domain/spec/normalize.py",
    "src/placebo/domain/spec/canonical.py",
    "src/placebo/interfaces/strict_json.py",
    "src/placebo/interfaces/spec_input.py",
)
_PACKAGE = Path(__file__).resolve().parents[1]


def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    git = which("git")
    if git is None:
        raise ValueError("Git is required to read registration provenance")
    return subprocess.run(  # noqa: S603
        [git, "--no-replace-objects", "--no-optional-locks", *args], cwd=cwd, capture_output=True, check=False
    )


def require_publishable_path(path: Path) -> None:
    result = _git("check-ignore", "--quiet", "--no-index", "--", path.as_posix())
    if result.returncode == 0:
        raise ValueError(f"Git ignores publication path {path}. Choose another batch name.")
    if result.returncode != 1:
        raise ValueError("unable to check publication ignore rules from the Git checkout")


def _git_output(*args: str, error: str, cwd: Path | None = None) -> bytes:
    result = _git(*args, cwd=cwd)
    if result.returncode:
        raise ValueError(error)
    return result.stdout


def _blob(commit: str, path: str, cwd: Path | None) -> bytes:
    return _git_output(
        "cat-file", "blob", f"{commit}:{path}", error=f"frozen artifact absent at Git commit {commit}: {path}", cwd=cwd
    )


def _version(blob: bytes) -> str:
    try:
        for statement in ast.parse(blob).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SEMANTICS_VERSION" for target in statement.targets
            ):
                value = statement.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    return value.value
    except SyntaxError, ValueError:
        pass
    raise ValueError("committed version.py must define SEMANTICS_VERSION as a string literal")


def canonicalizer_digest(blobs: Iterator[bytes]) -> str:
    digest = sha256()
    for blob in blobs:
        digest.update(len(blob).to_bytes(8, "big"))
        digest.update(blob)
    return digest.hexdigest()


class GitCommitUnavailableError(ValueError):
    """The requested revision cannot be resolved as a commit in this checkout."""


def _resolve_commit(revision: str, cwd: Path | None) -> str:
    revision_info = _git(
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{revision}^{{commit}}",
        cwd=cwd,
    )
    if revision_info.returncode:
        raise GitCommitUnavailableError("unable to resolve the requested Git commit")
    return revision_info.stdout.decode("ascii").strip()


def frozen_manifest(revision: str = "HEAD", *, cwd: Path | None = None) -> tuple[str, dict[str, str]]:
    commit = _resolve_commit(revision, cwd)
    artifacts = {key: _blob(commit, path, cwd) for key, path in _ARTIFACTS.items()}
    canonicalizer = canonicalizer_digest(_blob(commit, path, cwd) for path in _CANONICALIZER)
    return commit, {
        "semantics_version": _version(artifacts["version_sha256"]),
        **{key: sha256(blob).hexdigest() for key, blob in artifacts.items()},
        "canonicalizer_sha256": canonicalizer,
    }


def committed_json_blobs(
    commit: str, pathspec: str, *, recursive: bool = False, cwd: Path | None = None
) -> Iterator[bytes]:
    tree = _git_output(
        "ls-tree",
        *(("-r",) if recursive else ()),
        "-z",
        "--full-tree",
        commit,
        "--",
        pathspec,
        error=f"unable to enumerate {pathspec} at Git commit {commit}",
        cwd=cwd,
    )
    for entry in tree.split(b"\0"):
        header, _, path = entry.partition(b"\t")
        if path.endswith(b".json") and header.startswith((b"100644 blob ", b"100755 blob ")):
            oid = header.split()[-1].decode("ascii")
            yield _git_output(
                "cat-file", "blob", oid, error=f"unable to read {pathspec} blob {oid} at Git commit {commit}", cwd=cwd
            )


@lru_cache(maxsize=128)
def committed_source_digest(revision: str, *, cwd: Path) -> str:
    """Hash package source blobs in the same path order as the imported package."""
    commit = _resolve_commit(revision, cwd)
    if revision != commit:
        raise ValueError("The evaluator revision must identify a Git commit object")
    package = Path("src/placebo")
    tree = _git_output(
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        commit,
        "--",
        package.as_posix(),
        error=f"unable to enumerate package sources at Git commit {commit}",
        cwd=cwd,
    )
    paths = []
    for entry in tree.split(b"\0"):
        header, _, raw_path = entry.partition(b"\t")
        if raw_path.endswith(b".py") and header.startswith((b"100644 blob ", b"100755 blob ")):
            paths.append(Path(raw_path.decode("utf-8")))
    if not paths:
        raise ValueError(f"No Placebo package sources at Git commit {commit}")
    return _source_digest(
        (path.relative_to(package).as_posix(), _blob(commit, path.as_posix(), cwd)) for path in sorted(paths)
    )


def registered_payload_blobs() -> Iterator[bytes]:
    """Read published registry payloads from the installed checkout's committed tree."""
    return committed_json_blobs("HEAD", "registry/", cwd=_PACKAGE)


_build_lock = Lock()
_build_info: BuildInfo | None = None


def read_build_info(*, refresh_status: bool = False) -> BuildInfo:
    """Return build metadata only while the package's imported sources match disk."""
    global _build_info  # noqa: PLW0603 - one process-wide build identity
    with _build_lock:
        if _source_digest(_PACKAGE) != _IMPORTED_SOURCE_SHA256:
            raise ValueError("Placebo sources changed since package import. Please restart the process.")
        if _build_info is None:
            commit, manifest = frozen_manifest(cwd=_PACKAGE)
            dirty = bool(_git_output("status", "--porcelain", error="unable to read Git worktree status", cwd=_PACKAGE))
            _build_info = BuildInfo(SemanticsManifest(**manifest), commit, dirty, _IMPORTED_SOURCE_SHA256)
        elif refresh_status:
            dirty = bool(_git_output("status", "--porcelain", error="unable to read Git worktree status", cwd=_PACKAGE))
            return replace(_build_info, dirty=dirty)
        return _build_info


def forward_worktree_dirty(*, cwd: Path) -> bool:
    return bool(
        _git_output(
            "status",
            "--porcelain",
            "--",
            ".",
            ":(exclude)registry/forward/",
            error="unable to read Git worktree status",
            cwd=cwd,
        )
    )


def read_forward_build_info() -> BuildInfo:
    """Hash the working files that define semantics, including uncommitted changes."""
    if _source_digest(_PACKAGE) != _IMPORTED_SOURCE_SHA256:
        raise ValueError("Placebo sources changed since package import. Please restart the process.")
    checkout = _PACKAGE.parents[1]
    commit = _resolve_commit("HEAD", checkout)
    dirty = forward_worktree_dirty(cwd=checkout)
    artifacts = {key: (checkout / path).read_bytes() for key, path in _ARTIFACTS.items()}
    canonicalizer = canonicalizer_digest((checkout / path).read_bytes() for path in _CANONICALIZER)
    manifest = SemanticsManifest(
        semantics_version=_version(artifacts["version_sha256"]),
        semantics_sha256=sha256(artifacts["semantics_sha256"]).hexdigest(),
        reference_sha256=sha256(artifacts["reference_sha256"]).hexdigest(),
        version_sha256=sha256(artifacts["version_sha256"]).hexdigest(),
        spec_schema_sha256=sha256(artifacts["spec_schema_sha256"]).hexdigest(),
        canonicalizer_sha256=canonicalizer,
    )
    return BuildInfo(manifest, commit, dirty, _IMPORTED_SOURCE_SHA256)
