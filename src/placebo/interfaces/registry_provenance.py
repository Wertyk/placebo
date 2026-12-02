"""Verify registration provenance against committed Git artifacts."""

import ast
import subprocess
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from shutil import which

from placebo.domain.journal.chain import GENESIS_HASH, TrialEntry, count_trials, verify
from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.spec import canonical, errors, model, normalize
from placebo.domain.spec.errors import SpecError
from placebo.interfaces import spec_input, strict_json

_VERSION_PATH = "src/placebo/domain/semantics/version.py"
_ARTIFACTS = {
    "semantics_sha256": "SEMANTICS_v1.md",
    "reference_sha256": "src/placebo/domain/semantics/reference_v1.py",
    "version_sha256": _VERSION_PATH,
    "spec_schema_sha256": "schemas/spec-v1.schema.json",
}
_CANONICALIZER = (errors, model, normalize, canonical, strict_json, spec_input)


def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
    git = which("git")
    if git is None:
        raise ValueError("Git is required to read registration provenance")
    return subprocess.run([git, "--no-replace-objects", *args], capture_output=True, check=False)  # noqa: S603


def require_publishable_path(path: Path) -> None:
    result = _git("check-ignore", "--quiet", "--no-index", "--", path.as_posix())
    if result.returncode == 0:
        raise ValueError(f"Git ignores publication path {path}. Choose another batch name.")
    if result.returncode != 1:
        raise ValueError("unable to check publication ignore rules from the Git checkout")


def _git_output(*args: str, error: str) -> bytes:
    result = _git(*args)
    if result.returncode:
        raise ValueError(error)
    return result.stdout


def _blob(commit: str, path: str) -> bytes:
    return _git_output(
        "cat-file", "blob", f"{commit}:{path}", error=f"frozen artifact absent at Git commit {commit}: {path}"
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


def _canonicalizer_digest(blobs: Iterator[bytes]) -> str:
    digest = sha256()
    for blob in blobs:
        digest.update(len(blob).to_bytes(8, "big"))
        digest.update(blob)
    return digest.hexdigest()


def frozen_manifest(revision: str = "HEAD") -> tuple[str, dict[str, str]]:
    raw = _git_output(
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{revision}^{{commit}}",
        error="unable to resolve the requested Git commit",
    )
    commit = raw.decode("ascii").strip()
    artifacts = {key: _blob(commit, path) for key, path in _ARTIFACTS.items()}
    canonicalizer = _canonicalizer_digest(
        _blob(commit, "src/" + module.__name__.replace(".", "/") + ".py") for module in _CANONICALIZER
    )
    return commit, {
        "semantics_version": _version(artifacts["version_sha256"]),
        **{key: sha256(blob).hexdigest() for key, blob in artifacts.items()},
        "canonicalizer_sha256": canonicalizer,
    }


def _json_blobs(commit: str, pathspec: str, *, recursive: bool = False) -> Iterator[bytes]:
    tree = _git_output(
        "ls-tree",
        *(("-r",) if recursive else ()),
        "-z",
        "--full-tree",
        commit,
        "--",
        pathspec,
        error=f"unable to enumerate {pathspec} at Git commit {commit}",
    )
    for entry in tree.split(b"\0"):
        header, _, path = entry.partition(b"\t")
        if path.endswith(b".json") and header.startswith((b"100644 blob ", b"100755 blob ")):
            oid = header.split()[-1].decode("ascii")
            yield _git_output(
                "cat-file", "blob", oid, error=f"unable to read {pathspec} blob {oid} at Git commit {commit}"
            )


def _installed_canonicalizer() -> Iterator[bytes]:
    for module in _CANONICALIZER:
        if module.__file__ is None:
            raise ValueError("the installed canonicalizer must include its Python sources")
        yield Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")


def read_trial_journal(raw: bytes) -> tuple[TrialEntry, ...]:
    try:
        document = strict_json.loads(raw)
    except ValueError as error:
        raise ValueError(f"invalid journal JSON at {error}") from None
    if not isinstance(document, list) or any(not isinstance(row, dict) for row in document):
        raise ValueError("journal must be a JSON array of trial entries")
    try:
        entries = tuple(TrialEntry(**row) for row in document)
    except TypeError, ValueError:
        raise ValueError("journal contains an invalid trial entry") from None
    failed_at = verify(entries)
    if failed_at is not None:
        raise ValueError(f"journal hash chain is invalid at entry {failed_at}")
    return entries


def journal_commitment(entries: tuple[TrialEntry, ...], specs: tuple[str, ...]) -> tuple[int, str]:
    if set(specs).difference(entry.spec_sha256 for entry in entries):
        raise ValueError("journal must include every batch spec digest")
    return count_trials(entries), entries[-1].entry_hash if entries else GENESIS_HASH


def _required_spec_digests(payload: RegistrationPayload) -> set[str]:
    if payload.journal_head is None:
        return set(payload.specs)
    path = f"registry/journals/{payload.journal_head}.json"
    blob = next(_json_blobs(payload.git_commit, path), None)
    if blob is None:
        raise ValueError(f"journal {path} is absent at Git commit {payload.git_commit}")
    entries = read_trial_journal(blob)
    count, head = journal_commitment(entries, payload.specs)
    if head != payload.journal_head:
        raise ValueError("committed journal head does not match the payload")
    if count != payload.n_trials:
        raise ValueError("committed journal trial count does not match the payload")
    return {entry.spec_sha256 for entry in entries}


def verify_provenance(payload: RegistrationPayload, manifest: dict[str, str] | None = None) -> None:
    if manifest is None:
        commit, manifest = frozen_manifest(payload.git_commit)
        if commit != payload.git_commit:
            raise ValueError("git_commit must identify a Git commit object")
    if manifest != payload.semantics:
        raise ValueError(f"payload semantics manifest does not match Git commit {payload.git_commit}")
    # Compare against trusted installed sources before parsing; a payload can name arbitrary local Git objects.
    if _canonicalizer_digest(_installed_canonicalizer()) != manifest["canonicalizer_sha256"]:
        raise ValueError(f"installed canonicalizer differs from Git commit {payload.git_commit}")

    missing = _required_spec_digests(payload)
    for blob in _json_blobs(payload.git_commit, "specs/", recursive=True):
        try:
            digest = canonical.spec_sha256(spec_input.parse_spec_json(blob))
        except SpecError:
            continue
        missing.discard(digest)
        if not missing:
            return
    kind = "spec" if payload.journal_head is None else "journal spec"
    raise ValueError(
        f"no committed {kind} preimage at Git commit {payload.git_commit} for {', '.join(sorted(missing))}"
    )
