"""Published registrations pin the frozen semantics: editing a frozen file must fail here."""

import subprocess
from hashlib import sha256
from pathlib import Path
from shutil import which

import pytest

from placebo.domain.registry.payload import RegistrationPayload
from placebo.domain.semantics.version import SEMANTICS_VERSION
from placebo.domain.spec.canonical import spec_sha256
from placebo.interfaces.registry_provenance import frozen_manifest, verify_provenance
from placebo.interfaces.spec_input import parse_spec_json

ROOT = Path(__file__).resolve().parents[1]
# The sha256 of each payload carried by its finalized mainnet memo. A new batch adds its digest here once finalized.
REGISTERED = {
    "batch-1": "1bc09db8adf7fe97d96697e368d5ef8fea945bd722cf1342a04c425c7615de93",
    "batch-2": "6dce9c2b9ddd5f73ae478e5ae95d71b828572bc19a5ddbb971bc78bf12ac9a60",
}
# Listed independently of interfaces/registry_provenance.py so a change there cannot silently shrink the freeze.
FROZEN_FILES = {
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


def _regular_file(relative: str) -> bytes:
    path = ROOT / relative
    # A symlink anywhere on the path would hash the target here while Git stores the link text as the blob.
    assert path.resolve() == ROOT / relative, f"{relative} must not go through a symlink"
    assert path.is_file(), f"{relative} must be a regular file"
    return path.read_bytes()


def _working_tree_manifest() -> dict[str, str]:
    canonicalizer = sha256()
    for relative in CANONICALIZER:
        blob = _regular_file(relative)
        canonicalizer.update(len(blob).to_bytes(8, "big"))
        canonicalizer.update(blob)
    return {
        "semantics_version": SEMANTICS_VERSION,
        **{key: sha256(_regular_file(relative)).hexdigest() for key, relative in FROZEN_FILES.items()},
        "canonicalizer_sha256": canonicalizer.hexdigest(),
    }


def _payload(batch: str) -> tuple[bytes, RegistrationPayload]:
    raw = _regular_file(f"registry/{batch}.json")
    assert sha256(raw).hexdigest() == REGISTERED[batch], f"{batch}.json differs from its finalized memo digest"
    return raw, RegistrationPayload.from_json(raw)


def _has_commit(commit: str) -> bool:
    git = which("git")
    if git is None:
        return False
    result = subprocess.run(  # noqa: S603
        [git, "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True, check=False
    )
    return result.returncode == 0


def test_every_published_payload_is_pinned() -> None:
    assert {path.stem for path in (ROOT / "registry").glob("*.json")} == set(REGISTERED)


@pytest.mark.parametrize("batch", sorted(REGISTERED))
def test_registered_payload_pins_frozen_semantics(batch: str) -> None:
    raw, payload = _payload(batch)

    assert raw == payload.canonical_bytes()
    assert payload.batch == batch
    assert dict(payload.semantics) == _working_tree_manifest()
    assert frozen_manifest("HEAD", cwd=ROOT)[1] == dict(payload.semantics), "committed frozen blobs drifted"


@pytest.mark.parametrize("batch", sorted(REGISTERED))
def test_registered_specs_stay_unchanged_in_the_tree(batch: str) -> None:
    _, payload = _payload(batch)
    present = {spec_sha256(parse_spec_json(path.read_bytes())) for path in (ROOT / "specs").rglob("*.json")}

    assert set(payload.specs) <= present


@pytest.mark.parametrize("batch", sorted(REGISTERED))
def test_registered_payload_provenance_holds_at_its_git_commit(batch: str) -> None:
    _, payload = _payload(batch)
    if not _has_commit(payload.git_commit):
        pytest.skip(f"Git history lacks {payload.git_commit}; fetch the full history to check provenance")

    verify_provenance(payload, cwd=ROOT)
