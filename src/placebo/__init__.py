"""Placebo package metadata and the identity of the imported sources."""

from collections.abc import Iterable
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def _source_digest(package: Path | Iterable[tuple[str, bytes]]) -> str:
    digest = sha256()
    sources = (
        ((path.relative_to(package).as_posix(), path.read_bytes()) for path in sorted(package.rglob("*.py")))
        if isinstance(package, Path)
        else package
    )
    for relative_path, data in sources:
        name = relative_path.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


__version__ = version("placebo")
# Package initialization precedes imports of the evaluator and any run entry point.
_IMPORTED_SOURCE_SHA256 = _source_digest(Path(__file__).resolve().parent)
