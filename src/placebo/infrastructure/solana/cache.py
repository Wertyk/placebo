"""Atomic disk storage for finalized RPC data and signature checkpoints."""

import hashlib
import json
import re
from os import stat_result
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile

_NAMESPACES = {"block-times", "signature-pages", "transactions"}
_ENTRY = re.compile(r"[0-9a-f]{64}\.json")


class SolanaCache:
    def __init__(self, root: Path, genesis_hash: str) -> None:
        self._root = root / "chains" / genesis_hash

    def _path(self, namespace: str, *key: str) -> Path:
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        return self._root / namespace / f"{digest}.json"

    def get(self, namespace: str, *key: str) -> object:
        try:
            return json.loads(self._path(namespace, *key).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def discard(self, namespace: str, *key: str) -> None:
        self._path(namespace, *key).unlink(missing_ok=True)

    def put(self, value: object, namespace: str, *key: str) -> None:
        path = self._path(namespace, *key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(value, handle, separators=(",", ":"))
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def prune_solana_cache(root: Path, *, now: float, max_age_seconds: int, max_bytes: int) -> int:
    """Evict only reconstructible RPC entries, oldest first."""
    chains = root / "chains"
    if root.is_symlink() or chains.is_symlink() or not chains.is_dir():
        return 0
    entries: list[tuple[Path, stat_result]] = []
    for chain in chains.iterdir():
        if chain.is_symlink() or not chain.is_dir():
            continue
        for namespace in _NAMESPACES:
            entries.extend(_entries(chain / namespace))

    removed = 0
    total = sum(_disk_bytes(stamp) for _, stamp in entries)
    for path, stamp in sorted(entries, key=lambda entry: (entry[1].st_mtime_ns, entry[0])):
        if now - stamp.st_mtime < max_age_seconds and total <= max_bytes:
            break
        try:
            current = path.lstat()
            if not samestat(current, stamp) or current.st_mtime_ns != stamp.st_mtime_ns:
                continue
            path.unlink()
        except FileNotFoundError:
            pass
        else:
            removed += 1
        total -= _disk_bytes(stamp)
    return removed


def _disk_bytes(stamp: stat_result) -> int:
    return max(stamp.st_size, getattr(stamp, "st_blocks", 0) * 512)


def _entries(directory: Path) -> list[tuple[Path, stat_result]]:
    entries = []
    if directory.is_symlink() or not directory.is_dir():
        return entries
    for path in directory.iterdir():
        if _ENTRY.fullmatch(path.name) is None:
            continue
        try:
            stamp = path.lstat()
        except FileNotFoundError:
            continue
        if S_ISREG(stamp.st_mode):
            entries.append((path, stamp))
    return entries
