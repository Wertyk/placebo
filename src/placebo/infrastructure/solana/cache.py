"""Atomic disk storage for finalized RPC data and signature checkpoints."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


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
