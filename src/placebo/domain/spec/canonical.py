"""Deterministic JSON bytes and the SHA-256 registration digest."""

import json
from dataclasses import asdict
from hashlib import sha256

from placebo.domain.spec.model import StrategySpec
from placebo.domain.spec.normalize import normalize


def canonical_bytes(spec: StrategySpec) -> bytes:
    """Revalidate and serialize the normalized spec as compact, ASCII-only JSON."""
    raw = asdict(normalize(spec))
    del raw["name"]
    for condition in raw["entry"]["all"]:
        for key in ("n", "m"):
            if condition[key] is None:
                del condition[key]
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def spec_sha256(spec: StrategySpec) -> str:
    """Return the lower-case SHA-256 hex digest of the canonical bytes."""
    return sha256(canonical_bytes(spec)).hexdigest()
