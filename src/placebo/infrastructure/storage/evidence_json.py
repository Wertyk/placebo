"""Write evidence as strict JSON with stable keys and atomic replacement."""

import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_evidence_json(
    path: Path, payload: dict[str, object], *, canonical: bool = False, max_bytes: int | None = None
) -> None:
    if canonical:
        document = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    else:
        document = json.dumps(_finite_values(payload), indent=2, allow_nan=False)
    data = (document + "\n").encode("utf-8")
    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(f"evidence JSON report exceeds {max_bytes} bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete_on_close=False) as output:
        output.write(data)
        output.close()
        Path(output.name).replace(path)


def _finite_values(value: object) -> object:
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite_values(item) for item in value]
    return value
