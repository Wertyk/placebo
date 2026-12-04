"""Write evidence as strict JSON with stable keys and atomic replacement."""

import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_evidence_json(path: Path, payload: dict[str, object]) -> None:
    document = json.dumps(_finite_values(payload), indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as output:
        output.write(document)
        output.write("\n")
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
