import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def spike_raw() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "specs" / "examples" / "spike.json"
    return json.loads(path.read_text(encoding="utf-8"))
