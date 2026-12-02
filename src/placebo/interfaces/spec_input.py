"""Read a strategy spec at an external JSON boundary."""

from placebo.domain.spec.errors import SpecError
from placebo.domain.spec.model import StrategySpec
from placebo.domain.spec.normalize import parse_spec
from placebo.interfaces.strict_json import loads

MAX_SPEC_BYTES = 64 * 1024


def parse_spec_json(raw: bytes) -> StrategySpec:
    """Decode strict UTF-8 JSON bytes and validate the resulting strategy."""
    try:
        if type(raw) is not bytes:
            raise SpecError("$", "expected JSON bytes")
        if len(raw) > MAX_SPEC_BYTES:
            raise SpecError("$", f"spec exceeds {MAX_SPEC_BYTES} bytes")
        document = loads(raw)
    finally:
        # Keep decoder errors free of the submitted body in this frame too.
        del raw
    try:
        if not isinstance(document, dict):
            raise SpecError("$", "expected an object")
        return parse_spec(document)
    except SpecError as error:
        path, message = error.path, error.message
    finally:
        del document
    raise SpecError(path, message) from None
