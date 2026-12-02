import json
from collections.abc import Callable
from traceback import TracebackException
from typing import Any
from unittest.mock import Mock

import pytest

from placebo.domain.spec.errors import SpecError
from placebo.interfaces import spec_input, strict_json
from placebo.interfaces.spec_input import parse_spec_json


def test_rejects_65537_bytes_before_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    decode = Mock(side_effect=AssertionError("oversized input reached the decoder"))
    monkeypatch.setattr(spec_input, "loads", decode)

    with pytest.raises(SpecError, match=r"^\$: spec exceeds 65536 bytes$"):
        parse_spec_json(b" " * 65_537)

    decode.assert_not_called()


def test_accepts_a_spec_at_the_size_limit(spike_raw: dict[str, Any]) -> None:
    raw = json.dumps(spike_raw).encode()

    assert parse_spec_json(raw.ljust(65_536)) == parse_spec_json(raw)


def test_large_unknown_array_does_not_render_paths_during_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    render = Mock(side_effect=AssertionError("decoding rendered an unused path"))
    monkeypatch.setattr(strict_json, "_format_path", render)
    raw = b'{"' + b"x" * 30_000 + b'":[' + b"0," * 16_000 + b"0]}"

    with pytest.raises(SpecError, match="unknown field") as error:
        parse_spec_json(raw)

    assert error.value.path == '$["<unknown>"]'
    render.assert_not_called()


def _with_unknown_field(raw: dict[str, Any]) -> bytes:
    return json.dumps({**raw, "api_key": "audit-marker-only"}).encode()


def _with_wrong_root(_: dict[str, Any]) -> bytes:
    return b'["audit-marker-only"]'


@pytest.mark.parametrize(("make_input", "path"), [(_with_unknown_field, '$["<unknown>"]'), (_with_wrong_root, "$")])
def test_validation_traceback_drops_the_document(
    spike_raw: dict[str, Any], make_input: Callable[[dict[str, Any]], bytes], path: str
) -> None:
    with pytest.raises(SpecError) as error:
        parse_spec_json(make_input(spike_raw))

    assert error.value.path == path
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    trace = TracebackException.from_exception(error.value, capture_locals=True)
    assert "audit-marker-only" not in "".join(trace.format())
