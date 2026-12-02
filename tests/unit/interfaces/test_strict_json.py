from collections.abc import Callable
from traceback import walk_tb

import pytest

from placebo.domain.spec.errors import SpecError
from placebo.interfaces.spec_input import parse_spec_json
from placebo.interfaces.strict_json import loads


@pytest.mark.parametrize(
    ("data", "path"),
    [
        (b'{"name":"first","name":"second"}', "name"),
        (b'[{"a.b":null,"a.b":false}]', '$[0]["<unknown>"]'),
        (b'{"max_age_bars":9007199254740992}', "max_age_bars"),
        (b'{"max_age_bars":0.25}', "max_age_bars"),
        (b'{"entry":{"all":[1e400]}}', "entry.all[0]"),
        (b'{"entry":{"all":[NaN]}}', "entry.all[0]"),
        (b'{"entry":{"all":[Infinity]}}', "entry.all[0]"),
        (b'{"entry":{"all":[-Infinity]}}', "entry.all[0]"),
    ],
)
def test_rejects_invalid_json_at_the_value_path(data: bytes, path: str) -> None:
    with pytest.raises(SpecError) as error:
        loads(data)

    assert error.value.path == path


def test_preserves_keys_in_distinct_objects_and_safe_integers() -> None:
    assert loads('[{"n":9007199254740991},{"n":-9007199254740991}]') == [
        {"n": 2**53 - 1},
        {"n": -(2**53 - 1)},
    ]


@pytest.mark.parametrize(
    ("encoding", "message"),
    [
        ("utf-8-sig", "expected UTF-8 without a BOM"),
        ("utf-16", "expected UTF-8 without a BOM"),
        ("utf-16-le", "control character NUL is not allowed"),
        ("utf-16-be", "control character NUL is not allowed"),
    ],
)
def test_rejects_non_utf8_json_or_bom(encoding: str, message: str) -> None:
    with pytest.raises(SpecError, match=message) as error:
        loads('{"name":"cafe"}'.encode(encoding))

    assert error.value.path == "$"


def test_loads_unmarked_utf8_bytes() -> None:
    assert loads('{"name":"caf\u00e9"}'.encode()) == {"name": "caf\u00e9"}


def test_literal_nul_has_a_control_character_diagnostic() -> None:
    with pytest.raises(SpecError, match=r"^\$: control character NUL is not allowed$"):
        loads(b'{"name":"a\x00b"}')


@pytest.mark.parametrize("parse", [loads, parse_spec_json])
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'{\n  "api_key": "submitted-value-sentinel",\n', "invalid JSON at line 3, column 1"),
        (b'{"api_key":"submitted-value-sentinel\xff"}', "expected UTF-8 without a BOM"),
    ],
)
def test_decoder_errors_keep_only_the_location(parse: Callable[[bytes], object], data: bytes, message: str) -> None:
    with pytest.raises(SpecError) as error:
        parse(data)

    assert vars(error.value) == {"path": "$", "message": message}
    assert error.value.__context__ is None
    assert error.value.__cause__ is None
    assert "submitted-value-sentinel" not in repr(error.value)
    for frame, _ in walk_tb(error.value.__traceback__):
        if frame.f_globals["__name__"] in {"placebo.interfaces.strict_json", "placebo.interfaces.spec_input"}:
            assert "submitted-value-sentinel" not in repr(frame.f_locals)
