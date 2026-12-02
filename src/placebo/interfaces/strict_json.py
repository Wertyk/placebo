"""Decode JSON with unique keys and safe integers as the only numeric values."""

import json
from dataclasses import dataclass, fields

from placebo.domain.spec.errors import UNKNOWN_FIELD, SpecError
from placebo.domain.spec.model import (
    MAX_SAFE_INTEGER,
    Condition,
    Entry,
    Execution,
    Exit,
    Impact,
    Size,
    StrategySpec,
    Universe,
)

_MAX_INTEGER_DIGITS = len(str(MAX_SAFE_INTEGER))
_NON_INTEGER_NUMBER = object()
_SPEC_FIELDS = frozenset(
    field.name
    for model in (StrategySpec, Universe, Entry, Condition, Exit, Size, Execution, Impact)
    for field in fields(model)
)


@dataclass(frozen=True, slots=True)
class _ObjectPairs:
    pairs: list[tuple[str, object]]


def _decode_integer(token: str) -> int:
    if len(token.removeprefix("-")) > _MAX_INTEGER_DIGITS:
        # Carry an out-of-range value to the path-aware check without constructing a huge int.
        return MAX_SAFE_INTEGER + 1
    return int(token)


def _format_path(path: list[str | int]) -> str:
    parts: list[str] = []
    for segment in path:
        if isinstance(segment, int):
            parts.append(f"[{segment}]")
        elif segment in _SPEC_FIELDS:
            parts.append(f".{segment}" if parts else segment)
        else:
            parts.append(f'["{UNKNOWN_FIELD}"]')
    if not parts or parts[0].startswith("["):
        parts.insert(0, "$")
    return "".join(parts)


def _materialize(value: object, path: list[str | int]) -> object:
    if isinstance(value, _ObjectPairs):
        fields: dict[str, object] = {}
        for key, item in value.pairs:
            if key in fields:
                path.append(key)
                raise SpecError(_format_path(path), "duplicate key")
            fields[key] = item
        for key, item in fields.items():
            path.append(key)
            fields[key] = _materialize(item, path)
            path.pop()
        return fields
    if isinstance(value, list):
        items = []
        for i, item in enumerate(value):
            path.append(i)
            items.append(_materialize(item, path))
            path.pop()
        return items
    if type(value) is int and abs(value) > MAX_SAFE_INTEGER:
        raise SpecError(_format_path(path), f"integer magnitude must be less than {MAX_SAFE_INTEGER + 1}")
    if value is _NON_INTEGER_NUMBER:
        raise SpecError(_format_path(path), "expected an integer")
    return value


def _mark_non_integer(_: str) -> object:
    return _NON_INTEGER_NUMBER


def _decode(data: str | bytes) -> object:
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    if data.startswith("\ufeff"):
        raise SpecError("$", "expected UTF-8 without a BOM")
    if "\x00" in data:
        raise SpecError("$", "control character NUL is not allowed")

    # The decoder visits child objects before their parents. Keep the pairs until paths are known.
    decoded = json.loads(
        data,
        object_pairs_hook=_ObjectPairs,
        parse_int=_decode_integer,
        parse_float=_mark_non_integer,
        parse_constant=_mark_non_integer,
    )
    return _materialize(decoded, [])


def loads(data: str | bytes) -> object:
    """Decode unmarked UTF-8 JSON and report errors without retaining the document."""
    try:
        return _decode(data)
    except UnicodeDecodeError:
        failure = SpecError("$", "expected UTF-8 without a BOM")
    except json.JSONDecodeError as error:
        failure = SpecError("$", f"invalid JSON at line {error.lineno}, column {error.colno}")
    except RecursionError:
        failure = SpecError("$", "JSON nesting is too deep")
    except SpecError as error:
        failure = SpecError(error.path, error.message)

    # Raise outside the handler so the decoder's exception and input are discarded.
    del data
    raise failure from None
