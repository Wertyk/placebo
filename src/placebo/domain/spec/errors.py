"""Validation errors and field paths for the v1 strategy spec."""

import json

UNKNOWN_FIELD = "<unknown>"


class SpecError(ValueError):
    """An invalid specification field and its location in the input."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}")


def field_path(parent: str, field: str) -> str:
    """Append a field to a JSON path, quoting keys that contain punctuation."""
    if not field.isidentifier():
        return f"{parent}[{json.dumps(field)}]"
    return field if parent == "$" else f"{parent}.{field}"
