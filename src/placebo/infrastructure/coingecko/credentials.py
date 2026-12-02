"""Recognize credentials and reflected encodings without exposing their values."""

from base64 import b64encode, urlsafe_b64encode
from collections.abc import Iterable
from urllib.parse import unquote, unquote_plus

from pydantic import SecretStr

KEY_HEADER = "x-cg-pro-api-key"


def _base64_forms(key: bytes) -> set[str]:
    forms: set[str] = set()
    for encode in (b64encode, urlsafe_b64encode):
        complete = encode(key).decode("ascii")
        forms.update((complete, complete.rstrip("=")))
        for prefix_size in range(3):
            # Keep only sextets wholly inside the key. Neighboring bytes can
            # change the first and last sextets at non-aligned boundaries.
            first = (prefix_size * 8 + 5) // 6
            last = (prefix_size + len(key)) * 8 // 6
            inner = encode(bytes(prefix_size) + key)[first:last].decode("ascii")
            if inner:
                forms.add(inner)
    return forms


class CredentialGuard:
    def __init__(self, secret: SecretStr | None) -> None:
        self._secret = secret
        raw = self.value()
        key = raw.encode()
        self._sensitive = (raw, *_base64_forms(key)) if key else ()
        # A lower-case representation matches either hex case, including mixed
        # case across percent escapes.
        self._insensitive = (key.hex(), "".join(f"%{byte:02x}" for byte in key)) if key else ()
        self._form_encoded = " " in raw

    def value(self) -> str:
        return self._secret.get_secret_value() if self._secret is not None else ""

    def contains(self, value: object) -> bool:
        return bool(self._sensitive) and any(self._contains_text(text) for text in _texts(value))

    def _contains_text(self, text: str) -> bool:
        # Check whole strings, including URLs. Percent decoding also catches
        # partially encoded values and percent-escaped Base64 characters.
        normalized = unquote(text)
        candidates = (text, normalized, unquote_plus(text)) if self._form_encoded else (text, normalized)
        return any(
            any(form in candidate for form in self._sensitive)
            or any(form in candidate.lower() for form in self._insensitive)
            for candidate in candidates
        )


def _texts(value: object) -> Iterable[str]:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list | tuple):
            pending.extend(item)
        elif isinstance(item, str):
            yield item
        elif isinstance(item, int | float):
            yield str(item)
