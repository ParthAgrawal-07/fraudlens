"""Text encrypted with AES-256-GCM before it is stored (FL-105, ADR-0043).

``enc:1:<key id>:<nonce and ciphertext, base64>``. Text without that prefix is plain, so
turning encryption on needs no migration: old text stays readable and is encrypted when it is
next written. A value that no configured key opens is handed back as it is stored, so it
survives being read and written without its key.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PREFIX = "enc:1:"
KEY_BYTES = 32
_NONCE = 12


def new_key() -> str:
    """A random 256-bit key in base64."""
    return base64.b64encode(os.urandom(KEY_BYTES)).decode("ascii")


class AesText:
    """Implements :class:`fraudlens.core.ports.TextCipher`."""

    def __init__(self, keys: tuple[bytes, ...]) -> None:
        if not keys or any(len(key) != KEY_BYTES for key in keys):
            raise ValueError(f"FRAUDLENS_DATA_KEYS: each key must be {KEY_BYTES} bytes in base64")
        self._keys = {hashlib.sha256(key).hexdigest()[:8]: AESGCM(key) for key in keys}
        self._newest = next(iter(self._keys))

    @classmethod
    def parse(cls, spec: str) -> AesText | None:
        """Keys separated by commas, the newest first: it encrypts, all of them decrypt. None
        without any."""
        parts = [part.strip() for part in re.split(r"[,\n]", spec) if part.strip()]
        if not parts:
            return None
        try:
            return cls(tuple(base64.b64decode(part, validate=True) for part in parts))
        except binascii.Error:
            raise ValueError("FRAUDLENS_DATA_KEYS: each key must be base64") from None

    def seal(self, text: str, place: str) -> str:
        if text.startswith(PREFIX) and self.open(text, place) == text:
            return text  # still encrypted, with a key we do not have: keep it
        nonce = os.urandom(_NONCE)
        data = nonce + self._keys[self._newest].encrypt(nonce, text.encode(), place.encode())
        return f"{PREFIX}{self._newest}:{base64.b64encode(data).decode('ascii')}"

    def open(self, stored: str, place: str) -> str:
        if not stored.startswith(PREFIX):
            return stored
        key_id, _, data = stored.removeprefix(PREFIX).partition(":")
        key = self._keys.get(key_id)
        if key is None:
            return stored
        try:
            raw = base64.b64decode(data, validate=True)
            return key.decrypt(raw[:_NONCE], raw[_NONCE:], place.encode()).decode()
        except (binascii.Error, InvalidTag, ValueError):
            return stored
