"""Port for keeping text unreadable where it is stored (FL-105)."""

from __future__ import annotations

from typing import Protocol


class TextCipher(Protocol):
    def seal(self, text: str, place: str) -> str:
        """``text`` as it is stored. ``place`` names where, so a value moved elsewhere does
        not open."""
        ...

    def open(self, stored: str, place: str) -> str:
        """The text, or ``stored`` itself when it was never encrypted or no key opens it."""
        ...
