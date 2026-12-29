"""Cache port: short-lived answers that are costly to work out (FL-88)."""

from typing import Protocol


class Cache(Protocol):
    def get(self, key: str) -> str | None:
        """The stored text, or None when there is none or the cache cannot be reached."""
        ...

    def set(self, key: str, value: str, ttl_s: int) -> None:
        """Keep ``value`` for ``ttl_s`` seconds. Never fails: a lost write is a later miss."""
        ...

    def claim(self, key: str, ttl_s: int) -> bool:
        """True for one caller of all instances until ``ttl_s`` seconds are over (FL-106).
        Also True when the cache cannot be reached: work done twice beats work not done."""
        ...
