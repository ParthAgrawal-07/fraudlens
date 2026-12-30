"""Sealing the audit trail so a change to it shows (FL-105, ADR-0043).

Every entry carries a seal: an HMAC-SHA256 over its number, its time, its text and the seal of
the entry before. Changing, removing, adding or reordering an entry breaks the chain from there
on. With a key that Redis does not hold, whoever can write to Redis cannot make a new chain
either. Framework-free: the adapter stores what this module computes.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

#: What the first entry of a trail has for the seal before it.
START = "0" * 64
MIN_KEY = 32


@dataclass(frozen=True, slots=True)
class Sealed:
    """One entry as it is stored: all but ``body`` is what the chain adds."""

    number: int
    at_ms: int
    body: str
    previous: str
    key_id: str  # which key made the seal; empty: none was set
    seal: str


@dataclass(frozen=True, slots=True)
class SealCheck:
    entries: int
    sealed: int
    #: Sealed with a key; without one a seal shows a careless change, not a skilled one.
    keyed: int
    problem: str | None = None
    newest: Sealed | None = None


class Sealer:
    """Makes seals with the newest key and checks them with any of them."""

    def __init__(self, keys: tuple[str, ...] = ()) -> None:
        self._keys = {_key_id(key): key.encode() for key in keys}
        self.key_id = _key_id(keys[0]) if keys else ""

    @classmethod
    def parse(cls, spec: str) -> Sealer:
        """Read keys separated by commas, the newest first."""
        keys = tuple(part.strip() for part in re.split(r"[,\n]", spec) if part.strip())
        if any(len(key) < MIN_KEY for key in keys):
            raise ValueError(f"FRAUDLENS_AUDIT_KEYS: a key needs at least {MIN_KEY} characters")
        return cls(keys)

    def seal(self, body: str, at_ms: int, after: tuple[int, str] | None) -> Sealed:
        """The entry that follows ``after`` (its number and seal; None: the first)."""
        number, previous = (after[0] + 1, after[1]) if after else (1, START)
        made = self._mac(self.key_id, number, at_ms, body, previous)
        return Sealed(number, at_ms, body, previous, self.key_id, made)

    def check(self, entries: Iterable[Sealed | None], head: tuple[int, str] | None) -> SealCheck:
        """Follow the chain from the oldest entry kept to ``head``, the newest one as stored
        beside the trail. ``None`` is an entry without a seal: those from before the trail was
        sealed are only counted, a later one is a problem. The first problem is the one told."""
        total = sealed = keyed = 0
        last: Sealed | None = None
        problem: str | None = None
        for entry in entries:
            total += 1
            if entry is None:
                if last is not None:
                    problem = problem or f"an entry after number {last.number} has no seal"
                continue
            sealed += 1
            keyed += bool(entry.key_id)
            problem = problem or self._fault(entry, last)
            last = entry
        if problem is None and head != ((last.number, last.seal) if last else None):
            problem = "the newest entries are missing"
        return SealCheck(total, sealed, keyed, problem, last)

    def _fault(self, entry: Sealed, last: Sealed | None) -> str | None:
        if entry.key_id and entry.key_id not in self._keys:
            return f"entry {entry.number} was sealed with a key that is not configured"
        if last is not None and last.key_id and not entry.key_id:
            return f"entry {entry.number} was sealed without the key"
        made = self._mac(entry.key_id, entry.number, entry.at_ms, entry.body, entry.previous)
        if not hmac.compare_digest(made, entry.seal):
            return f"entry {entry.number} was changed"
        if last is not None and (entry.number, entry.previous) != (last.number + 1, last.seal):
            return f"entries are missing or moved after number {last.number}"
        return None

    def _mac(self, key_id: str, number: int, at_ms: int, body: str, previous: str) -> str:
        text = f"{key_id}\n{number}\n{at_ms}\n{previous}\n{body}"
        return hmac.new(self._keys.get(key_id, b""), text.encode(), hashlib.sha256).hexdigest()


def _key_id(key: str) -> str:
    return hashlib.sha256(b"audit-key:" + key.encode()).hexdigest()[:8]


def from_fields(fields: Mapping[str, str], body_field: str) -> Sealed | None:
    """A stored entry, or None when it has no seal."""
    try:
        return Sealed(
            int(fields["n"]),
            int(fields["t"]),
            fields[body_field],
            fields["p"],
            fields["k"],
            fields["s"],
        )
    except (KeyError, ValueError):
        return None
