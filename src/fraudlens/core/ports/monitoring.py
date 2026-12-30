"""Score log port: where the scoring service leaves a copy of each scored transaction.

The drift job (FL-20) reads the most recent entries and compares their features and
scores with the training reference. Adapters: Redis Streams in serving.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from fraudlens.core.seal import SealCheck


class ScoreLog(Protocol):
    def record(self, entry: Mapping[str, Any]) -> None:
        """Append one scored transaction (JSON-safe values only)."""
        ...

    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        """The latest ``count`` entries, oldest first."""
        ...

    def before(self, count: int, cursor: str | None) -> Sequence[tuple[str, Mapping[str, Any]]]:
        """Up to ``count`` entries older than ``cursor`` (None: from the newest), newest
        first, each with its own cursor (FL-88)."""
        ...

    def matching(
        self, field: str, value: object, count: int, cursor: str | None
    ) -> Sequence[tuple[str, Mapping[str, Any]]] | None:
        """Like :meth:`before`, from an index, for entries whose ``field`` (transaction_id,
        user_key or device_key) may be ``value``; the caller still compares them. None when
        the index does not cover the whole log (FL-91)."""
        ...


class AuditLog(Protocol):
    """FL-73: an append-only record of who changed what (labels, cases, access refusals).

    Entries are JSON-safe mappings with at least ``action`` and ``actor``; the adapter adds
    the time it stored them as ``at``. Old entries are dropped after the retention period.
    """

    def record(self, entry: Mapping[str, Any]) -> None:
        """Append one entry."""
        ...

    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        """The latest ``count`` entries, newest first."""
        ...

    def before(self, count: int, cursor: str | None) -> Sequence[tuple[str, Mapping[str, Any]]]:
        """Up to ``count`` entries older than ``cursor`` (None: from the newest), newest
        first, each with its own cursor (FL-88)."""
        ...

    def check(self) -> SealCheck:
        """Whether the entries kept are the ones that were written (FL-105)."""
        ...


@dataclass(frozen=True, slots=True)
class DeadLetter:
    """FL-101: a record that could not be stored where it belongs."""

    id: str
    kind: str  # "score" or "audit"
    reason: str
    at: str
    entry: Mapping[str, Any]


class DeadLetters(Protocol):
    """FL-101: where records go that their store refused, until someone looks."""

    def add(self, kind: str, reason: str, entry: Mapping[str, Any]) -> None: ...

    def recent(self, count: int) -> Sequence[DeadLetter]:
        """The latest ``count``, newest first."""
        ...

    def remove(self, letter_id: str) -> None: ...
