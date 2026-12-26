"""Score log port: where the scoring service leaves a copy of each scored transaction.

The drift job (FL-20) reads the most recent entries and compares their features and
scores with the training reference. Adapters: Redis Streams in serving.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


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
