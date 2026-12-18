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
