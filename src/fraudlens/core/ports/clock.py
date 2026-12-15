"""Clock port: the only way core code learns the current time."""

from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    """Source of the current time, so time-dependent logic is testable with a fake."""

    def now(self) -> datetime:
        """Return the current time as a timezone-aware UTC datetime."""
        ...
