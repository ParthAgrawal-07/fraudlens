"""Clock adapter backed by the system clock."""

from datetime import UTC, datetime


class SystemClock:
    """Implements :class:`fraudlens.core.ports.Clock` with ``datetime.now(UTC)``."""

    def now(self) -> datetime:
        return datetime.now(UTC)
