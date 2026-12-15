"""Event-time helpers.

IEEE-CIS gives ``TransactionDT`` as seconds from an undisclosed reference moment. The
competition community's convention, which we adopt, is that the reference is midnight
UTC on 2017-12-01. The exact date does not matter for modelling; what matters is that
every timestamp is derived the same way, so time order and gaps are preserved.
"""

from datetime import UTC, datetime, timedelta

REFERENCE_START = datetime(2017, 12, 1, tzinfo=UTC)
SECONDS_PER_DAY = 86_400


def to_event_time(transaction_dt: int, reference: datetime = REFERENCE_START) -> datetime:
    """Convert a ``TransactionDT`` offset in seconds into an aware UTC datetime.

    Raises:
        ValueError: if the offset is negative or the reference is not timezone-aware.
    """
    if transaction_dt < 0:
        msg = f"transaction_dt must be >= 0 seconds, got {transaction_dt}"
        raise ValueError(msg)
    if reference.tzinfo is None:
        msg = "reference must be timezone-aware"
        raise ValueError(msg)
    return reference + timedelta(seconds=transaction_dt)


def day_index(transaction_dt: int) -> int:
    """Return the whole day number (0-based) of a ``TransactionDT`` offset."""
    if transaction_dt < 0:
        msg = f"transaction_dt must be >= 0 seconds, got {transaction_dt}"
        raise ValueError(msg)
    return transaction_dt // SECONDS_PER_DAY
