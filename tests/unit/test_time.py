from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fraudlens.core.time import REFERENCE_START, day_index, to_event_time


def test_zero_offset_is_the_reference() -> None:
    assert to_event_time(0) == REFERENCE_START


def test_one_day_offset() -> None:
    assert to_event_time(86_400) == datetime(2017, 12, 2, tzinfo=UTC)


@given(st.integers(min_value=0, max_value=10**9), st.integers(min_value=0, max_value=10**9))
def test_order_and_gaps_are_preserved(a: int, b: int) -> None:
    assert to_event_time(b) - to_event_time(a) == timedelta(seconds=b - a)


def test_negative_offset_is_rejected() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        to_event_time(-1)


def test_naive_reference_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        to_event_time(10, reference=datetime(2017, 12, 1))  # noqa: DTZ001


@pytest.mark.parametrize(
    ("offset", "expected"), [(0, 0), (86_399, 0), (86_400, 1), (86_400 * 30 + 5, 30)]
)
def test_day_index(offset: int, expected: int) -> None:
    assert day_index(offset) == expected


def test_day_index_rejects_negative() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        day_index(-5)
