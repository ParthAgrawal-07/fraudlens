from datetime import UTC, datetime, timedelta
from itertools import pairwise

import polars as pl
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from fraudlens.core.leakage import check_split
from fraudlens.core.splits import TimeWindow, rolling_cv_folds, split_windows, time_split

T0 = datetime(2017, 12, 1, tzinfo=UTC)


def _frame(offsets_hours: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "transaction_id": list(range(len(offsets_hours))),
            "event_time": [T0 + timedelta(hours=h) for h in offsets_hours],
            "is_fraud": [i % 2 for i in range(len(offsets_hours))],
        },
        schema={
            "transaction_id": pl.Int64,
            "event_time": pl.Datetime("us", "UTC"),
            "is_fraud": pl.Int8,
        },
    )


def test_split_windows_by_timeline_fraction() -> None:
    windows = split_windows(T0, T0 + timedelta(days=100), gap=timedelta(days=2))
    assert windows.train == TimeWindow(T0, T0 + timedelta(days=70))
    assert windows.val == TimeWindow(T0 + timedelta(days=72), T0 + timedelta(days=85))
    assert windows.test == TimeWindow(T0 + timedelta(days=87), T0 + timedelta(days=100))


@pytest.mark.parametrize(
    ("train", "val", "gap"),
    [(0.0, 0.15, 1), (0.7, 0.3, 1), (0.9, 0.2, 1), (0.7, 0.15, -1), (0.7, 0.15, 30)],
)
def test_split_windows_rejects_bad_settings(train: float, val: float, gap: int) -> None:
    with pytest.raises(ValueError, match=r"need|gap"):
        split_windows(
            T0, T0 + timedelta(days=100), train_frac=train, val_frac=val, gap=timedelta(days=gap)
        )


def test_window_rejects_empty_interval() -> None:
    with pytest.raises(ValueError, match="after start"):
        TimeWindow(T0, T0)


def test_time_split_drops_gap_rows_and_keeps_the_last_event() -> None:
    frame = _frame(list(range(0, 24 * 100, 6)))  # 100 days, every 6 hours
    split = time_split(frame, gap=timedelta(days=2))
    check_split(split)
    assert split.test["event_time"].max() == frame["event_time"].max()
    in_gaps = frame.height - split.train.height - split.val.height - split.test.height
    assert in_gaps == 2 * 2 * 4  # two gaps of two days, four rows a day


def test_time_split_needs_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        time_split(_frame([]))
    with pytest.raises(ValueError, match="distinct"):
        time_split(_frame([5, 5, 5]))


_offsets = st.lists(st.integers(0, 24 * 365), min_size=2, max_size=300).filter(
    lambda xs: max(xs) - min(xs) >= 24 * 30
)


@settings(max_examples=60, deadline=None)
@given(
    _offsets,
    st.floats(0.5, 0.8),
    st.floats(0.05, 0.15),
    st.integers(0, 48),
)
def test_splits_are_disjoint_ordered_and_respect_the_gap(
    offsets: list[int], train_frac: float, val_frac: float, gap_hours: int
) -> None:
    frame = _frame(offsets)
    gap = timedelta(hours=gap_hours)
    span_hours = max(offsets) - min(offsets)
    # settings where a gap would swallow a whole window are rejected (tested separately)
    assume(span_hours * val_frac > gap_hours + 1)
    assume(span_hours * (1 - train_frac - val_frac) > gap_hours + 1)
    split = time_split(frame, train_frac, val_frac, gap)
    check_split(split)  # raises LeakageError on any overlap or gap violation
    total = split.train.height + split.val.height + split.test.height
    assert total <= frame.height
    if split.train.height and split.val.height:
        assert split.val["event_time"].min() >= split.train["event_time"].max() + gap
    if split.val.height and split.test.height:
        assert split.test["event_time"].min() >= split.val["event_time"].max() + gap


@settings(max_examples=60, deadline=None)
@given(_offsets, st.integers(1, 6), st.integers(0, 24))
def test_cv_folds_never_train_on_their_future(
    offsets: list[int], n_folds: int, gap_hours: int
) -> None:
    frame = _frame(offsets)
    folds = rolling_cv_folds(frame, n_folds, timedelta(hours=gap_hours))
    assert [f.index for f in folds] == list(range(n_folds))
    for fold in folds:
        assert fold.val_window.start >= fold.train_window.end + timedelta(hours=gap_hours)
        if fold.train.height and fold.val.height:
            assert fold.val["event_time"].min() > fold.train["event_time"].max()
        ids = set(fold.train["transaction_id"]) & set(fold.val["transaction_id"])
        assert not ids
    # expanding: each fold's training window contains the previous one
    for earlier, later in pairwise(folds):
        assert later.train_window.start == earlier.train_window.start
        assert later.train_window.end > earlier.train_window.end
        assert later.val_window.start > earlier.val_window.start
    # validation windows tile the timeline after the first block without overlapping
    for earlier, later in pairwise(folds):
        assert earlier.val_window.end <= later.val_window.start


def test_cv_folds_reject_bad_settings() -> None:
    frame = _frame([0, 24 * 50])
    with pytest.raises(ValueError, match="n_folds"):
        rolling_cv_folds(frame, 0)
    with pytest.raises(ValueError, match="gap"):
        rolling_cv_folds(frame, 4, timedelta(days=-1))
    with pytest.raises(ValueError, match="shorter"):
        rolling_cv_folds(frame, 4, timedelta(days=20))
