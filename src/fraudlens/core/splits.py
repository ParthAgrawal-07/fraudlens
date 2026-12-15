"""Time-based train/validation/test splits and rolling cross-validation folds.

Fraud models are used on transactions that happen *after* training, so every split here is
by event time, never random. Windows are half-open ``[start, end)`` and separated by a
``gap``: rows inside a gap belong to no split. The gap stands in for the delay before fraud
labels are known (chargebacks arrive days to weeks later) and stops user-history features
computed near a boundary from straddling it. Why 70/15/15 and the gap size: ADR-0003.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

EVENT_TIME = "event_time"
_TICK = timedelta(microseconds=1)  # makes the last window include the latest event


@dataclass(frozen=True)
class TimeWindow:
    """Half-open interval ``[start, end)`` of event time."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.end <= self.start:
            msg = f"window end {self.end} must be after start {self.start}"
            raise ValueError(msg)

    def mask(self, time_col: str = EVENT_TIME) -> pl.Expr:
        return (pl.col(time_col) >= self.start) & (pl.col(time_col) < self.end)

    def select(self, frame: pl.DataFrame, time_col: str = EVENT_TIME) -> pl.DataFrame:
        return frame.filter(self.mask(time_col))


@dataclass(frozen=True)
class SplitWindows:
    train: TimeWindow
    val: TimeWindow
    test: TimeWindow
    gap: timedelta


@dataclass(frozen=True)
class TimeSplit:
    windows: SplitWindows
    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame


@dataclass(frozen=True)
class CvFold:
    index: int
    train_window: TimeWindow
    val_window: TimeWindow
    train: pl.DataFrame
    val: pl.DataFrame


def _time_range(frame: pl.DataFrame, time_col: str) -> tuple[datetime, datetime]:
    if frame.is_empty():
        msg = "cannot split an empty frame"
        raise ValueError(msg)
    start, end = frame[time_col].min(), frame[time_col].max()
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        msg = f"column {time_col!r} must be a datetime column"
        raise TypeError(msg)
    if end <= start:
        msg = "need at least two distinct event times to split"
        raise ValueError(msg)
    return start, end + _TICK


def split_windows(
    start: datetime,
    end: datetime,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap: timedelta = timedelta(days=7),
) -> SplitWindows:
    """Cut the timeline ``[start, end)`` into train, val and test windows by fraction.

    Fractions are of the timeline, not of the rows. The test window gets what is left
    (``1 - train_frac - val_frac``). Each gap is taken from the start of the later window,
    so the train window keeps its full share.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        msg = (
            "need 0 < train_frac, 0 < val_frac and train_frac + val_frac < 1, "
            f"got {train_frac} and {val_frac}"
        )
        raise ValueError(msg)
    if gap < timedelta(0):
        msg = f"gap must not be negative, got {gap}"
        raise ValueError(msg)
    span = end - start
    train_end = start + span * train_frac
    val_end = start + span * (train_frac + val_frac)
    val_start, test_start = train_end + gap, val_end + gap
    if val_start >= val_end or test_start >= end:
        msg = f"gap {gap} leaves no room for validation or test in a timeline of {span}"
        raise ValueError(msg)
    return SplitWindows(
        train=TimeWindow(start, train_end),
        val=TimeWindow(val_start, val_end),
        test=TimeWindow(test_start, end),
        gap=gap,
    )


def time_split(
    frame: pl.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap: timedelta = timedelta(days=7),
    *,
    time_col: str = EVENT_TIME,
) -> TimeSplit:
    """Split ``frame`` into train, validation and test by event time with gaps between."""
    start, end = _time_range(frame, time_col)
    windows = split_windows(start, end, train_frac=train_frac, val_frac=val_frac, gap=gap)
    return TimeSplit(
        windows=windows,
        train=windows.train.select(frame, time_col),
        val=windows.val.select(frame, time_col),
        test=windows.test.select(frame, time_col),
    )


def rolling_cv_folds(
    frame: pl.DataFrame,
    n_folds: int = 4,
    gap: timedelta = timedelta(days=7),
    *,
    time_col: str = EVENT_TIME,
) -> list[CvFold]:
    """Expanding-window folds for tuning, meant to run on the training split only.

    The timeline is cut into ``n_folds + 1`` equal blocks. Fold ``k`` (0-based) trains on
    blocks ``0..k`` and validates on block ``k + 1``, minus ``gap`` at its start. Every
    validation window starts after its training window ends, so no fold trains on its future.
    """
    if n_folds < 1:
        msg = f"n_folds must be at least 1, got {n_folds}"
        raise ValueError(msg)
    if gap < timedelta(0):
        msg = f"gap must not be negative, got {gap}"
        raise ValueError(msg)
    start, end = _time_range(frame, time_col)
    block = (end - start) / (n_folds + 1)
    if gap >= block:
        msg = f"gap {gap} is not shorter than one fold block ({block})"
        raise ValueError(msg)
    folds: list[CvFold] = []
    for k in range(n_folds):
        train_window = TimeWindow(start, start + block * (k + 1))
        val_end = end if k == n_folds - 1 else start + block * (k + 2)
        val_window = TimeWindow(train_window.end + gap, val_end)
        folds.append(
            CvFold(
                index=k,
                train_window=train_window,
                val_window=val_window,
                train=train_window.select(frame, time_col),
                val=val_window.select(frame, time_col),
            )
        )
    return folds
