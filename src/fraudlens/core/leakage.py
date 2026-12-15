"""Checks that a split or a feature never uses information from the future.

These run in tests and inside ``make splits``; a failure raises :class:`LeakageError` and
nothing is written.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta

import polars as pl

from fraudlens.core.splits import EVENT_TIME, TimeSplit

FeatureFn = Callable[[pl.DataFrame], pl.DataFrame]


class LeakageError(AssertionError):
    """Data from the future reached a place it must not."""


def assert_after(
    earlier: pl.DataFrame,
    later: pl.DataFrame,
    *,
    gap: timedelta = timedelta(0),
    names: tuple[str, str] = ("earlier", "later"),
    time_col: str = EVENT_TIME,
) -> None:
    """Every row of ``later`` is at least ``gap`` after the last row of ``earlier``."""
    if earlier.is_empty() or later.is_empty():
        return
    last, first = earlier[time_col].max(), later[time_col].min()
    if not isinstance(last, datetime) or not isinstance(first, datetime):
        msg = f"column {time_col!r} must be a datetime column"
        raise TypeError(msg)
    if first < last + gap:
        msg = f"{names[1]} starts at {first}, before {names[0]} ends ({last}) plus gap {gap}"
        raise LeakageError(msg)


def assert_disjoint(frames: dict[str, pl.DataFrame], key: str = "transaction_id") -> None:
    """No row id appears in more than one split."""
    seen: dict[object, str] = {}
    for name, frame in frames.items():
        for value in frame[key].to_list():
            if value in seen:
                msg = f"{key}={value} is in both {seen[value]} and {name}"
                raise LeakageError(msg)
            seen[value] = name


def check_split(split: TimeSplit, *, time_col: str = EVENT_TIME) -> None:
    """Splits are disjoint, in time order, and separated by the configured gap."""
    gap = split.windows.gap
    assert_after(split.train, split.val, gap=gap, names=("train", "val"), time_col=time_col)
    assert_after(split.val, split.test, gap=gap, names=("val", "test"), time_col=time_col)
    assert_after(split.train, split.test, gap=gap, names=("train", "test"), time_col=time_col)
    assert_disjoint({"train": split.train, "val": split.val, "test": split.test})


def assert_no_future_dependence(
    feature_fn: FeatureFn,
    frame: pl.DataFrame,
    *,
    cutoffs: Sequence[datetime],
    key: str = "transaction_id",
    time_col: str = EVENT_TIME,
) -> None:
    """A feature is point-in-time correct if deleting the future never changes the past.

    For each cutoff, ``feature_fn`` runs on the rows before the cutoff and on the whole
    frame; the feature values of the rows before the cutoff must be identical. A feature
    that peeks at later rows (a user's future mean, a global statistic, a backward fill)
    fails. ``feature_fn`` returns ``key`` plus its feature columns.
    """
    full = feature_fn(frame).sort(key)
    for cutoff in cutoffs:
        past = frame.filter(pl.col(time_col) < cutoff)
        if past.is_empty():
            continue
        on_past = feature_fn(past).sort(key)
        on_full = full.filter(pl.col(key).is_in(past[key].implode()))
        if not on_past.equals(on_full, null_equal=True):
            changed = [
                c for c in on_past.columns if not on_past[c].equals(on_full[c], check_names=False)
            ]
            msg = f"features {changed} for rows before {cutoff} change when later rows are added"
            raise LeakageError(msg)
