"""Which columns a tabular model reads, and the row-local columns derived for it.

Everything here looks at one row at a time, so it can never leak information from other
(future) rows. Features that need a user's history live in ``core.features`` (FL-7).

The base set is deliberately small and readable: amount, time of day, card, address and
e-mail fields, the ``c``/``d`` count and time-delta families and the ``m`` match flags.
The 339 anonymous ``v`` columns and the sparse ``id_*`` identity columns are left out of
the baseline; tree models may opt in later through ``extra_numeric``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import polars as pl

from fraudlens.core.splits import EVENT_TIME

#: Row-local columns added by :func:`add_row_features`.
ROW_FEATURES: tuple[str, ...] = ("log_amount", "amount_cents", "hour_of_day", "day_of_week")

_NUMERIC_BASE: tuple[str, ...] = (
    "amount",
    *ROW_FEATURES,
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
)
_NUMERIC_FAMILY = re.compile(r"^(c|d)(\d+)$")
_CATEGORICAL_BASE: tuple[str, ...] = (
    "product_cd",
    "card4",
    "card6",
    "p_email_domain",
    "r_email_domain",
    "device_type",
)
_CATEGORICAL_FAMILY = re.compile(r"^(m)(\d+)$")


@dataclass(frozen=True)
class ModelInputs:
    """The numeric and categorical columns a model reads, in a fixed order."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        overlap = set(self.numeric) & set(self.categorical)
        if overlap:
            msg = f"columns cannot be both numeric and categorical: {sorted(overlap)}"
            raise ValueError(msg)
        if not self.numeric and not self.categorical:
            msg = "a model needs at least one input column"
            raise ValueError(msg)

    @property
    def columns(self) -> tuple[str, ...]:
        return (*self.numeric, *self.categorical)

    def missing_from(self, available: Iterable[str]) -> list[str]:
        have = set(available)
        return [c for c in self.columns if c not in have]


def add_row_features(frame: pl.DataFrame, *, time_col: str = EVENT_TIME) -> pl.DataFrame:
    """Add ``log_amount``, ``amount_cents``, ``hour_of_day`` (UTC) and ``day_of_week``.

    ``amount_cents`` is the fractional part of the amount: amounts converted from another
    currency rarely end in whole units, which makes it a cheap and well-known signal.
    """
    return frame.with_columns(
        log_amount=pl.col("amount").log1p(),
        amount_cents=(pl.col("amount") - pl.col("amount").floor()).round(3),
        hour_of_day=pl.col(time_col).dt.hour().cast(pl.Float64),
        day_of_week=pl.col(time_col).dt.weekday().cast(pl.Float64),
    )


_US_PER_HOUR = 3_600_000_000
_US_PER_DAY = 24 * _US_PER_HOUR
_EPOCH_WEEKDAY = 4  # 1970-01-01 was a Thursday; ISO weekdays run Monday 1 to Sunday 7


def row_feature_arrays(
    amount: npt.ArrayLike, time_us: npt.ArrayLike
) -> dict[str, npt.NDArray[np.float64]]:
    """:func:`add_row_features` for a handful of rows, in NumPy (the scoring API's path).

    Building a Polars frame costs milliseconds per request, so serving computes the same
    four values here. ``time_us`` is microseconds since the epoch, UTC. The training-serving
    tests check that both give identical values (``round`` is half-to-even in both).
    """
    amounts = np.asarray(amount, dtype=np.float64)
    micros = np.asarray(time_us, dtype=np.int64)
    days = np.floor_divide(micros, _US_PER_DAY)
    return {
        "log_amount": np.log1p(amounts),
        "amount_cents": np.round(amounts - np.floor(amounts), 3),
        "hour_of_day": (np.floor_divide(micros, _US_PER_HOUR) % 24).astype(np.float64),
        "day_of_week": ((days + _EPOCH_WEEKDAY - 1) % 7 + 1).astype(np.float64),
    }


def _family(columns: Sequence[str], pattern: re.Pattern[str]) -> list[str]:
    matches = [(m.group(1), int(m.group(2)), c) for c in columns if (m := pattern.match(c))]
    return [c for _, _, c in sorted(matches)]


def select_inputs(columns: Sequence[str], *, extra_numeric: Sequence[str] = ()) -> ModelInputs:
    """The base inputs that are present in ``columns``, plus ``extra_numeric`` (in order).

    Labels, ids, timestamps and the raw entity keys are never inputs.
    """
    present = set(columns)
    missing_extra = [c for c in extra_numeric if c not in present]
    if missing_extra:
        msg = f"extra numeric columns are not in the frame: {missing_extra}"
        raise ValueError(msg)
    base = [c for c in _NUMERIC_BASE if c in present]
    numeric = [*base, *_family(columns, _NUMERIC_FAMILY)]
    numeric += [c for c in extra_numeric if c not in numeric]
    categorical = [c for c in _CATEGORICAL_BASE if c in present]
    categorical += _family(columns, _CATEGORICAL_FAMILY)
    return ModelInputs(numeric=tuple(numeric), categorical=tuple(categorical))
