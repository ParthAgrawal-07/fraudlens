"""A deliberately slow, obviously-correct reference for every feature aggregation.

For each row it filters the whole table in plain Python, so it is easy to check by eye
against the definitions in ``core/features/definitions.py``. The property tests compare
the fast offline engine with it on random tables.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from fraudlens.core.features.definitions import Aggregation, FeatureConfig, FeatureSpec

Row = dict[str, Any]


def _rate(rows: Sequence[Row], t: datetime, config: FeatureConfig) -> tuple[float, float]:
    known = [r for r in rows if r["event_time"] + config.label_delay < t]
    return float(len(known)), float(sum(r["is_fraud"] for r in known))


def reference_value(  # noqa: PLR0911 - one return per aggregation reads best here
    spec: FeatureSpec, row: Row, rows: Sequence[Row], config: FeatureConfig
) -> float | None:
    entity = row[spec.entity]
    if entity is None:
        return None
    t = row["event_time"]
    mine = [r for r in rows if r[spec.entity] == entity]
    earlier = [r for r in mine if r["event_time"] < t]
    match spec.aggregation:
        case Aggregation.COUNT:
            assert spec.window is not None
            return float(sum(1 for r in earlier if r["event_time"] >= t - spec.window))
        case Aggregation.SUM:
            assert spec.window is not None
            assert spec.source is not None
            return float(sum(r[spec.source] for r in earlier if r["event_time"] >= t - spec.window))
        case Aggregation.SECONDS_SINCE_LAST:
            if not earlier:
                return None
            return (t - max(r["event_time"] for r in earlier)).total_seconds()
        case Aggregation.ZSCORE:
            assert spec.source is not None
            past = np.array([r[spec.source] for r in earlier], dtype=float)
            if past.size < 2:
                return None
            mean, std = past.mean(), past.std(ddof=1)
            if std**2 <= 1e-12 * (mean**2 + 1.0):
                return None
            return float((row[spec.source] - mean) / std)
        case Aggregation.TARGET_RATE:
            n_all, f_all = _rate(rows, t, config)
            if n_all == 0:
                return None
            prior = f_all / n_all
            n, f = _rate(mine, t, config)
            m = config.prior_strength
            return (f + m * prior) / (n + m)
        case Aggregation.IS_NEW:
            assert spec.source is not None
            value = row[spec.source]
            if value is None:
                return None
            return 0.0 if any(r[spec.source] == value for r in earlier) else 1.0


def reference_features(
    frame: pl.DataFrame, specs: Sequence[FeatureSpec], config: FeatureConfig
) -> pl.DataFrame:
    rows = frame.to_dicts()
    data: dict[str, list[Any]] = {"transaction_id": [r["transaction_id"] for r in rows]}
    for spec in specs:
        data[spec.name] = [reference_value(spec, r, rows, config) for r in rows]
    schema = {"transaction_id": pl.Int64, **{s.name: pl.Float64 for s in specs}}
    return pl.DataFrame(data, schema=schema).sort("transaction_id")


def assert_frames_close(actual: pl.DataFrame, expected: pl.DataFrame, rel: float = 1e-7) -> None:
    assert actual.columns == expected.columns
    assert actual["transaction_id"].to_list() == expected["transaction_id"].to_list()
    for column in actual.columns[1:]:
        for i, (a, e) in enumerate(
            zip(actual[column].to_list(), expected[column].to_list(), strict=True)
        ):
            if a is None or e is None:
                assert (a, e) == (None, None), f"{column} row {i}: {a} vs {e}"
            else:
                assert math.isclose(a, e, rel_tol=rel, abs_tol=1e-9), (
                    f"{column} row {i}: {a} vs {e}"
                )
