"""Probe transactions for behavioural tests (FL-10).

A probe is one transaction appended to a card's history. Its features are computed by the
real point-in-time engine (``core.features.compute_features``) over history + probe, so a
perturbation such as "20 transactions in the last hour" flows through the same code as
production features, and the probe is scored by the model under test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

import polars as pl

from fraudlens.adapters.lightgbm_model import LightgbmModel
from fraudlens.core.features import compute_features
from fraudlens.core.model_inputs import add_row_features

Row = dict[str, Any]


def score_probes(model: LightgbmModel, history: pl.DataFrame, probes: Sequence[Row]) -> list[float]:
    """Score each probe on its own against ``history`` (probes never see each other)."""
    return [score_probe(model, history, probe) for probe in probes]


def score_probe(
    model: LightgbmModel, history: pl.DataFrame, probe: Row, extra: Sequence[Row] = ()
) -> float:
    """Append ``extra`` rows and ``probe`` to ``history``, compute features, score the probe."""
    rows = pl.DataFrame([*extra, probe], schema=history.schema)
    frame = pl.concat([history, rows])
    features = compute_features(frame)
    scored = add_row_features(frame.join(features, on="transaction_id", how="left"))
    target = scored.filter(pl.col("transaction_id") == probe["transaction_id"])
    return float(model.predict_frame(target)[0])


def burst(
    probe: Row, count: int, next_id: int, *, within: timedelta = timedelta(minutes=50)
) -> list[Row]:
    """``count`` copies of ``probe`` spread over ``within`` before it, labelled legitimate."""
    step = within / count
    return [
        {
            **probe,
            "transaction_id": next_id + i,
            "event_time": probe["event_time"] - within + step * i,
            "is_fraud": 0,
        }
        for i in range(count)
    ]


def with_changes(probe: Mapping[str, Any], **changes: Any) -> Row:
    return {**probe, **changes}
