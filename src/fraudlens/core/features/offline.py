"""Offline feature engine: every ``FeatureSpec`` computed with Polars over a whole table.

Rows are sorted by ``(event_time, transaction_id)`` first, so the result does not depend
on the input order. Each feature for a row at time ``t`` reads only rows with event time
strictly before ``t``:

* windowed counts and sums use ``rolling_*_by(..., closed="left")``, the window
  ``[t - window, t)``;
* history statistics (z-score, time since last) aggregate rows per ``(entity, time)``
  first and then shift by one time step, so rows at the same instant never see each other;
* target encodings join, as of ``t``, labels whose availability time
  ``event_time + label_delay`` is strictly before ``t``;
* "new" flags compare ``t`` with the first time the ``(entity, value)`` pair was seen.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import polars as pl

from fraudlens.core.features.definitions import (
    FEATURE_SPECS,
    Aggregation,
    FeatureConfig,
    FeatureSpec,
    feature_names,
)
from fraudlens.core.splits import EVENT_TIME

KEY = "transaction_id"
LABEL = "is_fraud"
_AVAILABLE_AT = "_available_at"
#: Relative variance below which a user's past amounts count as constant (z-score undefined).
_CONSTANT_EPS = 1e-12


def required_columns(specs: Sequence[FeatureSpec] = FEATURE_SPECS) -> list[str]:
    needed = [KEY, EVENT_TIME]
    for spec in specs:
        needed += [spec.entity] + ([spec.source] if spec.source else [])
        if spec.aggregation is Aggregation.TARGET_RATE:
            needed.append(LABEL)
    return list(dict.fromkeys(needed))


def compute_features(
    frame: pl.DataFrame,
    specs: Sequence[FeatureSpec] = FEATURE_SPECS,
    config: FeatureConfig | None = None,
) -> pl.DataFrame:
    """``transaction_id`` plus one Float64 column per spec, sorted by event time then id."""
    config = config or FeatureConfig()
    feature_names(tuple(specs))  # rejects duplicate names
    missing = [c for c in required_columns(specs) if c not in frame.columns]
    if missing:
        msg = f"frame is missing columns needed by the features: {missing}"
        raise KeyError(msg)
    base = frame.select(required_columns(specs)).sort([EVENT_TIME, KEY])
    if base[KEY].is_duplicated().any():
        msg = f"{KEY} must be unique"
        raise ValueError(msg)
    # FL-27: every feature is one lazy query over the same sorted base; collect_all runs
    # them on Polars' thread pool at once instead of one after another. Each query is the
    # one the eager version ran, so the values are identical.
    lazy = base.lazy()
    queries = [
        _compute(spec, lazy, config).select(pl.first().cast(pl.Float64).alias(spec.name))
        for spec in specs
    ]
    columns = [frame.to_series() for frame in pl.collect_all(queries)]
    return base.select(KEY).with_columns(columns)


def _compute(spec: FeatureSpec, base: pl.LazyFrame, config: FeatureConfig) -> pl.LazyFrame:
    """A one-column query with the values of ``spec`` for the rows of ``base``, in order."""
    match spec.aggregation:
        case Aggregation.COUNT | Aggregation.SUM:
            return _windowed(spec, base)
        case Aggregation.ZSCORE | Aggregation.SECONDS_SINCE_LAST:
            return _history(spec, base)
        case Aggregation.TARGET_RATE:
            return _target_rate(spec, base, config)
        case Aggregation.IS_NEW:
            return _is_new(spec, base)


def _null_entity(spec: FeatureSpec, values: pl.Expr) -> pl.Expr:
    return pl.when(pl.col(spec.entity).is_null()).then(None).otherwise(values)


def _windowed(spec: FeatureSpec, base: pl.LazyFrame) -> pl.LazyFrame:
    assert spec.window is not None  # noqa: S101 - guaranteed by FeatureSpec validation
    if spec.aggregation is Aggregation.COUNT:
        value = pl.col(KEY).is_not_null().cast(pl.Int64)
    else:
        value = pl.col(spec.source or "").cast(pl.Float64).fill_null(0.0)
    rolled = value.rolling_sum_by(EVENT_TIME, spec.window, closed="left").over(spec.entity)
    return base.select(_null_entity(spec, rolled))


def _history(spec: FeatureSpec, base: pl.LazyFrame) -> pl.LazyFrame:
    """Statistics over all of the entity's earlier instants (``(entity, time)`` groups)."""
    entity = spec.entity
    source = pl.col(spec.source).cast(pl.Float64) if spec.source else pl.lit(0.0)
    present = source.is_not_null()
    instants = (
        base.group_by([entity, EVENT_TIME], maintain_order=True)
        .agg(
            _n=present.sum().cast(pl.Float64),
            _s=source.fill_null(0.0).sum(),
            _ss=(source.fill_null(0.0) ** 2).sum(),
        )
        .sort([entity, EVENT_TIME])
        .with_columns(
            _cn=pl.col("_n").cum_sum().shift(1).over(entity).fill_null(0.0),
            _cs=pl.col("_s").cum_sum().shift(1).over(entity).fill_null(0.0),
            _css=pl.col("_ss").cum_sum().shift(1).over(entity).fill_null(0.0),
            _prev=pl.col(EVENT_TIME).shift(1).over(entity),
        )
    )
    joined = base.join(instants, on=[entity, EVENT_TIME], how="left", maintain_order="left")
    if spec.aggregation is Aggregation.SECONDS_SINCE_LAST:
        seconds = (pl.col(EVENT_TIME) - pl.col("_prev")).dt.total_microseconds() / 1e6
        return joined.select(_null_entity(spec, seconds))
    n = pl.col("_cn")
    mean = pl.col("_cs") / n
    variance = (pl.col("_css") - pl.col("_cs") ** 2 / n) / (n - 1)
    constant = variance <= _CONSTANT_EPS * (mean**2 + 1.0)
    zscore = (
        pl.when((n < 2) | constant | source.is_null())
        .then(None)
        .otherwise((source - mean) / variance.sqrt())
    )
    return joined.select(_null_entity(spec, zscore))


def _known_labels(base: pl.LazyFrame, by: str | None, delay: timedelta) -> pl.LazyFrame:
    """Cumulative label counts per (entity) at each time a new batch of labels arrives."""
    keys = [by] if by else []
    labelled = base.filter(pl.col(LABEL).is_not_null())
    if by:
        labelled = labelled.filter(pl.col(by).is_not_null())
    batches = (
        labelled.with_columns((pl.col(EVENT_TIME) + delay).alias(_AVAILABLE_AT))
        .group_by([*keys, _AVAILABLE_AT])
        .agg(_n=pl.len().cast(pl.Float64), _f=pl.col(LABEL).cast(pl.Float64).sum())
        .sort([*keys, _AVAILABLE_AT])
    )
    cumulative = [pl.col("_n").cum_sum(), pl.col("_f").cum_sum()]
    if by:
        cumulative = [c.over(by) for c in cumulative]
    return batches.with_columns(*cumulative).sort(_AVAILABLE_AT)


def _as_of(base: pl.LazyFrame, labels: pl.LazyFrame, by: str | None) -> pl.LazyFrame:
    """For each row, the label counts known strictly before its event time."""
    return base.join_asof(
        labels,
        left_on=EVENT_TIME,
        right_on=_AVAILABLE_AT,
        by=by,
        strategy="backward",
        allow_exact_matches=False,
        check_sortedness=False,  # both sides are sorted by time; groups make the check noisy
    )


def _target_rate(spec: FeatureSpec, base: pl.LazyFrame, config: FeatureConfig) -> pl.LazyFrame:
    """``(frauds + m * prior) / (labels + m)`` with labels known before the transaction.

    The prior is the overall fraud rate among all labels known at that time, so it is
    point-in-time correct too. Before any label is known the feature is null.
    """
    rows = base.select(KEY, EVENT_TIME, spec.entity).with_row_index("_row")
    overall = _as_of(rows, _known_labels(base, None, config.label_delay), None)
    prior = (pl.col("_f") / pl.col("_n")).alias("_prior")
    rows = rows.join(overall.select("_row", prior), on="_row", how="left", maintain_order="left")
    entity = _as_of(rows, _known_labels(base, spec.entity, config.label_delay), spec.entity)
    m = config.prior_strength
    # An unseen entity has exactly the prior. Multiplying then dividing by m can
    # change its last bit depending on the vectorized execution of the full frame.
    smoothed = (pl.col("_f") + m * pl.col("_prior")) / (pl.col("_n") + m)
    rate = pl.when(pl.col("_n").is_null()).then(pl.col("_prior")).otherwise(smoothed)
    return entity.sort("_row").select(_null_entity(spec, rate))


def _is_new(spec: FeatureSpec, base: pl.LazyFrame) -> pl.LazyFrame:
    source = pl.col(spec.source or "")
    first_seen = pl.col(EVENT_TIME).min().over([spec.entity, spec.source or ""])
    flag = pl.when(source.is_null()).then(None).otherwise(pl.col(EVENT_TIME) == first_seen)
    return base.select(_null_entity(spec, flag))
