"""Property tests for point-in-time correctness of the shared feature module (FL-7)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, compute_features
from fraudlens.core.features.definitions import Aggregation
from fraudlens.core.leakage import assert_no_future_dependence
from tests.features_reference import assert_frames_close, reference_features

START = datetime(2018, 1, 1, tzinfo=UTC)
CONFIG = FeatureConfig(label_delay=timedelta(hours=6), prior_strength=3.0)
TARGET_FEATURES = [s.name for s in FEATURE_SPECS if s.aggregation is Aggregation.TARGET_RATE]

# offsets in minutes over 4 days, drawn from a coarse grid so that ties are common
_offsets = st.integers(0, 4 * 24 * 6).map(lambda k: k * 10)


@st.composite
def transactions(draw: st.DrawFn, max_rows: int = 30) -> pl.DataFrame:
    n = draw(st.integers(1, max_rows))
    rows = {
        "transaction_id": draw(st.permutations(range(100, 100 + n))),
        "event_time": [START + timedelta(minutes=draw(_offsets)) for _ in range(n)],
        "user_key": draw(st.lists(st.sampled_from(["u1", "u2", "u3"]), min_size=n, max_size=n)),
        "amount": draw(
            st.lists(st.sampled_from([5.0, 20.0, 49.99, 120.0, 900.0]), min_size=n, max_size=n)
        ),
        "is_fraud": draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)),
        "device_key": draw(
            st.lists(st.sampled_from([None, "iOS", "Windows"]), min_size=n, max_size=n)
        ),
        "address_key": draw(
            st.lists(st.sampled_from([None, "1_87", "2_87"]), min_size=n, max_size=n)
        ),
        "product_key": draw(st.lists(st.sampled_from([None, "W", "C"]), min_size=n, max_size=n)),
    }
    return pl.DataFrame(
        rows,
        schema={
            "transaction_id": pl.Int64,
            "event_time": pl.Datetime("us", "UTC"),
            "user_key": pl.String,
            "amount": pl.Float64,
            "is_fraud": pl.Int8,
            "device_key": pl.String,
            "address_key": pl.String,
            "product_key": pl.String,
        },
    )


def _features(frame: pl.DataFrame) -> pl.DataFrame:
    return compute_features(frame, FEATURE_SPECS, CONFIG)


@settings(max_examples=80, deadline=None)
@given(transactions())
def test_engine_matches_the_slow_reference(frame: pl.DataFrame) -> None:
    actual = _features(frame).sort("transaction_id")
    assert_frames_close(actual, reference_features(frame, FEATURE_SPECS, CONFIG))


@settings(max_examples=50, deadline=None)
@given(transactions())
def test_adding_future_rows_never_changes_past_values(frame: pl.DataFrame) -> None:
    cutoffs = sorted(set(frame["event_time"].to_list()))
    assert_no_future_dependence(_features, frame, cutoffs=cutoffs)


@settings(max_examples=50, deadline=None)
@given(transactions(), st.randoms(use_true_random=False))
def test_row_order_does_not_change_results(frame: pl.DataFrame, rnd: object) -> None:
    order = list(range(frame.height))
    rnd.shuffle(order)  # type: ignore[attr-defined]
    shuffled = frame[order]
    assert (
        _features(shuffled)
        .sort("transaction_id")
        .equals(_features(frame).sort("transaction_id"), null_equal=True)
    )


@settings(max_examples=50, deadline=None)
@given(transactions(), st.data())
def test_target_encodings_ignore_same_time_and_unknown_labels(
    frame: pl.DataFrame, data: st.DataObject
) -> None:
    """Flipping every label not yet known at time t (event_time + delay >= t) leaves the
    target encodings of rows at t unchanged; flipping any label leaves the other features
    unchanged."""
    row = data.draw(st.integers(0, frame.height - 1))
    t = frame["event_time"][row]
    unknown = pl.col("event_time") + CONFIG.label_delay >= t
    flipped = frame.with_columns(
        is_fraud=pl.when(unknown).then(1 - pl.col("is_fraud")).otherwise(pl.col("is_fraud"))
    )
    at_t = pl.col("event_time") == t
    ids = frame.filter(at_t)["transaction_id"].implode()
    before = _features(frame).filter(pl.col("transaction_id").is_in(ids)).sort("transaction_id")
    after = _features(flipped).filter(pl.col("transaction_id").is_in(ids)).sort("transaction_id")
    assert before.select(TARGET_FEATURES).equals(after.select(TARGET_FEATURES), null_equal=True)

    everything_flipped = frame.with_columns(is_fraud=1 - pl.col("is_fraud"))
    others = [c for c in _features(frame).columns if c not in TARGET_FEATURES]
    assert (
        _features(frame)
        .select(others)
        .equals(_features(everything_flipped).select(others), null_equal=True)
    )
