from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from fraudlens.core.features import (
    FEATURE_SPECS,
    Aggregation,
    FeatureConfig,
    FeatureSpec,
    compute_features,
    feature_names,
    required_columns,
    spec_by_name,
)

T0 = datetime(2018, 1, 1, tzinfo=UTC)


def _frame() -> pl.DataFrame:
    minutes = [0, 10, 10, 70, 71, 60 * 24 * 9]
    return pl.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5, 6],
            "event_time": [T0 + timedelta(minutes=m) for m in minutes],
            "user_key": ["a", "a", "a", "a", "b", "a"],
            "amount": [10.0, 20.0, 30.0, 400.0, 5.0, 25.0],
            "is_fraud": [1, 0, 0, 1, 0, 0],
            "device_key": ["ios", "ios", None, "win", "ios", "win"],
            "address_key": ["x", "x", "x", "y", None, "y"],
            "product_key": ["W", "W", "C", "W", "W", "W"],
        },
        schema_overrides={"is_fraud": pl.Int8},
    )


def _by_id(name: str, config: FeatureConfig | None = None) -> dict[int, float | None]:
    out = compute_features(_frame(), FEATURE_SPECS, config)
    return dict(zip(out["transaction_id"].to_list(), out[name].to_list(), strict=True))


def test_window_counts_exclude_same_instant_and_window_start_is_inclusive() -> None:
    counts = _by_id("user_txn_count_1h")
    # rows 2 and 3 share an instant: each sees only row 1, not each other
    assert counts == {1: 0.0, 2: 1.0, 3: 1.0, 4: 2.0, 5: 0.0, 6: 0.0}
    assert _by_id("user_txn_count_24h")[4] == 3.0  # window [t-24h, t) holds rows 1-3
    assert _by_id("user_amount_sum_1h")[4] == 50.0  # row 1 (at t-70min) is outside 1h


def test_history_features() -> None:
    since = _by_id("user_seconds_since_last")
    assert since[1] is None
    assert since[2] == since[3] == 600.0
    assert since[4] == 3600.0
    z = _by_id("user_amount_zscore")
    assert [z[1], z[2], z[3]] == [None, None, None]  # fewer than two earlier rows
    past = pl.Series([10.0, 20.0, 30.0])
    assert z[4] == pytest.approx((400.0 - past.mean()) / past.std())


def test_new_flags() -> None:
    assert _by_id("new_device") == {1: 1.0, 2: 0.0, 3: None, 4: 1.0, 5: 1.0, 6: 0.0}
    assert _by_id("new_address") == {1: 1.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: None, 6: 0.0}


def test_target_rate_waits_for_the_label_delay() -> None:
    config = FeatureConfig(label_delay=timedelta(hours=1), prior_strength=1.0)
    rate = _by_id("device_fraud_rate", config)
    # rows 1 and 2 come within an hour of every earlier label: nothing is known yet
    assert rate[1] is None
    assert rate[2] is None
    assert rate[3] is None  # no device
    # row 4 (t=70min): only row 1's label is known (10min is not 1h before); prior 1/1,
    # and the "win" device has no known label yet
    assert rate[4] == pytest.approx((0 + 1 * 1.0) / (0 + 1))
    # row 5 (t=71min): rows 1-3 are known; prior 1/3; "ios" has rows 1 and 2 (1 fraud)
    assert rate[5] == pytest.approx((1 + 1 / 3) / (2 + 1))
    # row 6 (day 9): all five earlier labels are known; prior 2/5; "win" has 1 of 1
    assert rate[6] == pytest.approx((1 + 0.4) / (1 + 1))


def test_spec_validation() -> None:
    with pytest.raises(ValueError, match="needs a window"):
        FeatureSpec("x", "user_key", Aggregation.COUNT, reason="r")
    with pytest.raises(ValueError, match="needs a source"):
        FeatureSpec("x", "user_key", Aggregation.ZSCORE, reason="r")
    with pytest.raises(ValueError, match="positive"):
        FeatureSpec("x", "user_key", Aggregation.COUNT, reason="r", window=timedelta(0))
    with pytest.raises(ValueError, match="identifier"):
        FeatureSpec("bad name", "user_key", Aggregation.SECONDS_SINCE_LAST, reason="r")
    with pytest.raises(ValueError, match="label_delay"):
        FeatureConfig(label_delay=timedelta(days=-1))
    with pytest.raises(ValueError, match="prior_strength"):
        FeatureConfig(prior_strength=0)


def test_names_lookup_and_required_columns() -> None:
    names = feature_names()
    assert len(names) == len(set(names)) == 12
    assert spec_by_name("new_device").source == "device_key"
    with pytest.raises(KeyError):
        spec_by_name("nope")
    spec = FEATURE_SPECS[0]
    with pytest.raises(ValueError, match="duplicate"):
        feature_names((spec, spec))
    assert required_columns() == [
        "transaction_id",
        "event_time",
        "user_key",
        "amount",
        "device_key",
        "is_fraud",
        "product_key",
        "address_key",
    ]


def test_input_errors() -> None:
    with pytest.raises(KeyError, match="amount"):
        compute_features(_frame().drop("amount"))
    with pytest.raises(ValueError, match="unique"):
        compute_features(pl.concat([_frame(), _frame()]))


def test_unseen_product_uses_exact_prior_with_or_without_future_rows() -> None:
    # Only the five labels at t=0 have matured when W first appears.
    config = FeatureConfig(label_delay=timedelta(hours=6), prior_strength=3.0)
    frame = pl.DataFrame(
        {
            "transaction_id": range(17),
            "event_time": [T0] * 5
            + [T0 + timedelta(minutes=10)] * 10
            + [T0 + timedelta(minutes=370), T0 + timedelta(minutes=380)],
            "product_key": [None] * 15 + ["W", None],
            "is_fraud": [1] + [0] * 16,
        }
    )
    for rows in (16, 17):
        out = compute_features(frame.head(rows), [spec_by_name("product_fraud_rate")], config)
        assert out["product_fraud_rate"][15] == 1 / 5


def test_pending_labels_are_excluded_from_entity_and_global_counts() -> None:
    config = FeatureConfig(label_delay=timedelta(0), prior_strength=3.0)
    frame = _frame().with_columns(
        is_fraud=pl.Series([None, 1, None, None, None, None], dtype=pl.Int8)
    )
    out = compute_features(frame, FEATURE_SPECS, config)
    assert out["device_fraud_rate"][1] is None
    assert out["device_fraud_rate"][3] == 1.0  # win has only the global prior
    assert out["device_fraud_rate"][4] == 1.0  # ios has one confirmed fraud
    assert out["product_fraud_rate"][3] == 1.0
