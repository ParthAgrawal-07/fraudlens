from datetime import UTC, datetime

import polars as pl
import pytest

from fraudlens.core.model_inputs import ROW_FEATURES, ModelInputs, add_row_features, select_inputs


def test_row_features_are_row_local() -> None:
    frame = pl.DataFrame(
        {
            "event_time": [
                datetime(2018, 1, 1, 3, 30, tzinfo=UTC),
                datetime(2018, 1, 6, 23, 0, tzinfo=UTC),
            ],
            "amount": [100.0, 12.345],
        }
    )
    out = add_row_features(frame)
    assert out["hour_of_day"].to_list() == [3.0, 23.0]
    assert out["day_of_week"].to_list() == [1.0, 6.0]  # Monday, Saturday (ISO)
    assert out["amount_cents"].to_list() == [0.0, 0.345]
    assert out["log_amount"][0] == pytest.approx(4.6151, abs=1e-4)
    # each row's values do not depend on the other row
    assert add_row_features(frame.tail(1)).row(0) == out.row(1)


def test_select_inputs_orders_families_and_skips_keys_and_labels() -> None:
    columns = [
        "transaction_id",
        "event_time",
        "is_fraud",
        "amount",
        "user_key",
        "device_key",
        "c10",
        "c2",
        "d1",
        "m4",
        "m1",
        "v1",
        "id_01",
        "product_cd",
        "card4",
        *ROW_FEATURES,
    ]
    inputs = select_inputs(columns)
    assert inputs.numeric == ("amount", *ROW_FEATURES, "c2", "c10", "d1")
    assert inputs.categorical == ("product_cd", "card4", "m1", "m4")
    assert not {"transaction_id", "is_fraud", "user_key", "device_key", "v1", "id_01"} & set(
        inputs.columns
    )


def test_select_inputs_extra_numeric() -> None:
    inputs = select_inputs(
        ["amount", "v1", "user_txn_count_1h"], extra_numeric=["user_txn_count_1h"]
    )
    assert inputs.numeric == ("amount", "user_txn_count_1h")
    with pytest.raises(ValueError, match="not in the frame"):
        select_inputs(["amount"], extra_numeric=["nope"])


def test_model_inputs_validation() -> None:
    with pytest.raises(ValueError, match="both numeric and categorical"):
        ModelInputs(numeric=("a",), categorical=("a",))
    with pytest.raises(ValueError, match="at least one"):
        ModelInputs(numeric=())
    assert ModelInputs(numeric=("a",), categorical=("b",)).missing_from(["a"]) == ["b"]
