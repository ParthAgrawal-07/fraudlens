import math
from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from fraudlens.core.explain import (
    TOP_K,
    Reason,
    explain,
    format_value,
    reason_text,
    top_reasons,
)
from fraudlens.core.ports import FeatureValue
from fraudlens.core.ports.models import FloatArray


class FakeModel:
    """Contribution of each feature is its value times a fixed weight; bias last."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        self._weights = dict(weights)

    @property
    def feature_names(self) -> Sequence[str]:
        return list(self._weights)

    def predict_proba(self, features: Mapping[str, Sequence[FeatureValue]]) -> FloatArray:
        log_odds = self.contributions(features).sum(axis=1)
        return np.asarray(1 / (1 + np.exp(-log_odds)), dtype=np.float64)

    def contributions(self, features: Mapping[str, Sequence[FeatureValue]]) -> FloatArray:
        n = len(next(iter(features.values())))
        columns = [[float(v or 0) * w for v in features[name]] for name, w in self._weights.items()]
        return np.asarray([*columns, [-1.0] * n], dtype=np.float64).T


def test_top_three_by_positive_contribution_largest_first() -> None:
    names = ["a", "b", "c", "d", "e"]
    reasons = top_reasons(names, [1, 2, 3, 4, 5], [0.1, -2.0, 0.5, 0.3, 0.0, 9.9])
    assert [r.feature for r in reasons] == ["c", "d", "a"]
    assert [r.contribution for r in reasons] == [0.5, 0.3, 0.1]
    assert len(reasons) == TOP_K


def test_only_features_that_raise_the_score_are_reasons() -> None:
    reasons = top_reasons(["a", "b"], [1, 2], [-0.4, 0.2])
    assert [r.feature for r in reasons] == ["b"]
    assert top_reasons(["a"], [1], [-1.0]) == []


def test_ties_are_broken_by_name_so_the_order_is_stable() -> None:
    reasons = top_reasons(["z", "a", "m"], [1, 1, 1], [0.2, 0.2, 0.2])
    assert [r.feature for r in reasons] == ["a", "m", "z"]


def test_inputs_must_line_up() -> None:
    with pytest.raises(ValueError, match="line up"):
        top_reasons(["a", "b"], [1], [0.1, 0.2])
    with pytest.raises(ValueError, match="top_k"):
        top_reasons(["a"], [1], [0.1], top_k=0)


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("user_txn_count_1h", 20.0, "20 earlier transactions on this card in the last hour"),
        ("user_amount_sum_24h", 1234.5, "1,234.50 already spent on this card in the last 24 hours"),
        (
            "user_amount_zscore",
            4.26,
            "amount is 4.3 standard deviations from this card's usual spend",
        ),
        ("device_fraud_rate", 0.125, "this device has a past fraud rate of 12.5%"),
        ("new_device", 1.0, "first transaction from this device for this card"),
        ("new_device", 0.0, "a device this card has used before"),
        ("amount", 950.0, "the amount is 950.00"),
        ("log_amount", math.log1p(99.5), "the amount is 99.50"),
        ("amount_cents", 0.95, "the amount ends in .95, as converted currencies often do"),
        ("p_email_domain", "mail.example", "purchaser e-mail domain is mail.example"),
        ("c13", 7.0, "count field c13 is 7"),
        ("d15", 0.25, "time-delta field d15 is 0.25"),
        ("m4", "M2", "match flag m4 is M2"),
        ("v258", 1.5, "v258 is 1.5"),
        ("dist1", None, "dist1 is missing"),
        ("amount", float("nan"), "amount is missing"),
    ],
)
def test_reason_text(feature: str, value: FeatureValue, expected: str) -> None:
    assert reason_text(feature, value) == expected


def test_format_value_shapes() -> None:
    assert format_value("product_fraud_rate", 0.0349) == "3.5%"
    assert format_value("card1", 13926.0) == "13,926"
    assert format_value("amount", None) == "missing"


def test_explain_scores_one_row_through_the_model() -> None:
    model = FakeModel({"user_txn_count_1h": 0.15, "amount": 0.001, "new_device": 2.0})
    row: dict[str, FeatureValue] = {
        "user_txn_count_1h": 20.0,
        "amount": 100.0,
        "new_device": 1.0,
        "ignored": "x",
    }
    reasons = explain(model, row)
    assert reasons == [
        Reason("user_txn_count_1h", 20.0, pytest.approx(3.0), reasons[0].text),
        Reason("new_device", 1.0, 2.0, "first transaction from this device for this card"),
        Reason("amount", 100.0, pytest.approx(0.1), "the amount is 100.00"),
    ]
    assert reasons[0].text == "20 earlier transactions on this card in the last hour"
    with pytest.raises(KeyError, match="amount"):
        explain(model, {"user_txn_count_1h": 1.0, "new_device": 0.0})
