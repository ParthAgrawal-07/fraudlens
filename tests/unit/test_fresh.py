"""Fresh-data evaluation: metrics, intervals, replay order and the live join (FL-74)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from fraudlens.core.evaluation import (
    average_precision,
    bootstrap_interval,
    expected_calibration_error,
)
from fraudlens.core.fresh import (
    MIN_FRAUDS,
    Expected,
    Scored,
    evaluate,
    join_live,
    render_markdown,
    replay,
    to_event,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def test_ece_is_zero_when_scores_match_rates_and_grows_with_the_gap() -> None:
    y = np.array([0] * 9 + [1] * 1 + [0] * 5 + [1] * 5)
    calibrated = np.array([0.1] * 10 + [0.5] * 10)
    assert expected_calibration_error(y, calibrated) == pytest.approx(0.0)
    off = np.array([0.3] * 10 + [0.5] * 10)
    assert expected_calibration_error(y, off) == pytest.approx(0.1)


def test_bootstrap_interval_brackets_the_value_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    first = bootstrap_interval(y, s, average_precision, resamples=200, seed=1)
    again = bootstrap_interval(y, s, average_precision, resamples=200, seed=1)
    assert first == again
    assert first.low <= first.value <= first.high
    assert first.high - first.low > 0
    with pytest.raises(ValueError, match="both frauds"):
        bootstrap_interval(np.zeros(5), np.zeros(5), average_precision)


@dataclass
class _Result:
    fraud_probability: float
    decision: str


class _FakeService:
    def __init__(self, refuse: set[int] | None = None) -> None:
        self.scored: list[dict[str, Any]] = []
        self.labels: list[tuple[int, bool, datetime | None]] = []
        self.refuse = refuse or set()

    def score(self, transaction: dict[str, Any]) -> _Result:
        if transaction["transaction_id"] in self.refuse:
            raise ValueError("duplicate")
        self.scored.append(transaction)
        return _Result(0.9 if transaction["amount"] > 100 else 0.1, "approve")

    def label(
        self, transaction_id: int, is_fraud: bool, *, labelled_at: datetime | None = None
    ) -> bool:
        self.labels.append((transaction_id, is_fraud, labelled_at))
        return True


def _rows(n: int) -> list[dict[str, Any]]:
    return [
        {
            "transaction_id": i,
            "event_time": T0 + timedelta(hours=i),
            "amount": 500.0 if i % 4 == 0 else 10.0,
            "is_fraud": i % 4 == 0,
            "card1": None,
            "dist1": float("nan"),
        }
        for i in range(n)
    ]


def test_replay_scores_in_order_labels_after_the_delay_and_skips_warmup() -> None:
    service = _FakeService(refuse={5})
    rows = _rows(20)
    rows[3]["labelled_at"] = T0 + timedelta(days=30)
    scored, warmup, skipped = replay(
        service, rows, label_delay=timedelta(days=7), warmup_until=T0 + timedelta(hours=4)
    )
    assert (warmup, skipped) == (4, 1)
    assert [s.transaction_id for s in scored] == [i for i in range(4, 20) if i != 5]
    assert "is_fraud" not in service.scored[0]
    assert "card1" not in service.scored[0]
    assert "dist1" not in service.scored[0]
    by_id = {txn: when for txn, _, when in service.labels}
    assert by_id[3] == T0 + timedelta(days=30)  # the row's own confirmation time
    assert by_id[4] == T0 + timedelta(hours=4, days=7)  # event time + label delay
    assert 5 not in by_id  # a refused row gets no label


def test_replay_refuses_rows_out_of_order() -> None:
    rows = _rows(3)
    rows.reverse()
    with pytest.raises(ValueError, match="event-time order"):
        replay(_FakeService(), rows, label_delay=timedelta(days=7))


def test_to_event_drops_label_columns() -> None:
    event = to_event({"transaction_id": 1, "is_fraud": True, "labelled_at": T0, "x": 1.0})
    assert event == {"transaction_id": 1, "x": 1.0}


def test_join_live_keeps_scores_with_their_first_label() -> None:
    scores = [
        {
            "transaction_id": i,
            "event_time": (T0 + timedelta(minutes=i)).isoformat(),
            "fraud_probability": 0.1 * i,
            "decision": "approve",
        }
        for i in range(4)
    ]
    audit = [
        {"action": "label", "transaction_id": 2, "is_fraud": True, "recorded": True},
        {"action": "label", "transaction_id": 2, "is_fraud": False, "recorded": False},
        {"action": "label", "transaction_id": 0, "is_fraud": False, "recorded": True},
        {"action": "access_denied", "transaction_id": 1},
    ]
    joined = join_live(scores, audit)
    assert [(s.transaction_id, s.is_fraud) for s in joined] == [(0, False), (2, True)]


def _scored(n: int, frauds: int, decision: str = "approve") -> list[Scored]:
    return [
        Scored(i, T0 + timedelta(minutes=i), 0.9 if i < frauds else 0.05, decision, i < frauds)
        for i in range(n)
    ]


def test_evaluate_reports_intervals_rates_and_a_small_sample_note() -> None:
    result = evaluate(_scored(200, 5), source="test", resamples=100)
    assert result.rows == 200
    assert result.frauds == 5
    assert result.pr_auc is not None
    assert result.pr_auc.value == pytest.approx(1.0)
    assert result.recall_at_1pct_fpr is not None
    assert result.decision_rates["approve"] == 1.0
    assert result.block_fpr == 0.0
    assert any("Only 5 frauds" in note for note in result.notes)
    assert MIN_FRAUDS > 5


def test_evaluate_warns_when_blocking_more_than_the_policy_expected() -> None:
    result = evaluate(
        _scored(100, 40, decision="block"),
        source="test",
        expected=Expected(block_fpr=0.01, review_rate=0.02),
        resamples=50,
    )
    assert result.block_fpr == 1.0
    assert any("policy expected" in note for note in result.notes)


def test_evaluate_without_both_classes_reports_no_ranking() -> None:
    result = evaluate(_scored(10, 0), source="test")
    assert result.pr_auc is None
    assert result.recall_at_1pct_fpr is None
    assert result.brier is not None


def test_markdown_and_json_carry_the_numbers() -> None:
    result = evaluate(_scored(200, 50), source="a replay", resamples=50)
    text = render_markdown(result, model="fraudlens-student:1")
    assert "fraudlens-student:1" in text
    assert "| PR-AUC | 1.0000 (1.0000 to 1.0000) |" in text
    assert "## Reliability" in text
    payload = result.as_dict()
    assert payload["frauds"] == 50
    assert payload["pr_auc"]["value"] == pytest.approx(1.0)
