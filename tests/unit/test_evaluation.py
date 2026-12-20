import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraudlens.core.evaluation import (
    CostMatrix,
    average_precision,
    brier_score,
    calibration_bins,
    evaluate,
    expected_savings,
    markdown_header,
    markdown_row,
    operating_point,
    roc_auc,
)

# Hand-computed example: 2 frauds among 6 rows.
#   scores: 0.9(F) 0.8(L) 0.7(F) 0.4(L) 0.2(L) 0.1(L)
#   AP = 1/2 * 1/1 + 1/2 * 2/3 = 0.8333...
#   ROC-AUC = pairs where fraud > legit: 0.9 beats 4, 0.7 beats 3 -> 7 / 8 = 0.875
Y = [1, 0, 1, 0, 0, 0]
S = [0.9, 0.8, 0.7, 0.4, 0.2, 0.1]
A = [100.0, 50.0, 30.0, 20.0, 10.0, 5.0]


def test_hand_computed_average_precision_and_roc_auc() -> None:
    assert average_precision(Y, S) == pytest.approx(5 / 6)
    assert roc_auc(Y, S) == pytest.approx(7 / 8)


def test_hand_computed_operating_point() -> None:
    # 4 legit rows: FPR 25% allows one false alarm -> threshold 0.7 flags 0.9, 0.8, 0.7
    point = operating_point(Y, S, max_fpr=0.25)
    assert point.threshold == pytest.approx(0.7)
    assert (point.recall, point.precision, point.fpr, point.flagged) == (1.0, 2 / 3, 0.25, 3)
    # 1% FPR allows no false alarm -> only 0.9 is flagged
    strict = operating_point(Y, S, max_fpr=0.01)
    assert (strict.threshold, strict.recall, strict.precision, strict.fpr) == (0.9, 0.5, 1.0, 0.0)


def test_hand_computed_savings() -> None:
    # threshold 0.7 catches 100 + 30, one false alarm at cost 5
    assert expected_savings(Y, S, A, 0.7, CostMatrix(false_alarm_cost=5)) == 125.0
    assert expected_savings(Y, S, A, 0.7, CostMatrix(5, recovered_share=0.5)) == 60.0


def test_hand_computed_brier_and_calibration() -> None:
    assert brier_score([1, 0], [0.75, 0.25]) == pytest.approx(0.0625)
    bins = calibration_bins([1, 0, 1, 0], [0.05, 0.05, 0.95, 1.0], n_bins=2)
    assert [(b.count, b.fraud_rate) for b in bins] == [(2, 0.5), (2, 0.5)]
    assert bins[1].upper == 1.0  # a score of exactly 1.0 lands in the last bin


def test_ties_are_never_split() -> None:
    y = [1, 0, 1, 0]
    s = [0.5, 0.5, 0.5, 0.5]
    assert average_precision(y, s) == pytest.approx(0.5)
    assert roc_auc(y, s) == pytest.approx(0.5)
    point = operating_point(y, s, max_fpr=0.4)
    assert point.flagged == 0  # flagging the tied group would mean 100% FPR
    assert point.recall == 0.0


def test_no_positives() -> None:
    result = evaluate([0, 0, 0], [0.1, 0.5, 0.9], [1.0, 2.0, 3.0])
    assert math.isnan(result.pr_auc)
    assert math.isnan(result.roc_auc)
    assert math.isnan(result.recall_at_fpr)
    assert math.isnan(result.savings_share)
    assert "pr_auc" not in result.metrics()
    assert result.metrics()["brier"] == pytest.approx((0.01 + 0.25 + 0.81) / 3)


def test_no_negatives() -> None:
    result = evaluate([1, 1], [0.2, 0.8], [10.0, 20.0])
    assert result.pr_auc == pytest.approx(1.0)
    assert math.isnan(result.roc_auc)
    assert result.recall_at_fpr == 1.0
    assert result.expected_savings == 30.0


@pytest.mark.parametrize(
    ("y", "s", "a", "match"),
    [
        ([1, 0], [0.1], [1.0, 1.0], "same length"),
        ([], [], [], "zero rows"),
        ([1, 2], [0.1, 0.2], [1.0, 1.0], "0 and 1"),
        ([1, 0], [0.1, math.nan], [1.0, 1.0], "finite"),
        ([1, 0], [0.1, 0.2], [1.0, -1.0], "amounts"),
        ([1, 0], [0.1, 1.2], [1.0, 1.0], r"\[0, 1\]"),
    ],
)
def test_bad_input_is_refused(y: list[int], s: list[float], a: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate(y, s, a)


def test_cost_matrix_validation() -> None:
    with pytest.raises(ValueError, match="negative"):
        CostMatrix(false_alarm_cost=-1)
    with pytest.raises(ValueError, match="between"):
        CostMatrix(recovered_share=2)


def test_markdown_row_matches_header() -> None:
    result = evaluate(Y, S, A)
    row = markdown_row("m", result, data_version="abcdef1234567890", run_id="0123456789")
    assert row.count("|") == markdown_header()[0].count("|")
    assert "`abcdef123456`" in row
    assert "01234567 |" in row


_labels = arrays(np.int8, st.integers(2, 60), elements=st.integers(0, 1))


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_matches_sklearn(data: st.DataObject) -> None:
    y = data.draw(_labels)
    # few distinct values so ties are common
    s = data.draw(arrays(np.float64, y.shape, elements=st.sampled_from([0.0, 0.1, 0.5, 0.9, 1.0])))
    if y.sum() > 0:
        assert average_precision(y, s) == pytest.approx(average_precision_score(y, s))
    if 0 < y.sum() < y.size:
        assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert brier_score(y, s) == pytest.approx(brier_score_loss(y, s))


@settings(max_examples=100, deadline=None)
@given(data=st.data(), max_fpr=st.floats(0, 1))
def test_operating_point_respects_the_fpr_limit(data: st.DataObject, max_fpr: float) -> None:
    y = data.draw(_labels)
    s = data.draw(arrays(np.float64, y.shape, elements=st.floats(0, 1)))
    point = operating_point(y, s, max_fpr)
    flagged = s >= point.threshold
    negatives = int((y == 0).sum())
    if negatives:
        assert (flagged & (y == 0)).sum() / negatives <= max_fpr + 1e-12
    assert flagged.sum() == point.flagged


def test_evaluate_matches_individual_metrics_with_one_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = [0.8, 0.8, 0.7, 0.7, 0.2, 0.1]
    expected = operating_point(Y, scores, 0.25)
    calls = []
    original = np.argsort

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "argsort", counted)
    result = evaluate(Y, scores, A, max_fpr=0.25)
    assert len(calls) == 1
    assert result.pr_auc == average_precision(Y, scores)
    assert result.roc_auc == roc_auc(Y, scores)
    assert result.threshold == expected.threshold
    assert result.expected_savings == expected_savings(Y, scores, A, expected.threshold)
    assert result.calibration == calibration_bins(Y, scores)


def test_cap_immediately_below_a_tied_group_is_respected() -> None:
    assert operating_point(Y, S, np.nextafter(0.25, 0)).flagged == 1
