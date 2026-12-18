"""A/B test statistics (FL-21): arm assignment, recall at a review rate, the z-test."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fraudlens.core.abtest import (
    CONTROL,
    TREATMENT,
    ArmRecall,
    assign_arm,
    compare_recall,
    decide,
    frauds_needed,
    recall_at_review_rate,
    split_by_arm,
)


def test_arm_is_stable_and_follows_the_share() -> None:
    keys = [f"card-{i}" for i in range(4000)]
    arms = [assign_arm(k, 0.25) for k in keys]
    assert arms == [assign_arm(k, 0.25) for k in keys]
    share = arms.count(TREATMENT) / len(keys)
    assert share == pytest.approx(0.25, abs=0.03)


def test_arm_edges_and_salt() -> None:
    assert assign_arm("card-1", 0.0) == CONTROL
    assert assign_arm("card-1", 1.0) == TREATMENT
    assert assign_arm(None, 1.0) == CONTROL
    keys = [f"card-{i}" for i in range(200)]
    assert [assign_arm(k, 0.5, "a") for k in keys] != [assign_arm(k, 0.5, "b") for k in keys]
    with pytest.raises(ValueError, match="treatment_share"):
        assign_arm("card-1", 1.5)


def test_recall_at_review_rate_flags_the_top_share() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.3, 0.05, 0.6, 0.4, 0.5])
    labels = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
    result = recall_at_review_rate("control", scores, labels, 0.3)
    assert (result.transactions, result.frauds, result.caught) == (10, 3, 2)
    assert result.recall == pytest.approx(2 / 3)
    assert result.threshold == pytest.approx(0.7)
    assert recall_at_review_rate("x", [0.5], [0], 0.01).caught == 0  # at least one flagged
    assert math.isnan(recall_at_review_rate("x", [], [], 0.1).recall)
    with pytest.raises(ValueError, match="review rate"):
        recall_at_review_rate("x", [0.1], [1], 0.0)


def arm(name: str, frauds: int, caught: int) -> ArmRecall:
    return ArmRecall(name, transactions=frauds * 50, frauds=frauds, caught=caught, threshold=0.5)


def test_a_clear_win_is_promoted() -> None:
    comparison = compare_recall(arm(CONTROL, 400, 200), arm(TREATMENT, 400, 280))
    assert comparison.difference == pytest.approx(0.2)
    assert comparison.ci_low > 0
    assert comparison.p_value < 0.001
    assert decide(comparison) == "promote"
    assert decide(comparison, margin=0.25) == "inconclusive"


def test_a_clear_loss_keeps_the_champion() -> None:
    comparison = compare_recall(arm(CONTROL, 400, 280), arm(TREATMENT, 400, 200))
    assert decide(comparison) == "keep champion"


def test_a_small_sample_is_inconclusive_with_a_wide_interval() -> None:
    comparison = compare_recall(arm(CONTROL, 20, 10), arm(TREATMENT, 20, 12))
    assert decide(comparison) == "inconclusive"
    assert comparison.ci_low < 0 < comparison.ci_high
    assert comparison.mde > abs(comparison.difference)


def test_identical_arms_have_no_difference() -> None:
    comparison = compare_recall(arm(CONTROL, 50, 50), arm(TREATMENT, 50, 50))
    assert (comparison.z, comparison.p_value) == (0.0, 1.0)
    with pytest.raises(ValueError, match="labelled fraud"):
        compare_recall(arm(CONTROL, 0, 0), arm(TREATMENT, 10, 5))


def test_frauds_needed_shrinks_as_the_effect_grows() -> None:
    small, large = frauds_needed(0.5, 0.02), frauds_needed(0.5, 0.1)
    assert small > large > 0
    assert large == pytest.approx(392, abs=5)  # 2 * 0.25 * (2.80 / 0.1)^2
    assert frauds_needed(0.5, 0.0) == 0


def test_split_by_arm() -> None:
    masks = split_by_arm([CONTROL, TREATMENT, CONTROL])
    assert masks[CONTROL].tolist() == [True, False, True]
    assert masks[TREATMENT].tolist() == [False, True, False]
