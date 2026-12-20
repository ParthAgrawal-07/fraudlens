import shutil

import numpy as np
import polars as pl
import pytest

from fraudlens.config import Settings
from fraudlens.core.abtest import ArmRecall, compare_recall, decide
from fraudlens.core.drift import detect_drift
from fraudlens.core.ensemble import cost_threshold
from fraudlens.core.evaluation import CostMatrix
from fraudlens.core.layout import DataLayout
from fraudlens.core.replay import ATTACK_ID_BASE
from fraudlens.monitoring.drift import tested_columns as columns_for_drift
from fraudlens.training.model_run import load_split
from fraudlens.training.policy import fit_policy
from fraudlens.training.retrain import model_score


def test_stale_inputs_are_rejected(features_data_dir, tmp_path):
    layout = DataLayout(tmp_path / "copy")
    shutil.copytree(features_data_dir, layout.root)
    path = layout.gold_split("train")
    pl.read_parquet(path).slice(1).write_parquet(path)
    with pytest.raises(ValueError, match="stale"):
        load_split(layout, "train")


def test_missing_feature_alerts():
    ref = pl.DataFrame({"device_fraud_rate": np.arange(500) / 1000, "product_cd": ["W"] * 500})
    cur = pl.DataFrame({"device_fraud_rate": [None] * 500, "product_cd": [None] * 500})
    numeric, categorical = columns_for_drift(ref, cur)
    assert categorical == ["product_cd"]
    report = detect_drift(ref, cur, numeric=numeric, categorical=categorical)
    assert report.alert
    assert len(report.drifted_columns) == 2


def test_small_sample_cannot_promote():
    comp = compare_recall(
        ArmRecall("control", 100, 2, 0, 0.7), ArmRecall("treatment", 100, 2, 2, 0.7)
    )
    assert comp.p_value == pytest.approx(1 / 3)
    assert comp.ci_low < 0
    assert decide(comp) == "inconclusive"


def test_tied_attack_recall_consistent():
    frame = pl.DataFrame(
        {
            "transaction_id": [1, ATTACK_ID_BASE, ATTACK_ID_BASE + 1, 2],
            "is_fraud": [0, 1, 1, 0],
            "amount": [100.0] * 4,
        }
    )
    result = model_score("candidate", frame, np.array([0.7, 0.7, 0.7, 0.1]), Settings(), 0.25)
    assert result.attack_recall.caught == result.recall.caught == 0


def test_policy_uses_whole_ties_and_a_separate_review_limit():
    scores = np.r_[0.99, 0.8, 0.8, np.zeros(97)]
    labels = np.r_[1, 1, 0, np.zeros(97)]
    settings = Settings(max_block_fpr=0.001, review_capacity=0.02)
    policy = fit_policy(scores, labels, np.full(100, 100), settings)
    probabilities = policy.apply(scores)
    assert policy.block_fpr == 0
    assert policy.review_rate == 0.02
    assert policy.bands.decide(probabilities[0]).value == "block"
    assert policy.bands.decide(probabilities[1]).value == "review"
    assert policy.bands.decide(probabilities[2]).value == "review"
    assert policy.bands.decide(probabilities[3]).value == "approve"


@pytest.mark.parametrize(
    ("labels", "scores", "money"),
    [
        ([0, 0.75], [0.1, 0.8], [1, 1]),
        ([0, 1], [0.1, 0.8], [1, -1]),
        ([0, 1], [0.1, 0.8], [1, np.nan]),
        ([0, 1], [0.1, 1.01], [1, 1]),
        ([[0, 1]], [[0.1, 0.8]], [[1, 1]]),
    ],
)
def test_policy_rejects_invalid_rows(labels, scores, money):
    with pytest.raises(ValueError, match=r"y_true|amounts|scores"):
        fit_policy(scores, labels, money, Settings())
    with pytest.raises(ValueError, match=r"y_true|amounts|scores"):
        cost_threshold(labels, scores, money, CostMatrix())
