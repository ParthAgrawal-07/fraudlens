from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fraudlens.adapters.lightgbm_model import LightgbmModel
from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.training import explain_report as rep
from fraudlens.training import lgbm
from fraudlens.training.model_run import load_split

FAST = lgbm.LgbmConfig(n_trials=2, max_rounds=100, early_stopping_rounds=20, num_threads=2)


@pytest.fixture(scope="module")
def trained(features_data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> LightgbmModel:
    reports = tmp_path_factory.mktemp("reports")
    settings = Settings(data_dir=features_data_dir, reports_dir=reports)
    return lgbm.run(settings, FAST, use_mlflow=False).model


@pytest.fixture(scope="module")
def splits(features_data_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    layout = DataLayout(features_data_dir)
    return load_split(layout, "train"), load_split(layout, "val")


def test_sample_keeps_fraud_rows(splits: tuple[pl.DataFrame, pl.DataFrame]) -> None:
    _, val = splits
    sample = rep.sample_rows(val, 50, seed=1)
    assert sample.height == 50
    assert sample["is_fraud"].cast(pl.Int64).sum() == val["is_fraud"].cast(pl.Int64).sum()
    assert rep.sample_rows(val, 10_000, seed=1).height == val.height


def test_importances_cover_every_feature_and_shares_sum_to_one(
    trained: LightgbmModel, splits: tuple[pl.DataFrame, pl.DataFrame]
) -> None:
    _, val = splits
    rows = rep.importances(trained, val, repeats=1, seed=0)
    assert sorted(r.feature for r in rows) == sorted(trained.feature_names)
    assert sum(r.shap_share for r in rows) == pytest.approx(1.0)
    assert [r.mean_abs_shap for r in rows] == sorted((r.mean_abs_shap for r in rows), reverse=True)
    for name in rep.negligible(rows):
        row = next(r for r in rows if r.feature == name)
        assert row.shap_share < rep.NEGLIGIBLE_SHAP_SHARE
        assert row.permutation_drop <= 0


def test_selection_check_without_drops_matches_the_model(
    trained: LightgbmModel, splits: tuple[pl.DataFrame, pl.DataFrame]
) -> None:
    train, val = splits
    same = rep.selection_check(trained, train, val, [])
    assert same.pr_auc_all == same.pr_auc_reduced
    assert same.change == 0
    dropped = rep.selection_check(trained, train, val, ["card1", "m4"])
    assert dropped.dropped == ("card1", "m4")
    assert np.isfinite(dropped.pr_auc_reduced)


def test_flagged_example_and_observations(
    trained: LightgbmModel, splits: tuple[pl.DataFrame, pl.DataFrame]
) -> None:
    train, val = splits
    example = rep.flagged_example(trained, val)
    assert example is not None
    fraud = val.filter(pl.col("is_fraud").cast(pl.Boolean))
    assert example.score == pytest.approx(float(trained.predict_frame(fraud).max()))
    assert 0 < len(example.reasons) <= 3
    assert all(r.contribution > 0 for r in example.reasons)
    assert rep.flagged_example(trained, val.filter(pl.lit(value=False))) is None

    rows = rep.importances(trained, val, repeats=1, seed=0)
    check = rep.selection_check(trained, train, val, rep.negligible(rows))
    shap = rep.shap_matrix(trained, val)
    lines = rep.observations(rows, check, shap, val, list(trained.feature_names))
    assert len(lines) == 5
    assert rows[0].feature in lines[0]
