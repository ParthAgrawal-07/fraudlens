import time
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest

from fraudlens.adapters.lightgbm_model import FeatureSchema
from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.training import lgbm
from fraudlens.training.model_run import load_split, model_inputs_for
from fraudlens.training.reporting import COMPARISON_FILE

FAST = lgbm.LgbmConfig(n_trials=3, max_rounds=200, early_stopping_rounds=20, num_threads=2)


@pytest.fixture
def settings(features_data_dir: Path, tmp_path: Path, mlflow_store: tuple[str, Path]) -> Settings:
    uri, artifacts = mlflow_store
    return Settings(
        data_dir=features_data_dir,
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=uri,
        mlflow_artifact_root=artifacts,
    )


@pytest.fixture
def val(settings: Settings) -> pl.DataFrame:
    return load_split(DataLayout(settings.data_dir), "val")


def test_tuning_refit_and_registry_end_to_end_in_under_30_seconds(
    settings: Settings, val: pl.DataFrame
) -> None:
    start = time.perf_counter()
    outcome = lgbm.run(settings, FAST)
    assert time.perf_counter() - start < 30

    scores = outcome.model.predict_frame(val)
    assert scores.shape == (val.height,)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert outcome.result.n == val.height
    assert "| lightgbm-tuned (val) |" in (settings.reports_dir / COMPARISON_FILE).read_text(
        encoding="utf-8"
    )
    assert len(outcome.tuning.study.trials) == FAST.n_trials
    assert outcome.model_version == "1"

    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    parent = client.get_run(outcome.record.run_id)
    assert parent.data.tags["model"] == "lightgbm-tuned"
    assert parent.data.tags["data_version"] == outcome.record.data_version
    assert parent.data.tags["git_sha"]
    assert parent.data.params["best_rounds"] == str(outcome.tuning.best_rounds)
    assert parent.data.metrics["val_pr_auc"] == pytest.approx(outcome.result.pr_auc)
    artifacts = {a.path for a in client.list_artifacts(parent.info.run_id)}
    assert {"optuna_trials.csv", "best_params.json", "feature_schema.json"} <= artifacts

    trials = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
    )
    assert len(trials) == FAST.n_trials
    assert all("cv_pr_auc" in t.data.metrics for t in trials)

    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    loaded = registry.load(lgbm.REGISTERED_MODEL, "latest")
    np.testing.assert_allclose(loaded.predict_frame(val), scores)
    assert list(loaded.feature_names) == list(outcome.model.feature_names)
    assert registry.data_version(lgbm.REGISTERED_MODEL, "1") == outcome.record.data_version

    client.set_registered_model_alias(lgbm.REGISTERED_MODEL, "champion", "1")
    assert registry.resolve(lgbm.REGISTERED_MODEL, "champion") == "1"
    assert registry.resolve(lgbm.REGISTERED_MODEL, "7") == "7"
    with pytest.raises(LookupError):
        registry.resolve("no-such-model", "latest")


def test_same_seed_same_study_and_model(settings: Settings, val: pl.DataFrame) -> None:
    first = lgbm.run(settings, FAST, use_mlflow=False)
    second = lgbm.run(settings, FAST, use_mlflow=False)
    assert first.tuning.best_params == second.tuning.best_params
    assert first.tuning.best_rounds == second.tuning.best_rounds
    np.testing.assert_array_equal(first.model.predict_frame(val), second.model.predict_frame(val))
    assert first.model_version is None


def test_model_adapter_mappings_unseen_categories_and_contributions(
    settings: Settings, val: pl.DataFrame
) -> None:
    model = lgbm.run(settings, FAST, use_mlflow=False).model
    head = val.head(20)
    mapping = {c: head[c].to_list() for c in head.columns}  # extra columns are ignored
    np.testing.assert_allclose(model.predict_proba(mapping), model.predict_frame(head))
    with pytest.raises(KeyError, match="amount"):
        model.predict_proba({c: v for c, v in mapping.items() if c != "amount"})

    odd = head.with_columns(
        pl.lit("never-seen.example").alias("p_email_domain"),
        pl.lit(None, dtype=pl.String).alias("card4"),
    )
    assert np.isfinite(model.predict_frame(odd)).all()

    contributions = model.contributions_frame(head)
    np.testing.assert_allclose(model.contributions(mapping), contributions)
    assert contributions.shape == (head.height, len(model.feature_names) + 1)
    log_odds = contributions.sum(axis=1)
    np.testing.assert_allclose(1 / (1 + np.exp(-log_odds)), model.predict_frame(head), rtol=1e-6)


def test_feature_schema_round_trips_and_fixes_category_levels(settings: Settings) -> None:
    train = load_split(DataLayout(settings.data_dir), "train")
    schema = FeatureSchema.from_training(train, model_inputs_for(train))
    again = FeatureSchema.from_json(schema.to_json())
    assert again == schema
    encoded = again.encode(train.head(3).with_columns(pl.lit("zzz-new").alias("product_cd")))
    assert encoded["product_cd"].isna().all()
    assert list(encoded["product_cd"].cat.categories) == list(schema.categories["product_cd"])
    assert list(encoded.columns) == list(schema.inputs.columns)


@pytest.mark.parametrize(
    ("class_weight", "expected"), [("none", 1.0), ("sqrt", 3.0), ("balanced", 9.0)]
)
def test_scale_pos_weight(class_weight: str, expected: float) -> None:
    assert lgbm.scale_pos_weight(class_weight, [1] + [0] * 9) == pytest.approx(expected)
    assert lgbm.scale_pos_weight(class_weight, [0] * 5) == 1.0


def test_cross_validation_refuses_data_without_fraud(settings: Settings) -> None:
    train = load_split(DataLayout(settings.data_dir), "train").with_columns(
        pl.lit(value=False).alias("is_fraud")
    )
    schema = FeatureSchema.from_training(train, model_inputs_for(train))
    searched = {"num_leaves": 8, "learning_rate": 0.1, "class_weight": "none"}
    with pytest.raises(ValueError, match="no rolling fold"):
        lgbm.cross_validate(train, schema, searched, FAST, lgbm.base_params(0, 1))


def test_cli_prints_the_row(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("FRAUDLENS_REPORTS_DIR", str(settings.reports_dir))
    assert lgbm.main(["--no-mlflow", "--n-trials", "2", "--max-rounds", "50"]) == 0
    assert "| lightgbm-tuned (val) |" in capsys.readouterr().out
