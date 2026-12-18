from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.training import baseline_lr
from fraudlens.training.model_run import load_split
from fraudlens.training.reporting import COMPARISON_FILE


@pytest.fixture
def settings(gold_data_dir: Path, tmp_path: Path, mlflow_store: tuple[str, Path]) -> Settings:
    uri, artifacts = mlflow_store
    return Settings(
        data_dir=gold_data_dir,
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=uri,
        mlflow_artifact_root=artifacts,
    )


def test_pipeline_fits_and_scores_probabilities(settings: Settings) -> None:
    outcome = baseline_lr.run(settings, use_mlflow=False)
    val = load_split(DataLayout(settings.data_dir), "val")
    scores = outcome.model.predict_frame(val)
    assert scores.shape == (val.height,)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert outcome.result.n == val.height
    assert "logistic-regression (val)" in outcome.record.row


def test_adapter_scores_column_mappings_like_frames(settings: Settings) -> None:
    model = baseline_lr.run(settings, use_mlflow=False).model
    val = load_split(DataLayout(settings.data_dir), "val").head(25)
    mapping = {c: val[c].to_list() for c in val.columns}  # extra columns are ignored
    np.testing.assert_allclose(model.predict_proba(mapping), model.predict_frame(val))
    assert list(model.feature_names) == list(model.inputs.columns)
    with pytest.raises(KeyError, match="amount"):
        model.predict_proba({c: v for c, v in mapping.items() if c != "amount"})


def test_unseen_and_missing_categories_do_not_fail(settings: Settings) -> None:
    model = baseline_lr.run(settings, use_mlflow=False).model
    val = load_split(DataLayout(settings.data_dir), "val").head(5)
    odd = val.with_columns(
        pl.lit("never-seen.example").alias("p_email_domain"),
        pl.lit(None, dtype=pl.String).alias("card4"),
    )
    scores = model.predict_frame(odd)
    assert np.isfinite(scores).all()


def test_run_is_reproducible_and_logged(settings: Settings) -> None:
    import mlflow  # noqa: PLC0415

    first = baseline_lr.run(settings)
    second = baseline_lr.run(settings, use_mlflow=False)
    assert first.result.pr_auc == second.result.pr_auc

    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    experiment = client.get_experiment_by_name("fraudlens")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.data.tags["model"] == "logistic-regression"
    assert run.data.tags["data_version"] == first.record.data_version
    assert run.data.tags["git_sha"]
    assert run.data.params["class_weight"] == "balanced"
    assert run.data.metrics["val_pr_auc"] == pytest.approx(first.result.pr_auc)
    text = (settings.reports_dir / COMPARISON_FILE).read_text(encoding="utf-8")
    assert text.count("| logistic-regression (val) |") == 2
    assert run.info.run_id[:8] in first.record.row


def test_cli_prints_the_row(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("FRAUDLENS_REPORTS_DIR", str(settings.reports_dir))
    assert baseline_lr.main(["--no-mlflow", "--alpha", "0.5"]) == 0
    assert "| logistic-regression (val) |" in capsys.readouterr().out
