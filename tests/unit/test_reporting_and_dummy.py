import json
from pathlib import Path

import polars as pl
import pytest

from fraudlens.config import Settings
from fraudlens.core.evaluation import evaluate
from fraudlens.core.layout import DataLayout
from fraudlens.training import eval_dummy
from fraudlens.training.reporting import (
    COMPARISON_FILE,
    append_comparison_row,
    calibration_json,
    log_evaluation,
)


class RecordingSink:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.params: dict[str, object] = {}

    def log_params(self, params: dict[str, object]) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.metrics.update(metrics)

    def set_tags(self, tags: dict[str, str]) -> None:
        del tags


def test_log_evaluation_prefixes_metrics() -> None:
    sink = RecordingSink()
    log_evaluation(sink, evaluate([1, 0], [0.9, 0.1], [5.0, 5.0]), split="val")
    assert sink.metrics["val_pr_auc"] == 1.0
    assert sink.params["eval_max_fpr"] == 0.01


def test_comparison_file_gets_header_once(tmp_path: Path) -> None:
    result = evaluate([1, 0], [0.9, 0.1], [5.0, 5.0])
    append_comparison_row(tmp_path, "a", result, data_version="v1")
    append_comparison_row(tmp_path, "b", result, data_version="v1")
    text = (tmp_path / COMPARISON_FILE).read_text(encoding="utf-8")
    assert text.count("| Model |") == 1
    assert "| a |" in text
    assert "| b |" in text


def test_calibration_json() -> None:
    bins = json.loads(calibration_json(evaluate([1, 0], [0.9, 0.1], [5.0, 5.0])))
    assert [b["count"] for b in bins] == [1, 1]


@pytest.fixture
def gold_dir(gold_data_dir: Path) -> Path:
    return gold_data_dir


def test_eval_dummy_logs_and_appends(
    gold_dir: Path, tmp_path: Path, mlflow_store: tuple[str, Path]
) -> None:
    import mlflow  # noqa: PLC0415

    uri, artifacts = mlflow_store
    settings = Settings(
        data_dir=gold_dir,
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=uri,
        mlflow_artifact_root=artifacts,
    )
    result, row = eval_dummy.run(settings)
    assert row.startswith("| dummy-random |")
    assert result.n == pl.read_parquet(DataLayout(gold_dir).gold_split("test")).height
    # same seed, same scores
    again, _ = eval_dummy.run(settings, use_mlflow=False)
    assert again.pr_auc == result.pr_auc

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("fraudlens")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.data.tags["model"] == "dummy-random"
    assert (
        run.data.tags["data_version"] == (gold_dir / "VERSION").read_text(encoding="utf-8").strip()
    )
    assert run.data.metrics["test_pr_auc"] == pytest.approx(result.pr_auc)
    assert run.info.run_id[:8] in row
    assert (tmp_path / "reports" / COMPARISON_FILE).read_text(encoding="utf-8").count(
        "dummy-random"
    ) == 2
