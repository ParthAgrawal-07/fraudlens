from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.core.ports import MetricsSink


def test_logs_params_metrics_tags_and_text(mlflow_store: tuple[str, Path]) -> None:
    uri, artifacts = mlflow_store
    with MlflowMetricsSink(uri, artifacts, "unit", run_name="smoke") as sink:
        port: MetricsSink = sink  # the adapter satisfies the port structurally
        port.log_params({"seed": 42, "model": "dummy"})
        port.log_metrics({"pr_auc": 0.25})
        port.set_tags({"data_version": "abc123"})
        sink.log_text("| a |", "report.md")
        run_id = sink.run_id

    run = MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params == {"seed": "42", "model": "dummy"}
    assert run.data.metrics == {"pr_auc": 0.25}
    assert run.data.tags["data_version"] == "abc123"
    assert (artifacts / run.info.experiment_id).exists() or any(artifacts.rglob("report.md"))


def test_failed_block_marks_run_failed(mlflow_store: tuple[str, Path]) -> None:
    uri, artifacts = mlflow_store
    started: list[str] = []

    def fail_inside_run() -> None:
        with MlflowMetricsSink(uri, artifacts, "unit") as sink:
            started.append(sink.run_id)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail_inside_run()
    (run_id,) = started
    assert MlflowClient(tracking_uri=uri).get_run(run_id).info.status == "FAILED"


def test_run_id_before_start_is_an_error(mlflow_store: tuple[str, Path]) -> None:
    uri, artifacts = mlflow_store
    with pytest.raises(RuntimeError, match="not started"):
        _ = MlflowMetricsSink(uri, artifacts, "unit").run_id


def test_reuses_existing_experiment(mlflow_store: tuple[str, Path]) -> None:
    uri, artifacts = mlflow_store
    with MlflowMetricsSink(uri, artifacts, "same") as first:
        first_id = first.run_id
    with MlflowMetricsSink(uri, artifacts, "same") as second:
        second_id = second.run_id
    client = MlflowClient(tracking_uri=uri)
    assert (
        client.get_run(first_id).info.experiment_id == client.get_run(second_id).info.experiment_id
    )
