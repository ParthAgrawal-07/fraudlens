"""MetricsSink adapter that records runs in a local MLflow tracking store.

MLflow 3.x puts the plain ``./mlruns`` file store in maintenance mode and refuses it unless
``MLFLOW_ALLOW_FILE_STORE`` is set, so FraudLens keeps tracking local and file-based but
uses MLflow's supported SQLite backend: ``mlruns/mlflow.db`` for runs and
``mlruns/artifacts`` for artifacts. No server is needed; ``make mlflow-ui`` browses it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

import mlflow
from mlflow.tracking import MlflowClient


class MlflowMetricsSink:
    """Implements :class:`fraudlens.core.ports.MetricsSink` for one MLflow run.

    Use as a context manager so the run is always closed, also on errors. With
    ``nested=True`` the run becomes a child of the run that is open, as used for tuning
    trials::

        with MlflowMetricsSink(uri, artifacts, "fraudlens", run_name="eval-dummy") as sink:
            sink.log_metrics({"pr_auc": 0.1})
    """

    def __init__(
        self,
        tracking_uri: str,
        artifact_root: Path,
        experiment_name: str,
        run_name: str | None = None,
        *,
        nested: bool = False,
    ) -> None:
        self._tracking_uri = tracking_uri
        self._nested = nested
        self._artifact_root = artifact_root
        self._experiment_name = experiment_name
        self._run_name = run_name
        self._run_id: str | None = None

    @property
    def run_id(self) -> str:
        if self._run_id is None:
            msg = "the MLflow run has not started; use the sink as a context manager"
            raise RuntimeError(msg)
        return self._run_id

    def __enter__(self) -> Self:
        mlflow.set_tracking_uri(self._tracking_uri)
        # models registered during the run go to the same store, even if this process
        # loaded a model from another registry earlier (which sets the global registry URI)
        mlflow.set_registry_uri(self._tracking_uri)
        client = MlflowClient(tracking_uri=self._tracking_uri)
        experiment = client.get_experiment_by_name(self._experiment_name)
        if experiment is None:
            self._artifact_root.mkdir(parents=True, exist_ok=True)
            experiment_id = client.create_experiment(
                self._experiment_name,
                artifact_location=self._artifact_root.resolve().as_uri(),
            )
        else:
            experiment_id = experiment.experiment_id
        run = mlflow.start_run(
            experiment_id=experiment_id, run_name=self._run_name, nested=self._nested
        )
        self._run_id = run.info.run_id
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        mlflow.end_run(status="FAILED" if exc_type is not None else "FINISHED")

    def log_params(self, params: Mapping[str, str | int | float | bool]) -> None:
        mlflow.log_params(dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        mlflow.log_metrics(dict(metrics))

    def set_tags(self, tags: Mapping[str, str]) -> None:
        mlflow.set_tags(dict(tags))

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Copy a local file (for example a model checkpoint) into the run's artifacts."""
        mlflow.log_artifact(str(path), artifact_path)

    def log_text(self, text: str, artifact_file: str) -> None:
        """Store a small text artifact (for example a markdown report) with the run."""
        mlflow.log_text(text, artifact_file)
