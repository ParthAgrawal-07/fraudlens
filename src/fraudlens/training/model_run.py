"""Shared steps of every training command: load splits, evaluate, record the run.

Each model trains on ``train`` and is judged once on ``val`` through the FL-5 harness; the
test split stays untouched until Sprint 4. Every run logs its parameters, validation
metrics, data version and git sha to MLflow and appends one row to
``reports/model_comparison.md`` whose model name ends in ``(val)``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.evaluation import CostMatrix, EvalResult, FloatArray, evaluate
from fraudlens.core.features import feature_names
from fraudlens.core.layout import DataLayout
from fraudlens.core.model_inputs import ModelInputs, add_row_features, select_inputs
from fraudlens.training.artifacts import validate_features
from fraudlens.training.provenance import run_tags
from fraudlens.training.reporting import append_comparison_row, calibration_json, log_evaluation

Params = Mapping[str, str | int | float | bool]
EVAL_SPLIT = "val"


def split_path(layout: DataLayout, name: str) -> str:
    """``gold/features_<name>.parquet`` when ``make features`` has run, else the plain split."""
    features = layout.gold_dir / f"features_{name}.parquet"
    if features.exists():
        validate_features(layout, name)
        return str(features)
    return str(layout.gold_split(name))


def load_split(layout: DataLayout, name: str) -> pl.DataFrame:
    """One split with the row-local model columns added."""
    return add_row_features(pl.read_parquet(split_path(layout, name)))


def model_inputs_for(frame: pl.DataFrame) -> ModelInputs:
    """Base columns plus every point-in-time feature that ``make features`` added."""
    engineered = [name for name in feature_names() if name in frame.columns]
    return select_inputs(frame.columns, extra_numeric=engineered)


def evaluate_scores(frame: pl.DataFrame, scores: FloatArray, settings: Settings) -> EvalResult:
    return evaluate(
        frame["is_fraud"].to_numpy(),
        scores,
        frame["amount"].to_numpy(),
        CostMatrix(false_alarm_cost=settings.false_alarm_cost),
        max_fpr=settings.target_fpr,
    )


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    row: str
    data_version: str


def record_run(
    settings: Settings,
    *,
    model: str,
    params: Params,
    result: EvalResult,
    inputs: ModelInputs,
    use_mlflow: bool = True,
    extra_metrics: Mapping[str, float] | None = None,
    on_run: Callable[[MlflowMetricsSink], None] | None = None,
    sink: MlflowMetricsSink | None = None,
) -> RunRecord:
    """Log one validation result to MLflow (optional) and append its comparison row.

    Pass ``sink`` to log into a run that is already open (FL-8 opens its run first so the
    tuning trials nest under it); otherwise a new run is opened and closed here.
    """
    layout = DataLayout(settings.data_dir)
    tags = run_tags(layout.version_file)
    run_id = ""
    if sink is not None:
        run_id = _log_run(
            sink,
            settings=settings,
            model=model,
            params=params,
            result=result,
            inputs=inputs,
            tags=tags,
            extra_metrics=extra_metrics,
        )
        if on_run is not None:
            on_run(sink)
    elif use_mlflow:
        with build_metrics_sink(settings, run_name=f"train-{model}") as opened:
            run_id = _log_run(
                opened,
                settings=settings,
                model=model,
                params=params,
                result=result,
                inputs=inputs,
                tags=tags,
                extra_metrics=extra_metrics,
            )
            if on_run is not None:
                on_run(opened)
    row = append_comparison_row(
        settings.reports_dir,
        f"{model} ({EVAL_SPLIT})",
        result,
        data_version=tags["data_version"],
        run_id=run_id,
    )
    return RunRecord(run_id=run_id, row=row, data_version=tags["data_version"])


def _log_run(
    sink: MlflowMetricsSink,
    *,
    settings: Settings,
    model: str,
    params: Params,
    result: EvalResult,
    inputs: ModelInputs,
    tags: Mapping[str, str],
    extra_metrics: Mapping[str, float] | None,
) -> str:
    sink.set_tags({**tags, "stage": "training", "model": model})
    sink.log_params({**params, "seed": settings.seed, **_input_params(inputs)})
    log_evaluation(sink, result, split=EVAL_SPLIT)
    if extra_metrics:
        sink.log_metrics(extra_metrics)
    sink.log_text(calibration_json(result), f"calibration_{EVAL_SPLIT}.json")
    sink.log_text(feature_list_json(inputs), "features.json")
    return sink.run_id


def feature_list_json(inputs: ModelInputs) -> str:
    return json.dumps(
        {"numeric": list(inputs.numeric), "categorical": list(inputs.categorical)}, indent=2
    )


def _input_params(inputs: ModelInputs) -> dict[str, int]:
    return {"n_numeric": len(inputs.numeric), "n_categorical": len(inputs.categorical)}


def labels(frame: pl.DataFrame) -> Sequence[int]:
    return frame["is_fraud"].cast(pl.Int64).to_list()
