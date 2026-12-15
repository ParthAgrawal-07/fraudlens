"""``make eval-dummy``: a random-score model through the harness, as the floor to beat.

A model that scores at random should land at PR-AUC about equal to the fraud rate, ROC-AUC
about 0.5 and recall at 1% FPR about 1%. If a real model does not clearly beat this row,
something is wrong.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import polars as pl

from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.evaluation import CostMatrix, EvalResult, FloatArray, evaluate
from fraudlens.core.layout import DataLayout
from fraudlens.training.provenance import run_tags
from fraudlens.training.reporting import append_comparison_row, calibration_json, log_evaluation

MODEL_NAME = "dummy-random"


def score_randomly(frame: pl.DataFrame, seed: int) -> FloatArray:
    return np.random.default_rng(seed).random(frame.height)


def run(settings: Settings, *, use_mlflow: bool = True) -> tuple[EvalResult, str]:
    layout = DataLayout(settings.data_dir)
    test = pl.read_parquet(layout.gold_split("test"), columns=["is_fraud", "amount"])
    scores = score_randomly(test, settings.seed)
    result = evaluate(
        test["is_fraud"].to_numpy(),
        scores,
        test["amount"].to_numpy(),
        CostMatrix(false_alarm_cost=settings.false_alarm_cost),
        max_fpr=settings.target_fpr,
    )
    tags = run_tags(layout.version_file)
    run_id = ""
    if use_mlflow:
        with build_metrics_sink(settings, run_name=f"eval-{MODEL_NAME}") as sink:
            sink.set_tags({**tags, "stage": "evaluation", "model": MODEL_NAME})
            sink.log_params({"seed": settings.seed, "false_alarm_cost": settings.false_alarm_cost})
            log_evaluation(sink, result)
            sink.log_text(calibration_json(result), "calibration_test.json")
            run_id = sink.run_id
    row = append_comparison_row(
        settings.reports_dir, MODEL_NAME, result, data_version=tags["data_version"], run_id=run_id
    )
    return result, row


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    _, row = run(Settings(), use_mlflow=not args.no_mlflow)
    print(row)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
