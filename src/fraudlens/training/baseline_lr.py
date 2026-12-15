"""``make train-lr``: logistic regression baseline (FL-6).

A scikit-learn ``Pipeline``: median imputation (with missing-value indicators) and
standard scaling for numeric columns, one-hot encoding with a minimum category frequency
for categorical ones, then ``LogisticRegression(class_weight="balanced")``. It is fitted on
the train split and evaluated once on validation through the FL-5 harness.

Usage: ``python -m fraudlens.training.baseline_lr [--alpha 1.0] [--min-frequency 0.001]
[--no-mlflow]``
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraudlens.adapters.sklearn_model import SklearnModel, to_pandas
from fraudlens.config import Settings
from fraudlens.core.evaluation import EvalResult
from fraudlens.core.layout import DataLayout
from fraudlens.core.model_inputs import ModelInputs
from fraudlens.training.model_run import (
    RunRecord,
    evaluate_scores,
    labels,
    load_split,
    model_inputs_for,
    record_run,
)

MODEL_NAME = "logistic-regression"


@dataclass(frozen=True)
class LrConfig:
    alpha: float = 1.0
    min_frequency: float = 0.001
    max_iter: int = 2_000

    def params(self) -> dict[str, str | int | float | bool]:
        return {
            "model_type": "logistic_regression",
            "alpha": self.alpha,
            "min_frequency": self.min_frequency,
            "max_iter": self.max_iter,
            "class_weight": "balanced",
        }


def build_pipeline(inputs: ModelInputs, config: LrConfig, seed: int) -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=config.min_frequency
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, list(inputs.numeric)),
            ("categorical", categorical, list(inputs.categorical)),
        ]
    )
    model = LogisticRegression(
        alpha=config.alpha, class_weight="balanced", max_iter=config.max_iter, random_state=seed
    )
    return Pipeline([("columns", columns), ("model", model)])


@dataclass(frozen=True)
class LrOutcome:
    model: SklearnModel
    result: EvalResult
    record: RunRecord


def run(
    settings: Settings, config: LrConfig | None = None, *, use_mlflow: bool = True
) -> LrOutcome:
    config = config or LrConfig()
    layout = DataLayout(settings.data_dir)
    train, val = load_split(layout, "train"), load_split(layout, "val")
    inputs = model_inputs_for(train)
    pipeline = build_pipeline(inputs, config, settings.seed)
    pipeline.fit(to_pandas(train, inputs), labels(train))
    model = SklearnModel(pipeline, inputs)
    result = evaluate_scores(val, model.predict_frame(val), settings)
    record = record_run(
        settings,
        model=MODEL_NAME,
        params={**config.params(), "train_rows": train.height},
        result=result,
        inputs=inputs,
        use_mlflow=use_mlflow,
    )
    return LrOutcome(model=model, result=result, record=record)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alpha", type=float, default=LrConfig.alpha, help="L2 regularisation strength"
    )
    parser.add_argument("--min-frequency", type=float, default=LrConfig.min_frequency)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    outcome = run(
        Settings(),
        LrConfig(alpha=args.alpha, min_frequency=args.min_frequency),
        use_mlflow=not args.no_mlflow,
    )
    print(outcome.record.row)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
