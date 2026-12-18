"""``make train-lgbm``: LightGBM tuned with Optuna on rolling time folds (FL-8).

1. An Optuna study (TPE sampler, fixed seed) searches the tree, sampling and
   regularisation parameters below. Each trial trains one booster per expanding-window fold
   from :func:`fraudlens.core.splits.rolling_cv_folds` on the training split, with early
   stopping on average precision (PR-AUC) of the fold's validation block, and scores the
   mean fold PR-AUC. Folds without a fraud case in either part are skipped.
2. Every trial is a nested MLflow run under the training run; the trial table and the best
   parameters are saved with the training run (and in an Optuna storage if one is given).
3. The best parameters are refitted on the whole training split for the mean number of
   rounds that early stopping chose, and the booster is evaluated once on validation
   through the FL-5 harness. The test split stays untouched until Sprint 4.
4. The booster, its feature schema and data version go to the MLflow model registry as
   ``fraudlens-lgbm``.

Usage: ``python -m fraudlens.training.lgbm [--n-trials 50] [--n-folds 4]
[--study-storage sqlite:///mlruns/optuna.db] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import lightgbm as lgb
import optuna
import polars as pl

from fraudlens.adapters.lightgbm_model import FeatureSchema, LightgbmModel
from fraudlens.adapters.mlflow_registry import log_lightgbm_model
from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.evaluation import EvalResult
from fraudlens.core.layout import DataLayout
from fraudlens.core.splits import rolling_cv_folds
from fraudlens.core.versioning import read_version
from fraudlens.training.model_run import (
    RunRecord,
    evaluate_scores,
    labels,
    load_split,
    model_inputs_for,
    record_run,
)

MODEL_NAME = "lightgbm-tuned"
REGISTERED_MODEL = "fraudlens-lgbm"
#: How the positive class is up-weighted: not at all, by sqrt(neg/pos), or by neg/pos.
CLASS_WEIGHTS = ("none", "sqrt", "balanced")


@dataclass(frozen=True)
class LgbmConfig:
    n_trials: int = 50
    n_folds: int = 4
    fold_gap_days: float | None = None
    max_rounds: int = 2_000
    early_stopping_rounds: int = 100
    num_threads: int = 4
    study_storage: str | None = None

    def params(self) -> dict[str, str | int | float | bool]:
        return {
            "model_type": "lightgbm",
            "n_trials": self.n_trials,
            "n_folds": self.n_folds,
            "fold_gap_days": self.fold_gap_days if self.fold_gap_days is not None else 7.0,
            "max_rounds": self.max_rounds,
            "early_stopping_rounds": self.early_stopping_rounds,
            "tuning_objective": "mean_fold_pr_auc",
        }


def base_params(seed: int, num_threads: int) -> dict[str, Any]:
    """Fixed LightGBM settings; deterministic so a seed reproduces a run on one machine."""
    return {
        "objective": "binary",
        "metric": "average_precision",
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": num_threads,
        "verbosity": -1,
        "bagging_freq": 1,
    }


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """The search space. ``class_weight`` is turned into ``scale_pos_weight`` per dataset."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 400, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "class_weight": trial.suggest_categorical("class_weight", CLASS_WEIGHTS),
    }


def scale_pos_weight(class_weight: str, y: Sequence[int]) -> float:
    positives = sum(y)
    negatives = len(y) - positives
    if class_weight == "none" or positives == 0:
        return 1.0
    ratio = negatives / positives
    return math.sqrt(ratio) if class_weight == "sqrt" else ratio


def booster_params(
    searched: Mapping[str, Any], y: Sequence[int], base: Mapping[str, Any]
) -> dict[str, Any]:
    params = {k: v for k, v in searched.items() if k != "class_weight"}
    params["scale_pos_weight"] = scale_pos_weight(str(searched["class_weight"]), y)
    return {**base, **params}


def make_dataset(
    frame: pl.DataFrame, schema: FeatureSchema, reference: lgb.Dataset | None = None
) -> lgb.Dataset:
    return lgb.Dataset(
        schema.encode(frame), label=labels(frame), reference=reference, free_raw_data=False
    )


@dataclass(frozen=True)
class FoldScore:
    fold: int
    pr_auc: float
    best_iteration: int


def cross_validate(
    train: pl.DataFrame,
    schema: FeatureSchema,
    searched: Mapping[str, Any],
    config: LgbmConfig,
    base: Mapping[str, Any],
) -> list[FoldScore]:
    """Early-stopped boosters on each rolling fold; folds that cannot be scored are skipped."""
    scores: list[FoldScore] = []
    folds = rolling_cv_folds(
        train,
        config.n_folds,
        timedelta(days=config.fold_gap_days if config.fold_gap_days is not None else 7.0),
    )
    for fold in folds:
        y_train, y_val = labels(fold.train), labels(fold.val)
        if sum(y_train) == 0 or sum(y_val) == 0:
            continue
        train_set = make_dataset(fold.train, schema)
        val_set = make_dataset(fold.val, schema, reference=train_set)
        booster = lgb.train(
            booster_params(searched, y_train, base),
            train_set,
            num_boost_round=config.max_rounds,
            valid_sets=[val_set],
            valid_names=["fold_val"],
            callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
        )
        best = booster.best_iteration or config.max_rounds
        pr_auc = float(booster.best_score["fold_val"]["average_precision"])
        scores.append(FoldScore(fold=fold.index, pr_auc=pr_auc, best_iteration=best))
    if not scores:
        msg = "no rolling fold has fraud cases in both its train and validation blocks"
        raise ValueError(msg)
    return scores


@dataclass(frozen=True)
class TuningResult:
    study: optuna.Study
    best_params: dict[str, Any]
    best_rounds: int


def tune(
    train: pl.DataFrame,
    schema: FeatureSchema,
    config: LgbmConfig,
    settings: Settings,
    *,
    use_mlflow: bool,
    study_name: str,
) -> TuningResult:
    base = base_params(settings.seed, config.num_threads)
    optuna.logging.set_verbosity(optuna.logging.INFO)
    sampler = optuna.samplers.TPESampler(seed=settings.seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        storage=config.study_storage,
        study_name=study_name,
        load_if_exists=False,
    )

    def objective(trial: optuna.Trial) -> float:
        searched = suggest_params(trial)
        folds = cross_validate(train, schema, searched, config, base)
        mean_pr_auc = sum(f.pr_auc for f in folds) / len(folds)
        rounds = round(sum(f.best_iteration for f in folds) / len(folds))
        trial.set_user_attr("rounds", rounds)
        trial.set_user_attr("folds_scored", len(folds))
        if use_mlflow:
            with build_metrics_sink(
                settings, run_name=f"trial-{trial.number}", nested=True
            ) as sink:
                sink.set_tags({"stage": "tuning", "model": MODEL_NAME})
                sink.log_params({**_loggable(searched), "trial": trial.number})
                sink.log_metrics(
                    {
                        "cv_pr_auc": mean_pr_auc,
                        "rounds": float(rounds),
                        **{f"fold{f.fold}_pr_auc": f.pr_auc for f in folds},
                    }
                )
        return mean_pr_auc

    study.optimize(objective, n_trials=config.n_trials)
    best = study.best_trial
    return TuningResult(
        study=study, best_params=dict(best.params), best_rounds=int(best.user_attrs["rounds"])
    )


def _loggable(params: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    return {k: v if isinstance(v, str | int | float | bool) else str(v) for k, v in params.items()}


def fit_final(
    train: pl.DataFrame,
    schema: FeatureSchema,
    tuning: TuningResult,
    settings: Settings,
    config: LgbmConfig,
) -> LightgbmModel:
    """Refit the best parameters on the whole training split, no early stopping."""
    y = labels(train)
    params = booster_params(tuning.best_params, y, base_params(settings.seed, config.num_threads))
    booster = lgb.train(
        params, make_dataset(train, schema), num_boost_round=max(tuning.best_rounds, 1)
    )
    return LightgbmModel(booster, schema)


@dataclass(frozen=True)
class LgbmOutcome:
    model: LightgbmModel
    result: EvalResult
    record: RunRecord
    tuning: TuningResult
    model_version: str | None


def run(
    settings: Settings, config: LgbmConfig | None = None, *, use_mlflow: bool = True
) -> LgbmOutcome:
    config = config or LgbmConfig()
    layout = DataLayout(settings.data_dir)
    if (
        layout.silver_manifest.exists()
        and json.loads(layout.silver_manifest.read_text(encoding="utf-8"))["dataset"] == "paysim"
        and config.fold_gap_days is None
    ):
        config = replace(config, fold_gap_days=1.0)
    train, val = load_split(layout, "train"), load_split(layout, "val")
    inputs = model_inputs_for(train)
    schema = FeatureSchema.from_training(train, inputs)
    data_version = read_version(layout.version_file)[:12]
    study_name = f"{MODEL_NAME}-{data_version}-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    if not use_mlflow:
        return _train_and_record(
            settings, config, train=train, val=val, schema=schema, study_name=study_name, sink=None
        )
    with build_metrics_sink(settings, run_name=f"train-{MODEL_NAME}") as sink:
        return _train_and_record(
            settings, config, train=train, val=val, schema=schema, study_name=study_name, sink=sink
        )


def _train_and_record(
    settings: Settings,
    config: LgbmConfig,
    *,
    train: pl.DataFrame,
    val: pl.DataFrame,
    schema: FeatureSchema,
    study_name: str,
    sink: MlflowMetricsSink | None,
) -> LgbmOutcome:
    tuning = tune(
        train, schema, config, settings, use_mlflow=sink is not None, study_name=study_name
    )
    model = fit_final(train, schema, tuning, settings, config)
    result = evaluate_scores(val, model.predict_frame(val), settings)
    version: str | None = None
    params = {
        **config.params(),
        **{f"best_{k}": v for k, v in _loggable(tuning.best_params).items()},
        "best_rounds": tuning.best_rounds,
        "train_rows": train.height,
    }
    extra = {"cv_pr_auc_best": float(tuning.study.best_value)}
    record = record_run(
        settings,
        model=MODEL_NAME,
        params=params,
        result=result,
        inputs=schema.inputs,
        extra_metrics=extra,
        sink=sink,
        use_mlflow=sink is not None,
    )
    if sink is not None:
        sink.log_text(study_table_csv(tuning.study), "optuna_trials.csv")
        sink.log_text(json.dumps(tuning.best_params, indent=2), "best_params.json")
        sink.log_text(json.dumps(asdict(config), indent=2), "lgbm_config.json")
        version = log_lightgbm_model(
            model, registered_name=REGISTERED_MODEL, data_version=record.data_version
        )
    return LgbmOutcome(
        model=model, result=result, record=record, tuning=tuning, model_version=version
    )


def study_table_csv(study: optuna.Study) -> str:
    """One row per trial: number, state, value, parameters and user attributes."""
    rows = [
        {
            "trial": t.number,
            "state": t.state.name,
            "cv_pr_auc": t.value,
            **t.params,
            **{f"attr_{k}": v for k, v in t.user_attrs.items()},
        }
        for t in study.trials
    ]
    return pl.DataFrame(rows).write_csv()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=LgbmConfig.n_trials)
    parser.add_argument("--fold-gap-days", type=float)
    parser.add_argument("--n-folds", type=int, default=LgbmConfig.n_folds)
    parser.add_argument("--max-rounds", type=int, default=LgbmConfig.max_rounds)
    parser.add_argument("--num-threads", type=int, default=LgbmConfig.num_threads)
    parser.add_argument(
        "--study-storage", default=None, help="Optuna storage URL, e.g. sqlite:///mlruns/optuna.db"
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    config = replace(
        LgbmConfig(),
        n_trials=args.n_trials,
        n_folds=args.n_folds,
        fold_gap_days=args.fold_gap_days,
        max_rounds=args.max_rounds,
        num_threads=args.num_threads,
        study_storage=args.study_storage,
    )
    outcome = run(Settings(), config, use_mlflow=not args.no_mlflow)
    print(outcome.record.row)  # CLI output
    if outcome.model_version is not None:
        print(f"registered {REGISTERED_MODEL} version {outcome.model_version}")  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
