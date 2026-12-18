"""``make ensemble-check``: does the meta-model need raw signals? A rolling check on validation.

The test split has been read once (FL-15) and the IEEE-CIS data ends there, so a change to
the meta-model cannot be judged on an untouched later period. This check stays inside
validation, where both base models are out of sample: it cuts validation into
``folds + 1`` time blocks with :func:`fraudlens.core.splits.rolling_cv_folds`, fits each
meta-model variant on the earlier blocks and scores the next block, rolling forward.

Variants: LightGBM alone, the sequence model alone, the meta-model on the two scores only
(the default since ADR-0014), and the meta-model with every raw signal in
:data:`fraudlens.training.ensemble.SIGNALS` (the FL-15 behaviour). PR-AUC and recall at the
target FPR are ranking metrics, so calibration is left out. For each signal the report also
gives the largest standardised value seen in the scored blocks, which is how far the
meta-model had to extrapolate.

It reads ``gold/ensemble/teacher_val.parquet`` (written by ``make ensemble``) for the base
scores and never reads the test split. Writes ``reports/ensemble_check.md``.

Usage: ``python -m fraudlens.training.ensemble_check [--folds 3] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.evaluation import FloatArray, average_precision, operating_point
from fraudlens.core.layout import DataLayout
from fraudlens.core.splits import rolling_cv_folds
from fraudlens.training.ensemble import (
    LGBM_INPUT,
    SEQUENCE_INPUT,
    SIGNALS,
    ensemble_dir,
    fit_meta,
    signal_columns,
)
from fraudlens.training.model_run import load_split
from fraudlens.training.provenance import run_tags

REPORT_FILE = "ensemble_check.md"
TWO_SCORES = "meta: two scores"
WITH_SIGNALS = "meta: scores + signals"


@dataclass(frozen=True)
class FoldScore:
    fold: int
    rows: int
    frauds: int
    pr_auc: Mapping[str, float]
    recall: Mapping[str, float]
    max_abs_z: Mapping[str, float]  # per signal, on the scored block


def val_columns(layout: DataLayout) -> tuple[pl.DataFrame, dict[str, FloatArray]]:
    """Validation rows in time order, with both base scores and every raw signal present."""
    teacher_path = ensemble_dir(layout) / "teacher_val.parquet"
    if not teacher_path.exists():
        msg = f"{teacher_path} is missing; run make ensemble first"
        raise FileNotFoundError(msg)
    teacher = pl.read_parquet(teacher_path).select("transaction_id", LGBM_INPUT, SEQUENCE_INPUT)
    frame = load_split(layout, "val").join(
        teacher, on="transaction_id", how="inner", maintain_order="left"
    )
    if frame.height != teacher.height:
        msg = "teacher_val.parquet does not match gold/val; run make ensemble again"
        raise ValueError(msg)
    columns: dict[str, FloatArray] = {
        LGBM_INPUT: frame[LGBM_INPUT].to_numpy().astype(np.float64),
        SEQUENCE_INPUT: frame[SEQUENCE_INPUT].to_numpy().astype(np.float64),
        **signal_columns(frame, SIGNALS),
    }
    return frame, columns


def _mask(frame: pl.DataFrame, window_mask: pl.Expr) -> np.ndarray:
    return frame.select(window_mask.alias("m"))["m"].to_numpy()


def rolling_check(
    frame: pl.DataFrame,
    columns: Mapping[str, FloatArray],
    *,
    folds: int = 3,
    target_fpr: float = 0.01,
    meta_c: float = 1.0,
) -> list[FoldScore]:
    """Fit each variant on blocks ``0..k`` of ``frame`` and score block ``k + 1``."""
    y = frame["is_fraud"].to_numpy().astype(np.int64)
    signals = [name for name in SIGNALS if name in columns]
    base = {k: columns[k] for k in (LGBM_INPUT, SEQUENCE_INPUT)}
    full = {**base, **{name: columns[name] for name in signals}}
    out: list[FoldScore] = []
    for fold in rolling_cv_folds(frame, n_folds=folds, gap=timedelta(0)):
        fit = _mask(frame, fold.train_window.mask())
        score = _mask(frame, fold.val_window.mask())
        if len(np.unique(y[fit])) < 2 or len(np.unique(y[score])) < 2:
            continue
        scores: dict[str, FloatArray] = {
            "lightgbm": base[LGBM_INPUT][score],
            "sequence": base[SEQUENCE_INPUT][score],
        }
        metas = {}
        for name, cols in ((TWO_SCORES, base), (WITH_SIGNALS, full)):
            metas[name] = fit_meta({k: v[fit] for k, v in cols.items()}, y[fit], c=meta_c)
            scores[name] = metas[name].decision({k: v[score] for k, v in cols.items()})
        wide = metas[WITH_SIGNALS]
        z = wide.standardise(wide.design({k: v[score] for k, v in full.items()}))
        y_s = y[score]
        out.append(
            FoldScore(
                fold=fold.index,
                rows=int(score.sum()),
                frauds=int(y_s.sum()),
                pr_auc={k: average_precision(y_s, s) for k, s in scores.items()},
                recall={k: operating_point(y_s, s, target_fpr).recall for k, s in scores.items()},
                max_abs_z={
                    name: float(np.max(np.abs(z[:, wide.inputs.index(name)]))) for name in signals
                },
            )
        )
    return out


def _mean(values: Sequence[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return float(np.mean(finite)) if finite else math.nan


def render(results: Sequence[FoldScore], *, target_fpr: float) -> str:
    if not results:
        return "# Ensemble rolling check\n\nNo fold had both classes on both sides.\n"
    names = list(results[0].pr_auc)
    fpr = f"{target_fpr:.0%}"
    lines = [
        "# Ensemble rolling check (validation only)",
        "",
        "Written by `make ensemble-check` (ADR-0014). Each fold fits the meta-model on the",
        "earlier blocks of validation and scores the next block; the test split is not read.",
        "",
        "## PR-AUC per scored block",
        "",
        "| Fold | Rows | Frauds | " + " | ".join(names) + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for r in results:
        cells = " | ".join(f"{r.pr_auc[n]:.4f}" for n in names)
        lines.append(f"| {r.fold + 1} | {r.rows:,} | {r.frauds:,} | {cells} |")
    means = " | ".join(f"**{_mean([r.pr_auc[n] for r in results]):.4f}**" for n in names)
    lines += [f"| mean | | | {means} |", "", f"## Recall at {fpr} FPR per scored block", ""]
    lines += ["| Fold | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in results:
        lines.append(f"| {r.fold + 1} | " + " | ".join(f"{r.recall[n]:.1%}" for n in names) + " |")
    signals = list(results[0].max_abs_z)
    gap = _mean([r.pr_auc[WITH_SIGNALS] - r.pr_auc[TWO_SCORES] for r in results])
    lines += [
        "",
        "## How far the signals were extrapolated",
        "",
        "Largest |standardised value| of each signal in the scored block, using the mean and",
        "spread of the blocks the meta-model was fitted on. Values far above 10 mean the",
        "meta-model read inputs well outside anything it was fitted on.",
        "",
        "| Fold | " + " | ".join(f"`{s}`" for s in signals) + " |",
        "|---|" + "---|" * len(signals),
    ]
    for r in results:
        lines.append(
            f"| {r.fold + 1} | " + " | ".join(f"{r.max_abs_z[s]:.1f}" for s in signals) + " |"
        )
    lines += [
        "",
        f"Mean PR-AUC gain from adding the signals: **{gap:+.4f}**. ADR-0014 keeps the two-score",
        "meta-model unless the signals add more than 0.01 and their extrapolation is bounded.",
        "",
    ]
    return "\n".join(lines)


def run(
    settings: Settings, *, folds: int = 3, meta_c: float = 1.0, use_mlflow: bool = True
) -> Path:
    layout = DataLayout(settings.data_dir)
    frame, columns = val_columns(layout)
    results = rolling_check(
        frame, columns, folds=folds, target_fpr=settings.target_fpr, meta_c=meta_c
    )
    report = settings.reports_dir / REPORT_FILE
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    report.write_text(render(results, target_fpr=settings.target_fpr), encoding="utf-8")
    if use_mlflow and results:
        with build_metrics_sink(settings, run_name="ensemble-check") as sink:
            sink.set_tags({**run_tags(layout.version_file), "stage": "ensemble-check"})
            sink.log_params({"folds": folds, "meta_c": meta_c, "seed": settings.seed})
            metrics = {
                f"mean_pr_auc_{name.replace(':', '').replace(' ', '_').replace('+', 'plus')}": (
                    _mean([r.pr_auc[name] for r in results])
                )
                for name in results[0].pr_auc
            }
            sink.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
            sink.log_text(report.read_text(encoding="utf-8"), REPORT_FILE)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--meta-c", type=float, default=1.0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    path = run(Settings(), folds=args.folds, meta_c=args.meta_c, use_mlflow=not args.no_mlflow)
    print(path.read_text(encoding="utf-8"))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
