"""``make ensemble``: stack LightGBM and a sequence model, calibrate, pick a threshold (FL-15).

1. Score every split with the registered ``fraudlens-lgbm`` and the mean of the chosen
   sequence model's seed checkpoints (``--sequence-model``, the GRU by default, which
   scored higher than the Temporal Transformer on IEEE-CIS; the Transformer is the other
   choice).
2. Cut validation in time (:func:`fraudlens.core.ensemble.time_halves`). The earlier half
   fits a logistic-regression meta-model on the two base logits. Raw signals (``--signals``)
   can be added, but none are by default: they enter as standardised values with no upper
   limit, and one user's burst of transactions in the test split pushed them hundreds of
   standard deviations out of range (ADR-0014).
3. The later half compares Platt and isotonic calibration by time-blocked cross-validated
   Brier score, keeps the better one, and sweeps thresholds for the largest expected
   savings under the ADR-0004 cost matrix. Decision bands: block at that threshold, review
   down to the 1%-FPR threshold.
4. Evaluate on the **test split exactly once**. A guard file in ``reports/`` records the
   first test evaluation; a second one is refused unless ``--allow-test-reuse`` is given,
   which is then tagged on the run.
5. Log everything to MLflow, register ``fraudlens-ensemble`` (the spec as JSON) and write
   the teacher scores for FL-16 to ``gold/ensemble/teacher_<split>.parquet``.

Usage: ``python -m fraudlens.training.ensemble [--sequence-model gru|transformer]
[--lgbm-version latest] [--folds 5] [--signals NAME ...] [--allow-test-reuse] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from fraudlens.adapters.lightgbm_model import LightgbmModel
from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.ensemble import (
    CalibrationChoice,
    EnsembleSpec,
    MetaModel,
    ThresholdChoice,
    choose_calibrator,
    cost_threshold,
    decision_bands,
    design_matrix,
    standardisation,
    time_halves,
)
from fraudlens.core.evaluation import CostMatrix, EvalResult, FloatArray, operating_point
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import file_sha256, read_version
from fraudlens.models import MODEL_KINDS, ModelKind
from fraudlens.training.checkpoints import load_checkpoint
from fraudlens.training.compare import checkpoint_paths, load_lightgbm
from fraudlens.training.model_run import evaluate_scores, load_split
from fraudlens.training.provenance import run_tags
from fraudlens.training.reporting import append_comparison_row, calibration_json
from fraudlens.training.sequences import SequenceDataset, SequenceStore, make_loader
from fraudlens.training.trainer import predict, resolve_device

REGISTERED_MODEL = "fraudlens-ensemble"
SPEC_ARTIFACT = "ensemble"
SPEC_FILE = "ensemble.json"
TEST_GUARD = "test_evaluation.json"
REPORT_FILE = "final_test.md"
LGBM_INPUT = "lgbm_score"
SEQUENCE_INPUT = "sequence_score"
#: Raw signals the meta-model can read besides the two base scores, when asked to with
#: ``--signals``. None are used by default (ADR-0014).
SIGNALS: tuple[str, ...] = (
    "log_amount",
    "user_txn_count_24h",
    "user_amount_zscore",
    "device_fraud_rate",
)
TIME = "event_seconds"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class EnsembleConfig:
    sequence_model: ModelKind = "gru"
    lgbm_version: str = "latest"
    folds: int = 5
    meta_c: float = 1.0
    allow_test_reuse: bool = False
    device: str = "auto"
    signals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = [s for s in self.signals if s not in SIGNALS]
        if unknown:
            msg = f"unknown meta-model signals {unknown}; choose from {list(SIGNALS)}"
            raise ValueError(msg)


@dataclass(frozen=True)
class EnsembleOutcome:
    spec: EnsembleSpec
    calibration: CalibrationChoice
    threshold: ThresholdChoice
    val_late: Mapping[str, EvalResult]  # base models and the ensemble on the later half
    test: EvalResult
    test_at_block: ThresholdChoice  # savings, recall and FPR at the block threshold on test
    run_id: str
    model_version: str
    teacher_dir: Path


def ensemble_dir(layout: DataLayout) -> Path:
    return layout.gold_dir / "ensemble"


# --- base scores ---------------------------------------------------------------------------


def sequence_scores(
    settings: Settings, store: SequenceStore, kind: ModelKind, split: str, device: str = "cpu"
) -> tuple[FloatArray, str]:
    """Mean fraud probability over every seed checkpoint of ``kind`` on ``split``."""
    paths = checkpoint_paths(settings.checkpoint_dir, kind)
    if not paths:
        msg = f"no {kind} checkpoints in {settings.checkpoint_dir}; run make train-{kind} first"
        raise FileNotFoundError(msg)
    loader = make_loader(SequenceDataset(store, split), batch_size=2048, shuffle=False, seed=0)
    runs = []
    target = resolve_device(device)
    for _, path in paths:
        checkpoint = load_checkpoint(path, target)
        if any(checkpoint.info.get(k) != v for k, v in store.metadata.checkpoint_inputs().items()):
            raise ValueError(f"stale checkpoint inputs in {path}; retrain {kind}")
        if checkpoint.max_len != store.metadata.max_len:
            msg = f"{path} was trained on max_len {checkpoint.max_len}; rebuild or retrain"
            raise ValueError(msg)
        runs.append(predict(checkpoint.model, loader, target))
    source = f"{kind} seeds " + ",".join(str(seed) for seed, _ in paths)
    return np.mean(runs, axis=0), source


def split_columns(
    frame: pl.DataFrame,
    lgbm: LightgbmModel,
    sequence: FloatArray,
    signals: Sequence[str] = (),
) -> dict[str, FloatArray]:
    """Meta-model inputs for one split: the two base scores and ``signals`` (when present)."""
    columns: dict[str, FloatArray] = {
        LGBM_INPUT: lgbm.predict_frame(frame),
        SEQUENCE_INPUT: np.asarray(sequence, dtype=np.float64),
    }
    columns.update(signal_columns(frame, signals))
    return columns


def signal_columns(frame: pl.DataFrame, signals: Sequence[str]) -> dict[str, FloatArray]:
    """The raw signals among ``signals`` that ``frame`` has, as float arrays (NaN if missing)."""
    return {
        name: frame[name].cast(pl.Float64).fill_nan(None).to_numpy()
        for name in signals
        if name in frame.columns
    }


def spec_signals(spec: EnsembleSpec) -> tuple[str, ...]:
    """The raw signals a fitted spec reads, so older specs with signals still score."""
    return tuple(name for name in spec.meta.inputs if name not in spec.meta.logit_inputs)


def _check_aligned(frame: pl.DataFrame, store: SequenceStore, split: str) -> None:
    stored = np.asarray(store.split(split).transaction_id).tolist()
    if frame["transaction_id"].to_list() != stored:
        msg = f"gold/sequences is out of date with gold/{split}.parquet; run make sequences"
        raise ValueError(msg)


# --- fitting --------------------------------------------------------------------------------


def fit_meta(columns: Mapping[str, FloatArray], y: np.ndarray, *, c: float) -> MetaModel:
    """Logistic regression on standardised inputs; missing signals count as the mean."""
    inputs = tuple(columns)
    logit_inputs = (LGBM_INPUT, SEQUENCE_INPUT)
    raw = design_matrix(columns, inputs, logit_inputs)
    mean, std = standardisation(raw)
    staging = MetaModel(inputs, logit_inputs, mean, std, (0.0,) * len(inputs), 0.0)
    x = staging.standardise(raw)
    if len(np.unique(y)) < 2:
        msg = "the first half of validation needs both classes to fit the meta-model"
        raise ValueError(msg)
    model = LogisticRegression(alpha=1.0 / c, max_iter=1000)  # alpha = 1/C (sklearn >= 1.10)
    model.fit(x, y)
    return MetaModel(
        inputs,
        logit_inputs,
        mean,
        std,
        tuple(float(v) for v in model.coef_[0]),
        float(model.intercept_[0]),
    )


def _subset(columns: Mapping[str, FloatArray], mask: np.ndarray) -> dict[str, FloatArray]:
    return {k: v[mask] for k, v in columns.items()}


def _guard_path(settings: Settings) -> Path:
    return settings.reports_dir / TEST_GUARD


def check_test_unused(settings: Settings, *, allow_reuse: bool) -> dict[str, Any] | None:
    """The earlier test evaluation, if any; raises unless reuse is explicitly allowed."""
    path = _guard_path(settings)
    if not path.exists():
        return None
    earlier: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    layout = DataLayout(settings.data_dir)
    signature = file_sha256(layout.gold_split("test"))
    records = [*earlier.get("previous", []), {k: v for k, v in earlier.items() if k != "previous"}]
    match = next(
        (
            item
            for item in reversed(records)
            if item["data_version"] == read_version(layout.version_file)
            and item.get("test_hash", signature) == signature
        ),
        None,
    )
    if match is None:
        return None
    earlier = match
    if not allow_reuse:
        msg = (
            f"the test split was already evaluated ({path}: run {earlier.get('run_id')!r} at "
            f"{earlier.get('evaluated_at')}). The final number is reported once; pass "
            "--allow-test-reuse only if you accept that the test split is no longer untouched."
        )
        raise RuntimeError(msg)
    return earlier


def run(
    settings: Settings, config: EnsembleConfig | None = None, *, use_mlflow: bool = True
) -> EnsembleOutcome:
    config = config or EnsembleConfig()
    layout = DataLayout(settings.data_dir)
    earlier = check_test_unused(settings, allow_reuse=config.allow_test_reuse)
    costs = CostMatrix(false_alarm_cost=settings.false_alarm_cost)
    lgbm, lgbm_source = load_lightgbm(settings, config.lgbm_version)
    store = SequenceStore.open(layout)

    frames: dict[str, pl.DataFrame] = {}
    columns: dict[str, dict[str, FloatArray]] = {}
    sources: dict[str, str] = {LGBM_INPUT: lgbm_source}
    for split in SPLITS:
        frame = load_split(layout, split)
        _check_aligned(frame, store, split)
        scores, source = sequence_scores(
            settings, store, config.sequence_model, split, config.device
        )
        sources[SEQUENCE_INPUT] = source
        frames[split] = frame
        columns[split] = split_columns(frame, lgbm, scores, config.signals)

    val = frames["val"]
    y_val = val["is_fraud"].to_numpy().astype(np.int64)
    halves = time_halves(val[TIME].to_numpy())
    meta = fit_meta(_subset(columns["val"], halves.first), y_val[halves.first], c=config.meta_c)

    late = _subset(columns["val"], halves.second)
    late_frame = val.filter(pl.Series(halves.second))
    y_late = y_val[halves.second]
    z_late = meta.decision(late)
    calibration = choose_calibrator(z_late, y_late, late_frame[TIME].to_numpy(), folds=config.folds)
    p_late = calibration.calibrator(z_late)
    amounts_late = late_frame["amount"].to_numpy()
    threshold = cost_threshold(y_late, p_late, amounts_late, costs, max_fpr=settings.max_block_fpr)
    capacity = operating_point(y_late, p_late, settings.target_fpr).threshold
    bands = decision_bands(threshold.threshold, capacity)
    data_version = read_version(layout.version_file)
    spec = EnsembleSpec(
        meta=meta,
        calibrator=calibration.calibrator,
        bands=bands,
        base_models=sources,
        costs=costs,
        data_version=data_version,
    )
    val_late = {
        "lightgbm": evaluate_scores(late_frame, late[LGBM_INPUT], settings),
        config.sequence_model: evaluate_scores(late_frame, late[SEQUENCE_INPUT], settings),
        "ensemble": evaluate_scores(late_frame, p_late, settings),
    }

    # --- the one test evaluation -------------------------------------------------------
    test = frames["test"]
    p_test = spec.probability(columns["test"])
    test_result = evaluate_scores(test, p_test, settings)
    y_test = test["is_fraud"].to_numpy().astype(np.int64)
    test_at_block = threshold_outcome(
        y_test, p_test, test["amount"].to_numpy(), bands.block_at, costs
    )

    teacher = write_teacher_scores(layout, frames, columns, spec)
    run_id, version = "", ""
    if use_mlflow:
        with build_metrics_sink(settings, run_name="ensemble") as sink:
            run_id = sink.run_id
            version = _log(
                sink,
                settings,
                config=config,
                spec=spec,
                calibration=calibration,
                threshold=threshold,
                val_late=val_late,
                test=test_result,
                test_at_block=test_at_block,
                halves_cut=halves.cut,
                reused=earlier is not None,
            )
    _write_guard(settings, run_id=run_id, data_version=data_version, result=test_result)
    append_comparison_row(
        settings.reports_dir,
        f"{REGISTERED_MODEL} (test)",
        test_result,
        data_version=data_version,
        run_id=run_id,
    )
    outcome = EnsembleOutcome(
        spec=spec,
        calibration=calibration,
        threshold=threshold,
        val_late=val_late,
        test=test_result,
        test_at_block=test_at_block,
        run_id=run_id,
        model_version=version,
        teacher_dir=teacher,
    )
    (settings.reports_dir / REPORT_FILE).write_text(
        render_report(outcome, settings), encoding="utf-8"
    )
    return outcome


def threshold_outcome(
    y: np.ndarray, p: FloatArray, amounts: np.ndarray, threshold: float, costs: CostMatrix
) -> ThresholdChoice:
    """Savings, recall and FPR of the fixed rule ``p >= threshold`` on another set."""
    flagged = p >= threshold
    caught = float(amounts[flagged & (y == 1)].sum()) * costs.recovered_share
    false_alarms = int((flagged & (y == 0)).sum())
    positives, negatives = int(y.sum()), int(y.size - y.sum())
    return ThresholdChoice(
        threshold=threshold,
        expected_savings=caught - costs.false_alarm_cost * false_alarms,
        recall=float((flagged & (y == 1)).sum() / positives) if positives else math.nan,
        fpr=false_alarms / negatives if negatives else math.nan,
        flagged=int(flagged.sum()),
    )


def write_teacher_scores(
    layout: DataLayout,
    frames: Mapping[str, pl.DataFrame],
    columns: Mapping[str, Mapping[str, FloatArray]],
    spec: EnsembleSpec,
) -> Path:
    """``teacher_<split>.parquet``: transaction id, both base scores, the calibrated ensemble.

    Train scores are in-sample for LightGBM and the sequence model, so they are softer
    targets than validation would give; FL-16 uses them as targets, never as evaluation.
    """
    out = ensemble_dir(layout)
    out.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        cols = columns[split]
        pl.DataFrame(
            {
                "transaction_id": frame["transaction_id"],
                LGBM_INPUT: cols[LGBM_INPUT],
                SEQUENCE_INPUT: cols[SEQUENCE_INPUT],
                "teacher_probability": spec.probability(cols),
            }
        ).write_parquet(out / f"teacher_{split}.parquet")
    (out / SPEC_FILE).write_text(spec.to_json(), encoding="utf-8")
    return out


def _write_guard(settings: Settings, *, run_id: str, data_version: str, result: EvalResult) -> None:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = _guard_path(settings)
    previous = []
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        previous = [*old.pop("previous", []), old]
    path.write_text(
        json.dumps(
            {
                "model": REGISTERED_MODEL,
                "test_hash": file_sha256(DataLayout(settings.data_dir).gold_split("test")),
                "previous": previous,
                "run_id": run_id,
                "data_version": data_version,
                "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "pr_auc": result.pr_auc,
                "recall_at_fpr": result.recall_at_fpr,
            },
            indent=2,
        )
        + "\n",  # the end-of-file-fixer hook wants a final newline in committed reports
        encoding="utf-8",
    )


def _log(
    sink: MlflowMetricsSink,
    settings: Settings,
    *,
    config: EnsembleConfig,
    spec: EnsembleSpec,
    calibration: CalibrationChoice,
    threshold: ThresholdChoice,
    val_late: Mapping[str, EvalResult],
    test: EvalResult,
    test_at_block: ThresholdChoice,
    halves_cut: int,
    reused: bool,
) -> str:
    layout = DataLayout(settings.data_dir)
    sink.set_tags(
        {
            **run_tags(layout.version_file),
            "stage": "ensemble",
            "model": REGISTERED_MODEL,
            "test_reuse": str(reused).lower(),
        }
    )
    sink.log_params(
        {
            "sequence_model": config.sequence_model,
            "lgbm_source": spec.base_models[LGBM_INPUT],
            "sequence_source": spec.base_models[SEQUENCE_INPUT],
            "meta_inputs": ",".join(spec.meta.inputs),
            "meta_c": config.meta_c,
            "calibration_folds": calibration.folds,
            "calibration_method": spec.calibrator.method,
            "val_cut_event_seconds": halves_cut,
            "false_alarm_cost": spec.costs.false_alarm_cost,
            "recovered_share": spec.costs.recovered_share,
            "target_fpr": settings.target_fpr,
            "max_block_fpr": settings.max_block_fpr,
            "seed": settings.seed,
        }
    )
    metrics: dict[str, float] = {
        f"calibration_cv_brier_{k}": v for k, v in calibration.cv_brier.items()
    }
    for name, result in val_late.items():
        metrics.update(result.metrics(prefix=f"val_late_{name}_"))
    metrics.update(test.metrics(prefix="test_"))
    metrics.update(
        {
            "block_threshold": spec.bands.block_at,
            "review_threshold": spec.bands.review_at,
            "val_late_block_savings": threshold.expected_savings,
            "val_late_block_recall": threshold.recall,
            "val_late_block_fpr": threshold.fpr,
            "test_block_savings": test_at_block.expected_savings,
            "test_block_recall": test_at_block.recall,
            "test_block_fpr": test_at_block.fpr,
        }
    )
    sink.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
    sink.log_text(calibration_json(val_late["ensemble"]), "calibration_val_late.json")
    sink.log_text(calibration_json(test), "calibration_test.json")
    sink.log_text(json.dumps(asdict(config), indent=2), "ensemble_config.json")
    return log_ensemble_spec(spec, sink.run_id)


def log_ensemble_spec(spec: EnsembleSpec, run_id: str) -> str:
    """Store the spec under ``ensemble/`` in the active run and register it; returns the version."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / SPEC_FILE
        path.write_text(spec.to_json(), encoding="utf-8")
        mlflow.log_artifact(str(path), SPEC_ARTIFACT)
    # The spec is a plain JSON file, not an MLflow "logged model", so register the run's
    # artifact directory as the version's source directly.
    client = MlflowClient()
    try:
        client.create_registered_model(REGISTERED_MODEL)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    source = mlflow.get_artifact_uri(SPEC_ARTIFACT)
    info = client.create_model_version(
        REGISTERED_MODEL,
        source,
        run_id=run_id,
        tags={"data_version": spec.data_version, "spec_file": SPEC_FILE},
    )
    return str(info.version)


# --- the report -------------------------------------------------------------------------------


def _num(value: float, spec: str = ".4f") -> str:
    return "n/a" if math.isnan(value) else format(value, spec)


def render_report(outcome: EnsembleOutcome, settings: Settings) -> str:
    spec = outcome.spec
    fpr = f"{settings.target_fpr:.0%}"
    rows = [
        f"| {name} | {_num(r.pr_auc)} | {_num(r.recall_at_fpr, '.1%')} | {_num(r.brier)} "
        f"| {_num(r.expected_savings, ',.0f')} |"
        for name, r in outcome.val_late.items()
    ]
    t, b = outcome.test, outcome.test_at_block
    coef = ", ".join(
        f"`{n}` {c:+.3f}" for n, c in zip(spec.meta.inputs, spec.meta.coef, strict=True)
    )
    briers = ", ".join(f"{k} {v:.5f}" for k, v in outcome.calibration.cv_brier.items())
    return "\n".join(
        [
            "# Final model on the test split",
            "",
            f"Written by `make ensemble` (FL-15), MLflow run `{outcome.run_id or 'not logged'}`, "
            f"data version `{spec.data_version[:12]}`. The test split is evaluated once; "
            f"`{TEST_GUARD}` records when.",
            "",
            "## Later half of validation (calibration and threshold rows)",
            "",
            f"| Model | PR-AUC | Recall at {fpr} FPR | Brier | Savings at {fpr} FPR |",
            "|---|---|---|---|---|",
            *rows,
            "",
            f"Meta-model weights (standardised inputs): {coef}; intercept "
            f"{spec.meta.intercept:+.3f}.",
            f"Calibration: **{spec.calibrator.method}**, chosen by time-blocked "
            f"{outcome.calibration.folds}-fold Brier score ({briers}).",
            f"Threshold: block at **{spec.bands.block_at:.4f}** (largest expected savings "
            f"with at most {settings.max_block_fpr:.0%} of legitimate transactions blocked, "
            f"{outcome.threshold.expected_savings:,.0f} on these rows; blocks "
            f"{outcome.threshold.fpr:.1%} of them); review from "
            f"**{spec.bands.review_at:.4f}** (the {fpr}-FPR threshold, or the block threshold "
            "if that is lower).",
            "",
            "## Test split (reported once)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Rows / frauds | {t.n:,} / {t.positives:,} |",
            f"| PR-AUC | {_num(t.pr_auc)} |",
            f"| Recall at {fpr} FPR | {_num(t.recall_at_fpr, '.1%')} |",
            f"| ROC-AUC | {_num(t.roc_auc)} |",
            f"| Brier | {_num(t.brier)} |",
            f"| At the block threshold: recall / FPR | {_num(b.recall, '.1%')} / "
            f"{_num(b.fpr, '.2%')} |",
            f"| At the block threshold: expected savings | {_num(b.expected_savings, ',.0f')} "
            f"of {t.fraud_amount:,.0f} fraud amount |",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-model", choices=MODEL_KINDS, default="gru")
    parser.add_argument("--lgbm-version", default="latest")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--meta-c", type=float, default=1.0)
    parser.add_argument(
        "--signals",
        nargs="*",
        choices=SIGNALS,
        default=[],
        help="raw signals the meta-model reads besides the two scores (none by default)",
    )
    parser.add_argument("--allow-test-reuse", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda for scoring")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    config = EnsembleConfig(
        sequence_model=args.sequence_model,
        lgbm_version=args.lgbm_version,
        folds=args.folds,
        meta_c=args.meta_c,
        allow_test_reuse=args.allow_test_reuse,
        device=args.device,
        signals=tuple(args.signals),
    )
    settings = Settings()
    outcome = run(settings, config, use_mlflow=not args.no_mlflow)
    print((settings.reports_dir / REPORT_FILE).read_text(encoding="utf-8"))  # CLI output
    if outcome.model_version:
        print(f"registered {REGISTERED_MODEL} version {outcome.model_version}")  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
