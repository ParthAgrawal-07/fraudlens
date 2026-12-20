"""``make student``: distil the FL-15 ensemble into one small ONNX model (FL-16).

Run ``make ensemble`` first: it writes the teacher's calibrated probabilities for every
row to ``gold/ensemble/teacher_<split>.parquet``.

1. Train :class:`~fraudlens.models.student.StudentModel` on the train split with a blend
   of BCE on the hard labels and a soft loss on the teacher's probabilities (``alpha``,
   ``temperature`` and ``soft`` are settings). Early stopping uses the **earlier** half of
   validation.
2. Compare teacher and student on the **later** half of validation, the rows the ensemble
   neither fitted its meta-model on nor any model trained on. The test split is not
   touched: its one evaluation belongs to ``make ensemble``.
3. Export to ONNX (opset pinned, batch axis dynamic), check it with ``onnx.checker`` and
   compare ONNX Runtime with PyTorch on up to 1,000 rows (``--parity-tol``, 1e-4).
4. Time one transaction at a time on the CPU: the student in ONNX Runtime and PyTorch, and
   the teacher (LightGBM, every sequence checkpoint, the meta-model and the calibrator).
5. Log to MLflow, register ``fraudlens-student`` (``student.onnx`` and ``student.json``)
   and write ``reports/distillation.md``.

Usage: ``python -m fraudlens.training.distill [--epochs 10] [--alpha 0.5]
[--temperature 2] [--soft kl|mse] [--history 16] [--device auto] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import mlflow
import numpy as np
import onnx
import polars as pl
import torch
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from torch.nn import functional

from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.ensemble import EnsembleSpec, time_halves
from fraudlens.core.evaluation import EvalResult, FloatArray
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import file_sha256, read_version
from fraudlens.models.student import (
    STUDENT_INPUTS,
    ProbabilityHead,
    StudentConfig,
    StudentModel,
)
from fraudlens.training.checkpoints import load_checkpoint
from fraudlens.training.compare import Latency, checkpoint_paths, time_calls
from fraudlens.training.ensemble import (
    LGBM_INPUT,
    SEQUENCE_INPUT,
    SPEC_FILE,
    TIME,
    ensemble_dir,
    spec_signals,
    split_columns,
)
from fraudlens.training.losses import LossFn
from fraudlens.training.model_run import evaluate_scores, load_split
from fraudlens.training.policy import fit_policy
from fraudlens.training.provenance import run_tags
from fraudlens.training.reporting import append_comparison_row
from fraudlens.training.sequences import Batch, SequenceDataset, SequenceStore, make_loader
from fraudlens.training.trainer import (
    Trainer,
    TrainerConfig,
    TrainResult,
    predict,
    seed_everything,
)

REGISTERED_MODEL = "fraudlens-student"
ARTIFACT_DIR = "student"
ONNX_FILE = "student.onnx"
CARD_FILE = "student.json"
REPORT_FILE = "distillation.md"
OPSET = 18
EVAL_BATCH = 2048

SoftLoss = Literal["kl", "mse", "logit"]


@dataclass(frozen=True)
class DistillConfig:
    student: StudentConfig = field(default_factory=StudentConfig)
    alpha: float = 0.5  # weight of the hard-label BCE; 1 - alpha goes to the soft loss
    temperature: float = 2.0
    soft: SoftLoss = "kl"
    # FL-74: where the student loses recall. fraud_weight multiplies the hard loss of
    # fraud rows; top_weight multiplies the soft loss of the rows the teacher ranks in its
    # top top_share (the region that decides recall at 1% FPR). 1.0 and 1.0 are FL-16.
    fraud_weight: float = 1.0
    top_weight: float = 1.0
    top_share: float = 0.05
    epochs: int = 10
    batch_size: int = 512
    lr: float = 2e-3
    patience: int = 3
    seed: int = 42
    device: str = "auto"
    parity_rows: int = 1000
    parity_tol: float = 1e-4
    latency_samples: int = 200
    time_teacher: bool = True  # FL-74: the sweep skips timing the (unchanged) teacher

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0:
            msg = f"alpha must be in [0, 1], got {self.alpha}"
            raise ValueError(msg)
        if self.temperature <= 0:
            msg = f"temperature must be positive, got {self.temperature}"
            raise ValueError(msg)
        if self.soft not in ("kl", "mse", "logit"):
            msg = f"soft must be 'kl', 'mse' or 'logit', got {self.soft!r}"
            raise ValueError(msg)
        if self.fraud_weight <= 0 or self.top_weight <= 0:
            raise ValueError("fraud_weight and top_weight must be positive")
        if not 0 < self.top_share < 1:
            raise ValueError("top_share must be in (0, 1)")


@dataclass(frozen=True)
class DistillOutcome:
    config: DistillConfig
    train: TrainResult
    teacher: EvalResult  # later half of validation
    student: EvalResult  # later half of validation, PyTorch
    parity_max_abs: float
    parity_rows: int
    latency: Mapping[str, Latency]  # "teacher", "student (onnx)", "student (pytorch)"
    onnx_path: Path
    onnx_bytes: int
    parameters: int
    teacher_source: Mapping[str, str]
    run_id: str
    model_version: str


# --- the loss ---------------------------------------------------------------------------


def distillation_loss(
    alpha: float,
    temperature: float,
    soft: SoftLoss = "kl",
    *,
    fraud_weight: float = 1.0,
    top_weight: float = 1.0,
    top_threshold: float | None = None,
) -> LossFn:
    """``alpha * BCE(student, label) + (1 - alpha) * soft(student, teacher)``.

    ``target`` is ``(B, 2)``: the 0/1 label and the teacher's calibrated probability.

    * ``kl``: both sides are softened by ``temperature`` on the logit scale, and the soft
      term is the BCE between them times ``T**2`` (Hinton et al. 2015). For two classes
      this equals the KL divergence up to a constant that does not depend on the student.
    * ``mse``: the squared difference between the student's and the teacher's probability.
    * ``logit`` (FL-74): the squared difference between the student's logit and the
      teacher's, scaled by ``1 / T**2`` (Ba and Caruana 2014). Probabilities near 0 all
      look alike to ``mse``; logits keep the teacher's ranking among them.

    FL-74 row weights: fraud rows weigh ``fraud_weight`` in the hard term, and rows whose
    teacher probability is at least ``top_threshold`` weigh ``top_weight`` in the soft term.
    Each term is divided by its mean weight, so the weights move emphasis, not scale.
    """

    def loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim != 2 or target.shape[1] != 2 or target.shape[0] != logits.shape[0]:
            msg = f"target must be (B, 2) for logits (B,), got {tuple(target.shape)}"
            raise ValueError(msg)
        label, teacher = target[:, 0], target[:, 1]
        hard_w = torch.where(label > 0.5, fraud_weight, 1.0).to(logits.dtype)
        hard_rows = functional.binary_cross_entropy_with_logits(logits, label, reduction="none")
        hard = (hard_rows * hard_w).sum() / hard_w.sum()
        p = teacher.clamp(1e-6, 1 - 1e-6)
        if soft == "kl":
            soft_target = torch.sigmoid(torch.logit(p) / temperature)
            soft_rows = functional.binary_cross_entropy_with_logits(
                logits / temperature, soft_target, reduction="none"
            ) * (temperature**2)
        elif soft == "logit":
            soft_rows = (logits - torch.logit(p)) ** 2 / (temperature**2)
        else:
            soft_rows = (torch.sigmoid(logits) - teacher) ** 2
        if top_threshold is None:
            soft_term = soft_rows.mean()
        else:
            soft_w = torch.where(teacher >= top_threshold, top_weight, 1.0).to(logits.dtype)
            soft_term = (soft_rows * soft_w).sum() / soft_w.sum()
        return alpha * hard + (1 - alpha) * soft_term

    return loss


# --- data -------------------------------------------------------------------------------


class TeacherDataset(SequenceDataset):
    """FL-11 sequences cut to the student's window, with the teacher's probability.

    Each batch adds ``teacher`` ``(B,)`` and ``target`` ``(B, 2)`` (label, teacher).
    """

    def __init__(self, store: SequenceStore, split: str, teacher: FloatArray, history: int) -> None:
        super().__init__(store, split)
        if len(teacher) != len(self):
            msg = f"{split}: {len(teacher)} teacher scores for {len(self)} sequences"
            raise ValueError(msg)
        self.teacher = np.asarray(teacher, dtype=np.float32)
        self.history = history

    def __getitems__(self, indices: Sequence[int]) -> Batch:
        batch = self.gather(indices, self.history)
        teacher = torch.from_numpy(self.teacher[np.asarray(indices, dtype=np.int64)])
        batch["teacher"] = teacher
        batch["target"] = torch.stack([batch["label"], teacher], dim=1)
        return batch


class _Subset(TeacherDataset):
    """Some rows of a :class:`TeacherDataset`, in their order."""

    def __init__(self, base: TeacherDataset, rows: np.ndarray) -> None:
        self.__dict__.update(base.__dict__)
        self.rows = np.asarray(rows, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.rows.size)

    def __getitems__(self, indices: Sequence[int]) -> Batch:
        return super().__getitems__(self.rows[np.asarray(indices, dtype=np.int64)].tolist())


def teacher_scores(layout: DataLayout, split: str, transaction_ids: Sequence[object]) -> FloatArray:
    path = ensemble_dir(layout) / f"teacher_{split}.parquet"
    if not path.exists():
        msg = f"no teacher scores at {path}; run make ensemble first"
        raise FileNotFoundError(msg)
    frame = pl.read_parquet(path)
    if frame["transaction_id"].to_list() != list(transaction_ids):
        msg = f"{path} is out of date with gold/{split}.parquet; run make ensemble again"
        raise ValueError(msg)
    return frame["teacher_probability"].to_numpy().astype(np.float64)


def load_spec(layout: DataLayout) -> EnsembleSpec:
    path = ensemble_dir(layout) / SPEC_FILE
    if not path.exists():
        msg = f"no ensemble spec at {path}; run make ensemble first"
        raise FileNotFoundError(msg)
    return EnsembleSpec.from_json(path.read_text(encoding="utf-8"))


# --- ONNX ---------------------------------------------------------------------------------


def export_onnx(model: StudentModel, example: Batch, path: Path, *, opset: int = OPSET) -> Path:
    """Export ``model`` with a probability output and a dynamic batch axis, then check it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ProbabilityHead(model).cpu().eval()
    args = tuple(example[key].cpu() for key in STUDENT_INPUTS)
    batch = torch.export.Dim("batch")
    torch.onnx.export(
        head,
        args,
        str(path),
        input_names=list(STUDENT_INPUTS),
        output_names=["probability"],
        dynamic_shapes={key: {0: batch} for key in STUDENT_INPUTS},
        opset_version=opset,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    return path


def to_numpy(batch: Batch) -> dict[str, np.ndarray]:
    return {key: batch[key].cpu().numpy() for key in STUDENT_INPUTS}


def parity(
    model: StudentModel, runtime: OnnxModel, dataset: SequenceDataset, rows: int
) -> tuple[float, int]:
    """Largest absolute difference between PyTorch and ONNX Runtime probabilities."""
    n = min(rows, len(dataset))
    loader = make_loader(dataset, batch_size=256, shuffle=False, seed=0)
    worst, seen = 0.0, 0
    head = ProbabilityHead(model).cpu().eval()
    with torch.no_grad():
        for batch in loader:
            take = min(n - seen, int(batch["label"].shape[0]))
            if take <= 0:
                break
            cut = {key: batch[key][:take] for key in STUDENT_INPUTS}
            reference = head(*(cut[key] for key in STUDENT_INPUTS)).numpy()
            runtime_scores = runtime.predict_tensors(to_numpy(cut))
            worst = max(worst, float(np.abs(runtime_scores - reference).max()))
            seen += take
    return worst, seen


# --- latency ------------------------------------------------------------------------------


def sample_indices(size: int, samples: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(size, size=min(samples, size), replace=False).tolist())


def student_latency(
    call_model: Callable[[Batch], object], dataset: SequenceDataset, indices: Sequence[int]
) -> Latency:
    """Batch of one: gather the stored history, cut it to the window and score it."""
    return time_calls(lambda i: call_model(dataset.__getitems__([i])), indices)


def teacher_latency(
    settings: Settings,
    spec: EnsembleSpec,
    frame: pl.DataFrame,
    dataset: SequenceDataset,
    indices: Sequence[int],
) -> Latency:
    """Batch of one through the whole teacher: LightGBM, every sequence checkpoint averaged,
    the meta-model and the calibrator, as ``make ensemble`` scores a row."""
    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    lgbm_name, _, lgbm_version = spec.base_models[LGBM_INPUT].rpartition(" v")
    lgbm = registry.load(lgbm_name, lgbm_version)
    kind = spec.base_models[SEQUENCE_INPUT].split()[0]
    models = [
        load_checkpoint(path, "cpu").model
        for _, path in checkpoint_paths(settings.checkpoint_dir, kind)  # type: ignore[arg-type]
    ]
    if not models:
        msg = f"no {kind} checkpoints in {settings.checkpoint_dir} to time the teacher"
        raise FileNotFoundError(msg)
    keys = ("numeric", "categorical", "time_gap", "pad_mask")
    rows = {i: frame.slice(i, 1) for i in indices}

    @torch.no_grad()
    def call(index: int) -> object:
        batch = dataset.__getitems__([index])
        sequence = np.mean(
            [torch.sigmoid(m(*(batch[k] for k in keys))).numpy() for m in models], axis=0
        )
        return spec.probability(split_columns(rows[index], lgbm, sequence, spec_signals(spec)))

    return time_calls(call, indices)


# --- the run --------------------------------------------------------------------------------


def run(  # noqa: PLR0915 - one recipe, read top to bottom
    settings: Settings,
    config: DistillConfig | None = None,
    *,
    use_mlflow: bool = True,
    onnx_dir: Path | None = None,
) -> DistillOutcome:
    """Distil, export and report. ``onnx_dir`` (default: the checkpoint folder) is where
    ``student.onnx`` goes; the FL-74 sweep gives each variant its own."""
    config = config or DistillConfig()
    layout = DataLayout(settings.data_dir)
    store = SequenceStore.open(layout)
    spec = load_spec(layout)
    if spec.data_version != store.metadata.data_version:
        raise ValueError("stale teacher data version; rebuild ensemble")
    history = min(config.student.history, store.metadata.max_len)

    frames = {split: load_split(layout, split) for split in ("train", "val")}
    datasets: dict[str, TeacherDataset] = {}
    for split, frame in frames.items():
        stored = np.asarray(store.split(split).transaction_id).tolist()
        if frame["transaction_id"].to_list() != stored:
            msg = f"gold/sequences is out of date with gold/{split}.parquet; run make sequences"
            raise ValueError(msg)
        teacher = teacher_scores(layout, split, stored)
        datasets[split] = TeacherDataset(store, split, teacher, history)

    val = frames["val"]
    halves = time_halves(val[TIME].to_numpy())
    early_rows, late_rows = np.flatnonzero(halves.first), np.flatnonzero(halves.second)
    val_early, val_late = _Subset(datasets["val"], early_rows), _Subset(datasets["val"], late_rows)
    late_frame = val.filter(pl.Series(halves.second))
    y_early = val["is_fraud"].to_numpy()[halves.first]

    # --- train -------------------------------------------------------------------------
    seed_everything(config.seed)
    meta = store.metadata
    student_config = StudentConfig(**{**config.student.params(), "history": history})  # type: ignore[arg-type]
    model = StudentModel(meta.numeric_width, meta.vocab_sizes, student_config)
    trainer_config = TrainerConfig(
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        patience=config.patience,
        device=config.device,
    )
    top_threshold = (
        float(np.quantile(datasets["train"].teacher, 1 - config.top_share))
        if config.top_weight != 1.0
        else None
    )
    trainer = Trainer(
        model,
        distillation_loss(
            config.alpha,
            config.temperature,
            config.soft,
            fraud_weight=config.fraud_weight,
            top_weight=config.top_weight,
            top_threshold=top_threshold,
        ),
        trainer_config,
        target_key="target",
    )
    train_loader = make_loader(
        datasets["train"], batch_size=config.batch_size, shuffle=True, seed=config.seed
    )
    early_loader = make_loader(val_early, batch_size=EVAL_BATCH, shuffle=False, seed=0)
    train_result = trainer.fit(train_loader, early_loader, y_early)
    model.cpu().eval()  # the trainer trained it in place and restored the best epoch

    # --- teacher vs student on the later half of validation ------------------------------
    late_loader = make_loader(val_late, batch_size=EVAL_BATCH, shuffle=False, seed=0)
    student_scores = predict(model, late_loader, torch.device("cpu"))
    teacher_late = datasets["val"].teacher[late_rows].astype(np.float64)
    teacher_result = evaluate_scores(late_frame, teacher_late, settings)
    student_result = evaluate_scores(late_frame, student_scores, settings)

    # --- ONNX: export, check, parity -----------------------------------------------------
    onnx_path = (onnx_dir or settings.checkpoint_dir) / ONNX_FILE
    example = datasets["train"].__getitems__(list(range(min(4, len(datasets["train"])))))
    export_onnx(model, example, onnx_path)
    runtime = OnnxModel(onnx_path)
    parity_set = datasets["train"]  # the largest split, so 1,000 rows exist on the fixture
    worst, checked = parity(model, runtime, parity_set, config.parity_rows)
    if worst > config.parity_tol:
        msg = (
            f"ONNX and PyTorch differ by {worst:.2e} (> {config.parity_tol:.0e}) on {checked} rows"
        )
        raise AssertionError(msg)

    # --- latency ----------------------------------------------------------------------------
    indices = sample_indices(len(val_late), config.latency_samples, config.seed)
    head = ProbabilityHead(model).eval()
    with torch.no_grad():
        latency = {
            "student (onnx)": student_latency(
                lambda b: runtime.predict_tensors(to_numpy(b)), val_late, indices
            ),
            "student (pytorch)": student_latency(
                lambda b: head(*(b[k] for k in STUDENT_INPUTS)), val_late, indices
            ),
        }
    full_rows = [int(late_rows[i]) for i in indices]
    full_val = SequenceDataset(store, "val")
    latency["teacher"] = (
        teacher_latency(settings, spec, val, full_val, full_rows)
        if config.time_teacher
        else Latency("teacher", 0, math.nan, math.nan)
    )

    data_version = read_version(layout.version_file)
    onnx_late = np.concatenate([runtime.predict_tensors(to_numpy(batch)) for batch in late_loader])
    policy = fit_policy(
        onnx_late, late_frame["is_fraud"].to_numpy(), late_frame["amount"].to_numpy(), settings
    )
    card = {
        "policy": policy.to_dict(),
        "onnx_sha256": file_sha256(onnx_path),
        "encoder_hash": meta.encoder_hash,
        "feature_config": meta.feature_config,
        "split_hashes": meta.split_hashes,
        "inputs": list(STUDENT_INPUTS),
        "history": history,
        "sequence_slots": history + 1,
        "numeric_columns": list(meta.numeric_columns),
        "categorical_columns": list(meta.categorical_columns),
        "numeric_width": meta.numeric_width,
        "vocab_sizes": list(meta.vocab_sizes),
        "max_len": meta.max_len,
        "opset": OPSET,
        "params": student_config.params(),
        "teacher": dict(spec.base_models),
        "data_version": data_version,
    }
    run_id, version = "", ""
    if use_mlflow:
        with build_metrics_sink(settings, run_name="distill-student") as sink:
            run_id = sink.run_id
            version = _log(
                sink,
                settings,
                config=config,
                card=card,
                train=train_result,
                teacher=teacher_result,
                student=student_result,
                parity_max_abs=worst,
                latency=latency,
                onnx_path=onnx_path,
            )
    append_comparison_row(
        settings.reports_dir,
        f"{REGISTERED_MODEL} (val late half)",
        student_result,
        data_version=data_version,
        run_id=run_id,
    )
    outcome = DistillOutcome(
        config=config,
        train=train_result,
        teacher=teacher_result,
        student=student_result,
        parity_max_abs=worst,
        parity_rows=checked,
        latency=latency,
        onnx_path=onnx_path,
        onnx_bytes=onnx_path.stat().st_size,
        parameters=sum(p.numel() for p in model.parameters()),
        teacher_source=dict(spec.base_models),
        run_id=run_id,
        model_version=version,
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / REPORT_FILE).write_text(render_report(outcome), encoding="utf-8")
    return outcome


# --- MLflow ----------------------------------------------------------------------------------


def _log(
    sink: MlflowMetricsSink,
    settings: Settings,
    *,
    config: DistillConfig,
    card: Mapping[str, object],
    train: TrainResult,
    teacher: EvalResult,
    student: EvalResult,
    parity_max_abs: float,
    latency: Mapping[str, Latency],
    onnx_path: Path,
) -> str:
    layout = DataLayout(settings.data_dir)
    sink.set_tags({**run_tags(layout.version_file), "stage": "distill", "model": REGISTERED_MODEL})
    sink.log_params(
        {
            **{f"student_{k}": v for k, v in config.student.params().items()},
            "history_used": int(card["history"]),  # type: ignore[call-overload]
            "alpha": config.alpha,
            "temperature": config.temperature,
            "soft_loss": config.soft,
            "fraud_weight": config.fraud_weight,
            "top_weight": config.top_weight,
            "top_share": config.top_share,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "lr": config.lr,
            "seed": config.seed,
            "opset": OPSET,
            "teacher_lgbm": str(card["teacher"][LGBM_INPUT]),  # type: ignore[index]
            "teacher_sequence": str(card["teacher"][SEQUENCE_INPUT]),  # type: ignore[index]
        }
    )
    metrics: dict[str, float] = {
        "best_epoch": float(train.best_epoch),
        "best_val_early_pr_auc": train.best_val_pr_auc,
        "parity_max_abs": parity_max_abs,
        **teacher.metrics(prefix="val_late_teacher_"),
        **student.metrics(prefix="val_late_student_"),
    }
    for name, value in latency.items():
        key = name.replace(" (", "_").replace(")", "")
        metrics[f"latency_{key}_p50_ms"] = value.p50_ms
        metrics[f"latency_{key}_p99_ms"] = value.p99_ms
    sink.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
    sink.log_text(json.dumps([asdict(e) for e in train.history], indent=2), "history.json")
    return log_student(card, onnx_path, sink.run_id)


def log_student(card: Mapping[str, object], onnx_path: Path, run_id: str) -> str:
    """Store ``student.onnx`` and ``student.json`` under ``student/`` and register them."""
    with tempfile.TemporaryDirectory() as tmp:
        card_path = Path(tmp) / CARD_FILE
        card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(onnx_path), ARTIFACT_DIR)
        mlflow.log_artifact(str(card_path), ARTIFACT_DIR)
    client = MlflowClient()
    try:
        client.create_registered_model(REGISTERED_MODEL)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    info = client.create_model_version(
        REGISTERED_MODEL,
        mlflow.get_artifact_uri(ARTIFACT_DIR),
        run_id=run_id,
        tags={"data_version": str(card["data_version"]), "format": "onnx"},
    )
    return str(info.version)


# --- the report --------------------------------------------------------------------------------


def _num(value: float, spec: str = ".4f") -> str:
    return "n/a" if math.isnan(value) else format(value, spec)


def render_report(outcome: DistillOutcome) -> str:
    t, s = outcome.teacher, outcome.student
    lat = outcome.latency
    teacher_p50 = lat["teacher"].p50_ms
    onnx_p50 = lat["student (onnx)"].p50_ms
    speedup = teacher_p50 / onnx_p50 if onnx_p50 > 0 else math.nan
    lines = [
        "# Distilled student vs the ensemble teacher",
        "",
        f"Written by `make student` (FL-16), MLflow run `{outcome.run_id or 'not logged'}`. "
        "Scores are on the later half of validation, which neither model trained on and the "
        "ensemble did not fit its meta-model on. The test split is not used here.",
        "",
        "| Model | PR-AUC | Recall at 1% FPR | Brier | p50 latency (ms) | p99 latency (ms) |",
        "|---|---|---|---|---|---|",
        f"| Teacher (ensemble) | {_num(t.pr_auc)} | {_num(t.recall_at_fpr, '.1%')} | "
        f"{_num(t.brier)} | {_num(teacher_p50, '.2f')} | {_num(lat['teacher'].p99_ms, '.2f')} |",
        f"| Student, ONNX Runtime | {_num(s.pr_auc)} | {_num(s.recall_at_fpr, '.1%')} | "
        f"{_num(s.brier)} | {_num(onnx_p50, '.2f')} | "
        f"{_num(lat['student (onnx)'].p99_ms, '.2f')} |",
        f"| Student, PyTorch | same scores | | | {_num(lat['student (pytorch)'].p50_ms, '.2f')} | "
        f"{_num(lat['student (pytorch)'].p99_ms, '.2f')} |",
        "",
        f"PR-AUC change: **{_num(s.pr_auc - t.pr_auc, '+.4f')}**; the student is "
        f"**{_num(speedup, '.1f')}x** faster at the median, one transaction at a time on a CPU "
        f"({lat['teacher'].samples} transactions timed).",
        "",
        f"- Student: {outcome.parameters:,} parameters, {outcome.onnx_bytes / 1024:.0f} KiB "
        f"ONNX (opset {OPSET}), last {outcome.config.student.history} transactions at most.",
        f"- Teacher: {outcome.teacher_source[LGBM_INPUT]} and "
        f"{outcome.teacher_source[SEQUENCE_INPUT]}.",
        f"- Distillation: alpha {outcome.config.alpha} on the hard labels, "
        f"{outcome.config.soft} soft loss at temperature {outcome.config.temperature}; "
        f"best epoch {outcome.train.best_epoch}.",
        f"- ONNX parity: largest difference {outcome.parity_max_abs:.1e} on "
        f"{outcome.parity_rows} rows (tolerance {outcome.config.parity_tol:.0e}).",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = DistillConfig()
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--soft", choices=("kl", "mse", "logit"), default=defaults.soft)
    parser.add_argument("--fraud-weight", type=float, default=defaults.fraud_weight)
    parser.add_argument("--top-weight", type=float, default=defaults.top_weight)
    parser.add_argument("--top-share", type=float, default=defaults.top_share)
    parser.add_argument("--history", type=int, default=defaults.student.history)
    parser.add_argument("--d-model", type=int, default=defaults.student.d_model)
    parser.add_argument("--hidden", type=int, default=defaults.student.hidden)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--latency-samples", type=int, default=defaults.latency_samples)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    config = DistillConfig(
        student=StudentConfig(history=args.history, d_model=args.d_model, hidden=args.hidden),
        alpha=args.alpha,
        temperature=args.temperature,
        soft=args.soft,
        fraud_weight=args.fraud_weight,
        top_weight=args.top_weight,
        top_share=args.top_share,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        latency_samples=args.latency_samples,
    )
    settings = Settings()
    outcome = run(settings, config, use_mlflow=not args.no_mlflow)
    print((settings.reports_dir / REPORT_FILE).read_text(encoding="utf-8"))  # CLI output
    if outcome.model_version:
        print(f"registered {REGISTERED_MODEL} version {outcome.model_version}")  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
