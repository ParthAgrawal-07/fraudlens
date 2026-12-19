"""``make train-transformer`` and ``make train-gru``: sequence models on the FL-11 store (FL-13).

For each seed: seed everything, build the model, train on the train split with early
stopping on validation PR-AUC, score validation once more with the best weights, evaluate
through the FL-5 harness, save a checkpoint under ``checkpoints/`` and record the run
(MLflow parameters, metrics, per-epoch history and the checkpoint; one ``(val)`` row in
``reports/model_comparison.md``). Run ``make sequences`` first.

Usage: ``python -m fraudlens.training.train_sequence --model transformer --seeds 42 43 44
[--epochs 20] [--batch-size 512] [--lr 1e-3] [--loss focal|weighted_bce] [--device auto]
[--set d_model=64 --set n_layers=2 ...] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fraudlens.adapters.mlflow_sink import MlflowMetricsSink
from fraudlens.config import Settings
from fraudlens.core.evaluation import EvalResult
from fraudlens.core.layout import DataLayout
from fraudlens.core.model_inputs import ModelInputs
from fraudlens.models import MODEL_KINDS, MODEL_NAMES, ModelKind, build_model
from fraudlens.models.factory import model_config
from fraudlens.training.checkpoints import save_checkpoint
from fraudlens.training.losses import LossConfig, make_loss
from fraudlens.training.model_run import evaluate_scores, load_split, record_run
from fraudlens.training.sequences import SequenceDataset, SequenceStore, make_loader
from fraudlens.training.trainer import (
    Trainer,
    TrainerConfig,
    TrainResult,
    predict,
    resolve_device,
    seed_everything,
)

EVAL_BATCH = 2048


@dataclass(frozen=True)
class SequenceRun:
    kind: ModelKind
    seed: int
    result: EvalResult
    train: TrainResult
    checkpoint: Path
    run_id: str
    row: str


def run_name(kind: ModelKind, seed: int) -> str:
    """``temporal-transformer-seed42``: the comparison row and MLflow run name."""
    return f"{MODEL_NAMES[kind]}-seed{seed}"


def checkpoint_path(settings: Settings, kind: ModelKind, seed: int) -> Path:
    return settings.checkpoint_dir / f"{run_name(kind, seed)}.pt"


def train_one(
    settings: Settings,
    *,
    kind: ModelKind,
    seed: int,
    model_params: Mapping[str, int | float] | None = None,
    trainer_config: TrainerConfig | None = None,
    loss_config: LossConfig | None = None,
    use_mlflow: bool = True,
) -> SequenceRun:
    trainer_config = trainer_config or TrainerConfig()
    loss_config = loss_config or LossConfig()
    params = dict(model_params or {})
    config_params = model_config(kind, params).params()  # validates and fills defaults
    layout = DataLayout(settings.data_dir)
    store = SequenceStore.open(layout)
    meta = store.metadata

    seed_everything(seed)
    train_set, val_set = SequenceDataset(store, "train"), SequenceDataset(store, "val")
    train_labels = np.asarray(train_set.arrays.labels)
    val_labels = np.asarray(val_set.arrays.labels)
    positives = int(train_labels.sum())
    loss, pos_weight = make_loss(
        loss_config, positives=positives, negatives=int(train_labels.size - positives)
    )
    model = build_model(kind, meta.numeric_width, meta.vocab_sizes, config_params)
    pin = resolve_device(trainer_config.device).type == "cuda"
    train_loader = make_loader(
        train_set,
        batch_size=trainer_config.batch_size,
        shuffle=True,
        seed=seed,
        num_workers=trainer_config.num_workers,
        pin_memory=pin,
    )
    val_loader = make_loader(
        val_set, batch_size=EVAL_BATCH, shuffle=False, seed=seed, pin_memory=pin
    )  # FL-27: pinned like the training batches, so the copy to the GPU overlaps
    trainer = Trainer(model, loss, trainer_config)
    started = time.perf_counter()
    train_result = trainer.fit(train_loader, val_loader, val_labels)
    seconds = time.perf_counter() - started
    scores = predict(trainer.model, val_loader, trainer.device)

    frame = load_split(layout, "val")
    if frame["transaction_id"].to_list() != np.asarray(val_set.arrays.transaction_id).tolist():
        msg = "gold/sequences is out of date with gold/val.parquet; run make sequences again"
        raise ValueError(msg)
    run_settings = settings.model_copy(update={"seed": seed})
    result = evaluate_scores(frame, scores, run_settings)

    n_params = sum(p.numel() for p in trainer.model.parameters())
    checkpoint = save_checkpoint(
        checkpoint_path(settings, kind, seed),
        trainer.model,
        kind=kind,
        params=config_params,
        numeric_width=meta.numeric_width,
        vocab_sizes=meta.vocab_sizes,
        max_len=meta.max_len,
        info={
            "seed": seed,
            **meta.checkpoint_inputs(),
            "best_epoch": train_result.best_epoch,
            "val_pr_auc": result.pr_auc,
        },
    )
    run_params: dict[str, str | int | float | bool] = {
        "model_type": kind,
        **config_params,
        **trainer_config.params(),
        **loss_config.params(),
        "max_len": meta.max_len,
        "device": train_result.device,
    }
    if pos_weight is not None:
        run_params["pos_weight"] = pos_weight

    def log_extras(sink: MlflowMetricsSink) -> None:
        sink.log_text(
            json.dumps([asdict(e) for e in train_result.history], indent=2), "history.json"
        )
        sink.log_artifact(checkpoint, "checkpoint")

    record = record_run(
        run_settings,
        model=run_name(kind, seed),
        params=run_params,
        result=result,
        inputs=ModelInputs(numeric=meta.numeric_columns, categorical=meta.categorical_columns),
        use_mlflow=use_mlflow,
        extra_metrics={
            "best_epoch": float(train_result.best_epoch),
            "epochs_run": float(len(train_result.history)),
            "train_seconds": seconds,
            "n_parameters": float(n_params),
        },
        on_run=log_extras,
    )
    return SequenceRun(
        kind=kind,
        seed=seed,
        result=result,
        train=train_result,
        checkpoint=checkpoint,
        run_id=record.run_id,
        row=record.row,
    )


def _parse_sets(items: Sequence[str]) -> dict[str, int | float]:
    params: dict[str, int | float] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            msg = f"--set expects key=value, got {item!r}"
            raise ValueError(msg)
        params[key.strip()] = float(value) if "." in value or "e" in value else int(value)
    return params


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_KINDS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=TrainerConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainerConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainerConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=TrainerConfig.weight_decay)
    parser.add_argument("--patience", type=int, default=TrainerConfig.patience)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--loss", choices=["focal", "weighted_bce"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="model setting"
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings()
    trainer_config = TrainerConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=args.device,
        amp=not args.no_amp,
        num_workers=args.num_workers,
    )
    loss_config = LossConfig(
        kind=args.loss, gamma=args.focal_gamma, alpha=args.focal_alpha, pos_weight=args.pos_weight
    )
    summaries = []
    for seed in args.seeds or [settings.seed]:
        run = train_one(
            settings,
            kind=args.model,
            seed=seed,
            model_params=_parse_sets(args.set),
            trainer_config=trainer_config,
            loss_config=loss_config,
            use_mlflow=not args.no_mlflow,
        )
        summaries.append(
            {
                "model": run_name(run.kind, run.seed),
                "val_pr_auc": run.result.pr_auc,
                "val_recall_at_1pct_fpr": run.result.recall_at_fpr,
                "best_epoch": run.train.best_epoch,
                "epochs_run": len(run.train.history),
                "device": run.train.device,
                "checkpoint": str(run.checkpoint),
                "run_id": run.run_id,
            }
        )
        print(json.dumps(summaries[-1], indent=2), flush=True)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
