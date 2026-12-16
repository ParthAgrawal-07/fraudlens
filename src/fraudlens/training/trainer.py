"""One trainer for every sequence model (FL-13).

AdamW with linear warm-up then cosine decay (stepped per batch), gradient clipping, early
stopping on validation PR-AUC with the best weights kept, ``torch.autocast`` mixed precision
and a gradient scaler when CUDA is present, and fixed seeds. The trainer knows nothing about
MLflow; ``training.train_sequence`` records the run.
"""

from __future__ import annotations

import copy
import math
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from fraudlens.core.evaluation import FloatArray, average_precision
from fraudlens.training.losses import LossFn
from fraudlens.training.sequences import Batch

MODEL_KEYS = ("numeric", "categorical", "time_gap", "pad_mask")


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int = 20
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    clip_norm: float = 1.0
    patience: int = 3
    device: str = "auto"
    amp: bool = True
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            msg = "epochs, batch_size and patience must be at least 1"
            raise ValueError(msg)
        if not 0.0 <= self.warmup_frac < 1.0:
            msg = f"warmup_frac must be in [0, 1), got {self.warmup_frac}"
            raise ValueError(msg)

    def params(self) -> dict[str, int | float | str | bool]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "warmup_frac": self.warmup_frac,
            "clip_norm": self.clip_norm,
            "patience": self.patience,
            "amp": self.amp,
        }


@dataclass(frozen=True)
class EpochLog:
    epoch: int
    train_loss: float
    val_pr_auc: float
    lr: float
    seconds: float


@dataclass
class TrainResult:
    best_epoch: int
    best_val_pr_auc: float
    history: list[EpochLog] = field(default_factory=list)
    stopped_early: bool = False
    device: str = "cpu"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and prefer deterministic kernels.

    CPU runs repeat exactly. GPU runs are seeded too but some CUDA kernels (the GRU among
    them) are not bit-exact, so GPU results can differ in the last digits.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """LR multiplier: linear from ~0 to 1 over ``warmup_steps``, then cosine down to 0."""

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return factor


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> Batch:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _logits(model: nn.Module, batch: Batch) -> torch.Tensor:
    out: torch.Tensor = model(*(batch[key] for key in MODEL_KEYS))
    return out


@torch.no_grad()
def predict(
    model: nn.Module, loader: Iterable[Mapping[str, torch.Tensor]], device: torch.device
) -> FloatArray:
    """Fraud probabilities for every row of ``loader``, in order, as float64."""
    model.eval()
    use_amp = device.type == "cuda"
    scores: list[np.ndarray] = []
    for raw in loader:
        batch = to_device(raw, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = _logits(model, batch)
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    if not scores:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(scores).astype(np.float64)


class Trainer:
    """Fit ``model`` with ``loss`` on a training loader, keeping the best validation epoch.

    ``target_key`` is the batch entry the loss compares the logits with: ``label`` by
    default; FL-16's student learns from ``target``, the label and the teacher's probability.
    """

    def __init__(
        self, model: nn.Module, loss: LossFn, config: TrainerConfig, *, target_key: str = "label"
    ) -> None:
        self.config = config
        self.target_key = target_key
        self.device = resolve_device(config.device)
        self.model = model.to(self.device)
        self.loss = loss
        self.use_amp = config.amp and self.device.type == "cuda"

    def fit(
        self,
        train_loader: DataLoader[Batch],
        val_loader: DataLoader[Batch],
        val_labels: np.ndarray,
    ) -> TrainResult:
        """Train for up to ``epochs``; stop after ``patience`` epochs without a better
        validation PR-AUC and load the best weights back into the model."""
        if not np.asarray(val_labels).any():
            msg = "the validation split has no fraud row, so PR-AUC is undefined"
            raise ValueError(msg)
        config = self.config
        optimiser = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        total = config.epochs * max(1, len(train_loader))
        scheduler = LambdaLR(optimiser, warmup_cosine(total, int(config.warmup_frac * total)))
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        result = TrainResult(best_epoch=0, best_val_pr_auc=-1.0, device=str(self.device))
        best_state = copy.deepcopy(self.model.state_dict())
        stale = 0
        for epoch in range(1, config.epochs + 1):
            started = time.perf_counter()
            train_loss = self._train_epoch(train_loader, optimiser, scheduler, scaler)
            scores = predict(self.model, val_loader, self.device)
            val_pr_auc = average_precision(val_labels, scores)
            result.history.append(
                EpochLog(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_pr_auc=val_pr_auc,
                    lr=float(scheduler.get_last_lr()[0]),
                    seconds=time.perf_counter() - started,
                )
            )
            if val_pr_auc > result.best_val_pr_auc:
                result.best_val_pr_auc, result.best_epoch, stale = val_pr_auc, epoch, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                stale += 1
                if stale >= config.patience:
                    result.stopped_early = True
                    break
        self.model.load_state_dict(best_state)
        return result

    def _train_epoch(
        self,
        loader: DataLoader[Batch],
        optimiser: torch.optim.Optimizer,
        scheduler: LambdaLR,
        scaler: torch.amp.GradScaler,
    ) -> float:
        self.model.train()
        total, rows = 0.0, 0
        for raw in loader:
            batch = to_device(raw, self.device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = _logits(self.model, batch)
            loss = self.loss(logits.float(), batch[self.target_key])
            scaled: torch.Tensor = scaler.scale(loss)
            scaled.backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_norm)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            size = int(batch[self.target_key].shape[0])
            total += float(loss.detach()) * size
            rows += size
        return total / max(rows, 1)
