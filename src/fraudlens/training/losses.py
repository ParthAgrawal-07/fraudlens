"""Losses for imbalanced fraud labels (FL-13): weighted BCE and focal loss.

Both take raw logits ``(B,)`` and 0/1 targets ``(B,)`` and return the mean loss. They are
computed in float32 even under mixed precision. Why focal loss is the default: ADR-0009.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn import functional

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
LossKind = Literal["focal", "weighted_bce"]


def _check_shapes(logits: torch.Tensor, targets: torch.Tensor) -> None:
    if logits.shape != targets.shape:
        msg = f"logits and targets differ in shape: {tuple(logits.shape)} vs {tuple(targets.shape)}"
        raise ValueError(msg)


def weighted_bce(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """``mean(-(w * y * log p + (1 - y) * log(1 - p)))`` with ``w = pos_weight``."""
    _check_shapes(logits, targets)
    weight = torch.tensor(pos_weight, dtype=torch.float32, device=logits.device)
    return functional.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), pos_weight=weight
    )


def focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, gamma: float = 2.0, alpha: float = 0.25
) -> torch.Tensor:
    """Focal loss (Lin et al. 2017): ``mean(alpha_t * (1 - p_t)^gamma * BCE)``.

    ``p_t`` is the predicted probability of the true class and ``alpha_t`` is ``alpha`` for
    fraud and ``1 - alpha`` for legitimate rows. ``gamma = 0`` and ``alpha = 0.5`` give half
    the plain BCE.
    """
    if gamma < 0:
        msg = f"gamma must be non-negative, got {gamma}"
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    _check_shapes(logits, targets)
    x, y = logits.float(), targets.float()
    bce = functional.binary_cross_entropy_with_logits(x, y, reduction="none")
    p = torch.sigmoid(x)
    p_t = p * y + (1 - p) * (1 - y)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return (alpha_t * (1 - p_t).pow(gamma) * bce).mean()


@dataclass(frozen=True)
class LossConfig:
    """Which loss to train with. ``pos_weight=None`` means ``sqrt(negatives / positives)``
    of the training labels for weighted BCE."""

    kind: LossKind = "focal"
    gamma: float = 2.0
    alpha: float = 0.25
    pos_weight: float | None = None

    def params(self) -> dict[str, str | float]:
        out: dict[str, str | float] = {"loss": self.kind}
        if self.kind == "focal":
            out |= {"focal_gamma": self.gamma, "focal_alpha": self.alpha}
        elif self.pos_weight is not None:
            out["pos_weight"] = self.pos_weight
        return out


def default_pos_weight(positives: int, negatives: int) -> float:
    """``sqrt(negatives / positives)``: half-way, on a log scale, between no weighting and
    fully balanced classes."""
    if positives <= 0:
        msg = "the training labels have no positive (fraud) row"
        raise ValueError(msg)
    return math.sqrt(max(negatives, 1) / positives)


def make_loss(config: LossConfig, *, positives: int, negatives: int) -> tuple[LossFn, float | None]:
    """The loss function and, for weighted BCE, the positive weight it uses."""
    if config.kind == "focal":

        def focal(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return focal_loss(logits, targets, gamma=config.gamma, alpha=config.alpha)

        return focal, None
    kind: str = config.kind  # the kind can come from the command line, so check it at runtime
    if kind != "weighted_bce":
        msg = f"unknown loss {config.kind!r}"
        raise ValueError(msg)
    weight = (
        config.pos_weight
        if config.pos_weight is not None
        else default_pos_weight(positives, negatives)
    )

    def bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return weighted_bce(logits, targets, weight)

    return bce, weight
