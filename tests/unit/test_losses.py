"""FL-13: focal loss and weighted BCE against values worked out by hand."""

from __future__ import annotations

import math

import pytest
import torch
from torch.nn import functional

from fraudlens.training.losses import (
    LossConfig,
    default_pos_weight,
    focal_loss,
    make_loss,
    weighted_bce,
)


def test_focal_loss_matches_the_formula_at_logit_zero() -> None:
    # p = 0.5, y = 1: alpha * (1 - p)^gamma * -log p = 0.25 * 0.25 * ln 2
    loss = focal_loss(torch.tensor([0.0]), torch.tensor([1.0]), gamma=2.0, alpha=0.25)
    assert loss.item() == pytest.approx(0.25 * 0.25 * math.log(2))


def test_focal_loss_negative_uses_one_minus_alpha() -> None:
    # p = sigmoid(1), y = 0: (1 - alpha) * p^gamma * -log(1 - p)
    p = 1 / (1 + math.exp(-1))
    expected = 0.75 * p**2 * -math.log(1 - p)
    loss = focal_loss(torch.tensor([1.0]), torch.tensor([0.0]), gamma=2.0, alpha=0.25)
    assert loss.item() == pytest.approx(expected, rel=1e-6)


def test_focal_loss_with_gamma_zero_and_alpha_half_is_half_bce() -> None:
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(64, generator=gen) * 3
    targets = (torch.rand(64, generator=gen) < 0.3).float()
    bce = functional.binary_cross_entropy_with_logits(logits, targets)
    focal = focal_loss(logits, targets, gamma=0.0, alpha=0.5)
    assert focal.item() == pytest.approx(0.5 * bce.item(), rel=1e-6)


def test_focal_loss_down_weights_easy_examples() -> None:
    easy, hard = torch.tensor([6.0]), torch.tensor([-1.0])
    target = torch.tensor([1.0])
    ratio_focal = focal_loss(easy, target).item() / focal_loss(hard, target).item()
    ratio_bce = (
        functional.binary_cross_entropy_with_logits(easy, target).item()
        / functional.binary_cross_entropy_with_logits(hard, target).item()
    )
    assert ratio_focal < ratio_bce / 100


def test_focal_loss_is_stable_for_large_logits_and_half_precision() -> None:
    logits = torch.tensor([80.0, -80.0, 80.0, -80.0], dtype=torch.float16)
    targets = torch.tensor([1.0, 0.0, 0.0, 1.0])
    loss = focal_loss(logits, targets)
    assert torch.isfinite(loss)
    assert loss.dtype == torch.float32


def test_focal_loss_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="gamma"):
        focal_loss(torch.zeros(2), torch.zeros(2), gamma=-1.0)
    with pytest.raises(ValueError, match="alpha"):
        focal_loss(torch.zeros(2), torch.zeros(2), alpha=1.5)
    with pytest.raises(ValueError, match="shape"):
        focal_loss(torch.zeros(2), torch.zeros(3))


def test_weighted_bce_scales_only_the_positive_term() -> None:
    logits = torch.tensor([0.3, -1.2])
    targets = torch.tensor([1.0, 0.0])
    p = torch.sigmoid(logits)
    expected = (-(4.0 * math.log(p[0].item())) - math.log(1 - p[1].item())) / 2
    assert weighted_bce(logits, targets, 4.0).item() == pytest.approx(expected, rel=1e-6)
    plain = functional.binary_cross_entropy_with_logits(logits, targets)
    assert weighted_bce(logits, targets, 1.0).item() == pytest.approx(plain.item())


def test_default_pos_weight_is_the_square_root_of_the_class_ratio() -> None:
    assert default_pos_weight(positives=10, negatives=360) == pytest.approx(6.0)
    with pytest.raises(ValueError, match="fraud"):
        default_pos_weight(positives=0, negatives=10)


def test_make_loss_returns_the_weight_it_uses() -> None:
    fn, weight = make_loss(LossConfig(), positives=1, negatives=99)
    assert weight is None
    assert fn(torch.zeros(1), torch.ones(1)).item() == pytest.approx(0.0625 * math.log(2))
    _, weight = make_loss(LossConfig(kind="weighted_bce"), positives=1, negatives=99)
    assert weight == pytest.approx(math.sqrt(99))
    _, weight = make_loss(
        LossConfig(kind="weighted_bce", pos_weight=3.0), positives=1, negatives=99
    )
    assert weight == 3.0
    assert LossConfig(kind="weighted_bce", pos_weight=3.0).params() == {
        "loss": "weighted_bce",
        "pos_weight": 3.0,
    }


def test_make_loss_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown loss"):
        make_loss(LossConfig(kind="hinge"), positives=1, negatives=1)  # type: ignore[arg-type]
