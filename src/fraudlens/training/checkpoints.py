"""Save and load sequence-model checkpoints: weights plus what is needed to rebuild them.

A checkpoint is a ``torch.save`` dict of tensors and plain values only, so it loads with
``weights_only=True`` (no pickled code is executed).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from fraudlens.models import MODEL_KINDS, ModelKind, build_model

Info = Mapping[str, str | int | float | bool]


@dataclass(frozen=True)
class Checkpoint:
    model: nn.Module
    kind: ModelKind
    params: Mapping[str, int | float]
    max_len: int
    info: Info


def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    kind: ModelKind,
    params: Mapping[str, int | float],
    numeric_width: int,
    vocab_sizes: Sequence[int],
    max_len: int,
    info: Info,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "kind": kind,
            "params": dict(params),
            "numeric_width": numeric_width,
            "vocab_sizes": list(vocab_sizes),
            "max_len": max_len,
            "info": dict(info),
            "state_dict": state,
        },
        path,
    )
    return path


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> Checkpoint:
    raw = cast(dict[str, Any], torch.load(path, map_location=device, weights_only=True))
    kind = raw["kind"]
    if kind not in MODEL_KINDS:
        msg = f"{path} holds an unknown model kind {kind!r}"
        raise ValueError(msg)
    model = build_model(kind, int(raw["numeric_width"]), list(raw["vocab_sizes"]), raw["params"])
    model.load_state_dict(raw["state_dict"])
    model.to(device).eval()
    return Checkpoint(
        model=model,
        kind=kind,
        params=dict(raw["params"]),
        max_len=int(raw["max_len"]),
        info=dict(raw["info"]),
    )
