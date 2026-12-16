"""The distilled student (FL-16): a small GRU over recent history plus an MLP on the current
transaction, small enough to serve from ONNX Runtime on a CPU.

It reads the same four tensors as the sequence models, but only the last ``history`` slots
before the current transaction (``S = history + 1``; :func:`last_slots` cuts a batch down).
The current token already carries the point-in-time features of FL-7 (counts, amount
sums, z-score, fraud rates, new device or address), so the MLP sees "current features"
without a second input.

The recurrence is written as a loop over :class:`torch.nn.GRUCell`, which only updates the
state on real tokens (``pad_mask`` False). Unlike ``pack_padded_sequence`` this exports to
ONNX as plain operators, with the batch axis dynamic; ``S`` is fixed at export.

Shapes: ``B`` batch, ``S`` slots, ``W`` numeric width, ``C`` categorical columns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from fraudlens.models.embeddings import FeatureEmbedding, TimeGapEncoding

#: Batch entries the student reads, in order (the ONNX input names too).
STUDENT_INPUTS = ("numeric", "categorical", "time_gap", "pad_mask")


@dataclass(frozen=True)
class StudentConfig:
    history: int = 16
    d_model: int = 32
    hidden: int = 32
    mlp_hidden: int = 64
    time_hidden: int = 16
    dropout: float = 0.1

    def __post_init__(self) -> None:
        for name in ("history", "d_model", "hidden", "mlp_hidden", "time_hidden"):
            value = getattr(self, name)
            if value < 1:
                msg = f"{name} must be at least 1, got {value}"
                raise ValueError(msg)
        if not 0.0 <= self.dropout < 1.0:
            msg = f"dropout must be in [0, 1), got {self.dropout}"
            raise ValueError(msg)

    def params(self) -> dict[str, int | float]:
        return {
            "history": self.history,
            "d_model": self.d_model,
            "hidden": self.hidden,
            "mlp_hidden": self.mlp_hidden,
            "time_hidden": self.time_hidden,
            "dropout": self.dropout,
        }


def last_slots(batch: Mapping[str, torch.Tensor], history: int) -> dict[str, torch.Tensor]:
    """Keep the last ``history`` history slots and the current transaction of each input.

    Inputs longer than that are cut on the left (the oldest history); shorter ones are
    left as they are. Other entries (label, teacher, ...) pass through.
    """
    out = dict(batch)
    for key in STUDENT_INPUTS:
        value = batch[key]
        out[key] = value[:, -(history + 1) :] if value.shape[1] > history + 1 else value
    return out


class StudentModel(nn.Module):
    """Recent history and the current transaction -> one fraud logit ``(B,)``."""

    def __init__(
        self, numeric_width: int, vocab_sizes: Sequence[int], config: StudentConfig
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = FeatureEmbedding(numeric_width, vocab_sizes, config.d_model)
        self.time = TimeGapEncoding(config.d_model, config.time_hidden)
        self.cell = nn.GRUCell(config.d_model, config.hidden)
        self.norm = nn.LayerNorm(config.hidden)
        width = config.hidden + numeric_width + config.d_model
        self.mlp = nn.Sequential(
            nn.Linear(width, config.mlp_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_hidden, 1),
        )

    def forward(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        time_gap: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.embedding(numeric, categorical) + self.time(time_gap)  # (B, S, D)
        state = tokens.new_zeros(tokens.shape[0], self.config.hidden)
        for slot in range(tokens.shape[1] - 1):  # history slots, oldest first
            real = ~pad_mask[:, slot, None]  # (B, 1)
            state = torch.where(real, self.cell(tokens[:, slot], state), state)
        current_categorical = state.new_zeros(state.shape[0], self.config.d_model)
        for column, embedding in enumerate(self.embedding.categorical):
            current_categorical = current_categorical + embedding(categorical[:, -1, column])
        features = torch.cat([self.norm(state), numeric[:, -1], current_categorical], dim=-1)
        logits: torch.Tensor = self.mlp(features).squeeze(-1)
        return logits


class ProbabilityHead(nn.Module):
    """Wraps a logit model so it returns probabilities; this is what is exported to ONNX."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        time_gap: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.model(numeric, categorical, time_gap, pad_mask))
