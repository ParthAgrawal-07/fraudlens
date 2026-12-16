"""Token embeddings shared by the Transformer and the GRU baseline.

Shapes use ``B`` batch, ``S`` sequence length (history slots plus the current
transaction), ``W`` numeric width, ``C`` categorical columns and ``D`` model width.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from fraudlens.core.sequences import PAD_ID


class FeatureEmbedding(nn.Module):
    """One ``D``-wide vector per token: a linear projection of the numeric channels plus one
    learned embedding per categorical column (summed).

    Embedding row :data:`~fraudlens.core.sequences.PAD_ID` is the padding id; it is kept at
    zero and gets no gradient.
    """

    def __init__(self, numeric_width: int, vocab_sizes: Sequence[int], d_model: int) -> None:
        super().__init__()
        self.numeric = nn.Linear(numeric_width, d_model) if numeric_width else None
        self.categorical = nn.ModuleList(
            nn.Embedding(size, d_model, padding_idx=PAD_ID) for size in vocab_sizes
        )
        self.d_model = d_model

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        """``numeric (B, S, W)`` float and ``categorical (B, S, C)`` long -> ``(B, S, D)``."""
        batch, seq = numeric.shape[:2]
        out = numeric.new_zeros(batch, seq, self.d_model)
        if self.numeric is not None:
            out = out + self.numeric(numeric)
        for column, embedding in enumerate(self.categorical):
            out = out + embedding(categorical[..., column])
        return out


class TimeGapEncoding(nn.Module):
    """A learned MLP over ``log1p`` time gaps, added to the tokens instead of positions.

    ``(B, S)`` gaps -> ``(B, S, D)``. Older history tokens have larger gaps, so the encoding
    carries both order and age; it is unaffected by how much padding sits on the left.
    """

    def __init__(self, d_model: int, hidden: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, d_model))

    def forward(self, time_gap: torch.Tensor) -> torch.Tensor:
        """``time_gap (B, S)`` -> ``(B, S, D)``."""
        encoded: torch.Tensor = self.mlp(time_gap.unsqueeze(-1))
        return encoded
