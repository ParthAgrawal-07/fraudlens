"""GRU sequence classifier, the baseline for the Temporal Transformer (FL-13).

It uses the same token embeddings (:class:`FeatureEmbedding` plus
:class:`TimeGapEncoding`) and the same head (final LayerNorm and one linear logit) as
:class:`~fraudlens.models.transformer.TemporalTransformer`, so the comparison in FL-14
isolates recurrence versus attention.

Padding is removed, not just masked: the left-padded FL-11 sequences are shifted so the
real tokens come first and run through ``pack_padded_sequence``, so padded slots never
enter the recurrent state. The summary is the final hidden state, which has read the
current transaction last.

Shapes: ``B`` batch, ``S`` tokens, ``W`` numeric width, ``C`` categorical columns,
``D`` embedding width, ``Hd`` hidden size.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from fraudlens.models.embeddings import FeatureEmbedding, TimeGapEncoding


@dataclass(frozen=True)
class GruConfig:
    d_model: int = 64
    hidden: int = 64
    n_layers: int = 1
    dropout: float = 0.1
    time_hidden: int = 32

    def __post_init__(self) -> None:
        sizes = {"d_model": self.d_model, "hidden": self.hidden, "n_layers": self.n_layers}
        sizes["time_hidden"] = self.time_hidden
        for name, value in sizes.items():
            if value < 1:
                msg = f"{name} must be at least 1, got {value}"
                raise ValueError(msg)
        if not 0.0 <= self.dropout < 1.0:
            msg = f"dropout must be in [0, 1), got {self.dropout}"
            raise ValueError(msg)

    def params(self) -> dict[str, int | float]:
        return {
            "d_model": self.d_model,
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "time_hidden": self.time_hidden,
        }


def left_to_right_aligned(tokens: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    """Move each sequence's real tokens to the front, keeping their order.

    ``tokens (B, S, D)`` left-padded -> ``(B, S, D)`` with the ``L_b`` real tokens in slots
    ``0 .. L_b - 1``; what follows is ignored by the packed GRU.
    """
    seq = tokens.shape[1]
    lengths = (~pad_mask).sum(dim=1)  # (B,)
    slots = torch.arange(seq, device=tokens.device)[None, :]  # (1, S)
    source = (slots + (seq - lengths)[:, None]).clamp(max=seq - 1)  # (B, S)
    return torch.gather(tokens, 1, source[..., None].expand(-1, -1, tokens.shape[-1]))


class GruClassifier(nn.Module):
    """Transaction history -> one fraud logit with a GRU.

    Inputs: ``numeric (B, S, W)``, ``categorical (B, S, C)`` long, ``time_gap (B, S)`` and
    ``pad_mask (B, S)`` bool (``True`` = padding). Output: logits ``(B,)``. Every sequence
    must have at least one real token (FL-11 always has the current transaction).
    """

    def __init__(self, numeric_width: int, vocab_sizes: Sequence[int], config: GruConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = FeatureEmbedding(numeric_width, vocab_sizes, config.d_model)
        self.time = TimeGapEncoding(config.d_model, config.time_hidden)
        self.input_dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(
            config.d_model,
            config.hidden,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(config.hidden)
        self.head = nn.Linear(config.hidden, 1)

    def forward(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        time_gap: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.embedding(numeric, categorical) + self.time(time_gap)  # (B, S, D)
        tokens = self.input_dropout(left_to_right_aligned(tokens, pad_mask))
        lengths = (~pad_mask).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(tokens, lengths, batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)  # (n_layers, B, Hd)
        pooled: torch.Tensor = self.norm(last[-1])
        logits: torch.Tensor = self.head(pooled).squeeze(-1)
        return logits
