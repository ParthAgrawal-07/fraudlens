"""Temporal Transformer written from ``torch.nn`` primitives (FL-12).

No ``nn.Transformer*``, ``nn.MultiheadAttention`` or ``F.scaled_dot_product_attention``:
attention is ``softmax(Q K^T / sqrt(d_k))`` written out, with padded keys set to ``-inf``
before the softmax so they get exactly zero weight. Design choices: ADR-0008.

Shapes: ``B`` batch, ``S`` tokens (history slots plus the current transaction), ``T = S + 1``
tokens after the ``[CLS]`` token is prepended, ``D`` model width, ``H`` heads,
``d_k = D / H``, ``W`` numeric width and ``C`` categorical columns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from fraudlens.models.embeddings import FeatureEmbedding, TimeGapEncoding


@dataclass(frozen=True)
class TransformerConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    time_hidden: int = 32

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            msg = f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            raise ValueError(msg)
        if not 0.0 <= self.dropout < 1.0:
            msg = f"dropout must be in [0, 1), got {self.dropout}"
            raise ValueError(msg)

    def params(self) -> dict[str, int | float]:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "dropout": self.dropout,
            "time_hidden": self.time_hidden,
        }


class ScaledDotProductAttention(nn.Module):
    """``softmax(Q K^T / sqrt(d_k)) V`` with a key padding mask.

    ``q, k, v``: ``(B, H, T, d_k)``; ``key_padding_mask``: ``(B, T)`` bool, ``True`` on keys
    to ignore. Returns the output ``(B, H, T, d_k)`` and the weights ``(B, H, T, T)``; every
    row of weights sums to 1 over the unmasked keys and is exactly 0 on masked ones. At
    least one key per row must be unmasked (the ``[CLS]`` token guarantees it).
    """

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = q.shape[-1]
        scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (B, H, T, T)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = self.dropout(weights) @ v  # (B, H, T, d_k)
        return out, weights


class MultiHeadAttention(nn.Module):
    """``H`` heads of scaled dot-product attention, split and merged by reshaping.

    ``x (B, T, D)`` -> ``(B, T, D)`` and the weights ``(B, H, T, T)``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads:
            msg = f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            raise ValueError(msg)
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, D)`` -> ``(B, H, T, d_k)``."""
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.n_heads, self.d_k).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, d_model = x.shape
        q, k, v = self._split(self.q(x)), self._split(self.k(x)), self._split(self.v(x))
        heads, weights = self.attention(q, k, v, key_padding_mask)
        merged = heads.transpose(1, 2).reshape(batch, tokens, d_model)  # (B, T, D)
        out: torch.Tensor = self.out(merged)
        return out, weights


class EncoderBlock(nn.Module):
    """Pre-LayerNorm encoder block: ``x + MHA(LN(x))`` then ``x + FFN(LN(x))``.

    The feed-forward network is ``Linear(D, d_ff) -> GELU -> Dropout -> Linear(d_ff, D)``.
    ``x (B, T, D)`` -> ``(B, T, D)`` and the attention weights ``(B, H, T, T)``.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended, weights = self.attention(self.norm1(x), key_padding_mask)
        x = x + self.dropout(attended)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, weights


class TemporalTransformer(nn.Module):
    """Transaction history -> one fraud logit.

    ``tokens = FeatureEmbedding(numeric, categorical) + TimeGapEncoding(time_gap)``, a learned
    ``[CLS]`` token is prepended, ``n_layers`` pre-norm :class:`EncoderBlock` s run with the
    padding mask, and a linear head reads the final-normalised ``[CLS]`` vector.

    Inputs: ``numeric (B, S, W)``, ``categorical (B, S, C)`` long, ``time_gap (B, S)`` and
    ``pad_mask (B, S)`` bool (``True`` = padding). Output: logits ``(B,)``.
    """

    def __init__(
        self, numeric_width: int, vocab_sizes: Sequence[int], config: TransformerConfig
    ) -> None:
        super().__init__()
        self.config = config
        self.embedding = FeatureEmbedding(numeric_width, vocab_sizes, config.d_model)
        self.time = TimeGapEncoding(config.d_model, config.time_hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, config.d_model))
        nn.init.normal_(self.cls, std=0.02)
        self.input_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            EncoderBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.n_layers)
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, 1)

    def encode(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        time_gap: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The normalised ``[CLS]`` vector ``(B, D)`` and each block's weights ``(B, H, T, T)``."""
        tokens = self.embedding(numeric, categorical) + self.time(time_gap)  # (B, S, D)
        cls = self.cls.expand(tokens.shape[0], -1, -1).to(tokens.dtype)  # (B, 1, D)
        x = self.input_dropout(torch.cat([cls, tokens], dim=1))  # (B, T, D)
        keep_cls = pad_mask.new_zeros(pad_mask.shape[0], 1)
        mask = torch.cat([keep_cls, pad_mask], dim=1)  # (B, T)
        weights: list[torch.Tensor] = []
        for block in self.blocks:
            x, w = block(x, mask)
            weights.append(w)
        pooled: torch.Tensor = self.norm(x[:, 0])
        return pooled, weights

    def forward(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        time_gap: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled, _ = self.encode(numeric, categorical, time_gap, pad_mask)
        logits: torch.Tensor = self.head(pooled).squeeze(-1)
        return logits


def forward_batch(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Call a sequence model on a ``SequenceDataset`` batch; returns logits ``(B,)``."""
    logits: torch.Tensor = model(
        batch["numeric"], batch["categorical"], batch["time_gap"], batch["pad_mask"]
    )
    return logits
