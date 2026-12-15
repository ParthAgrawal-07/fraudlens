"""Sequence models written from ``torch.nn`` primitives (Sprint 3).

They read the batches of ``fraudlens.training.sequences.SequenceDataset`` and return one
fraud logit per sequence. This package depends on PyTorch and ``fraudlens.core`` only.
"""

from fraudlens.models.embeddings import FeatureEmbedding, TimeGapEncoding
from fraudlens.models.transformer import (
    EncoderBlock,
    MultiHeadAttention,
    ScaledDotProductAttention,
    TemporalTransformer,
    TransformerConfig,
)

__all__ = [
    "EncoderBlock",
    "FeatureEmbedding",
    "MultiHeadAttention",
    "ScaledDotProductAttention",
    "TemporalTransformer",
    "TimeGapEncoding",
    "TransformerConfig",
]
