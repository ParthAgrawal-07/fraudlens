"""Sequence models written from ``torch.nn`` primitives (Sprint 3).

They read the batches of ``fraudlens.training.sequences.SequenceDataset`` and return one
fraud logit per sequence. This package depends on PyTorch and ``fraudlens.core`` only.
"""

from fraudlens.models.embeddings import FeatureEmbedding, TimeGapEncoding
from fraudlens.models.factory import MODEL_KINDS, MODEL_NAMES, ModelKind, build_model
from fraudlens.models.gru import GruClassifier, GruConfig
from fraudlens.models.transformer import (
    EncoderBlock,
    MultiHeadAttention,
    ScaledDotProductAttention,
    TemporalTransformer,
    TransformerConfig,
)

__all__ = [
    "MODEL_KINDS",
    "MODEL_NAMES",
    "EncoderBlock",
    "FeatureEmbedding",
    "GruClassifier",
    "GruConfig",
    "ModelKind",
    "MultiHeadAttention",
    "ScaledDotProductAttention",
    "TemporalTransformer",
    "TimeGapEncoding",
    "TransformerConfig",
    "build_model",
]
