"""Build a sequence model by name, so checkpoints and command lines can name the kind."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from torch import nn

from fraudlens.models.gru import GruClassifier, GruConfig
from fraudlens.models.transformer import TemporalTransformer, TransformerConfig

ModelKind = Literal["transformer", "gru"]
MODEL_KINDS: tuple[ModelKind, ...] = ("transformer", "gru")
#: Names used for MLflow runs and comparison rows.
MODEL_NAMES: Mapping[ModelKind, str] = {"transformer": "temporal-transformer", "gru": "gru"}


def model_config(
    kind: ModelKind, params: Mapping[str, int | float]
) -> TransformerConfig | GruConfig:
    configs: Mapping[str, type[TransformerConfig] | type[GruConfig]] = {
        "transformer": TransformerConfig,
        "gru": GruConfig,
    }
    if kind not in configs:  # kinds can come from the command line or a checkpoint
        msg = f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}"
        raise ValueError(msg)
    return configs[kind](**params)  # type: ignore[arg-type]


def build_model(
    kind: ModelKind,
    numeric_width: int,
    vocab_sizes: Sequence[int],
    params: Mapping[str, int | float] | None = None,
) -> nn.Module:
    config = model_config(kind, params or {})
    if isinstance(config, TransformerConfig):
        return TemporalTransformer(numeric_width, vocab_sizes, config)
    return GruClassifier(numeric_width, vocab_sizes, config)
