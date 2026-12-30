"""Ports: the interfaces the core needs from the outside world.

Adapters in ``fraudlens.adapters`` implement them and ``fraudlens.bootstrap`` wires them.
Each port is a ``typing.Protocol`` so adapters and test fakes satisfy it structurally.
"""

from fraudlens.core.ports.cache import Cache
from fraudlens.core.ports.cipher import TextCipher
from fraudlens.core.ports.clock import Clock
from fraudlens.core.ports.data import RawDataDownloader
from fraudlens.core.ports.metrics import MetricsSink
from fraudlens.core.ports.models import (
    FeatureColumns,
    FeatureStore,
    FeatureValue,
    Model,
    ModelRegistry,
    TensorInputs,
    TensorModel,
)
from fraudlens.core.ports.monitoring import AuditLog, DeadLetter, DeadLetters, ScoreLog
from fraudlens.core.ports.tracing import RequestSpan, Tracer

__all__ = [
    "AuditLog",
    "Cache",
    "Clock",
    "DeadLetter",
    "DeadLetters",
    "FeatureColumns",
    "FeatureStore",
    "FeatureValue",
    "MetricsSink",
    "Model",
    "ModelRegistry",
    "RawDataDownloader",
    "RequestSpan",
    "ScoreLog",
    "TensorInputs",
    "TensorModel",
    "TextCipher",
    "Tracer",
]
