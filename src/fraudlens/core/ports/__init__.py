"""Ports: the interfaces the core needs from the outside world.

Adapters in ``fraudlens.adapters`` implement them and ``fraudlens.bootstrap`` wires them.
Each port is a ``typing.Protocol`` so adapters and test fakes satisfy it structurally.
"""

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
from fraudlens.core.ports.monitoring import AuditLog, ScoreLog

__all__ = [
    "AuditLog",
    "Clock",
    "FeatureColumns",
    "FeatureStore",
    "FeatureValue",
    "MetricsSink",
    "Model",
    "ModelRegistry",
    "RawDataDownloader",
    "ScoreLog",
    "TensorInputs",
    "TensorModel",
]
