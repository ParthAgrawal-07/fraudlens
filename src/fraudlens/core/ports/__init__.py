"""Ports: the interfaces the core needs from the outside world.

Adapters in ``fraudlens.adapters`` implement them and ``fraudlens.bootstrap`` wires them.
Each port is a ``typing.Protocol`` so adapters and test fakes satisfy it structurally.
"""

from fraudlens.core.ports.clock import Clock
from fraudlens.core.ports.data import RawDataDownloader
from fraudlens.core.ports.metrics import MetricsSink
from fraudlens.core.ports.models import FeatureStore, Model, ModelRegistry

__all__ = ["Clock", "FeatureStore", "MetricsSink", "Model", "ModelRegistry", "RawDataDownloader"]
