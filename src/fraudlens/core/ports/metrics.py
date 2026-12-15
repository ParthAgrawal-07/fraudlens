"""MetricsSink port: where experiment parameters, metrics and tags are recorded."""

from collections.abc import Mapping
from typing import Protocol


class MetricsSink(Protocol):
    """Records one experiment run. The MLflow adapter is the production implementation."""

    def log_params(self, params: Mapping[str, str | int | float | bool]) -> None:
        """Record the inputs of a run (hyper-parameters, seeds, config)."""
        ...

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Record numeric results of a run."""
        ...

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Record provenance such as the data version and git sha."""
        ...
