"""Model-side ports. Their adapters arrive in later stories (FL-6, FL-8, FL-16, FL-17)."""

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class Model(Protocol):
    """A fitted fraud model. Scores are probabilities of fraud in [0, 1]."""

    def predict_proba(self, features: Mapping[str, Sequence[float]]) -> FloatArray:
        """Return one fraud probability per row of ``features`` (column name -> values)."""
        ...


class FeatureStore(Protocol):
    """Online feature state for serving (implemented with Redis in FL-17)."""

    def read(self, entity_key: str, feature_names: Sequence[str]) -> Mapping[str, float]:
        """Return feature values for an entity as of now, excluding the current event."""
        ...


class ModelRegistry(Protocol):
    """Where trained models are versioned and loaded from (MLflow registry from FL-8)."""

    def load(self, name: str, version_or_alias: str) -> Model:
        """Load a registered model by version number or alias such as ``champion``."""
        ...
