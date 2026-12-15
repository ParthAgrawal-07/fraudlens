"""Model-side ports. Their adapters arrive in later stories (FL-6, FL-8, FL-16, FL-17)."""

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

#: One feature value: a number, a category label, or ``None`` when missing.
FeatureValue = float | int | str | None
#: Feature columns by name, all the same length (one entry per row to score).
FeatureColumns = Mapping[str, Sequence[FeatureValue]]


class Model(Protocol):
    """A fitted fraud model. Scores are probabilities of fraud in [0, 1]."""

    @property
    def feature_names(self) -> Sequence[str]:
        """The columns ``predict_proba`` reads; any other column passed in is ignored."""
        ...

    def predict_proba(self, features: FeatureColumns) -> FloatArray:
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
