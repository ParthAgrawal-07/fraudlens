"""Model-side ports, implemented by the adapters of FL-6, FL-8, FL-16 and FL-17."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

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


#: Named input arrays for a model that reads tensors (shapes depend on the model).
TensorInputs = Mapping[str, npt.NDArray[Any]]


class TensorModel(Protocol):
    """A fitted model that reads named arrays instead of feature columns (FL-16's student).

    The student reads a short transaction history as tensors, which the column-shaped
    :class:`Model` cannot carry. Scores are fraud probabilities in [0, 1].
    """

    @property
    def input_names(self) -> Sequence[str]:
        """The arrays ``predict_tensors`` needs, by name."""
        ...

    def predict_tensors(self, inputs: TensorInputs) -> FloatArray:
        """Return one fraud probability per row (the first axis of every input)."""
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
