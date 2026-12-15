"""Model adapter for any fitted scikit-learn classifier (FL-6 logistic regression).

The estimator is usually a ``Pipeline`` whose first step is a ``ColumnTransformer`` that
selects columns by name, so it is fed a pandas frame built by :func:`to_pandas`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd
import polars as pl

from fraudlens.core.model_inputs import ModelInputs
from fraudlens.core.ports import FeatureColumns
from fraudlens.core.ports.models import FloatArray

#: Category label that stands for a missing value, so encoders never see ``None``.
MISSING_CATEGORY = "__missing__"


class ProbabilisticClassifier(Protocol):
    def predict_proba(self, x: Any) -> Any: ...  # scikit-learn is untyped


def to_pandas(frame: pl.DataFrame, inputs: ModelInputs) -> pd.DataFrame:
    """Model columns only: numeric as float64 with NaN, categorical as text with a
    placeholder for missing values."""
    missing = inputs.missing_from(frame.columns)
    if missing:
        msg = f"frame is missing model input columns: {missing}"
        raise KeyError(msg)
    selected = frame.select(
        *[pl.col(c).cast(pl.Float64) for c in inputs.numeric],
        *[pl.col(c).cast(pl.String).fill_null(MISSING_CATEGORY) for c in inputs.categorical],
    )
    return selected.to_pandas()


class SklearnModel:
    """Implements :class:`fraudlens.core.ports.Model` for a fitted scikit-learn classifier."""

    def __init__(self, estimator: ProbabilisticClassifier, inputs: ModelInputs) -> None:
        self._estimator = estimator
        self._inputs = inputs

    @property
    def feature_names(self) -> Sequence[str]:
        return self._inputs.columns

    @property
    def inputs(self) -> ModelInputs:
        return self._inputs

    @property
    def estimator(self) -> ProbabilisticClassifier:
        return self._estimator

    def predict_frame(self, frame: pl.DataFrame) -> FloatArray:
        """Score every row of a Polars frame (extra columns are ignored)."""
        proba = np.asarray(self._estimator.predict_proba(to_pandas(frame, self._inputs)))
        return proba[:, 1].astype(np.float64)

    def predict_proba(self, features: FeatureColumns) -> FloatArray:
        missing = self._inputs.missing_from(features)
        if missing:
            msg = f"features are missing model input columns: {missing}"
            raise KeyError(msg)
        frame = pl.DataFrame(
            {
                **{c: pl.Series(c, features[c], dtype=pl.Float64) for c in self._inputs.numeric},
                **{c: pl.Series(c, features[c], dtype=pl.String) for c in self._inputs.categorical},
            }
        )
        return self.predict_frame(frame)
