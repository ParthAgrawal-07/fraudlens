"""Score the late-validation rows with a served model (FL-24, FL-25).

The second half of the validation split in time is the sample the bundle's policy was
fitted on and ``make bench-models`` (PR #63) measures; ``make bench-compare`` and
``make optimize-onnx`` score it too, so every serving variant is compared on the same rows.
The test split is never read here: it is evaluated once (ADR-0010).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fraudlens.config import Settings
from fraudlens.core.ensemble import time_halves
from fraudlens.core.evaluation import FloatArray, average_precision, operating_point
from fraudlens.core.layout import DataLayout
from fraudlens.core.serving import ServingBundle

Predict = Callable[[Mapping[str, np.ndarray[Any, Any]]], FloatArray]


@dataclass(frozen=True)
class LateValidation:
    batches: Sequence[dict[str, np.ndarray[Any, Any]]]
    labels: np.ndarray[Any, Any]

    @property
    def rows(self) -> int:
        return len(self.labels)

    @property
    def frauds(self) -> int:
        return int(self.labels.sum())


@dataclass(frozen=True)
class OfflineMetrics:
    pr_auc: float | None
    recall_at_1pct_fpr: float | None


def late_validation(settings: Settings, bundle: ServingBundle, batch: int = 256) -> LateValidation:
    """The student's input tensors for late validation, in batches, and their labels."""
    from fraudlens.training.distill import to_numpy  # noqa: PLC0415 - PyTorch
    from fraudlens.training.model_run import load_split  # noqa: PLC0415
    from fraudlens.training.sequences import SequenceDataset, SequenceStore  # noqa: PLC0415

    layout = DataLayout(settings.data_dir)
    store = SequenceStore.open(layout)
    frame = load_split(layout, "val")
    if store.metadata.encoder_hash != bundle.encoder_hash or not np.array_equal(
        frame["transaction_id"].to_numpy(), store.split("val").transaction_id
    ):
        raise ValueError("bundle and validation inputs must match")
    rows = np.flatnonzero(time_halves(frame["event_seconds"].to_numpy()).second).tolist()
    dataset = SequenceDataset(store, "val")
    batches = [
        to_numpy(dataset.gather(rows[i : i + batch], bundle.history))
        for i in range(0, len(rows), batch)
    ]
    return LateValidation(batches, frame["is_fraud"].to_numpy()[rows])


def calibrated_scores(predict: Predict, data: LateValidation, bundle: ServingBundle) -> FloatArray:
    """Probabilities after the bundle's calibration, as the API returns them."""
    chunks = []
    for inputs in data.batches:
        raw = predict(inputs)
        chunks.append(bundle.policy.apply(raw) if bundle.policy else raw)
    return np.concatenate(chunks) if chunks else np.zeros(0)


def metrics(labels: np.ndarray[Any, Any], scores: FloatArray) -> OfflineMetrics:
    """PR-AUC and recall at 1% FPR; None when the sample has no frauds or only frauds."""
    frauds = int(labels.sum())
    if not 0 < frauds < len(labels):
        return OfflineMetrics(None, None)
    return OfflineMetrics(
        average_precision(labels, scores), operating_point(labels, scores, 0.01).recall
    )
