"""Serving equals training, end to end (FL-18).

Replaying the fixture's transactions in time order through the scoring service (online
features in Redis, history from Redis, the encoder, ONNX Runtime) gives the same student
scores as the offline path (``gold/sequences`` tokens through the same ONNX model).
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path
from typing import Any

import fakeredis
import numpy as np
import polars as pl
import torch

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, HistoryItem
from fraudlens.core.features.offline import KEY, LABEL
from fraudlens.core.features.skew import ordered_events
from fraudlens.core.layout import DataLayout
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle, StudentEncoder, to_micros
from fraudlens.core.splits import EVENT_TIME
from fraudlens.models.student import last_slots
from fraudlens.training.distill import to_numpy
from fraudlens.training.sequences import SequenceDataset, SequenceStore, timeline
from tests.serving.conftest import FixedClock, engine_for

FEATURES = [spec.name for spec in FEATURE_SPECS]


def _offline_scores(root: Path, model: OnnxModel, history: int) -> dict[int, float]:
    store = SequenceStore.open(DataLayout(root / "data"))
    scores: dict[int, float] = {}
    for split in ("train", "val", "test"):
        dataset = SequenceDataset(store, split)
        ids = np.asarray(dataset.arrays.transaction_id)
        for start in range(0, len(dataset), 512):
            idx = list(range(start, min(start + 512, len(dataset))))
            batch = last_slots(dataset.__getitems__(idx), history)
            predicted = model.predict_tensors(to_numpy(batch))
            scores.update(zip(ids[idx].tolist(), predicted.tolist(), strict=True))
    return scores


def _offline_batch(root: Path, split: str, index: int, history: int) -> dict[str, np.ndarray]:
    dataset = SequenceDataset(SequenceStore.open(DataLayout(root / "data")), split)
    batch = last_slots({k: v[None] for k, v in dataset[index].items()}, history)
    return {k: v.numpy() for k, v in batch.items() if isinstance(v, torch.Tensor)}


def test_encoder_rebuilds_the_training_tensors(served_root: Path, bundle: ServingBundle) -> None:
    """From silver rows and offline feature values, the encoder writes the same tensors as
    ``make sequences`` (history, scaling, missing flags, vocabularies, gaps, padding)."""
    frame = timeline(DataLayout(served_root / "data"), bundle.feature_config)
    rows = {int(r[KEY]): r for r in frame.to_dicts()}
    store = SequenceStore.open(DataLayout(served_root / "data"))
    dataset = SequenceDataset(store, "test")
    encoder = StudentEncoder(bundle)
    lengths = np.asarray(dataset.arrays.length)
    checked = 0
    for index in [*np.flatnonzero(lengths >= 3)[:20], *np.flatnonzero(lengths == 0)[:5]]:
        txn = int(dataset.arrays.transaction_id[index])
        history_rows = [int(r) for r in dataset.arrays.history[index] if r >= 0]
        frame_ids = frame[KEY].to_numpy()
        items = [_item(rows[int(frame_ids[r])]) for r in history_rows]
        current = rows[txn]
        encoded = encoder.encode(
            items, current, {n: current[n] for n in FEATURES}, to_micros(current[EVENT_TIME])
        )
        expected = _offline_batch(served_root, "test", int(index), bundle.history)
        np.testing.assert_allclose(encoded.inputs["numeric"], expected["numeric"], atol=1e-6)
        np.testing.assert_array_equal(encoded.inputs["categorical"], expected["categorical"])
        np.testing.assert_allclose(encoded.inputs["time_gap"], expected["time_gap"], atol=1e-6)
        np.testing.assert_array_equal(encoded.inputs["pad_mask"], expected["pad_mask"])
        checked += 1
    assert checked >= 10


def _item(row: dict[str, Any]) -> HistoryItem:
    return HistoryItem(
        transaction_id=int(row[KEY]),
        event_time_us=to_micros(row[EVENT_TIME]),
        event={k: v for k, v in row.items() if k not in FEATURES},
        features={n: row[n] for n in FEATURES},
    )


def test_replay_through_the_service_matches_offline_scores(
    served_root: Path, bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    silver = pl.read_parquet(DataLayout(served_root / "data").silver_transactions)
    engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
    service = ScoringService(bundle, onnx_model, engine, FixedClock())
    online: dict[int, float] = {}
    for event in ordered_events(silver):
        label = event.pop(LABEL)
        event[EVENT_TIME] = event[EVENT_TIME].astimezone(UTC)
        result = service.score(event)
        online[result.transaction_id] = result.fraud_probability
        assert len(result.reasons) <= 3
        if label is not None:
            assert service.label(result.transaction_id, bool(label))

    offline = _offline_scores(served_root, onnx_model, bundle.history)
    # Splits leave a gap between them; those rows are scored online but in no split.
    assert set(offline) <= set(online)
    assert len(offline) > 1000
    assert bundle.policy is not None
    expected = bundle.policy.apply(list(offline.values()))
    gaps = np.abs(np.asarray([online[t] for t in offline]) - expected)
    assert gaps.max() <= 1e-5, f"{(gaps > 1e-5).sum()} of {gaps.size} rows differ"
    assert FeatureConfig() == bundle.feature_config
