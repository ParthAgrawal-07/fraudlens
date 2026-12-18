"""Regression examples for the release review, using synthetic events only."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier, Event

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from fraudlens.api.app import create_app
from fraudlens.api.score_buffer import ScoreBuffer
from fraudlens.bootstrap import build_candidate
from fraudlens.config import Settings
from fraudlens.core.ensemble import time_halves
from fraudlens.core.features.online import ConcurrentUpdateError, FeatureStoreUnavailableError
from fraudlens.core.layout import DataLayout
from fraudlens.training.bundle import student_rows
from fraudlens.training.sequences import SequenceStore


def event(txn, user="a", day=0):
    return {
        "transaction_id": txn,
        "amount": 42.0,
        "user_key": user,
        "device_key": "phone",
        "product_key": "W",
        "event_time": datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=day),
    }


def test_duplicate_commit_is_atomic(make_service):
    service = make_service()
    barrier = Barrier(2)
    predict = service.model.predict_tensors

    class Sync:
        def predict_tensors(self, inputs):
            barrier.wait(timeout=5)
            return predict(inputs)

    service.model = Sync()
    with TestClient(create_app(lambda: service)) as client, ThreadPoolExecutor(2) as pool:

        def request(_):
            return client.post(
                "/v1/score", json={"transaction_id": 1, "amount": 42.0, "user_key": "a"}
            ).status_code

        assert sorted(pool.map(request, range(2))) == [200, 409]
    hist = service.engine.client.hgetall("fraudlens:hist:user_key:a")
    assert hist["cn:amount"] == "1"
    assert hist["cs:amount"] == "42"


def test_stale_snapshot_and_wrong_type_leave_no_partial_write(make_service):
    engine = make_service().engine
    snapshot, _ = engine.snapshot(event(2, day=1))
    engine.observe(event(1))
    with pytest.raises(ConcurrentUpdateError):
        engine.observe(event(2, day=1), snapshot)
    assert not engine.is_observed(2)
    snapshot, _ = engine.snapshot(event(3, "b"))
    engine.client.set("fraudlens:recent:user_key:b", "wrong type")
    with pytest.raises(FeatureStoreUnavailableError):
        engine.observe(event(3, "b"), snapshot)
    assert not engine.is_observed(3)
    assert not engine.client.exists("fraudlens:hist:user_key:b")


def test_late_customer_does_not_see_future_labels(make_service):
    service = make_service()
    service.score(event(1))
    service.label(1, True)
    service.score(event(2, "b", 9))
    assert service.engine.features(event(3, "c", 3))["device_fraud_rate"] is None
    assert service.engine.features(event(4, "d", 7))["product_fraud_rate"] is None
    assert service.engine.features(event(5, "e", 8))["device_fraud_rate"] == 1


def test_shadow_fails_open_with_cooldown(make_service):
    service = make_service()

    class Broken:
        calls = 0

        def predict_tensors(self, _inputs):
            self.calls += 1
            return [np.nan]

    service.candidate = Broken()
    for i in range(2):
        result = service.score(event(i))
        assert result.model_version == service.model_version
        assert result.candidate_failed
        assert result.shadow_probability is None
    assert service.candidate.calls == 1


def test_served_student_respects_block_fpr_cap(served_root, bundle, onnx_model):
    layout = DataLayout(served_root / "data")
    frame = pl.read_parquet(layout.gold_split("val"))
    idx = np.flatnonzero(time_halves(frame["event_seconds"].to_numpy()).second)
    _, _, raw = student_rows(SequenceStore.open(layout), "val", idx, onnx_model, bundle.history)
    legitimate = ~frame["is_fraud"].to_numpy()[idx].astype(bool)
    scores = bundle.policy.apply(raw)
    assert legitimate.sum() == bundle.policy.legitimate > 0
    assert np.mean(scores[legitimate] >= bundle.bands.block_at) <= Settings().max_block_fpr
    assert bundle.bands.review_at < bundle.bands.block_at
    assert (
        np.mean((scores >= bundle.bands.review_at) & (scores < bundle.bands.block_at))
        <= Settings().review_capacity
    )


def test_encoder_mismatch_rejected(bundle, tmp_path):
    folder = tmp_path / "candidate"
    shutil.copytree(bundle.directory, folder)
    card = json.loads((folder / "student.json").read_text())
    card["encoder_hash"] = "other"
    (folder / "student.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="other inputs"):
        build_candidate(Settings(candidate_dir=folder), bundle)


def test_label_wrong_type_is_retryable(make_service):
    service = make_service()
    service.score(event(1))
    key = "fraudlens:pending:all"
    service.engine.client.set(key, "corrupt")
    with pytest.raises(FeatureStoreUnavailableError):
        service.label(1, True)
    service.engine.client.delete(key)
    assert service.label(1, True)


def test_bounded_log_never_waits_for_a_stalled_sink():

    started, release = Event(), Event()
    lost = []

    class Slow:
        def record(self, _entry):
            started.set()
            release.wait(5)
            raise OSError

    sink = ScoreBuffer(Slow(), lambda: lost.append(1), capacity=1)
    try:
        sink.record({})
        assert started.wait(2)
        sink.record({})
        sink.record({})
        assert len(lost) == 1
    finally:
        release.set()
        sink.close()
    assert len(lost) == 3
