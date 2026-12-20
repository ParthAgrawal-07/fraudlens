"""FL-26: the micro-batcher gives each caller its own rows, in order, and fails safely."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from fraudlens.core.batching import BatchTimeoutError, MicroBatcher
from fraudlens.core.ports import TensorInputs


class EchoModel:
    """Returns each row's ``x[:, 0] / 1000`` and records the batch sizes it saw."""

    def __init__(self, delay: float = 0.0, gate: threading.Event | None = None) -> None:
        self.delay = delay
        self.gate = gate
        self.batches: list[int] = []
        self.lock = threading.Lock()

    @property
    def input_names(self) -> Sequence[str]:
        return ("x", "mask")

    def predict_tensors(self, inputs: TensorInputs) -> np.ndarray[Any, Any]:
        if self.gate is not None:
            self.gate.wait(5)
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.batches.append(len(inputs["x"]))
        return np.asarray(inputs["x"][:, 0], dtype=np.float64) / 1000


class FailingModel(EchoModel):
    def predict_tensors(self, inputs: TensorInputs) -> np.ndarray[Any, Any]:  # noqa: ARG002
        time.sleep(self.delay)
        raise RuntimeError("model crashed")


def _inputs(value: int, rows: int = 1) -> dict[str, np.ndarray[Any, Any]]:
    x = np.tile(np.array([[value, 7.0]], dtype=np.float32), (rows, 1))
    x[:, 0] += np.arange(rows)
    return {"x": x, "mask": np.zeros((rows, 3), dtype=bool)}


def test_a_lone_call_runs_directly_without_waiting() -> None:
    model = EchoModel()
    batcher = MicroBatcher(model, max_wait_ms=50)
    started = time.perf_counter()
    out = batcher.predict_tensors(_inputs(5))
    assert time.perf_counter() - started < 0.04  # did not wait 50 ms
    np.testing.assert_allclose(out, [0.005])
    assert batcher.stats.direct == 1
    assert batcher.stats.batches == 0
    assert batcher.input_names == ("x", "mask")
    batcher.close()


def test_concurrent_callers_share_batches_and_get_their_own_rows() -> None:
    model = EchoModel(delay=0.005)
    batcher = MicroBatcher(model, max_wait_ms=5, max_batch=64)
    values = list(range(1, 201))
    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(lambda v: batcher.predict_tensors(_inputs(v)), values))
    for value, out in zip(values, results, strict=True):
        np.testing.assert_allclose(out, [value / 1000])
    assert batcher.stats.batches > 0
    assert max(model.batches) > 1  # some inference really served several callers
    assert sum(model.batches) == len(values)
    assert batcher.stats.direct + batcher.stats.batched_calls == len(values)
    batcher.close()


def test_multi_row_calls_keep_their_order() -> None:
    gate = threading.Event()
    model = EchoModel(gate=gate)
    batcher = MicroBatcher(model, max_wait_ms=20, max_batch=100)
    first = threading.Thread(target=batcher.predict_tensors, args=(_inputs(0),))
    first.start()  # runs directly and blocks on the gate, so the next calls queue
    time.sleep(0.02)
    with ThreadPoolExecutor(3) as pool:
        futures = [
            pool.submit(batcher.predict_tensors, _inputs(v, rows=3)) for v in (100, 200, 300)
        ]
        time.sleep(0.05)
        gate.set()
        results = [f.result(5) for f in futures]
    first.join(5)
    for value, out in zip((100, 200, 300), results, strict=True):
        np.testing.assert_allclose(out, np.array([value, value + 1, value + 2]) / 1000)
    assert 9 in model.batches  # the three queued calls ran as one batch
    batcher.close()


def test_max_batch_caps_the_rows_per_inference() -> None:
    gate = threading.Event()
    model = EchoModel(gate=gate)
    batcher = MicroBatcher(model, max_wait_ms=30, max_batch=4)
    blocker = threading.Thread(target=batcher.predict_tensors, args=(_inputs(0),))
    blocker.start()
    time.sleep(0.02)
    with ThreadPoolExecutor(10) as pool:
        futures = [pool.submit(batcher.predict_tensors, _inputs(v)) for v in range(1, 11)]
        time.sleep(0.05)
        gate.set()
        for v, f in zip(range(1, 11), futures, strict=True):
            np.testing.assert_allclose(f.result(5), [v / 1000])
    blocker.join(5)
    assert max(model.batches) <= 4
    batcher.close()


def test_a_full_queue_runs_the_call_directly() -> None:
    gate = threading.Event()
    model = EchoModel(gate=gate)
    # No wait: the worker takes the first queued call and blocks on the gate with it, the
    # next call fills the one queue slot, and the ones after that find the queue full.
    batcher = MicroBatcher(model, max_wait_ms=0, max_queue=1)
    with ThreadPoolExecutor(6) as pool:
        futures = []
        for v in range(1, 7):
            futures.append(pool.submit(batcher.predict_tensors, _inputs(v)))
            time.sleep(0.02)
        gate.set()
        for v, f in zip(range(1, 7), futures, strict=True):
            np.testing.assert_allclose(f.result(5), [v / 1000])
    assert batcher.stats.overflow >= 1
    batcher.close()


def test_a_slow_batch_times_out_and_the_cancelled_call_is_skipped() -> None:
    gate = threading.Event()
    model = EchoModel(gate=gate)
    batcher = MicroBatcher(model, max_wait_ms=200, timeout_s=0.05)
    blocker = threading.Thread(target=batcher.predict_tensors, args=(_inputs(0),))
    blocker.start()
    time.sleep(0.02)
    with pytest.raises(BatchTimeoutError):
        batcher.predict_tensors(_inputs(1))  # queued; the worker waits 200 ms for company
    gate.set()
    blocker.join(5)
    time.sleep(0.3)
    assert batcher.stats.timeouts == 1
    assert sum(model.batches) == 1  # only the blocker ran; the cancelled call never did
    batcher.close()


def test_a_model_error_reaches_every_caller_of_the_batch() -> None:
    model = FailingModel(delay=0.02)
    batcher = MicroBatcher(model, max_wait_ms=10)
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(batcher.predict_tensors, _inputs(v)) for v in range(8)]
        errors = [f.exception(5) for f in futures]
    assert all(isinstance(e, RuntimeError) for e in errors)
    batcher.close()


def test_inputs_with_mismatched_rows_and_bad_settings_are_rejected() -> None:
    batcher = MicroBatcher(EchoModel())
    with pytest.raises(ValueError, match="batch size"):
        batcher.predict_tensors({"x": np.zeros((2, 2)), "mask": np.zeros((3, 3))})
    batcher.close()
    with pytest.raises(RuntimeError, match="closed"):
        batcher.predict_tensors(_inputs(1))
    with pytest.raises(ValueError, match="max_batch"):
        MicroBatcher(EchoModel(), max_batch=0)


def test_batch_limit_with_uneven_and_oversized_calls() -> None:
    model = EchoModel(delay=0.01)
    batcher = MicroBatcher(model, max_batch=4, max_wait_ms=20)
    try:
        with ThreadPoolExecutor(6) as pool:
            calls = [
                pool.submit(batcher.predict_tensors, _inputs(i, n))
                for i, n in enumerate([9, 3, 3, 3, 3, 3])
            ]
            for i, call in enumerate(calls):
                np.testing.assert_allclose(call.result(5), (i + np.arange(3 if i else 9)) / 1000)
        assert max(model.batches) <= 4
        assert sum(model.batches) == 24
    finally:
        batcher.close()
