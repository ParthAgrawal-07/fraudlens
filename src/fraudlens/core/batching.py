"""Micro-batching of model calls across concurrent requests (FL-26, ADR-0021).

The scoring API answers each request on its own worker thread (FastAPI runs the sync
handlers in a thread pool), so requests that arrive together each call the model with
one row. :class:`MicroBatcher` wraps a :class:`~fraudlens.core.ports.TensorModel` and
lets those calls share one inference:

* A call made while no other call is in progress runs the model directly, on its own
  thread, with no wait: at low load batching would only add latency.
* Otherwise the call joins a bounded queue. One background thread takes the oldest call,
  waits up to ``max_wait_ms`` (or until ``max_batch`` rows) for more, adds every call
  already queued by then, stacks their inputs along the first axis, runs the model once
  and hands each caller its own rows. With ``max_wait_ms`` 0 it never waits: it batches
  only the calls that queued up while the previous batch ran.
* When the queue is full the call runs directly instead (back-pressure, never a drop).
* A caller that waits longer than ``timeout_s`` cancels its call and gets
  :class:`BatchTimeoutError`; a cancelled call is skipped if it was not yet run.

Each caller gets exactly the rows it sent, in its order; an exception in a batch is
raised in every caller of that batch.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fraudlens.core.ports import TensorInputs, TensorModel
from fraudlens.core.ports.models import FloatArray


class BatchTimeoutError(TimeoutError):
    """The batched model call took longer than the batcher's timeout."""


@dataclass
class _Call:
    inputs: TensorInputs
    rows: int
    future: Future[FloatArray] = field(default_factory=Future)


@dataclass
class BatchStats:
    """Counters for the batcher's work since it started."""

    direct: int = 0  # calls run on the caller's thread (low load or a full queue)
    overflow: int = 0  # of those, because the queue was full
    batched_calls: int = 0
    batches: int = 0
    timeouts: int = 0

    @property
    def mean_batch(self) -> float:
        return self.batched_calls / self.batches if self.batches else 0.0


def _rows(inputs: TensorInputs) -> int:
    sizes = {len(value) for value in inputs.values()}
    if len(sizes) != 1:
        msg = f"inputs disagree on the batch size: {sorted(sizes)}"
        raise ValueError(msg)
    return sizes.pop()


class MicroBatcher:
    """A :class:`~fraudlens.core.ports.TensorModel` that batches concurrent calls."""

    def __init__(
        self,
        model: TensorModel,
        *,
        max_wait_ms: float = 3.0,
        max_batch: int = 32,
        max_queue: int = 256,
        timeout_s: float = 2.0,
    ) -> None:
        if max_wait_ms < 0 or max_batch < 1 or max_queue < 1 or timeout_s <= 0:
            msg = "max_wait_ms >= 0, max_batch >= 1, max_queue >= 1 and timeout_s > 0"
            raise ValueError(msg)
        self.model = model
        self.max_wait = max_wait_ms / 1000
        self.max_batch = max_batch
        self.timeout = timeout_s
        self.stats = BatchStats()
        self._queue: queue.Queue[_Call | None] = queue.Queue(max_queue)
        self._lock = threading.Lock()
        self._active = 0
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="fraudlens-batcher", daemon=True)
        self._worker.start()

    @property
    def input_names(self) -> Sequence[str]:
        return self.model.input_names

    @property
    def size_bytes(self) -> int:
        return int(getattr(self.model, "size_bytes", 0))

    def predict_tensors(self, inputs: TensorInputs) -> FloatArray:
        rows = _rows(inputs)
        if rows > self.max_batch:
            return np.concatenate(
                [
                    self.predict_tensors(
                        {
                            name: value[start : start + self.max_batch]
                            for name, value in inputs.items()
                        }
                    )
                    for start in range(0, rows, self.max_batch)
                ]
            )
        # Enqueue under the close lock so a request cannot land after the stop sentinel.
        call = None
        with self._lock:
            if self._closed:
                raise RuntimeError("the batcher is closed")
            if self._active:
                call = _Call(inputs, rows)
                try:
                    self._queue.put_nowait(call)
                except queue.Full:
                    self.stats.overflow += 1
                    call = None
            if call is None:
                self.stats.direct += 1
            self._active += 1
        try:
            if call is None:
                return self.model.predict_tensors(inputs)
            try:
                return call.future.result(timeout=self.timeout)
            except TimeoutError:
                if call.future.done():
                    # A TimeoutError raised by the model itself belongs to the caller.
                    return call.future.result()
                call.future.cancel()
                with self._lock:
                    self.stats.timeouts += 1
                msg = f"the model call waited more than {self.timeout:g} s"
                raise BatchTimeoutError(msg) from None
        finally:
            with self._lock:
                self._active -= 1

    def close(self) -> None:
        """Stop the worker after the calls already queued."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # The worker checks for a drained queue after every batch.
            with suppress(queue.Full):
                self._queue.put_nowait(None)
        self._worker.join(5)

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        pending = None
        while True:
            first = pending or self._queue.get()
            pending = None
            if first is None:
                return
            calls = [first]
            rows = first.rows
            deadline = time.monotonic() + self.max_wait
            stop = False
            while rows < self.max_batch:
                remaining = deadline - time.monotonic()
                try:  # past the deadline, still take the calls that are already queued
                    nxt = (
                        self._queue.get(timeout=remaining)
                        if remaining > 0
                        else self._queue.get_nowait()
                    )
                except queue.Empty:
                    break
                if nxt is None:
                    stop = True
                    break
                if rows + nxt.rows > self.max_batch:
                    pending = nxt
                    break
                calls.append(nxt)
                rows += nxt.rows
            self._execute(calls)
            if stop or (pending is None and self._closed and self._queue.empty()):
                return

    def _execute(self, calls: list[_Call]) -> None:
        live = [c for c in calls if c.future.set_running_or_notify_cancel()]
        if not live:
            return
        try:
            stacked: Mapping[str, np.ndarray[Any, Any]] = {
                name: np.concatenate([np.asarray(c.inputs[name]) for c in live])
                for name in live[0].inputs
            }
            scores = np.asarray(self.model.predict_tensors(stacked), dtype=np.float64)
            if len(scores) != sum(c.rows for c in live):
                msg = f"the model returned {len(scores)} scores for {sum(c.rows for c in live)}"
                raise ValueError(msg)
        except Exception as error:  # every caller of the batch sees the failure
            for call in live:
                call.future.set_exception(error)
            return
        with self._lock:
            self.stats.batches += 1
            self.stats.batched_calls += len(live)
        start = 0
        for call in live:
            call.future.set_result(scores[start : start + call.rows].copy())
            start += call.rows


__all__ = ["BatchStats", "BatchTimeoutError", "MicroBatcher"]
