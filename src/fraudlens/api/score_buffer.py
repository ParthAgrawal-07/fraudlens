"""Bounded, best-effort monitoring. A stalled drift log must not stall payments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

from fraudlens.core.ports import ScoreLog


class ScoreBuffer:
    def __init__(self, sink: ScoreLog, on_drop: Callable[[], None], capacity: int = 1024):
        self.sink = sink
        self.on_drop = on_drop
        self.queue: Queue[Mapping[str, Any]] = Queue(maxsize=capacity)
        self.stopping = Event()
        self.worker = Thread(name="score-log", target=self._consume, daemon=True)
        self.worker.start()

    def record(self, entry: Mapping[str, Any]) -> None:
        try:
            self.queue.put_nowait(dict(entry))
        except Full:
            self.on_drop()

    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        return self.sink.recent(count)

    def before(self, count: int, cursor: str | None) -> Sequence[tuple[str, Mapping[str, Any]]]:
        return self.sink.before(count, cursor)

    def matching(
        self, field: str, value: object, count: int, cursor: str | None
    ) -> Sequence[tuple[str, Mapping[str, Any]]] | None:
        return self.sink.matching(field, value, count, cursor)

    def _consume(self) -> None:
        while not self.stopping.is_set() or not self.queue.empty():
            try:
                entry = self.queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                self.sink.record(entry)
            except Exception:  # Monitoring failures are counted separately from scoring.
                self.on_drop()

    def close(self) -> None:
        self.stopping.set()
        self.worker.join(timeout=2)
