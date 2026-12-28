"""Records on their way to Redis: tried again while it is away, set aside when refused (FL-101).

A scored payment's log entry and an audit entry are written beside the request, not as part of
it: trouble there must not stall or fail a payment. Each goes through an :class:`Outbox`, whose
one thread waits for Redis to come back. A record Redis answers but does not take goes to the
dead letters (ADR-0041), where an admin sees it and can send it again.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

from fraudlens.api.metrics import ApiMetrics
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.ports import AuditLog, DeadLetters, ScoreLog

log = logging.getLogger("fraudlens.api.outbox")
Entry = Mapping[str, Any]
#: Seconds before the second try, doubled for each one after it, and the longest wait.
FIRST_WAIT, LONGEST_WAIT = 0.1, 5.0
#: After this many tries a record is offered to the dead letters. If they cannot be reached
#: either, Redis is away and not refusing this one record, so it goes on waiting.
TRIES = 5


class Outbox:
    """``send`` stores one record. ``stored`` says whether a record is there already: a write
    that timed out may have been done, and sending it again would list it twice."""

    def __init__(
        self,
        kind: str,
        send: Callable[[Entry], None],
        *,
        on_lost: Callable[[], None],
        stored: Callable[[Entry], bool] = lambda _: False,
        dead: DeadLetters | None = None,
        on_dead: Callable[[], None] = lambda: None,
        capacity: int = 1024,
        first_wait: float = FIRST_WAIT,
    ) -> None:
        self.kind = kind
        self.send = send
        self.stored = stored
        self.dead = dead
        self.on_lost = on_lost
        self.on_dead = on_dead
        self.first_wait = first_wait
        self.queue: Queue[Entry] = Queue(maxsize=capacity)
        self.stopping = Event()
        self.worker = Thread(name=f"{kind}-outbox", target=self._work, daemon=True)

    def start(self) -> None:
        self.worker.start()

    def put(self, entry: Entry) -> None:
        """Never waits: a record beyond ``capacity`` is lost, and says so."""
        try:
            self.queue.put_nowait(dict(entry))
        except Full:
            self._lose(entry, "too many are waiting")

    def close(self, wait_s: float = 2.0) -> None:
        self.stopping.set()
        if self.worker.is_alive():
            self.worker.join(timeout=wait_s)
        with suppress(Empty):
            while True:
                self._lose(self.queue.get_nowait(), "the service stopped")

    def _work(self) -> None:
        while not self.stopping.is_set() or not self.queue.empty():
            with suppress(Empty):
                self._deliver(self.queue.get(timeout=0.1))

    def _deliver(self, entry: Entry) -> None:
        tries = 0
        while True:
            try:
                if not (tries and self.stored(entry)):
                    self.send(entry)
            except FeatureStoreUnavailableError as error:
                tries += 1
                reason = str(error)
                if self.stopping.is_set():
                    if not self.set_aside(entry, reason):
                        self._lose(entry, reason)
                    return
                if tries >= TRIES and self.set_aside(entry, reason):
                    return
                self.stopping.wait(min(LONGEST_WAIT, self.first_wait * 2 ** (tries - 1)))
            except Exception as error:  # it will never be taken as it is
                reason = f"{type(error).__name__}: {error}"
                if not self.set_aside(entry, reason):
                    self._lose(entry, reason)
                return
            else:
                return

    def set_aside(self, entry: Entry, reason: str) -> bool:
        """Put a record with the dead letters; False when they cannot take it."""
        if self.dead is None:
            return False
        try:
            self.dead.add(self.kind, reason[:300], entry)
        except Exception:  # the caller decides whether to wait or to give the record up
            return False
        self.on_dead()
        return True

    def _lose(self, entry: Entry, reason: str) -> None:
        self.on_lost()
        log.warning(
            "%s record lost: %s",
            self.kind,
            reason,
            extra={"transaction_id": entry.get("transaction_id"), "action": entry.get("action")},
        )


class ScoreBuffer:
    """The score log as the scoring service sees it: writes go through an outbox, reads
    straight to the log."""

    def __init__(
        self,
        sink: ScoreLog,
        on_drop: Callable[[], None],
        capacity: int = 1024,
        *,
        dead: DeadLetters | None = None,
        on_dead: Callable[[], None] = lambda: None,
    ) -> None:
        self.sink = sink
        self.outbox = Outbox(
            "score",
            sink.record,
            on_lost=on_drop,
            stored=self._stored,
            dead=dead,
            on_dead=on_dead,
            capacity=capacity,
        )
        self.outbox.start()

    def record(self, entry: Entry) -> None:
        self.outbox.put(entry)

    def recent(self, count: int) -> Sequence[Entry]:
        return self.sink.recent(count)

    def before(self, count: int, cursor: str | None) -> Sequence[tuple[str, Entry]]:
        return self.sink.before(count, cursor)

    def matching(
        self, field: str, value: object, count: int, cursor: str | None
    ) -> Sequence[tuple[str, Entry]] | None:
        return self.sink.matching(field, value, count, cursor)

    def store_once(self, entry: Entry) -> None:
        """Write one record now, unless the log has it."""
        if not self._stored(entry):
            self.sink.record(entry)

    def _stored(self, entry: Entry) -> bool:
        wanted = entry.get("transaction_id")
        rows = self.sink.matching("transaction_id", wanted, 1, None)
        return any(row.get("transaction_id") == wanted for _, row in rows or ())

    def close(self) -> None:
        self.outbox.close()


class Records:
    """What one app writes beside its requests: the audit trail, the score log, and the dead
    letters of both."""

    def __init__(
        self, metrics: ApiMetrics, audit: AuditLog | None, dead: DeadLetters | None
    ) -> None:
        self.metrics = metrics
        self.audit = audit
        self.dead = dead
        self.scores: ScoreBuffer | None = None
        self.late: Outbox | None = None
        if audit is not None:
            self.late = Outbox(
                "audit",
                audit.record,
                on_lost=metrics.audit_lost.inc,
                dead=dead,
                on_dead=metrics.dead_letters.labels("audit").inc,
            )

    def audit_record(self, entry: dict[str, Any]) -> None:
        if self.audit is None or self.late is None:
            return
        try:
            self.audit.record(entry)
        except Exception:  # the request already succeeded or failed on its own
            self.metrics.audit_failures.inc()
            log.exception("audit entry not stored yet", extra={"action": entry.get("action")})
            # The trail's own time is when it stored the entry, so keep when it happened.
            now = datetime.now(UTC).isoformat(timespec="milliseconds")
            self.late.put({**entry, "occurred_at": now})

    def start(self, score_log: ScoreLog | None) -> ScoreBuffer | None:
        """Start the threads; the score log to use from now on."""
        if self.late:
            self.late.start()
        if score_log is not None:
            self.scores = ScoreBuffer(
                score_log,
                self.metrics.dropped.inc,
                dead=self.dead,
                on_dead=self.metrics.dead_letters.labels("score").inc,
            )
        return self.scores

    def close(self) -> None:
        for outbox in (self.scores, self.late):
            if outbox:
                outbox.close()
        self.scores = None

    def senders(self) -> dict[str, Callable[[Entry], None]]:
        """How to store a dead letter of each kind now."""
        found: dict[str, Callable[[Entry], None]] = {}
        if self.scores:
            found["score"] = self.scores.store_once
        if self.audit:
            found["audit"] = self.audit.record
        return found
