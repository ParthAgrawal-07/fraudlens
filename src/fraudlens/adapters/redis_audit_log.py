"""Audit trail in a Redis Stream with age-based retention (FL-73, ADR-0024).

Each entry is one ``XADD`` of a JSON field. The stream id carries the time Redis stored it
(milliseconds), so retention is ``MINID``: every append drops entries older than
``retention_days``, and ``MAXLEN ~`` caps the count as a second bound.

FL-105: every entry is sealed to the one before (:mod:`fraudlens.core.seal`). ``<key>:head``
holds the newest number and seal, and one script appends only if it is still what the seal was
made for, so instances writing at the same moment still make one chain.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.features.online import FeatureStoreUnavailableError
from fraudlens.core.seal import SealCheck, Sealer, from_fields

log = logging.getLogger("fraudlens.audit")

FIELD = "v"
DAY_MS = 86_400_000
#: Entries one read of the check takes.
_PAGE = 1000
#: Tries to append while other instances do the same.
_TRIES = 25

# KEYS: the stream, its head. ARGV: the head the seal follows, the new head, then the entry's
# fields and values. Returns the head that is there instead when somebody else was first.
_APPEND_SCRIPT = """
local head = redis.call('GET', KEYS[2]) or ''
if head ~= ARGV[1] then return {0, head} end
redis.call('XADD', KEYS[1], '*', unpack(ARGV, 3))
redis.call('SET', KEYS[2], ARGV[2])
return {1, ''}
"""


class RedisAuditLog:
    """Implements :class:`fraudlens.core.ports.AuditLog` on a Redis Stream."""

    def __init__(
        self,
        client: Redis,
        key: str = "fraudlens:audit",
        *,
        retention_days: float = 365,
        maxlen: int = 100_000,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        breaker: CircuitBreaker | None = None,
        sealer: Sealer | None = None,
    ) -> None:
        if retention_days <= 0 or maxlen < 1:
            raise ValueError("retention_days and maxlen must be positive")
        self.client = client
        self.key = key
        self.retention_ms = int(retention_days * DAY_MS)
        self.maxlen = maxlen
        self._now_ms = now_ms
        self.breaker = breaker
        self.sealer = sealer or Sealer()
        self._append = client.register_script(_APPEND_SCRIPT)
        self._turn = threading.Lock()  # one writer at a time here: they would only collide
        self._head: str | None = None  # the newest head this instance has seen

    @reachable
    def record(self, entry: Mapping[str, Any]) -> None:
        now = self._now_ms()
        payload = json.dumps(dict(entry), separators=(",", ":"), allow_nan=False, default=str)
        with self._turn:
            self._seal_and_append(payload, now)
        self.client.xtrim(self.key, minid=str(now - self.retention_ms), approximate=False)
        self.client.xtrim(self.key, maxlen=self.maxlen, approximate=True)

    def _seal_and_append(self, payload: str, now: int) -> None:
        head = self._head if self._head is not None else self._read_head()
        for _ in range(_TRIES):
            entry = self.sealer.seal(payload, now, _parse_head(head))
            fields: dict[str, str | int] = {
                FIELD: payload,
                "n": entry.number,
                "t": entry.at_ms,
                "p": entry.previous,
                "k": entry.key_id,
                "s": entry.seal,
            }
            new_head = f"{entry.number}:{entry.seal}"
            done, found = self._append(
                keys=[self.key, f"{self.key}:head"],
                args=[head, new_head, *(part for pair in fields.items() for part in pair)],
            )
            if done:
                self._head = new_head
                # A copy outside Redis: a trail cut back to an older state is missing this one.
                log.info("audit entry sealed", extra={"number": entry.number, "seal": entry.seal})
                return
            head = str(found)
        self._head = None
        raise FeatureStoreUnavailableError("the audit trail is busy")

    def _read_head(self) -> str:
        return cast("str | None", self.client.get(f"{self.key}:head")) or ""

    @reachable
    def check(self) -> SealCheck:
        """Follow the seals of every entry kept (FL-105)."""
        # The head first: entries stored during the check come after it and are left out.
        head = _parse_head(self._read_head())
        return self.sealer.check(
            (from_fields(fields, FIELD) for fields in self._oldest_first(head)), head
        )

    def _oldest_first(self, head: tuple[int, str] | None) -> Iterator[dict[str, str]]:
        start = "-"
        while True:
            page = cast(
                "list[tuple[str, dict[str, str] | None]]",
                self.client.xrange(self.key, min=start, count=_PAGE) or [],
            )
            for position, fields in page:
                found = fields or {}
                yield found
                if head is not None and found.get("s") == head[1]:
                    return
                start = f"({position}"
            if len(page) < _PAGE:
                return

    @reachable
    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        if count < 1:
            return []
        return [entry for _, entry in self._read(count, "+") if entry]

    @reachable
    def before(self, count: int, cursor: str | None) -> list[tuple[str, Mapping[str, Any]]]:
        return self._read(count, f"({cursor}" if cursor else "+")

    def _read(self, count: int, newest: str) -> list[tuple[str, Mapping[str, Any]]]:
        entries: list[tuple[str, Mapping[str, Any]]] = []
        for position, fields in self.client.xrevrange(self.key, max=newest, count=count) or []:
            stream_id = str(position)
            entry = json.loads(fields[FIELD]) if fields and FIELD in fields else {}
            if entry:
                millis = int((fields or {}).get("t") or stream_id.split("-", 1)[0])
                entry["at"] = datetime.fromtimestamp(millis / 1000, UTC).isoformat()
            entries.append((stream_id, entry))
        return entries

    def purge(self) -> int:
        """Drop entries past retention now (they are also dropped on every append)."""
        minid = str(self._now_ms() - self.retention_ms)
        return int(self.client.xtrim(self.key, minid=minid, approximate=False))


def _parse_head(head: str) -> tuple[int, str] | None:
    number, _, seal = head.partition(":")
    return (int(number), seal) if number.isdigit() else None
