"""Audit trail in a Redis Stream with age-based retention (FL-73, ADR-0024).

Each entry is one ``XADD`` of a JSON field. The stream id carries the time Redis stored it
(milliseconds), so retention is ``MINID``: every append drops entries older than
``retention_days``, and ``MAXLEN ~`` caps the count as a second bound.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker

FIELD = "v"
DAY_MS = 86_400_000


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
    ) -> None:
        if retention_days <= 0 or maxlen < 1:
            raise ValueError("retention_days and maxlen must be positive")
        self.client = client
        self.key = key
        self.retention_ms = int(retention_days * DAY_MS)
        self.maxlen = maxlen
        self._now_ms = now_ms
        self.breaker = breaker

    @reachable
    def record(self, entry: Mapping[str, Any]) -> None:
        now = self._now_ms()
        payload = json.dumps(dict(entry), separators=(",", ":"), allow_nan=False, default=str)
        self.client.xadd(self.key, {FIELD: payload})
        self.client.xtrim(self.key, minid=str(now - self.retention_ms), approximate=False)
        self.client.xtrim(self.key, maxlen=self.maxlen, approximate=True)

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
                millis = int(stream_id.split("-", 1)[0])
                entry["at"] = datetime.fromtimestamp(millis / 1000, UTC).isoformat()
            entries.append((stream_id, entry))
        return entries

    def purge(self) -> int:
        """Drop entries past retention now (they are also dropped on every append)."""
        minid = str(self._now_ms() - self.retention_ms)
        return int(self.client.xtrim(self.key, minid=minid, approximate=False))
