"""Score log in a Redis Stream, capped at about ``maxlen`` entries (FL-20).

Each scored transaction is one ``XADD`` of a single JSON field, with ``MAXLEN ~`` so Redis
trims whole macro-nodes cheaply instead of exactly. The drift job reads the newest entries
with ``XREVRANGE``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from redis import Redis

from fraudlens.adapters.redis_connection import connect, reachable
from fraudlens.core.breaker import CircuitBreaker

FIELD = "v"


class RedisScoreLog:
    """Implements :class:`fraudlens.core.ports.ScoreLog` on a Redis Stream."""

    def __init__(
        self,
        client: Redis,
        key: str = "fraudlens:scores",
        maxlen: int = 50_000,
        *,
        retention_days: float = 0,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if maxlen < 1:
            msg = "maxlen must be at least 1"
            raise ValueError(msg)
        if retention_days < 0:
            raise ValueError("retention_days must be at least 0 (0 keeps by count only)")
        self.client = client
        self.key = key
        self.maxlen = maxlen
        # FL-73: entries older than this are dropped on append (0: count cap only).
        self.retention_ms = int(retention_days * 86_400_000)
        self._now_ms = now_ms
        self.breaker = breaker

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        key: str = "fraudlens:scores",
        maxlen: int = 50_000,
        socket_timeout: float | None = None,
        retention_days: float = 0,
        breaker: CircuitBreaker | None = None,
    ) -> RedisScoreLog:
        client = connect(url, socket_timeout=socket_timeout)
        return cls(client, key=key, maxlen=maxlen, retention_days=retention_days, breaker=breaker)

    @reachable
    def record(self, entry: Mapping[str, Any]) -> None:
        payload = json.dumps(entry, separators=(",", ":"), allow_nan=False, default=str)
        if not self.retention_ms:
            self.client.xadd(self.key, {FIELD: payload}, maxlen=self.maxlen, approximate=True)
            return
        now = self._now_ms()
        pipe = self.client.pipeline(transaction=False)
        pipe.xadd(self.key, {FIELD: payload}, maxlen=self.maxlen, approximate=True)
        pipe.xtrim(self.key, minid=str(now - self.retention_ms), approximate=False)
        pipe.execute()

    @reachable
    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        if count < 1:
            return []
        rows = self.client.xrevrange(self.key, count=count) or []
        entries: list[Mapping[str, Any]] = []
        for _, fields in reversed(rows):
            if fields and FIELD in fields:
                entries.append(json.loads(fields[FIELD]))
        return entries

    @reachable
    def before(self, count: int, cursor: str | None) -> list[tuple[str, Mapping[str, Any]]]:
        rows = self.client.xrevrange(self.key, max=f"({cursor}" if cursor else "+", count=count)
        return [
            (str(position), json.loads(fields[FIELD]) if fields and FIELD in fields else {})
            for position, fields in rows or []
        ]

    def clear(self) -> None:
        self.client.delete(self.key)
