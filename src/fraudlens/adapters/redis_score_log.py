"""Score log in a Redis Stream, capped at about ``maxlen`` entries (FL-20).

Each scored transaction is one ``XADD`` of a single JSON field, with ``MAXLEN ~`` so Redis
trims whole macro-nodes cheaply instead of exactly. The drift job reads the newest entries
with ``XREVRANGE``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from redis import Redis

FIELD = "v"


class RedisScoreLog:
    """Implements :class:`fraudlens.core.ports.ScoreLog` on a Redis Stream."""

    def __init__(self, client: Redis, key: str = "fraudlens:scores", maxlen: int = 50_000) -> None:
        if maxlen < 1:
            msg = "maxlen must be at least 1"
            raise ValueError(msg)
        self.client = client
        self.key = key
        self.maxlen = maxlen

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        key: str = "fraudlens:scores",
        maxlen: int = 50_000,
        socket_timeout: float | None = None,
    ) -> RedisScoreLog:
        client = Redis.from_url(url, decode_responses=True, socket_timeout=socket_timeout)
        return cls(client, key=key, maxlen=maxlen)

    def record(self, entry: Mapping[str, Any]) -> None:
        payload = json.dumps(entry, separators=(",", ":"), allow_nan=False, default=str)
        self.client.xadd(self.key, {FIELD: payload}, maxlen=self.maxlen, approximate=True)

    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        if count < 1:
            return []
        rows = self.client.xrevrange(self.key, count=count) or []
        entries: list[Mapping[str, Any]] = []
        for _, fields in reversed(rows):
            if fields and FIELD in fields:
                entries.append(json.loads(fields[FIELD]))
        return entries

    def clear(self) -> None:
        self.client.delete(self.key)
