"""Dead letters in a capped Redis Stream (FL-101, ADR-0041)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.ports import DeadLetter

DAY_MS = 86_400_000


class RedisDeadLetters:
    """Implements :class:`fraudlens.core.ports.DeadLetters`: the newest ``maxlen`` of the
    last ``retention_days``. An entry holds a customer's keys, so it is not kept for ever."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        maxlen: int = 500,
        retention_days: float = 30,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if maxlen < 1 or retention_days <= 0:
            raise ValueError("maxlen and retention_days must be positive")
        self.client = client
        self.key = f"{prefix.rstrip(':')}:dead-letters"
        self.maxlen = maxlen
        self.retention_ms = int(retention_days * DAY_MS)
        self.breaker = breaker

    @reachable
    def add(self, kind: str, reason: str, entry: Mapping[str, Any]) -> None:
        oldest = str(int(time.time() * 1000) - self.retention_ms)
        # default=str and NaN allowed: whatever made the record fail must not fail here too.
        value = json.dumps(dict(entry), separators=(",", ":"), default=str)
        pipe = self.client.pipeline()
        pipe.xadd(
            self.key,
            {"kind": kind, "reason": reason, "entry": value},
            maxlen=self.maxlen,
            approximate=False,
        )
        pipe.xtrim(self.key, minid=oldest, approximate=False)
        pipe.execute()

    @reachable
    def recent(self, count: int) -> Sequence[DeadLetter]:
        rows = cast(
            "list[tuple[str, dict[str, str]]]", self.client.xrevrange(self.key, count=count) or []
        )
        return [
            DeadLetter(
                id=position,
                kind=fields["kind"],
                reason=fields["reason"],
                at=datetime.fromtimestamp(int(position.split("-")[0]) / 1000, UTC).isoformat(),
                entry=json.loads(fields["entry"]),
            )
            for position, fields in rows
        ]

    @reachable
    def remove(self, letter_id: str) -> None:
        self.client.xdel(self.key, letter_id)
