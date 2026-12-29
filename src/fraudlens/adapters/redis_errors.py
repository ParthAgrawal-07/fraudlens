"""Error groups in Redis (FL-96): one hash per group and an index by when it was last seen.

``<prefix>:error:<fingerprint>`` holds the count and the latest report; ``<prefix>:errors:
server`` and ``:browser`` are the indexes. Each keeps its own ``max_groups``, so a page (or
someone pretending to be one) cannot push the API's own errors out. Groups that are not seen
again expire after ``retention_days``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any, cast, get_args

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.errors import ErrorGroup, ErrorReport, Kind

DAY_S = 86_400
KINDS: tuple[Kind, ...] = get_args(Kind)


class RedisErrorTracker:
    """Implements :class:`fraudlens.core.errors.ErrorTracker`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        max_groups: int = 100,
        retention_days: float = 30,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if max_groups < 1 or retention_days <= 0:
            raise ValueError("max_groups and retention_days must be positive")
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.max_groups = max_groups
        self.ttl_s = int(retention_days * DAY_S)
        self.breaker = breaker

    def _group(self, fingerprint: str) -> str:
        return f"{self.prefix}:error:{fingerprint}"

    def _index(self, kind: str) -> str:
        return f"{self.prefix}:errors:{kind}"

    @reachable
    def record(self, report: ErrorReport) -> None:
        name, index = self._group(report.fingerprint), self._index(report.kind)
        pipe = self.client.pipeline()
        pipe.hsetnx(name, "first_at", report.at)
        pipe.hsetnx(name, "first_build", report.build)
        pipe.hincrby(name, "count", 1)
        fields: Any = asdict(report)
        pipe.hset(name, mapping=fields)
        pipe.expire(name, self.ttl_s)
        pipe.zadd(index, {report.fingerprint: datetime.fromisoformat(report.at).timestamp()})
        pipe.zrange(index, 0, -self.max_groups - 1)
        old = cast("list[str]", pipe.execute()[-1])
        if old:
            pipe = self.client.pipeline()
            pipe.zrem(index, *old)
            pipe.delete(*(self._group(fingerprint) for fingerprint in old))
            pipe.execute()

    @reachable
    def recent(self, limit: int) -> Sequence[ErrorGroup]:
        seen: list[tuple[float, str, str]] = []
        for kind in KINDS:
            rows = self.client.zrevrange(self._index(kind), 0, limit - 1, withscores=True)
            for fingerprint, score in cast("list[tuple[str, float]]", rows):
                seen.append((score, fingerprint, kind))
        seen.sort(reverse=True)
        pipe = self.client.pipeline(transaction=False)
        for _, fingerprint, _ in seen[:limit]:
            pipe.hgetall(self._group(fingerprint))
        groups: list[ErrorGroup] = []
        for (_, fingerprint, index), fields in zip(seen[:limit], pipe.execute(), strict=True):
            if not fields:  # expired; its index entry goes too
                self.client.zrem(self._index(index), fingerprint)
                continue
            stored = dict(fields)
            count, first_at = int(stored.pop("count")), stored.pop("first_at")
            first_build = stored.pop("first_build")
            groups.append(
                ErrorGroup(fingerprint, count, first_at, first_build, ErrorReport(**stored))
            )
        return groups

    @reachable
    def resolve(self, fingerprint: str) -> bool:
        pipe = self.client.pipeline()
        pipe.delete(self._group(fingerprint))
        for kind in KINDS:
            pipe.zrem(self._index(kind), fingerprint)
        return bool(pipe.execute()[0])
