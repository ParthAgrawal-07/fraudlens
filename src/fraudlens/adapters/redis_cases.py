"""Fraud cases in Redis (FL-75): one JSON string per case and an index by opening time.

``<prefix>:case:<id>`` holds the case; ``<prefix>:cases`` is a sorted set of ids scored
by opening time (newest first on read); ``<prefix>:case-txn:<transaction>`` points at the
transaction's case while it is not closed, so a transaction has at most one open case
(``SET NX``, in one script with the case itself, so a failure in between cannot leave a
transaction pointing at a case that was never stored). Closed cases expire after ``retention_days``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.cases import Case, CaseExistsError, CaseStatus, UnknownCaseError

DAY_S = 86_400

# KEYS: the transaction's pointer, the case, the index. ARGV: case id, case JSON, opened.
_CREATE_SCRIPT = """
if not redis.call('SET', KEYS[1], ARGV[1], 'NX') then return redis.call('GET', KEYS[1]) end
redis.call('SET', KEYS[2], ARGV[2])
redis.call('ZADD', KEYS[3], ARGV[3], ARGV[1])
return ''
"""


class RedisCaseStore:
    """Implements :class:`fraudlens.core.cases.CaseStore`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        retention_days: float = 365,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.retention_s = int(retention_days * DAY_S)
        self.breaker = breaker
        self._create = client.register_script(_CREATE_SCRIPT)

    def _case(self, case_id: str) -> str:
        return f"{self.prefix}:case:{case_id}"

    def _txn(self, transaction_id: int) -> str:
        return f"{self.prefix}:case-txn:{transaction_id}"

    @property
    def _index(self) -> str:
        return f"{self.prefix}:cases"

    @reachable
    def create(self, case: Case) -> Case:
        opened = datetime.fromisoformat(case.opened_at).timestamp()
        existing = self._create(
            keys=[self._txn(case.transaction_id), self._case(case.case_id), self._index],
            args=[case.case_id, json.dumps(case.to_dict()), opened],
        )
        if existing:
            raise CaseExistsError(
                f"transaction {case.transaction_id} already has an open case {existing}"
            )
        return case

    @reachable
    def get(self, case_id: str) -> Case:
        raw = cast("str | None", self.client.get(self._case(case_id)))
        if raw is None:
            raise UnknownCaseError(f"no case {case_id}")
        return Case.from_dict(json.loads(raw))

    @reachable
    def save(self, case: Case) -> None:
        pipe = self.client.pipeline()
        pipe.set(self._case(case.case_id), json.dumps(case.to_dict()))
        if case.status is CaseStatus.CLOSED:
            pipe.delete(self._txn(case.transaction_id))
            pipe.expire(self._case(case.case_id), self.retention_s)
        pipe.execute()

    @reachable
    def list(self, status: CaseStatus | None = None, limit: int = 50) -> Sequence[Case]:
        cases: list[Case] = []
        start = 0
        page = max(limit, 50)
        while len(cases) < limit:
            ids = cast("list[str]", self.client.zrevrange(self._index, start, start + page - 1))
            if not ids:
                break
            start += page
            raws = cast("list[str | None]", self.client.mget([self._case(i) for i in ids]))
            stale = [i for i, raw in zip(ids, raws, strict=True) if raw is None]
            if stale:  # expired closed cases leave their index entry behind
                self.client.zrem(self._index, *stale)
            for raw in raws:
                if raw is None:
                    continue
                case = Case.from_dict(json.loads(raw))
                if status is None or case.status is status:
                    cases.append(case)
                    if len(cases) >= limit:
                        break
        return cases
