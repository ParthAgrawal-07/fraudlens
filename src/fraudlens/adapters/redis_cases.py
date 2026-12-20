"""Fraud cases in Redis (FL-75): one JSON string per case and an index by opening time.

``<prefix>:case:<id>`` holds the case; ``<prefix>:cases`` is a sorted set of ids scored
by opening time (newest first on read); ``<prefix>:case-txn:<transaction>`` points at the
transaction's case while it is not closed, so a transaction has at most one open case
(``SET NX``). Closed cases expire after ``retention_days``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import cast

from redis import Redis

from fraudlens.core.cases import Case, CaseExistsError, CaseStatus, UnknownCaseError

DAY_S = 86_400


class RedisCaseStore:
    """Implements :class:`fraudlens.core.cases.CaseStore`."""

    def __init__(
        self, client: Redis, prefix: str = "fraudlens:v2", *, retention_days: float = 365
    ) -> None:
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.retention_s = int(retention_days * DAY_S)

    def _case(self, case_id: str) -> str:
        return f"{self.prefix}:case:{case_id}"

    def _txn(self, transaction_id: int) -> str:
        return f"{self.prefix}:case-txn:{transaction_id}"

    @property
    def _index(self) -> str:
        return f"{self.prefix}:cases"

    def create(self, case: Case) -> Case:
        if not self.client.set(self._txn(case.transaction_id), case.case_id, nx=True):
            existing = cast("str | None", self.client.get(self._txn(case.transaction_id)))
            raise CaseExistsError(
                f"transaction {case.transaction_id} already has an open case {existing}"
            )
        opened = datetime.fromisoformat(case.opened_at).timestamp()
        pipe = self.client.pipeline()
        pipe.set(self._case(case.case_id), json.dumps(case.to_dict()))
        pipe.zadd(self._index, {case.case_id: opened})
        pipe.execute()
        return case

    def get(self, case_id: str) -> Case:
        raw = cast("str | None", self.client.get(self._case(case_id)))
        if raw is None:
            raise UnknownCaseError(f"no case {case_id}")
        return Case.from_dict(json.loads(raw))

    def save(self, case: Case) -> None:
        pipe = self.client.pipeline()
        pipe.set(self._case(case.case_id), json.dumps(case.to_dict()))
        if case.status is CaseStatus.CLOSED:
            pipe.delete(self._txn(case.transaction_id))
            pipe.expire(self._case(case.case_id), self.retention_s)
        pipe.execute()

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
