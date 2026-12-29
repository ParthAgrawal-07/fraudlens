"""Fraud cases in Redis (FL-75): one JSON string per case and indexes by opening time.

``<prefix>:case:<id>`` holds the case; ``<prefix>:cases`` is a sorted set of ids scored
by opening time (newest first on read), and ``<prefix>:cases:<status>`` the same for one
status (FL-91), so listing the open cases does not read every closed one.
``<prefix>:case-txn:<transaction>`` points at the transaction's case while it is not closed,
so a transaction has at most one open case (``SET NX``, in one script with the case itself,
so a failure in between cannot leave a transaction pointing at a case that was never
stored). Closed cases expire after ``retention_days``. With a ``cipher`` (FL-105) the text of
the notes is encrypted before it leaves the process.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from itertools import batched
from typing import cast

from redis import Redis
from redis.client import Pipeline

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.cases import (
    Case,
    CaseExistsError,
    CasePage,
    CaseStatus,
    UnknownCaseError,
)
from fraudlens.core.ports import TextCipher

DAY_S = 86_400

# KEYS: the transaction's pointer, the case, its indexes. ARGV: case id, case JSON, opened.
_CREATE_SCRIPT = """
if not redis.call('SET', KEYS[1], ARGV[1], 'NX') then return redis.call('GET', KEYS[1]) end
redis.call('SET', KEYS[2], ARGV[2])
redis.call('ZADD', KEYS[3], ARGV[3], ARGV[1])
redis.call('ZADD', KEYS[4], ARGV[3], ARGV[1])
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
        cipher: TextCipher | None = None,
    ) -> None:
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.retention_s = int(retention_days * DAY_S)
        self.breaker = breaker
        self.cipher = cipher
        self._create = client.register_script(_CREATE_SCRIPT)

    def _dump(self, case: Case) -> str:
        """The case as it is stored: its notes, the one free text, encrypted (FL-105)."""
        data = case.to_dict()
        if self.cipher is not None:
            for note in data["notes"]:
                note["text"] = self.cipher.seal(note["text"], case.case_id)
        return json.dumps(data)

    def _load(self, raw: str | bytes) -> Case:
        data = json.loads(raw)
        if self.cipher is not None:
            for note in data.get("notes", ()):
                note["text"] = self.cipher.open(note["text"], data["case_id"])
        return Case.from_dict(data)

    def _case(self, case_id: str) -> str:
        return f"{self.prefix}:case:{case_id}"

    def _txn(self, transaction_id: int) -> str:
        return f"{self.prefix}:case-txn:{transaction_id}"

    @property
    def _index(self) -> str:
        return f"{self.prefix}:cases"

    def _of(self, status: CaseStatus) -> str:
        return f"{self._index}:{status.value}"

    @reachable
    def create(self, case: Case) -> Case:
        opened = datetime.fromisoformat(case.opened_at).timestamp()
        existing = self._create(
            keys=[
                self._txn(case.transaction_id),
                self._case(case.case_id),
                self._index,
                self._of(case.status),
            ],
            args=[case.case_id, self._dump(case), opened],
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
        return self._load(raw)

    @reachable
    def save(self, case: Case) -> None:
        pipe = self.client.pipeline()
        pipe.set(self._case(case.case_id), self._dump(case))
        self._file(pipe, case)
        if case.status is CaseStatus.CLOSED:
            pipe.delete(self._txn(case.transaction_id))
            pipe.expire(self._case(case.case_id), self.retention_s)
        pipe.execute()

    def _file(self, pipe: Pipeline, case: Case) -> None:
        """Put the case in the index of its status and take it out of the others."""
        opened = datetime.fromisoformat(case.opened_at).timestamp()
        for status in CaseStatus:
            if status is case.status:
                pipe.zadd(self._of(status), {case.case_id: opened})
            else:
                pipe.zrem(self._of(status), case.case_id)

    def _complete(self) -> bool:
        """Whether the status indexes hold every case: not after an upgrade or a rollback,
        when an older version wrote cases without them."""
        pipe = self.client.pipeline()
        for key in (self._index, *(self._of(status) for status in CaseStatus)):
            pipe.zcard(key)
        total, *parts = pipe.execute()
        return bool(total == sum(parts))

    def _reindex(self) -> None:
        everything = cast("list[str]", self.client.zrange(self._index, 0, -1))
        for ids in batched(everything, 500):
            pipe = self.client.pipeline()
            raws = self.client.mget([self._case(i) for i in ids])
            for case_id, raw in zip(ids, raws, strict=True):
                if raw is None:
                    self._forget(pipe, case_id)
                else:
                    self._file(pipe, self._load(raw))
            pipe.execute()

    def _forget(self, pipe: Pipeline, *case_ids: str) -> None:
        for key in (self._index, *(self._of(status) for status in CaseStatus)):
            pipe.zrem(key, *case_ids)

    def list(self, status: CaseStatus | None = None, limit: int = 50) -> Sequence[Case]:
        """The first page's cases."""
        return self.page(status, limit).cases

    @reachable
    def page(
        self, status: CaseStatus | None = None, limit: int = 50, cursor: str | None = None
    ) -> CasePage:
        """FL-88: the cursor is the last case's opening time and id, so a case opened between
        two pages moves nothing."""
        newest, seen = _parse_cursor(cursor)
        index = self._index if status is None else self._of(status)
        if status is not None and not self._complete():
            self._reindex()
        found: list[tuple[str, Case]] = []
        start = 0
        size = max(limit + 1, 50)
        while True:
            rows = cast(
                "list[tuple[str, float]]",
                self.client.zrevrangebyscore(
                    index, newest, "-inf", start=start, num=size, withscores=True
                ),
            )
            start += len(rows)
            # Cases opened at the same instant are in reverse id order.
            ids = [(i, s) for i, s in rows if seen is None or (s, i) < seen]
            raws = self.client.mget([self._case(i) for i, _ in ids]) if ids else []
            stale = [i for (i, _), raw in zip(ids, raws, strict=True) if raw is None]
            moved: list[Case] = []
            for (case_id, opened), raw in zip(ids, raws, strict=True):
                if raw is None:
                    continue
                case = self._load(raw)
                if status is None or case.status is status:
                    found.append((f"{opened!r}:{case_id}", case))
                else:
                    moved.append(case)
            # Expired closed cases leave their index entries behind, and a case an older
            # version closed is still in the index of its former status.
            if stale or moved:
                pipe = self.client.pipeline()
                if stale:
                    self._forget(pipe, *stale)
                for case in moved:
                    self._file(pipe, case)
                pipe.execute()
                start -= len(stale) + len(moved)
            if len(found) > limit:
                return CasePage([case for _, case in found[:limit]], found[limit - 1][0])
            if len(rows) < size:
                return CasePage([case for _, case in found], None)


def _parse_cursor(cursor: str | None) -> tuple[str | float, tuple[float, str] | None]:
    if cursor is None:
        return "+inf", None
    opened, _, case_id = cursor.partition(":")
    return float(opened), (float(opened), case_id)
