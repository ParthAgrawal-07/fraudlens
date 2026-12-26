"""Cursor paging over logs, and cases by cursor (FL-88)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.core.cases import CaseStatus, Resolution, open_case, update_case
from fraudlens.core.paging import CHUNK, read_page

NOW = datetime(2026, 12, 25, 12, tzinfo=UTC)


class Log:
    """Entries 0 (oldest) to n - 1, with their number as the cursor."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.reads: list[int] = []

    def read(self, count: int, before: str | None) -> list[tuple[str, Mapping[str, Any]]]:
        self.reads.append(count)
        newest = self.n if before is None else int(before)
        return [(str(i), {"i": i}) for i in range(newest - 1, max(-1, newest - 1 - count), -1)]


def _all(_: Mapping[str, Any]) -> bool:
    return True


def test_pages_cover_the_log_once_and_end() -> None:
    log = Log(25)
    seen: list[int] = []
    cursor, pages = None, 0
    while True:
        page = read_page(log.read, _all, limit=10, scan=1000, cursor=cursor)
        seen += [e["i"] for e in page.entries]
        pages += 1
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == list(range(24, -1, -1))
    assert pages == 3


def test_a_page_that_ends_with_the_log_has_no_cursor() -> None:
    page = read_page(Log(10).read, _all, limit=10, scan=1000)
    assert (len(page.entries), page.next_cursor, page.scanned) == (10, None, 10)
    assert read_page(Log(0).read, _all, limit=10, scan=1000).entries == []


def test_entries_that_arrive_between_pages_do_not_shift_them() -> None:
    log = Log(20)
    first = read_page(log.read, _all, limit=5, scan=1000)
    log.n = 40
    second = read_page(log.read, _all, limit=5, scan=1000, cursor=first.next_cursor)
    assert [e["i"] for e in (*first.entries, *second.entries)] == list(range(19, 9, -1))


def test_a_full_page_stops_reading() -> None:
    log = Log(50_000)
    page = read_page(log.read, _all, limit=50, scan=50_000)
    assert log.reads == [CHUNK]
    assert page.scanned == 50


def test_a_rare_match_is_found_over_several_pages() -> None:
    log = Log(3000)
    first = read_page(log.read, lambda e: e["i"] == 7, limit=5, scan=1200)
    assert (first.entries, first.scanned) == ([], 1200)
    assert first.next_cursor == "1800"
    rest = read_page(log.read, lambda e: e["i"] == 7, limit=5, scan=5000, cursor=first.next_cursor)
    assert [e["i"] for e in rest.entries] == [7]
    assert rest.next_cursor is None
    with pytest.raises(ValueError, match="positive"):
        read_page(log.read, _all, limit=0, scan=1)


def test_the_streams_read_before_a_cursor() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    scores, audit = RedisScoreLog(client, "s"), RedisAuditLog(client, "a")
    for i in range(5):
        scores.record({"transaction_id": i})
        audit.record({"action": "label", "transaction_id": i})
    newest = scores.before(2, None)
    assert [e["transaction_id"] for _, e in newest] == [4, 3]
    assert [e["transaction_id"] for _, e in scores.before(10, newest[-1][0])] == [2, 1, 0]
    trail = audit.before(2, None)
    assert [e["transaction_id"] for _, e in trail] == [4, 3]
    assert trail[0][1]["at"].startswith("20")
    assert [e["transaction_id"] for _, e in audit.before(10, trail[-1][0])] == [2, 1, 0]


def test_cases_page_through_ties_expiry_and_a_status_filter() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisCaseStore(client, "t")
    cases = []
    for i in range(130):  # opened five at a time, at the same instant
        case = store.create(open_case(i, by="a", now=NOW + timedelta(seconds=i // 5)))
        cases.append(case)
        if i % 3 == 0:
            closed = update_case(case, by="a", now=NOW, resolution=Resolution.INCONCLUSIVE)
            store.save(closed)
    client.delete(f"t:case:{cases[60].case_id}")  # a closed case that expired

    def walk(status: CaseStatus | None, limit: int) -> list[int]:
        seen: list[int] = []
        cursor = None
        while True:
            page = store.page(status, limit, cursor)
            assert len(page.cases) <= limit
            seen += [c.transaction_id for c in page.cases]
            cursor = page.next_cursor
            if cursor is None:
                return seen

    everything = walk(None, 7)
    assert len(everything) == len(set(everything)) == 129
    assert [i // 5 for i in everything] == sorted((i // 5 for i in everything), reverse=True)
    assert sorted(walk(CaseStatus.OPEN, 10)) == [i for i in range(130) if i % 3]
    assert client.zcard("t:cases") == 129  # the expired case left the index
