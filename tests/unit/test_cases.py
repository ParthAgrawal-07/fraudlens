"""Cases, search and trends (FL-75)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest

from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.core.cases import (
    CaseExistsError,
    CaseStateError,
    CaseStatus,
    Filters,
    Resolution,
    UnknownCaseError,
    open_case,
    search,
    trends,
    update_case,
)

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)


def _entry(i: int, **extra: Any) -> dict[str, Any]:
    return {
        "transaction_id": i,
        "event_time": (NOW - timedelta(minutes=10 * (20 - i))).isoformat(),
        "fraud_probability": i / 20,
        "decision": "block" if i >= 18 else "review" if i >= 15 else "approve",
        "user_key": f"u{i % 3}",
        "device_key": "d1",
        **extra,
    }


ENTRIES = [_entry(i) for i in range(20)]


def test_search_filters_newest_first() -> None:
    found = search(ENTRIES, Filters(user_key="u0", min_probability=0.3))
    assert [e["transaction_id"] for e in found] == [18, 15, 12, 9, 6]
    assert [e["transaction_id"] for e in search(ENTRIES, Filters(decision="block"))] == [19, 18]
    assert search(ENTRIES, Filters(transaction_id=7))[0]["transaction_id"] == 7
    assert len(search(ENTRIES, Filters(limit=3))) == 3
    since = search(ENTRIES, Filters(since=NOW - timedelta(minutes=25)))
    assert [e["transaction_id"] for e in since] == [19, 18]


def test_trends_bucket_decisions_and_mean_risk() -> None:
    buckets = trends(ENTRIES, now=NOW, hours=1, bucket_minutes=30)
    assert len(buckets) == 2
    assert sum(b.total for b in buckets) == 6  # minutes -60 (excluded edge) .. -10
    assert buckets[-1].block == 2
    assert buckets[-1].mean_probability == pytest.approx((17 + 18 + 19) / 3 / 20)
    with pytest.raises(ValueError, match="positive"):
        trends(ENTRIES, now=NOW, hours=0)


def test_case_lifecycle_rules() -> None:
    case = open_case(7, by="alice", now=NOW, scored=ENTRIES[7], note="odd device")
    assert case.status is CaseStatus.OPEN
    assert case.fraud_probability == pytest.approx(0.35)
    assert case.notes[0].text == "odd device"
    assigned = update_case(case, by="alice", now=NOW, assignee="bob")
    assert assigned.status is CaseStatus.INVESTIGATING
    with pytest.raises(CaseStateError, match="needs a resolution"):
        update_case(assigned, by="bob", now=NOW, status=CaseStatus.CLOSED)
    closed = update_case(assigned, by="bob", now=NOW, resolution=Resolution.FRAUD, note="confirmed")
    assert (closed.status, closed.resolution) == (CaseStatus.CLOSED, Resolution.FRAUD)
    assert [n.by for n in closed.notes] == ["alice", "bob"]
    with pytest.raises(CaseStateError, match="closed"):
        update_case(closed, by="bob", now=NOW, note="again")
    with pytest.raises(CaseStateError, match="at most"):
        open_case(1, by="a", now=NOW, note="x" * 3000)


def test_redis_store_keeps_one_open_case_per_transaction() -> None:
    store = RedisCaseStore(fakeredis.FakeRedis(decode_responses=True), "t", retention_days=1)
    first = store.create(open_case(7, by="a", now=NOW))
    with pytest.raises(CaseExistsError, match="already has an open case"):
        store.create(open_case(7, by="b", now=NOW))
    second = store.create(open_case(8, by="a", now=NOW + timedelta(minutes=1)))
    assert [c.case_id for c in store.list()] == [second.case_id, first.case_id]
    closed = update_case(first, by="a", now=NOW, resolution=Resolution.INCONCLUSIVE)
    store.save(closed)
    assert store.get(first.case_id) == closed
    assert [c.case_id for c in store.list(CaseStatus.OPEN)] == [second.case_id]
    store.create(open_case(7, by="a", now=NOW))  # closed: the transaction may get a new case
    assert store.client.ttl(f"t:case:{first.case_id}") > 0
    store.client.delete(f"t:case:{first.case_id}")  # as if it expired
    assert first.case_id not in [c.case_id for c in store.list()]
    with pytest.raises(UnknownCaseError):
        store.get(first.case_id)
