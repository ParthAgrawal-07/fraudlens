"""The score log's index, the case indexes and the shared connection pool (FL-91)."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_connection import connect
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.bootstrap import build_app, build_redis
from fraudlens.config import Settings
from fraudlens.core.cases import CaseStatus, Filters, Resolution, index_lookup, open_case
from fraudlens.core.cases import update_case as change

NOW = datetime(2026, 12, 27, 12, tzinfo=UTC)
Rows = list[tuple[str, Mapping[str, Any]]]


@pytest.fixture
def client() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def _entry(i: int, user: str | None = "u", device: str | None = None) -> dict[str, Any]:
    return {"transaction_id": i, "user_key": user, "device_key": device}


def _ids(rows: Rows | None) -> list[int]:
    assert rows is not None, "the index could not answer"
    return [entry["transaction_id"] for _, entry in rows]


def test_the_index_agrees_with_reading_the_whole_log(client: fakeredis.FakeRedis) -> None:
    log = RedisScoreLog(client, "s", maxlen=60)
    rng = random.Random(7)
    for i in range(200):
        log.record(_entry(i, rng.choice(["ann", "bob", "an", None]), rng.choice(["d1", None])))
    everything = log.before(1000, None)
    assert len(everything) == 60
    for field, value in (("user_key", "ann"), ("user_key", "an"), ("device_key", "d1")):
        wanted = [e["transaction_id"] for _, e in everything if e[field] == value]
        assert _ids(log.matching(field, value, 1000, None)) == wanted
        # page by page, from the cursor each page ends with
        seen: list[int] = []
        cursor = None
        while page := log.matching(field, value, 7, cursor):
            seen += _ids(page)
            cursor = page[-1][0]
        assert seen == wanted
    assert _ids(log.matching("transaction_id", 199, 5, None)) == [199]
    assert log.matching("transaction_id", 3, 5, None) == []  # trimmed long ago
    assert log.matching("user_key", "nobody", 5, None) == []


def test_the_index_holds_no_more_than_the_log(client: fakeredis.FakeRedis) -> None:
    now = [1_000_000]
    log = RedisScoreLog(client, "s", maxlen=10, retention_days=1, now_ms=lambda: now[0])
    for i in range(50):
        log.record(_entry(i, f"user-{i}", "d"))
    assert client.xlen("s") == 10
    assert client.zcard("s:index") == 30
    now[0] = int(time.time() * 1000) + 2 * 86_400_000  # everything is past its retention
    log.record(_entry(50))
    assert client.xlen("s") == 0
    assert client.zcard("s:index") == 0


def test_long_and_odd_keys_are_found(client: fakeredis.FakeRedis) -> None:
    log = RedisScoreLog(client, "s")
    for i, user in enumerate(["a b", "a", "x" * 256, "ключ", "nul\x00l", ":", "(["]):
        log.record(_entry(i, user))
        assert _ids(log.matching("user_key", user, 5, None)) == [i]


def test_entries_of_an_older_version_turn_the_index_off(client: fakeredis.FakeRedis) -> None:
    """During a deploy or after a rollback the log gets entries that are not indexed."""
    log = RedisScoreLog(client, "s", maxlen=5)
    client.xadd("s", {"v": '{"transaction_id": 0, "user_key": "u"}'})
    assert log.matching("user_key", "u", 5, None) is None
    log.record(_entry(1))
    assert log.matching("user_key", "u", 5, None) is None  # entry 0 is still in the log
    for i in range(2, 7):
        log.record(_entry(i))
    assert _ids(log.matching("user_key", "u", 9, None)) == [6, 5, 4, 3, 2]
    client.xadd("s", {"v": '{"transaction_id": 7, "user_key": "u"}'})
    assert log.matching("user_key", "u", 5, None) is None
    log.record(_entry(8))
    assert log.matching("user_key", "u", 5, None) is None


def test_the_rarest_filter_is_looked_up() -> None:
    assert index_lookup(Filters(transaction_id=0, user_key="u")) == ("transaction_id", 0)
    assert index_lookup(Filters(user_key="u", device_key="d")) == ("device_key", "d")
    assert index_lookup(Filters(user_key="u", decision="block")) == ("user_key", "u")
    assert index_lookup(Filters(user_key="", decision="block")) is None


# ---------------------------------------------------------------- cases


def test_open_cases_are_listed_without_reading_the_closed_ones(client: fakeredis.FakeRedis) -> None:
    store = RedisCaseStore(client, "t")
    for i in range(120):
        case = store.create(open_case(i, by="a", now=NOW + timedelta(seconds=i)))
        if i != 3:
            store.save(change(case, by="a", now=NOW, resolution=Resolution.INCONCLUSIVE))
    reads: list[int] = []
    mget = client.mget

    def counting(keys: list[str]) -> Any:
        reads.append(len(keys))
        return mget(keys)

    client.mget = counting  # type: ignore[method-assign, assignment]
    assert [c.transaction_id for c in store.list(CaseStatus.OPEN)] == [3]
    assert reads == [1]


def test_cases_of_an_older_version_are_indexed_on_the_first_list(
    client: fakeredis.FakeRedis,
) -> None:
    store = RedisCaseStore(client, "t")
    cases = [store.create(open_case(i, by="a", now=NOW + timedelta(seconds=i))) for i in range(4)]
    store.save(change(cases[0], by="a", now=NOW, resolution=Resolution.FRAUD))
    client.delete("t:cases:open", "t:cases:investigating", "t:cases:closed")
    assert [c.transaction_id for c in store.list(CaseStatus.OPEN)] == [3, 2, 1]
    assert [c.transaction_id for c in store.list(CaseStatus.CLOSED)] == [0]
    # A case that an older version moved on is filed again where it is found.
    client.zrem("t:cases:closed", cases[0].case_id)
    client.zadd("t:cases:open", {cases[0].case_id: NOW.timestamp()})
    assert [c.transaction_id for c in store.list(CaseStatus.OPEN)] == [3, 2, 1]
    assert [c.transaction_id for c in store.list(CaseStatus.CLOSED)] == [0]


# ---------------------------------------------------------------- the pool


def test_a_pool_waits_for_a_free_connection_and_then_gives_up() -> None:
    pool = connect("redis://localhost:1/0", socket_timeout=0.05, max_connections=2).connection_pool
    made = [pool.make_connection() for _ in range(2)]
    for _ in made:
        pool.pool.get_nowait()  # both are in use
    started = time.monotonic()
    with pytest.raises(RedisConnectionError, match="No connection available"):
        pool.get_connection()
    assert time.monotonic() - started >= 0.05
    threading.Timer(0.01, lambda: pool.pool.put_nowait(None)).start()
    with pytest.raises(RedisConnectionError) as refused:
        pool.get_connection()  # one came free; only the closed port stops it now
    assert "No connection available" not in str(refused.value)
    with pytest.raises(ValueError, match="max_connections"):
        connect("redis://localhost:1/0", max_connections=0)


def test_the_app_opens_one_pool_and_one_for_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from fraudlens import bootstrap  # noqa: PLC0415

    made: list[int] = []

    def counting(url: str, **options: Any) -> Any:
        made.append(options["max_connections"])
        return connect(url, **options)

    monkeypatch.setattr(bootstrap, "connect", counting)
    settings = Settings(redis_max_connections=20, redis_url="redis://localhost:1/0")
    build_app(settings)
    assert made == [20, 5]
    assert build_redis(settings).connection_pool.max_connections == 20
