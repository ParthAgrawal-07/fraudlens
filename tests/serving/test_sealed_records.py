"""A sealed audit trail and encrypted case notes (FL-105)."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import fakeredis
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fraudlens.adapters.aes_text import AesText, new_key
from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_audit_log, build_case_store
from fraudlens.config import Settings
from fraudlens.core.cases import open_case, update_case
from fraudlens.core.idempotency import Reservation, StoredResponse
from fraudlens.core.seal import START, Sealer
from tests.serving.conftest import ServiceFactory

KEY = "k" * 32
NOW = datetime(2026, 12, 29, tzinfo=UTC)
NOTE = "The cardholder, 555-0100, did not make this payment."
Redis = fakeredis.FakeRedis


@pytest.fixture
def redis() -> Redis:
    return fakeredis.FakeRedis(decode_responses=True)


def _trail(redis: Redis, entries: int = 5, key: str = KEY) -> RedisAuditLog:
    log = RedisAuditLog(redis, "audit", sealer=Sealer.parse(key))
    for i in range(entries):
        log.record({"action": "label", "actor": "alice", "transaction_id": i})
    return log


def test_an_untouched_trail_is_intact(redis: Redis) -> None:
    log = _trail(redis)
    found = log.check()
    assert (found.entries, found.sealed, found.keyed, found.problem) == (5, 5, 5, None)
    assert found.newest is not None
    assert found.newest.number == 5
    assert [e["transaction_id"] for e in log.recent(2)] == [4, 3]
    # Another instance goes on from the same place.
    _trail(redis, entries=2)
    assert log.check().problem is None
    log.record({"action": "label"})  # the first one had not seen those two
    assert log.check().sealed == 8


def _change(redis: Redis) -> None:
    rows = redis.xrange("audit")
    redis.delete("audit")
    for i, (position, fields) in enumerate(rows):
        body = fields["v"].replace("alice", "mallory") if i == 2 else fields["v"]
        redis.xadd("audit", {**fields, "v": body}, id=position)


def _remove(redis: Redis) -> None:
    redis.xdel("audit", redis.xrange("audit")[2][0])


def _cut(redis: Redis) -> None:
    redis.xdel("audit", redis.xrange("audit")[-1][0])


def _add(redis: Redis) -> None:
    redis.xadd("audit", {"v": '{"action": "label", "actor": "bob"}'})


def _retime(redis: Redis) -> None:
    rows = redis.xrange("audit")
    redis.delete("audit")
    for i, (position, fields) in enumerate(rows):
        redis.xadd("audit", {**fields, "t": "1"} if i == 1 else fields, id=position)


def _forge(redis: Redis) -> None:
    """A whole new chain, by someone who knows how it works but not the key."""
    redis.delete("audit", "audit:head")
    _trail(redis, entries=5, key="x" * 32)


@pytest.mark.parametrize(
    ("tamper", "problem"),
    [
        (_change, "entry 3 was changed"),
        (_remove, "missing or moved after number 2"),
        (_cut, "newest entries are missing"),
        (_add, "no seal"),
        (_retime, "entry 2 was changed"),
        (_forge, "a key that is not configured"),
    ],
)
def test_tampering_shows(redis: Redis, tamper: Callable[[Redis], None], problem: str) -> None:
    log = _trail(redis)
    tamper(redis)
    if tamper is _add:  # the check stops at the newest sealed entry, so seal one more
        log.record({"action": "label"})
    assert problem in (log.check().problem or "")


def test_what_retention_drops_is_no_problem(redis: Redis) -> None:
    redis.xadd("audit", {"v": '{"action": "old"}'}, id="1-0")  # from before the seals
    log = _trail(redis)
    assert (log.check().entries, log.check().sealed, log.check().problem) == (5, 5, None)
    redis.xtrim("audit", maxlen=3, approximate=False)
    assert (log.check().entries, log.check().problem) == (3, None)
    redis.flushall()  # the free Redis restarts: a new trail begins
    assert log.check().problem is None
    log.record({"action": "label"})
    assert log.check().problem is None


def test_a_key_can_be_added_and_changed_but_not_dropped(redis: Redis) -> None:
    _trail(redis, entries=2, key="")
    _trail(redis, entries=2, key=KEY)
    both = _trail(redis, entries=2, key=f"{'n' * 32},{KEY}")
    found = both.check()
    assert (found.sealed, found.keyed, found.problem) == (6, 4, None)
    _trail(redis, entries=1, key="")
    assert "without the key" in (both.check().problem or "")
    with pytest.raises(ValueError, match="32 characters"):
        Sealer.parse("short")


def test_writers_at_the_same_moment_make_one_chain(redis: Redis) -> None:
    logs = [_trail(redis, entries=0) for _ in range(3)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda i: logs[i % 3].record({"n": i}), range(60)))
    found = logs[0].check()
    assert (found.sealed, found.problem) == (60, None)
    first = Sealer.parse(KEY).seal("{}", 0, None)
    assert (first.number, first.previous) == (1, START)


def test_an_admin_can_check_the_trail(make_service: ServiceFactory, redis: Redis) -> None:
    log = _trail(redis, entries=3)
    with TestClient(create_app(make_service, audit=log)) as client:
        found = client.get("/v1/audit/check").json()
        assert (found["intact"], found["newest"], found["problem"]) == (True, 3, None)
        _change(redis)
        found = client.get("/v1/audit/check").json()
        assert (found["intact"], found["problem"]) == (False, "entry 3 was changed")
    with TestClient(create_app(make_service)) as client:
        assert client.get("/v1/audit/check").json()["enabled"] is False


# ------------------------------------------------------------------ encrypted notes


def _store(redis: Redis, *keys: str) -> RedisCaseStore:
    return RedisCaseStore(redis, "t", cipher=AesText.parse(",".join(keys)))


def test_notes_are_not_readable_in_redis(redis: Redis) -> None:
    key = new_key()
    store = _store(redis, key)
    case = store.create(open_case(1, by="alice", now=NOW, note=NOTE))
    assert "555-0100" not in str(redis.get(f"t:case:{case.case_id}"))
    assert store.get(case.case_id) == case
    assert store.page().cases == [case]
    # A note moved to another case does not open there.
    other = store.create(open_case(2, by="alice", now=NOW, note="other"))
    stored = json.loads(str(redis.get(f"t:case:{case.case_id}")))["notes"]
    moved = json.loads(str(redis.get(f"t:case:{other.case_id}"))) | {"notes": stored}
    redis.set(f"t:case:{other.case_id}", json.dumps(moved))
    assert store.get(other.case_id).notes[0].text.startswith("enc:1:")


def test_encryption_can_be_turned_on_changed_and_off(redis: Redis) -> None:
    old, new = new_key(), new_key()
    plain = RedisCaseStore(redis, "t")
    case = plain.create(open_case(1, by="alice", now=NOW, note="before"))
    first = _store(redis, old)
    assert first.get(case.case_id).notes[0].text == "before"
    first.save(update_case(first.get(case.case_id), by="alice", now=NOW, note=NOTE))

    # Without the key the notes cannot be read, but adding one loses nothing.
    assert plain.get(case.case_id).notes[1].text.startswith("enc:1:")
    plain.save(update_case(plain.get(case.case_id), by="alice", now=NOW, note="without"))
    wrong = _store(redis, new)
    wrong.save(update_case(wrong.get(case.case_id), by="alice", now=NOW, note="new key"))
    both = _store(redis, new, old)
    texts = [note.text for note in both.get(case.case_id).notes]
    assert texts == ["before", NOTE, "without", "new key"]


def test_a_kept_answer_is_encrypted_too(redis: Redis) -> None:
    store = RedisIdempotencyStore(redis, "t", cipher=AesText.parse(new_key()))
    held = store.begin("k", "hash")
    assert isinstance(held, Reservation)
    answer = StoredResponse(200, json.dumps({"notes": [NOTE]}))
    store.complete(held, answer)
    assert "555-0100" not in str(redis.get("t:idem:k"))
    assert store.begin("k", "hash") == answer


def test_the_settings_are_checked_at_start(redis: Redis) -> None:
    assert AesText.parse("") is None
    for bad in ("not base64!", base64.b64encode(b"short").decode()):
        with pytest.raises(ValueError, match="FRAUDLENS_DATA_KEYS"):
            AesText.parse(bad)
    key = new_key()
    settings = Settings(data_keys=SecretStr(key), audit_keys=SecretStr(KEY))
    assert key not in repr(settings)
    assert build_case_store(settings, client=redis).cipher is not None
    assert build_audit_log(settings, client=redis).sealer.key_id
    assert build_case_store(Settings(), client=redis).cipher is None
