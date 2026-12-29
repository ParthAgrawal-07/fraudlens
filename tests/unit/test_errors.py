"""Error reports: what counts as the same error, and what is kept of it (FL-96)."""

from __future__ import annotations

from dataclasses import replace

import fakeredis
import pytest

from fraudlens.adapters.redis_errors import RedisErrorTracker
from fraudlens.core.access import ApiKey, Role, generate_key
from fraudlens.core.errors import MAX_MESSAGE, MAX_TRACE, ErrorReport, report_exception, scrub

AT = "2026-12-27T09:00:00+00:00"


def _caught(key_id: str) -> ErrorReport:
    try:
        ApiKey(key_id, Role.ADMIN, "0" * 64)
    except ValueError as error:
        return report_exception(error, at=AT, build="abc")
    raise AssertionError


def test_the_same_mistake_with_other_values_is_one_error() -> None:
    first, second = _caught("Alice"), _caught("Bob")
    assert first.message != second.message
    assert first.where == "core/access.py in __post_init__"
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint != replace(first, type="Other").fingerprint
    assert first.fingerprint != replace(first, kind="browser").fingerprint
    nowhere = ErrorReport("browser", "Error", "row 12 is gone", "", AT)
    assert nowhere.fingerprint == replace(nowhere, message="row 7 is gone").fingerprint


def test_keys_do_not_end_up_in_a_report() -> None:
    key = generate_key()
    try:
        raise RuntimeError(f"bad header {key}")
    except RuntimeError as error:
        report = report_exception(error, at=AT)
    assert key not in report.message + report.trace
    assert "flk_[removed]" in report.message
    assert scrub("whsec_abc/+= fls_x-y") == "whsec_[removed] fls_[removed]"


def test_a_long_report_keeps_its_end() -> None:
    try:
        raise RuntimeError("x" * 9000 + "end")
    except RuntimeError as error:
        report = report_exception(error, at=AT)
    assert len(report.trace) == MAX_TRACE
    assert report.trace.rstrip().endswith("end")
    assert len(report.message) == MAX_MESSAGE


def _report(i: int, kind: str = "server") -> ErrorReport:
    at = f"2026-12-27T09:{i:02d}:00+00:00"
    return ErrorReport(kind, f"E{i}", "m", "w", at, "t", "/p", f"r{i}", f"b{i}")  # type: ignore[arg-type]


def test_errors_are_counted_together_and_can_be_resolved() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    tracker = RedisErrorTracker(client, "t", retention_days=1)
    tracker.record(_report(1))
    tracker.record(_report(2))
    tracker.record(replace(_report(1), at="2026-12-27T10:00:00+00:00", build="b9", message="new"))
    newest, other = tracker.recent(10)
    assert (newest.count, newest.first_build, newest.latest.build) == (2, "b1", "b9")
    assert (newest.first_at, newest.latest.message) == (_report(1).at, "new")
    assert other.latest == _report(2)
    assert [g.fingerprint for g in tracker.recent(1)] == [newest.fingerprint]
    assert 0 < client.ttl(f"t:error:{newest.fingerprint}") <= 86_400
    assert tracker.resolve(newest.fingerprint)
    assert not tracker.resolve(newest.fingerprint)
    assert [g.latest.type for g in tracker.recent(10)] == ["E2"]
    client.delete(f"t:error:{other.fingerprint}")  # as if it expired
    assert tracker.recent(10) == []
    assert client.zcard("t:errors:server") == 0


def test_a_flood_from_the_pages_cannot_push_out_the_apis_errors() -> None:
    client = fakeredis.FakeRedis(decode_responses=True)
    tracker = RedisErrorTracker(client, "t", max_groups=5)
    tracker.record(_report(0))
    for i in range(1, 30):
        tracker.record(_report(i, "browser"))
    groups = tracker.recent(100)
    assert [g.latest.type for g in groups] == ["E29", "E28", "E27", "E26", "E25", "E0"]
    assert len(client.keys("t:error:*")) == 6
    with pytest.raises(ValueError, match="positive"):
        RedisErrorTracker(client, max_groups=0)
