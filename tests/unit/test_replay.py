"""FL-19: replay scheduling, the velocity attack and ordering, on a fake clock."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fraudlens.core.replay import (
    ATTACK,
    ATTACK_ID_BASE,
    REPLAY,
    AttackConfig,
    KeyedSequencer,
    Planned,
    Response,
    injected_rows,
    plan,
    run,
    to_body,
    velocity_attack,
)

T0 = datetime(2018, 5, 1, 12, 0, tzinfo=UTC)


def rows(n: int = 20, users: int = 4) -> list[dict[str, Any]]:
    return [
        {
            "transaction_id": 1000 + i,
            "event_time": T0 + timedelta(minutes=i),
            "amount": 50.0 + i,
            "user_key": f"u{i % users}",
            "device_key": f"d{i % users}",
            "merchant_key": "gmail.com",
            "card1": 13926,
            "c1": float("nan") if i == 3 else 1.0,
            "is_fraud": i % 7 == 0,
        }
        for i in range(n)
    ]


class FakeClock:
    """Virtual time: sleeping moves time forward, nothing waits for real."""

    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.t += seconds
        await asyncio.sleep(0)


class FakeTransport:
    """Answers like the API and records the order in which requests reached it."""

    def __init__(self, clock: FakeClock, latency: float = 0.0) -> None:
        self.clock = clock
        self.latency = latency
        self.seen: list[tuple[str, int, float]] = []
        self.scored: set[int] = set()

    async def score(self, body: Mapping[str, Any]) -> Response:
        await asyncio.sleep(0)
        txn = int(body["transaction_id"])
        self.seen.append(("score", txn, self.clock.now()))
        self.scored.add(txn)
        self.clock.t += self.latency
        return Response(
            200,
            {"fraud_probability": 0.9 if txn >= ATTACK_ID_BASE else 0.01, "decision": "approve"},
        )

    async def label(self, body: Mapping[str, Any]) -> Response:
        await asyncio.sleep(0)
        txn = int(body["transaction_id"])
        self.seen.append(("label", txn, self.clock.now()))
        return Response(200 if txn in self.scored else 404, {"recorded": True})


# ---------------------------------------------------------------- scheduling


def test_scores_are_spaced_by_the_rate_and_labels_follow_after_the_delay() -> None:
    schedule = plan(rows(10), rps=5.0, label_delay_seconds=2.0)
    scores = [p for p in schedule if p.kind == "score"]
    labels = [p for p in schedule if p.kind == "label"]
    assert [p.at for p in scores] == pytest.approx([i / 5 for i in range(10)])
    assert len(labels) == 10
    for score, label in zip(scores, labels, strict=True):
        assert label.transaction_id == score.transaction_id
        assert label.at == pytest.approx(score.at + 2.0)
        assert label.body["is_fraud"] == score.is_fraud
    assert [p.at for p in schedule] == sorted(p.at for p in schedule)


def test_rows_without_a_label_get_no_label_request() -> None:
    data = rows(4)
    data[1]["is_fraud"] = None
    schedule = plan(data, rps=1.0, label_delay_seconds=0.0)
    assert [p.transaction_id for p in schedule if p.kind == "label"] == [1000, 1002, 1003]


def test_plan_rejects_unsorted_rows_and_bad_rates() -> None:
    data = rows(3)
    data.reverse()
    with pytest.raises(ValueError, match="sorted"):
        plan(data, rps=1.0, label_delay_seconds=0.0)
    with pytest.raises(ValueError, match="rps"):
        plan(rows(3), rps=0.0, label_delay_seconds=0.0)
    with pytest.raises(ValueError, match="delay"):
        plan(rows(3), rps=1.0, label_delay_seconds=-1.0)


def test_body_carries_iso_time_and_drops_label_nulls_and_non_finite_values() -> None:
    row = rows(4)[3]
    body = to_body(row)
    assert body["event_time"] == row["event_time"].isoformat()
    assert "is_fraud" not in body
    assert "c1" not in body  # NaN
    assert body["card1"] == 13926
    limited = to_body(row, columns=["amount"])
    assert "card1" not in limited
    assert limited["user_key"] == "u3"


# ---------------------------------------------------------------- the velocity attack


def test_velocity_attack_makes_small_fraud_bursts_on_existing_cards_from_new_devices() -> None:
    data = rows(40, users=8)
    config = AttackConfig(start_seconds=0, users=3, per_user=5, minutes=4, max_amount=15)
    anchor = T0 + timedelta(hours=1)
    injected = velocity_attack(data, config, anchor)

    assert len(injected) == 15
    known_users = {r["user_key"] for r in data}
    known_devices = {r["device_key"] for r in data}
    assert all(r["is_fraud"] is True and r["scenario"] == ATTACK for r in injected)
    assert all(r["user_key"] in known_users for r in injected)
    assert all(r["device_key"] not in known_devices for r in injected)
    assert all(1.0 <= r["amount"] <= 15.0 for r in injected)
    assert len({r["transaction_id"] for r in injected}) == 15
    assert min(r["transaction_id"] for r in injected) >= ATTACK_ID_BASE
    for user in {r["user_key"] for r in injected}:
        times = sorted(r["event_time"] for r in injected if r["user_key"] == user)
        assert len(times) == 5
        assert times[0] >= anchor
        assert times[-1] - times[0] <= timedelta(minutes=4)  # many purchases in minutes
    assert [r["event_time"] for r in injected] == sorted(r["event_time"] for r in injected)


def test_velocity_attack_is_reproducible_from_its_seed() -> None:
    data = rows(40, users=8)
    config = AttackConfig(start_seconds=0, users=3, per_user=4)
    first = velocity_attack(data, config, T0)
    assert first == velocity_attack(data, config, T0)
    other = velocity_attack(data, AttackConfig(start_seconds=0, users=3, per_user=4, seed=7), T0)
    assert first != other


def test_attack_starts_at_the_chosen_replay_time_and_keeps_event_time_order() -> None:
    data = rows(30, users=5)
    attack = AttackConfig(start_seconds=4.0, users=2, per_user=3, minutes=1)
    schedule = plan(data, rps=2.0, label_delay_seconds=1.0, attack=attack)
    scores = [p for p in schedule if p.kind == "score"]
    assert len(scores) == 36
    first_attack = next(p for p in scores if p.scenario == ATTACK)
    assert first_attack.at >= 4.0  # nothing injected before the start
    assert all(p.scenario == REPLAY for p in scores if p.at < 4.0)
    times = [p.event_time for p in scores]
    assert times == sorted(times)
    attack_labels = [p for p in schedule if p.kind == "label" and p.scenario == ATTACK]
    assert len(attack_labels) == 6
    assert all(p.body["is_fraud"] is True for p in attack_labels)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_seconds": -1},
        {"start_seconds": 0, "users": 0},
        {"start_seconds": 0, "minutes": 0},
        {"start_seconds": 0, "min_amount": 5, "max_amount": 1},
    ],
)
def test_attack_config_rejects_impossible_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - each case has its own message
        AttackConfig(**kwargs)


# ---------------------------------------------------------------- sending


def test_requests_are_sent_on_schedule_and_labels_after_their_scores() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock)
    schedule = plan(rows(10), rps=4.0, label_delay_seconds=1.0)
    records = asyncio.run(run(schedule, transport, clock=clock, concurrency=4))

    assert len(records) == 20
    assert all(r.status == 200 for r in records)
    sent = {(r.kind, r.transaction_id): r for r in records}
    for p in schedule:
        record = sent[(p.kind, p.transaction_id)]
        assert record.sent_s >= p.at - 1e-9
    order = [(kind, txn) for kind, txn, _ in transport.seen]
    for txn in range(1000, 1010):
        assert order.index(("score", txn)) < order.index(("label", txn))


def test_requests_sharing_a_key_reach_the_api_in_schedule_order() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock, latency=0.5)  # slower than the rate: requests overlap
    data = rows(16, users=2)
    schedule = plan(data, rps=10.0, label_delay_seconds=0.0)
    asyncio.run(run(schedule, transport, clock=clock, concurrency=8))
    scored = [txn for kind, txn, _ in transport.seen if kind == "score"]
    assert scored == [r["transaction_id"] for r in data]  # all share merchant gmail.com


def test_requests_on_different_keys_overlap_up_to_the_concurrency() -> None:
    in_flight = 0
    peak = 0

    class SlowTransport:
        async def score(self, _body: Mapping[str, Any]) -> Response:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return Response(200, {})

        async def label(self, _body: Mapping[str, Any]) -> Response:
            return Response(200, {})

    data = [
        {
            "transaction_id": i,
            "event_time": T0 + timedelta(seconds=i),
            "amount": 1.0,
            "user_key": f"u{i}",
        }
        for i in range(12)
    ]
    schedule = plan(data, rps=1e6, label_delay_seconds=0.0)
    asyncio.run(run(schedule, SlowTransport(), concurrency=3))
    assert peak == 3


def test_failed_and_rejected_requests_are_logged_and_the_replay_goes_on() -> None:
    class FlakyTransport:
        calls = 0

        async def score(self, body: Mapping[str, Any]) -> Response:
            FlakyTransport.calls += 1
            if body["transaction_id"] == 1001:
                raise ConnectionError("reset by peer")
            if body["transaction_id"] == 1002:
                return Response(409, {"title": "Transaction already scored"})
            return Response(
                200, {"fraud_probability": 0.2, "decision": "review", "model_version": "s:1"}
            )

        async def label(self, _body: Mapping[str, Any]) -> Response:
            return Response(200, {})

    clock = FakeClock()
    schedule = plan(rows(4), rps=100.0, label_delay_seconds=0.0)
    records = asyncio.run(run(schedule, FlakyTransport(), clock=clock))
    by_id = {r.transaction_id: r for r in records if r.kind == "score"}
    assert by_id[1001].status == 0
    assert by_id[1001].error is not None
    assert "ConnectionError" in by_id[1001].error
    assert by_id[1002].status == 409
    assert by_id[1002].error == "Transaction already scored"
    assert by_id[1000].fraud_probability == pytest.approx(0.2)
    assert by_id[1000].decision == "review"
    assert by_id[1000].model_version == "s:1"
    assert FlakyTransport.calls == 4


def test_latency_is_measured_on_the_clock() -> None:
    clock = FakeClock()
    transport = FakeTransport(clock, latency=0.025)
    schedule = plan(rows(3), rps=1e6, label_delay_seconds=0.0)
    records = asyncio.run(run(schedule, transport, clock=clock, concurrency=1))
    scores = [r for r in records if r.kind == "score"]
    assert all(r.latency_ms == pytest.approx(25.0, abs=0.01) for r in scores)


def test_sequencer_waits_only_on_the_last_request_of_each_key() -> None:
    async def scenario() -> None:
        seq = KeyedSequencer()
        waits_a, done_a = seq.claim(["user=1", "merchant=m"])
        assert waits_a == []
        waits_b, done_b = seq.claim(["user=2", "merchant=m"])
        assert waits_b == [done_a]
        waits_c, _ = seq.claim(["user=1"])
        assert waits_c == [done_a]
        seq.release(["user=1", "merchant=m"], done_a)
        assert done_a.done()
        waits_d, _ = seq.claim(["merchant=m"])
        assert waits_d == [done_b]

    asyncio.run(scenario())


def test_run_rejects_zero_concurrency() -> None:
    with pytest.raises(ValueError, match="concurrency"):
        asyncio.run(run([], FakeTransport(FakeClock()), concurrency=0))


def test_planned_items_are_frozen() -> None:
    item = plan(rows(1), rps=1.0, label_delay_seconds=0.0)[0]
    assert isinstance(item, Planned)
    with pytest.raises(AttributeError):
        item.at = 5.0  # type: ignore[misc]


# ---------------------------------------------------------------- FL-21


def test_injected_rows_are_the_rows_the_plan_merges() -> None:
    data = rows(30, users=5)
    attack = AttackConfig(start_seconds=4.0, users=2, per_user=3, minutes=1)
    injected = injected_rows(data, rps=2.0, attack=attack)
    schedule = plan(data, rps=2.0, label_delay_seconds=1.0, attack=attack)
    planned = [p.transaction_id for p in schedule if p.kind == "score" and p.scenario == ATTACK]
    assert [r["transaction_id"] for r in injected] == planned
    assert all(r["is_fraud"] is True for r in injected)
    assert injected_rows([], rps=2.0, attack=attack) == []


def test_arm_and_shadow_score_are_logged() -> None:
    class ABTransport:
        async def score(self, _body: Mapping[str, Any]) -> Response:
            return Response(
                200,
                {
                    "fraud_probability": 0.3,
                    "decision": "approve",
                    "model_version": "s:2",
                    "arm": "treatment",
                    "shadow_probability": 0.1,
                },
            )

        async def label(self, _body: Mapping[str, Any]) -> Response:
            return Response(200, {})

    schedule = plan(rows(2), rps=100.0, label_delay_seconds=0.0)
    records = asyncio.run(run(schedule, ABTransport(), clock=FakeClock()))
    scores = [r for r in records if r.kind == "score"]
    labels = [r for r in records if r.kind == "label"]
    assert {r.arm for r in scores} == {"treatment"}
    assert [r.shadow_probability for r in scores] == pytest.approx([0.1, 0.1])
    assert {r.arm for r in labels} == {None}
