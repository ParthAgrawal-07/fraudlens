"""Replay test-period traffic into the scoring API, with optional drift injection (FL-19).

The pieces here are pure and run on any clock, so the scheduling is testable with a fake
one; ``scripts/replay.py`` (``make replay``) wires them to httpx and Parquet.

* :func:`plan` turns time-ordered transactions into a schedule: score ``i`` is sent
  ``i / rps`` seconds after the start, and its label ``label_delay`` seconds after that.
* :func:`velocity_attack` makes the injected scenario: from a chosen point in the replay,
  a few cards (existing users) suddenly make many small purchases within minutes, each
  from a device the system has never seen. Every injected transaction is fraud.
* :class:`KeyedSequencer` keeps requests that share an entity key in schedule order. The
  online feature store rejects an event older than an entity's last one (409), so two
  transactions of one user (or one merchant) must not overtake each other in flight.
* :func:`run` sends the schedule with bounded concurrency and returns one
  :class:`ReplayRecord` per request: what was sent, when, how long it took and the answer.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

from fraudlens.core.splits import EVENT_TIME

#: Scenario names accepted by ``--scenario``.
SCENARIOS = ("none", "velocity_attack")
#: Tag of the injected transactions in the run log (normal traffic is ``replay``).
ATTACK = "velocity_attack"
REPLAY = "replay"
#: Ids of injected transactions start here, far above any IEEE-CIS id.
ATTACK_ID_BASE = 9_000_000_000_000
#: Entity keys a transaction carries; requests sharing any of them are kept in order.
ENTITY_KEYS = ("user_key", "product_key", "device_key", "address_key", "merchant_key")
#: Columns that are never sent as model inputs.
NOT_SENT = frozenset({"transaction_id", EVENT_TIME, "event_seconds", "is_fraud"})

Kind = Literal["score", "label"]


@dataclass(frozen=True)
class AttackConfig:
    """The velocity attack: ``users`` cards each make ``per_user`` small purchases.

    ``start_seconds`` is the replay time (seconds after the first request) from which the
    attack is mixed in. Each card's purchases are spread over ``minutes`` of event time and
    cost between ``min_amount`` and ``max_amount`` dollars.
    """

    start_seconds: float
    users: int = 25
    per_user: int = 12
    minutes: float = 10.0
    min_amount: float = 1.0
    max_amount: float = 20.0
    seed: int = 42
    id_offset: int = 0

    def __post_init__(self) -> None:
        if self.start_seconds < 0:
            msg = "the attack cannot start before the replay"
            raise ValueError(msg)
        if self.users < 1 or self.per_user < 1:
            msg = "the attack needs at least one user and one transaction per user"
            raise ValueError(msg)
        if self.minutes <= 0:
            msg = "minutes must be positive"
            raise ValueError(msg)
        if not 0 < self.min_amount <= self.max_amount:
            msg = "amounts must satisfy 0 < min_amount <= max_amount"
            raise ValueError(msg)


@dataclass(frozen=True)
class Planned:
    """One request of the schedule."""

    at: float
    kind: Kind
    transaction_id: int
    scenario: str
    event_time: datetime
    is_fraud: bool | None
    body: Mapping[str, Any]
    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class Response:
    status: int
    body: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ReplayRecord:
    """One line of the run log."""

    kind: Kind
    transaction_id: int
    scenario: str
    event_time: datetime
    is_fraud: bool | None
    scheduled_s: float
    sent_s: float
    latency_ms: float
    status: int
    fraud_probability: float | None = None
    decision: str | None = None
    model_version: str | None = None
    error: str | None = None
    arm: str | None = None  # FL-21: control or treatment while an A/B test runs
    customer_cluster: str | None = None
    shadow_probability: float | None = None  # FL-21: the other model's score


class ReplayClock(Protocol):
    """Seconds on a monotonic clock, and a way to wait (a fake one in tests)."""

    def now(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class Transport(Protocol):
    """Sends one request to the API."""

    async def score(self, body: Mapping[str, Any]) -> Response: ...

    async def label(self, body: Mapping[str, Any]) -> Response: ...


class AsyncioClock:
    """The real clock: ``loop.time()`` and ``asyncio.sleep``."""

    def now(self) -> float:
        return asyncio.get_running_loop().time()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


# ---------------------------------------------------------------- building the schedule


def to_body(row: Mapping[str, Any], columns: Sequence[str] | None = None) -> dict[str, Any]:
    """A silver row as a ``/v1/score`` body: id, ISO event time and the model columns.

    Nulls, non-finite numbers and booleans are left out (the API counts a column it does
    not receive as missing, as training did). ``columns`` limits what is sent beyond the
    id, the event time and the entity keys.
    """
    keep = None if columns is None else {*columns, *ENTITY_KEYS, "amount"}
    body: dict[str, Any] = {"transaction_id": int(row["transaction_id"])}
    when = row.get(EVENT_TIME)
    if isinstance(when, datetime):
        body[EVENT_TIME] = when.isoformat()
    for key, value in row.items():
        if key in NOT_SENT or value is None or isinstance(value, bool | datetime):
            continue
        if keep is not None and key not in keep:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        body[key] = value
    return body


def velocity_attack(
    rows: Sequence[Mapping[str, Any]], config: AttackConfig, anchor: datetime
) -> list[dict[str, Any]]:
    """Injected fraud rows whose event times start at ``anchor``.

    Victims are cards (``user_key``) that appear in ``rows``; each injected purchase copies
    a random row of its victim (so the card's own columns stay plausible), then gets a
    small amount, a new device key shared only by that attacker, a fresh id and
    ``is_fraud=True``. Purchases of one card are spaced over ``minutes`` with random gaps.
    """
    rng = random.Random(config.seed)  # noqa: S311 - simulated traffic, not security
    by_user: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        user = row.get("user_key")
        if isinstance(user, str):
            by_user.setdefault(user, []).append(row)
    if not by_user:
        msg = "no row has a user_key, so there is no card to attack"
        raise ValueError(msg)
    users = sorted(by_user)
    victims = rng.sample(users, min(config.users, len(users)))
    span = timedelta(minutes=config.minutes)
    injected: list[dict[str, Any]] = []
    next_id = ATTACK_ID_BASE + config.id_offset
    for v, user in enumerate(victims):
        offsets = sorted(rng.random() for _ in range(config.per_user))
        start = anchor + timedelta(seconds=rng.random() * 60)
        device = f"attack-device-{config.seed}-{v}"
        for offset in offsets:
            template = rng.choice(by_user[user])
            row = dict(template)
            row["transaction_id"] = next_id
            row[EVENT_TIME] = start + span * offset
            row["amount"] = round(rng.uniform(config.min_amount, config.max_amount), 2)
            row["device_key"] = device
            row["is_fraud"] = True
            row["scenario"] = ATTACK
            injected.append(row)
            next_id += 1
    injected.sort(key=lambda r: (r[EVENT_TIME], r["transaction_id"]))
    return injected


def plan(
    rows: Sequence[Mapping[str, Any]],
    *,
    rps: float,
    label_delay_seconds: float,
    attack: AttackConfig | None = None,
    columns: Sequence[str] | None = None,
) -> list[Planned]:
    """The schedule for ``rows`` (sorted by event time) sent at ``rps`` requests/second.

    With ``attack``, the injected rows are merged in event-time order from the row that the
    replay reaches ``attack.start_seconds`` after it starts. Labels are scheduled for rows
    whose ``is_fraud`` is known, ``label_delay_seconds`` after their score.
    """
    if rps <= 0:
        msg = "rps must be positive"
        raise ValueError(msg)
    if label_delay_seconds < 0:
        msg = "label delay must not be negative"
        raise ValueError(msg)
    ordered = [dict(r) for r in rows]
    if any(a[EVENT_TIME] > b[EVENT_TIME] for a, b in itertools.pairwise(ordered)):
        msg = "rows must be sorted by event_time"
        raise ValueError(msg)
    for row in ordered:
        row.setdefault("scenario", REPLAY)
    if attack is not None and ordered:
        ordered = _merge(ordered, injected_rows(ordered, rps=rps, attack=attack))

    scores: list[Planned] = []
    labels: list[Planned] = []
    for i, row in enumerate(ordered):
        at = i / rps
        txn = int(row["transaction_id"])
        fraud = row.get("is_fraud")
        known = None if fraud is None else bool(fraud)
        body = to_body(row, columns)
        keys = tuple(f"{k}={body[k]}" for k in ENTITY_KEYS if body.get(k) is not None)
        common = {
            "transaction_id": txn,
            "scenario": str(row["scenario"]),
            "event_time": row[EVENT_TIME],
            "is_fraud": known,
        }
        scores.append(Planned(at=at, kind="score", body=body, keys=keys, **common))
        if known is not None:
            label_at = row[EVENT_TIME] + timedelta(seconds=label_delay_seconds)
            labels.append(
                Planned(
                    at=at + label_delay_seconds,
                    kind="label",
                    body={
                        "transaction_id": txn,
                        "is_fraud": known,
                        "labelled_at": label_at.isoformat(),
                    },
                    **common,
                )
            )
    return sorted([*scores, *labels], key=lambda p: (p.at, p.kind == "label"))


def injected_rows(
    rows: Sequence[Mapping[str, Any]], *, rps: float, attack: AttackConfig
) -> list[dict[str, Any]]:
    """The attack rows :func:`plan` merges into ``rows`` (the same call, so the same rows).

    ``make retrain`` reads them back (FL-21): they are the new fraud pattern it learns.
    """
    if not rows:
        return []
    at_row = min(int(attack.start_seconds * rps), len(rows) - 1)
    return velocity_attack(rows, attack, rows[at_row][EVENT_TIME])


def _merge(rows: list[dict[str, Any]], injected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    i = j = 0
    while i < len(rows) or j < len(injected):
        take_row = j >= len(injected) or (
            i < len(rows) and rows[i][EVENT_TIME] <= injected[j][EVENT_TIME]
        )
        if take_row:
            merged.append(rows[i])
            i += 1
        else:
            merged.append(injected[j])
            j += 1
    return merged


# ---------------------------------------------------------------- sending it


@dataclass
class KeyedSequencer:
    """Keeps requests that share a key in the order they were claimed.

    :meth:`claim` runs synchronously when a request is dispatched, so the order of claims
    is the schedule order. It returns the futures to wait for (the last earlier request on
    each key) and the future this request must resolve when it is done.
    """

    _last: dict[str, asyncio.Future[None]] = field(default_factory=dict)

    def claim(self, keys: Sequence[str]) -> tuple[list[asyncio.Future[None]], asyncio.Future[None]]:
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        waits = []
        for key in keys:
            previous = self._last.get(key)
            if previous is not None and not previous.done() and previous not in waits:
                waits.append(previous)
            self._last[key] = done
        return waits, done

    def release(self, keys: Sequence[str], done: asyncio.Future[None]) -> None:
        if not done.done():
            done.set_result(None)
        for key in keys:
            if self._last.get(key) is done:
                del self._last[key]


async def run(
    schedule: Sequence[Planned],
    transport: Transport,
    *,
    clock: ReplayClock | None = None,
    concurrency: int = 32,
    on_record: Callable[[ReplayRecord], None] | None = None,
) -> list[ReplayRecord]:
    """Send ``schedule`` and return one record per request, in completion order.

    At most ``concurrency`` requests are in flight. A request waits for every earlier one
    that shares an entity key, and a label waits for its own score, so the API never sees
    them out of order; the wait counts towards neither its latency nor the concurrency.
    """
    if concurrency < 1:
        msg = "concurrency must be at least 1"
        raise ValueError(msg)
    clock = clock or AsyncioClock()
    slots = asyncio.Semaphore(concurrency)
    sequencer = KeyedSequencer()
    scored: dict[int, asyncio.Future[None]] = {}
    records: list[ReplayRecord] = []
    tasks: list[asyncio.Task[None]] = []
    start = clock.now()

    async def send(
        item: Planned, waits: list[asyncio.Future[None]], done: asyncio.Future[None]
    ) -> None:
        try:
            for waiting in waits:
                await waiting
            async with slots:
                sent = clock.now()
                call: Awaitable[Response] = (
                    transport.score(item.body)
                    if item.kind == "score"
                    else transport.label(item.body)
                )
                try:
                    response = await call
                    error = None
                except Exception as exc:  # one failed request must not stop the replay
                    response, error = Response(status=0), f"{type(exc).__name__}: {exc}"
                finished = clock.now()
            record = _record(item, response, error, sent - start, (finished - sent) * 1000)
            records.append(record)
            if on_record is not None:
                on_record(record)
        finally:
            sequencer.release(item.keys, done)

    for item in schedule:
        delay = item.at - (clock.now() - start)
        if delay > 0:
            await clock.sleep(delay)
        if item.kind == "score":
            waits, done = sequencer.claim(item.keys)
            scored[item.transaction_id] = done
        else:
            waits, done = sequencer.claim(())
            own = scored.get(item.transaction_id)
            if own is not None and not own.done():
                waits.append(own)
        tasks.append(asyncio.create_task(send(item, waits, done)))
    await asyncio.gather(*tasks)
    return records


def _record(
    item: Planned, response: Response, error: str | None, sent_s: float, latency_ms: float
) -> ReplayRecord:
    body = response.body or {}
    if error is None and response.status >= 400:
        error = str(body.get("detail") or body.get("title") or f"HTTP {response.status}")
    probability = body.get("fraud_probability") if item.kind == "score" else None
    shadow = body.get("shadow_probability") if item.kind == "score" else None
    return ReplayRecord(
        kind=item.kind,
        transaction_id=item.transaction_id,
        scenario=item.scenario,
        event_time=item.event_time,
        is_fraud=item.is_fraud,
        scheduled_s=item.at,
        sent_s=sent_s,
        latency_ms=latency_ms,
        status=response.status,
        fraud_probability=float(probability) if isinstance(probability, int | float) else None,
        decision=str(body["decision"]) if item.kind == "score" and "decision" in body else None,
        model_version=(
            str(body["model_version"]) if item.kind == "score" and "model_version" in body else None
        ),
        error=error,
        arm=str(body["arm"]) if item.kind == "score" and "arm" in body else None,
        customer_cluster=hashlib.sha256(str(item.body["user_key"]).encode()).hexdigest()
        if item.body.get("user_key") is not None
        else None,
        shadow_probability=float(shadow) if isinstance(shadow, int | float) else None,
    )
