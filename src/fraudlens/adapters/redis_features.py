"""Redis implementation of the online feature engine (FL-17).

It computes the same ``FeatureSpec`` list as the offline Polars engine, one event at a
time, from state kept in Redis. Reads (:meth:`RedisOnlineFeatureEngine.features`) never
change state; writes (:meth:`~RedisOnlineFeatureEngine.observe` and
:meth:`~RedisOnlineFeatureEngine.observe_label`) happen after scoring. Every rule of the
offline engine holds: only events strictly earlier than the scored one count (events at
the same instant never see each other), windows are ``[t - w, t)``, and a label counts
only once ``label_delay`` has passed after its transaction. Why this layout: ADR-0012.

Keys, all under ``prefix`` (``e`` is an entity column, ``v`` its value):

* ``win:e:v`` sorted set, one member per transaction, score = event time in
  microseconds, for windowed counts and sums. Trimmed to the longest window.
* ``hist:e:v`` hash of running count, sum and sum of squares per source, kept in two
  parts: everything before the entity's latest instant, and that instant itself. That
  split is what keeps transactions at the same instant from seeing each other.
* ``seen:e:v:source`` hash of each source value's first-seen time, for "is new" flags.
* ``rate:e:v`` hash of known label counts, plus sorted sets of recent labels and frauds
  scored by the later of confirmation and ``event time + label_delay``. ``rate:all`` and
  ``pending:all`` hold the same for the overall fraud rate used as the prior.
* ``txn:id`` hash with the event time and entity values a later label needs.
* ``recent:e:v`` sorted set of the entity's last ``history`` transactions (event and
  features) for the sequence student.

Event times are integer microseconds since the epoch, which a Redis score (a double)
holds exactly. Running sums are updated by Lua scripts in double precision, the same
arithmetic and order as the offline cumulative sums, so values match to rounding.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, cast

from redis import Redis
from redis.exceptions import RedisError

from fraudlens.adapters.redis_connection import connect
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.features.definitions import (
    FEATURE_SPECS,
    Aggregation,
    FeatureConfig,
    FeatureSpec,
    feature_names,
)
from fraudlens.core.features.offline import KEY
from fraudlens.core.features.online import (
    ConcurrentUpdateError,
    DuplicateTransactionError,
    Event,
    FeatureStoreUnavailableError,
    HistoryItem,
    OutOfOrderEventError,
    UnknownTransactionError,
)
from fraudlens.core.splits import EVENT_TIME

__all__ = [
    "HistoryItem",
    "OutOfOrderEventError",
    "RedisOnlineFeatureEngine",
    "UnknownTransactionError",
    "to_micros",
]

#: Relative variance below which past amounts count as constant (as offline).
_CONSTANT_EPS = 1e-12
_US = 1_000_000
_ALL = "all"

# KEYS[1] is the transaction. History keys follow, then one key per queued write.
# Validate the full plan before mutation. An optimistic revision protects the snapshot
# across inference without holding a connection or a lock during model execution.
_COMMIT_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 1 then return -1 end
local t = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local histories = tonumber(ARGV[3])
local function check_type(key, expected)
  local kind = redis.call('TYPE', key).ok
  return kind == 'none' or kind == expected
end
local pos = 4
for i = 2, histories + 1 do
  if not check_type(KEYS[i], 'hash') then return -4 end
  local cur = tonumber(redis.call('HGET', KEYS[i], 't_cur'))
  if cur and t < cur then return -2 end
  local revision = redis.call('HGET', KEYS[i], 'rev') or '0'
  if ARGV[pos] ~= '' and revision ~= ARGV[pos] then return -3 end
  pos = pos + 2 + 2 * tonumber(ARGV[pos+1])
end
for i = histories + 2, #KEYS do
  if not check_type(KEYS[i], ARGV[pos]) then return -4 end
  pos = pos + 2 + tonumber(ARGV[pos+1])
end
local function fmt(x) return string.format('%.17g', x) end
local function num(key, f) return tonumber(redis.call('HGET', key, f) or '0') end
pos = 4
for i = 2, histories + 1 do
  pos = pos + 1
  redis.call('HINCRBY', KEYS[i], 'rev', 1)
  local key = KEYS[i]
  local count = tonumber(ARGV[pos])
  local first = pos + 1
  pos = first + 2 * count
  local cur = tonumber(redis.call('HGET', key, 't_cur'))
  if cur ~= nil and t > cur then
    for j = first, pos - 1, 2 do
      local s = ARGV[j]
      redis.call('HSET', key,
        'n:' .. s, fmt(num(key, 'n:' .. s) + num(key, 'cn:' .. s)),
        's:' .. s, fmt(num(key, 's:' .. s) + num(key, 'cs:' .. s)),
        'ss:' .. s, fmt(num(key, 'ss:' .. s) + num(key, 'css:' .. s)),
        'cn:' .. s, '0', 'cs:' .. s, '0', 'css:' .. s, '0')
    end
    redis.call('HSET', key, 't_prev', redis.call('HGET', key, 't_cur'))
  end
  redis.call('HSET', key, 't_cur', ARGV[1])
  for j = first, pos - 1, 2 do
    local s = ARGV[j]
    local v = ARGV[j + 1]
    if v ~= '' then
      local x = tonumber(v)
      redis.call('HSET', key,
        'cn:' .. s, fmt(num(key, 'cn:' .. s) + 1),
        'cs:' .. s, fmt(num(key, 'cs:' .. s) + x),
        'css:' .. s, fmt(num(key, 'css:' .. s) + x * x))
    end
  end
  redis.call('PEXPIRE', key, ttl)
end
for i = histories + 2, #KEYS do
  local key = KEYS[i]
  local count = tonumber(ARGV[pos + 1])
  local op = ARGV[pos + 2]
  if op == 'trim' then
    local before = redis.call('ZCOUNT', key, '-inf', '(' .. ARGV[1])
    local extra = before - tonumber(ARGV[pos + 3])
    if extra > 0 then redis.call('ZREMRANGEBYRANK', key, 0, extra - 1) end
  else
    redis.call(op, key, unpack(ARGV, pos + 3, pos + 1 + count))
  end
  pos = pos + 2 + count
end
return 1
"""

# The standard windows use one numeric source. Return just their totals in one
# snapshot. Bound the Lua loop on Redis's main thread. Larger sets use the
# generic client reducer, as do custom windows with multiple sources.
_WINDOW_SCRIPT = """
local rows = redis.call('ZRANGEBYSCORE', KEYS[1], ARGV[1], ARGV[2], 'WITHSCORES')
if #rows > 20000 then return {'rows',rows} end
local totals = {}
for k = 3, #ARGV, 2 do totals[k] = 0 end
for j = 1, #rows, 2 do
  local t = tonumber(rows[j+1])
  local x = tonumber(string.match(rows[j], '|%[([^%]]+)%]')) or 0
  for k = 3, #ARGV, 2 do
    if t >= tonumber(ARGV[k]) then
      totals[k] = totals[k] + (ARGV[k+1] == 'count' and 1 or x)
    end
  end
end
local out = {}
for k = 3, #ARGV, 2 do table.insert(out,string.format('%.17g',totals[k])) end
return {'totals',out}
"""

# Each group is a compacted prefix, recent labelled IDs and recent fraudulent IDs.
# The inclusive lower bound for supported queries moves only when labels arrive.
_LABEL_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 then return -1 end
for i = 2, #KEYS do
  local kind = redis.call('TYPE', KEYS[i]).ok
  local expected = (i - 2) % 3 == 0 and 'hash' or 'zset'
  if kind ~= 'none' and kind ~= expected then return -2 end
end
if redis.call('HSETNX', KEYS[1], 'label', ARGV[1]) == 0 then return 0 end
local member = redis.call('HGET', KEYS[1], 'id')
for i = 2, #KEYS, 3 do
  local base = KEYS[i]
  local old = redis.call('HGET', base, 'floor')
  local floor = ARGV[4]
  if old and tonumber(old) > tonumber(floor) then floor = old end
  redis.call('HSET', base, 'floor', floor)
  for offset = 1, 2 do
    local key = KEYS[i+offset]
    if offset == 1 or ARGV[1] == '1' then
      redis.call('ZADD', key, ARGV[2], member)
    end
    local removed = redis.call('ZREMRANGEBYSCORE', key, '-inf', '(' .. floor)
    if removed > 0 then
      redis.call('HINCRBY', base, offset == 1 and 'n' or 'f', removed)
    end
    redis.call('PEXPIRE', key, ARGV[3])
  end
  redis.call('PEXPIRE', base, ARGV[3])
end
return 1
"""


class _Snapshot(dict[str, float | None]):
    def __init__(self, revisions: dict[str, str]) -> None:
        super().__init__()
        self.revisions = revisions


def to_micros(value: datetime) -> int:
    """Microseconds since the epoch; naive datetimes are taken as UTC."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    delta = value - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * _US + delta.microseconds


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    return None if math.isnan(number) else number


def _json_value(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@dataclass(frozen=True)
class _Hist:
    """Running statistics of one entity as of a time ``t``."""

    n: dict[str, float]
    s: dict[str, float]
    ss: dict[str, float]
    previous_us: int | None


def _reachable[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """Turn "Redis cannot be reached" into the core's :class:`FeatureStoreUnavailableError`.

    With a circuit breaker (FL-73), an open circuit fails at once without calling Redis.
    """

    @wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        breaker: CircuitBreaker | None = getattr(args[0], "breaker", None)
        if breaker is not None and not breaker.allow():
            msg = "the feature store circuit is open after repeated failures"
            raise FeatureStoreUnavailableError(msg)
        try:
            result = method(*args, **kwargs)
        except RedisError as error:
            if breaker is not None:
                breaker.failure()
            msg = f"Redis operation failed ({type(error).__name__})"
            raise FeatureStoreUnavailableError(msg) from error
        if breaker is not None:
            breaker.success()
        return result

    return wrapper


class RedisOnlineFeatureEngine:
    """:class:`~fraudlens.core.features.online.OnlineFeatureEngine` backed by Redis.

    ``client`` must decode responses to ``str`` (``Redis(..., decode_responses=True)``;
    :meth:`from_url` sets it). Events of one entity must be observed in event-time order;
    an older event is rejected with :class:`OutOfOrderEventError`. ``state_ttl`` drops an
    entity's state after that long without a new event, and ``label_window`` is how long
    after a transaction its label is still accepted.
    """

    def __init__(
        self,
        client: Redis,
        specs: Sequence[FeatureSpec] = FEATURE_SPECS,
        config: FeatureConfig | None = None,
        *,
        prefix: str = "fraudlens",
        history: int = 16,
        sequence_entity: str = "user_key",
        state_ttl: timedelta = timedelta(days=400),
        label_window: timedelta = timedelta(days=120),
        breaker: CircuitBreaker | None = None,
    ) -> None:
        feature_names(tuple(specs))  # rejects duplicate names
        if history < 1:
            msg = f"history must be at least 1, got {history}"
            raise ValueError(msg)
        if not client.get_connection_kwargs().get("decode_responses"):
            msg = "the Redis client must be created with decode_responses=True"
            raise ValueError(msg)
        self._client = client
        #: FL-73: opens after repeated Redis failures so requests fail fast.
        self.breaker = breaker
        self._epoch: str | None = None
        self._specs = tuple(specs)
        self._config = config or FeatureConfig()
        self._prefix = prefix.rstrip(":")
        self._history = history
        self._sequence_entity = sequence_entity
        self._state_ttl_ms = int(state_ttl.total_seconds() * 1000)
        self._label_ttl_ms = int((label_window + self._config.label_delay).total_seconds() * 1000)
        self._delay_us = int(self._config.label_delay / timedelta(microseconds=1))
        self._windows = self._group(Aggregation.COUNT, Aggregation.SUM)
        self._hist = self._group(Aggregation.ZSCORE, Aggregation.SECONDS_SINCE_LAST)
        self._rates = [s for s in self._specs if s.aggregation is Aggregation.TARGET_RATE]
        self._new = [s for s in self._specs if s.aggregation is Aggregation.IS_NEW]
        self._commit = client.register_script(_COMMIT_SCRIPT)
        self._label_script = client.register_script(_LABEL_SCRIPT)
        self._last: ContextVar[tuple[Event, _Snapshot] | None] = ContextVar("last", default=None)

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        socket_timeout: float | None = None,
        retries: int = 2,
        **kwargs: Any,
    ) -> RedisOnlineFeatureEngine:
        """Connect to ``url`` (``redis://``, ``rediss://`` or ``redis+sentinel://``, see
        :func:`~fraudlens.adapters.redis_connection.connect`). ``socket_timeout`` (seconds)
        bounds every call, so a stuck Redis fails fast instead of holding a request."""
        client = connect(url, socket_timeout=socket_timeout, retries=retries)
        return cls(client, **kwargs)

    # ------------------------------------------------------------------ protocol

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        return self._specs

    @property
    def config(self) -> FeatureConfig:
        return self._config

    @property
    def client(self) -> Redis:
        return self._client

    @_reachable
    def features(self, event: Event) -> dict[str, float | None]:
        """Values for ``event`` from state before its event time. Changes nothing."""
        values, _ = self._read(event, serving=False)
        self._last.set((dict(event), values))
        return values

    @_reachable
    def snapshot(self, event: Event) -> tuple[_Snapshot, list[HistoryItem]]:
        return self._read(event, serving=True)

    def _read(self, event: Event, *, serving: bool) -> tuple[_Snapshot, list[HistoryItem]]:
        t = self._time(event)
        txn = self._id(event)
        pipe = self._client.pipeline(transaction=True)
        plan: list[tuple[str, Any]] = []
        owner = event.get(self._sequence_entity)
        if serving:
            pipe.exists(self._key("txn", txn))
            if owner is not None:
                pipe.zrevrangebyscore(
                    self._key("recent", self._sequence_entity, owner),
                    f"({t}",
                    "-inf",
                    start=0,
                    num=self._history,
                    withscores=True,
                )
        self._plan_features(pipe, plan, event, t)
        replies = iter(pipe.execute())
        history = []
        if serving:
            if next(replies):
                raise DuplicateTransactionError(f"transaction {txn} was already scored")
            if owner is not None:
                history = self._decode_history(reversed(next(replies)))
        return self._decode_snapshot(event, t, plan, replies), history

    def _decode_snapshot(
        self, event: Event, t: int, plan: list[tuple[str, Any]], replies: Iterator[Any]
    ) -> _Snapshot:
        state: dict[tuple[str, str], Any] = {}
        revisions: dict[str, str] = {}
        for kind, name in plan:
            raw = next(replies)
            if kind == "rate":
                if "floor" in raw and int(raw["floor"]) > t:
                    raise OutOfOrderEventError("event predates retained label history")
                raw = (int(raw.get("n", 0)) + next(replies), int(raw.get("f", 0)) + next(replies))
            if kind == "hist":
                revisions[name] = raw.get("rev", "0")
            state[(kind, name)] = raw
        values = _Snapshot(revisions)
        for name, specs in self._windows.items():
            if event.get(name) is not None:
                if ("reduced", name) in state:
                    mode, payload = state[("reduced", name)]
                    if mode == "totals":
                        values.update(
                            {spec.name: float(x) for spec, x in zip(specs, payload, strict=True)}
                        )
                        continue
                    state[("win", name)] = [
                        (m, float(score))
                        for m, score in zip(payload[::2], payload[1::2], strict=True)
                    ]
                values.update(self._aggregate(specs, t, state[("win", name)]))
        for spec in self._specs:
            if spec.name not in values:
                values[spec.name] = self._value(spec, event, t, state)
        return values

    def _plan_features(self, pipe: Any, plan: list[tuple[str, Any]], event: Event, t: int) -> None:
        for entity, specs in self._windows.items():
            value = event.get(entity)
            if value is None:
                continue
            longest = max(self._window_us(s) for s in specs)
            key = self._key("win", entity, value)
            if len({s.source for s in specs if s.source}) <= 1:
                args: list[int | str] = [t - longest, f"({t}"]
                for spec in specs:
                    args.extend([t - self._window_us(spec), "sum" if spec.source else "count"])
                # A registered script adds a SCRIPT EXISTS call before every MULTI.
                # EVAL keeps the small reducer in the one transactional read.
                pipe.eval(_WINDOW_SCRIPT, 1, key, *args)
                plan.append(("reduced", entity))
            else:
                pipe.zrangebyscore(key, t - longest, f"({t}", withscores=True)
                plan.append(("win", entity))
        for entity in self._hist:
            value = event.get(entity)
            if value is not None:
                pipe.hgetall(self._key("hist", entity, value))
                plan.append(("hist", entity))
        if self._rates:
            self._queue_rate(pipe, self._key("rate", _ALL), self._key("pending", _ALL), t)
            plan.append(("rate", _ALL))
        for spec in self._rates:
            value = event.get(spec.entity)
            if value is not None:
                self._queue_rate(
                    pipe,
                    self._key("rate", spec.entity, value),
                    self._key("pending", spec.entity, value),
                    t,
                )
                plan.append(("rate", spec.name))
        for spec in self._new:
            value, source = event.get(spec.entity), event.get(spec.source or "")
            if value is not None and source is not None:
                pipe.hget(self._key("seen", spec.entity, value, spec.source or ""), str(source))
                plan.append(("seen", spec.name))

    @_reachable
    def observe(self, event: Event, features: Mapping[str, float | None] | None = None) -> None:
        """Publish all state atomically, rejecting stale snapshots and duplicate IDs."""
        t, txn = self._time(event), self._id(event)
        if features is None:
            cached = self._last.get()
            features = cached[1] if cached and cached[0] == event else self.features(event)
        keys, args = self._history_args(event, features, t, txn)

        def queue(kind: str, key: str, *command: str | int) -> None:
            keys.append(key)
            args.extend([kind, len(command), *command])

        fields: list[str | int] = ["id", f"{txn:020d}", "t", t]
        for spec in self._rates:
            if event.get(spec.entity) is not None:
                fields.extend([f"e:{spec.entity}", str(event[spec.entity])])
        queue("hash", keys[0], "HSET", *fields)
        queue("hash", keys[0], "PEXPIRE", self._label_ttl_ms)
        for entity, specs in self._windows.items():
            value = event.get(entity)
            if value is None:
                continue
            sources = sorted({s.source for s in specs if s.source})
            member = f"{txn:020d}|" + json.dumps([_as_float(event.get(c)) for c in sources])
            key = self._key("win", entity, value)
            longest = max(self._window_us(s) for s in specs)
            queue("zset", key, "ZADD", t, member)
            queue("zset", key, "ZREMRANGEBYSCORE", "-inf", f"({t - longest}")
            queue("zset", key, "PEXPIRE", longest // 1000 + self._state_ttl_ms)
        for spec in self._new:
            value, source_value = event.get(spec.entity), event.get(spec.source or "")
            if value is not None and source_value is not None:
                key = self._key("seen", spec.entity, value, spec.source or "")
                queue("hash", key, "HSETNX", str(source_value), t)
                queue("hash", key, "PEXPIRE", self._state_ttl_ms)
        owner = event.get(self._sequence_entity)
        if owner is not None:
            key = self._key("recent", self._sequence_entity, owner)
            item = {
                "event": {k: _json_value(v) for k, v in event.items()},
                "features": dict(features),
            }
            queue(
                "zset",
                key,
                "ZADD",
                t,
                f"{txn:020d}|{json.dumps(item, default=str, separators=(',', ':'))}",
            )
            queue("zset", key, "trim", self._history)
            queue("zset", key, "PEXPIRE", self._state_ttl_ms)
        result = int(self._commit(keys=keys, args=args))
        if result == -1:
            raise DuplicateTransactionError(f"transaction {txn} was already scored")
        if result == -2:
            raise OutOfOrderEventError(f"transaction {txn} is older than the latest observed event")
        if result == -3:
            raise ConcurrentUpdateError("customer history changed during scoring")
        if result != 1:
            raise FeatureStoreUnavailableError("unexpected Redis state type")

    def _history_args(
        self, event: Event, features: Mapping[str, float | None], t: int, txn: int
    ) -> tuple[list[str], list[str | int]]:
        keys = [self._key("txn", txn)]
        args: list[str | int] = [t, self._state_ttl_ms, 0]
        for entity, specs in self._hist.items():
            if event.get(entity) is None:
                continue
            keys.append(self._key("hist", entity, event[entity]))
            sources = sorted({s.source for s in specs if s.source})
            revision = features.revisions.get(entity, "") if isinstance(features, _Snapshot) else ""
            args.extend([revision, len(sources)])
            for source in sources:
                number = _as_float(event.get(source))
                args.extend([source, "" if number is None else repr(number)])
        args[2] = len(keys) - 1

        return keys, args

    @_reachable
    def observe_label(
        self, transaction_id: int, is_fraud: bool, *, labelled_at: datetime | None = None
    ) -> bool:
        """Record a label with both the training delay and any later confirmation time.

        Returns False when the transaction already had a label (the second one is ignored).
        Raises :class:`UnknownTransactionError` (a ``KeyError``) for a transaction that was
        never observed, or whose record expired after ``label_window``.
        """
        record = self._client.hgetall(self._key("txn", transaction_id))
        if not record:
            msg = f"no observed transaction {transaction_id} (or its record expired)"
            raise UnknownTransactionError(msg)
        keys = [self._key("txn", transaction_id)]
        groups: set[tuple[str, ...]] = {(_ALL,)}
        for spec in self._rates:
            value = record.get(f"e:{spec.entity}")
            if value is not None:
                groups.add((spec.entity, str(value)))
        for group in groups:
            keys.extend(self._key(kind, *group) for kind in ("rate", "pending", "positive"))
        available = int(record["t"]) + self._delay_us
        if labelled_at is not None:
            available = max(available, to_micros(labelled_at))
        floor = int(record["t"]) - 30 * 86400 * _US
        recorded = self._label_script(
            keys=keys, args=[int(is_fraud), available, self._state_ttl_ms, floor]
        )
        if int(recorded) == -2:
            raise FeatureStoreUnavailableError("unexpected label state type")
        if int(recorded) == -1:
            raise UnknownTransactionError(f"expired transaction {transaction_id}")
        return int(recorded) == 1

    # ------------------------------------------------------------------ extras

    @_reachable
    def history(self, event: Event) -> list[HistoryItem]:
        """The sequence entity's last ``history`` transactions strictly before ``event``.

        Oldest first; transactions at the same instant are ordered by id, as offline.
        """
        owner = event.get(self._sequence_entity)
        if owner is None:
            return []
        t = self._time(event)
        key = self._key("recent", self._sequence_entity, owner)
        members = cast(
            "list[tuple[str, float]]",
            self._client.zrangebyscore(key, "-inf", f"({t}", withscores=True),
        )
        return self._decode_history(members[-self._history :])

    @staticmethod
    def _decode_history(members: Iterable[tuple[str, float]]) -> list[HistoryItem]:
        items = []
        for member, score in members:
            txn, _, payload = member.partition("|")
            data = json.loads(payload)
            items.append(HistoryItem(int(txn), int(score), data["event"], data["features"]))
        return items

    @_reachable
    def is_observed(self, transaction_id: int) -> bool:
        """Whether a transaction was observed and its label record is still kept.

        Every committed event has an idempotency record.
        """
        return bool(self._client.exists(self._key("txn", transaction_id)))

    def ping(self) -> bool:
        """Whether Redis answers (used by the API's readiness check).

        Bypasses the circuit breaker, and a success closes it: readiness probes are how an
        open circuit learns that Redis is back.
        """
        try:
            answered = bool(self._client.ping())
        except RedisError:
            return False
        if answered and self.breaker is not None:
            self.breaker.success()
        return answered

    def check_reset(self) -> bool:
        """FL-73: True once when the store lost its data since the last check.

        An epoch marker is written under the prefix on first use. If it is later missing
        (a restart of an in-memory Redis, a failover to an empty replica, a flush), the
        online state was wiped: features restart from nothing, and the caller can re-seed.
        """
        key = self._key("epoch")
        try:
            current = cast("str | None", self._client.get(key))
            if current is not None and current == self._epoch:
                return False
            if current is None:
                fresh = uuid.uuid4().hex
                self._client.set(key, fresh, nx=True)
                current = cast("str | None", self._client.get(key)) or fresh
            was_known = self._epoch is not None
            self._epoch = current
        except RedisError:
            return False
        return was_known

    def flush(self) -> int:
        """Delete every key under this engine's prefix; returns how many were deleted."""
        deleted = 0
        batch: list[str] = []
        for key in self._client.scan_iter(match=f"{self._prefix}:*", count=1000):
            batch.append(key)
            if len(batch) >= 500:
                deleted += int(self._client.delete(*batch))
                batch = []
        if batch:
            deleted += int(self._client.delete(*batch))
        return deleted

    # ------------------------------------------------------------------ internals

    def _group(self, *aggregations: Aggregation) -> dict[str, list[FeatureSpec]]:
        groups: dict[str, list[FeatureSpec]] = {}
        for spec in self._specs:
            if spec.aggregation in aggregations:
                groups.setdefault(spec.entity, []).append(spec)
        return groups

    def _key(self, *parts: object) -> str:
        return ":".join([self._prefix, *(str(p) for p in parts)])

    @staticmethod
    def _window_us(spec: FeatureSpec) -> int:
        assert spec.window is not None  # noqa: S101 - guaranteed by FeatureSpec validation
        return int(spec.window / timedelta(microseconds=1))

    @staticmethod
    def _time(event: Event) -> int:
        value = event.get(EVENT_TIME)
        if not isinstance(value, datetime):
            msg = f"event needs a datetime {EVENT_TIME!r}, got {value!r}"
            raise TypeError(msg)
        return to_micros(value)

    @staticmethod
    def _id(event: Event) -> int:
        value = event.get(KEY)
        if not isinstance(value, int) or isinstance(value, bool):
            msg = f"event needs an integer {KEY!r}, got {value!r}"
            raise TypeError(msg)
        return value

    def _queue_rate(self, pipe: Any, rate: str, pending: str, t: int) -> None:
        pipe.hgetall(rate)
        pipe.zcount(pending, "-inf", f"({t}")
        positive = self._prefix + ":positive:" + pending.removeprefix(self._prefix + ":pending:")
        pipe.zcount(positive, "-inf", f"({t}")

    def _value(
        self, spec: FeatureSpec, event: Event, t: int, state: Mapping[tuple[str, str], Any]
    ) -> float | None:
        if event.get(spec.entity) is None:
            return None
        match spec.aggregation:
            case Aggregation.COUNT | Aggregation.SUM:
                raise RuntimeError("window features must be aggregated together")
            case Aggregation.ZSCORE:
                return self._zscore(spec, event, self._parse_hist(state[("hist", spec.entity)], t))
            case Aggregation.SECONDS_SINCE_LAST:
                hist = self._parse_hist(state[("hist", spec.entity)], t)
                return None if hist.previous_us is None else (t - hist.previous_us) / _US
            case Aggregation.TARGET_RATE:
                return self._rate(state[("rate", _ALL)], state[("rate", spec.name)])
            case Aggregation.IS_NEW:
                if event.get(spec.source or "") is None:
                    return None
                first = state[("seen", spec.name)]
                return 1.0 if first is None or int(first) >= t else 0.0

    def _aggregate(
        self, specs: Sequence[FeatureSpec], t: int, members: list[tuple[str, float]]
    ) -> dict[str, float]:
        """Decode each member once, accumulating nested windows in chronological order."""
        sources = sorted({s.source for s in specs if s.source})
        plan = [
            (s.name, t - self._window_us(s), sources.index(s.source) if s.source else None)
            for s in specs
        ]
        totals = dict.fromkeys((s.name for s in specs), 0.0)
        for member, score in members:
            row = json.loads(member.partition("|")[2]) if sources else []
            for name, start, index in plan:
                if score >= start:
                    totals[name] += 1.0 if index is None else (row[index] or 0.0)
        return totals

    @staticmethod
    def _parse_hist(raw: Mapping[str, str], t: int) -> _Hist:
        current = int(raw["t_cur"]) if "t_cur" in raw else None
        previous = int(raw["t_prev"]) if "t_prev" in raw else None
        sources = {field.split(":", 1)[1] for field in raw if ":" in field}
        n, s, ss = {}, {}, {}
        include_current = current is not None and t > current
        for source in sources:
            n[source] = float(raw.get(f"n:{source}", 0))
            s[source] = float(raw.get(f"s:{source}", 0))
            ss[source] = float(raw.get(f"ss:{source}", 0))
            if include_current:
                n[source] += float(raw.get(f"cn:{source}", 0))
                s[source] += float(raw.get(f"cs:{source}", 0))
                ss[source] += float(raw.get(f"css:{source}", 0))
        if include_current:
            last = current
        else:
            last = previous if previous is not None and previous < t else None
        return _Hist(n=n, s=s, ss=ss, previous_us=last)

    @staticmethod
    def _zscore(spec: FeatureSpec, event: Event, hist: _Hist) -> float | None:
        source = spec.source or ""
        x = _as_float(event.get(source))
        n = hist.n.get(source, 0.0)
        if x is None or n < 2:
            return None
        s, ss = hist.s[source], hist.ss[source]
        mean = s / n
        variance = (ss - s**2 / n) / (n - 1)
        if variance <= _CONSTANT_EPS * (mean**2 + 1.0):
            return None
        return (x - mean) / math.sqrt(variance)

    def _rate(
        self,
        overall: tuple[int, int],
        mine: tuple[int, int],
    ) -> float | None:
        n_all, f_all = overall
        if n_all == 0:
            return None
        prior = f_all / n_all
        n, f = mine
        if n == 0:
            return prior
        m = self._config.prior_strength
        return (f + m * prior) / (n + m)
