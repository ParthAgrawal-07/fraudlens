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
* ``rate:e:v`` hash of known label counts, plus ``pending:e:v``, a sorted set of labels
  scored by when they become known (``event time + label_delay``). ``rate:all`` and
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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, cast

from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.typing import EncodableT, FieldT

from fraudlens.core.features.definitions import (
    FEATURE_SPECS,
    Aggregation,
    FeatureConfig,
    FeatureSpec,
    feature_names,
)
from fraudlens.core.features.offline import KEY
from fraudlens.core.features.online import (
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

# KEYS: one ``hist`` hash per entity. ARGV: time, ttl ms, then for each key the number of
# sources followed by (source, value or "") pairs. Rejects an event older than an entity's
# latest instant before changing anything, so a rejected event leaves no partial state.
_HIST_SCRIPT = """
local t = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
for i = 1, #KEYS do
  local cur = tonumber(redis.call('HGET', KEYS[i], 't_cur'))
  if cur ~= nil and t < cur then
    return redis.error_reply('OUT_OF_ORDER event is older than the latest observed event')
  end
end
local function fmt(x) return string.format('%.17g', x) end
local function num(key, f) return tonumber(redis.call('HGET', key, f) or '0') end
local pos = 3
for i = 1, #KEYS do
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
return 1
"""

# KEYS: rate hash, pending sorted set. ARGV: time (exclusive), ttl ms. Moves labels that
# became known before ``time`` from pending into the counts.
_FOLD_SCRIPT = """
local bound = '(' .. ARGV[1]
local items = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', bound)
if #items > 0 then
  local frauds = 0
  for _, m in ipairs(items) do
    if string.sub(m, -1) == '1' then frauds = frauds + 1 end
  end
  redis.call('HINCRBY', KEYS[1], 'n', #items)
  redis.call('HINCRBY', KEYS[1], 'f', frauds)
  redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', bound)
end
redis.call('PEXPIRE', KEYS[1], ARGV[2])
return #items
"""

# KEYS: txn hash, then pending sorted sets. ARGV: label (0/1), score, ttl ms.
# Records a label once; a second label for the same transaction is ignored.
_LABEL_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 then return -1 end
if redis.call('HSETNX', KEYS[1], 'label', ARGV[1]) == 0 then return 0 end
local member = redis.call('HGET', KEYS[1], 'id') .. '|' .. ARGV[1]
for i = 2, #KEYS do
  redis.call('ZADD', KEYS[i], ARGV[2], member)
  redis.call('PEXPIRE', KEYS[i], ARGV[3])
end
return 1
"""

# KEYS: recent sorted set. ARGV: time, history length. Keeps every member at or after
# ``time`` plus the ``history`` latest members before it.
_TRIM_SCRIPT = """
local before = redis.call('ZCOUNT', KEYS[1], '-inf', '(' .. ARGV[1])
local extra = before - tonumber(ARGV[2])
if extra > 0 then redis.call('ZREMRANGEBYRANK', KEYS[1], 0, extra - 1) end
return extra
"""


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
    """Turn "Redis cannot be reached" into the core's :class:`FeatureStoreUnavailableError`."""

    @wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return method(*args, **kwargs)
        except (RedisConnectionError, RedisTimeoutError) as error:
            msg = f"Redis is unavailable: {error}"
            raise FeatureStoreUnavailableError(msg) from error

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
    ) -> None:
        feature_names(tuple(specs))  # rejects duplicate names
        if history < 1:
            msg = f"history must be at least 1, got {history}"
            raise ValueError(msg)
        if not client.get_connection_kwargs().get("decode_responses"):
            msg = "the Redis client must be created with decode_responses=True"
            raise ValueError(msg)
        self._client = client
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
        self._hist_script = client.register_script(_HIST_SCRIPT)
        self._fold_script = client.register_script(_FOLD_SCRIPT)
        self._label_script = client.register_script(_LABEL_SCRIPT)
        self._trim_script = client.register_script(_TRIM_SCRIPT)
        self._last: tuple[int, int, dict[str, float | None]] | None = None

    @classmethod
    def from_url(
        cls, url: str, *, socket_timeout: float | None = None, **kwargs: Any
    ) -> RedisOnlineFeatureEngine:
        """Connect to ``url``. ``socket_timeout`` (seconds) bounds every call, so a stuck
        Redis fails fast instead of holding a request (serving sets it)."""
        client = Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_timeout,
        )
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
        t = self._time(event)
        pipe = self._client.pipeline(transaction=False)
        plan: list[tuple[str, Any]] = []
        for entity, specs in self._windows.items():
            value = event.get(entity)
            if value is None:
                continue
            longest = max(self._window_us(s) for s in specs)
            pipe.zrangebyscore(
                self._key("win", entity, value), t - longest, f"({t}", withscores=True
            )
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
        replies = iter(pipe.execute())
        state: dict[tuple[str, str], Any] = {}
        for kind, name in plan:
            if kind == "rate":
                state[(kind, name)] = (next(replies), next(replies))
            else:
                state[(kind, name)] = next(replies)
        values = {spec.name: self._value(spec, event, t, state) for spec in self._specs}
        self._last = (self._id(event), t, values)
        return values

    @_reachable
    def observe(self, event: Event, features: Mapping[str, float | None] | None = None) -> None:
        """Add a scored event to the state of each of its entities.

        ``features`` are stored with the event in the sequence buffer; when not given they
        are the values the last :meth:`features` call returned for this event, or are
        computed now (which gives the same values, since state only holds earlier events).
        """
        t = self._time(event)
        txn = self._id(event)
        if features is None:
            cached = self._last
            features = cached[2] if cached and cached[:2] == (txn, t) else self.features(event)
        self._update_history(event, t)
        pipe = self._client.pipeline(transaction=True)
        for entity, specs in self._windows.items():
            value = event.get(entity)
            if value is None:
                continue
            sources = sorted({s.source for s in specs if s.source})
            member = f"{txn:020d}|" + json.dumps([_as_float(event.get(c)) for c in sources])
            key = self._key("win", entity, value)
            pipe.zadd(key, {member: t})
            longest = max(self._window_us(s) for s in specs)
            pipe.zremrangebyscore(key, "-inf", f"({t - longest}")
            pipe.pexpire(key, longest // 1000 + self._state_ttl_ms)
        for spec in self._new:
            value, source = event.get(spec.entity), event.get(spec.source or "")
            if value is not None and source is not None:
                key = self._key("seen", spec.entity, value, spec.source or "")
                pipe.hsetnx(key, str(source), t)
                pipe.pexpire(key, self._state_ttl_ms)
        if self._rates:
            self._fold_script(
                keys=[self._key("rate", _ALL), self._key("pending", _ALL)],
                args=[t, self._state_ttl_ms],
                client=pipe,
            )
            txn_fields: dict[FieldT, EncodableT] = {"id": f"{txn:020d}", "t": t}
            for spec in self._rates:
                value = event.get(spec.entity)
                if value is None:
                    continue
                txn_fields[f"e:{spec.entity}"] = str(value)
                self._fold_script(
                    keys=[
                        self._key("rate", spec.entity, value),
                        self._key("pending", spec.entity, value),
                    ],
                    args=[t, self._state_ttl_ms],
                    client=pipe,
                )
            key = self._key("txn", txn)
            pipe.hset(key, mapping=txn_fields)
            pipe.pexpire(key, self._label_ttl_ms)
        owner = event.get(self._sequence_entity)
        if owner is not None:
            key = self._key("recent", self._sequence_entity, owner)
            item = {
                "event": {k: _json_value(v) for k, v in event.items()},
                "features": dict(features),
            }
            pipe.zadd(key, {f"{txn:020d}|{json.dumps(item, default=str)}": t})
            self._trim_script(keys=[key], args=[t, self._history], client=pipe)
            pipe.pexpire(key, self._state_ttl_ms)
        pipe.execute()

    @_reachable
    def observe_label(self, transaction_id: int, is_fraud: bool) -> bool:
        """Record a confirmed label; it counts from ``event time + label_delay`` on.

        Returns False when the transaction already had a label (the second one is ignored).
        Raises :class:`UnknownTransactionError` (a ``KeyError``) for a transaction that was
        never observed, or whose record expired after ``label_window``.
        """
        record = self._client.hgetall(self._key("txn", transaction_id))
        if not record:
            msg = f"no observed transaction {transaction_id} (or its record expired)"
            raise UnknownTransactionError(msg)
        keys = [self._key("txn", transaction_id), self._key("pending", _ALL)]
        for spec in self._rates:
            value = record.get(f"e:{spec.entity}")
            if value is not None:
                keys.append(self._key("pending", spec.entity, value))
        available = int(record["t"]) + self._delay_us
        recorded = self._label_script(
            keys=list(dict.fromkeys(keys)),
            args=[int(is_fraud), available, self._state_ttl_ms],
        )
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
        items = []
        for member, score in members[-self._history :]:
            txn, _, payload = member.partition("|")
            data = json.loads(payload)
            items.append(HistoryItem(int(txn), int(score), data["event"], data["features"]))
        return items

    @_reachable
    def is_observed(self, transaction_id: int) -> bool:
        """Whether a transaction was observed and its label record is still kept.

        Only engines with a target-rate spec keep that record; without one this is False.
        """
        return bool(self._rates) and bool(self._client.exists(self._key("txn", transaction_id)))

    def ping(self) -> bool:
        """Whether Redis answers (used by the API's readiness check)."""
        try:
            return bool(self._client.ping())
        except RedisError:
            return False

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
        pipe.zrangebyscore(pending, "-inf", f"({t}")

    def _update_history(self, event: Event, t: int) -> None:
        keys: list[str] = []
        args: list[str | int] = [t, self._state_ttl_ms]
        for entity, specs in self._hist.items():
            value = event.get(entity)
            if value is None:
                continue
            sources = sorted({s.source for s in specs if s.source})
            keys.append(self._key("hist", entity, value))
            args.append(len(sources))
            for source in sources:
                number = _as_float(event.get(source))
                args += [source, "" if number is None else repr(number)]
        if not keys:
            return
        try:
            self._hist_script(keys=keys, args=args)
        except ResponseError as error:
            if "OUT_OF_ORDER" in str(error):
                msg = f"transaction {self._id(event)}: {error}"
                raise OutOfOrderEventError(msg) from error
            raise

    def _value(  # noqa: PLR0911 - one return per aggregation reads best here
        self, spec: FeatureSpec, event: Event, t: int, state: Mapping[tuple[str, str], Any]
    ) -> float | None:
        if event.get(spec.entity) is None:
            return None
        match spec.aggregation:
            case Aggregation.COUNT | Aggregation.SUM:
                return self._windowed(spec, t, state[("win", spec.entity)])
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

    def _windowed(self, spec: FeatureSpec, t: int, members: list[tuple[str, float]]) -> float:
        start = t - self._window_us(spec)
        inside = [m for m, score in members if score >= start]
        if spec.aggregation is Aggregation.COUNT:
            return float(len(inside))
        sources = sorted({s.source for s in self._windows[spec.entity] if s.source})
        column = sources.index(spec.source or "")
        total = 0.0
        for member in inside:
            value = json.loads(member.partition("|")[2])[column]
            total += 0.0 if value is None else value
        return total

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
        overall: tuple[Mapping[str, str], list[str]],
        mine: tuple[Mapping[str, str], list[str]],
    ) -> float | None:
        n_all, f_all = self._counts(*overall)
        if n_all == 0:
            return None
        prior = f_all / n_all
        n, f = self._counts(*mine)
        m = self._config.prior_strength
        return (f + m * prior) / (n + m)

    @staticmethod
    def _counts(folded: Mapping[str, str], pending: list[str]) -> tuple[float, float]:
        n = int(folded.get("n", 0)) + len(pending)
        f = int(folded.get("f", 0)) + sum(1 for m in pending if m.endswith("|1"))
        return float(n), float(f)
