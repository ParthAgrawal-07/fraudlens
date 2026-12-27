"""Score log in a Redis Stream of at most ``maxlen`` entries, with an index (FL-20, FL-91).

Each scored transaction is one stream entry with a JSON field. The drift job reads the
newest entries with ``XREVRANGE``.

``<key>:index`` finds the entries of one transaction, user or device without reading the
log. It is one sorted set with every score 0, so Redis keeps it in the order of its members,
and a member is the entry's lookup term followed by its position padded with zeros: the
entries of one term lie next to each other, oldest first. A script adds an entry to both and
takes the entries it trims out of both, so the index holds exactly what the log holds.

An older version of the API (during a deploy, or after a rollback) writes entries the index
does not know. ``<key>:indexed`` remembers the last entry written with an index and the first
one the index is complete from; until everything older is trimmed, :meth:`matching` returns
None and the caller reads the log instead.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from redis import Redis

from fraudlens.adapters.redis_connection import connect, reachable
from fraudlens.core.breaker import CircuitBreaker

FIELD = "v"
#: The fields the index covers, each with the letter its terms start with.
INDEXED = {"transaction_id": "t", "user_key": "u", "device_key": "d"}
#: Digits a stream position is padded to in the index: milliseconds, sequence number.
_MS, _SEQ = 15, 10
#: The most entries one append trims, so lowering ``maxlen`` never blocks Redis for long.
_TRIM = 200

_LUA_POSITION = f"""
local function position(id)
  local ms, seq = string.match(id, '(%d+)-(%d+)')
  return string.rep('0', {_MS} - #ms) .. ms .. string.rep('0', {_SEQ} - #seq) .. seq
end
"""

# KEYS: log, index, state. ARGV: entry, its terms, maxlen, first millisecond to keep, most
# entries to trim. The terms stay with the entry (i), so trimming can take them out again.
_RECORD_SCRIPT = (
    _LUA_POSITION
    + """
local newest = redis.call('XREVRANGE', KEYS[1], '+', '-', 'COUNT', 1)[1]
local id = redis.call('XADD', KEYS[1], '*', 'v', ARGV[1], 'i', ARGV[2])
if not newest or redis.call('HGET', KEYS[3], 'last') ~= newest[1] then
  redis.call('DEL', KEYS[2])
  redis.call('HSET', KEYS[3], 'since', id)
end
redis.call('HSET', KEYS[3], 'last', id)
for term in string.gmatch(ARGV[2], '%S+') do
  redis.call('ZADD', KEYS[2], 0, term .. position(id))
end
local function trim(rows)
  if #rows == 0 then return end
  for _, row in ipairs(rows) do
    for i = 1, #row[2], 2 do
      if row[2][i] == 'i' then
        for term in string.gmatch(row[2][i + 1], '%S+') do
          redis.call('ZREM', KEYS[2], term .. position(row[1]))
        end
      end
    end
  end
  redis.call('XTRIM', KEYS[1], 'MAXLEN', redis.call('XLEN', KEYS[1]) - #rows)
end
local over = redis.call('XLEN', KEYS[1]) - tonumber(ARGV[3])
if over > 0 then
  trim(redis.call('XRANGE', KEYS[1], '-', '+', 'COUNT', math.min(over, tonumber(ARGV[5]))))
end
if ARGV[4] ~= '' then
  trim(redis.call('XRANGE', KEYS[1], '-', '(' .. ARGV[4] .. '-0', 'COUNT', ARGV[5]))
end
return id
"""
)

# KEYS: log, index, state. ARGV: term, upper bound of the members, count.
# Returns false when the index does not cover the whole log.
_MATCHING_SCRIPT = (
    _LUA_POSITION
    + """
local newest = redis.call('XREVRANGE', KEYS[1], '+', '-', 'COUNT', 1)[1]
if not newest then return {} end
local oldest = redis.call('XRANGE', KEYS[1], '-', '+', 'COUNT', 1)[1]
local state = redis.call('HMGET', KEYS[3], 'since', 'last')
if not state[1] or state[2] ~= newest[1] or position(oldest[1]) < position(state[1]) then
  return false
end
local found = {}
local members = redis.call(
  'ZREVRANGEBYLEX', KEYS[2], ARGV[2], '[' .. ARGV[1], 'LIMIT', 0, tonumber(ARGV[3]))
for _, member in ipairs(members) do
  local at = string.sub(member, #ARGV[1] + 1)
  local ms = string.gsub(string.sub(at, 1, -11), '^0+(%d)', '%1')
  local seq = string.gsub(string.sub(at, -10), '^0+(%d)', '%1')
  local row = redis.call('XRANGE', KEYS[1], ms .. '-' .. seq, ms .. '-' .. seq)[1]
  if row then
    for i = 1, #row[2], 2 do
      if row[2][i] == 'v' then found[#found + 1] = {row[1], row[2][i + 1]} end
    end
  end
end
return found
"""
)


def _term(field: str, value: object) -> str:
    """A short, fixed-length stand-in for a value: keys can be long or hold any character.
    Two values that share one only cost a look, because callers compare the entry itself."""
    digest = hashlib.sha256(str(value).encode("utf-8", "surrogatepass")).hexdigest()
    return INDEXED[field] + digest[:16]


def _position(cursor: str) -> str:
    milliseconds, _, sequence = cursor.partition("-")
    return min(milliseconds.zfill(_MS), "9" * _MS, key=lambda v: (len(v), v)) + min(
        sequence.zfill(_SEQ), "9" * _SEQ, key=lambda v: (len(v), v)
    )


class RedisScoreLog:
    """Implements :class:`fraudlens.core.ports.ScoreLog` on a Redis Stream."""

    def __init__(
        self,
        client: Redis,
        key: str = "fraudlens:scores",
        maxlen: int = 50_000,
        *,
        retention_days: float = 0,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if maxlen < 1:
            msg = "maxlen must be at least 1"
            raise ValueError(msg)
        if retention_days < 0:
            raise ValueError("retention_days must be at least 0 (0 keeps by count only)")
        self.client = client
        self.key = key
        self.maxlen = maxlen
        # FL-73: entries older than this are dropped on append (0: count cap only).
        self.retention_ms = int(retention_days * 86_400_000)
        self._now_ms = now_ms
        self.breaker = breaker
        self._keys = [key, f"{key}:index", f"{key}:indexed"]
        self._record = client.register_script(_RECORD_SCRIPT)
        self._matching = client.register_script(_MATCHING_SCRIPT)

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        key: str = "fraudlens:scores",
        maxlen: int = 50_000,
        socket_timeout: float | None = None,
        retention_days: float = 0,
        breaker: CircuitBreaker | None = None,
    ) -> RedisScoreLog:
        client = connect(url, socket_timeout=socket_timeout)
        return cls(client, key=key, maxlen=maxlen, retention_days=retention_days, breaker=breaker)

    @reachable
    def record(self, entry: Mapping[str, Any]) -> None:
        payload = json.dumps(entry, separators=(",", ":"), allow_nan=False, default=str)
        terms = " ".join(_term(f, entry[f]) for f in INDEXED if entry.get(f) is not None)
        cutoff = max(0, self._now_ms() - self.retention_ms)
        keep_from = str(cutoff) if self.retention_ms else ""
        self._record(keys=self._keys, args=[payload, terms, self.maxlen, keep_from, _TRIM])

    @reachable
    def recent(self, count: int) -> Sequence[Mapping[str, Any]]:
        if count < 1:
            return []
        rows = self.client.xrevrange(self.key, count=count) or []
        entries: list[Mapping[str, Any]] = []
        for _, fields in reversed(rows):
            if fields and FIELD in fields:
                entries.append(json.loads(fields[FIELD]))
        return entries

    @reachable
    def before(self, count: int, cursor: str | None) -> list[tuple[str, Mapping[str, Any]]]:
        rows = self.client.xrevrange(self.key, max=f"({cursor}" if cursor else "+", count=count)
        return [
            (str(position), json.loads(fields[FIELD]) if fields and FIELD in fields else {})
            for position, fields in rows or []
        ]

    @reachable
    def matching(
        self, field: str, value: object, count: int, cursor: str | None
    ) -> list[tuple[str, Mapping[str, Any]]] | None:
        """FL-91: like :meth:`before`, for the entries whose ``field`` may be ``value``."""
        term = _term(field, value)
        # ":" sorts right after "9": the end of the term's own entries.
        upper = f"({term}{_position(cursor)}" if cursor else f"[{term}:"
        rows = cast(
            "list[list[str]] | None",
            self._matching(keys=self._keys, args=[term, upper, count]),
        )
        if rows is None:
            return None
        return [(position, json.loads(payload)) for position, payload in rows]

    def clear(self) -> None:
        self.client.delete(*self._keys)
