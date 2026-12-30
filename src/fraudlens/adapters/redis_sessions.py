"""Dashboard sessions and used one-time codes in Redis (FL-94), for every API instance.

``<prefix>:session:<hash of the token>`` names the session's owner and expires with it;
``<prefix>:sessions:<key id>`` is a hash with what the owner sees of each session (FL-104);
``<prefix>:otp:<key id>:<step>`` marks a code as used until it would be refused anyway.

The first of them decides whether a session is open. The list only describes: an entry
without its session is over and is dropped when the list is read.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.twostep import Session

#: Seconds between two notes that a session was used, so reading costs no write each time.
SEEN_EVERY_S = 60.0
_REMEMBERED = 10_000


class RedisSessionStore:
    """Implements :class:`fraudlens.core.twostep.SessionStore`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.breaker = breaker
        self._noted: dict[str, float] = {}  # by this instance, to write once a minute

    def _session(self, name: str) -> str:
        return f"{self.prefix}:session:{name}"

    def _list(self, key_id: str) -> str:
        return f"{self.prefix}:sessions:{key_id}"

    @reachable
    def open(self, owner: str, session: Session, ttl_s: int) -> None:
        listed = self._list(owner.partition(":")[0])
        pipe = self.client.pipeline()
        pipe.set(self._session(session.name), owner, ex=ttl_s)
        pipe.hset(listed, session.name, json.dumps(asdict(session)))
        pipe.expire(listed, ttl_s)  # every session in it is over by then
        pipe.execute()

    @reachable
    def owner(self, name: str) -> str | None:
        return cast("str | None", self.client.get(self._session(name)))

    @reachable
    def close(self, name: str) -> None:
        self.client.delete(self._session(name))
        self._noted.pop(name, None)

    @reachable
    def seen(self, key_id: str, name: str, now: float) -> None:
        if now - self._noted.get(name, 0.0) < SEEN_EVERY_S:
            return
        if len(self._noted) >= _REMEMBERED:
            self._noted.clear()
        self._noted[name] = now
        raw = cast("str | None", self.client.hget(self._list(key_id), name))
        if raw is not None:
            session = replace(Session(**json.loads(raw)), seen_at=now)
            self.client.hset(self._list(key_id), name, json.dumps(asdict(session)))

    @reachable
    def sessions(self, key_id: str) -> Sequence[Session]:
        listed = cast("dict[str, str]", self.client.hgetall(self._list(key_id)))
        if not listed:
            return []
        owners = cast("list[str | None]", self.client.mget([self._session(n) for n in listed]))
        over = [name for name, owner in zip(listed, owners, strict=True) if owner is None]
        if over:
            self.client.hdel(self._list(key_id), *over)
        return [Session(**json.loads(raw)) for name, raw in listed.items() if name not in over]

    @reachable
    def spend(self, code: str, ttl_s: int) -> bool:
        return bool(self.client.set(f"{self.prefix}:otp:{code}", "1", nx=True, ex=ttl_s))
