"""Idempotency keys in Redis (FL-83): one string per key, shared by every API instance.

``<prefix>:idem:<key>`` is JSON. While the first request runs it holds the request's hash
and a token, for ``pending_ttl_s`` (a crashed instance frees the key by itself); then the
answer replaces it for ``ttl_s``. ``complete`` and ``release`` compare the token first, so
a request that outlived its reservation cannot touch the one that followed.
"""

from __future__ import annotations

import json
import uuid
from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.idempotency import (
    IdempotencyInProgressError,
    IdempotencyKeyReusedError,
    Reservation,
    StoredResponse,
)
from fraudlens.core.ports import TextCipher

# KEYS[1] the key; ARGV[1] our token; ARGV[2] the new value ('' deletes); ARGV[3] its TTL.
_SETTLE_SCRIPT = """
local raw = redis.call('GET', KEYS[1])
if not raw or cjson.decode(raw)['token'] ~= ARGV[1] then return 0 end
if ARGV[2] == '' then redis.call('DEL', KEYS[1]) else
  redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3])
end
return 1
"""


class RedisIdempotencyStore:
    """Implements :class:`fraudlens.core.idempotency.IdempotencyStore`."""

    def __init__(
        self,
        client: Redis,
        prefix: str = "fraudlens:v2",
        *,
        ttl_s: int = 86_400,
        pending_ttl_s: int = 60,
        breaker: CircuitBreaker | None = None,
        cipher: TextCipher | None = None,
    ) -> None:
        if ttl_s < 1 or pending_ttl_s < 1:
            raise ValueError("ttl_s and pending_ttl_s must be positive")
        self.client = client
        self.prefix = prefix.rstrip(":")
        self.ttl_s = ttl_s
        self.pending_ttl_s = pending_ttl_s
        self.breaker = breaker
        self.cipher = cipher  # FL-105: a kept answer can hold a case's notes
        self._settle = client.register_script(_SETTLE_SCRIPT)

    def _name(self, key: str) -> str:
        return f"{self.prefix}:idem:{key}"

    @reachable
    def begin(self, key: str, request_hash: str) -> Reservation | StoredResponse:
        token = uuid.uuid4().hex
        pending = json.dumps({"hash": request_hash, "token": token})
        for _ in range(2):  # twice: the key can expire between the two calls
            if self.client.set(self._name(key), pending, nx=True, ex=self.pending_ttl_s):
                return Reservation(key, token, request_hash)
            raw = cast("str | None", self.client.get(self._name(key)))
            if raw is not None:
                break
        else:
            raise IdempotencyInProgressError("the key is being released; retry")
        stored = json.loads(raw)
        if stored["hash"] != request_hash:
            raise IdempotencyKeyReusedError("this Idempotency-Key was used for another request")
        if "status" not in stored:
            raise IdempotencyInProgressError("the first request with this key is still running")
        body = str(stored["body"])
        return StoredResponse(
            int(stored["status"]), self.cipher.open(body, key) if self.cipher else body
        )

    @reachable
    def complete(self, reservation: Reservation, response: StoredResponse) -> None:
        body = response.body
        if self.cipher is not None:
            body = self.cipher.seal(body, reservation.key)
        done = json.dumps(
            {
                "hash": reservation.request_hash,
                "token": reservation.token,
                "status": response.status,
                "body": body,
            }
        )
        self._settle(keys=[self._name(reservation.key)], args=[reservation.token, done, self.ttl_s])

    @reachable
    def release(self, reservation: Reservation) -> None:
        self._settle(keys=[self._name(reservation.key)], args=[reservation.token, "", 0])
