"""Token buckets in Redis, shared by every API instance (FL-90, ADR-0023).

``<prefix>:rate:<scope>:<key>`` is a hash with the tokens left (``t``) and when they were
counted (``at``, Redis's own clock in milliseconds, so the instances' clocks do not matter).
One script reads, refills and spends, so two instances cannot spend the same token. A bucket
expires once it would be full again.
"""

from __future__ import annotations

from typing import cast

from redis import Redis

from fraudlens.adapters.redis_connection import reachable
from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.ratelimit import Decision

# KEYS[1] the bucket; ARGV[1] tokens per millisecond; ARGV[2] burst; ARGV[3] cost;
# ARGV[4] 1 to spend, 0 to look. Returns whether it was allowed and the tokens left.
_BUCKET_SCRIPT = """
local rate, burst, cost = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local held = redis.call('HMGET', KEYS[1], 't', 'at')
local tokens = burst
if held[1] then
  tokens = math.min(burst, tonumber(held[1]) + math.max(0, now - tonumber(held[2])) * rate)
end
local allowed = tokens >= cost
if ARGV[4] == '1' then
  if allowed then tokens = tokens - cost end
  redis.call('HSET', KEYS[1], 't', tostring(tokens), 'at', string.format('%.0f', now))
  redis.call('PEXPIRE', KEYS[1], math.ceil((burst - tokens) / rate) + 1000)
end
return {allowed and 1 or 0, tostring(tokens)}
"""


class RedisTokenBucketLimiter:
    """Implements :class:`fraudlens.core.ratelimit.RateLimiter`; raises
    ``FeatureStoreUnavailableError`` when Redis cannot be reached."""

    def __init__(
        self,
        client: Redis,
        rate_per_minute: float,
        burst: int,
        *,
        scope: str,
        prefix: str = "fraudlens:v2",
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if rate_per_minute <= 0 or burst < 1:
            raise ValueError("rate and burst must be positive")
        self.client = client
        self.rate = rate_per_minute / 60.0
        self.burst = burst
        self.scope = scope
        self.prefix = prefix.rstrip(":")
        self.breaker = breaker
        self._bucket = client.register_script(_BUCKET_SCRIPT)

    def hit(self, key: str, cost: float = 1.0) -> Decision:
        allowed, tokens = self._ask(key, cost, spend=True)
        retry = 0.0 if allowed else (cost - tokens) / self.rate
        return Decision(allowed, self.burst, int(tokens), retry)

    def blocked(self, key: str, cost: float = 1.0) -> bool:
        return not self._ask(key, cost, spend=False)[0]

    @reachable
    def _ask(self, key: str, cost: float, *, spend: bool) -> tuple[bool, float]:
        answer = self._bucket(
            keys=[f"{self.prefix}:rate:{self.scope}:{key}"],
            args=[repr(self.rate / 1000.0), self.burst, cost, int(spend)],
        )
        allowed, tokens = cast("tuple[int, str]", answer)
        return bool(allowed), float(tokens)
