"""A token-bucket rate limiter keyed by principal (FL-72, ADR-0023).

``TokenBucketLimiter`` is in process and bounded: one bucket per key id or client address,
the least recently used buckets dropped beyond ``max_buckets``. With several API instances
each has its own buckets, so the API runs on buckets in Redis
(:class:`fraudlens.adapters.redis_ratelimit.RedisTokenBucketLimiter`) and this one is what
``FallbackLimiter`` uses while Redis cannot be reached (FL-90).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from fraudlens.core.features.online import FeatureStoreUnavailableError

log = logging.getLogger("fraudlens.ratelimit")


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: float  # 0 when allowed


class RateLimiter(Protocol):
    def hit(self, key: str, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens of ``key``'s bucket if it has them."""
        ...

    def blocked(self, key: str, cost: float = 1.0) -> bool:
        """True when ``key`` could not spend ``cost`` now; spends nothing."""
        ...


@dataclass(frozen=True, slots=True)
class Limiters:
    requests: RateLimiter | None  # per key or client address; None: no limit
    failures: RateLimiter  # wrong API keys, per client address
    own: Mapping[str, RateLimiter] = field(default_factory=dict)  # FL-106: per key id


class TokenBucketLimiter:
    """``rate_per_minute`` requests a minute per key, with bursts up to ``burst``."""

    def __init__(
        self,
        rate_per_minute: float,
        burst: int,
        *,
        max_buckets: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_minute <= 0 or burst < 1 or max_buckets < 1:
            raise ValueError("rate, burst and max_buckets must be positive")
        self.rate = rate_per_minute / 60.0
        self.burst = burst
        self.max_buckets = max_buckets
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens of ``key``'s bucket if it has them."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.pop(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - last) * self.rate)
            allowed = tokens >= cost
            if allowed:
                tokens -= cost
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self.max_buckets:
                self._buckets.popitem(last=False)
        retry = 0.0 if allowed else (cost - tokens) / self.rate
        return Decision(allowed, self.burst, int(tokens), retry)

    def blocked(self, key: str, cost: float = 1.0) -> bool:
        """True when ``key`` could not spend ``cost`` now; spends nothing."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
        return min(float(self.burst), tokens + (now - last) * self.rate) < cost

    def __len__(self) -> int:
        return len(self._buckets)


class FallbackLimiter:
    """The shared limiter, or this instance's own buckets while the shared one cannot be
    reached. Losing Redis loosens the limit to one per instance; it never lifts it, and it
    never refuses a request by itself."""

    def __init__(self, shared: RateLimiter, local: RateLimiter) -> None:
        self.shared = shared
        self.local = local
        self._down = False

    def hit(self, key: str, cost: float = 1.0) -> Decision:
        return self._ask(lambda limiter: limiter.hit(key, cost))

    def blocked(self, key: str, cost: float = 1.0) -> bool:
        return self._ask(lambda limiter: limiter.blocked(key, cost))

    def _ask[T](self, question: Callable[[RateLimiter], T]) -> T:
        try:
            answer = question(self.shared)
        except FeatureStoreUnavailableError:
            if not self._down:  # once per outage, not per request
                log.warning("shared rate limits cannot be reached; limiting per instance")
            self._down = True
            return question(self.local)
        self._down = False
        return answer
