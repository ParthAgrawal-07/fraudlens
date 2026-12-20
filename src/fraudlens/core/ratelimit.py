"""A token-bucket rate limiter keyed by principal (FL-72, ADR-0023).

In process and bounded: one bucket per key id or client address, the least recently
used buckets dropped beyond ``max_buckets``. One Render instance runs one process, so
this limits the service as a whole there; with several replicas each enforces its own
share (see ADR-0023 for the Redis alternative).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Decision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: float  # 0 when allowed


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
