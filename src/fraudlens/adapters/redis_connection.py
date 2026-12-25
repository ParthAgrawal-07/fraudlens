"""Redis clients that survive a failover (FL-73, ADR-0024).

``connect`` understands three URL forms:

- ``redis://`` and ``rediss://`` (TLS): one server, as before;
- ``redis+sentinel://host1:26379,host2:26379/<master>/<db>``: Redis Sentinel. The client
  asks the sentinels for the current primary on every reconnect, so a promoted replica is
  found without a restart (``rediss+sentinel://`` for TLS to the data nodes).

Every client retries a command that failed to connect, with exponential backoff, and
checks idle connections before use. A retried write that had already been applied comes
back as a duplicate (409), which the API documents as "already recorded".
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from redis import Redis
from redis.backoff import ExponentialBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError
from redis.retry import Retry
from redis.sentinel import Sentinel

from fraudlens.core.breaker import CircuitBreaker
from fraudlens.core.features.online import FeatureStoreUnavailableError

SENTINEL_SCHEMES = {"redis+sentinel", "rediss+sentinel"}


def reachable[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """Turn a Redis failure into the core's :class:`FeatureStoreUnavailableError`, so the
    API answers 503 with ``Retry-After`` instead of 500.

    For methods of an adapter. If it has a ``breaker`` (FL-73), an open circuit fails at
    once without calling Redis.
    """

    @wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        breaker: CircuitBreaker | None = getattr(args[0], "breaker", None)
        if breaker is not None and not breaker.allow():
            msg = f"the {breaker.name} circuit is open after repeated failures"
            raise FeatureStoreUnavailableError(msg)
        try:
            result = method(*args, **kwargs)
        except RedisError as error:
            if breaker is not None:
                breaker.failure()
            msg = f"Redis operation failed ({type(error).__name__})"
            raise FeatureStoreUnavailableError(msg) from error
        except Exception:
            # Redis answered and the answer was a refusal (a duplicate, an unknown id). A
            # half-open trial call must still settle, or the circuit would stay open.
            if breaker is not None:
                breaker.success()
            raise
        if breaker is not None:
            breaker.success()
        return result

    return wrapper


def _retry(retries: int) -> Retry:
    # Only connection failures: a timeout after a command was sent may have applied it.
    return Retry(ExponentialBackoff(cap=0.5, base=0.05), retries, (RedisConnectionError,))


def connect(
    url: str,
    *,
    socket_timeout: float | None = None,
    retries: int = 2,
    health_check_interval: int = 30,
) -> Redis:
    """A ``decode_responses=True`` client for ``url`` with retries on connection loss."""
    if retries < 0:
        raise ValueError("retries must be at least 0")
    common: dict[str, Any] = {
        "decode_responses": True,
        "socket_timeout": socket_timeout,
        "socket_connect_timeout": socket_timeout,
        "retry": _retry(retries),
        "retry_on_error": [RedisConnectionError],
        "health_check_interval": health_check_interval,
    }
    parts = urlsplit(url)
    if parts.scheme not in SENTINEL_SCHEMES:
        return Redis.from_url(url, **common)
    hosts = []
    for item in parts.netloc.rsplit("@", 1)[-1].split(","):
        host, _, port = item.rpartition(":")
        hosts.append((host or item, int(port) if host else 26379))
    path = [p for p in parts.path.split("/") if p]
    if not path:
        raise ValueError("a sentinel URL names the master: redis+sentinel://hosts/<master>/<db>")
    master = unquote(path[0])
    db = int(path[1]) if len(path) > 1 else 0
    password = unquote(parts.password) if parts.password else None
    username = unquote(parts.username) if parts.username else None
    query = parse_qs(parts.query)
    sentinel_password = query.get("sentinel_password", [None])[0]
    sentinel = Sentinel(
        hosts,
        socket_timeout=socket_timeout,
        sentinel_kwargs={"socket_timeout": socket_timeout, "password": sentinel_password},
    )
    client: Redis = sentinel.master_for(
        master,
        db=db,
        username=username,
        password=password,
        ssl=parts.scheme.startswith("rediss"),
        **common,
    )
    return client
