"""Authentication, role checks and rate limits for the routes (FL-72, ADR-0023).

``Guard`` turns an :class:`~fraudlens.core.access.AccessPolicy` into FastAPI dependencies.
A key comes as ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. Failures are RFC
9457 problems: 401 without a valid key, 403 when the key's role lacks the permission, 429
when its rate limit or the client's failed-key limit is spent.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from fraudlens.core.access import (
    ANONYMOUS,
    FAILURE_BURST,
    AccessPolicy,
    Permission,
    Principal,
)
from fraudlens.core.ratelimit import Limiters, TokenBucketLimiter

log = logging.getLogger("fraudlens.api.security")

_bearer = HTTPBearer(auto_error=False, description="An API key: Bearer flk_...")
_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="An API key.")
#: Client addresses kept short so a forged header cannot fill the logs or the buckets.
_MAX_ADDRESS = 64


class AccessDeniedError(Exception):
    """A request the access policy refuses; rendered as a problem by the app."""

    def __init__(
        self,
        status: int,
        slug: str,
        title: str,
        detail: str,
        headers: dict[str, str] | None = None,
        *,
        audited: bool = False,
        actor: str | None = None,
        client: str | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.slug = slug
        self.title = title
        self.detail = detail
        self.headers = headers
        # FL-73: refusals worth a trail (a wrong key, a role overreach, a lockout).
        self.audited = audited
        self.actor = actor
        self.client = client


def local_limiters(policy: AccessPolicy) -> Limiters:
    """The policy's limits counted in this process only."""
    return Limiters(
        requests=(
            TokenBucketLimiter(policy.rate_per_minute, policy.burst)
            if policy.rate_per_minute > 0
            else None
        ),
        failures=TokenBucketLimiter(policy.auth_failures_per_minute, FAILURE_BURST),
    )


class Guard:
    """The access checks one app applies. ``limiters`` (FL-90) counts for all instances;
    None counts in this process."""

    def __init__(self, policy: AccessPolicy, limiters: Limiters | None = None) -> None:
        self.policy = policy
        chosen = limiters or local_limiters(policy)
        self.limiter = chosen.requests
        self.failures = chosen.failures

    def client(self, request: Request) -> str:
        if self.policy.trust_proxy_headers:
            forwarded = self.policy.forwarded_client(
                request.headers.getlist(self.policy.client_ip_header)
            )
            if forwarded is not None:
                return forwarded
        host = request.client.host if request.client else "unknown"
        return host[:_MAX_ADDRESS]

    def require(self, permission: Permission) -> Callable[..., Principal]:
        """A dependency that returns the caller's principal or raises AccessDeniedError."""

        def check(
            request: Request,
            bearer: HTTPAuthorizationCredentials | None = Depends(_bearer),  # noqa: B008
            api_key: str | None = Depends(_header),
        ) -> Principal:
            principal = self._authenticate(request, bearer, api_key)
            if not principal.may(permission):
                raise AccessDeniedError(
                    403,
                    "forbidden",
                    "Forbidden",
                    f"The key {principal.key_id!r} ({principal.role.value}) may not "
                    f"{permission.value}.",
                    audited=True,
                    actor=principal.key_id,
                    client=self.client(request),
                )
            bucket = f"key:{principal.key_id}" if principal.authenticated else None
            self._spend(bucket or f"ip:{self.client(request)}")
            request.state.principal = principal
            return principal

        return check

    def metrics_check(self) -> Callable[..., Principal]:
        if self.policy.public_metrics or not self.policy.required:
            return lambda: ANONYMOUS
        return self.require(Permission.METRICS)

    def _authenticate(
        self,
        request: Request,
        bearer: HTTPAuthorizationCredentials | None,
        api_key: str | None,
    ) -> Principal:
        if not self.policy.required:
            return ANONYMOUS
        address = self.client(request)
        if self.failures.blocked(address):
            # Not audited: each invalid key before the lockout already was.
            raise _too_many(
                "too-many-failed-keys", 60.0, "Too many requests with invalid keys; wait."
            )
        presented = bearer.credentials if bearer is not None else api_key
        if not presented:
            raise AccessDeniedError(
                401,
                "unauthorized",
                "Unauthorized",
                "Send an API key as 'Authorization: Bearer <key>' or 'X-API-Key'.",
                {"WWW-Authenticate": 'Bearer realm="fraudlens"'},
            )
        principal = self.policy.keyring.authenticate(presented)
        if principal is None:
            self.failures.hit(address)
            log.warning("invalid API key", extra={"client": address, "path": request.url.path})
            raise AccessDeniedError(
                401,
                "unauthorized",
                "Unauthorized",
                "The API key is not valid.",
                {"WWW-Authenticate": 'Bearer realm="fraudlens", error="invalid_token"'},
                audited=True,
                client=address,
            )
        return principal

    def _spend(self, bucket: str) -> None:
        if self.limiter is None:
            return
        decision = self.limiter.hit(bucket)
        if not decision.allowed:
            raise _too_many(
                "rate-limited",
                decision.retry_after_s,
                "The rate limit for this client is spent; retry after the given seconds.",
                limit=decision.limit,
            )


def _too_many(
    slug: str, retry_after_s: float, detail: str, *, limit: int | None = None
) -> AccessDeniedError:
    seconds = str(max(1, int(retry_after_s + 0.999)))
    headers = {"Retry-After": seconds}
    if limit is not None:
        headers["RateLimit-Limit"] = str(limit)
        headers["RateLimit-Remaining"] = "0"
    return AccessDeniedError(429, slug, "Too Many Requests", detail, headers)
