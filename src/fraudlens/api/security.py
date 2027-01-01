"""Authentication, role checks and rate limits for the routes (FL-72, ADR-0023).

``Guard`` turns an :class:`~fraudlens.core.access.AccessPolicy` into FastAPI dependencies.
A key comes as ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. Failures are RFC
9457 problems: 401 without a valid key, 403 when the key's role lacks the permission, 429
when its rate limit or the client's failed-key limit is spent.

A key with a second factor (FL-94, ADR-0034) opens no route by itself: it is traded, with a
one-time code, for a session token that is sent the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from fraudlens.core.access import (
    ADMIN_PERMISSIONS,
    ANONYMOUS,
    FAILURE_BURST,
    AccessPolicy,
    Permission,
    Principal,
)
from fraudlens.core.ratelimit import Limiters, TokenBucketLimiter
from fraudlens.core.twostep import SESSION_PREFIX, TwoStep
from fraudlens.core.webhooks import InvalidSignatureError

log = logging.getLogger("fraudlens.api.security")

#: FL-104: one answer for every sign-in that fails, so it does not tell someone with a copied
#: key whether the key is right. The audit trail says which part was wrong.
WRONG_SIGN_IN = "The key or the code is not right. Enter the code your app shows now."
WRONG_KEY = "The API key is not valid."
WRONG_KEY_OR_NO_CODE = (
    "The API key is not valid, or it also needs a one-time code: open a session with "
    "POST /v1/sessions."
)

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
        reason: str | None = None,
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
        # FL-104: what our own records say, when the caller is told less.
        self.reason = reason or slug


def local_limiters(policy: AccessPolicy) -> Limiters:
    """The policy's limits counted in this process only."""
    return Limiters(
        requests=(
            TokenBucketLimiter(policy.rate_per_minute, policy.burst)
            if policy.rate_per_minute > 0
            else None
        ),
        failures=TokenBucketLimiter(policy.auth_failures_per_minute, FAILURE_BURST),
        own={k: TokenBucketLimiter(*limit) for k, limit in policy.own_limits().items()},
    )


class Guard:
    """The access checks one app applies. ``limiters`` (FL-90) counts for all instances;
    None counts in this process. ``two_step`` (FL-94) holds the keys with a second factor."""

    def __init__(
        self,
        policy: AccessPolicy,
        limiters: Limiters | None = None,
        two_step: TwoStep | None = None,
    ) -> None:
        self.policy = policy
        self.two_step = two_step
        chosen = limiters or local_limiters(policy)
        self.limiter = chosen.requests
        self.failures = chosen.failures
        self.own = chosen.own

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
            if permission in ADMIN_PERMISSIONS:
                self._admin_gate(request, principal)
            bucket = f"key:{principal.key_id}" if principal.authenticated else None
            self._spend(bucket or f"ip:{self.client(request)}")
            request.state.principal = principal
            return principal

        return check

    def _admin_gate(self, request: Request, principal: Principal) -> None:
        """FL-104: a second gate before the admin routes, for a key that was copied."""
        address = self.client(request)
        if not self.policy.admits_admin(address):
            why = "admin-network", "The admin routes do not answer to this network."
        elif self.policy.admin_second_factor and session_token(request) is None:
            why = "admin-code", "The admin routes need a session opened with a one-time code."
        else:
            return
        raise AccessDeniedError(
            403, why[0], "Forbidden", why[1], audited=True, actor=principal.key_id, client=address
        )

    def signed_in(self) -> Callable[..., Principal]:
        """A dependency for what any key may ask about itself."""

        def check(
            request: Request,
            bearer: HTTPAuthorizationCredentials | None = Depends(_bearer),  # noqa: B008
            api_key: str | None = Depends(_header),
        ) -> Principal:
            principal = self._authenticate(request, bearer, api_key)
            known = principal.authenticated
            self._spend(f"key:{principal.key_id}" if known else f"ip:{self.client(request)}")
            return principal

        return check

    def metrics_check(self) -> Callable[..., Principal]:
        if self.policy.public_metrics or not self.policy.required:
            return lambda: ANONYMOUS
        return self.require(Permission.METRICS)

    def first_step(self) -> Callable[..., Principal]:
        """A dependency for opening a session: the key alone, before its code."""

        def check(
            request: Request,
            bearer: HTTPAuthorizationCredentials | None = Depends(_bearer),  # noqa: B008
            api_key: str | None = Depends(_header),
        ) -> Principal:
            principal = self._authenticate(request, bearer, api_key, opening=True)
            self._spend(f"key:{principal.key_id}")
            return principal

        return check

    def open_session(self, request: Request, principal: Principal, code: str) -> tuple[str, int]:
        """A session's token and its length in seconds; 401 when the code is not right."""
        if self.two_step is None or not self.two_step.covers(principal):
            raise AccessDeniedError(
                409,
                "no-second-factor",
                "No second factor",
                f"The key {principal.key_id!r} has no second factor: use it directly.",
            )
        # Per key as well as per address: a code has a million values, and someone who has
        # the key could try them from many addresses.
        address, attempts = self.client(request), f"code:{principal.key_id}"
        if self.failures.blocked(attempts):
            raise _too_many("too-many-codes", 60.0, "Too many wrong codes for this key; wait.")
        device = describe_device(request.headers.get("user-agent", ""))
        token = self.two_step.open(principal, code, device=device, client=address)
        if token is None:
            self.failures.hit(attempts)
            self.failures.hit(address)
            raise _wrong_sign_in(address, "wrong-code", principal.key_id)
        return token, self.two_step.ttl_s

    def close_session(self, request: Request) -> None:
        token = session_token(request)
        if self.two_step and token:
            self.two_step.close(token)

    def check_signature(self, request: Request, verify: Callable[[], None]) -> None:
        """FL-95: run a webhook's signature check with the limits that wrong keys have."""
        address = self.client(request)
        if self.failures.blocked(address):
            raise _too_many(
                "too-many-failed-keys", 60.0, "Too many requests that were not signed; wait."
            )
        try:
            verify()
        except InvalidSignatureError as error:
            self.failures.hit(address)
            raise AccessDeniedError(
                401, "invalid-signature", "Unauthorized", str(error), audited=True, client=address
            ) from error
        self._spend("key:webhook")

    def _resume(self, token: str, address: str) -> Principal:
        principal = self.two_step.resume(token) if self.two_step else None
        if principal is None:
            self.failures.hit(address)
            raise AccessDeniedError(
                401,
                "session-over",
                "Unauthorized",
                "The session is over. Sign in again with the key and a new code.",
                {"WWW-Authenticate": 'Bearer realm="fraudlens", error="invalid_token"'},
                audited=True,
                client=address,
            )
        return principal

    def _authenticate(
        self,
        request: Request,
        bearer: HTTPAuthorizationCredentials | None,
        api_key: str | None,
        *,
        opening: bool = False,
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
        if presented.startswith(SESSION_PREFIX) and not opening:
            return self._resume(presented, address)
        principal = self.policy.keyring.authenticate(presented)
        if principal is None:
            self.failures.hit(address)
            log.warning("invalid API key", extra={"client": address, "path": request.url.path})
            if opening:
                raise _wrong_sign_in(address, "wrong-key")
            raise self._refused_key(address, "unauthorized", audited=True)
        if not opening and self.two_step and self.two_step.covers(principal):
            # Counted like a wrong key, or the count would tell the two apart.
            self.failures.hit(address)
            raise self._refused_key(address, "second-factor-required")
        return principal

    def _refused_key(
        self, address: str, reason: str, *, audited: bool = False
    ) -> AccessDeniedError:
        """One answer for a wrong key and for a right one without its code (FL-104)."""
        return AccessDeniedError(
            401,
            "key-or-code" if self.two_step else "unauthorized",
            "Unauthorized",
            WRONG_KEY_OR_NO_CODE if self.two_step else WRONG_KEY,
            {"WWW-Authenticate": 'Bearer realm="fraudlens", error="invalid_token"'},
            audited=audited,
            client=address,
            reason=reason,
        )

    def spend_by_address(self, request: Request) -> None:
        """The rate limit for a route that asks for no key."""
        self._spend(f"ip:{self.client(request)}")

    def _spend(self, bucket: str) -> None:
        limiter = self.own.get(bucket.removeprefix("key:"), self.limiter)
        if limiter is None:
            return
        decision = limiter.hit(bucket)
        if not decision.allowed:
            raise _too_many(
                "rate-limited",
                decision.retry_after_s,
                "The rate limit for this client is spent; retry after the given seconds.",
                limit=decision.limit,
            )


def session_token(request: Request) -> str | None:
    """Return the session credential, following the same header precedence as Guard."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    # Guard uses a nonempty Bearer credential before falling back to X-API-Key.
    if scheme.lower() != "bearer" or not token:
        token = request.headers.get("x-api-key", "")
    return token if token.startswith(SESSION_PREFIX) else None


_BROWSERS = (("Edg", "Edge"), ("OPR/", "Opera"), ("Firefox/", "Firefox"), ("Chrome/", "Chrome"))
_SYSTEMS = (
    ("iPhone", "iPhone"),
    ("iPad", "iPad"),
    ("Android", "Android"),
    ("Windows", "Windows"),
    ("Mac OS X", "Mac"),
    ("CrOS", "ChromeOS"),
    ("Linux", "Linux"),
)


def describe_device(agent: str) -> str:
    """``Chrome on Windows``: enough of a User-Agent for its owner to know the device."""

    def first(names: tuple[tuple[str, str], ...]) -> str:
        return next((name for mark, name in names if mark in agent), "")

    browser = first(_BROWSERS) or ("Safari" if "Safari/" in agent else "")
    system = first(_SYSTEMS)
    if browser and system:
        return f"{browser} on {system}"
    program = agent.split("/", 1)[0].strip()[:40]
    return browser or system or (program if program.isprintable() else "") or "Unknown device"


def _wrong_sign_in(client: str, reason: str, actor: str | None = None) -> AccessDeniedError:
    return AccessDeniedError(
        401,
        "sign-in-failed",
        "Unauthorized",
        WRONG_SIGN_IN,
        audited=True,
        actor=actor,
        client=client,
        reason=reason,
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
