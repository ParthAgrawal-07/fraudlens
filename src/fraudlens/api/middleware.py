"""Pure ASGI middleware: request ids, access logs, HTTP metrics, last-resort 500s.

Pure ASGI rather than ``BaseHTTPMiddleware`` so it adds no task per request and keeps
the request's context variables. It sits inside Starlette's error middleware, so it also
turns an unexpected exception into a problem response that still carries the request id.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraudlens.api.context import REQUEST_ID, TRACE_ID
from fraudlens.api.csp import HEADER as POLICY
from fraudlens.api.csp import NOTHING
from fraudlens.api.metrics import ApiMetrics
from fraudlens.api.problems import MEDIA_TYPE
from fraudlens.core.ports import RequestSpan, Tracer

HEADER = "x-request-id"
#: A client's request id is kept only when it is short and plain, so it is safe to log.
VALID_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

#: FL-72: sent with every response.
SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    # FL-99: a browser that was here once asks for https by itself for a year. Browsers ignore
    # this over plain http, so a local run is not affected.
    (b"strict-transport-security", b"max-age=31536000"),
]
_POLICY = POLICY.lower().encode()

#: FL-86: probes and scrapes are not traced; they would drown the requests that matter. FL-100:
#: and never refused, or a busy instance would look like a dead one.
UNTRACED = frozenset({"/health", "/ready", "/metrics"})

log = logging.getLogger("fraudlens.api.access")
errors = logging.getLogger("fraudlens.api")


def request_id_from(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name == HEADER.encode():
            candidate: str = bytes(value).decode("latin-1")
            if VALID_ID.fullmatch(candidate):
                return candidate
            break
    return str(uuid.uuid4().hex)


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, metrics: ApiMetrics, tracer: Tracer | None = None) -> None:
        self.app = app
        self.metrics = metrics
        self.tracer = tracer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = request_id_from(scope)
        span = self._span(scope, request_id)
        scope.setdefault("state", {}).update(request_id=request_id, span=span)
        token = REQUEST_ID.set(request_id)
        trace_token = TRACE_ID.set(span.trace_id if span else None)
        failure: Exception | None = None
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = int(message["status"])
                response_started = True
                headers = list(message.get("headers", []))
                headers.append((HEADER.encode(), request_id.encode()))
                headers.extend(SECURITY_HEADERS)
                if not any(name.lower() == _POLICY for name, _ in headers):
                    headers.append((_POLICY, NOTHING.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as error:
            failure = error
            errors.exception(
                "unhandled error", extra={"request_id": request_id, "path": scope.get("path")}
            )
            status = 500
            if not response_started:
                await _internal_error(send_with_id, request_id, scope.get("path", ""))
        finally:
            elapsed = time.perf_counter() - started
            route = _route(scope)
            method = scope.get("method", "")
            self.metrics.requests.labels(method, route, str(status)).inc()
            self.metrics.latency.labels(method, route).observe(elapsed)
            log.info(
                "%s %s %d",
                method,
                scope.get("path", ""),
                status,
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": scope.get("path", ""),
                    "route": route,
                    "status": status,
                    "duration_ms": round(elapsed * 1000, 3),
                },
            )
            if span is not None:
                span.end(route=route, status=status, error=failure)
            TRACE_ID.reset(trace_token)
            REQUEST_ID.reset(token)

    def _span(self, scope: Scope, request_id: str) -> RequestSpan | None:
        path = scope.get("path", "")
        if self.tracer is None or path in UNTRACED:
            return None
        headers = {
            bytes(name).decode("latin-1"): bytes(value).decode("latin-1")
            for name, value in scope.get("headers", [])
            if name in (b"traceparent", b"tracestate")
        }
        return self.tracer.request(scope.get("method", ""), path, headers, request_id)


def _route(scope: Scope) -> str:
    route: Any = scope.get("route")
    path = getattr(route, "path", None)
    return str(path) if path else "unmatched"


async def _internal_error(send: Send, request_id: str, path: str) -> None:
    await _send_problem(
        send,
        500,
        {
            "type": "about:blank",
            "title": "Internal Server Error",
            "detail": "The request could not be completed. Quote the request id if you report it.",
            "instance": path,
            "request_id": request_id,
        },
    )


async def _send_problem(
    send: Send,
    status: int,
    problem: dict[str, Any],
    headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    """An RFC 9457 problem as raw ASGI messages, for middleware that has no Response."""
    body = json.dumps({**problem, "status": status}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", MEDIA_TYPE.encode()),
                (b"content-length", str(len(body)).encode()),
                *(headers or []),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _scoped_problem(scope: Scope, slug: str, title: str, detail: str) -> dict[str, Any]:
    problem: dict[str, Any] = {
        "type": f"/problems/{slug}",
        "title": title,
        "detail": detail,
        "instance": scope.get("path", ""),
    }
    request_id = scope.get("state", {}).get("request_id")
    return {**problem, "request_id": request_id} if request_id else problem


class RequestTimeoutMiddleware:
    """FL-84: answer 504 when a request has not started to answer after ``seconds``.

    Routes run in threads, which cannot be stopped, so the work is left to finish and its
    late answer is dropped: the client is free at once, and a payment that was scored late
    is found again by a retry with the same Idempotency-Key. A timer per request, not a
    task, so a request that answers in time pays almost nothing.
    """

    def __init__(self, app: ASGIApp, seconds: float) -> None:
        self.app = app
        self.seconds = seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False
        late: asyncio.Task[None] | None = None

        async def guarded(message: Message) -> None:
            nonlocal started
            if late is None:
                started = True
                await send(message)

        def expire() -> None:
            nonlocal late
            if not started:
                late = asyncio.ensure_future(self._timed_out(scope, send))

        timer = asyncio.get_running_loop().call_later(self.seconds, expire)
        try:
            await self.app(scope, receive, guarded)
        finally:
            timer.cancel()
            if late is not None:
                await late

    async def _timed_out(self, scope: Scope, send: Send) -> None:
        detail = (
            f"No answer after {self.seconds:g} seconds. The work may still finish: retry with "
            "the same Idempotency-Key to get its answer."
        )
        await _send_problem(
            send,
            504,
            _scoped_problem(scope, "request-timeout", "Gateway Timeout", detail),
            [(b"retry-after", b"1")],
        )


class BodyLimitMiddleware:
    """FL-72: refuse request bodies over ``max_bytes`` with a 413 problem.

    The declared Content-Length is checked first; a body without one (chunked) is read up
    to the limit and replayed to the app, so an oversized upload never reaches parsing.
    FL-84: a body that has not arrived after ``timeout_s`` is refused with 408, so a client
    that sends one byte at a time cannot hold the connection.
    """

    def __init__(self, app: ASGIApp, max_bytes: int, timeout_s: float = 10.0) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return
        declared = _content_length(scope)
        if declared is not None and declared > self.max_bytes:
            await self._too_large(scope, send)
            return
        try:
            async with asyncio.timeout(self.timeout_s):
                body = await self._read(receive)
        except TimeoutError:
            detail = f"The body did not arrive within {self.timeout_s:g} seconds."
            refusal = _scoped_problem(scope, "body-timeout", "Request Timeout", detail)
            await _send_problem(send, 408, refusal, [(b"connection", b"close")])
            return
        if body is None:
            await self._too_large(scope, send)
            return
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)

    async def _read(self, receive: Receive) -> bytes | None:
        """The whole body, or None once it passes the limit."""
        chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                break
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self.max_bytes:
                return None
            chunks.append(chunk)
            more = bool(message.get("more_body", False))
        return b"".join(chunks)

    async def _too_large(self, scope: Scope, send: Send) -> None:
        detail = f"The body must be at most {self.max_bytes} bytes."
        refusal = _scoped_problem(scope, "payload-too-large", "Payload Too Large", detail)
        await _send_problem(send, 413, refusal, [(b"connection", b"close")])


class RequestCapMiddleware:
    """FL-100: work on at most ``limit`` requests at a time and refuse the rest with a 503.

    The routes run on 40 threads; more requests than that wait for one. Without an end to
    that queue, a burst makes every caller wait until the 15-second timeout, and the work is
    done for answers nobody reads any more. A refusal costs almost nothing and says when to
    come back. Probes are always let in, so a busy instance is not taken for a dead one.

    It sits inside the timeout and the body limit: a request that timed out still counts until
    its thread is done, and a client that sends its body slowly holds no place.
    """

    def __init__(self, app: ASGIApp, limit: int, on_refusal: Callable[[], None]) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.app = app
        self.limit = limit
        self.on_refusal = on_refusal
        self.running = 0  # changed on the event loop only, so it needs no lock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in UNTRACED:
            await self.app(scope, receive, send)
            return
        if self.running >= self.limit:
            self.on_refusal()
            detail = "Too many requests are being worked on. Nothing was done; send it again."
            refusal = _scoped_problem(scope, "overloaded", "Service Unavailable", detail)
            await _send_problem(send, 503, refusal, [(b"retry-after", b"1")])
            return
        self.running += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.running -= 1


class DashboardLaneMiddleware:
    """FL-106: payments first. At most ``limit`` requests of the dashboard and the admins are
    worked on at a time, and the next ones wait for one of those to end.

    All routes share 40 threads. Scoring takes milliseconds, a trend over 50,000 scores takes
    seconds, so a few open dashboards could hold every thread while payments wait. Waiting
    here holds no thread and no place in the cap. Whoever waits longer than ``patience_s``, or
    finds ``4 * limit`` waiting, gets 503 with ``Retry-After``, and the pages ask again.
    """

    #: What people look at; all else (scores, labels, webhooks, pages) is not held up.
    PATHS = ("/v1/transactions", "/v1/trends", "/v1/cases", "/v1/audit", "/v1/errors")

    def __init__(
        self, app: ASGIApp, limit: int, on_refusal: Callable[[], None], patience_s: float = 5.0
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.app = app
        self.limit = limit
        self.on_refusal = on_refusal
        self.patience_s = patience_s
        self.waiting = 0
        self._places = asyncio.Semaphore(limit)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope.get("path", "").startswith(self.PATHS):
            await self.app(scope, receive, send)
            return
        if not await self._enter():
            self.on_refusal()
            detail = "Many dashboard requests are being worked on. Nothing was done; try again."
            refusal = _scoped_problem(scope, "overloaded", "Service Unavailable", detail)
            await _send_problem(send, 503, refusal, [(b"retry-after", b"1")])
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self._places.release()

    async def _enter(self) -> bool:
        if self.waiting >= 4 * self.limit:
            return False
        self.waiting += 1
        try:
            async with asyncio.timeout(self.patience_s):
                await self._places.acquire()
        except TimeoutError:
            return False
        finally:
            self.waiting -= 1
        return True


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(bytes(value))
            except ValueError:
                return None
    return None
