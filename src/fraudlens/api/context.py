"""The id of the request being handled, for logs and responses."""

from __future__ import annotations

from contextvars import ContextVar

REQUEST_ID: ContextVar[str | None] = ContextVar("fraudlens_request_id", default=None)
#: FL-86: the request's OpenTelemetry trace id, when tracing is on.
TRACE_ID: ContextVar[str | None] = ContextVar("fraudlens_trace_id", default=None)


def current_trace_id() -> str | None:
    return TRACE_ID.get()


def current_request_id() -> str | None:
    return REQUEST_ID.get()
