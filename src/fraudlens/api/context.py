"""The id of the request being handled, for logs and responses."""

from __future__ import annotations

from contextvars import ContextVar

REQUEST_ID: ContextVar[str | None] = ContextVar("fraudlens_request_id", default=None)


def current_request_id() -> str | None:
    return REQUEST_ID.get()
