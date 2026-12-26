"""Tracing port: one span per HTTP request, with the scoring stages inside it (FL-86).

The API records what it measured anyway; an adapter turns it into spans and sends them.
"""

from collections.abc import Mapping
from typing import Protocol


class RequestSpan(Protocol):
    trace_id: str  # 32 hex characters, for the logs

    def stages(self, timings_ms: Mapping[str, float]) -> None:
        """Add one child span per stage. The stages ran one after the other, ending now."""
        ...

    def end(self, *, route: str, status: int, error: BaseException | None = None) -> None:
        """Finish the span with the route template and the status the client got."""
        ...


class Tracer(Protocol):
    def request(
        self, method: str, path: str, headers: Mapping[str, str], request_id: str
    ) -> RequestSpan:
        """Start the span of one request, as part of the caller's trace if it sent one
        (W3C ``traceparent``)."""
        ...

    def close(self) -> None:
        """Send what is left and stop."""
        ...
