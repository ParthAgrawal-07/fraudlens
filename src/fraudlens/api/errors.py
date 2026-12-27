"""Collecting errors and showing them to an admin (FL-96, ADR-0036).

:class:`ErrorCollector` is a log handler: whatever the package logs with a traceback, a
request that failed or a background job, is reported without the code there knowing. It hands
reports to one thread, so a slow Redis never delays a request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response
from pydantic import BaseModel, Field

from fraudlens.api.context import current_request_id
from fraudlens.api.metrics import ApiMetrics
from fraudlens.api.security import AccessDeniedError, Guard
from fraudlens.core.access import Permission, Principal
from fraudlens.core.errors import MAX_MESSAGE, ErrorReport, ErrorTracker, report_exception, scrub
from fraudlens.core.flags import PAGE_ERRORS, FeatureFlags

log = logging.getLogger("fraudlens.api.errors")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ErrorCollector(logging.Handler):
    def __init__(
        self,
        tracker: ErrorTracker | None,
        metrics: ApiMetrics,
        build: str = "",
        capacity: int = 256,
    ) -> None:
        super().__init__(level=logging.ERROR)
        self.tracker = tracker
        self.metrics = metrics
        self.build = build
        self.queue: Queue[ErrorReport] = Queue(maxsize=capacity)
        self.stopping = Event()
        self.worker: Thread | None = None

    def start(self) -> None:
        self.stopping.clear()
        logging.getLogger("fraudlens").addHandler(self)
        if self.tracker is not None:
            self.worker = Thread(
                name="errors", target=self._consume, args=(self.tracker,), daemon=True
            )
            self.worker.start()

    def stop(self) -> None:
        logging.getLogger("fraudlens").removeHandler(self)
        self.stopping.set()
        if self.worker is not None:
            self.worker.join(timeout=2)

    def emit(self, record: logging.LogRecord) -> None:
        error = record.exc_info[1] if record.exc_info else None
        if error is None:
            return
        self.add(
            report_exception(
                error,
                at=_now(),
                message=record.getMessage(),
                path=str(getattr(record, "path", "") or ""),
                request_id=str(getattr(record, "request_id", "") or current_request_id() or ""),
                build=self.build,
            )
        )

    def add(self, report: ErrorReport) -> None:
        self.metrics.errors.labels(report.kind).inc()
        if self.tracker is None:
            return
        try:
            self.queue.put_nowait(report)
        except Full:
            log.warning("too many errors at once; this one is only in the log")

    def _consume(self, tracker: ErrorTracker) -> None:
        while not self.stopping.is_set() or not self.queue.empty():
            try:
                report = self.queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                tracker.record(report)
            except Exception:
                # A warning, not an error: an error here would come straight back.
                log.warning("error report not stored", exc_info=True)


class BrowserErrorIn(BaseModel):
    type: str = Field(default="Error", max_length=100)
    message: str = Field(max_length=2000)
    where: str = Field(default="", max_length=300, description="File and line, if known.")
    page: str = Field(default="", max_length=200, description="The page's path.")


class ErrorGroupOut(BaseModel):
    fingerprint: str
    kind: str
    type: str
    message: str
    where: str
    count: int
    first_at: str
    first_build: str
    last_at: str
    last_build: str
    path: str
    request_id: str = Field(description="Of the latest one; look it up in the logs.")
    trace: str


class ErrorsOut(BaseModel):
    enabled: bool = Field(description="False when no error tracker is configured.")
    errors: list[ErrorGroupOut] = Field(description="Most recently seen first.")


def add_error_routes(
    app: FastAPI,
    guard: Guard,
    collector: ErrorCollector,
    audit_record: Callable[[dict[str, Any]], None],
    flags: FeatureFlags,
) -> None:
    @app.post("/v1/client-errors", status_code=204, tags=["errors"])
    def client_error(body: BrowserErrorIn, request: Request) -> Response:
        """A script error on one of our pages. Open to visitors without a key, so it takes
        only what a browser says comes from our own pages, at the rate limit per address."""
        if request.headers.get("sec-fetch-site") != "same-origin":
            raise AccessDeniedError(
                403, "cross-origin", "Forbidden", "Only FraudLens's own pages report errors."
            )
        guard.spend_by_address(request)
        if not flags.on(PAGE_ERRORS):
            return Response(status_code=204)
        collector.add(
            ErrorReport(
                kind="browser",
                type=body.type,
                message=scrub(body.message)[:MAX_MESSAGE],
                where=body.where,
                at=_now(),
                path=body.page,
                request_id=request.state.request_id,
                build=collector.build,
            )
        )
        return Response(status_code=204)

    @app.get("/v1/errors", response_model=ErrorsOut, tags=["errors"])
    def list_errors(
        limit: int = Query(default=50, ge=1, le=200),
        _: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> ErrorsOut:
        """Unexpected errors of the API and its pages, the same ones counted together."""
        if collector.tracker is None:
            return ErrorsOut(enabled=False, errors=[])
        return ErrorsOut(
            enabled=True,
            errors=[
                ErrorGroupOut(
                    fingerprint=group.fingerprint,
                    kind=group.latest.kind,
                    type=group.latest.type,
                    message=group.latest.message,
                    where=group.latest.where,
                    count=group.count,
                    first_at=group.first_at,
                    first_build=group.first_build,
                    last_at=group.latest.at,
                    last_build=group.latest.build,
                    path=group.latest.path,
                    request_id=group.latest.request_id,
                    trace=group.latest.trace,
                )
                for group in collector.tracker.recent(limit)
            ],
        )

    @app.delete("/v1/errors/{fingerprint}", status_code=204, tags=["errors"])
    def resolve_error(
        request: Request,
        fingerprint: str = Path(pattern=r"^[0-9a-f]{16}$"),
        principal: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> Response:
        """Mark an error as fixed. It comes back, counted from one, if it happens again."""
        if collector.tracker is None or not collector.tracker.resolve(fingerprint):
            raise HTTPException(404, "no such error")
        audit_record(
            {
                "action": "error_resolved",
                "actor": principal.key_id,
                "fingerprint": fingerprint,
                "request_id": request.state.request_id,
            }
        )
        return Response(status_code=204)
