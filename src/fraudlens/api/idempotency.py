"""The ``Idempotency-Key`` header on requests that write (FL-83, ADR-0029).

Without the header nothing changes. With it, the first successful answer is stored and a
retry gets the same status and body with ``Idempotency-Replayed: true``. Failed requests
are not stored: a retry runs again.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Header, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from fraudlens.api.metrics import ApiMetrics
from fraudlens.core.access import Principal
from fraudlens.core.idempotency import (
    IdempotencyInProgressError,
    IdempotencyKeyReusedError,
    IdempotencyStore,
    StoredResponse,
    request_hash,
    scoped_key,
)

log = logging.getLogger("fraudlens.api.idempotency")

#: The header as a route parameter: optional, printable, at most 255 characters.
IdempotencyKey = Annotated[
    str | None,
    Header(
        alias="Idempotency-Key",
        min_length=1,
        max_length=255,
        pattern=r"^[\x21-\x7e]+$",
        description="A unique value per operation. A retry with the same key and body gets "
        "the first answer again instead of running twice.",
    ),
]


class Idempotent:
    """Runs a route's work at most once per key."""

    def __init__(self, store: IdempotencyStore | None, metrics: ApiMetrics) -> None:
        self.store = store
        self.metrics = metrics

    def run(
        self,
        key: str | None,
        request: Request,
        principal: Principal,
        body: BaseModel,
        work: Callable[[], Any],
        *,
        status: int = 200,
    ) -> Any:
        """``work``'s result, or the stored answer of the first request with ``key``."""
        if key is None or self.store is None:
            return work()
        name = scoped_key(principal.key_id, f"{request.method} {request.url.path}", key)
        try:
            reserved = self.store.begin(name, request_hash(body.model_dump(mode="json")))
        except (IdempotencyInProgressError, IdempotencyKeyReusedError) as error:
            reused = isinstance(error, IdempotencyKeyReusedError)
            self.metrics.idempotency.labels("reused" if reused else "in_progress").inc()
            raise
        if isinstance(reserved, StoredResponse):
            self.metrics.idempotency.labels("replayed").inc()
            log.info("replayed a stored answer", extra={"actor": principal.key_id})
            return _json(reserved, replayed=True)
        try:
            result = work()
        except BaseException:
            self._settle(lambda store: store.release(reserved))
            raise
        answer = StoredResponse(status, json.dumps(jsonable_encoder(result)))
        self._settle(lambda store: store.complete(reserved, answer))
        return _json(answer, replayed=False)

    def _settle(self, change: Callable[[IdempotencyStore], None]) -> None:
        """Update the store after the work. The work's outcome stands if this fails: the
        reservation then expires by itself."""
        assert self.store is not None  # noqa: S101 - run() returned already without one
        try:
            change(self.store)
        except Exception:
            self.metrics.idempotency.labels("not_stored").inc()
            log.warning("could not update an idempotency key", exc_info=True)


def _json(answer: StoredResponse, *, replayed: bool) -> Response:
    headers = {"Idempotency-Replayed": "true"} if replayed else None
    return Response(answer.body, answer.status, headers, media_type="application/json")
