"""Signed chargeback webhooks (FL-95, ADR-0035).

A payment provider reports a dispute by calling us, and it signs what it sends instead of
holding one of our API keys. A chargeback is a label, recorded like any other: the first one
of a payment wins.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError

from fraudlens.api.idempotency import Idempotent
from fraudlens.api.schemas import LabelIn
from fraudlens.api.security import Guard
from fraudlens.core.access import Principal, Role
from fraudlens.core.flags import WEBHOOKS, FeatureFlags
from fraudlens.core.webhooks import WebhookVerifier

#: Who a webhook acts as in logs, limits and the audit trail.
SENDER = Principal("webhook", Role.LABELLER, authenticated=True)
RESOLVED = "chargeback.resolved"


class WebhookIn(BaseModel):
    """The envelope; ``data`` is read only for the type we act on."""

    type: str = Field(max_length=100)
    data: dict[str, Any] = Field(default_factory=dict)


class WebhookOut(BaseModel):
    status: Literal["recorded", "already_labelled", "ignored"] = Field(
        description="ignored: signed, but of a type FraudLens does nothing with."
    )
    request_id: str


#: Records a label and returns whether it was the payment's first.
RecordLabel = Callable[[LabelIn, Request, Principal, str], bool]


def add_webhook_route(
    app: FastAPI,
    guard: Guard,
    verifier: WebhookVerifier | None,
    once: Idempotent,
    record: RecordLabel,
) -> None:
    async def signed_body(
        request: Request,
        webhook_id: Annotated[str | None, Header()] = None,
        webhook_timestamp: Annotated[str | None, Header()] = None,
        webhook_signature: Annotated[str | None, Header()] = None,
    ) -> bytes:
        if verifier is None:
            raise HTTPException(404, "webhooks are off (FRAUDLENS_WEBHOOK_SECRETS)")
        body = await request.body()  # BodyLimitMiddleware has bounded it
        guard.check_signature(
            request,
            lambda: verifier.verify(
                body,
                message_id=webhook_id,
                timestamp=webhook_timestamp,
                signature=webhook_signature,
                now=time.time(),
            ),
        )
        return body

    @app.post(
        "/v1/webhooks/chargebacks",
        response_model=WebhookOut,
        tags=["webhooks"],
        responses={
            401: {"description": "Not signed with our secret, or too old."},
            404: {"description": "No such payment was scored, or webhooks are off."},
            503: {"description": "Switched off for now, or Redis is down; send it again."},
        },
    )
    def chargeback(request: Request, body: bytes = Depends(signed_body)) -> Any:
        """A provider's signed message. ``chargeback.resolved`` with ``data`` as in
        ``POST /v1/labels`` records the label. Sent again with the same ``webhook-id``, it
        gets the first answer."""
        flags: FeatureFlags = request.app.state.flags
        if not flags.on(WEBHOOKS):  # a provider keeps the message and sends it again
            raise HTTPException(503, "webhooks are switched off", {"Retry-After": "3600"})
        event = _parse(WebhookIn, body)

        def work() -> WebhookOut:
            status: Literal["recorded", "already_labelled", "ignored"] = "ignored"
            if event.type == RESOLVED:
                first = record(_parse(LabelIn, event.data, "data"), request, SENDER, "webhook")
                status = "recorded" if first else "already_labelled"
            return WebhookOut(status=status, request_id=request.state.request_id)

        return once.run(request.headers["webhook-id"], request, SENDER, event, work)


def _parse[M: BaseModel](model: type[M], value: bytes | dict[str, Any], *where: str) -> M:
    try:
        if isinstance(value, bytes):
            return model.model_validate_json(value)
        return model.model_validate(value)
    except ValidationError as error:
        raise RequestValidationError(
            [{**item, "loc": ("body", *where, *item["loc"])} for item in error.errors()]
        ) from error
