"""Opening and closing a session with a key and a one-time code (FL-94, ADR-0034)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, Request, Response
from pydantic import BaseModel, Field

from fraudlens.api.security import Guard
from fraudlens.core.access import Principal


class SessionIn(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$", description="The code the authenticator app shows.")


class SessionOut(BaseModel):
    token: str = Field(description="Send it as 'Authorization: Bearer <token>'.")
    key_id: str
    role: str
    expires_in: int = Field(description="Seconds until the session ends.")


def add_session_routes(
    app: FastAPI, guard: Guard, audit_record: Callable[[dict[str, Any]], None]
) -> None:
    @app.post("/v1/sessions", status_code=201, response_model=SessionOut, tags=["sessions"])
    def open_session(
        body: SessionIn,
        request: Request,
        response: Response,
        principal: Principal = Depends(guard.first_step()),  # noqa: B008
    ) -> SessionOut:
        """Trade a key that needs a second factor, and its current code, for a session."""
        token, ttl_s = guard.open_session(request, principal, body.code)
        audit_record(
            {
                "action": "session_opened",
                "actor": principal.key_id,
                "client": guard.client(request),
                "request_id": request.state.request_id,
            }
        )
        response.headers["Cache-Control"] = "no-store"
        return SessionOut(
            token=token, key_id=principal.key_id, role=principal.role.value, expires_in=ttl_s
        )

    @app.delete("/v1/sessions", status_code=204, tags=["sessions"])
    def close_session(request: Request) -> Response:
        """Sign out: the token sent with this request stops working."""
        guard.close_session(request)
        return Response(status_code=204)
