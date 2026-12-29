"""Sessions: opening one with a key and a one-time code (FL-94, ADR-0034), and the devices
signed in with a key, which its owner can sign out (FL-104, ADR-0042)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Path, Request, Response
from pydantic import BaseModel, Field

from fraudlens.api.security import Guard, session_token
from fraudlens.core.access import Principal


class SessionIn(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$", description="The code the authenticator app shows.")


class SessionOut(BaseModel):
    token: str = Field(description="Send it as 'Authorization: Bearer <token>'.")
    key_id: str
    role: str
    expires_in: int = Field(description="Seconds until the session ends.")


class MeOut(BaseModel):
    key_id: str
    role: str
    permissions: list[str]
    session: bool = Field(description="Whether this request came with a session, not a key.")


class DeviceOut(BaseModel):
    id: str
    device: str
    client: str = Field(description="The network address it signed in from.")
    opened_at: datetime
    last_seen_at: datetime = Field(description="To the minute.")
    ends_at: datetime
    current: bool = Field(description="The session this request was sent with.")


class DevicesOut(BaseModel):
    sessions: list[DeviceOut]


class EndedOut(BaseModel):
    ended: int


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

    signed_in = guard.signed_in()

    @app.get("/v1/me", response_model=MeOut, tags=["sessions"])
    def me(
        request: Request,
        principal: Principal = Depends(signed_in),  # noqa: B008
    ) -> MeOut:
        """Who this key or session is and what it may do (FL-104)."""
        return MeOut(
            key_id=principal.key_id,
            role=principal.role.value,
            permissions=sorted(principal.permissions),
            session=principal.authenticated and session_token(request) is not None,
        )

    @app.get("/v1/sessions", response_model=DevicesOut, tags=["sessions"])
    def devices(
        request: Request,
        principal: Principal = Depends(signed_in),  # noqa: B008
    ) -> DevicesOut:
        """Where this key is signed in now, the last used first (FL-104). A key without a
        second factor opens no sessions, so its list is empty."""
        found = guard.two_step.devices(principal, session_token(request)) if guard.two_step else []
        return DevicesOut(
            sessions=[
                DeviceOut(
                    id=session.public_id,
                    device=session.device,
                    client=session.client,
                    opened_at=_time(session.opened_at),
                    last_seen_at=_time(session.seen_at),
                    ends_at=_time(session.ends_at),
                    current=current,
                )
                for session, current in found
            ]
        )

    def end(request: Request, principal: Principal, session_id: str | None) -> int:
        token = session_token(request)
        two_step = guard.two_step
        ended = two_step.close_devices(principal, token, session_id) if two_step else 0
        if ended:
            audit_record(
                {
                    "action": "sessions_ended",
                    "actor": principal.key_id,
                    "sessions": session_id or f"{ended} others",
                    "client": guard.client(request),
                    "request_id": request.state.request_id,
                }
            )
        return ended

    @app.post("/v1/sessions/end-others", response_model=EndedOut, tags=["sessions"])
    def end_others(
        request: Request,
        principal: Principal = Depends(signed_in),  # noqa: B008
    ) -> EndedOut:
        """Sign out every other device of this key (FL-104)."""
        return EndedOut(ended=end(request, principal, None))

    @app.delete("/v1/sessions/{session_id}", status_code=204, tags=["sessions"])
    def end_one(
        request: Request,
        session_id: str = Path(pattern=r"^[0-9a-f]{16}$"),
        principal: Principal = Depends(signed_in),  # noqa: B008
    ) -> Response:
        """Sign out one device of this key (FL-104)."""
        if not end(request, principal, session_id):
            raise HTTPException(404, "no such session of this key")
        return Response(status_code=204)

    @app.delete("/v1/sessions", status_code=204, tags=["sessions"])
    def close_session(request: Request) -> Response:
        """Sign out: the token sent with this request stops working."""
        guard.close_session(request)
        return Response(status_code=204)


def _time(seconds: float) -> datetime:
    return datetime.fromtimestamp(int(seconds), UTC)
