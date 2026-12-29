"""Reading and turning feature flags (FL-97, ADR-0037), for admins and in the audit trail."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from fraudlens.api.security import Guard
from fraudlens.core.access import Permission, Principal
from fraudlens.core.flags import FeatureFlags, Flag, FlagChange, UnknownFlagError


class FlagIn(BaseModel):
    percentage: float = Field(ge=0, le=100, description="0 is off, 100 is on.")


class FlagOut(BaseModel):
    name: str
    description: str
    percentage: float
    default: float = Field(description="What this deployment's settings say.")
    gradual: bool = Field(description="True when it can be on for a share of cards.")
    changed_by: str | None = Field(description="The key that changed it; null at the default.")
    changed_at: datetime | None


class FlagsOut(BaseModel):
    flags: list[FlagOut] = Field(description="Those that do something in this deployment.")


def add_flag_routes(
    app: FastAPI,
    guard: Guard,
    flags: FeatureFlags,
    audit_record: Callable[[dict[str, Any]], None],
) -> None:
    app.state.flags = flags

    def known(name: str) -> Flag:
        try:
            return flags.flag(name)
        except UnknownFlagError as error:
            raise HTTPException(404, str(error)) from error

    def out(flag: Flag) -> FlagOut:
        change = flags.change(flag.name)
        return FlagOut(
            name=flag.name,
            description=flag.description,
            percentage=change.percentage if change else flag.default,
            default=flag.default,
            gradual=flag.gradual,
            changed_by=change.by if change else None,
            changed_at=datetime.fromisoformat(change.at) if change else None,
        )

    def turned(before: FlagOut, request: Request, principal: Principal) -> FlagOut:
        after = out(known(before.name))
        audit_record(
            {
                "action": "flag_changed",
                "actor": principal.key_id,
                "flag": after.name,
                "from": before.percentage,
                "to": after.percentage,
                "request_id": request.state.request_id,
            }
        )
        return after

    @app.get("/v1/flags", response_model=FlagsOut, tags=["flags"])
    def list_flags(
        _: Principal = Depends(guard.require(Permission.CONFIGURE)),  # noqa: B008
    ) -> FlagsOut:
        return FlagsOut(flags=[out(flag) for flag in flags.flags.values()])

    @app.put("/v1/flags/{name}", response_model=FlagOut, tags=["flags"])
    def set_flag(
        name: str,
        body: FlagIn,
        request: Request,
        principal: Principal = Depends(guard.require(Permission.CONFIGURE)),  # noqa: B008
    ) -> FlagOut:
        """Turn a flag. Every process follows within five seconds."""
        flag = known(name)
        try:
            flag.check(body.percentage)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        before = out(flag)
        at = datetime.now(UTC).isoformat(timespec="seconds")
        flags.set(name, FlagChange(body.percentage, principal.key_id, at))
        return turned(before, request, principal)

    @app.delete("/v1/flags/{name}", response_model=FlagOut, tags=["flags"])
    def reset_flag(
        name: str,
        request: Request,
        principal: Principal = Depends(guard.require(Permission.CONFIGURE)),  # noqa: B008
    ) -> FlagOut:
        """Back to the default."""
        before = out(known(name))
        flags.reset(name)
        return turned(before, request, principal)
