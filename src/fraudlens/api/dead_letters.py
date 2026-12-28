"""Seeing the dead letters and sending them again (FL-101, ADR-0041)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Depends, FastAPI, Query, Request
from pydantic import BaseModel, Field

from fraudlens.api.outbox import Records
from fraudlens.api.security import Guard
from fraudlens.core.access import Permission, Principal
from fraudlens.core.features import FeatureStoreUnavailableError

log = logging.getLogger("fraudlens.api.dead_letters")


class DeadLetterOut(BaseModel):
    id: str
    kind: str = Field(description="score (the score log) or audit (the audit trail).")
    reason: str
    at: str = Field(description="When it was set aside.")
    entry: dict[str, Any]


class DeadLettersOut(BaseModel):
    enabled: bool = Field(description="False when no store for them is configured.")
    dead_letters: list[DeadLetterOut]


class ReplayOut(BaseModel):
    stored: int
    left: int = Field(description="Refused again; still in the list.")


def add_dead_letter_routes(
    app: FastAPI,
    guard: Guard,
    records: Records,
) -> None:
    dead = records.dead

    @app.get("/v1/dead-letters", response_model=DeadLettersOut, tags=["errors"])
    def list_dead_letters(
        limit: int = Query(default=50, ge=1, le=500),
        _: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> DeadLettersOut:
        """Records that could not be stored, newest first."""
        found = dead.recent(limit) if dead else []
        return DeadLettersOut(
            enabled=dead is not None,
            dead_letters=[
                DeadLetterOut(id=d.id, kind=d.kind, reason=d.reason, at=d.at, entry=dict(d.entry))
                for d in found
            ],
        )

    @app.post("/v1/dead-letters/replay", response_model=ReplayOut, tags=["errors"])
    def replay(
        request: Request,
        principal: Principal = Depends(guard.require(Permission.AUDIT)),  # noqa: B008
    ) -> ReplayOut:
        """Try to store every one again, oldest first. Those that work leave the list."""
        stored = left = 0
        known = records.senders()
        for letter in reversed(dead.recent(500)) if dead else ():
            try:
                known[letter.kind](letter.entry)
            except FeatureStoreUnavailableError:
                raise  # Redis is away: 503, and nothing is lost
            except Exception:
                log.warning("dead letter refused again", extra={"kind": letter.kind})
                left += 1
                continue
            if dead:
                dead.remove(letter.id)
            stored += 1
        records.audit_record(
            {
                "action": "dead_letters_replayed",
                "actor": principal.key_id,
                "stored": stored,
                "left": left,
                "request_id": request.state.request_id,
            }
        )
        return ReplayOut(stored=stored, left=left)
