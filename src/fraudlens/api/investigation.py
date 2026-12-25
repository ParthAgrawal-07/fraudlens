"""Analyst routes: transaction search, risk trends and cases (FL-75, ADR-0026).

Every route needs the ``investigate`` permission (the analyst and admin roles). Resolving
a case as fraud or legitimate records the transaction's label, so it also needs ``label``
(the analyst role has both). Reads come from the score log's newest entries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, StrictInt

from fraudlens.api.idempotency import IdempotencyKey, Idempotent
from fraudlens.api.security import Guard
from fraudlens.core.access import Permission, Principal
from fraudlens.core.cases import (
    MAX_NOTE,
    CaseStatus,
    CaseStore,
    Filters,
    Resolution,
    open_case,
    search,
    trends,
    update_case,
)
from fraudlens.core.features import UnknownTransactionError
from fraudlens.core.scoring import ScoringService

#: The most score-log entries one request reads (newest first).
MAX_SCAN = 50_000


class CaseIn(BaseModel):
    transaction_id: StrictInt = Field(ge=0)
    note: str | None = Field(default=None, max_length=MAX_NOTE)


class CaseUpdateIn(BaseModel):
    status: Literal["open", "investigating", "closed"] | None = None
    assignee: str | None = Field(default=None, min_length=1, max_length=64)
    resolution: Literal["fraud", "legitimate", "inconclusive"] | None = None
    note: str | None = Field(default=None, max_length=MAX_NOTE)


class CasesOut(BaseModel):
    cases: list[dict[str, Any]]


class TransactionsOut(BaseModel):
    scanned: int
    entries: list[dict[str, Any]]


class TrendsOut(BaseModel):
    hours: int
    bucket_minutes: int
    buckets: list[dict[str, Any]]


def _service(request: Request) -> ScoringService:
    service: ScoringService | None = request.app.state.service
    if service is None:
        raise HTTPException(503, "the model is not loaded yet")
    return service


def _recent(service: ScoringService, scan: int) -> list[dict[str, Any]]:
    log = service.score_log
    if log is None:
        raise HTTPException(503, "the score log is off (FRAUDLENS_SCORE_LOG_MAXLEN=0)")
    return [dict(e) for e in log.recent(scan)]


def add_investigation_routes(
    app: FastAPI,
    guard: Guard,
    cases: CaseStore | None,
    audit_record: Callable[[dict[str, Any]], None],
    once: Idempotent,
) -> None:
    investigate = guard.require(Permission.INVESTIGATE)

    def store() -> CaseStore:
        if cases is None:
            raise HTTPException(503, "case management is not configured")
        return cases

    @app.get("/v1/transactions", response_model=TransactionsOut, tags=["investigation"])
    def transactions(
        request: Request,
        *,
        transaction_id: int | None = Query(default=None, ge=0),
        user_key: str | None = Query(default=None, max_length=256),
        device_key: str | None = Query(default=None, max_length=256),
        decision: Literal["approve", "review", "block"] | None = None,
        min_probability: float = Query(default=0.0, ge=0, le=1),
        since: datetime | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        scan: int = Query(default=5000, ge=1, le=MAX_SCAN),
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> TransactionsOut:
        """Scored transactions matching every filter, newest first (FL-75)."""
        entries = _recent(_service(request), scan)
        found = search(
            entries,
            Filters(transaction_id, user_key, device_key, decision, min_probability, since, limit),
        )
        return TransactionsOut(scanned=len(entries), entries=[dict(e) for e in found])

    @app.get("/v1/trends", response_model=TrendsOut, tags=["investigation"])
    def risk_trends(
        request: Request,
        *,
        hours: int = Query(default=24, ge=1, le=24 * 30),
        bucket_minutes: int = Query(default=60, ge=5, le=24 * 60),
        scan: int = Query(default=MAX_SCAN, ge=1, le=MAX_SCAN),
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> TrendsOut:
        """Decisions and mean fraud probability per time bucket (FL-75)."""
        service = _service(request)
        buckets = trends(
            _recent(service, scan),
            now=service.clock.now(),
            hours=hours,
            bucket_minutes=bucket_minutes,
        )
        return TrendsOut(
            hours=hours, bucket_minutes=bucket_minutes, buckets=[b.__dict__ for b in buckets]
        )

    @app.post("/v1/cases", status_code=201, tags=["investigation"])
    def create_case(
        body: CaseIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(investigate),  # noqa: B008
    ) -> Any:
        """Open a case on a scored transaction; 409 if it already has an open one."""

        def work() -> dict[str, Any]:
            service = _service(request)
            found = search(
                _recent(service, MAX_SCAN) if service.score_log is not None else [],
                Filters(transaction_id=body.transaction_id, limit=1),
            )
            case = open_case(
                body.transaction_id,
                by=principal.key_id,
                now=service.clock.now(),
                scored=found[0] if found else None,
                note=body.note,
            )
            store().create(case)
            audit_record(
                {
                    "action": "case_opened",
                    "actor": principal.key_id,
                    "case_id": case.case_id,
                    "transaction_id": case.transaction_id,
                    "request_id": request.state.request_id,
                }
            )
            return case.to_dict()

        return once.run(idempotency_key, request, principal, body, work, status=201)

    @app.get("/v1/cases", response_model=CasesOut, tags=["investigation"])
    def list_cases(
        status: Literal["open", "investigating", "closed"] | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> CasesOut:
        chosen = CaseStatus(status) if status else None
        return CasesOut(cases=[c.to_dict() for c in store().list(chosen, limit)])

    @app.get("/v1/cases/{case_id}", tags=["investigation"])
    def get_case(
        case_id: str,
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> dict[str, Any]:
        return store().get(case_id).to_dict()

    @app.patch("/v1/cases/{case_id}", tags=["investigation"])
    def change_case(
        case_id: str,
        body: CaseUpdateIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(investigate),  # noqa: B008
    ) -> Any:
        """Assign, comment, or resolve. Resolving as fraud or legitimate records the label
        (analyst feedback); the first label of a transaction wins."""

        def work() -> dict[str, Any]:
            service = _service(request)
            resolution = Resolution(body.resolution) if body.resolution else None
            if resolution in (Resolution.FRAUD, Resolution.LEGITIMATE) and not principal.may(
                Permission.LABEL
            ):
                raise HTTPException(403, f"the key {principal.key_id!r} may not label")
            now = service.clock.now()
            case = update_case(
                store().get(case_id),
                by=principal.key_id,
                now=now,
                status=CaseStatus(body.status) if body.status else None,
                assignee=body.assignee,
                resolution=resolution,
                note=body.note,
            )
            recorded: bool | None = None
            if resolution in (Resolution.FRAUD, Resolution.LEGITIMATE):
                is_fraud = resolution is Resolution.FRAUD
                try:
                    recorded = service.label(case.transaction_id, is_fraud, labelled_at=now)
                except UnknownTransactionError:
                    recorded = False  # past the label window: the case still closes
                audit_record(
                    {
                        "action": "label",
                        "actor": principal.key_id,
                        "source": "case",
                        "case_id": case.case_id,
                        "transaction_id": case.transaction_id,
                        "is_fraud": is_fraud,
                        "labelled_at": now.isoformat(),
                        "recorded": recorded,
                        "request_id": request.state.request_id,
                    }
                )
            if recorded is not None:
                case = replace(case, label_recorded=recorded)
            store().save(case)
            audit_record(
                {
                    "action": "case_updated",
                    "actor": principal.key_id,
                    "case_id": case.case_id,
                    "transaction_id": case.transaction_id,
                    "status": case.status.value,
                    "resolution": case.resolution.value if case.resolution else None,
                    "request_id": request.state.request_id,
                }
            )
            return case.to_dict()

        return once.run(idempotency_key, request, principal, body, work)
