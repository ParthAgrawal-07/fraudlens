"""Analyst routes: transaction search, risk trends and cases (FL-75, ADR-0026).

Every route needs the ``investigate`` permission (the analyst and admin roles). Resolving
a case as fraud or legitimate records the transaction's label, so it also needs ``label``
(the analyst role has both). Reads come from the score log's newest entries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, StrictInt

from fraudlens.api.case_changes import (
    CaseChanges,
    CaseUpdateIn,
    add_bulk_route,
    may_resolve,
    scoring,
)
from fraudlens.api.idempotency import IdempotencyKey, Idempotent
from fraudlens.api.refresh import OnceCache
from fraudlens.api.security import Guard
from fraudlens.core.access import Permission, Principal
from fraudlens.core.cases import (
    MAX_NOTE,
    CaseStatus,
    CaseStore,
    Filters,
    index_lookup,
    matches,
    open_case,
    trends,
)
from fraudlens.core.paging import Read, read_page
from fraudlens.core.ports import ScoreLog
from fraudlens.core.scoring import ScoringService

#: The most score-log entries one request reads (newest first).
MAX_SCAN = 50_000


class CaseIn(BaseModel):
    transaction_id: StrictInt = Field(ge=0)
    note: str | None = Field(default=None, max_length=MAX_NOTE)


NEXT_CURSOR = "Pass it as cursor to get the next, older page; null on the last one."
#: A stream position of the score log or the audit trail.
StreamCursor = Annotated[
    str | None,
    Query(pattern=r"^\d{1,20}-\d{1,20}$", description="next_cursor of the previous page."),
]


class CasesOut(BaseModel):
    cases: list[dict[str, Any]]
    next_cursor: str | None = Field(default=None, description=NEXT_CURSOR)


class TransactionsOut(BaseModel):
    scanned: int = Field(description="Score-log entries looked at for this page.")
    entries: list[dict[str, Any]]
    next_cursor: str | None = Field(default=None, description=NEXT_CURSOR)


class TrendsOut(BaseModel):
    hours: int
    bucket_minutes: int
    buckets: list[dict[str, Any]]


def _score_log(service: ScoringService) -> ScoreLog:
    if service.score_log is None:
        raise HTTPException(503, "the score log is off (FRAUDLENS_SCORE_LOG_MAXLEN=0)")
    return service.score_log


def _reader(score_log: ScoreLog, filters: Filters) -> Read:
    """FL-91: read through the index when it can answer, else the whole log."""
    lookup = index_lookup(filters)
    if lookup is None:
        return score_log.before
    field, value = lookup

    def read(count: int, cursor: str | None) -> Sequence[tuple[str, Mapping[str, Any]]]:
        rows = score_log.matching(field, value, count, cursor)
        return score_log.before(count, cursor) if rows is None else rows

    return read


def add_investigation_routes(
    app: FastAPI,
    guard: Guard,
    cases: CaseStore | None,
    audit_record: Callable[[dict[str, Any]], None],
    once: Idempotent,
    *,
    trends_cache: OnceCache,
) -> None:
    investigate = guard.require(Permission.INVESTIGATE)

    def store() -> CaseStore:
        if cases is None:
            raise HTTPException(503, "case management is not configured")
        return cases

    changes = CaseChanges(store, audit_record)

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
        cursor: StreamCursor = None,
        scan: int = Query(default=5000, ge=1, le=MAX_SCAN),
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> TransactionsOut:
        """Scored transactions matching every filter, newest first (FL-75). A page looks at
        no more than ``scan`` entries: it can be short, or empty, and still have a
        ``next_cursor`` to search further back with (FL-88)."""
        filters = Filters(transaction_id, user_key, device_key, decision, min_probability, since)
        page = read_page(
            _reader(_score_log(scoring(request)), filters),
            lambda entry: matches(entry, filters),
            limit=limit,
            scan=scan,
            cursor=cursor,
        )
        return TransactionsOut(
            scanned=page.scanned,
            entries=[dict(e) for e in page.entries],
            next_cursor=page.next_cursor,
        )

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
        service = scoring(request)
        score_log = _score_log(service)

        def compute() -> str:
            buckets = trends(
                score_log.recent(scan),
                now=service.clock.now(),
                hours=hours,
                bucket_minutes=bucket_minutes,
            )
            return TrendsOut(
                hours=hours, bucket_minutes=bucket_minutes, buckets=[b.__dict__ for b in buckets]
            ).model_dump_json()

        # A name of its own per format: the version before this one kept another.
        text = trends_cache.get(f"trends2:{hours}:{bucket_minutes}:{scan}", compute)
        return TrendsOut.model_validate_json(text)

    @app.post("/v1/cases", status_code=201, tags=["investigation"])
    def create_case(
        body: CaseIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(investigate),  # noqa: B008
    ) -> Any:
        """Open a case on a scored transaction; 409 if it already has an open one."""

        def work() -> dict[str, Any]:
            service = scoring(request)
            wanted = Filters(transaction_id=body.transaction_id)
            found = (
                read_page(
                    _reader(service.score_log, wanted),
                    lambda entry: matches(entry, wanted),
                    limit=1,
                    scan=MAX_SCAN,
                ).entries
                if service.score_log is not None
                else []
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
        cursor: str | None = Query(
            default=None,
            pattern=r"^\d{1,12}(\.\d{1,9})?:[0-9a-f]{1,32}$",
            description="next_cursor of the previous page.",
        ),
        _: Principal = Depends(investigate),  # noqa: B008
    ) -> CasesOut:
        page = store().page(CaseStatus(status) if status else None, limit, cursor)
        return CasesOut(cases=[c.to_dict() for c in page.cases], next_cursor=page.next_cursor)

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

        may_resolve(body.resolution, principal)
        return once.run(
            idempotency_key,
            request,
            principal,
            body,
            lambda: changes.apply(case_id, body, request, principal),
        )

    add_bulk_route(app, investigate, changes, once)
