"""Changing one case or many (FL-75, FL-108, ADR-0026)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from fraudlens.api.idempotency import IdempotencyKey, Idempotent
from fraudlens.core.access import Permission, Principal
from fraudlens.core.cases import (
    MAX_NOTE,
    CaseStateError,
    CaseStatus,
    CaseStore,
    Resolution,
    UnknownCaseError,
    update_case,
)
from fraudlens.core.features import FeatureStoreUnavailableError, UnknownTransactionError
from fraudlens.core.scoring import ScoringService

#: The most cases one request changes.
MAX_BULK = 50


class CaseUpdateIn(BaseModel):
    status: Literal["open", "investigating", "closed"] | None = None
    assignee: str | None = Field(default=None, min_length=1, max_length=64)
    resolution: Literal["fraud", "legitimate", "inconclusive"] | None = None
    note: str | None = Field(default=None, max_length=MAX_NOTE)


class BulkIn(BaseModel):
    """One change for many cases (FL-108)."""

    case_ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{1,32}$")]] = Field(
        min_length=1, max_length=MAX_BULK
    )
    assignee: str | None = Field(default=None, min_length=1, max_length=64)
    resolution: Literal["fraud", "legitimate", "inconclusive"] | None = None
    note: str | None = Field(default=None, max_length=MAX_NOTE)


class BulkResult(BaseModel):
    case_id: str
    case: dict[str, Any] | None = Field(default=None, description="The case after the change.")
    problem: str | None = Field(default=None, description="Why this one was not changed.")


class BulkOut(BaseModel):
    changed: int
    results: list[BulkResult]


def scoring(request: Request) -> ScoringService:
    service: ScoringService | None = request.app.state.service
    if service is None:
        raise HTTPException(503, "the model is not loaded yet")
    return service


def may_resolve(resolution: str | None, principal: Principal) -> None:
    """Fraud and legitimate record the payment's label, which needs the right to."""
    if resolution in ("fraud", "legitimate") and not principal.may(Permission.LABEL):
        raise HTTPException(403, f"the key {principal.key_id!r} may not label")


@dataclass(frozen=True, slots=True)
class CaseChanges:
    """What a change to a case sets off: its label, the audit trail and the stored case."""

    store: Callable[[], CaseStore]
    audit_record: Callable[[dict[str, Any]], None]

    def apply(
        self, case_id: str, body: CaseUpdateIn, request: Request, principal: Principal
    ) -> dict[str, Any]:
        service = scoring(request)
        resolution = Resolution(body.resolution) if body.resolution else None
        now = service.clock.now()
        case = update_case(
            self.store().get(case_id),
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
            self.audit_record(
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
        self.store().save(case)
        self.audit_record(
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


def add_bulk_route(
    app: FastAPI,
    investigate: Callable[..., Principal],
    changes: CaseChanges,
    once: Idempotent,
) -> None:
    @app.post("/v1/cases/bulk", response_model=BulkOut, tags=["investigation"])
    def change_cases(
        body: BulkIn,
        request: Request,
        idempotency_key: IdempotencyKey = None,
        principal: Principal = Depends(investigate),  # noqa: B008
    ) -> Any:
        """The same change to up to 50 cases (FL-108). Each is changed by itself: one that is
        closed already or unknown is reported and the others go on."""
        change = CaseUpdateIn(assignee=body.assignee, resolution=body.resolution, note=body.note)
        if not change.model_dump(exclude_none=True):
            raise HTTPException(422, "name an assignee, a resolution or a note")
        may_resolve(body.resolution, principal)

        def work() -> BulkOut:
            results: list[BulkResult] = []
            for case_id in dict.fromkeys(body.case_ids):
                try:
                    changed = changes.apply(case_id, change, request, principal)
                    results.append(BulkResult(case_id=case_id, case=changed))
                except (UnknownCaseError, CaseStateError) as error:
                    results.append(BulkResult(case_id=case_id, problem=str(error)))
                except FeatureStoreUnavailableError:
                    if not any(r.case for r in results):
                        raise  # nothing was done: the whole request can be sent again
                    results.append(BulkResult(case_id=case_id, problem="not reached; try again"))
            return BulkOut(changed=sum(r.case is not None for r in results), results=results)

        return once.run(idempotency_key, request, principal, body, work)
