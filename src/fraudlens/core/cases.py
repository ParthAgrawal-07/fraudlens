"""Fraud cases and the investigation views over the score log (FL-75, ADR-0026).

A case is an analyst's file on one scored transaction: who opened it, who works it, the
notes, and how it ended. Resolving a case as fraud or legitimate is analyst feedback: the
API records it as the transaction's label, so it reaches the online fraud rates exactly
like a chargeback (first label wins, visible after the label delay).

:func:`search` and :func:`trends` read the score log's recent entries. Pure: the store is
a port and the clock is passed in.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from itertools import islice
from typing import Any, Protocol

from fraudlens.core.splits import EVENT_TIME

MAX_NOTE = 2000


class CaseStatus(StrEnum):
    OPEN = "open"
    INVESTIGATING = "investigating"
    CLOSED = "closed"


class Resolution(StrEnum):
    FRAUD = "fraud"
    LEGITIMATE = "legitimate"
    INCONCLUSIVE = "inconclusive"  # closed without a label


class CaseExistsError(ValueError):
    """The transaction already has a case that is not closed."""


class UnknownCaseError(LookupError):
    pass


class CaseStateError(ValueError):
    """A change the case's state does not allow (reopening a closed case, say)."""


@dataclass(frozen=True)
class Note:
    at: str
    by: str
    text: str


@dataclass(frozen=True)
class Case:
    case_id: str
    transaction_id: int
    status: CaseStatus
    opened_at: str
    opened_by: str
    updated_at: str
    fraud_probability: float | None = None
    decision: str | None = None
    assignee: str | None = None
    resolution: Resolution | None = None
    label_recorded: bool | None = None
    notes: tuple[Note, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["resolution"] = self.resolution.value if self.resolution else None
        data["notes"] = [asdict(n) for n in self.notes]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Case:
        return cls(
            case_id=str(data["case_id"]),
            transaction_id=int(data["transaction_id"]),
            status=CaseStatus(data["status"]),
            opened_at=str(data["opened_at"]),
            opened_by=str(data["opened_by"]),
            updated_at=str(data["updated_at"]),
            fraud_probability=data.get("fraud_probability"),
            decision=data.get("decision"),
            assignee=data.get("assignee"),
            resolution=Resolution(data["resolution"]) if data.get("resolution") else None,
            label_recorded=data.get("label_recorded"),
            notes=tuple(Note(**n) for n in data.get("notes", ())),
        )


@dataclass(frozen=True)
class CasePage:
    cases: Sequence[Case]  # newest first
    next_cursor: str | None  # None: no older case is left


class CaseStore(Protocol):
    def create(self, case: Case) -> Case:
        """Store a new case; :class:`CaseExistsError` if the transaction has an open one."""
        ...

    def get(self, case_id: str) -> Case:
        """The case, or :class:`UnknownCaseError`."""
        ...

    def save(self, case: Case) -> None:
        """Replace a stored case (the store releases the transaction when it closes)."""
        ...

    def page(
        self, status: CaseStatus | None = None, limit: int = 50, cursor: str | None = None
    ) -> CasePage:
        """The ``limit`` newest cases older than ``cursor`` (None: from the newest)."""
        ...


def _stamp(now: datetime) -> str:
    return now.astimezone(UTC).isoformat()


def _note(text: str | None, by: str, now: datetime) -> tuple[Note, ...]:
    if not text:
        return ()
    if len(text) > MAX_NOTE:
        raise CaseStateError(f"a note is at most {MAX_NOTE} characters")
    return (Note(_stamp(now), by, text),)


def open_case(
    transaction_id: int,
    *,
    by: str,
    now: datetime,
    scored: Mapping[str, Any] | None = None,
    note: str | None = None,
) -> Case:
    stamp = _stamp(now)
    return Case(
        case_id=uuid.uuid4().hex[:12],
        transaction_id=transaction_id,
        status=CaseStatus.OPEN,
        opened_at=stamp,
        opened_by=by,
        updated_at=stamp,
        fraud_probability=None if scored is None else _float(scored.get("fraud_probability")),
        decision=None if scored is None else scored.get("decision"),
        notes=_note(note, by, now),
    )


def update_case(
    case: Case,
    *,
    by: str,
    now: datetime,
    status: CaseStatus | None = None,
    assignee: str | None = None,
    resolution: Resolution | None = None,
    note: str | None = None,
) -> Case:
    """Apply an analyst's change. A resolution closes the case; a closed case is final."""
    if case.status is CaseStatus.CLOSED:
        raise CaseStateError("the case is closed")
    if resolution is not None and status not in (None, CaseStatus.CLOSED):
        raise CaseStateError("a resolution closes the case")
    if status is CaseStatus.CLOSED and resolution is None:
        raise CaseStateError("closing a case needs a resolution")
    new_status = CaseStatus.CLOSED if resolution is not None else (status or case.status)
    if assignee is not None and new_status is CaseStatus.OPEN:
        new_status = CaseStatus.INVESTIGATING
    return replace(
        case,
        status=new_status,
        assignee=assignee if assignee is not None else case.assignee,
        resolution=resolution,
        updated_at=_stamp(now),
        notes=case.notes + _note(note, by, now),
    )


# --------------------------------------------------------------------------- views


@dataclass(frozen=True)
class Filters:
    transaction_id: int | None = None
    user_key: str | None = None
    device_key: str | None = None
    decision: str | None = None
    min_probability: float = 0.0
    since: datetime | None = None
    limit: int = 50


def matches(entry: Mapping[str, Any], filters: Filters) -> bool:
    """Whether a score-log entry passes every filter (``limit`` aside)."""
    probability = _float(entry.get("fraud_probability"))
    exact = (
        (filters.transaction_id, entry.get("transaction_id")),
        (filters.user_key or None, entry.get("user_key")),
        (filters.device_key or None, entry.get("device_key")),
        (filters.decision or None, entry.get("decision")),
    )
    return (
        all(wanted is None or wanted == found for wanted, found in exact)
        and probability is not None
        and probability >= filters.min_probability
        and (filters.since is None or _time(entry) >= filters.since)
    )


def index_lookup(filters: Filters) -> tuple[str, object] | None:
    """FL-91: the filter the score log's index answers best, or None to read the log. One
    transaction beats one device, which is usually rarer than one user."""
    if filters.transaction_id is not None:
        return "transaction_id", filters.transaction_id
    if filters.device_key:
        return "device_key", filters.device_key
    if filters.user_key:
        return "user_key", filters.user_key
    return None


def search(entries: Sequence[Mapping[str, Any]], filters: Filters) -> list[Mapping[str, Any]]:
    """Matching score-log entries, newest first."""
    return list(islice((e for e in reversed(entries) if matches(e, filters)), filters.limit))


@dataclass(frozen=True)
class TrendBucket:
    start: str
    total: int
    approve: int
    review: int
    block: int
    mean_probability: float | None


def trends(
    entries: Iterable[Mapping[str, Any]],
    *,
    now: datetime,
    hours: int = 24,
    bucket_minutes: int = 60,
) -> list[TrendBucket]:
    """Decisions and mean risk per time bucket over the last ``hours`` (by event time)."""
    if hours < 1 or bucket_minutes < 1:
        raise ValueError("hours and bucket_minutes must be positive")
    width = timedelta(minutes=bucket_minutes)
    count = math.ceil(hours * 60 / bucket_minutes)
    end = now.astimezone(UTC)
    start = end - count * width
    totals = [[0, 0, 0, 0, 0.0] for _ in range(count)]  # total, approve, review, block, sum p
    for entry in entries:
        when = _time(entry)
        if not start <= when <= end:
            continue
        slot = totals[min(count - 1, int((when - start) / width))]
        slot[0] += 1
        decision = entry.get("decision")
        if decision in ("approve", "review", "block"):
            slot[("approve", "review", "block").index(decision) + 1] += 1
        slot[4] += _float(entry.get("fraud_probability")) or 0.0
    return [
        TrendBucket(
            start=(start + i * width).isoformat(),
            total=int(t[0]),
            approve=int(t[1]),
            review=int(t[2]),
            block=int(t[3]),
            mean_probability=(t[4] / t[0]) if t[0] else None,
        )
        for i, t in enumerate(totals)
    ]


def _time(entry: Mapping[str, Any]) -> datetime:
    when = datetime.fromisoformat(str(entry[EVENT_TIME]))
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when


def _float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
