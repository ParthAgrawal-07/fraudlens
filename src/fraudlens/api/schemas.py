"""Request and response bodies of the scoring API (FL-18)."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from fraudlens.core.scoring import ScoreResult

#: Names allowed for the model columns a client sends beyond the declared fields.
EXTRA_FIELD = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
#: The most extra columns one transaction may carry (IEEE-CIS rows have about 50 we use).
MAX_EXTRA_FIELDS = 256
#: The longest string value accepted in any field.
MAX_TEXT = 256


class TransactionIn(BaseModel):
    """One transaction, shaped like a row of the silver table.

    ``transaction_id`` and ``amount`` are required; ``event_time`` defaults to the time the
    request arrives. The entity keys pick which online state the transaction reads and
    updates. Any other model column (``card1``, ``p_email_domain``, ``c1`` ...) may be sent
    as an extra field: a number, a string or null. Columns the model does not read are
    ignored; columns it reads but the request leaves out count as missing, as in training.
    """

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "examples": [
                {
                    "transaction_id": 3663549,
                    "amount": 117.0,
                    "event_time": "2026-12-16T09:30:00Z",
                    "user_key": "card-13926|327|87",
                    "product_key": "W",
                    "device_key": "unknown",
                    "address_key": "315|87",
                    "merchant_key": "gmail.com",
                    "card1": 13926,
                    "p_email_domain": "gmail.com",
                }
            ]
        },
    )

    transaction_id: StrictInt = Field(ge=0, description="Unique id of the transaction.")
    amount: float = Field(
        ge=0, allow_inf_nan=False, strict=True, description="Amount in US dollars."
    )
    event_time: datetime | None = Field(
        default=None, description="When it happened (RFC 3339); default: now."
    )
    user_key: str | None = Field(default=None, max_length=MAX_TEXT)
    product_key: str | None = Field(default=None, max_length=MAX_TEXT)
    device_key: str | None = Field(default=None, max_length=MAX_TEXT)
    address_key: str | None = Field(default=None, max_length=MAX_TEXT)
    merchant_key: str | None = Field(default=None, max_length=MAX_TEXT)

    @model_validator(mode="after")
    def _check_extra(self) -> Self:
        extra = self.model_extra or {}
        if len(extra) > MAX_EXTRA_FIELDS:
            msg = f"at most {MAX_EXTRA_FIELDS} extra fields are accepted"
            raise ValueError(msg)
        for name, value in extra.items():
            if not EXTRA_FIELD.fullmatch(name):
                msg = f"field name {name!r} must be lower-case letters, digits and underscores"
                raise ValueError(msg)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float | str):
                msg = f"{name} must be a number, a string or null"
                raise ValueError(msg)
            if isinstance(value, float) and not math.isfinite(value):
                msg = f"{name} must be finite"
                raise ValueError(msg)
            if isinstance(value, str) and len(value) > MAX_TEXT:
                msg = f"{name} must be at most {MAX_TEXT} characters"
                raise ValueError(msg)
        return self

    def to_event(self) -> dict[str, Any]:
        """The transaction as the scoring service reads it (unset optional fields dropped)."""
        event = self.model_dump(exclude_none=True)
        event.update({k: v for k, v in (self.model_extra or {}).items() if v is not None})
        return event


class ReasonOut(BaseModel):
    feature: str
    value: float | str | None
    contribution: float = Field(description="Push towards fraud, in the student's log-odds.")
    text: str


class ScoreOut(BaseModel):
    request_id: str
    transaction_id: int
    fraud_probability: float
    decision: str = Field(description="approve, review or block.")
    reasons: list[ReasonOut] = Field(max_length=3)
    model_version: str
    event_time: datetime
    explanation_model: str
    candidate_failed: bool
    arm: str = Field(
        default="control",
        description="control (champion) or treatment (candidate) when an A/B test runs.",
    )
    shadow_probability: float | None = Field(
        default=None, description="The other model's score when a candidate is loaded."
    )

    @classmethod
    def from_result(cls, result: ScoreResult, request_id: str) -> ScoreOut:
        return cls(
            request_id=request_id,
            transaction_id=result.transaction_id,
            fraud_probability=result.fraud_probability,
            decision=result.decision.value,
            reasons=[
                ReasonOut(
                    feature=r.feature,
                    value=_plain(r.value),
                    contribution=r.contribution,
                    text=r.text,
                )
                for r in result.reasons
            ],
            model_version=result.model_version,
            event_time=result.event_time,
            arm=result.arm,
            explanation_model=result.explanation_model,
            candidate_failed=result.candidate_failed,
            shadow_probability=result.shadow_probability,
        )


class LabelIn(BaseModel):
    transaction_id: StrictInt = Field(ge=0)
    is_fraud: StrictBool
    labelled_at: datetime = Field(description="When the label was confirmed (RFC 3339).")


class LabelOut(BaseModel):
    request_id: str
    transaction_id: int
    recorded: bool = Field(description="False when the transaction already had a label.")


class AuditOut(BaseModel):
    enabled: bool = Field(description="False when no audit log is configured.")
    entries: list[dict[str, Any]] = Field(description="Newest first; each has action, actor, at.")
    next_cursor: str | None = Field(
        default=None, description="Pass it as cursor to get the next, older page."
    )


class AuditCheckOut(BaseModel):
    enabled: bool = Field(description="False when no audit log is configured.")
    intact: bool = Field(description="Nothing kept was changed, removed, added or moved.")
    problem: str | None = Field(default=None, description="The first thing found wrong.")
    entries: int = 0
    sealed: int = Field(default=0, description="The others are older than the seals.")
    keyed: int = Field(default=0, description="Sealed with FRAUDLENS_AUDIT_KEYS.")
    newest: int | None = Field(default=None, description="The newest entry's number.")
    seal: str | None = Field(
        default=None, description="Its seal. Compare it with the one in the logs."
    )


class HealthOut(BaseModel):
    status: str
    build: str | None = None  # FL-79: git commit of the image; left out when unknown


class ReadyOut(BaseModel):
    status: str
    model: bool
    redis: bool
    model_version: str | None = None
    optimizations: list[str] = []  # FL-24: the v2 serving optimizations on (empty is v1)


def _plain(value: object) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float):
        number = float(value)
        return number if math.isfinite(number) else None
    return str(value)
