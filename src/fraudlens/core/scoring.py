"""The scoring use case behind ``POST /v1/score`` and ``POST /v1/labels`` (FL-18).

:class:`ScoringService` reaches the outside world only through ports:

1. read the online features of the transaction (state built by earlier transactions) and
   the user's recent history from a :class:`~fraudlens.core.features.ServingFeatureEngine`;
2. encode the history and the transaction as the student's tensors and run the student
   (a :class:`~fraudlens.core.ports.TensorModel`, ONNX Runtime in production);
3. map the probability to approve, review or block with the FL-15 decision bands;
4. explain the score with the linear surrogate of the bundle (ADR-0013);
5. record the transaction in the online state, so later transactions see it;
6. leave a copy of its features and score in the score log, if one is wired (FL-20), for
   the drift job. A failure there is logged and never fails the request.

Step 5 runs after the score, so a transaction never sees itself, exactly as offline.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from fraudlens.core.ensemble import Decision
from fraudlens.core.explain import Reason, top_reasons
from fraudlens.core.features import ServingFeatureEngine
from fraudlens.core.ports import Clock, ScoreLog, TensorModel
from fraudlens.core.serving import ServingBundle, StudentEncoder, to_micros
from fraudlens.core.splits import EVENT_TIME

#: Inputs the surrogate scores separately but a reader thinks of as one thing.
REASON_ALIASES: Mapping[str, str] = {"log_amount": "amount"}
#: Fields every transaction needs.
REQUIRED = ("transaction_id", "amount")

log = logging.getLogger(__name__)


class InvalidTransactionError(ValueError):
    """The transaction cannot be scored as sent (a field has the wrong type or value)."""


class DuplicateTransactionError(ValueError):
    """A transaction with this id was already scored and recorded."""


@dataclass(frozen=True)
class ScoreResult:
    transaction_id: int
    fraud_probability: float
    decision: Decision
    reasons: list[Reason]
    model_version: str
    event_time: datetime
    timings_ms: Mapping[str, float] = field(default_factory=dict)


class ScoringService:
    """Scores transactions and records labels; see the module docstring for the steps."""

    def __init__(
        self,
        bundle: ServingBundle,
        model: TensorModel,
        engine: ServingFeatureEngine,
        clock: Clock,
        score_log: ScoreLog | None = None,
    ) -> None:
        missing = [
            name
            for name in ("numeric", "categorical", "time_gap", "pad_mask")
            if name not in model.input_names
        ]
        if missing:
            msg = f"the model does not read the student inputs {missing}"
            raise ValueError(msg)
        if engine.config != bundle.feature_config:
            msg = (
                f"online features use {engine.config}, the model was trained with "
                f"{bundle.feature_config}"
            )
            raise ValueError(msg)
        self.bundle = bundle
        self.model = model
        self.engine = engine
        self.clock = clock
        self.score_log = score_log
        self.score_log_failures = 0
        self.encoder = StudentEncoder(bundle)
        self._names = bundle.surrogate.feature_names

    @property
    def model_version(self) -> str:
        return self.bundle.label

    def ready(self) -> bool:
        """The model is loaded (it is, once constructed) and the feature store answers."""
        return self.engine.ping()

    # ------------------------------------------------------------------ score

    def score(self, transaction: Mapping[str, Any]) -> ScoreResult:
        """Score one transaction and record it. See the module docstring for the steps.

        Raises :class:`InvalidTransactionError`, :class:`DuplicateTransactionError` or
        :class:`~fraudlens.core.features.OutOfOrderEventError` (nothing is recorded then).
        """
        started = time.perf_counter()
        event = self._event(transaction)
        txn = int(event["transaction_id"])
        if self.engine.is_observed(txn):
            msg = f"transaction {txn} was already scored"
            raise DuplicateTransactionError(msg)
        t_us = to_micros(event[EVENT_TIME])

        features = self.engine.features(event)
        history = self.engine.history(event)
        read = time.perf_counter()

        encoded = self.encoder.encode(history, event, features, t_us)
        probability = float(self.model.predict_tensors(encoded.inputs)[0])
        if not math.isfinite(probability):
            msg = "the model returned a non-finite score"
            raise ArithmeticError(msg)
        predicted = time.perf_counter()

        contributions = self.bundle.surrogate.contributions(
            encoded.current_numeric, encoded.current_categorical
        )
        reasons = self._reasons({**event, **features, **encoded.row_features}, contributions)
        explained = time.perf_counter()

        self.engine.observe(event, features)
        done = time.perf_counter()
        decision = self.bundle.bands.decide(probability)
        timings = {
            "features": (read - started) * 1000,
            "model": (predicted - read) * 1000,
            "explain": (explained - predicted) * 1000,
            "record": (done - explained) * 1000,
        }
        if self.score_log is not None:
            self._log_score(self.score_log, event, features, probability, decision)
            timings["monitor"] = (time.perf_counter() - done) * 1000
        return ScoreResult(
            transaction_id=txn,
            fraud_probability=probability,
            decision=decision,
            reasons=reasons,
            model_version=self.model_version,
            event_time=event[EVENT_TIME],
            timings_ms=timings,
        )

    def label(self, transaction_id: int, is_fraud: bool) -> bool:
        """Record a confirmed label. False when the transaction already had one.

        The label counts for later transactions once ``label_delay`` has passed after the
        labelled transaction's own time, the rule training used, however early it arrives.
        Raises :class:`~fraudlens.core.features.UnknownTransactionError` for an id that
        was never scored.
        """
        return self.engine.observe_label(int(transaction_id), bool(is_fraud))

    # ------------------------------------------------------------------ helpers

    def monitoring_entry(
        self,
        event: Mapping[str, Any],
        features: Mapping[str, Any],
        probability: float,
        decision: Decision,
    ) -> dict[str, Any]:
        """What the score log keeps of one transaction: its model inputs and its answer."""
        entry: dict[str, Any] = {
            "transaction_id": int(event["transaction_id"]),
            EVENT_TIME: event[EVENT_TIME].isoformat(),
            "fraud_probability": probability,
            "decision": decision.value,
            "model_version": self.model_version,
        }
        for column in ("amount", *self.bundle.raw_numeric, *features):
            value = features.get(column, event.get(column))
            entry[column] = _json_number(value)
        for column in self.bundle.categorical:
            value = event.get(column)
            entry[column] = value if isinstance(value, str) else None
        return entry

    def _log_score(
        self,
        score_log: ScoreLog,
        event: Mapping[str, Any],
        features: Mapping[str, Any],
        probability: float,
        decision: Decision,
    ) -> None:
        try:
            score_log.record(self.monitoring_entry(event, features, probability, decision))
        except Exception:  # monitoring must never fail a score
            self.score_log_failures += 1
            log.warning("could not write the score log", exc_info=True)

    def _event(self, transaction: Mapping[str, Any]) -> dict[str, Any]:
        for name in REQUIRED:
            if transaction.get(name) is None:
                msg = f"{name} is required"
                raise InvalidTransactionError(msg)
        event = dict(transaction)
        txn = event["transaction_id"]
        if isinstance(txn, bool) or not isinstance(txn, int) or txn < 0:
            msg = "transaction_id must be a non-negative integer"
            raise InvalidTransactionError(msg)
        for column in (*self.bundle.raw_numeric, "amount"):
            value = event.get(column)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float):
                msg = f"{column} must be a number"
                raise InvalidTransactionError(msg)
            if not math.isfinite(float(value)):
                msg = f"{column} must be finite"
                raise InvalidTransactionError(msg)
        if float(event["amount"]) < 0:
            msg = "amount must not be negative"
            raise InvalidTransactionError(msg)
        for column in self.bundle.categorical:
            value = event.get(column)
            if value is not None and not isinstance(value, str):
                msg = f"{column} must be a string"
                raise InvalidTransactionError(msg)
        when = event.get(EVENT_TIME)
        if when is None:
            when = self.clock.now()
        if not isinstance(when, datetime):
            msg = f"{EVENT_TIME} must be a datetime"
            raise InvalidTransactionError(msg)
        event[EVENT_TIME] = (
            when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
        )
        return event

    def _reasons(self, row: Mapping[str, Any], contributions: np.ndarray[Any, Any]) -> list[Reason]:
        merged: dict[str, float] = {}
        for name, value in zip(self._names, contributions.tolist(), strict=True):
            target = REASON_ALIASES.get(name, name)
            merged[target] = merged.get(target, 0.0) + float(value)
        names = list(merged)
        values = [row.get(name) for name in names]
        return top_reasons(names, values, [merged[n] for n in names])


def _json_number(value: object) -> float | None:
    if value is None or isinstance(value, bool | str):
        return None
    if isinstance(value, int | float):
        number = float(value)
        return number if math.isfinite(number) else None
    return None
