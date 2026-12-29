"""The scoring use case behind ``POST /v1/score`` and ``POST /v1/labels`` (FL-18).

:class:`ScoringService` reaches the outside world only through ports:

1. read the online features of the transaction (state built by earlier transactions) and
   the user's recent history from a :class:`~fraudlens.core.features.ServingFeatureEngine`;
2. encode the history and the transaction as the student's tensors and run the student
   (a :class:`~fraudlens.core.ports.TensorModel`, ONNX Runtime in production);
3. calibrate the probability and apply the deciding model's fitted action thresholds;
4. explain the score with the linear surrogate of the bundle (ADR-0013), or with
   occlusion on the served model itself (FL-76, ADR-0027);
5. record the transaction in the online state, so later transactions see it;
6. leave a copy of its features and score in the score log, if one is wired (FL-20), for
   the drift job. A failure there is logged and never fails the request.

With a candidate model (FL-21, ADR-0017) the same encoded inputs are scored twice. In
shadow mode (``treatment_share`` 0) the candidate's score is only logged. In an A/B test a
stable share of cards (``user_key``) is routed to the treatment arm, whose decision comes
from the candidate; the other model's score is still logged as ``shadow_probability``.
The reasons always explain the champion (its surrogate, or the champion model directly).

Step 5 runs after the score, so a transaction never sees itself, exactly as offline.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from fraudlens.core.abtest import CONTROL, TREATMENT, Arm, assign_arm
from fraudlens.core.batching import MicroBatcher
from fraudlens.core.ensemble import Decision
from fraudlens.core.explain import Reason, top_reasons
from fraudlens.core.features import OutOfOrderEventError, ServingFeatureEngine
from fraudlens.core.features.online import (
    ConcurrentUpdateError,
    FeatureStoreUnavailableError,
)
from fraudlens.core.features.online import DuplicateTransactionError as DuplicateTransactionError  # noqa: PLC0414 - public exception
from fraudlens.core.flags import CANDIDATE, DIRECT_REASONS, FeatureFlags
from fraudlens.core.occlusion import occlusion_contributions
from fraudlens.core.policy import StudentPolicy
from fraudlens.core.ports import Clock, ScoreLog, TensorModel
from fraudlens.core.serving import ServingBundle, StudentEncoder, to_micros
from fraudlens.core.splits import EVENT_TIME

#: Inputs the surrogate scores separately but a reader thinks of as one thing.
REASON_ALIASES: Mapping[str, str] = {"log_amount": "amount"}
#: FL-76: how reasons are computed.
EXPLANATIONS = ("surrogate", "direct")
#: Fields every transaction needs.
REQUIRED = ("transaction_id", "amount")

log = logging.getLogger(__name__)


class InvalidPredictionError(ArithmeticError):
    """The model failed to produce one valid payment probability."""


#: Entity keys the score log keeps for investigation (FL-75).
ENTITY_COLUMNS = ("user_key", "device_key", "merchant_key", "address_key", "product_key")


class InvalidTransactionError(ValueError):
    """The transaction cannot be scored as sent (a field has the wrong type or value)."""


@dataclass(frozen=True)
class ScoreResult:
    transaction_id: int
    fraud_probability: float
    decision: Decision
    reasons: list[Reason]
    model_version: str
    event_time: datetime
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    arm: Arm = CONTROL
    explanation_model: str = ""
    candidate_failed: bool = False
    shadow_probability: float | None = None  # the model that did not decide, if any


class ScoringService:
    """Scores transactions and records labels; see the module docstring for the steps."""

    def __init__(
        self,
        bundle: ServingBundle,
        model: TensorModel,
        engine: ServingFeatureEngine,
        clock: Clock,
        score_log: ScoreLog | None = None,
        *,
        candidate: TensorModel | None = None,
        candidate_version: str = "candidate",
        candidate_policy: StudentPolicy | None = None,
        treatment_share: float = 0.0,
        ab_salt: str = "fraudlens-ab",
        optimizations: frozenset[str] = frozenset(),
        explanations: str = "surrogate",
        flags: FeatureFlags | None = None,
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
        if explanations not in EXPLANATIONS:
            msg = f"explanations must be one of {EXPLANATIONS}, got {explanations!r}"
            raise ValueError(msg)
        #: FL-76: "surrogate" (ADR-0013) or "direct" (occlusion on the served model).
        self.explanations = explanations
        #: FL-97: where they have a flag for it, they decide instead of the two settings.
        self.flags = flags or FeatureFlags(())
        self.bundle = bundle
        self.demo_seeded = False
        #: FL-73: called when the feature store reports it lost its data (see ready()).
        self.on_store_reset: Callable[[], None] | None = None
        self.store_resets = 0
        #: FL-24: the v2 serving optimizations this service was built with (empty is v1).
        self.optimizations = optimizations
        self._numeric = tuple(dict.fromkeys(("amount", *bundle.raw_numeric)))
        self._columns = {
            "amount",
            EVENT_TIME,
            "transaction_id",
            *bundle.raw_numeric,
            *bundle.categorical,
            "user_key",
            "merchant_key",
            "address_key",
            "device_key",
            "product_key",
        }
        self.model = model
        self.engine = engine
        self.clock = clock
        self.score_log = score_log
        self.score_log_failures = 0
        if treatment_share and candidate is None:
            msg = "an A/B split needs a candidate model"
            raise ValueError(msg)
        assign_arm(None, treatment_share)  # validates the share
        self.candidate_policy = candidate_policy
        self._retry_at = 0.0
        self.candidate = candidate
        self.candidate_version = candidate_version
        self.treatment_share = treatment_share
        self.ab_salt = ab_salt
        self.encoder = StudentEncoder(bundle)
        self._names = bundle.surrogate.feature_names
        self._missing_ids = [int(v.encode_values([None])[0]) for v in bundle.vocabularies]

    @property
    def model_version(self) -> str:
        return self.bundle.label

    def ready(self) -> bool:
        """The model is loaded (it is, once constructed) and the feature store answers.

        FL-73: when the store can tell that it lost its data since the last check (an
        in-memory Redis restarted, a failover to an empty replica), this counts the reset
        and runs ``on_store_reset`` (the demo re-seeds its customers).
        """
        if not self.engine.ping():
            return False
        check: Callable[[], bool] | None = getattr(self.engine, "check_reset", None)
        if check is not None and check():
            self.store_resets += 1
            log.warning("the feature store lost its data; online features restart empty")
            if self.on_store_reset is not None:
                try:
                    self.on_store_reset()
                except Exception:
                    log.exception("recovery after a feature store reset failed")
        return True

    def close(self) -> None:
        """Stop any batch workers owned by this service."""
        for model in (self.model, self.candidate):
            if isinstance(model, MicroBatcher):
                model.close()

    def warm_up(self) -> None:
        """Run every model once on an empty request, so the first real one is not slow.

        Reads and writes nothing in the feature store (FL-22: a cold start on a small
        instance otherwise pays ONNX Runtime's first-run cost on a user's request).
        """
        event = self._event({"transaction_id": 0, "amount": 1.0})
        features: dict[str, float | None] = {spec.name: None for spec in self.engine.specs}
        encoded = self.encoder.encode([], event, features, to_micros(event[EVENT_TIME]))
        _probability(self.model.predict_tensors(encoded.inputs), self.bundle.policy)
        if self.candidate is not None:
            self._challenger(encoded.inputs)
        self.bundle.surrogate.contributions(encoded.current_numeric, encoded.current_categorical)

    def _challenger(self, inputs: Mapping[str, Any]) -> float | None:
        if self.candidate is None or time.monotonic() < self._retry_at:
            return None
        try:
            return _probability(self.candidate.predict_tensors(inputs), self.candidate_policy)
        except Exception:
            self._retry_at = time.monotonic() + 30
            log.exception("candidate unavailable, using champion")
            return None

    def seed(self, transactions: Iterable[Mapping[str, Any]]) -> int:
        """Add past transactions to the online state without scoring or logging them.

        For a demo after a cold start (FL-22). Transactions already recorded, or older than
        their user's last event, are skipped, so seeding twice is harmless. Returns how
        many were added.
        """
        added = 0
        for transaction in transactions:
            event = self._event(transaction)
            if self.engine.is_observed(int(event["transaction_id"])):
                continue
            try:
                self.engine.observe(event, self.engine.features(event))
            except (OutOfOrderEventError, DuplicateTransactionError, ConcurrentUpdateError):
                continue
            added += 1
        return added

    # ------------------------------------------------------------------ score

    def score(self, transaction: Mapping[str, Any]) -> ScoreResult:
        """Score one transaction and record it. See the module docstring for the steps.

        Raises :class:`InvalidTransactionError`, :class:`DuplicateTransactionError` or
        :class:`~fraudlens.core.features.OutOfOrderEventError` (nothing is recorded then).
        """
        event = self._event(transaction)
        for _ in range(3):
            try:
                return self._score(event)
            except ConcurrentUpdateError:
                continue
        raise FeatureStoreUnavailableError("history remained busy after retries")

    def _score(self, event: dict[str, Any]) -> ScoreResult:
        started = time.perf_counter()
        txn = int(event["transaction_id"])
        features, history = self.engine.snapshot(event)
        t_us = to_micros(event[EVENT_TIME])
        read = time.perf_counter()

        encoded = self.encoder.encode(history, event, features, t_us)
        probability = _probability(self.model.predict_tensors(encoded.inputs), self.bundle.policy)
        bands = self.bundle.bands
        card = _key(event.get("user_key"))
        arm: Arm = CONTROL
        shadow: float | None = None
        model_version = self.model_version
        challenger = self._challenger(encoded.inputs)
        if challenger is not None:
            arm = assign_arm(card, self._treatment_share(), self.ab_salt)
            if arm == TREATMENT:
                probability, shadow = challenger, probability
                model_version = self.candidate_version
                if self.candidate_policy:
                    bands = self.candidate_policy.bands
            else:
                shadow = challenger
        predicted = time.perf_counter()

        direct = self._explains_directly(card)
        contributions = self._contributions(encoded, direct=direct)
        reasons = self._reasons({**event, **features, **encoded.row_features}, contributions)
        explained = time.perf_counter()

        self.engine.observe(event, features)
        done = time.perf_counter()
        decision = bands.decide(probability)
        timings = {
            "features": (read - started) * 1000,
            "model": (predicted - read) * 1000,
            "explain": (explained - predicted) * 1000,
            "record": (done - explained) * 1000,
        }
        result = ScoreResult(
            transaction_id=txn,
            fraud_probability=probability,
            decision=decision,
            reasons=reasons,
            model_version=model_version,
            event_time=event[EVENT_TIME],
            timings_ms=timings,
            arm=arm,
            shadow_probability=shadow,
            explanation_model=self.model_version + (" (occlusion)" if direct else ""),
            candidate_failed=self.candidate is not None and challenger is None,
        )
        if self.score_log is not None:
            self._log_score(self.score_log, event, features, result)
            timings["monitor"] = (time.perf_counter() - done) * 1000
        return result

    def label(
        self, transaction_id: int, is_fraud: bool, *, labelled_at: datetime | None = None
    ) -> bool:
        """Record a confirmed label. False when the transaction already had one.

        The label counts strictly after the configured delay and confirmation time.
        Offline replays without a confirmation timestamp use only the training delay.
        Raises :class:`~fraudlens.core.features.UnknownTransactionError` for an id that
        was never scored.
        """
        return self.engine.observe_label(
            int(transaction_id), bool(is_fraud), labelled_at=labelled_at
        )

    # ------------------------------------------------------------------ helpers

    def monitoring_entry(
        self, event: Mapping[str, Any], features: Mapping[str, Any], result: ScoreResult
    ) -> dict[str, Any]:
        """What the score log keeps of one transaction: its model inputs and its answer."""
        entry: dict[str, Any] = {
            "transaction_id": int(event["transaction_id"]),
            EVENT_TIME: event[EVENT_TIME].isoformat(),
            "fraud_probability": result.fraud_probability,
            "decision": result.decision.value,
            "model_version": result.model_version,
        }
        if self.candidate is not None:
            entry["arm"] = result.arm
            entry["shadow_probability"] = result.shadow_probability
        for column in ("amount", *self.bundle.raw_numeric, *features):
            value = features.get(column, event.get(column))
            entry[column] = _json_number(value)
        for column in self.bundle.categorical:
            value = event.get(column)
            entry[column] = value if isinstance(value, str) else None
        # FL-75: what an analyst searches by and reads first.
        for column in ENTITY_COLUMNS:
            value = event.get(column)
            entry.setdefault(column, value if isinstance(value, str) else None)
        entry["top_reasons"] = ",".join(r.feature for r in result.reasons)
        return entry

    def _log_score(
        self,
        score_log: ScoreLog,
        event: Mapping[str, Any],
        features: Mapping[str, Any],
        result: ScoreResult,
    ) -> None:
        try:
            score_log.record(self.monitoring_entry(event, features, result))
        except Exception:  # monitoring must never fail a score
            self.score_log_failures += 1
            log.warning("could not write the score log", exc_info=True)

    def _validate_numbers(self, event: Mapping[str, Any]) -> None:
        for column in self._numeric:
            value = event.get(column)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float):
                msg = f"{column} must be a number"
                raise InvalidTransactionError(msg)
            try:
                number = float(value)
            except OverflowError as error:
                raise InvalidTransactionError(f"{column} is too large") from error
            if not math.isfinite(number):
                msg = f"{column} must be finite"
                raise InvalidTransactionError(msg)
        # Redis keeps running sums of squares. Reject overflow before writing history.
        if not math.isfinite(float(event["amount"]) * float(event["amount"])):
            raise InvalidTransactionError("amount is too large")
        if float(event["amount"]) < 0:
            msg = "amount must not be negative"
            raise InvalidTransactionError(msg)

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
        self._validate_numbers(event)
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
        return {k: v for k, v in event.items() if k in self._columns}

    def _treatment_share(self) -> float:
        return self.flags.share(CANDIDATE) if CANDIDATE in self.flags else self.treatment_share

    def _explains_directly(self, card: str | None) -> bool:
        if DIRECT_REASONS in self.flags:
            return self.flags.on(DIRECT_REASONS, card)
        return self.explanations == "direct"

    def _contributions(self, encoded: Any, *, direct: bool) -> np.ndarray[Any, Any]:
        if direct:
            try:
                return occlusion_contributions(
                    self.model,
                    encoded.inputs,
                    numeric_columns=len(self.bundle.scaler.columns),
                    categorical_missing=self._missing_ids,
                )
            except ValueError as error:
                raise InvalidPredictionError(str(error)) from error
        contributions: np.ndarray[Any, Any] = self.bundle.surrogate.contributions(
            encoded.current_numeric, encoded.current_categorical
        )
        return contributions

    def _reasons(self, row: Mapping[str, Any], contributions: np.ndarray[Any, Any]) -> list[Reason]:
        merged: dict[str, float] = {}
        for name, value in zip(self._names, contributions.tolist(), strict=True):
            target = REASON_ALIASES.get(name, name)
            merged[target] = merged.get(target, 0.0) + float(value)
        if not all(map(math.isfinite, merged.values())):
            raise InvalidPredictionError("invalid explanation contribution")
        names = list(merged)
        values = [row.get(name) for name in names]
        return top_reasons(names, values, [merged[n] for n in names])


def _probability(scores: np.ndarray[Any, Any], policy: StudentPolicy | None) -> float:
    raw = np.asarray(scores)
    if raw.shape != (1,) or raw.dtype.kind not in "fiu" or not 0 <= raw[0] <= 1:
        raise InvalidPredictionError("expected one probability in [0, 1]")
    probability = float(policy.apply(raw)[0] if policy else raw[0])
    if not 0 <= probability <= 1:
        raise InvalidPredictionError("invalid calibrated probability")
    return probability


def _key(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _json_number(value: object) -> float | None:
    if value is None or isinstance(value, bool | str):
        return None
    if isinstance(value, int | float):
        number = float(value)
        return number if math.isfinite(number) else None
    return None
