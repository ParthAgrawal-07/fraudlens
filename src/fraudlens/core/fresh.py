"""Evaluate the served model on fresh labelled data (FL-74, ADR-0025).

Every number in the repository so far comes from IEEE-CIS rows that training, model
selection or policy fitting saw in some form, or from the one-shot test split. This module
measures the model the API serves on data none of them saw, in two ways:

* **Replay** (:func:`replay`): labelled transactions after the training period are scored
  in time order through the serving stack (online features, student, calibration, bands)
  and each label is recorded with its confirmation time, so every score sees exactly the
  history and labels the API would have had. A warm-up period builds state and is not
  scored into the metrics, because the store starts empty.
* **Live** (:func:`join_live`): the API's own score log joined with the labels its audit
  trail recorded, which measures what production actually returned.

:func:`evaluate` then reports PR-AUC and recall at 1% FPR with bootstrap intervals, Brier
score, expected calibration error, the reliability curve, and the decision rates against
what the bundle's policy promised. Pure: no I/O, no frameworks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

import numpy as np

from fraudlens.core.evaluation import (
    CalibrationBin,
    Interval,
    average_precision,
    bootstrap_interval,
    brier_score,
    calibration_bins,
    expected_calibration_error,
    operating_point,
)
from fraudlens.core.splits import EVENT_TIME

#: Fewer frauds than this and the report says the sample is too small to compare models.
MIN_FRAUDS = 30
#: Columns of a replay row that are never sent to the scoring service.
NOT_SCORED = frozenset({"is_fraud", "labelled_at", "event_seconds"})


@dataclass(frozen=True)
class Scored:
    transaction_id: int
    event_time: datetime
    probability: float
    decision: str
    is_fraud: bool


class _Result(Protocol):
    @property
    def fraud_probability(self) -> float: ...

    @property
    def decision(self) -> Any: ...


class Scorer(Protocol):
    """What :func:`replay` needs: the scoring service's two writes."""

    def score(self, transaction: Mapping[str, Any]) -> _Result: ...

    def label(
        self, transaction_id: int, is_fraud: bool, *, labelled_at: datetime | None = None
    ) -> bool: ...


@dataclass(frozen=True)
class Expected:
    """What the bundle's policy measured on late validation (ADR-0019)."""

    block_fpr: float
    review_rate: float


@dataclass(frozen=True)
class FreshEvaluation:
    source: str
    rows: int
    frauds: int
    warmup_rows: int
    skipped: int
    start: datetime | None
    end: datetime | None
    pr_auc: Interval | None
    recall_at_1pct_fpr: Interval | None
    brier: float | None
    ece: float | None
    calibration: tuple[CalibrationBin, ...]
    decision_rates: Mapping[str, float]
    block_fpr: float | None
    review_rate: float | None
    expected: Expected | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        def interval(i: Interval | None) -> dict[str, float] | None:
            return None if i is None else {"value": i.value, "low": i.low, "high": i.high}

        return {
            "source": self.source,
            "rows": self.rows,
            "frauds": self.frauds,
            "warmup_rows": self.warmup_rows,
            "skipped": self.skipped,
            "start": self.start.isoformat() if self.start else None,
            "end": self.end.isoformat() if self.end else None,
            "pr_auc": interval(self.pr_auc),
            "recall_at_1pct_fpr": interval(self.recall_at_1pct_fpr),
            "brier": self.brier,
            "ece": self.ece,
            "decision_rates": dict(self.decision_rates),
            "block_fpr": self.block_fpr,
            "review_rate": self.review_rate,
            "expected": None
            if self.expected is None
            else {"block_fpr": self.expected.block_fpr, "review_rate": self.expected.review_rate},
            "calibration": [b.__dict__ for b in self.calibration],
            "notes": list(self.notes),
        }


def to_event(row: Mapping[str, Any]) -> dict[str, Any]:
    """A labelled row as the scoring service reads it: label columns, nulls and non-finite
    numbers dropped (a missing column counts as missing, as in training)."""
    event: dict[str, Any] = {}
    for key, value in row.items():
        if key in NOT_SCORED or value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        event[key] = value
    return event


def replay(
    service: Scorer,
    rows: Iterable[Mapping[str, Any]],
    *,
    label_delay: timedelta,
    warmup_until: datetime | None = None,
    on_error: Callable[[Mapping[str, Any], Exception], None] | None = None,
) -> tuple[list[Scored], int, int]:
    """Score ``rows`` (time ordered) and record each label at its confirmation time.

    Returns the scored rows after ``warmup_until``, the number of warm-up rows and the
    number of rows the service refused. A row's ``labelled_at`` is used when present;
    otherwise the label is confirmed ``label_delay`` after the event, as in training.
    """
    scored: list[Scored] = []
    warmup = skipped = 0
    last: datetime | None = None
    for row in rows:
        when = row.get(EVENT_TIME)
        if not isinstance(when, datetime):
            raise ValueError(f"every row needs a datetime {EVENT_TIME}")
        if last is not None and when < last:
            raise ValueError("rows must be in event-time order")
        last = when
        try:
            result = service.score(to_event(row))
        except Exception as error:
            skipped += 1
            if on_error is not None:
                on_error(row, error)
            continue
        txn = int(row["transaction_id"])
        is_fraud = bool(row["is_fraud"])
        confirmed = row.get("labelled_at")
        service.label(
            txn,
            is_fraud,
            labelled_at=confirmed if isinstance(confirmed, datetime) else when + label_delay,
        )
        if warmup_until is not None and when < warmup_until:
            warmup += 1
            continue
        decision = result.decision
        scored.append(
            Scored(
                txn,
                when,
                float(result.fraud_probability),
                str(getattr(decision, "value", decision)),
                is_fraud,
            )
        )
    return scored, warmup, skipped


def join_live(
    scores: Iterable[Mapping[str, Any]], audit: Iterable[Mapping[str, Any]]
) -> list[Scored]:
    """The API's score log joined with the first label per transaction in its audit trail."""
    labels: dict[int, bool] = {}
    for entry in audit:
        if entry.get("action") == "label" and entry.get("recorded"):
            labels.setdefault(int(entry["transaction_id"]), bool(entry["is_fraud"]))
    joined: list[Scored] = []
    for entry in scores:
        txn = int(entry["transaction_id"])
        if txn not in labels:
            continue
        joined.append(
            Scored(
                txn,
                datetime.fromisoformat(str(entry[EVENT_TIME])),
                float(entry["fraud_probability"]),
                str(entry["decision"]),
                labels[txn],
            )
        )
    return sorted(joined, key=lambda s: s.event_time)


def evaluate(
    scored: Sequence[Scored],
    *,
    source: str,
    expected: Expected | None = None,
    warmup_rows: int = 0,
    skipped: int = 0,
    resamples: int = 1000,
    seed: int = 42,
) -> FreshEvaluation:
    y = np.array([s.is_fraud for s in scored], dtype=np.int8)
    p = np.array([s.probability for s in scored], dtype=np.float64)
    decisions = [s.decision for s in scored]
    frauds = int(y.sum())
    rows = len(scored)
    notes: list[str] = []
    rates = {d: decisions.count(d) / rows for d in ("approve", "review", "block")} if rows else {}
    legit = y == 0
    block = np.array([d == "block" for d in decisions], dtype=bool)
    block_fpr = float(block[legit].mean()) if legit.any() else None
    review_rate = rates.get("review")
    ranked = 0 < frauds < rows
    if not ranked:
        notes.append("Ranking metrics need both frauds and legitimate rows; none reported.")
    elif frauds < MIN_FRAUDS:
        notes.append(
            f"Only {frauds} frauds: the intervals are wide and differences between models "
            "of a few points are not meaningful."
        )
    if expected is not None and block_fpr is not None and block_fpr > 2 * expected.block_fpr:
        notes.append(
            f"Blocked {block_fpr:.2%} of legitimate payments; the policy expected "
            f"{expected.block_fpr:.2%}. Check drift before trusting the bands."
        )
    if expected is not None and review_rate is not None and review_rate > 2 * expected.review_rate:
        notes.append(
            f"Sent {review_rate:.2%} to review; the policy expected {expected.review_rate:.2%}."
        )

    def recall(yy: np.ndarray[Any, Any], ss: np.ndarray[Any, Any]) -> float:
        return operating_point(yy, ss, 0.01).recall

    return FreshEvaluation(
        source=source,
        rows=rows,
        frauds=frauds,
        warmup_rows=warmup_rows,
        skipped=skipped,
        start=scored[0].event_time if scored else None,
        end=scored[-1].event_time if scored else None,
        pr_auc=bootstrap_interval(y, p, average_precision, resamples=resamples, seed=seed)
        if ranked
        else None,
        recall_at_1pct_fpr=bootstrap_interval(y, p, recall, resamples=resamples, seed=seed)
        if ranked
        else None,
        brier=brier_score(y, p) if rows else None,
        ece=expected_calibration_error(y, p) if rows else None,
        calibration=calibration_bins(y, p) if rows else (),
        decision_rates=rates,
        block_fpr=block_fpr,
        review_rate=review_rate,
        expected=expected,
        notes=tuple(notes),
    )


def render_markdown(result: FreshEvaluation, *, model: str, baseline: str = "") -> str:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2%}"

    def interval(i: Interval | None, spec: str) -> str:
        if i is None:
            return "n/a"
        return f"{i.value:{spec}} ({i.low:{spec}} to {i.high:{spec}})"

    lines = [
        "# Fresh-data evaluation",
        "",
        f"Model `{model}` on {result.source}: {result.rows:,} scored rows with "
        f"{result.frauds:,} frauds"
        + (f", from {result.start:%Y-%m-%d} to {result.end:%Y-%m-%d}" if result.start else "")
        + f". Warm-up rows (state only): {result.warmup_rows:,}. Refused: {result.skipped:,}.",
        "",
        "Intervals are 95% stratified bootstrap intervals.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| PR-AUC | {interval(result.pr_auc, '.4f')} |",
        f"| Recall at 1% FPR | {interval(result.recall_at_1pct_fpr, '.1%')} |",
        f"| Brier score | {'n/a' if result.brier is None else f'{result.brier:.4f}'} |",
        f"| Expected calibration error | {'n/a' if result.ece is None else f'{result.ece:.4f}'} |",
        f"| Legitimate payments blocked | {pct(result.block_fpr)}"
        + (f" (policy: {pct(result.expected.block_fpr)})" if result.expected else "")
        + " |",
        f"| Sent to review | {pct(result.review_rate)}"
        + (f" (policy: {pct(result.expected.review_rate)})" if result.expected else "")
        + " |",
    ]
    if baseline:
        lines += ["", baseline]
    if result.calibration:
        lines += [
            "",
            "## Reliability",
            "",
            "| Scores | Rows | Mean score | Fraud rate |",
            "|---|---:|---:|---:|",
        ]
        lines += [
            f"| {b.lower:.1f}-{b.upper:.1f} | {b.count:,} | {b.mean_score:.4f} "
            f"| {b.fraud_rate:.4f} |"
            for b in result.calibration
        ]
    if result.notes:
        lines += ["", "## Notes", "", *[f"- {n}" for n in result.notes]]
    return "\n".join(lines) + "\n"
