"""Training-serving skew check: replay a table through an online engine, compare with offline.

The replay feeds rows in the order production sees them, ``(event_time, transaction_id)``:
for each row it asks the engine for features, then records the row, then records its
label. Recording the label straight away is safe because a label only counts once
``label_delay`` has passed after its transaction, which is how ``compute_features``
treats labels too; it gives the online engine every label the offline engine uses.

:func:`compare` then checks every feature of every row: counts exactly, everything else
within a tolerance, and nulls in the same places. Why it exists: ADR-0005 and ADR-0012.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import polars as pl

from fraudlens.core.features.definitions import Aggregation, FeatureSpec
from fraudlens.core.features.offline import KEY, LABEL
from fraudlens.core.features.online import OnlineFeatureEngine
from fraudlens.core.splits import EVENT_TIME

#: Default tolerance for non-count features (absolute, or relative to larger values).
TOLERANCE = 1e-6
_EXACT = {Aggregation.COUNT, Aggregation.IS_NEW}


def ordered_events(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Rows as dicts in the order production would see them."""
    return frame.sort([EVENT_TIME, KEY]).to_dicts()


def replay(
    events: Iterable[Mapping[str, Any]],
    engine: OnlineFeatureEngine,
    *,
    record_labels: bool = True,
) -> pl.DataFrame:
    """Score, then observe, then label each event; return the features online saw.

    ``events`` must be in event-time order (see :func:`ordered_events`). Returns
    ``transaction_id`` plus one Float64 column per spec, sorted by ``transaction_id``.
    """
    names = [spec.name for spec in engine.specs]
    ids: list[int] = []
    values: dict[str, list[float | None]] = {name: [] for name in names}
    last: datetime | None = None
    for event in events:
        time = event[EVENT_TIME]
        if last is not None and time < last:
            msg = "replay needs events in event-time order; use ordered_events()"
            raise ValueError(msg)
        last = time
        features = engine.features(event)
        engine.observe(event)
        if record_labels and event.get(LABEL) is not None:
            engine.observe_label(int(event[KEY]), bool(event[LABEL]))
        ids.append(int(event[KEY]))
        for name in names:
            values[name].append(features[name])
    schema = {KEY: pl.Int64, **dict.fromkeys(names, pl.Float64)}
    return pl.DataFrame({KEY: ids, **values}, schema=schema).sort(KEY)


@dataclass(frozen=True)
class FeatureSkew:
    """How one feature's online values differ from its offline values."""

    name: str
    exact: bool
    rows: int
    mismatches: int
    max_abs_diff: float
    examples: tuple[tuple[int, float | None, float | None], ...] = ()


@dataclass(frozen=True)
class SkewReport:
    rows: int
    tolerance: float
    features: tuple[FeatureSkew, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return all(f.mismatches == 0 for f in self.features)

    @property
    def mismatches(self) -> int:
        return sum(f.mismatches for f in self.features)


def _close(a: float | None, b: float | None, *, exact: bool, tolerance: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if exact:
        return a == b
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


def compare(
    online: pl.DataFrame,
    offline: pl.DataFrame,
    specs: Sequence[FeatureSpec],
    *,
    tolerance: float = TOLERANCE,
    max_examples: int = 5,
) -> SkewReport:
    """Compare two feature tables keyed by ``transaction_id`` (same ids, any order)."""
    left = online.sort(KEY)
    right = offline.sort(KEY)
    if left[KEY].to_list() != right[KEY].to_list():
        msg = "online and offline tables must hold the same transaction ids"
        raise ValueError(msg)
    ids = left[KEY].to_list()
    out: list[FeatureSkew] = []
    for spec in specs:
        exact = spec.aggregation in _EXACT
        bad: list[tuple[int, float | None, float | None]] = []
        worst = 0.0
        for txn, a, b in zip(
            ids, left[spec.name].to_list(), right[spec.name].to_list(), strict=True
        ):
            if a is not None and b is not None:
                worst = max(worst, abs(a - b))
            if not _close(a, b, exact=exact, tolerance=tolerance):
                bad.append((txn, a, b))
        out.append(
            FeatureSkew(
                name=spec.name,
                exact=exact,
                rows=len(ids),
                mismatches=len(bad),
                max_abs_diff=worst,
                examples=tuple(bad[:max_examples]),
            )
        )
    return SkewReport(rows=len(ids), tolerance=tolerance, features=tuple(out))


def render(report: SkewReport, *, title: str = "Training-serving skew") -> str:
    status = "PASS" if report.ok else "FAIL"
    lines = [
        f"# {title}: {status}",
        "",
        f"{report.rows:,} rows replayed through the online engine and compared with the",
        "offline engine on the same rows. Counts and new-entity flags must match exactly;",
        f"other features within {report.tolerance:g} (absolute, or relative for large values).",
        "",
        "| Feature | Check | Mismatches | Max abs difference |",
        "|---|---|---:|---:|",
    ]
    for f in report.features:
        check = "exact" if f.exact else f"within {report.tolerance:g}"
        lines.append(f"| {f.name} | {check} | {f.mismatches} | {f.max_abs_diff:.3g} |")
    failing = [f for f in report.features if f.mismatches]
    if failing:
        lines += ["", "## First mismatches", ""]
        for f in failing:
            for txn, a, b in f.examples:
                lines.append(f"- {f.name}, transaction {txn}: online {a}, offline {b}")
    return "\n".join(lines) + "\n"
