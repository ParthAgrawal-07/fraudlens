"""Feature and score drift tests, and label-based performance (FL-20, ADR-0016).

Two kinds of evidence that the model is degrading, each blind to what the other sees:

* **Drift**: the inputs (or the scores) of recent transactions no longer look like the
  training reference. Continuous columns get a two-sample Kolmogorov-Smirnov test and
  their p-values are corrected for testing many columns at once (Benjamini-Hochberg).
  Categorical columns, and numeric ones with only a few distinct values (flags such as
  ``new_device``), get the population stability index (PSI) instead, which does not
  pretend to be a test and is read against the usual 0.1 / 0.2 rule of thumb.
* **Performance**: once labels arrive, the share of fraud the model flags (recall at the
  chosen threshold) over rolling windows. Drift can fire without hurting recall, and a
  new fraud pattern can hurt recall while every feature still looks familiar.

Drift is declared when a *key* column has a corrected p-value below ``alpha`` or a PSI
above ``psi_threshold``; other columns are reported but do not raise the alert, because
with tens of columns and thousands of rows some calendar-driven shift is always present.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats

#: Score column of the current window and of the score reference.
SCORE = "fraud_probability"
#: Columns that raise the drift alert by default: the amount, the velocity features the
#: attack in FL-19 moves, device novelty and the score itself.
KEY_FEATURES = (
    "amount",
    "user_txn_count_1h",
    "user_txn_count_24h",
    "user_amount_sum_1h",
    "user_seconds_since_last",
    "new_device",
    "device_fraud_rate",
    SCORE,
)
#: A numeric column with at most this many distinct reference values is binned like a
#: categorical (PSI): KS on a 0/1 flag is dominated by ties.
DISCRETE_MAX_VALUES = 10
#: Quantile bins for the PSI of a continuous column.
PSI_BINS = 10
_EPS = 1e-4  # floor for empty PSI bins


@dataclass(frozen=True)
class DriftConfig:
    alpha: float = 0.01
    psi_threshold: float = 0.2
    key_features: tuple[str, ...] = KEY_FEATURES
    min_rows: int = 50
    top_categories: int = 20

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            msg = "alpha must be between 0 and 1"
            raise ValueError(msg)
        if self.psi_threshold <= 0:
            msg = "psi_threshold must be positive"
            raise ValueError(msg)


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    test: str  # "ks" or "psi"
    statistic: float
    p_value: float | None
    p_adjusted: float | None
    psi: float
    reference_mean: float | None
    current_mean: float | None
    reference_missing: float
    current_missing: float
    key: bool
    drifted: bool


@dataclass(frozen=True)
class DriftReport:
    reference_rows: int
    current_rows: int
    alpha: float
    psi_threshold: float
    columns: tuple[ColumnDrift, ...]
    skipped: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def drifted_columns(self) -> list[ColumnDrift]:
        return [c for c in self.columns if c.drifted]

    @property
    def alert(self) -> bool:
        """True when a key column drifted."""
        return any(c.drifted and c.key for c in self.columns)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "alert": self.alert,
            "drifted": [c.column for c in self.drifted_columns],
        }


@dataclass(frozen=True)
class RecallWindow:
    start: str
    end: str
    transactions: int
    frauds: int
    flagged_frauds: int
    blocked_frauds: int
    flagged_legit: int

    @property
    def recall(self) -> float | None:
        return self.flagged_frauds / self.frauds if self.frauds else None

    @property
    def block_recall(self) -> float | None:
        return self.blocked_frauds / self.frauds if self.frauds else None


@dataclass(frozen=True)
class PerformanceReport:
    windows: tuple[RecallWindow, ...]
    min_recall: float
    min_frauds: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def judged(self) -> list[RecallWindow]:
        """Windows with enough frauds for their recall to mean something."""
        return [w for w in self.windows if w.frauds >= self.min_frauds]

    @property
    def alert(self) -> bool:
        """True when the latest judged window's recall is below ``min_recall``."""
        judged = self.judged
        return bool(judged) and (judged[-1].recall or 0.0) < self.min_recall


# ---------------------------------------------------------------- statistics


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (false discovery rate), in input order."""
    n = len(p_values)
    if n == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return [float(v) for v in out]


def ks_test(reference: npt.ArrayLike, current: npt.ArrayLike) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value (missing values dropped)."""
    ref = _finite(reference)
    cur = _finite(current)
    if ref.size == 0 or cur.size == 0:
        return 0.0, 1.0
    result = stats.ks_2samp(ref, cur, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def psi(reference_shares: npt.ArrayLike, current_shares: npt.ArrayLike) -> float:
    """Population stability index of two distributions over the same bins."""
    ref = np.clip(np.asarray(reference_shares, dtype=np.float64), _EPS, None)
    cur = np.clip(np.asarray(current_shares, dtype=np.float64), _EPS, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_psi(reference: npt.ArrayLike, current: npt.ArrayLike, bins: int = PSI_BINS) -> float:
    """PSI over reference quantile bins, with missing values as a bin of their own."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    finite = ref[np.isfinite(ref)]
    if finite.size == 0:
        edges = np.array([], dtype=np.float64)
    else:
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1]))
    return psi(_binned(ref, edges), _binned(cur, edges))


def categorical_psi(reference: Sequence[object], current: Sequence[object], top: int = 20) -> float:
    """PSI over the ``top`` most common reference categories, the rest and missing."""
    ref = [None if v is None else str(v) for v in reference]
    cur = [None if v is None else str(v) for v in current]
    counts: dict[str, int] = {}
    for value in ref:
        if value is not None:
            counts[value] = counts.get(value, 0) + 1
    kept = sorted(counts, key=lambda k: (-counts[k], k))[:top]
    index = {value: i for i, value in enumerate(kept)}
    # Reserve both bins regardless of what the reference contains. Numeric positions
    # cannot collide with literal category strings such as "<missing>" or "<other>".
    other, missing = len(kept), len(kept) + 1

    def shares(values: list[str | None]) -> npt.NDArray[np.float64]:
        out = np.zeros(len(kept) + 2)
        for value in values:
            out[missing if value is None else index.get(value, other)] += 1
        return out / max(len(values), 1)

    return psi(shares(ref), shares(cur))


def _finite(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _binned(
    values: npt.NDArray[np.float64], edges: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    finite = np.isfinite(values)
    counts = np.bincount(
        np.searchsorted(edges, values[finite], side="right"), minlength=edges.size + 1
    )
    shares = np.append(counts, (~finite).sum()).astype(np.float64)
    return shares / max(values.size, 1)


# ---------------------------------------------------------------- the drift test


def detect_drift(
    reference: pl.DataFrame,
    current: pl.DataFrame,
    *,
    numeric: Sequence[str],
    categorical: Sequence[str] = (),
    config: DriftConfig | None = None,
    column_reference: Mapping[str, pl.Series] | None = None,
) -> DriftReport:
    """Compare ``current`` with ``reference`` column by column; see the module docstring.

    ``column_reference`` gives a column its own reference sample when it does not live in
    ``reference`` (the score: the student's validation scores, not the training features).
    A column missing from both references or from ``current`` is skipped and named in the
    report.
    """
    config = config or DriftConfig()
    own = dict(column_reference or {})

    def ref_series(column: str) -> pl.Series:
        return own[column] if column in own else reference[column]

    notes: list[str] = []
    if current.height < config.min_rows:
        notes.append(
            f"only {current.height} current rows (fewer than {config.min_rows}); tests are weak"
        )
    skipped = [
        c
        for c in (*numeric, *categorical)
        if (c not in reference and c not in own) or c not in current
    ]
    pending: list[dict[str, Any]] = []
    for column in numeric:
        if column in skipped:
            continue
        ref = ref_series(column).cast(pl.Float64, strict=False).to_numpy()
        cur = current[column].cast(pl.Float64, strict=False).to_numpy()
        distinct = np.unique(_finite(ref)).size
        base = _base(column, ref, cur, config)
        if distinct <= DISCRETE_MAX_VALUES:
            value = categorical_psi(_as_labels(ref), _as_labels(cur), top=config.top_categories)
            pending.append(
                {**base, "test": "psi", "statistic": value, "psi": value, "p_value": None}
            )
        else:
            statistic, p_value = ks_test(ref, cur)
            pending.append(
                {
                    **base,
                    "test": "ks",
                    "statistic": statistic,
                    "p_value": p_value,
                    "psi": numeric_psi(ref, cur),
                }
            )
    for column in categorical:
        if column in skipped:
            continue
        ref_values = ref_series(column).cast(pl.String, strict=False).to_list()
        cur_values = current[column].cast(pl.String, strict=False).to_list()
        value = categorical_psi(ref_values, cur_values, top=config.top_categories)
        pending.append(
            {
                "column": column,
                "test": "psi",
                "statistic": value,
                "p_value": None,
                "psi": value,
                "reference_mean": None,
                "current_mean": None,
                "reference_missing": _missing_share(ref_values),
                "current_missing": _missing_share(cur_values),
                "key": column in config.key_features,
            }
        )

    tested = [p for p in pending if p["p_value"] is not None]
    for item, corrected in zip(
        tested, benjamini_hochberg([p["p_value"] for p in tested]), strict=True
    ):
        item["p_adjusted"] = corrected
    columns = []
    for item in pending:
        adjusted: float | None = item.get("p_adjusted")
        if item["test"] == "ks":
            drifted = (adjusted is not None and adjusted < config.alpha) or item[
                "psi"
            ] > config.psi_threshold
        else:
            drifted = item["psi"] > config.psi_threshold
        if item["current_missing"] == 1 and item["reference_missing"] < 1:
            drifted = True
        columns.append(ColumnDrift(**{"p_adjusted": None, **item, "drifted": drifted}))
    columns.sort(key=lambda c: (not c.drifted, not c.key, -c.psi))
    return DriftReport(
        reference_rows=reference.height,
        current_rows=current.height,
        alpha=config.alpha,
        psi_threshold=config.psi_threshold,
        columns=tuple(columns),
        skipped=tuple(skipped),
        notes=tuple(notes),
    )


def _base(
    column: str, ref: npt.NDArray[np.float64], cur: npt.NDArray[np.float64], config: DriftConfig
) -> dict[str, Any]:
    ref_f, cur_f = _finite(ref), _finite(cur)
    return {
        "column": column,
        "reference_mean": float(ref_f.mean()) if ref_f.size else None,
        "current_mean": float(cur_f.mean()) if cur_f.size else None,
        "reference_missing": float(1 - ref_f.size / ref.size) if ref.size else 0.0,
        "current_missing": float(1 - cur_f.size / cur.size) if cur.size else 0.0,
        "key": column in config.key_features,
    }


def _as_labels(values: npt.NDArray[np.float64]) -> list[str | None]:
    return [None if not math.isfinite(v) else f"{v:g}" for v in values.tolist()]


def _missing_share(values: Sequence[object]) -> float:
    return sum(v is None for v in values) / len(values) if values else 0.0


# ---------------------------------------------------------------- label-based performance


def rolling_recall(
    scored: pl.DataFrame,
    *,
    window: int = 500,
    min_recall: float = 0.3,
    min_frauds: int = 10,
) -> PerformanceReport:
    """Recall at the decision threshold over consecutive windows of ``window`` labelled
    transactions in event-time order.

    ``scored`` needs ``event_time``, ``is_fraud`` (null while unknown) and ``decision``
    (approve, review or block). A fraud counts as caught when it was sent to review or
    blocked; ``block_recall`` counts blocks only.
    """
    if window < 1:
        msg = "window must be at least 1"
        raise ValueError(msg)
    labelled = scored.filter(pl.col("is_fraud").is_not_null()).sort("event_time")
    notes: list[str] = []
    if labelled.is_empty():
        notes.append("no labelled transactions yet")
    windows = []
    for start in range(0, labelled.height, window):
        part = labelled.slice(start, window)
        fraud = part["is_fraud"].cast(pl.Boolean)
        flagged = part["decision"].is_in(["review", "block"])
        blocked = part["decision"] == "block"
        windows.append(
            RecallWindow(
                start=str(part["event_time"].min()),
                end=str(part["event_time"].max()),
                transactions=part.height,
                frauds=int(fraud.sum()),
                flagged_frauds=int((fraud & flagged).sum()),
                blocked_frauds=int((fraud & blocked).sum()),
                flagged_legit=int((~fraud & flagged).sum()),
            )
        )
    return PerformanceReport(
        windows=tuple(windows), min_recall=min_recall, min_frauds=min_frauds, notes=tuple(notes)
    )


# ---------------------------------------------------------------- report text


def render_markdown(drift: DriftReport, performance: PerformanceReport | None = None) -> str:
    verdict = "DRIFT on key features" if drift.alert else "no drift on key features"
    lines = [
        "# Drift report",
        "",
        f"**{verdict}.** Reference {drift.reference_rows:,} rows, current window "
        f"{drift.current_rows:,} rows. KS p-values corrected with Benjamini-Hochberg; a "
        f"column drifts when its corrected p < {drift.alpha} (KS) or PSI > "
        f"{drift.psi_threshold} (categorical and few-valued columns). Only key columns "
        "raise the alert (ADR-0016).",
        "",
        "| Column | Key | Test | Statistic | Corrected p | PSI | Mean (ref -> now) | Drifted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in drift.columns:
        p = "" if c.p_adjusted is None else f"{c.p_adjusted:.2g}"
        means = (
            ""
            if c.reference_mean is None or c.current_mean is None
            else f"{c.reference_mean:.4g} -> {c.current_mean:.4g}"
        )
        lines.append(
            f"| {c.column} | {'yes' if c.key else ''} | {c.test} | {c.statistic:.3f} | {p} "
            f"| {c.psi:.3f} | {means} | {'**yes**' if c.drifted else ''} |"
        )
    lines.extend(f"\nNote: {note}." for note in drift.notes)
    if drift.skipped:
        lines.append(f"\nSkipped (not in both windows): {', '.join(drift.skipped)}.")
    if performance is not None:
        lines += ["", *_performance_lines(performance)]
    return "\n".join(lines) + "\n"


def _performance_lines(performance: PerformanceReport) -> list[str]:
    verdict = (
        f"RECALL BELOW {performance.min_recall:.0%}"
        if performance.alert
        else f"recall at or above {performance.min_recall:.0%}"
    )
    lines = [
        "## Label-based performance",
        "",
        f"**{verdict}** in the latest window with at least {performance.min_frauds} frauds. "
        "Recall counts frauds sent to review or blocked.",
        "",
        "| Window | Transactions | Frauds | Recall | Block recall | Legit flagged |",
        "|---|---|---|---|---|---|",
    ]
    for i, w in enumerate(performance.windows, 1):
        recall = "" if w.recall is None else f"{w.recall:.1%}"
        block = "" if w.block_recall is None else f"{w.block_recall:.1%}"
        lines.append(
            f"| {i}: {w.start[:16]} to {w.end[:16]} | {w.transactions} | {w.frauds} | {recall} "
            f"| {block} | {w.flagged_legit} |"
        )
    lines += [f"\nNote: {n}." for n in performance.notes]
    return lines
