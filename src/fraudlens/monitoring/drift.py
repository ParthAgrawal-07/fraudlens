"""Command line for ``make drift``: compare recent traffic with the training reference.

* **Reference**: a seeded sample of the training features (``gold/features_train.parquet``
  by default) and, for the score, the student's validation scores that ``make bundle``
  saved in ``score_reference.json``.
* **Current**: the latest ``--window`` scored transactions, read from the API's score log
  (a Redis Stream; ``--current redis``, the default) or from a Parquet file of the same
  columns (``--current path/to/file.parquet``).
* **Performance**: with ``--log`` (a ``make replay`` run log, which knows each label),
  recall at the decision threshold over rolling windows of labelled transactions.

Writes ``reports/drift/drift_report.{json,md,html}`` and prints the verdict. With
``--fail-on-alert`` it exits 3 when drift fires on a key feature or recall falls below
``--min-recall``, so a scheduler can act on it. Tests and thresholds: ADR-0016.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import polars as pl

from fraudlens.bootstrap import build_score_log
from fraudlens.config import Settings
from fraudlens.core.drift import (
    KEY_FEATURES,
    SCORE,
    DriftConfig,
    DriftReport,
    PerformanceReport,
    detect_drift,
    render_markdown,
    rolling_recall,
)
from fraudlens.core.layout import DataLayout
from fraudlens.monitoring.html import render_html

REPORT_DIR = "drift"
SCORE_REFERENCE_FILE = "score_reference.json"
#: Columns of the score log that are bookkeeping, not model inputs.
NOT_TESTED = frozenset(
    {"transaction_id", "event_time", "event_seconds", "is_fraud", "decision", "model_version"}
)
EXIT_ALERT = 3


@dataclass(frozen=True)
class DriftOutcome:
    drift: DriftReport
    performance: PerformanceReport | None
    paths: tuple[Path, ...]

    @property
    def alert(self) -> bool:
        return self.drift.alert or (self.performance is not None and self.performance.alert)


def load_reference(data_dir: Path, split: str, rows: int, seed: int) -> pl.DataFrame:
    path = DataLayout(data_dir).gold_dir / f"features_{split}.parquet"
    if not path.exists():
        msg = f"{path} not found; run make features first"
        raise FileNotFoundError(msg)
    frame = pl.read_parquet(path)
    return frame.sample(min(rows, frame.height), seed=seed) if rows else frame


def load_score_reference(bundle_dir: Path) -> pl.Series | None:
    path = bundle_dir / SCORE_REFERENCE_FILE
    if not path.exists():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    return pl.Series(SCORE, document["scores"], dtype=pl.Float64)


def load_current(settings: Settings, source: str, window: int) -> pl.DataFrame:
    if source == "redis":
        log = build_score_log(settings)
        if log is None:
            msg = "the score log is off (FRAUDLENS_SCORE_LOG_MAXLEN=0); pass a Parquet file"
            raise ValueError(msg)
        entries = log.recent(window)
        if not entries:
            msg = f"the score log {settings.score_log_key} is empty; score some traffic first"
            raise ValueError(msg)
        return pl.from_dicts(list(entries), infer_schema_length=None)
    frame = pl.read_parquet(source)
    return frame.tail(window)


def tested_columns(reference: pl.DataFrame, current: pl.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric and categorical columns present in the current window and the reference."""
    numeric, categorical = [], []
    for column, observed in current.schema.items():
        if column in NOT_TESTED or column == SCORE or column not in reference:
            continue
        dtype = reference.schema[column] if observed == pl.Null else observed
        if dtype.is_numeric() or dtype == pl.Null:
            numeric.append(column)
        elif dtype == pl.String:
            categorical.append(column)
    return numeric, categorical


def run(
    settings: Settings,
    *,
    current: pl.DataFrame,
    reference: pl.DataFrame,
    score_reference: pl.Series | None,
    replay_log: pl.DataFrame | None = None,
    config: DriftConfig | None = None,
    recall_window: int = 500,
    min_recall: float = 0.3,
) -> DriftOutcome:
    numeric, categorical = tested_columns(reference, current)
    column_reference: dict[str, pl.Series] = {}
    if score_reference is not None and SCORE in current:
        numeric.append(SCORE)
        column_reference[SCORE] = score_reference
    drift = detect_drift(
        reference,
        current,
        numeric=numeric,
        categorical=categorical,
        config=config,
        column_reference=column_reference,
    )
    if score_reference is None:
        drift = _with_note(drift, "no score_reference.json in the bundle; score not tested")
    performance = None
    if replay_log is not None:
        scored = replay_log.filter((pl.col("kind") == "score") & (pl.col("status") == 200))
        performance = rolling_recall(scored, window=recall_window, min_recall=min_recall)

    out_dir = settings.reports_dir / REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "drift": drift.to_dict(),
        "performance": None
        if performance is None
        else {
            "alert": performance.alert,
            "min_recall": performance.min_recall,
            "windows": [
                {**asdict(w), "recall": w.recall, "block_recall": w.block_recall}
                for w in performance.windows
            ],
        },
    }
    paths = (
        out_dir / "drift_report.json",
        out_dir / "drift_report.md",
        out_dir / "drift_report.html",
    )
    paths[0].write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    paths[1].write_text(render_markdown(drift, performance), encoding="utf-8")
    paths[2].write_text(
        render_html(drift, performance, reference, current, column_reference), encoding="utf-8"
    )
    return DriftOutcome(drift=drift, performance=performance, paths=paths)


def _with_note(report: DriftReport, note: str) -> DriftReport:
    return replace(report, notes=(*report.notes, note))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare recent traffic with the training reference (ADR-0016)."
    )
    parser.add_argument(
        "--current", default="redis", help="'redis' (the score log) or a Parquet path"
    )
    parser.add_argument("--window", type=int, default=2000, help="latest N scored transactions")
    parser.add_argument("--reference-split", default="train", choices=("train", "val"))
    parser.add_argument("--reference-rows", type=int, default=20_000, help="0 uses every row")
    parser.add_argument("--log", type=Path, default=None, help="replay run log for recall")
    parser.add_argument("--recall-window", type=int, default=500)
    parser.add_argument("--min-recall", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument(
        "--key-features", nargs="+", default=list(KEY_FEATURES), help="columns that alert"
    )
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings()
    try:
        current = load_current(settings, args.current, args.window)
        reference = load_reference(
            settings.data_dir, args.reference_split, args.reference_rows, settings.seed
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    replay_log = pl.read_parquet(args.log) if args.log is not None else None
    outcome = run(
        settings,
        current=current,
        reference=reference,
        score_reference=load_score_reference(settings.bundle_dir),
        replay_log=replay_log,
        config=DriftConfig(
            alpha=args.alpha,
            psi_threshold=args.psi_threshold,
            key_features=tuple(args.key_features),
        ),
        recall_window=args.recall_window,
        min_recall=args.min_recall,
    )
    drifted = [c.column for c in outcome.drift.drifted_columns if c.key]
    print(
        f"{'DRIFT' if outcome.drift.alert else 'no drift'} on key features"
        + (f" ({', '.join(drifted)})" if drifted else "")
        + f"; {len(outcome.drift.drifted_columns)} of {len(outcome.drift.columns)} columns "
        "drifted overall"
    )
    if outcome.performance is not None and outcome.performance.judged:
        latest = outcome.performance.judged[-1]
        print(
            f"recall in the latest window: {latest.recall:.1%} "
            f"({latest.flagged_frauds}/{latest.frauds} frauds flagged)"
            + (" - BELOW THE FLOOR" if outcome.performance.alert else "")
        )
    print(f"reports: {', '.join(str(p) for p in outcome.paths)}")
    return EXIT_ALERT if args.fail_on_alert and outcome.alert else 0


if __name__ == "__main__":
    raise SystemExit(main())
