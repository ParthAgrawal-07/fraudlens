"""``make eval-fresh``: measure the served model on fresh labelled data (FL-74, ADR-0025).

Two sources (see :mod:`fraudlens.core.fresh`):

* ``--input PATH`` (Parquet or CSV, silver columns plus ``is_fraud`` and optionally
  ``labelled_at``): rows after the training period, replayed in time order through the
  serving stack on a temporary Redis prefix at ``FRAUDLENS_REDIS_URL``, which is deleted
  afterwards. The first ``--warmup-days`` only build online state.
* ``--live``: the running API's score log joined with the labels in its audit trail.

Writes ``reports/fresh_evaluation.md`` and ``.json``. Usage: ``python -m
fraudlens.training.fresh_eval --input data/fresh.parquet [--warmup-days 7]`` or ``--live``.
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fraudlens.bootstrap import (
    build_audit_log,
    build_online_features,
    build_score_log,
    build_scoring_service,
)
from fraudlens.config import Settings
from fraudlens.core.fresh import (
    Expected,
    FreshEvaluation,
    evaluate,
    join_live,
    render_markdown,
    replay,
)
from fraudlens.core.serving import ServingBundle
from fraudlens.core.splits import EVENT_TIME

log = logging.getLogger("fraudlens.fresh_eval")
REPORT = "fresh_evaluation"
REQUIRED = ("transaction_id", EVENT_TIME, "amount", "is_fraud")


def read_rows(path: Path) -> pl.DataFrame:
    frame = (
        pl.read_csv(path, try_parse_dates=True) if path.suffix == ".csv" else pl.read_parquet(path)
    )
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")
    if frame.schema[EVENT_TIME] == pl.Utf8:
        frame = frame.with_columns(pl.col(EVENT_TIME).str.to_datetime(time_zone="UTC"))
    if getattr(frame.schema[EVENT_TIME], "time_zone", None) is None:
        frame = frame.with_columns(pl.col(EVENT_TIME).dt.replace_time_zone("UTC"))
    return frame.sort(EVENT_TIME, "transaction_id")


def expected_from(bundle: ServingBundle) -> Expected | None:
    if bundle.policy is None:
        return None
    return Expected(bundle.policy.block_fpr, bundle.policy.review_rate)


def run_replay(
    settings: Settings, path: Path, *, warmup_days: float, resamples: int
) -> tuple[FreshEvaluation, str]:
    bundle = ServingBundle.load(settings.bundle_dir)
    frame = read_rows(path)
    if frame.is_empty():
        raise ValueError(f"{path} has no rows")
    prefix = f"fraudlens:fresh:{uuid.uuid4().hex[:12]}"
    engine = build_online_features(
        settings, bundle.feature_config, prefix=prefix, history=bundle.history
    )
    quiet = settings.model_copy(
        update={"score_log_maxlen": 0, "candidate_dir": None, "ab_treatment_share": 0.0}
    )
    service = build_scoring_service(quiet, engine=engine)
    start = frame[EVENT_TIME][0]
    warmup_until = start + timedelta(days=warmup_days) if warmup_days > 0 else None

    def refused(row: Any, error: Exception) -> None:
        log.warning("row %s refused: %s", row.get("transaction_id"), error)

    try:
        scored, warmup, skipped = replay(
            service,
            frame.iter_rows(named=True),
            label_delay=bundle.feature_config.label_delay,
            warmup_until=warmup_until,
            on_error=refused,
        )
    finally:
        engine.flush()
        service.close()
    result = evaluate(
        scored,
        source=f"a replay of `{path.name}`",
        expected=expected_from(bundle),
        warmup_rows=warmup,
        skipped=skipped,
        resamples=resamples,
        seed=settings.seed,
    )
    return result, bundle.label


def run_live(settings: Settings, *, count: int, resamples: int) -> tuple[FreshEvaluation, str]:
    bundle = ServingBundle.load(settings.bundle_dir)
    score_log = build_score_log(settings)
    if score_log is None:
        raise ValueError("the score log is off (FRAUDLENS_SCORE_LOG_MAXLEN=0)")
    scores = score_log.recent(count)
    audit = build_audit_log(settings).recent(settings.audit_maxlen)
    joined = join_live(scores, audit)
    result = evaluate(
        joined,
        source=f"live traffic (the last {len(scores):,} scores, {len(joined):,} with labels)",
        expected=expected_from(bundle),
        resamples=resamples,
        seed=settings.seed,
    )
    return result, bundle.label


def write_report(settings: Settings, result: FreshEvaluation, model: str) -> Path:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    markdown = settings.reports_dir / f"{REPORT}.md"
    markdown.write_text(render_markdown(result, model=model), encoding="utf-8")
    payload = {"model": model, **result.as_dict()}
    (settings.reports_dir / f"{REPORT}.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return markdown


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="labelled rows after the training period")
    source.add_argument("--live", action="store_true", help="the API's score log and labels")
    parser.add_argument("--warmup-days", type=float, default=7.0)
    parser.add_argument("--count", type=int, default=50_000, help="--live: newest scores read")
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args(argv)
    settings = Settings()
    if args.live:
        result, model = run_live(settings, count=args.count, resamples=args.resamples)
    else:
        result, model = run_replay(
            settings, args.input, warmup_days=args.warmup_days, resamples=args.resamples
        )
    path = write_report(settings, result, model)
    print(path.read_text(encoding="utf-8"))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
