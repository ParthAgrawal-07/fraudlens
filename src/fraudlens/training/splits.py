"""Command line for ``make splits``: silver -> gold train/val/test Parquet.

Usage: ``python -m fraudlens.training.splits [--train-frac 0.70] [--val-frac 0.15]
[--gap-days 7] [--no-mlflow]``

The leakage checks run before anything is written; if one fails, no gold file changes.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import polars as pl

from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.core.leakage import check_split
from fraudlens.core.splits import TimeSplit, time_split
from fraudlens.core.versioning import read_version
from fraudlens.training.provenance import run_tags

SPLITS = ("train", "val", "test")


def split_summary(split: TimeSplit, data_version: str) -> dict[str, object]:
    windows = {"train": split.windows.train, "val": split.windows.val, "test": split.windows.test}
    frames = {"train": split.train, "val": split.val, "test": split.test}
    parts: dict[str, object] = {}
    for name in SPLITS:
        frame, window = frames[name], windows[name]
        rows = frame.height
        fraud = int(frame["is_fraud"].sum()) if rows else 0
        parts[name] = {
            "start": window.start.isoformat(),
            "end": window.end.isoformat(),
            "rows": rows,
            "fraud_rows": fraud,
            "fraud_rate": fraud / rows if rows else 0.0,
        }
    return {
        "data_version": data_version,
        "gap_days": split.windows.gap / timedelta(days=1),
        "splits": parts,
    }


def write_gold(silver_path: Path, layout: DataLayout, split: TimeSplit) -> dict[str, object]:
    check_split(split)
    summary = split_summary(split, read_version(layout.version_file))
    layout.gold_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(SPLITS, (split.train, split.val, split.test), strict=True):
        frame.write_parquet(layout.gold_split(name))
    summary["silver"] = str(silver_path)
    (layout.gold_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--gap-days", type=float, default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings()
    layout = DataLayout(settings.data_dir)
    if args.gap_days is None:
        dataset = json.loads(layout.silver_manifest.read_text(encoding="utf-8"))["dataset"]
        args.gap_days = 1.0 if dataset == "paysim" else 7.0
    silver = pl.read_parquet(layout.silver_transactions)
    split = time_split(silver, args.train_frac, args.val_frac, timedelta(days=args.gap_days))
    summary = write_gold(layout.silver_transactions, layout, split)
    if not args.no_mlflow:
        with build_metrics_sink(settings, run_name="splits") as sink:
            sink.set_tags({**run_tags(layout.version_file), "stage": "splits"})
            sink.log_params(
                {
                    "train_frac": args.train_frac,
                    "val_frac": args.val_frac,
                    "gap_days": args.gap_days,
                }
            )
            parts = summary["splits"]
            assert isinstance(parts, dict)  # noqa: S101 - narrows the JSON-shaped summary
            sink.log_metrics(
                {
                    f"{name}_{k}": float(v)
                    for name, part in parts.items()
                    for k, v in part.items()
                    if k in {"rows", "fraud_rate"}
                }
            )
    print(json.dumps(summary, indent=2))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
