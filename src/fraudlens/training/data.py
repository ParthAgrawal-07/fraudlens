"""Command line for ``make data``.

Usage: ``python -m fraudlens.training.data [--dataset ieee-cis|paysim] [--force-download]``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict

from fraudlens.bootstrap import build_downloader, build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.datasets import DATASETS
from fraudlens.core.layout import DataLayout
from fraudlens.training import data_pipeline
from fraudlens.training.provenance import run_tags


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="ieee-cis")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true", help="skip logging the run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = Settings()
    layout = DataLayout(settings.data_dir)
    summary = data_pipeline.run(
        DATASETS[args.dataset], layout, build_downloader(), force_download=args.force_download
    )
    if not args.no_mlflow:
        with build_metrics_sink(settings, run_name=f"data-{args.dataset}") as sink:
            sink.set_tags({**run_tags(layout.version_file), "stage": "data"})
            sink.log_params({"dataset": summary.dataset})
            sink.log_metrics(
                {
                    "rows": summary.rows,
                    "fraud_rows": summary.fraud_rows,
                    "fraud_rate": summary.fraud_rate,
                    "users": summary.users,
                }
            )
    for key, value in asdict(summary).items():
        print(f"{key:>12}: {value}")  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
