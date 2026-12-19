"""Time ``make features`` and check its output (FL-27): ``make bench-features``.

Each repeat runs the feature build in a fresh process with the timeline cache removed
(``gold/timeline_features.*``), so every run computes the features from silver, and
reads that process's wall time and peak resident memory. Then it hashes the outputs:
the bytes of each ``gold/features_{split}.parquet`` and a hash of their rows, so a
change that only speeds the build up must leave both identical.

    make bench-features DATA_DIR=data            # before and after a change, compare
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

CHILD = """
import json, resource, sys, time
from datetime import timedelta
from fraudlens.config import Settings
from fraudlens.core.features import FeatureConfig
from fraudlens.training import features
started = time.perf_counter()
features.run(Settings(), FeatureConfig(), use_mlflow=False)
wall = time.perf_counter() - started
peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({"wall_s": wall, "peak_mb": peak_kb / 1024}))
"""
SPLITS = ("train", "val", "test")


def output_hashes(gold: Path) -> dict[str, dict[str, str]]:
    hashes = {}
    for split in SPLITS:
        path = gold / f"features_{split}.parquet"
        frame = pl.read_parquet(path)
        rows = frame.hash_rows(seed=0).to_numpy().tobytes()
        hashes[split] = {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows_sha256": hashlib.sha256(rows + str(frame.schema).encode()).hexdigest(),
        }
    return hashes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--label", default="", help="a name for this run, e.g. the git sha")
    parser.add_argument("--output", type=Path, default=Path("reports/features_speed.json"))
    args = parser.parse_args(argv)
    gold = args.data_dir / "gold"
    runs = []
    for _ in range(args.repeats):
        for cached in gold.glob("timeline_features.*"):
            cached.unlink()
        out = (
            subprocess.run(  # noqa: S603 - fixed argv
                [sys.executable, "-c", CHILD],
                env={**__import__("os").environ, "FRAUDLENS_DATA_DIR": str(args.data_dir)},
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        runs.append(json.loads(out))
        print(f"  {runs[-1]['wall_s']:.2f} s, peak {runs[-1]['peak_mb']:.0f} MB", flush=True)
    result = {
        "label": args.label,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_dir": str(args.data_dir),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "polars": pl.__version__,
        "wall_s_median": statistics.median(r["wall_s"] for r in runs),
        "peak_mb_median": statistics.median(r["peak_mb"] for r in runs),
        "runs": runs,
        "outputs": output_hashes(gold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"median {result['wall_s_median']:.2f} s, peak {result['peak_mb_median']:.0f} MB; "
        f"wrote {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
