"""Seconds per training epoch with and without mixed precision and loader workers (FL-27).

Trains ``--model`` (GRU by default) for ``--epochs`` on the prepared sequences once per
setting and reports the median seconds per epoch and the best validation PR-AUC, so a
speed-up can be checked against seed noise. Mixed precision only runs on CUDA; on a CPU
the AMP rows are the FP32 runs. Nothing is logged to MLflow and no checkpoint is kept
beyond ``FRAUDLENS_CHECKPOINT_DIR``.

    make bench-epoch DEVICE=cuda          # in notebooks/train_on_gpu.ipynb, after make sequences
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fraudlens.config import Settings
from fraudlens.training.train_sequence import train_one
from fraudlens.training.trainer import TrainerConfig, resolve_device

#: Name -> (mixed precision, DataLoader workers).
SETTINGS: dict[str, tuple[bool, int]] = {
    "fp32, 0 workers": (False, 0),
    "amp, 0 workers": (True, 0),
    "amp, 2 workers": (True, 2),
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--model", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None, help="default: reports dir")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    results = {}
    for name, (amp, workers) in SETTINGS.items():
        config = TrainerConfig(
            epochs=args.epochs,
            device=args.device,
            patience=args.epochs,
            amp=amp,
            num_workers=workers,
        )
        run = train_one(
            Settings(), kind=args.model, seed=args.seed, trainer_config=config, use_mlflow=False
        )
        seconds = [e.seconds for e in run.train.history]
        results[name] = {
            "seconds_per_epoch": statistics.median(seconds[1:] or seconds),  # skip warm-up
            "best_val_pr_auc": run.train.best_val_pr_auc,
            "epochs": len(seconds),
        }
        print(
            f"{name:16s} {results[name]['seconds_per_epoch']:.2f} s/epoch, "
            f"val PR-AUC {run.train.best_val_pr_auc:.4f}",
            flush=True,
        )
    report = {
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": args.model,
        "device": str(device),
        "seed": args.seed,
        "results": results,
    }
    output = args.output or Settings().reports_dir / "epoch_speed.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
