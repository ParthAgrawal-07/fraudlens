"""Record an evaluation: metrics to the MetricsSink, a row to reports/model_comparison.md."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fraudlens.core.evaluation import EvalResult, markdown_header, markdown_row
from fraudlens.core.ports import MetricsSink

COMPARISON_FILE = "model_comparison.md"
_INTRO = (
    "# Model comparison\n\n"
    "One row per evaluated model, appended by `fraudlens.training.reporting`. Metrics are on "
    "the test split unless the model name says otherwise. Recall and precision are at the "
    "threshold that keeps the false positive rate at or under 1%; savings use the cost "
    "matrix in ADR-0004. Compare rows only when the data version matches.\n\n"
)


def log_evaluation(sink: MetricsSink, result: EvalResult, *, split: str = "test") -> None:
    sink.log_metrics(result.metrics(prefix=f"{split}_"))
    sink.log_params({"eval_max_fpr": result.max_fpr})


def calibration_json(result: EvalResult) -> str:
    return json.dumps([asdict(b) for b in result.calibration], indent=2)


def append_comparison_row(
    reports_dir: Path,
    model: str,
    result: EvalResult,
    *,
    data_version: str,
    run_id: str = "",
) -> str:
    """Append one row (creating the file with its header if needed) and return the row."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / COMPARISON_FILE
    row = markdown_row(model, result, data_version=data_version, run_id=run_id)
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        path.write_text(_INTRO + "\n".join(markdown_header()) + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")
    return row
