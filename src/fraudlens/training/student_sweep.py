"""``make student-sweep``: distil several student variants and compare them (FL-74).

The review found the student 8 points of recall at 1% FPR behind the ensemble (44.9% vs
52.9%). Each variant here changes one thing that FL-74 added to ``make student`` (the
soft loss, extra weight on fraud rows or on the teacher's top-ranked rows, a wider
student). Each trains without MLflow into its own folder under ``build/student-sweep``,
so the registered student, ``reports/distillation.md`` and the checkpoints are untouched.

The table compares the variants on the later half of validation, the same rows FL-16 used
to compare teacher and student. Picking the best of several on those rows flatters the
winner a little: confirm the pick with ``make eval-fresh`` on unseen rows (or the one
test evaluation) before promoting it, and never re-pick on that data.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from fraudlens.config import Settings
from fraudlens.models.student import StudentConfig
from fraudlens.training.distill import DistillConfig, run

#: name -> changes from the FL-16 recipe.
VARIANTS: dict[str, dict[str, object]] = {
    "baseline (FL-16)": {},
    "logit matching": {"soft": "logit"},
    "fraud weight 4": {"fraud_weight": 4.0},
    "teacher top 5% x4": {"top_weight": 4.0},
    "logit + top 5% x4": {"soft": "logit", "top_weight": 4.0},
    "wider (64)": {"student": StudentConfig(d_model=64, hidden=64, mlp_hidden=128)},
}


@dataclass(frozen=True)
class SweepRow:
    name: str
    pr_auc: float
    recall_at_1pct_fpr: float
    brier: float
    best_epoch: int
    parameters: int
    onnx_ms_p50: float


def sweep(
    settings: Settings,
    base: DistillConfig,
    variants: dict[str, dict[str, object]],
    out_dir: Path,
) -> tuple[list[SweepRow], float, float]:
    """Train each variant; returns the rows and the teacher's PR-AUC and recall."""
    rows: list[SweepRow] = []
    teacher = (float("nan"), float("nan"))
    for index, (name, changes) in enumerate(variants.items()):
        work = out_dir / f"{index:02d}"
        local = settings.model_copy(update={"reports_dir": work / "reports"})
        merged = dict(changes)
        student = merged.get("student")
        if isinstance(student, StudentConfig):
            merged["student"] = replace(student, history=base.student.history)
        config = replace(base, **merged)  # type: ignore[arg-type]
        outcome = run(local, config, use_mlflow=False, onnx_dir=work)
        teacher = (outcome.teacher.pr_auc, outcome.teacher.recall_at_fpr)
        rows.append(
            SweepRow(
                name,
                outcome.student.pr_auc,
                outcome.student.recall_at_fpr,
                outcome.student.brier,
                outcome.train.best_epoch,
                outcome.parameters,
                outcome.latency["student (onnx)"].p50_ms,
            )
        )
    return rows, teacher[0], teacher[1]


def render(rows: Sequence[SweepRow], teacher_pr_auc: float, teacher_recall: float) -> str:
    best = max(rows, key=lambda r: (r.recall_at_1pct_fpr, r.pr_auc))
    lines = [
        "# Student distillation sweep",
        "",
        "Later half of validation. Teacher (the ensemble): PR-AUC "
        f"{teacher_pr_auc:.4f}, recall at 1% FPR {teacher_recall:.1%}.",
        "",
        "| Variant | PR-AUC | Recall at 1% FPR | Brier | Best epoch | Parameters | ONNX p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r.name}{' (best)' if r is best else ''} | {r.pr_auc:.4f} | "
        f"{r.recall_at_1pct_fpr:.1%} | {r.brier:.4f} | {r.best_epoch} | {r.parameters:,} | "
        f"{r.onnx_ms_p50:.2f} |"
        for r in rows
    ]
    lines += [
        "",
        "Chosen on these rows, so confirm the best variant on unseen data "
        "(`make eval-fresh`) before promoting it.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--epochs", type=int, default=DistillConfig().epochs)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only", nargs="*", help="variant names to run (default: all)")
    parser.add_argument("--out", type=Path, default=Path("build/student-sweep"))
    args = parser.parse_args(argv)
    settings = Settings()
    variants = {k: v for k, v in VARIANTS.items() if not args.only or k in args.only}
    if not variants:
        parser.error(f"no variant matches; known: {list(VARIANTS)}")
    base = DistillConfig(
        epochs=args.epochs, device=args.device, latency_samples=50, time_teacher=False
    )
    rows, teacher_pr_auc, teacher_recall = sweep(settings, base, variants, args.out)
    report = render(rows, teacher_pr_auc, teacher_recall)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "student_sweep.md").write_text(report, encoding="utf-8")
    (settings.reports_dir / "student_sweep.json").write_text(
        json.dumps([r.__dict__ for r in rows], indent=2) + "\n", encoding="utf-8"
    )
    print(report)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
