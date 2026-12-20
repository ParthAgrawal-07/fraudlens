"""The student sweep's report (FL-74); the training itself runs in make student-sweep."""

from __future__ import annotations

from fraudlens.training.student_sweep import VARIANTS, SweepRow, render


def test_render_marks_the_best_recall_and_warns_about_selection() -> None:
    rows = [
        SweepRow("baseline (FL-16)", 0.51, 0.449, 0.020, 7, 17953, 0.6),
        SweepRow("logit matching", 0.53, 0.47, 0.021, 6, 17953, 0.6),
    ]
    text = render(rows, 0.6185, 0.529)
    assert "| logit matching (best) | 0.5300 | 47.0% |" in text
    assert "Teacher (the ensemble): PR-AUC 0.6185, recall at 1% FPR 52.9%" in text
    assert "confirm the best variant on unseen data" in text


def test_the_baseline_variant_changes_nothing() -> None:
    assert VARIANTS["baseline (FL-16)"] == {}
