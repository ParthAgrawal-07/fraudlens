"""The optimized copies of a bundle's student (FL-25), described by ``optimized/manifest.json``.

``make optimize-onnx`` writes them next to the bundle: the graph after ONNX Runtime's
offline optimizations (``student.opt.onnx``) and a dynamically quantized INT8 copy
(``student.int8.onnx``) with the verdict on it. The INT8 copy is kept only when its
PR-AUC on late validation is less than one point below FP32 (ADR-0020); the manifest
records the numbers either way.

The manifest is bound to the bundle's own ``student.onnx`` by checksum, so a rebuilt or
promoted bundle never serves a stale optimized copy: :meth:`OptimizedModels.load` refuses
it and ``make optimize-onnx`` has to run again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraudlens.core.serving import ServingBundle
from fraudlens.core.versioning import file_sha256

OPTIMIZED_DIR = "optimized"
MANIFEST_FILE = "manifest.json"
OPT_FILE = "student.opt.onnx"
INT8_FILE = "student.int8.onnx"
#: Keep INT8 only if PR-AUC drops by less than this (one point, the FL-25 rule).
MAX_PR_AUC_DROP = 0.01


class StaleOptimizationError(ValueError):
    """The optimized copies are missing, altered or made from another student."""


@dataclass(frozen=True)
class QuantizationVerdict:
    kept: bool
    reason: str
    pr_auc_fp32: float | None
    pr_auc_int8: float | None
    recall_fp32: float | None
    recall_int8: float | None
    max_abs_diff: float
    decision_changes: int
    rows: int

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def judge_int8(
    *,
    pr_auc_fp32: float | None,
    pr_auc_int8: float | None,
    recall_fp32: float | None,
    recall_int8: float | None,
    max_abs_diff: float,
    decision_changes: int,
    rows: int,
) -> QuantizationVerdict:
    """Keep INT8 only when PR-AUC is measurable and drops by less than one point."""
    if pr_auc_fp32 is None or pr_auc_int8 is None:
        kept, reason = False, "PR-AUC not measurable (no frauds or only frauds in the sample)"
    else:
        drop = pr_auc_fp32 - pr_auc_int8
        kept = drop < MAX_PR_AUC_DROP
        reason = (
            f"PR-AUC {pr_auc_fp32:.4f} -> {pr_auc_int8:.4f} ({-drop * 100:+.2f} points; "
            f"the limit is a drop of {MAX_PR_AUC_DROP * 100:g} point)"
        )
    return QuantizationVerdict(
        kept=kept,
        reason=reason,
        pr_auc_fp32=pr_auc_fp32,
        pr_auc_int8=pr_auc_int8,
        recall_fp32=recall_fp32,
        recall_int8=recall_int8,
        max_abs_diff=max_abs_diff,
        decision_changes=decision_changes,
        rows=rows,
    )


@dataclass(frozen=True)
class OptimizedModels:
    directory: Path
    source_sha256: str
    int8: QuantizationVerdict

    @property
    def opt_path(self) -> Path:
        return self.directory / OPT_FILE

    @property
    def int8_path(self) -> Path:
        return self.directory / INT8_FILE

    @classmethod
    def load(cls, bundle: ServingBundle) -> OptimizedModels:
        """The verified optimized copies of ``bundle``'s student."""
        directory = bundle.directory / OPTIMIZED_DIR
        manifest_path = directory / MANIFEST_FILE
        if not manifest_path.is_file():
            msg = f"no optimized models in {directory}: run make optimize-onnx"
            raise StaleOptimizationError(msg)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_sha256") != file_sha256(bundle.onnx_path):
            msg = f"{directory} was made from another student.onnx: run make optimize-onnx"
            raise StaleOptimizationError(msg)
        for name, expected in manifest.get("checksums", {}).items():
            path = directory / name
            if not path.is_file() or file_sha256(path) != expected:
                msg = f"checksum mismatch for {path}: run make optimize-onnx"
                raise StaleOptimizationError(msg)
        if set(manifest.get("checksums", {})) != {OPT_FILE, INT8_FILE}:
            raise StaleOptimizationError(f"{manifest_path} must list {OPT_FILE} and {INT8_FILE}")
        return cls(
            directory=directory,
            source_sha256=str(manifest["source_sha256"]),
            int8=QuantizationVerdict(**manifest["int8"]),
        )
