"""FL-25: offline-optimized and INT8 copies of the student, and how the API picks them."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.bootstrap import build_student_model
from fraudlens.config import Settings
from fraudlens.core.optimized import (
    INT8_FILE,
    MANIFEST_FILE,
    OPT_FILE,
    OPTIMIZED_DIR,
    OptimizedModels,
    StaleOptimizationError,
    judge_int8,
)
from fraudlens.core.serving import ServingBundle
from fraudlens.training import onnx_opt
from fraudlens.training.serving_eval import calibrated_scores, late_validation
from tests.conftest import workspace_settings


@pytest.fixture(scope="module")
def optimized_root(served_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of the served bundle after ``make optimize-onnx``."""
    root = tmp_path_factory.mktemp("optimized")
    shutil.copytree(served_root / "bundle", root / "bundle")
    settings = workspace_settings(served_root).model_copy(
        update={"bundle_dir": root / "bundle", "reports_dir": root / "reports"}
    )
    onnx_opt.optimize(settings)
    return root


def _settings(root: Path, names: str) -> Settings:
    return Settings(bundle_dir=root / "bundle", optimizations=names)  # type: ignore[arg-type]


def _verdict(fp32: float | None, int8: float | None) -> bool:
    return judge_int8(
        pr_auc_fp32=fp32,
        pr_auc_int8=int8,
        recall_fp32=None,
        recall_int8=None,
        max_abs_diff=0.0,
        decision_changes=0,
        rows=10,
    ).kept


def test_int8_is_kept_only_when_pr_auc_drops_less_than_one_point() -> None:
    assert _verdict(0.50, 0.495)
    assert _verdict(0.50, 0.52)  # better is fine
    assert not _verdict(0.50, 0.49)  # exactly one point
    assert not _verdict(0.50, 0.40)
    assert not _verdict(None, None)  # no frauds in the sample: cannot judge


def test_optimize_writes_verified_copies_and_a_report(optimized_root: Path) -> None:
    bundle = ServingBundle.load(optimized_root / "bundle")
    optimized = OptimizedModels.load(bundle)
    assert optimized.opt_path.is_file()
    assert optimized.int8_path.is_file()
    assert optimized.int8_path.stat().st_size < bundle.onnx_path.stat().st_size
    report = (optimized_root / "reports" / "quantization.md").read_text(encoding="utf-8")
    assert "INT8 kept" in report or "INT8 rejected" in report
    manifest = json.loads((optimized.directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["opt_max_abs_diff"] <= onnx_opt.OPT_TOLERANCE
    assert set(manifest["latency_ms"])
    assert manifest["int8"]["rows"] > 0


def test_optimized_graph_matches_the_exported_one(served_root: Path, optimized_root: Path) -> None:
    bundle = ServingBundle.load(optimized_root / "bundle")
    data = late_validation(workspace_settings(served_root), bundle)
    exported = calibrated_scores(OnnxModel(bundle.onnx_path).predict_tensors, data, bundle)
    optimized = OptimizedModels.load(bundle)
    opt = calibrated_scores(OnnxModel(optimized.opt_path).predict_tensors, data, bundle)
    int8 = calibrated_scores(OnnxModel(optimized.int8_path).predict_tensors, data, bundle)
    np.testing.assert_allclose(opt, exported, atol=onnx_opt.OPT_TOLERANCE)
    assert float(np.max(np.abs(int8 - exported))) == pytest.approx(
        optimized.int8.max_abs_diff, abs=1e-9
    )


def test_the_api_loads_the_file_each_mode_names(optimized_root: Path) -> None:
    bundle = ServingBundle.load(optimized_root / "bundle")
    optimized = OptimizedModels.load(bundle)
    sizes = {
        "": bundle.onnx_path.stat().st_size,
        "onnx_opt": optimized.opt_path.stat().st_size,
    }
    if optimized.int8.kept:
        sizes["int8"] = sizes["int8,onnx_opt"] = optimized.int8_path.stat().st_size
    for names, size in sizes.items():
        model = build_student_model(_settings(optimized_root, names), bundle)
        assert isinstance(model, OnnxModel)
        assert model.size_bytes == size, names


def test_a_rejected_int8_copy_fails_at_startup(optimized_root: Path, tmp_path: Path) -> None:
    shutil.copytree(optimized_root / "bundle", tmp_path / "bundle")
    manifest_path = tmp_path / "bundle" / OPTIMIZED_DIR / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["int8"]["kept"] = False
    manifest["int8"]["reason"] = "PR-AUC dropped"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    bundle = ServingBundle.load(tmp_path / "bundle")
    with pytest.raises(ValueError, match="int8 was rejected"):
        build_student_model(_settings(tmp_path, "int8"), bundle)
    build_student_model(_settings(tmp_path, "onnx_opt"), bundle)  # the rest still works


def test_stale_or_missing_copies_are_refused(optimized_root: Path, tmp_path: Path) -> None:
    shutil.copytree(optimized_root / "bundle", tmp_path / "bundle")
    bundle = ServingBundle.load(tmp_path / "bundle")
    folder = tmp_path / "bundle" / OPTIMIZED_DIR

    (folder / INT8_FILE).write_bytes(b"tampered")
    with pytest.raises(StaleOptimizationError, match="checksum"):
        OptimizedModels.load(bundle)

    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["source_sha256"] = "0" * 64
    (folder / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(StaleOptimizationError, match="another student"):
        OptimizedModels.load(bundle)

    shutil.rmtree(folder)
    with pytest.raises(StaleOptimizationError, match="make optimize-onnx"):
        build_student_model(_settings(tmp_path, "onnx_opt"), bundle)
    assert build_student_model(_settings(tmp_path, ""), bundle) is not None  # v1 needs none
    assert OPT_FILE != INT8_FILE
