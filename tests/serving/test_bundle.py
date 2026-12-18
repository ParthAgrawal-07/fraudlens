"""``make bundle`` and the bundle it writes (FL-18)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import fakeredis
import pytest

from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.bootstrap import build_app, build_scoring_service
from fraudlens.core.serving import BUNDLE_FILE, SURROGATE_FILE, ServingBundle
from fraudlens.training import bundle as make_bundle
from tests.conftest import workspace_settings


def test_bundle_holds_the_student_and_what_serving_needs(
    served_root: Path, bundle: ServingBundle
) -> None:
    files = {p.name for p in (served_root / "bundle").iterdir()}
    assert files == {
        "bundle.json",
        "scaler.json",
        "score_reference.json",
        "student.json",
        "student.onnx",
        "surrogate.json",
        "vocabularies.json",
    }
    meta = json.loads((served_root / "bundle" / BUNDLE_FILE).read_text(encoding="utf-8"))
    student = json.loads((served_root / "bundle" / "student.json").read_text(encoding="utf-8"))
    assert meta["model_version"] == "1"
    assert meta["data_version"] == student["data_version"]
    assert meta["history"] == student["history"] == bundle.history == 8
    assert meta["teacher"] == student["teacher"]
    assert bundle.bands.review_at <= bundle.bands.block_at
    fidelity = meta["surrogate_fidelity"]
    assert 0 < fidelity["r2_val"] <= 1
    assert fidelity["rows_val"] > 0
    reference = json.loads(
        (served_root / "bundle" / make_bundle.SCORE_REFERENCE_FILE).read_text(encoding="utf-8")
    )
    assert reference["split"] == "val"
    assert reference["rows"] == len(reference["scores"]) > 0
    assert all(0.0 <= s <= 1.0 for s in reference["scores"])
    report = (served_root / "reports" / make_bundle.REPORT_FILE).read_text(encoding="utf-8")
    assert "fraudlens-student:1" in report
    assert "ridge regression on the student's logit" in report


def _copy(served_root: Path, tmp_path: Path) -> Path:
    target = tmp_path / "bundle"
    shutil.copytree(served_root / "bundle", target)
    return target


def test_load_refuses_an_incomplete_bundle(served_root: Path, tmp_path: Path) -> None:
    target = _copy(served_root, tmp_path)
    (target / "student.onnx").unlink()
    with pytest.raises(FileNotFoundError, match=r"student\.onnx"):
        ServingBundle.load(target)


def test_load_refuses_a_surrogate_for_other_columns(served_root: Path, tmp_path: Path) -> None:
    target = _copy(served_root, tmp_path)
    surrogate = json.loads((target / SURROGATE_FILE).read_text(encoding="utf-8"))
    surrogate["numeric_columns"] = list(reversed(surrogate["numeric_columns"]))
    (target / SURROGATE_FILE).write_text(json.dumps(surrogate), encoding="utf-8")
    with pytest.raises(ValueError, match="surrogate"):
        ServingBundle.load(target)


def test_load_refuses_an_unknown_format(served_root: Path, tmp_path: Path) -> None:
    target = _copy(served_root, tmp_path)
    meta = json.loads((target / BUNDLE_FILE).read_text(encoding="utf-8"))
    meta["format"] = 99
    (target / BUNDLE_FILE).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        ServingBundle.load(target)


def test_make_bundle_never_deletes_a_folder_that_is_not_a_bundle(
    served_root: Path, tmp_path: Path
) -> None:
    workspace = tmp_path / "w"
    shutil.copytree(served_root, workspace)
    settings = workspace_settings(workspace)
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        make_bundle.run(
            settings,
            make_bundle.BundleConfig(rows=500, check_rows=200),
            output=precious,
            use_mlflow=False,
        )
    assert (precious / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_make_bundle_replaces_an_earlier_bundle(served_root: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "w"
    shutil.copytree(served_root, workspace)
    settings = workspace_settings(workspace).model_copy(update={"bundle_dir": workspace / "bundle"})
    outcome = make_bundle.run(
        settings, make_bundle.BundleConfig(rows=500, check_rows=200), use_mlflow=False
    )
    loaded = ServingBundle.load(workspace / "bundle")
    assert loaded.model_version == outcome.bundle.model_version == "1"
    assert loaded.surrogate.fidelity["rows_fit"] <= 500


def test_bootstrap_wires_the_scoring_service(served_root: Path) -> None:
    settings = workspace_settings(served_root).model_copy(
        update={"bundle_dir": served_root / "bundle"}
    )
    bundle = ServingBundle.load(settings.bundle_dir)
    engine = RedisOnlineFeatureEngine(
        fakeredis.FakeRedis(decode_responses=True),
        config=bundle.feature_config,
        history=bundle.history,
    )
    service = build_scoring_service(settings, engine=engine)
    assert service.model_version == "fraudlens-student:1"
    assert service.ready()
    app = build_app(settings)
    assert app.title == "FraudLens"
