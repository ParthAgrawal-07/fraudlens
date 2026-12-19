"""FL-24: the ``FRAUDLENS_OPTIMIZATIONS`` flag and the v1 vs v2 harness helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from fraudlens import config
from fraudlens.bootstrap import build_student_model
from fraudlens.config import Settings
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import ServiceFactory

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def known(monkeypatch: pytest.MonkeyPatch) -> frozenset[str]:
    names = frozenset({"alpha", "beta"})
    monkeypatch.setattr(config, "OPTIMIZATIONS", names)
    monkeypatch.setattr(config, "RECOMMENDED_V2", frozenset({"alpha"}))
    return names


def test_no_optimizations_by_default_is_v1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRAUDLENS_OPTIMIZATIONS", raising=False)
    assert Settings().optimizations == frozenset()


@pytest.mark.usefixtures("known")
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", set()), ("alpha", {"alpha"}), (" Alpha , beta,", {"alpha", "beta"})],
)
def test_optimizations_parse_from_a_comma_separated_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str, expected: set[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRAUDLENS_OPTIMIZATIONS", raw)
    settings = Settings()
    assert settings.optimizations == expected
    assert settings.uses("alpha") is ("alpha" in expected)


@pytest.mark.usefixtures("known")
def test_unknown_optimization_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FRAUDLENS_OPTIMIZATIONS", "alpha,turbo")
    with pytest.raises(ValueError, match="turbo"):
        Settings()


def test_service_reports_no_optimizations_by_default(make_service: ServiceFactory) -> None:
    assert make_service().optimizations == frozenset()


def test_v1_model_is_the_bundle_graph(bundle: ServingBundle) -> None:
    model = build_student_model(Settings(bundle_dir=bundle.directory), bundle)
    assert set(model.input_names) >= {"numeric", "categorical", "time_gap", "pad_mask"}


def test_modes_resolve_all_and_reject_unknown_names(known: frozenset[str]) -> None:
    bench = _load_script("bench_compare")
    assert bench.resolve_modes(["v1", "v2"], "all") == {"v1": frozenset(), "v2": known}
    assert bench.resolve_modes(["v2"], "recommended") == {"v2": config.RECOMMENDED_V2}
    assert bench.resolve_modes(["v2"], "beta") == {"v2": {"beta"}}
    with pytest.raises(ValueError, match="turbo"):
        bench.resolve_modes(["v2"], "turbo")
    with pytest.raises(ValueError, match="v3"):
        bench.resolve_modes(["v3"], "all")


def test_max_rps_keeps_only_clean_steps_within_budget() -> None:
    bench = _load_script("bench_compare")
    load = _load_script("load_test")

    def step(target: int, rps: float, p99: float, failures: int = 0) -> object:
        return load.Step(target, 100, failures, rps, 1.0, 1.0, p99, {})

    steps = [
        step(25, 25.0, 10),
        step(50, 49.0, 40),
        step(100, 99.0, 45, failures=1),  # errors
        step(200, 120.0, 30),  # far below its target
        step(300, 290.0, 80),  # over budget
    ]
    assert bench.max_rps(steps, 50.0) == 49.0
    assert bench.max_rps(steps[-1:], 50.0) is None


def test_hotspots_count_leaf_frames_and_skip_idle_threads() -> None:
    profile = _load_script("profile_api")
    collapsed = "\n".join(
        [
            "main (app.py:1);score (scoring.py:10);run (onnx_model.py:60) 30",
            "main (app.py:1);snapshot (redis_features.py:350);execute (client.py:9) 50",
            "main (app.py:1);score (scoring.py:10);run (onnx_model.py:60) 10",
            "worker (pool.py:1);wait (threading.py:300) 500",
            "main (app.py:1);encode (serving.py:40) 20",
        ]
    )
    top = profile.hotspots(collapsed)
    assert [name for name, _, _ in top] == [
        "execute (client.py:9)",
        "run (onnx_model.py:60)",
        "encode (serving.py:40)",
    ]
    assert top[0][1] == 50
    assert top[0][2] == pytest.approx(50 / 110)
