"""Direct (occlusion) explanations on the served student (FL-76)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fraudlens.config import Settings
from fraudlens.core.occlusion import occlusion_contributions
from fraudlens.core.scoring import InvalidPredictionError, ScoringService
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import FixedClock, ServiceFactory, engine_for
from tests.serving.test_api import BODY


def _event(**extra: Any) -> dict[str, Any]:
    event = {**BODY, **extra}
    event["event_time"] = FixedClock().now()
    return event


class _Linear:
    """A model whose log-odds is a known weighted sum of the current slot."""

    input_names = ("numeric", "categorical", "time_gap", "pad_mask")

    def __init__(self, weights: np.ndarray[Any, Any], cat_weight: float) -> None:
        self.weights = weights
        self.cat_weight = cat_weight

    def predict_tensors(self, inputs: dict[str, np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        current = inputs["numeric"][:, -1, :]
        cat = (inputs["categorical"][:, -1, 0] == 5).astype(float) * self.cat_weight
        z = current @ self.weights + cat
        return 1 / (1 + np.exp(-z))


def test_occlusion_recovers_a_linear_models_terms() -> None:
    columns = 3
    weights = np.array([2.0, -1.0, 0.5, 0.0, 0.0, 1.5])  # values then missing flags
    model = _Linear(weights, cat_weight=0.7)
    numeric = np.zeros((1, 4, 2 * columns), dtype=np.float32)
    numeric[0, -1] = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]  # third column missing
    inputs = {
        "numeric": numeric,
        "categorical": np.array([[[1], [1], [1], [5]]], dtype=np.int64),
        "time_gap": np.zeros((1, 4), dtype=np.float32),
        "pad_mask": np.ones((1, 4), dtype=bool),
    }
    got = occlusion_contributions(model, inputs, numeric_columns=columns, categorical_missing=[2])
    assert got == pytest.approx([2.0, -1.0, 1.5, 0.7], abs=1e-6)
    with pytest.raises(ValueError, match="one missing id"):
        occlusion_contributions(model, inputs, numeric_columns=columns, categorical_missing=[])
    with pytest.raises(ValueError, match="missing flags"):
        occlusion_contributions(model, inputs, numeric_columns=2, categorical_missing=[2])


def test_direct_reasons_come_from_the_served_model(
    bundle: ServingBundle, make_service: ServiceFactory
) -> None:
    surrogate = make_service()
    direct = make_service()
    direct.explanations = "direct"
    one = surrogate.score(_event())
    two = direct.score(_event())
    assert two.fraud_probability == pytest.approx(one.fraud_probability)
    assert two.explanation_model == f"{bundle.label} (occlusion)"
    assert len(two.reasons) <= 3
    assert all(r.contribution > 0 for r in two.reasons)
    assert two.timings_ms["explain"] < 1000


def test_direct_explanations_report_unusable_scores(
    bundle: ServingBundle, make_service: ServiceFactory
) -> None:
    service = make_service()
    service.explanations = "direct"

    class Wrong:
        input_names = service.model.input_names

        def __init__(self, inner: Any) -> None:
            self.inner = inner
            self.calls = 0

        def predict_tensors(self, inputs: Any) -> Any:
            self.calls += 1
            scores = self.inner.predict_tensors(inputs)
            return scores if self.calls == 1 else scores[:1]  # the occluded batch is short

    service.model = Wrong(service.model)  # type: ignore[assignment]
    with pytest.raises(InvalidPredictionError, match="unusable"):
        service.score(_event())


def test_unknown_explanation_mode_and_microbatch_are_refused(
    bundle: ServingBundle, served_root: Any
) -> None:
    import fakeredis  # noqa: PLC0415

    from fraudlens.adapters.onnx_model import OnnxModel  # noqa: PLC0415
    from fraudlens.bootstrap import build_scoring_service  # noqa: PLC0415

    engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
    with pytest.raises(ValueError, match="explanations must be"):
        ScoringService(
            bundle, OnnxModel(bundle.onnx_path), engine, FixedClock(), explanations="shap"
        )
    settings = Settings(
        bundle_dir=served_root / "bundle", explanations="direct", optimizations="microbatch"
    )
    with pytest.raises(ValueError, match="turn off microbatch"):
        build_scoring_service(settings, engine=engine)
