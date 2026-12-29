"""Shadow mode and the A/B test in the scoring service and the API (FL-21)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import fakeredis
import httpx
import numpy as np
import pytest

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.bootstrap import build_candidate
from fraudlens.config import Settings
from fraudlens.core.abtest import CONTROL, TREATMENT, assign_arm
from fraudlens.core.flags import CANDIDATE, FeatureFlags, FlagChange, catalogue
from fraudlens.core.ports import TensorInputs
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle
from tests.serving.conftest import FixedClock, engine_for

T0 = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)


class Constant:
    """A candidate that always answers ``value``."""

    def __init__(self, value: float, inputs: Sequence[str]) -> None:
        self.value = value
        self.input_names = list(inputs)
        self.seen: list[TensorInputs] = []

    def predict_tensors(self, inputs: TensorInputs) -> np.ndarray:
        self.seen.append(inputs)
        return np.full(len(next(iter(inputs.values()))), self.value)


def txn(transaction_id: int, user: str, minutes: float = 0) -> dict[str, Any]:
    return {
        "transaction_id": transaction_id,
        "amount": 25.0,
        "event_time": T0 + timedelta(minutes=minutes),
        "user_key": user,
        "device_key": "device-1",
        "card4": "visa",
    }


def service(
    bundle: ServingBundle,
    model: OnnxModel,
    candidate: Constant | None,
    share: float = 0.0,
    log: RedisScoreLog | None = None,
) -> ScoringService:
    engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
    return ScoringService(
        bundle,
        model,
        engine,
        FixedClock(),
        score_log=log,
        candidate=candidate,
        candidate_version="fraudlens-student:2",
        treatment_share=share,
    )


def test_without_a_candidate_nothing_changes(bundle: ServingBundle, onnx_model: OnnxModel) -> None:
    result = service(bundle, onnx_model, None).score(txn(1, "u1"))
    assert result.arm == CONTROL
    assert result.shadow_probability is None
    with pytest.raises(ValueError, match="candidate"):
        service(bundle, onnx_model, None, share=0.5)


def test_shadow_mode_scores_both_and_serves_the_champion(
    bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    candidate = Constant(0.987, onnx_model.input_names)
    log = RedisScoreLog(fakeredis.FakeRedis(decode_responses=True))
    plain = service(bundle, onnx_model, None).score(txn(1, "u1"))
    result = service(bundle, onnx_model, candidate, log=log).score(txn(1, "u1"))
    assert result.arm == CONTROL
    assert result.fraud_probability == pytest.approx(plain.fraud_probability)
    assert result.model_version == plain.model_version
    assert result.shadow_probability == pytest.approx(0.987)
    assert len(candidate.seen) == 1
    assert set(candidate.seen[0]) == set(onnx_model.input_names)
    entry = log.recent(1)[0]
    assert entry["arm"] == CONTROL
    assert entry["shadow_probability"] == pytest.approx(0.987)


def test_treatment_cards_are_served_by_the_candidate(
    bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    users = [f"user-{i}" for i in range(40)]
    scorer = service(bundle, onnx_model, Constant(0.987, onnx_model.input_names), share=0.5)
    results = [scorer.score(txn(i + 1, user, minutes=i)) for i, user in enumerate(users)]
    arms = {r.arm for r in results}
    assert arms == {CONTROL, TREATMENT}
    for user, result in zip(users, results, strict=True):
        assert result.arm == assign_arm(user, 0.5)
        if result.arm == TREATMENT:
            assert result.fraud_probability == pytest.approx(0.987)
            assert result.model_version == "fraudlens-student:2"
            assert result.decision == bundle.bands.decide(0.987)
            assert result.shadow_probability != pytest.approx(0.987)
        else:
            assert result.shadow_probability == pytest.approx(0.987)


def test_the_flag_decides_the_share(bundle: ServingBundle, onnx_model: OnnxModel) -> None:
    scorer = service(bundle, onnx_model, Constant(0.987, onnx_model.input_names))
    scorer.flags = FeatureFlags(catalogue(candidate_share=0))
    assert scorer.score(txn(1, "u1")).arm == CONTROL
    scorer.flags.set(CANDIDATE, FlagChange(100, "ops", "2026-12-27T10:00:00+00:00"))
    assert scorer.score(txn(2, "u1", minutes=1)).arm == TREATMENT


def test_a_card_stays_in_its_arm(bundle: ServingBundle, onnx_model: OnnxModel) -> None:
    scorer = service(bundle, onnx_model, Constant(0.5, onnx_model.input_names), share=0.5)
    arms = {scorer.score(txn(i + 1, "user-7", minutes=i)).arm for i in range(5)}
    assert len(arms) == 1


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_api_returns_the_arm_and_counts_it(
    bundle: ServingBundle, onnx_model: OnnxModel
) -> None:
    candidate = Constant(0.987, onnx_model.input_names)
    app = create_app(lambda: service(bundle, onnx_model, candidate, share=1.0))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = {"transaction_id": 1, "amount": 10.0, "user_key": "u1", "device_key": "d1"}
            answer = (await client.post("/v1/score", json=body)).json()
            metrics = (await client.get("/metrics")).text
    assert answer["arm"] == TREATMENT
    assert answer["fraud_probability"] == pytest.approx(0.987)
    assert answer["model_version"] == "fraudlens-student:2"
    assert answer["shadow_probability"] is not None
    assert 'fraudlens_arm_decisions_total{arm="treatment"' in metrics
    assert "fraudlens_shadow_score_count 1.0" in metrics


def test_bootstrap_loads_a_matching_candidate(bundle: ServingBundle, tmp_path: Path) -> None:
    folder = tmp_path / "candidate"
    folder.mkdir()
    shutil.copy(bundle.onnx_path, folder / "student.onnx")
    card = json.loads((bundle.directory / "student.json").read_text(encoding="utf-8"))
    (folder / "student.json").write_text(json.dumps({**card, "model_version": "7"}))
    settings = Settings(candidate_dir=folder, ab_treatment_share=0.1)
    model, label = build_candidate(settings, bundle)
    assert model is not None
    assert label == f"{bundle.model_name}:7"

    (folder / "student.json").write_text(json.dumps({**card, "history": card["history"] + 1}))
    with pytest.raises(ValueError, match="other inputs"):
        build_candidate(settings, bundle)


def test_bootstrap_without_a_candidate(bundle: ServingBundle) -> None:
    assert build_candidate(Settings(), bundle) == (None, "")
    with pytest.raises(ValueError, match="CANDIDATE_DIR"):
        build_candidate(Settings(ab_treatment_share=0.5), bundle)
