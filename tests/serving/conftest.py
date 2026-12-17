"""Shared pieces for the serving tests: the fixture bundle and a service on fakeredis."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import fakeredis
import pytest

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.adapters.redis_features import RedisOnlineFeatureEngine
from fraudlens.core.scoring import ScoringService
from fraudlens.core.serving import ServingBundle


class FixedClock:
    def __init__(self, now: datetime | None = None) -> None:
        self.value = now or datetime(2026, 12, 16, 9, 30, tzinfo=UTC)

    def now(self) -> datetime:
        return self.value


@pytest.fixture(scope="session")
def bundle(served_root: Path) -> ServingBundle:
    return ServingBundle.load(served_root / "bundle")


@pytest.fixture(scope="session")
def onnx_model(bundle: ServingBundle) -> OnnxModel:
    return OnnxModel(bundle.onnx_path)


def engine_for(bundle: ServingBundle, client: fakeredis.FakeRedis) -> RedisOnlineFeatureEngine:
    return RedisOnlineFeatureEngine(client, config=bundle.feature_config, history=bundle.history)


ServiceFactory = Callable[[], ScoringService]


@pytest.fixture
def make_service(bundle: ServingBundle, onnx_model: OnnxModel) -> ServiceFactory:
    """A factory for a scoring service on a fresh fakeredis and a fixed clock."""

    def make() -> ScoringService:
        engine = engine_for(bundle, fakeredis.FakeRedis(decode_responses=True))
        return ScoringService(bundle, onnx_model, engine, FixedClock())

    return make
