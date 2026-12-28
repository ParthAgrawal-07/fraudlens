"""FL-22: startup warm-up, demo seeding, the landing page and the probe script."""

from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from fraudlens import bootstrap
from fraudlens.api.app import create_app
from fraudlens.api.assets import ASSETS
from fraudlens.api.landing import landing_page
from fraudlens.config import Settings
from fraudlens.core.demo import DEMO_CUSTOMERS, DEMO_ID_BASE, demo_transactions
from fraudlens.core.features import FeatureStoreUnavailableError
from fraudlens.core.scoring import ScoringService
from tests.serving.conftest import FixedClock, ServiceFactory

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_demo_transactions_are_ordered_in_the_past_with_reserved_ids() -> None:
    now = FixedClock().now()
    rows = demo_transactions(now)
    assert len(rows) == sum(len(c.past) for c in DEMO_CUSTOMERS)
    assert len({r["transaction_id"] for r in rows}) == len(rows)
    assert all(r["transaction_id"] >= DEMO_ID_BASE for r in rows)
    assert all(r["event_time"] < now for r in rows)
    for customer in DEMO_CUSTOMERS:
        times = [r["event_time"] for r in rows if r["user_key"] == customer.user_key]
        assert times == sorted(times)


def test_seed_adds_history_once_and_skips_what_is_known(make_service: ServiceFactory) -> None:
    service = make_service()
    rows = demo_transactions(service.clock.now())
    assert service.seed(rows) == len(rows)
    assert service.seed(rows) == 0  # seeding again is harmless
    burst = next(c for c in DEMO_CUSTOMERS if c.user_key == "demo-burst")
    history = service.engine.history(
        {"user_key": burst.user_key, "event_time": service.clock.now()}
    )
    assert len(history) == min(len(burst.past), service.bundle.history)


def test_seed_skips_events_older_than_the_users_last(make_service: ServiceFactory) -> None:
    service = make_service()
    now = service.clock.now()
    service.score({"transaction_id": 1, "amount": 10.0, "user_key": "demo-regular"})
    rows = [r for r in demo_transactions(now) if r["user_key"] == "demo-regular"]
    assert service.seed(rows) == 0  # all older than the scored transaction


def test_seeded_customer_scores_with_its_history(make_service: ServiceFactory) -> None:
    fresh, seeded = make_service(), make_service()
    seeded.seed(demo_transactions(seeded.clock.now()))
    txn = {"transaction_id": 7, "amount": 12.0, "user_key": "demo-burst"}
    assert seeded.score(txn).fraud_probability != fresh.score(dict(txn)).fraud_probability


def test_warm_up_runs_the_models_and_writes_nothing(make_service: ServiceFactory) -> None:
    service = make_service()
    service.warm_up()
    assert not service.engine.is_observed(0)
    client = service.engine.client  # type: ignore[attr-defined]
    assert client.dbsize() == 0


def test_landing_page_lists_demo_customers_and_escapes() -> None:
    page = landing_page("fraudlens-student:<3>")
    assert "fraudlens-student:&lt;3&gt;" in page
    for customer in DEMO_CUSTOMERS:
        assert f'value="{customer.user_key}"' in page
    assert "loading" in landing_page(None)


def test_root_serves_the_landing_page(make_service: ServiceFactory) -> None:
    with TestClient(create_app(make_service)) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "<h1>FraudLens</h1>" in response.text
        assert "/" not in client.get("/openapi.json").json()["paths"]


def test_start_scoring_service_seeds_when_asked(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[ScoringService] = []

    def build(_settings: Settings) -> ScoringService:
        built.append(make_service())
        return built[-1]

    monkeypatch.setattr(bootstrap, "build_scoring_service", build)
    bootstrap.start_scoring_service(Settings(seed_demo=False))
    assert not built[-1].engine.is_observed(DEMO_ID_BASE)
    bootstrap.start_scoring_service(Settings(seed_demo=True))
    assert built[-1].engine.is_observed(DEMO_ID_BASE)


def test_start_scoring_service_survives_redis_down(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    service = make_service()

    def unavailable(_rows: object) -> int:
        raise FeatureStoreUnavailableError("down")

    monkeypatch.setattr(service, "seed", unavailable)
    monkeypatch.setattr(bootstrap, "build_scoring_service", lambda _s: service)
    with caplog.at_level(logging.WARNING, logger="fraudlens.bootstrap"):
        assert bootstrap.start_scoring_service(Settings(seed_demo=True)) is service
    assert "not seeded" in caplog.text


def test_probe_measures_ready_and_latency(make_service: ServiceFactory, tmp_path: Path) -> None:
    probe = _load_script("probe")
    with TestClient(create_app(make_service), base_url="http://test") as client:
        result = probe.probe(client, "http://test", requests=12, timeout_s=5)
    assert result.errors == 0
    assert len(result.latencies_ms) == 12
    assert result.ready_attempts == 1
    assert result.model_version
    report = probe.render(result, FixedClock().now() + timedelta(0))
    assert "p99 latency" in report
    assert "12 of 12" in report


def test_probe_reports_a_failed_ready(make_service: ServiceFactory) -> None:
    probe = _load_script("probe")

    def down() -> ScoringService:
        service = make_service()
        service.engine.ping = lambda: False  # type: ignore[method-assign]
        return service

    with (
        TestClient(create_app(down), base_url="http://test") as client,
        pytest.raises(TimeoutError),
    ):
        probe.wait_ready(client, timeout_s=0.3, pause_s=0.05)


def test_demo_history_carries_model_inputs() -> None:
    for row in demo_transactions(FixedClock().now()):
        assert row["product_cd"] == row["product_key"]
        assert row["p_email_domain"] == row["merchant_key"]


def test_landing_links_its_files_and_escapes_the_model_name() -> None:
    page = landing_page("</code><script>test()</script>")
    assert "<script>test()" not in page
    assert "__ASSETS__" not in page
    script = ASSETS["landing.js"]
    assert f'<script defer src="{script.path}"></script>' in page
    assert ASSETS["landing.css"].path in page
    source = script.body.decode()
    assert 'fetch("/v1/score"' in source
    assert "product_cd:" in source
    assert "device_type:" in source
