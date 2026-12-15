"""Behavioural tests for the fraud model (FL-10).

Invariance: changing what the model must not read (the transaction id, a column that is
not a feature) leaves the score unchanged. Directional: an amount ten times the card's
usual spend, or a burst of 20 transactions in the last hour, raises the score.

Each check runs twice: in CI on a model trained on the behaviour fixture (see
``conftest.py``), and as a slow test on the registered ``fraudlens-lgbm`` with the real
data, where directional checks must hold for most sampled cards rather than all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from fraudlens.adapters.lightgbm_model import LightgbmModel
from tests.model.behaviour import Row, burst, score_probe, with_changes

BURST = 20
AMOUNT_FACTOR = 10.0
#: Share of sampled real cards for which a directional check must hold.
REAL_DIRECTIONAL_SHARE = 0.7
NON_FEATURE_FIELDS = ("v258", "device_info", "id_31")


@dataclass(frozen=True)
class Case:
    history: pl.DataFrame
    probe: Row
    next_id: int


def cases_from(frame: pl.DataFrame, users: Sequence[str], gap: timedelta) -> list[Case]:
    """One probe per card, ``gap`` after its last transaction at its median amount."""
    out = []
    next_id = int(frame["transaction_id"].max()) + 1_000  # type: ignore[arg-type]
    for user in users:
        history = frame.filter(pl.col("user_key") == user).sort("event_time")
        last = history.row(history.height - 1, named=True)
        probe = with_changes(
            last,
            transaction_id=next_id,
            event_time=last["event_time"] + gap,
            amount=float(history["amount"].median()),  # type: ignore[arg-type]
            is_fraud=0,
        )
        out.append(Case(history, probe, next_id + 1))
        next_id += 10_000
    return out


def _changed(value: Any) -> Any:
    if isinstance(value, str) or value is None:
        return "changed-value"
    return float(value) + 7.0


def check_invariance(model: LightgbmModel, case: Case, fields: Sequence[str]) -> None:
    base = score_probe(model, case.history, case.probe)
    other_id = with_changes(case.probe, transaction_id=case.next_id + 5_000)
    assert score_probe(model, case.history, other_id) == pytest.approx(base, abs=1e-12)
    for field in fields:
        assert field not in model.feature_names
        changed = with_changes(case.probe, **{field: _changed(case.probe[field])})
        assert score_probe(model, case.history, changed) == pytest.approx(base, abs=1e-12)


def amount_rise(model: LightgbmModel, case: Case) -> tuple[float, float]:
    usual = float(case.history["amount"].mean())  # type: ignore[arg-type]
    normal = score_probe(model, case.history, with_changes(case.probe, amount=usual))
    large = score_probe(model, case.history, with_changes(case.probe, amount=usual * AMOUNT_FACTOR))
    return normal, large


def burst_rise(model: LightgbmModel, case: Case) -> tuple[float, float]:
    quiet = score_probe(model, case.history, case.probe)
    busy = score_probe(
        model, case.history, case.probe, extra=burst(case.probe, BURST, case.next_id)
    )
    return quiet, busy


# ------------------------------------------------------------ CI: behaviour fixture model


@pytest.fixture(scope="module")
def fixture_cases(behaviour_data: pl.DataFrame) -> list[Case]:
    quiet_users = (
        behaviour_data.group_by("user_key")
        .agg(pl.col("is_fraud").sum().alias("frauds"))
        .filter(pl.col("frauds") == 0)
        .sort("user_key")["user_key"]
        .head(8)
        .to_list()
    )
    return cases_from(behaviour_data, quiet_users, gap=timedelta(days=1))


def test_transaction_id_and_non_feature_fields_do_not_move_the_score(
    behaviour_model: LightgbmModel, fixture_cases: list[Case]
) -> None:
    for case in fixture_cases:
        check_invariance(behaviour_model, case, ["v258"])


def test_ten_times_the_usual_amount_raises_the_score(
    behaviour_model: LightgbmModel, fixture_cases: list[Case]
) -> None:
    for case in fixture_cases:
        normal, large = amount_rise(behaviour_model, case)
        assert large > normal, case.probe["user_key"]


def test_twenty_transactions_in_the_last_hour_raise_the_score(
    behaviour_model: LightgbmModel, fixture_cases: list[Case]
) -> None:
    for case in fixture_cases:
        quiet, busy = burst_rise(behaviour_model, case)
        assert busy > quiet, case.probe["user_key"]


def test_burst_rows_are_inside_the_hour_and_before_the_probe(fixture_cases: list[Case]) -> None:
    probe = fixture_cases[0].probe
    rows = burst(probe, BURST, 1)
    times = [r["event_time"] for r in rows]
    assert len(rows) == BURST
    assert all(probe["event_time"] - timedelta(hours=1) <= t < probe["event_time"] for t in times)
    assert len({r["transaction_id"] for r in rows}) == BURST


# ---------------------------------------------------- slow: registered model, real data


@pytest.fixture(scope="module")
def registered() -> tuple[LightgbmModel, pl.DataFrame, pl.DataFrame]:
    from fraudlens.adapters.mlflow_registry import MlflowModelRegistry  # noqa: PLC0415
    from fraudlens.config import Settings  # noqa: PLC0415
    from fraudlens.core.layout import DataLayout  # noqa: PLC0415
    from fraudlens.training.lgbm import REGISTERED_MODEL  # noqa: PLC0415

    settings = Settings()
    layout = DataLayout(settings.data_dir)
    if not layout.silver_transactions.exists() or not layout.gold_split("val").exists():
        pytest.skip("real data not prepared: run make data splits features train-lgbm")
    try:
        model = MlflowModelRegistry(settings.mlflow_tracking_uri).load(REGISTERED_MODEL, "latest")
    except Exception as exc:
        pytest.skip(f"no registered {REGISTERED_MODEL}: {exc}")
    silver = pl.read_parquet(layout.silver_transactions)
    val = pl.read_parquet(layout.gold_split("val"))
    return model, silver, val


@pytest.fixture(scope="module")
def real_cases(registered: tuple[LightgbmModel, pl.DataFrame, pl.DataFrame]) -> list[Case]:
    _, silver, val = registered
    legit_users = val.filter(pl.col("is_fraud") == 0)["user_key"].drop_nulls().unique().sort()
    counts = (
        silver.filter(pl.col("user_key").is_in(legit_users.implode())).group_by("user_key").len()
    )
    users = counts.filter(pl.col("len") >= 5)["user_key"].sort().sample(30, seed=42).to_list()
    history = silver.filter(pl.col("user_key").is_in(users))
    return cases_from(history, users, gap=timedelta(days=1))


@pytest.mark.slow
def test_registered_model_invariances(
    registered: tuple[LightgbmModel, pl.DataFrame, pl.DataFrame], real_cases: list[Case]
) -> None:
    model = registered[0]
    fields = [f for f in NON_FEATURE_FIELDS if f in real_cases[0].history.columns]
    for case in real_cases:
        check_invariance(model, case, fields)


@pytest.mark.slow
def test_registered_model_rises_with_a_ten_times_amount(
    registered: tuple[LightgbmModel, pl.DataFrame, pl.DataFrame], real_cases: list[Case]
) -> None:
    pairs = np.array([amount_rise(registered[0], c) for c in real_cases])
    assert (pairs[:, 1] > pairs[:, 0]).mean() >= REAL_DIRECTIONAL_SHARE
    assert pairs[:, 1].mean() > pairs[:, 0].mean()


@pytest.mark.slow
def test_registered_model_rises_with_a_burst(
    registered: tuple[LightgbmModel, pl.DataFrame, pl.DataFrame], real_cases: list[Case]
) -> None:
    pairs = np.array([burst_rise(registered[0], c) for c in real_cases])
    assert (pairs[:, 1] > pairs[:, 0]).mean() >= REAL_DIRECTIONAL_SHARE
    assert pairs[:, 1].mean() > pairs[:, 0].mean()
