"""FL-15: out-of-time stacking, calibration, the cost-based threshold and the one test run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.isotonic import IsotonicRegression

from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.config import Settings
from fraudlens.core.ensemble import (
    Decision,
    DecisionBands,
    EnsembleSpec,
    IsotonicCalibrator,
    MetaModel,
    PlattCalibrator,
    choose_calibrator,
    cost_threshold,
    decision_bands,
    fit_isotonic,
    fit_platt,
    logit,
    sigmoid,
    time_halves,
)
from fraudlens.core.evaluation import CostMatrix, brier_score, expected_savings
from fraudlens.training import ensemble
from tests.conftest import workspace_settings

# --- time halves: the stacking data flow -----------------------------------------------------


def test_time_halves_never_overlap_and_keep_ties_together() -> None:
    times = np.array([5, 1, 3, 3, 3, 9, 7, 2, 3, 8])
    halves = time_halves(times)
    assert times[halves.first].max() < times[halves.second].min()
    assert (halves.first ^ halves.second).all()
    assert set(times[halves.second]) >= {3}  # every row at the cut instant is in the 2nd half
    assert not (halves.first & (times == halves.cut)).any()


def test_time_halves_refuses_what_cannot_be_split() -> None:
    with pytest.raises(ValueError, match="two rows"):
        time_halves([1])
    with pytest.raises(ValueError, match="same instant"):
        time_halves([4, 4, 4, 4])


def test_meta_model_reads_logits_and_fills_missing_signals_with_the_mean() -> None:
    meta = MetaModel(
        inputs=("a", "s"),
        logit_inputs=("a",),
        mean=(0.0, 10.0),
        std=(1.0, 2.0),
        coef=(1.0, 0.5),
        intercept=-1.0,
    )
    z = meta.decision({"a": np.array([0.5, 0.5]), "s": np.array([14.0, np.nan])})
    assert z == pytest.approx([-1.0 + 0.0 + 0.5 * 2.0, -1.0])
    with pytest.raises(KeyError, match="missing"):
        meta.decision({"a": np.array([0.5])})


# --- calibration -------------------------------------------------------------------------------


@pytest.fixture
def scored() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    z = rng.normal(0, 2, 3000)
    y = (rng.random(3000) < sigmoid(1.7 * z - 3.0)).astype(np.int64)
    return z, y


def test_platt_recovers_the_slope_and_intercept(scored: tuple[np.ndarray, np.ndarray]) -> None:
    z, y = scored
    platt = fit_platt(z, y)
    assert platt.a == pytest.approx(1.7, abs=0.2)
    assert platt.b == pytest.approx(-3.0, abs=0.3)


def test_isotonic_matches_scikit_learn(scored: tuple[np.ndarray, np.ndarray]) -> None:
    z, y = scored
    z = np.round(z, 1)  # many ties, the hard case for pooling
    ours = fit_isotonic(z, y)
    reference = IsotonicRegression(out_of_bounds="clip").fit(z, y)
    grid = np.linspace(-8, 8, 400)
    assert ours(grid) == pytest.approx(reference.predict(grid), abs=1e-9)
    assert np.all(np.diff(ours(grid)) >= 0)


def test_isotonic_knots_must_be_monotone() -> None:
    with pytest.raises(ValueError, match="increasing"):
        IsotonicCalibrator(x=(0.0, 0.0), y=(0.1, 0.2))
    with pytest.raises(ValueError, match="non-decreasing"):
        IsotonicCalibrator(x=(0.0, 1.0), y=(0.3, 0.2))


def test_choose_calibrator_keeps_the_lower_cross_validated_brier() -> None:
    rng = np.random.default_rng(5)
    z = rng.normal(0, 2, 4000)
    # a non-sigmoid link: a step that Platt cannot follow and isotonic can
    p = np.where(z > 1.0, 0.6, 0.02)
    y = (rng.random(z.size) < p).astype(np.int64)
    choice = choose_calibrator(z, y, np.arange(z.size), folds=4)
    assert choice.calibrator.method == "isotonic"
    assert choice.cv_brier["isotonic"] < choice.cv_brier["platt"]
    assert choice.folds == 4
    # and on a true sigmoid link Platt is at least as good
    y2 = (rng.random(z.size) < sigmoid(z - 2)).astype(np.int64)
    assert choose_calibrator(z, y2, np.arange(z.size)).calibrator.method == "platt"


def test_calibration_lowers_the_brier_score_of_a_miscalibrated_logit(
    scored: tuple[np.ndarray, np.ndarray],
) -> None:
    z, y = scored
    raw = sigmoid(z)  # the uncalibrated reading of the logit
    calibrated = choose_calibrator(z, y, np.arange(z.size)).calibrator(z)
    assert brier_score(y, calibrated) < brier_score(y, raw)


# --- the threshold -------------------------------------------------------------------------------


def test_cost_threshold_on_a_toy_example() -> None:
    # scores high to low: fraud 100, legit, fraud 30, legit, legit
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    amounts = np.array([100.0, 50.0, 30.0, 20.0, 10.0])
    choice = cost_threshold(y, p, amounts, CostMatrix(false_alarm_cost=5.0))
    # candidates: none 0, >=0.9: 100, >=0.8: 95, >=0.7: 125, >=0.2: 120, >=0.1: 115
    assert choice.threshold == 0.7
    assert choice.expected_savings == 125.0
    assert (choice.recall, choice.flagged) == (1.0, 3)
    assert choice.fpr == pytest.approx(1 / 3)
    assert choice.expected_savings == expected_savings(
        y, p, amounts, choice.threshold, CostMatrix(false_alarm_cost=5.0)
    )


def test_cost_threshold_flags_nothing_when_alarms_cost_more_than_fraud() -> None:
    y = np.array([1, 0, 0])
    p = np.array([0.5, 0.9, 0.4])
    choice = cost_threshold(y, p, np.array([1.0, 1.0, 1.0]), CostMatrix(false_alarm_cost=50.0))
    assert choice.flagged == 0
    assert choice.expected_savings == 0.0
    assert choice.threshold > 0.9


def test_cost_threshold_never_splits_tied_scores() -> None:
    y = np.array([1, 0, 0])
    p = np.array([0.5, 0.5, 0.1])
    choice = cost_threshold(y, p, np.array([100.0, 1.0, 1.0]), CostMatrix(false_alarm_cost=1.0))
    assert choice.threshold == 0.5
    assert choice.flagged == 2


def test_cost_threshold_respects_the_fpr_cap() -> None:
    # Same rows as the toy example: uncapped, >=0.7 wins (savings 125, FPR 1/3).
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    amounts = np.array([100.0, 50.0, 30.0, 20.0, 10.0])
    costs = CostMatrix(false_alarm_cost=5.0)
    # A 30% cap rules out every threshold that blocks a legitimate row: only >=0.9 is left.
    capped = cost_threshold(y, p, amounts, costs, max_fpr=0.3)
    assert capped.threshold == 0.9
    assert capped.expected_savings == 100.0
    assert capped.fpr == 0.0
    # A cap that the savings-optimal threshold already meets changes nothing.
    loose = cost_threshold(y, p, amounts, costs, max_fpr=0.5)
    assert loose == cost_threshold(y, p, amounts, costs)


def test_cost_threshold_cap_never_exceeded_on_random_scores() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2_000) < 0.05).astype(np.int64)
    p = np.clip(rng.normal(0.3 + 0.3 * y, 0.15), 0, 1)
    amounts = rng.lognormal(4.0, 1.0, size=y.size)
    for cap in (0.01, 0.03, 0.05):
        choice = cost_threshold(y, p, amounts, CostMatrix(false_alarm_cost=5.0), max_fpr=cap)
        assert choice.fpr <= cap


def test_cost_threshold_rejects_a_bad_cap() -> None:
    y, p, a = np.array([1, 0]), np.array([0.9, 0.1]), np.array([1.0, 1.0])
    for cap in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="max_fpr"):
            cost_threshold(y, p, a, CostMatrix(), max_fpr=cap)


def test_default_block_cap_is_three_percent() -> None:
    assert Settings().max_block_fpr == 0.03


def test_decision_bands() -> None:
    bands = decision_bands(block_at=0.6, capacity_threshold=0.3)
    assert [bands.decide(p) for p in (0.1, 0.3, 0.59, 0.6, 0.99)] == [
        Decision.APPROVE,
        Decision.REVIEW,
        Decision.REVIEW,
        Decision.BLOCK,
        Decision.BLOCK,
    ]
    assert decision_bands(block_at=0.2, capacity_threshold=0.5).review_at == 0.2
    with pytest.raises(ValueError, match="review_at"):
        DecisionBands(review_at=0.7, block_at=0.5)


def test_spec_round_trips_through_json() -> None:
    meta = MetaModel(("a", "b"), ("a",), (0.0, 1.0), (1.0, 2.0), (0.5, -0.2), 0.1)
    for calibrator in (
        PlattCalibrator(a=1.2, b=-0.3),
        IsotonicCalibrator(x=(-1.0, 0.0, 2.0), y=(0.01, 0.1, 0.8)),
    ):
        spec = EnsembleSpec(
            meta=meta,
            calibrator=calibrator,
            bands=DecisionBands(0.1, 0.4),
            base_models={"a": "x v1"},
            costs=CostMatrix(false_alarm_cost=3.0),
            data_version="abc",
        )
        again = EnsembleSpec.from_json(spec.to_json())
        assert again == spec
        columns = {"a": np.array([0.2, 0.7]), "b": np.array([1.0, np.nan])}
        assert again.probability(columns) == pytest.approx(spec.probability(columns))


def test_logit_is_finite_at_zero_and_one() -> None:
    assert np.isfinite(logit([0.0, 1.0])).all()


# --- end to end on the fixture ---------------------------------------------------


def test_ensemble_run_fits_on_validation_and_reports_test_once(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy)
    outcome = ensemble.run(settings, ensemble.EnsembleConfig(folds=3, device="cpu"))

    spec = outcome.spec
    # ADR-0014: the two base scores only, unless signals are asked for
    assert spec.meta.inputs == (ensemble.LGBM_INPUT, ensemble.SEQUENCE_INPUT)
    assert ensemble.spec_signals(spec) == ()
    assert spec.base_models[ensemble.LGBM_INPUT] == "fraudlens-lgbm v1"
    assert spec.base_models[ensemble.SEQUENCE_INPUT] == "gru seeds 1"
    assert 0 <= spec.bands.review_at <= spec.bands.block_at
    assert set(outcome.calibration.cv_brier) == {"platt", "isotonic"}
    assert set(outcome.val_late) == {"lightgbm", "gru", "ensemble"}
    assert 0 <= outcome.test.brier <= 1
    assert outcome.model_version == "1"

    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    assert registry.load_ensemble(ensemble.REGISTERED_MODEL, "1") == spec
    assert registry.data_version(ensemble.REGISTERED_MODEL, "1") == spec.data_version

    import mlflow  # noqa: PLC0415

    run = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri).get_run(outcome.run_id)
    assert run.data.tags["test_reuse"] == "false"
    assert "test_pr_auc" in run.data.metrics
    assert "val_late_ensemble_brier" in run.data.metrics
    assert run.data.params["calibration_method"] == spec.calibrator.method

    for split in ("train", "val", "test"):
        teacher = pl.read_parquet(outcome.teacher_dir / f"teacher_{split}.parquet")
        stored = pl.read_parquet(settings.data_dir / "gold" / f"{split}.parquet")
        assert teacher["transaction_id"].to_list() == stored["transaction_id"].to_list()
        assert teacher["teacher_probability"].is_between(0, 1).all()

    report = (settings.reports_dir / ensemble.REPORT_FILE).read_text(encoding="utf-8")
    assert "Test split (reported once)" in report
    assert "fraudlens-ensemble (test)" in (settings.reports_dir / "model_comparison.md").read_text(
        encoding="utf-8"
    )
    guard_text = (settings.reports_dir / ensemble.TEST_GUARD).read_text(encoding="utf-8")
    assert guard_text.endswith("}\n")  # committed reports end with a newline
    guard = json.loads(guard_text)
    assert guard["run_id"] == outcome.run_id

    # the test split is not evaluated a second time by accident
    with pytest.raises(RuntimeError, match="already evaluated"):
        ensemble.run(settings, ensemble.EnsembleConfig(folds=3, device="cpu"))
    again = ensemble.run(
        settings, ensemble.EnsembleConfig(folds=3, device="cpu", allow_test_reuse=True)
    )
    reuse = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri).get_run(again.run_id)
    assert reuse.data.tags["test_reuse"] == "true"


def test_ensemble_can_stack_the_transformer_instead(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy)
    outcome = ensemble.run(
        settings,
        ensemble.EnsembleConfig(sequence_model="transformer", folds=3, device="cpu"),
        use_mlflow=False,
    )
    assert outcome.spec.base_models[ensemble.SEQUENCE_INPUT] == "transformer seeds 1"
    assert set(outcome.val_late) == {"lightgbm", "transformer", "ensemble"}
    assert outcome.run_id == ""


def test_missing_checkpoints_are_a_clear_error(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy).model_copy(
        update={"checkpoint_dir": trained_copy / "empty"}
    )
    with pytest.raises(FileNotFoundError, match="make train-gru"):
        ensemble.run(settings, use_mlflow=False)


# --- raw signals are opt-in (ADR-0014) -----------------------------------------------------


def test_unknown_signal_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown meta-model signal"):
        ensemble.EnsembleConfig(signals=("not_a_signal",))


def test_signals_can_be_asked_for_and_still_score(trained_copy: Path) -> None:
    settings = workspace_settings(trained_copy)
    outcome = ensemble.run(
        settings,
        ensemble.EnsembleConfig(folds=3, device="cpu", signals=ensemble.SIGNALS),
        use_mlflow=False,
    )
    spec = outcome.spec
    assert spec.meta.inputs == (ensemble.LGBM_INPUT, ensemble.SEQUENCE_INPUT, *ensemble.SIGNALS)
    assert ensemble.spec_signals(spec) == ensemble.SIGNALS


def test_rolling_check_on_validation(trained_copy: Path) -> None:
    from fraudlens.core.layout import DataLayout  # noqa: PLC0415
    from fraudlens.training import ensemble_check  # noqa: PLC0415

    settings = workspace_settings(trained_copy)
    with pytest.raises(FileNotFoundError, match="make ensemble"):
        ensemble_check.val_columns(DataLayout(settings.data_dir))

    ensemble.run(settings, ensemble.EnsembleConfig(folds=3, device="cpu"), use_mlflow=False)
    frame, columns = ensemble_check.val_columns(DataLayout(settings.data_dir))
    assert set(columns) == {ensemble.LGBM_INPUT, ensemble.SEQUENCE_INPUT, *ensemble.SIGNALS}
    assert all(len(v) == frame.height for v in columns.values())

    report = ensemble_check.run(settings, folds=2, use_mlflow=False)
    text = report.read_text()
    assert "Ensemble rolling check" in text
    assert "test split is not read" in text or "No fold had both classes" in text


def test_rolling_check_flags_an_extrapolated_signal() -> None:
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415

    from fraudlens.core.splits import EVENT_TIME  # noqa: PLC0415
    from fraudlens.training import ensemble_check  # noqa: PLC0415

    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.1).astype(np.int64)
    lgbm = np.clip(0.1 + 0.6 * y + rng.normal(0, 0.15, n), 0.001, 0.999)
    seq = np.clip(0.1 + 0.5 * y + rng.normal(0, 0.15, n), 0.001, 0.999)
    count = rng.poisson(1.0, n).astype(np.float64)
    count[-200:] = 800.0  # a burst only in the last block, like test week 2
    start = datetime(2018, 1, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            EVENT_TIME: [start + timedelta(minutes=10 * i) for i in range(n)],
            "is_fraud": y,
        }
    )
    columns = {
        ensemble.LGBM_INPUT: lgbm,
        ensemble.SEQUENCE_INPUT: seq,
        "user_txn_count_24h": count,
    }
    results = ensemble_check.rolling_check(frame, columns, folds=3)
    assert [r.fold for r in results] == [0, 1, 2]
    assert set(results[0].pr_auc) == {
        "lightgbm",
        "sequence",
        ensemble_check.TWO_SCORES,
        ensemble_check.WITH_SIGNALS,
    }
    assert results[-1].max_abs_z["user_txn_count_24h"] > 100
    assert results[0].max_abs_z["user_txn_count_24h"] < 10
    text = ensemble_check.render(results, target_fpr=0.01)
    assert "Mean PR-AUC gain from adding the signals" in text


def test_calibration_checks_labels_before_integer_conversion() -> None:
    z = [-1.0, 0.0, 0.5, 1.0]
    labels = [0, 0.75, 0, 1]
    for fit in (fit_platt, fit_isotonic):
        with pytest.raises(ValueError, match="0 and 1"):
            fit(z, labels)
    with pytest.raises(ValueError, match="0 and 1"):
        choose_calibrator(z, labels, [1, 2, 3, 4])
    with pytest.raises(ValueError, match="timestamp"):
        choose_calibrator(z, [0, 0, 0, 1], [1, 2, np.nan, 4])
