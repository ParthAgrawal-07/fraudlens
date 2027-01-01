"""Drift tests, PSI, Benjamini-Hochberg and rolling recall (FL-20)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fraudlens.core.drift import (
    DriftConfig,
    benjamini_hochberg,
    categorical_psi,
    detect_drift,
    numeric_psi,
    psi,
    render_markdown,
    rolling_recall,
)

T0 = datetime(2026, 12, 18, tzinfo=UTC)


def frame(n: int, seed: int, *, amount_shift: float = 0.0, burst: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    count_1h = rng.poisson(8.0 if burst else 1.0, n).astype(float)
    return pl.DataFrame(
        {
            "amount": rng.lognormal(3.5 + amount_shift, 1.0, n),
            "user_txn_count_1h": count_1h,
            "new_device": rng.integers(0, 2, n).astype(float),
            "unrelated": rng.normal(0.0, 1.0, n),
            "card4": rng.choice(["visa", "mastercard", "amex"], n, p=[0.6, 0.3, 0.1]),
        }
    )


NUMERIC = ["amount", "user_txn_count_1h", "new_device", "unrelated"]
CONFIG = DriftConfig(key_features=("amount", "user_txn_count_1h", "new_device", "card4"))


def test_same_distribution_raises_no_alert() -> None:
    report = detect_drift(
        frame(5000, 1), frame(2000, 2), numeric=NUMERIC, categorical=["card4"], config=CONFIG
    )
    assert not report.alert
    assert report.drifted_columns == []
    assert {c.column for c in report.columns} == {*NUMERIC, "card4"}


def test_shifted_amounts_and_a_burst_drift_on_those_columns_only() -> None:
    report = detect_drift(
        frame(5000, 1),
        frame(2000, 2, amount_shift=1.0, burst=True),
        numeric=NUMERIC,
        categorical=["card4"],
        config=CONFIG,
    )
    assert report.alert
    assert {c.column for c in report.drifted_columns} == {"amount", "user_txn_count_1h"}
    amount = next(c for c in report.columns if c.column == "amount")
    assert amount.test == "ks"
    assert amount.p_adjusted is not None
    assert amount.p_adjusted < CONFIG.alpha
    assert amount.current_mean is not None
    assert amount.reference_mean is not None
    assert amount.current_mean > amount.reference_mean
    # drifted key columns come first in the report
    assert [c.drifted for c in report.columns[:2]] == [True, True]


def test_drift_on_a_column_that_is_not_key_is_reported_without_an_alert() -> None:
    current = frame(2000, 2).with_columns(pl.col("unrelated") + 3.0)
    report = detect_drift(frame(5000, 1), current, numeric=NUMERIC, config=CONFIG)
    assert [c.column for c in report.drifted_columns] == ["unrelated"]
    assert not report.alert


def test_few_valued_numeric_columns_use_psi() -> None:
    report = detect_drift(frame(5000, 1), frame(2000, 2), numeric=["new_device"], config=CONFIG)
    (column,) = report.columns
    assert column.test == "psi"
    assert column.p_value is None


def test_a_column_can_have_its_own_reference_and_missing_columns_are_skipped() -> None:
    rng = np.random.default_rng(0)
    scores = pl.Series("fraud_probability", rng.beta(1, 30, 3000))
    current = frame(500, 2).with_columns(fraud_probability=pl.Series(rng.beta(1, 30, 500)) + 0.3)
    report = detect_drift(
        frame(3000, 1),
        current,
        numeric=["fraud_probability", "not_there"],
        config=DriftConfig(key_features=("fraud_probability",)),
        column_reference={"fraud_probability": scores},
    )
    assert report.alert
    assert report.skipped == ("not_there",)


def test_a_small_window_is_flagged_as_weak() -> None:
    report = detect_drift(frame(500, 1), frame(20, 2), numeric=NUMERIC, config=CONFIG)
    assert any("tests are weak" in note for note in report.notes)


def test_missing_values_count_and_do_not_break_the_tests() -> None:
    current = frame(2000, 2).with_columns(
        pl.when(pl.int_range(pl.len()) % 2 == 0)
        .then(None)
        .otherwise(pl.col("amount"))
        .alias("amount")
    )
    report = detect_drift(frame(5000, 1), current, numeric=["amount"], config=CONFIG)
    (amount,) = report.columns
    assert amount.current_missing == pytest.approx(0.5)
    assert amount.reference_missing == 0.0
    assert amount.psi > CONFIG.psi_threshold


def test_benjamini_hochberg_matches_the_textbook_example() -> None:
    p = [0.01, 0.04, 0.03, 0.005]
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert benjamini_hochberg([]) == []
    assert max(benjamini_hochberg([0.9, 0.95])) <= 1.0


def test_psi_is_zero_for_equal_shares_and_grows_with_the_shift() -> None:
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    small = psi([0.5, 0.5], [0.45, 0.55])
    large = psi([0.5, 0.5], [0.2, 0.8])
    assert 0 < small < 0.1 < large
    rng = np.random.default_rng(3)
    base = rng.normal(0, 1, 5000)
    assert numeric_psi(base, rng.normal(0, 1, 5000)) < 0.05
    assert numeric_psi(base, rng.normal(1, 1, 5000)) > 0.2
    assert categorical_psi(["a"] * 50 + ["b"] * 50, ["a"] * 50 + ["b"] * 50) == pytest.approx(0)
    assert categorical_psi(["a"] * 90 + ["b"] * 10, ["c"] * 100) > 1.0


def test_config_rejects_nonsense() -> None:
    with pytest.raises(ValueError, match="alpha"):
        DriftConfig(alpha=0.0)


def scored(decisions: list[str], frauds: list[bool | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event_time": [T0 + timedelta(minutes=i) for i in range(len(decisions))],
            "decision": decisions,
            "is_fraud": frauds,
        }
    )


def test_rolling_recall_counts_review_and_block_as_caught() -> None:
    decisions = ["block", "review", "approve", "approve"] * 25
    frauds: list[bool | None] = [True, True, True, False] * 25
    report = rolling_recall(scored(decisions, frauds), window=50, min_recall=0.5, min_frauds=10)
    assert len(report.windows) == 2
    first = report.windows[0]
    assert first.transactions == 50
    assert first.frauds == 38
    assert first.recall == pytest.approx(first.flagged_frauds / 38)
    assert first.block_recall is not None
    assert first.block_recall < first.recall
    assert not report.alert


def test_rolling_recall_alerts_when_the_latest_window_misses_fraud() -> None:
    decisions = ["block"] * 50 + ["approve"] * 50
    frauds: list[bool | None] = [True] * 100
    report = rolling_recall(scored(decisions, frauds), window=50, min_recall=0.5, min_frauds=10)
    assert [w.recall for w in report.windows] == [1.0, 0.0]
    assert report.alert


def test_rolling_recall_skips_unlabelled_rows_and_thin_windows() -> None:
    frauds: list[bool | None] = [None] * 40 + [True] * 5 + [False] * 55
    report = rolling_recall(
        scored(["approve"] * 100, frauds), window=100, min_recall=0.5, min_frauds=10
    )
    assert report.windows[0].transactions == 60
    assert report.judged == []
    assert not report.alert
    empty = rolling_recall(scored(["approve"], [None]), window=10)
    assert empty.windows == ()
    assert empty.notes == ("no labelled transactions yet",)


def test_markdown_names_the_verdict_and_each_column() -> None:
    drift = detect_drift(
        frame(3000, 1), frame(1000, 2, amount_shift=1.0), numeric=NUMERIC, config=CONFIG
    )
    performance = rolling_recall(
        scored(["approve"] * 50, [True] * 50), window=50, min_recall=0.5, min_frauds=10
    )
    text = render_markdown(drift, performance)
    assert "DRIFT on key features" in text
    assert "| amount | yes | ks |" in text
    assert "RECALL BELOW 50%" in text


def test_categorical_psi_keeps_missing_separate_from_rare_categories() -> None:
    assert categorical_psi(["a"] * 90 + ["b"] * 10, ["a"] * 90 + [None] * 10, top=1) > 0.2


@pytest.mark.parametrize(
    ("reference", "current"),
    [
        (["<missing>"] * 100, [None] * 100),
        (["<other>"] * 100, ["unseen"] * 100),
    ],
)
def test_categorical_psi_does_not_confuse_literal_categories_with_bins(
    reference: list[str], current: list[str | None]
) -> None:
    assert categorical_psi(reference, current) > 1.0


def test_categorical_drift_alert_detects_missing_values_outside_top_categories() -> None:
    ref = pl.DataFrame({"card4": ["visa"] * 90 + ["amex"] * 10})
    cur = pl.DataFrame({"card4": ["visa"] * 90 + [None] * 10})
    config = DriftConfig(key_features=("card4",), top_categories=1)
    report = detect_drift(ref, cur, numeric=[], categorical=["card4"], config=config)
    assert report.alert
    (card4,) = report.columns
    assert card4.current_missing == pytest.approx(0.1)
