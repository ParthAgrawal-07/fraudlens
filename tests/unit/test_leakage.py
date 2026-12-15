from datetime import timedelta
from pathlib import Path

import polars as pl
import polars.selectors as cs
import pytest

from fraudlens.core.datasets.ieee_cis import user_key_expr
from fraudlens.core.leakage import (
    LeakageError,
    assert_after,
    assert_disjoint,
    assert_no_future_dependence,
    check_split,
)
from fraudlens.core.splits import TimeSplit, time_split
from tests.fixtures.make_fixture import build_raw_ieee, build_silver_fixture


@pytest.fixture(scope="module")
def silver() -> pl.DataFrame:
    return build_silver_fixture()


def _cutoffs(frame: pl.DataFrame) -> list:  # type: ignore[type-arg]
    times = frame["event_time"]
    return [times.quantile(q, interpolation="nearest") for q in (0.25, 0.5, 0.75)]


def test_fixture_split_passes_all_checks(silver: pl.DataFrame) -> None:
    split = time_split(silver)
    check_split(split)
    end_of_train = split.train["event_time"].max()
    assert split.val["event_time"].min() > end_of_train
    assert split.test["event_time"].min() > end_of_train


def test_check_split_catches_overlap(silver: pl.DataFrame) -> None:
    split = time_split(silver)
    leaky = TimeSplit(
        split.windows, split.train, pl.concat([split.val, split.train.tail(1)]), split.test
    )
    with pytest.raises(LeakageError):
        check_split(leaky)


def test_assert_after_respects_gap(silver: pl.DataFrame) -> None:
    ordered = silver.sort("event_time")
    head, tail = ordered.head(100), ordered.tail(100)
    assert_after(head, tail)
    with pytest.raises(LeakageError, match="before"):
        assert_after(head, tail, gap=timedelta(days=1_000))
    with pytest.raises(LeakageError):
        assert_after(tail, head)
    assert_after(head.clear(), tail)  # empty sides are fine


def test_assert_disjoint() -> None:
    a = pl.DataFrame({"transaction_id": [1, 2]})
    assert_disjoint({"a": a, "b": pl.DataFrame({"transaction_id": [3]})})
    with pytest.raises(LeakageError, match="transaction_id=2"):
        assert_disjoint({"a": a, "b": pl.DataFrame({"transaction_id": [2]})})


def _user_key_feature(frame: pl.DataFrame) -> pl.DataFrame:
    transactions, _ = build_raw_ieee()
    raw = (
        transactions.with_columns(cs.float().fill_nan(None))
        .rename({"TransactionID": "transaction_id"})
        .filter(pl.col("transaction_id").is_in(frame["transaction_id"].implode()))
    )
    return raw.select("transaction_id", user_key_expr().alias("user_key"))


def _past_count(frame: pl.DataFrame) -> pl.DataFrame:
    """A correct user feature: transactions this user made strictly before this one."""
    return frame.sort("event_time", "transaction_id").select(
        "transaction_id",
        past_count=pl.int_range(pl.len()).over("user_key"),
    )


def _future_mean(frame: pl.DataFrame) -> pl.DataFrame:
    """A leaky user feature: the user's mean amount over all their transactions."""
    return frame.select("transaction_id", user_mean=pl.col("amount").mean().over("user_key"))


def test_user_key_cannot_see_the_future(silver: pl.DataFrame) -> None:
    assert_no_future_dependence(_user_key_feature, silver, cutoffs=_cutoffs(silver))


def test_point_in_time_feature_passes(silver: pl.DataFrame) -> None:
    assert_no_future_dependence(_past_count, silver, cutoffs=_cutoffs(silver))


def test_leaky_feature_is_caught(silver: pl.DataFrame) -> None:
    with pytest.raises(LeakageError, match="user_mean"):
        assert_no_future_dependence(_future_mean, silver, cutoffs=_cutoffs(silver))


def test_empty_past_is_skipped(silver: pl.DataFrame, tmp_path: Path) -> None:
    del tmp_path
    first = silver["event_time"].min()
    assert_no_future_dependence(_future_mean, silver, cutoffs=[first])
