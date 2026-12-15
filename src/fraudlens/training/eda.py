"""Exploratory statistics for ``docs/eda.md`` (FL-4). Pure Polars, no plotting.

Every number in the EDA report comes from these functions, and every written insight is
built from the numbers, so the report always describes the data it was run on.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

CATEGORICAL_COLUMNS = ("product_cd", "card4", "card6", "device_type", "p_email_domain")
MIN_CATEGORY_ROWS = 30


@dataclass(frozen=True)
class Overview:
    rows: int
    fraud_rows: int
    fraud_rate: float
    legit_per_fraud: float
    users: int
    start: str
    end: str
    days: float


@dataclass(frozen=True)
class Insight:
    title: str
    finding: str
    feature_idea: str


def overview(silver: pl.DataFrame) -> Overview:
    fraud = int(silver["is_fraud"].sum())
    start, end = silver["event_time"].min(), silver["event_time"].max()
    span = silver.select(pl.col("event_time").max() - pl.col("event_time").min()).item()
    return Overview(
        rows=silver.height,
        fraud_rows=fraud,
        fraud_rate=fraud / silver.height,
        legit_per_fraud=(silver.height - fraud) / fraud if fraud else float("inf"),
        users=silver["user_key"].n_unique(),
        start=str(start),
        end=str(end),
        days=span.total_seconds() / 86_400,
    )


def weekly_fraud_rate(silver: pl.DataFrame) -> pl.DataFrame:
    return (
        silver.sort("event_time")
        .group_by_dynamic("event_time", every="1w")
        .agg(rows=pl.len(), fraud_rate=pl.col("is_fraud").mean())
        .rename({"event_time": "week"})
    )


def hourly_fraud_rate(silver: pl.DataFrame) -> pl.DataFrame:
    return (
        silver.group_by(hour=pl.col("event_time").dt.hour())
        .agg(rows=pl.len(), fraud_rate=pl.col("is_fraud").mean())
        .sort("hour")
    )


def amount_by_class(silver: pl.DataFrame) -> pl.DataFrame:
    return (
        silver.group_by("is_fraud")
        .agg(
            rows=pl.len(),
            p25=pl.col("amount").quantile(0.25),
            median=pl.col("amount").median(),
            p75=pl.col("amount").quantile(0.75),
            p99=pl.col("amount").quantile(0.99),
            mean=pl.col("amount").mean(),
        )
        .sort("is_fraud")
    )


def missingness(silver: pl.DataFrame, top: int = 20) -> pl.DataFrame:
    """Share of missing values per column, highest first (columns with none left out)."""
    shares = silver.select(pl.all().is_null().mean())
    return (
        shares.transpose(include_header=True, header_name="column", column_names=["missing"])
        .filter(pl.col("missing") > 0)
        .sort("missing", descending=True)
        .head(top)
    )


def missingness_signal(silver: pl.DataFrame, column: str) -> tuple[float, float]:
    """Fraud rate when ``column`` is missing and when it is present."""
    rates = silver.group_by(missing=pl.col(column).is_null()).agg(rate=pl.col("is_fraud").mean())
    lookup = dict(zip(rates["missing"].to_list(), rates["rate"].to_list(), strict=True))
    return float(lookup.get(True, float("nan"))), float(lookup.get(False, float("nan")))


def category_risk(
    silver: pl.DataFrame, column: str, min_rows: int = MIN_CATEGORY_ROWS
) -> pl.DataFrame:
    """Fraud rate per category value with at least ``min_rows`` rows (missing as ``(none)``)."""
    return (
        silver.group_by(value=pl.col(column).cast(pl.String).fill_null("(none)"))
        .agg(rows=pl.len(), fraud_rate=pl.col("is_fraud").mean())
        .filter(pl.col("rows") >= min_rows)
        .sort("fraud_rate", descending=True)
        .with_columns(column=pl.lit(column))
    )


def transactions_per_user(silver: pl.DataFrame) -> pl.DataFrame:
    counts = silver.group_by("user_key").len()
    return counts.select(
        users=pl.len(),
        median=pl.col("len").median(),
        p90=pl.col("len").quantile(0.9),
        max=pl.col("len").max(),
        single_use_share=(pl.col("len") == 1).mean(),
    )


def _pct(value: float) -> str:
    return f"{value:.2%}"


def insights(silver: pl.DataFrame) -> list[Insight]:
    """Five or six data-derived insights, each tied to a feature idea for FL-7."""
    ov = overview(silver)
    hourly = hourly_fraud_rate(silver).filter(pl.col("rows") >= MIN_CATEGORY_ROWS)
    top_hour = hourly.sort("fraud_rate", descending=True).row(0, named=True)
    low_hour = hourly.sort("fraud_rate").row(0, named=True)
    amounts = {r["is_fraud"]: r for r in amount_by_class(silver).iter_rows(named=True)}
    legit_median, fraud_median = amounts[0]["median"], amounts[1]["median"]
    direction = "higher" if fraud_median > legit_median else "lower"

    riskiest: tuple[str, str, float, int] | None = None  # column, value, rate, rows
    for column in CATEGORICAL_COLUMNS:
        if column not in silver.columns:
            continue
        table = category_risk(silver, column)
        if table.is_empty():
            continue
        row = table.row(0, named=True)
        if riskiest is None or row["fraud_rate"] > riskiest[2]:
            riskiest = (column, str(row["value"]), float(row["fraud_rate"]), int(row["rows"]))

    miss = missingness(silver, top=200)
    best_gap, best_col, best_rates = 0.0, "", (float("nan"), float("nan"))
    min_side = max(MIN_CATEGORY_ROWS, silver.height // 100)
    for column, share in miss.select("column", "missing").iter_rows():
        missing_rows = round(share * silver.height)
        if min(missing_rows, silver.height - missing_rows) < min_side:
            continue  # too few rows on one side for the rate to mean anything
        rates = missingness_signal(silver, column)
        gap = abs(rates[0] - rates[1])
        if gap > best_gap:
            best_gap, best_col, best_rates = gap, column, rates

    per_user = transactions_per_user(silver).row(0, named=True)

    result = [
        Insight(
            "Fraud is rare",
            f"{_pct(ov.fraud_rate)} of {ov.rows:,} transactions are fraud, about "
            f"{ov.legit_per_fraud:.0f} legitimate transactions for each fraud.",
            "Judge models by PR-AUC and recall at 1% FPR, not accuracy; use class weights "
            "or scale_pos_weight rather than resampling the time series.",
        ),
        Insight(
            "Time of day matters",
            f"The fraud rate peaks at {top_hour['hour']:02d}:00 UTC "
            f"({_pct(top_hour['fraud_rate'])}) and is lowest at {low_hour['hour']:02d}:00 UTC "
            f"({_pct(low_hour['fraud_rate'])}).",
            "Add hour-of-day (cyclical sin/cos) and a per-user 'unusual hour' flag.",
        ),
        Insight(
            "Fraud amounts differ",
            f"The median fraud amount is {fraud_median:,.2f}, {direction} than the median "
            f"legitimate amount of {legit_median:,.2f}.",
            "Add log amount and the amount relative to the user's own past median "
            "(z-score over prior transactions only).",
        ),
    ]
    if riskiest is not None:
        result.append(
            Insight(
                "Some categories are much riskier",
                f"{riskiest[0]} = {riskiest[1]} has a fraud rate of {_pct(riskiest[2])} "
                f"over {riskiest[3]:,} rows, against {_pct(ov.fraud_rate)} overall.",
                "Target-encode categories with out-of-fold, time-ordered encoding so the "
                "encoding never sees the row's own label or later rows.",
            )
        )
    if best_col:
        result.append(
            Insight(
                "Missing values carry signal",
                f"When {best_col} is missing the fraud rate is {_pct(best_rates[0])}; when it "
                f"is present it is {_pct(best_rates[1])}.",
                "Keep missing-value indicators instead of imputing them away; "
                "LightGBM handles missing values natively.",
            )
        )
    result.append(
        Insight(
            "Most customers repeat",
            f"The median user key has {per_user['median']:.0f} transactions "
            f"(90th percentile {per_user['p90']:.0f}); "
            f"{_pct(per_user['single_use_share'])} of keys appear once.",
            "History features (count and amount in the last 1h/24h/7d, time since last "
            "transaction) are possible for most rows; single-use keys need a fallback.",
        )
    )
    return result
