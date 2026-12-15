"""Write docs/eda.md and its charts in docs/img/ from the silver table.

Usage:
    uv run python scripts/eda.py                      # real data in data/ (after make data)
    uv run python scripts/eda.py --data-dir build/fixture-data --synthetic

Every number and insight in the report is computed here from the data; nothing is typed by
hand. ``--synthetic`` adds a banner saying the report describes the fixture, not real fraud.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes

from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import read_version
from fraudlens.training import eda

# reference palette (dataviz skill), light mode: slot 1 blue, slot 2 orange; text in grays
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
    }
)


def _percent_axis(axis: Axes, which: str = "y") -> None:
    formatter = mpl.ticker.PercentFormatter(xmax=1, decimals=1)
    (axis.yaxis if which == "y" else axis.xaxis).set_major_formatter(formatter)


def _fraud_rate(silver: pl.DataFrame) -> float:
    return float(silver.select(pl.col("is_fraud").mean()).item())


def chart_weekly(silver: pl.DataFrame, path: Path) -> None:
    weekly = eda.weekly_fraud_rate(silver)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(
        weekly["week"].to_list(),
        weekly["fraud_rate"].to_list(),
        color=BLUE,
        marker="o",
        markersize=4,
    )
    ax.axhline(_fraud_rate(silver), color=MUTED, linewidth=1, linestyle="--")
    ax.set_title("Fraud rate by week")
    ax.set_ylabel("share of transactions that are fraud")
    ax.set_ylim(bottom=0)
    _percent_axis(ax)
    ax.annotate(
        "overall",
        xy=(1.0, _fraud_rate(silver)),
        xycoords=("axes fraction", "data"),
        color=MUTED,
        fontsize=9,
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_amounts(silver: pl.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    positive = silver.filter(pl.col("amount") > 0)
    lower = float(positive["amount"].quantile(0.001) or 1)
    upper = float(positive["amount"].quantile(0.999) or 10)
    steps = 60
    ratio = (upper / lower) ** (1 / steps)
    bins = [lower * ratio**i for i in range(steps + 1)]
    for label, value, color in (("legitimate", 0, BLUE), ("fraud", 1, ORANGE)):
        amounts = positive.filter(pl.col("is_fraud") == value)["amount"].to_list()
        ax.hist(
            amounts, bins=bins, density=True, histtype="step", linewidth=2, color=color, label=label
        )
    ax.set_xscale("log")
    ax.set_title("Amount distribution by class (each class scaled to the same area)")
    ax.set_xlabel("transaction amount (log scale)")
    ax.set_ylabel("density")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_missing(missing: pl.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.28 * max(missing.height, 4) + 1.2))
    names = missing["column"].to_list()[::-1]
    values = missing["missing"].to_list()[::-1]
    ax.barh(names, values, color=BLUE, height=0.7)
    ax.set_title(f"Most-missing columns (top {missing.height})")
    ax.set_xlabel("share of rows missing")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    _percent_axis(ax, "x")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_categories(silver: pl.DataFrame, path: Path) -> list[pl.DataFrame]:
    tables = [
        eda.category_risk(silver, c).head(8) for c in eda.CATEGORICAL_COLUMNS if c in silver.columns
    ]
    tables = [t for t in tables if not t.is_empty()]
    overall = _fraud_rate(silver)
    fig, axes = plt.subplots(
        1, len(tables), figsize=(3.1 * len(tables), 3.4), sharex=True, squeeze=False
    )
    for ax, table in zip(axes[0], tables, strict=True):
        ax.barh(
            table["value"].to_list()[::-1],
            table["fraud_rate"].to_list()[::-1],
            color=BLUE,
            height=0.7,
        )
        ax.axvline(overall, color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(table["column"][0], fontsize=10)
        ax.grid(axis="y", visible=False)
        _percent_axis(ax, "x")
    fig.suptitle(
        "Fraud rate by category (dashed line: overall rate)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return tables


def _md_table(frame: pl.DataFrame, percent: Sequence[str] = (), digits: int = 2) -> str:
    def fmt(column: str, value: object) -> str:
        if value is None:
            return ""
        if column in percent and isinstance(value, float):
            return f"{value:.2%}"
        if isinstance(value, float):
            return f"{value:,.{digits}f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "---|" * len(frame.columns)
    rows = [
        "| " + " | ".join(fmt(c, v) for c, v in zip(frame.columns, row, strict=True)) + " |"
        for row in frame.iter_rows()
    ]
    return "\n".join([header, rule, *rows])


def write_report(data_dir: Path, docs_dir: Path, *, synthetic: bool) -> Path:
    layout = DataLayout(data_dir)
    silver = pl.read_parquet(layout.silver_transactions)
    version = read_version(layout.version_file)
    img = docs_dir / "img"
    img.mkdir(parents=True, exist_ok=True)

    ov = eda.overview(silver)
    missing = eda.missingness(silver)
    chart_weekly(silver, img / "eda_fraud_rate_by_week.png")
    chart_amounts(silver, img / "eda_amount_by_class.png")
    chart_missing(missing, img / "eda_missingness_top20.png")
    chart_categories(silver, img / "eda_category_risk.png")

    amounts = (
        eda.amount_by_class(silver)
        .with_columns(
            pl.when(pl.col("is_fraud") == 1)
            .then(pl.lit("fraud"))
            .otherwise(pl.lit("legitimate"))
            .alias("class")
        )
        .select("class", "rows", "p25", "median", "p75", "p99", "mean")
    )
    per_user = eda.transactions_per_user(silver)

    lines = ["# Exploratory data analysis", ""]
    if synthetic:
        lines += [
            "> **Synthetic data.** This report was generated from the 2,000-row fixture "
            "(`make data-fixture`), whose patterns were planted by "
            "`tests/fixtures/make_fixture.py`. It shows what the report contains, not what "
            "real fraud looks like. Regenerate it on the real data with `make data` and "
            "`make eda` before drawing conclusions.",
            "",
        ]
    lines += [
        f"Generated by `scripts/eda.py` from `silver/transactions.parquet`, data version "
        f"`{version[:12]}`. Times are UTC.",
        "",
        "## Overview and class imbalance",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Transactions | {ov.rows:,} |",
        f"| Fraud | {ov.fraud_rows:,} ({ov.fraud_rate:.2%}) |",
        f"| Legitimate per fraud | {ov.legit_per_fraud:.1f} |",
        f"| User keys | {ov.users:,} |",
        f"| First and last event | {ov.start} to {ov.end} ({ov.days:.0f} days) |",
        "",
        "## Fraud rate over time",
        "",
        "![Fraud rate by week](img/eda_fraud_rate_by_week.png)",
        "",
        "## Amounts",
        "",
        "![Amount distribution by class](img/eda_amount_by_class.png)",
        "",
        _md_table(amounts),
        "",
        "## Missing values",
        "",
        "![Most-missing columns](img/eda_missingness_top20.png)",
        "",
        _md_table(missing, percent=("missing",)),
        "",
        "## Categories",
        "",
        "![Fraud rate by category](img/eda_category_risk.png)",
        "",
        f"Categories with at least {eda.MIN_CATEGORY_ROWS} rows, riskiest first.",
        "",
        "## Transactions per user key",
        "",
        _md_table(per_user, percent=("single_use_share",), digits=1),
        "",
        "## Insights and feature ideas",
        "",
    ]
    for number, insight in enumerate(eda.insights(silver), start=1):
        lines.append(
            f"{number}. **{insight.title}.** {insight.finding} *Feature idea:* "
            f"{insight.feature_idea}"
        )
    report = docs_dir / "eda.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--synthetic", action="store_true", help="mark the report as synthetic")
    args = parser.parse_args(argv)
    print(write_report(args.data_dir, args.docs_dir, synthetic=args.synthetic))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
