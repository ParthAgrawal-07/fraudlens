"""Write docs/shap.md and its charts from the registered LightGBM and the validation split.

Usage (after ``make features`` and ``make train-lgbm``):
    uv run python scripts/shap_report.py
    uv run python scripts/shap_report.py --data-dir build/fixture-data --synthetic

SHAP values come from ``shap.TreeExplainer`` and are checked against LightGBM's own
TreeSHAP contributions, which ``core/explain.py`` uses per prediction. Every number and
observation in the report is computed by ``fraudlens.training.explain_report``.
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap

from fraudlens.adapters.lightgbm_model import LightgbmModel
from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import read_version
from fraudlens.training import explain_report as rep
from fraudlens.training.lgbm import REGISTERED_MODEL
from fraudlens.training.model_run import load_split

# reference palette (dataviz skill), light mode: slot 1 blue, slot 2 orange; text in grays
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TOP_BARS, TOP_DEPENDENCE = 20, 5

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def tree_shap(model: LightgbmModel, frame: pl.DataFrame) -> np.ndarray:
    """SHAP values from shap.TreeExplainer, checked against LightGBM's pred_contrib."""
    encoded = model.schema.encode(frame)
    with warnings.catch_warnings():  # shap notes that LightGBM binary output format changed
        warnings.simplefilter("ignore", UserWarning)
        raw = shap.TreeExplainer(model.booster).shap_values(encoded)
    values = np.asarray(raw[1] if isinstance(raw, list) else raw, dtype=float)
    own = rep.shap_matrix(model, frame)
    if values.shape != own.shape or not np.allclose(values, own, atol=1e-6):
        msg = "shap.TreeExplainer and LightGBM TreeSHAP disagree; check the versions"
        raise RuntimeError(msg)
    return values


def chart_importance(rows: Sequence[rep.Importance], path: Path) -> None:
    top = list(rows[:TOP_BARS])[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(top) + 1.2))
    ax.barh([r.feature for r in top], [r.mean_abs_shap for r in top], color=BLUE)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"Top {len(top)} features by mean |SHAP|, validation sample")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_summary(
    model: LightgbmModel, frame: pl.DataFrame, values: np.ndarray, path: Path
) -> None:
    encoded = model.schema.encode(frame)
    for column in model.schema.inputs.categorical:
        encoded[column] = encoded[column].cat.codes.replace(-1, np.nan)
    shap.summary_plot(values, encoded, max_display=TOP_BARS, show=False, plot_size=(8, 7))
    plt.title("SHAP summary: each dot is one validation transaction", color=TEXT)
    plt.tight_layout()
    plt.savefig(path)
    plt.close("all")


def chart_dependence(
    model: LightgbmModel, frame: pl.DataFrame, values: np.ndarray, feature: str, path: Path
) -> None:
    index = list(model.feature_names).index(feature)
    fraud = frame["is_fraud"].cast(pl.Boolean).to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    column = frame[feature]
    if column.dtype.is_numeric():
        x = column.cast(pl.Float64).to_numpy()
        ax.set_xlabel(feature)
    else:
        levels = list(model.schema.categories.get(feature, ()))
        codes = {level: i for i, level in enumerate(levels)}
        x = np.array(
            [
                codes.get(v, np.nan) if v is not None else np.nan
                for v in column.cast(pl.String).to_list()
            ]
        )
        ax.set_xticks(range(len(levels)), levels, rotation=45, ha="right")
        ax.set_xlabel(f"{feature} (category)")
    ax.scatter(x[~fraud], values[~fraud, index], s=8, alpha=0.5, color=BLUE, label="legitimate")
    ax.scatter(x[fraud], values[fraud, index], s=12, alpha=0.8, color=ORANGE, label="fraud")
    ax.axhline(0, color=GRID)
    ax.set_ylabel("SHAP contribution (log-odds)")
    ax.set_title(f"Dependence: {feature}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(
    settings: Settings,
    docs_dir: Path,
    *,
    model_name: str,
    version: str,
    sample: int,
    repeats: int,
    synthetic: bool,
) -> Path:
    layout = DataLayout(settings.data_dir)
    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    resolved = registry.resolve(model_name, version)
    model = registry.load(model_name, resolved)
    train, val = load_split(layout, "train"), load_split(layout, "val")
    frame = rep.sample_rows(val, sample, settings.seed)

    values = tree_shap(model, frame)
    rows = rep.importances(model, frame, repeats=repeats, seed=settings.seed)
    check = rep.selection_check(model, train, val, rep.negligible(rows))
    example = rep.flagged_example(model, val)
    notes = rep.observations(rows, check, values, frame, list(model.feature_names))

    img = docs_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    chart_importance(rows, img / "shap_importance.png")
    chart_summary(model, frame, values, img / "shap_summary.png")
    dependence = [r.feature for r in rows[:TOP_DEPENDENCE]]
    for feature in dependence:
        chart_dependence(model, frame, values, feature, img / f"shap_dependence_{feature}.png")

    fraud_in_sample = int(frame["is_fraud"].cast(pl.Int64).sum())
    lines = ["# SHAP explanations and feature report", ""]
    if synthetic:
        lines += [
            "> **Synthetic data.** This report was generated from the 2,000-row fixture and a "
            "model tuned on it for a few trials. It shows what the report contains, not what "
            "carries real fraud. Regenerate it on the real data (`make data splits features "
            "train-lgbm shap-report`) before drawing conclusions.",
            "",
        ]
    lines += [
        f"Generated by `scripts/shap_report.py` for `{model_name}` version {resolved}, data "
        f"version `{read_version(layout.version_file)[:12]}`, on {frame.height:,} validation "
        f"rows ({fraud_in_sample:,} fraud). SHAP values are TreeSHAP contributions in "
        "log-odds; permutation importance is the fall in average precision (PR-AUC) when a "
        f"feature is shuffled, averaged over {repeats} shuffles.",
        "",
        "## Observations",
        "",
        *[f"{i}. {line}" for i, line in enumerate(notes, start=1)],
        "",
        "## Global importance",
        "",
        "![Mean absolute SHAP per feature](img/shap_importance.png)",
        "",
        "![SHAP summary](img/shap_summary.png)",
        "",
        "| Feature | Mean \\|SHAP\\| | Share | Permutation drop in PR-AUC |",
        "|---|---|---|---|",
        *[
            f"| `{r.feature}` | {r.mean_abs_shap:.4f} | {r.shap_share:.1%} | "
            f"{r.permutation_drop:+.4f} |"
            for r in rows[:TOP_BARS]
        ],
        "",
        "## Dependence plots (top 5)",
        "",
        *[f"![Dependence: {f}](img/shap_dependence_{f}.png)" for f in dependence],
        "",
        "## Feature selection check",
        "",
        f"A feature counts as adding nothing when its share of mean |SHAP| is below "
        f"{rep.NEGLIGIBLE_SHAP_SHARE:.1%} and shuffling it does not lower PR-AUC.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Features that add nothing | {len(check.dropped)} of {len(rows)} |",
        f"| Validation PR-AUC, all features | {check.pr_auc_all:.4f} |",
        f"| Validation PR-AUC, without them | {check.pr_auc_reduced:.4f} |",
        f"| Change | {check.change:+.4f} |",
        "",
        "Dropped: " + (", ".join(f"`{f}`" for f in check.dropped) or "none") + ".",
        "The registered model keeps every feature; this check only records the result.",
        "",
        "## One flagged transaction",
        "",
    ]
    if example is None:
        lines += ["Validation has no fraud rows, so there is no example.", ""]
    else:
        lines += [
            f"Transaction `{example.transaction_id}` is the validation fraud the model scores "
            f"highest ({example.score:.3f}). Its top reasons from `core/explain.py`:",
            "",
            *[
                f"{i}. {r.text} (`{r.feature}`, contribution {r.contribution:+.3f} log-odds)"
                for i, r in enumerate(example.reasons, start=1)
            ],
            "",
        ]
    report = docs_dir / "shap.md"
    report.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--model-name", default=REGISTERED_MODEL)
    parser.add_argument("--version", default="latest", help="version number, latest or alias")
    parser.add_argument("--sample", type=int, default=5_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true", help="mark the report as synthetic")
    args = parser.parse_args(argv)
    settings = Settings() if args.data_dir is None else Settings(data_dir=args.data_dir)
    path = write_report(
        settings,
        args.docs_dir,
        model_name=args.model_name,
        version=args.version,
        sample=args.sample,
        repeats=args.repeats,
        synthetic=args.synthetic,
    )
    print(path)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
