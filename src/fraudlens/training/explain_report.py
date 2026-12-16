"""Numbers behind the SHAP report and the feature-selection check (FL-9).

``scripts/shap_report.py`` draws the charts and writes ``docs/shap.md``; everything it
states is computed here from a registered model and the validation split:

* mean absolute SHAP value per feature (TreeSHAP contributions in log-odds),
* permutation importance measured with the harness's average precision,
* a feature-selection check: refit the same booster parameters without the features that
  add nothing and compare validation PR-AUC,
* the top three reasons for the highest-scored fraud in validation, and
* five observations written from those numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl

from fraudlens.adapters.lightgbm_model import FeatureSchema, LightgbmModel
from fraudlens.core.evaluation import FloatArray, average_precision
from fraudlens.core.explain import Reason, top_reasons
from fraudlens.core.features import feature_names
from fraudlens.core.model_inputs import ModelInputs
from fraudlens.core.ports import FeatureValue
from fraudlens.training.lgbm import make_dataset
from fraudlens.training.model_run import labels

#: A feature "adds nothing" when its share of total mean |SHAP| is below this and permuting
#: it does not lower average precision.
NEGLIGIBLE_SHAP_SHARE = 0.005
#: Saved booster settings that describe the old dataset rather than the training choices.
_NOT_REUSED = frozenset({"num_iterations", "categorical_feature", "categorical_column"})


def sample_rows(frame: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """Up to ``n`` rows, every fraud row kept first so the sample is not all legitimate."""
    if frame.height <= n:
        return frame
    fraud = frame.filter(pl.col("is_fraud").cast(pl.Boolean))
    rest = frame.filter(~pl.col("is_fraud").cast(pl.Boolean))
    keep_fraud = fraud.sample(min(fraud.height, n // 2), seed=seed)
    keep_rest = rest.sample(n - keep_fraud.height, seed=seed)
    return pl.concat([keep_fraud, keep_rest])


@dataclass(frozen=True)
class Importance:
    feature: str
    mean_abs_shap: float
    shap_share: float
    permutation_drop: float


def shap_matrix(model: LightgbmModel, frame: pl.DataFrame) -> FloatArray:
    """Contributions without the bias column: rows x features, in log-odds."""
    return model.contributions_frame(frame)[:, :-1]


def permutation_drops(
    model: LightgbmModel, frame: pl.DataFrame, repeats: int, seed: int
) -> dict[str, float]:
    """Mean fall in average precision when each feature's column is shuffled."""
    y = labels(frame)
    base = average_precision(y, model.predict_frame(frame))
    rng = np.random.default_rng(seed)
    drops: dict[str, float] = {}
    for name in model.feature_names:
        column = frame[name]
        falls = []
        for _ in range(repeats):
            shuffled = frame.with_columns(column.gather(rng.permutation(frame.height)))
            falls.append(base - average_precision(y, model.predict_frame(shuffled)))
        drops[name] = float(np.mean(falls))
    return drops


def importances(
    model: LightgbmModel, frame: pl.DataFrame, *, repeats: int = 3, seed: int = 42
) -> list[Importance]:
    """Every feature, most important (by mean |SHAP|) first."""
    mean_abs = np.abs(shap_matrix(model, frame)).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    drops = permutation_drops(model, frame, repeats, seed)
    rows = [
        Importance(name, float(v), float(v) / total, drops[name])
        for name, v in zip(model.feature_names, mean_abs, strict=True)
    ]
    return sorted(rows, key=lambda r: (-r.mean_abs_shap, r.feature))


def negligible(rows: Sequence[Importance]) -> list[str]:
    return [
        r.feature for r in rows if r.shap_share < NEGLIGIBLE_SHAP_SHARE and r.permutation_drop <= 0
    ]


@dataclass(frozen=True)
class SelectionCheck:
    dropped: tuple[str, ...]
    pr_auc_all: float
    pr_auc_reduced: float

    @property
    def change(self) -> float:
        return self.pr_auc_reduced - self.pr_auc_all


def _refit(model: LightgbmModel, train: pl.DataFrame, inputs: ModelInputs) -> LightgbmModel:
    schema = FeatureSchema(
        inputs=inputs,
        categories={c: model.schema.categories[c] for c in inputs.categorical},
    )
    params = {k: v for k, v in model.booster.params.items() if k not in _NOT_REUSED}
    rounds = max(model.booster.current_iteration(), 1)
    booster = lgb.train(params, make_dataset(train, schema), num_boost_round=rounds)
    return LightgbmModel(booster, schema)


def selection_check(
    model: LightgbmModel, train: pl.DataFrame, val: pl.DataFrame, dropped: Sequence[str]
) -> SelectionCheck:
    """Refit the model's own parameters and rounds with and without ``dropped``; both refits
    use the same code so the comparison is like for like."""
    inputs = model.schema.inputs
    drop = set(dropped)
    reduced = ModelInputs(
        numeric=tuple(c for c in inputs.numeric if c not in drop),
        categorical=tuple(c for c in inputs.categorical if c not in drop),
    )
    y = labels(val)
    full = _refit(model, train, inputs)
    smaller = _refit(model, train, reduced) if drop else full
    return SelectionCheck(
        dropped=tuple(sorted(drop)),
        pr_auc_all=average_precision(y, full.predict_frame(val)),
        pr_auc_reduced=average_precision(y, smaller.predict_frame(val)),
    )


@dataclass(frozen=True)
class Example:
    transaction_id: int
    score: float
    reasons: list[Reason]


def flagged_example(model: LightgbmModel, frame: pl.DataFrame) -> Example | None:
    """The fraud row the model scores highest, with its top three reasons."""
    fraud = frame.filter(pl.col("is_fraud").cast(pl.Boolean))
    if fraud.is_empty():
        return None
    scores = model.predict_frame(fraud)
    best = int(np.argmax(scores))
    row = fraud.row(best, named=True)
    names = list(model.feature_names)
    values: list[FeatureValue] = [row[n] for n in names]
    contributions = model.contributions_frame(fraud[best : best + 1])[0]
    return Example(
        transaction_id=int(row["transaction_id"]),
        score=float(scores[best]),
        reasons=top_reasons(names, values, contributions.tolist()),
    )


def observations(
    rows: Sequence[Importance],
    check: SelectionCheck,
    shap: FloatArray,
    frame: pl.DataFrame,
    names: Sequence[str],
) -> list[str]:
    """Five sentences, each computed from the numbers above."""
    engineered = set(feature_names())
    top = rows[0]
    top5_share = sum(r.shap_share for r in rows[:5])
    eng_share = sum(r.shap_share for r in rows if r.feature in engineered)
    eng_top = [r.feature for r in rows[:10] if r.feature in engineered]
    direction = _direction(top.feature, shap[:, list(names).index(top.feature)], frame)
    disagree = [r.feature for r in rows[:10] if r.permutation_drop <= 0]
    return [
        f"`{top.feature}` carries the most weight: {top.shap_share:.0%} of total mean |SHAP|, "
        f"and the top five features together carry {top5_share:.0%}.",
        f"The {len(engineered)} point-in-time features from FL-7 carry {eng_share:.0%} of "
        "total mean |SHAP|"
        + (
            f"; in the top ten: {', '.join(f'`{f}`' for f in eng_top)}."
            if eng_top
            else ", and none of them is in the top ten."
        ),
        direction,
        (
            "Permutation importance agrees with SHAP on the top ten: shuffling each of them "
            "lowers average precision."
            if not disagree
            else "Permutation importance disagrees with SHAP for "
            + ", ".join(f"`{f}`" for f in disagree)
            + ": shuffling them does not lower average precision on this sample, so their "
            "SHAP weight may reflect correlated features rather than extra signal."
        ),
        _selection_sentence(check),
    ]


def _direction(feature: str, shap_col: FloatArray, frame: pl.DataFrame) -> str:
    column = frame[feature]
    if not column.dtype.is_numeric():
        return f"`{feature}` is categorical, so its effect is per level; see its dependence plot."
    values = column.cast(pl.Float64).to_numpy()
    ok = ~np.isnan(values)
    if ok.sum() < 3 or np.std(values[ok]) == 0 or np.std(shap_col[ok]) == 0:
        return f"`{feature}` has too few distinct values in the sample to read a direction."
    corr = float(np.corrcoef(values[ok], shap_col[ok])[0, 1])
    way = "raise" if corr > 0 else "lower"
    return (
        f"Higher values of `{feature}` mostly {way} the fraud score (correlation between the "
        f"value and its SHAP contribution: {corr:+.2f})."
    )


def _selection_sentence(check: SelectionCheck) -> str:
    if not check.dropped:
        return "No feature is negligible on both measures, so nothing was dropped."
    verdict = "did not fall" if check.change >= 0 else f"fell by {-check.change:.4f}"
    return (
        f"Dropping the {len(check.dropped)} negligible features and refitting with the same "
        f"parameters took validation PR-AUC from {check.pr_auc_all:.4f} to "
        f"{check.pr_auc_reduced:.4f}: it {verdict}."
    )
