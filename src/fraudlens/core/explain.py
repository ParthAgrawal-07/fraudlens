"""Per-transaction explanations: the top reasons a model scored a transaction high (FL-9).

A model that can split its score into per-feature contributions (TreeSHAP for LightGBM)
is :class:`Explainable`. :func:`explain` turns one row's contributions into up to three
:class:`Reason` objects, ordered by how much each feature pushed the score towards fraud,
each with a sentence in plain words. Engineered features use the ``reason`` template of
their :class:`~fraudlens.core.features.FeatureSpec`; raw columns use the templates below.
Only features that raised the score are reasons; a feature that lowered it is not.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from fraudlens.core.features import FEATURE_SPECS, Aggregation, FeatureSpec
from fraudlens.core.ports import FeatureValue, Model
from fraudlens.core.ports.models import FloatArray

TOP_K = 3

#: Plain-words templates for raw and row-local columns; ``{value}`` is the formatted value.
BASE_TEMPLATES: Mapping[str, str] = {
    "amount": "the amount is {value}",
    "log_amount": "the amount is {value}",
    "amount_cents": "the amount ends in .{value}, as converted currencies often do",
    "hour_of_day": "made at hour {value} of the day",
    "day_of_week": "made on weekday {value}",
    "card1": "card field card1 is {value}",
    "card2": "card field card2 is {value}",
    "card3": "card field card3 is {value}",
    "card5": "card field card5 is {value}",
    "addr1": "billing region code is {value}",
    "addr2": "billing country code is {value}",
    "dist1": "distance field dist1 is {value}",
    "dist2": "distance field dist2 is {value}",
    "product_cd": "product code is {value}",
    "card4": "card network is {value}",
    "card6": "card type is {value}",
    "p_email_domain": "purchaser e-mail domain is {value}",
    "r_email_domain": "recipient e-mail domain is {value}",
    "device_type": "device type is {value}",
}
_FAMILIES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^c\d+$"), "count field {name} is {value}"),
    (re.compile(r"^d\d+$"), "time-delta field {name} is {value}"),
    (re.compile(r"^m\d+$"), "match flag {name} is {value}"),
)
_SPECS: Mapping[str, FeatureSpec] = {s.name: s for s in FEATURE_SPECS}
_NOT_NEW = {
    "new_device": "a device this card has used before",
    "new_address": "a billing address this card has used before",
}


class Explainable(Model, Protocol):
    """A model whose score splits into additive per-feature contributions."""

    def contributions(self, features: Mapping[str, Sequence[FeatureValue]]) -> FloatArray:
        """One row per input row: a contribution per ``feature_names`` entry, bias last."""
        ...


@dataclass(frozen=True)
class Reason:
    feature: str
    value: FeatureValue
    contribution: float
    text: str


def _is_missing(value: FeatureValue) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def format_value(feature: str, value: FeatureValue) -> str:  # noqa: PLR0911
    """A short human form of ``value`` for ``feature`` (rates as %, money with 2 decimals)."""
    if _is_missing(value):
        return "missing"
    if isinstance(value, str):
        return value
    number = float(value)  # type: ignore[arg-type]
    spec = _SPECS.get(feature)
    if spec is not None and spec.aggregation is Aggregation.TARGET_RATE:
        return f"{number:.1%}"
    if spec is not None and spec.aggregation is Aggregation.ZSCORE:
        return f"{number:.1f}"
    if feature == "amount" or (spec is not None and spec.aggregation is Aggregation.SUM):
        return f"{number:,.2f}"
    if feature == "log_amount":
        return f"{math.expm1(number):,.2f}"
    if feature == "amount_cents":
        return f"{round(number * 100):02d}"
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:.3g}"


def reason_text(feature: str, value: FeatureValue) -> str:
    """One sentence fragment saying what ``feature`` = ``value`` means."""
    if _is_missing(value):
        return f"{feature} is missing"
    shown = format_value(feature, value)
    spec = _SPECS.get(feature)
    if spec is not None:
        if spec.aggregation is Aggregation.IS_NEW and float(value) == 0:  # type: ignore[arg-type]
            return _NOT_NEW.get(feature, f"{feature} is not new")
        return spec.reason.format(value=shown)
    if feature in BASE_TEMPLATES:
        return BASE_TEMPLATES[feature].format(value=shown)
    for pattern, template in _FAMILIES:
        if pattern.match(feature):
            return template.format(name=feature, value=shown)
    return f"{feature} is {shown}"


def top_reasons(
    names: Sequence[str],
    values: Sequence[FeatureValue],
    contributions: Sequence[float],
    top_k: int = TOP_K,
) -> list[Reason]:
    """The ``top_k`` features with the largest positive contribution, largest first.

    Ties are broken by feature name so the order is stable. ``contributions`` may carry one
    extra trailing entry (the bias), which is ignored.
    """
    if len(values) != len(names) or len(contributions) not in {len(names), len(names) + 1}:
        msg = "names, values and contributions must line up (contributions may add a bias)"
        raise ValueError(msg)
    if top_k < 1:
        msg = f"top_k must be at least 1, got {top_k}"
        raise ValueError(msg)
    ranked = sorted(
        (
            (float(c), name, value)
            for name, value, c in zip(names, values, contributions, strict=False)
            if float(c) > 0
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return [
        Reason(feature=name, value=value, contribution=c, text=reason_text(name, value))
        for c, name, value in ranked[:top_k]
    ]


def explain(
    model: Explainable, row: Mapping[str, FeatureValue], top_k: int = TOP_K
) -> list[Reason]:
    """Top reasons for one transaction given as ``column -> value``."""
    names = list(model.feature_names)
    missing = [n for n in names if n not in row]
    if missing:
        msg = f"row is missing model input columns: {missing}"
        raise KeyError(msg)
    contributions = model.contributions({n: [row[n]] for n in names})[0]
    return top_reasons(names, [row[n] for n in names], contributions.tolist(), top_k)
