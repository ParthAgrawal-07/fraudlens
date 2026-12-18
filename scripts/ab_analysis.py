"""``make ab-analysis``: read a replay's run log and decide the champion/candidate test (FL-21).

Run the API with a candidate (``FRAUDLENS_CANDIDATE_DIR``) and replay traffic into it; each
answer carries its ``arm`` and the other model's score (``shadow_probability``). This script

* **A/B**: per arm, recall at a fixed review rate (the share of transactions analysts can
  look at), a two-proportion z-test on the difference, its 95% interval, the smallest
  difference the sample could detect, and the ADR-0017 verdict;
* **shadow**: on every scored row, both models' recall at the same review rate (a paired
  comparison: both scored the same transactions). In shadow mode this is the only part;
* **by period**: with a ``velocity_attack`` replay, recall before the attack and from its
  first transaction on (``docs/drift_demo.md``). This part also works without a candidate.

It writes ``reports/ab/ab_test.md`` and ``ab_test.json``. Exit code 0 in every verdict;
2 when the log has no labelled scored rows.

Usage: ``python scripts/ab_analysis.py --log build/replay/run.parquet [--review-rate 0.02]``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fraudlens.core.abtest import (
    CONTROL,
    TREATMENT,
    ArmRecall,
    Comparison,
    compare_recall,
    decide,
    frauds_needed,
    recall_at_review_rate,
)


def scored_rows(log: pl.DataFrame) -> pl.DataFrame:
    """Answered score requests whose label is known."""
    return log.filter(
        (pl.col("kind") == "score")
        & (pl.col("status") == 200)
        & pl.col("is_fraud").is_not_null()
        & pl.col("fraud_probability").is_not_null()
    )


def arm_recalls(rows: pl.DataFrame, rate: float) -> dict[str, ArmRecall]:
    arms = rows["arm"].fill_null(CONTROL)
    out: dict[str, ArmRecall] = {}
    for arm in (CONTROL, TREATMENT):
        part = rows.filter(arms == arm)
        out[arm] = recall_at_review_rate(
            arm, part["fraud_probability"].to_numpy(), part["is_fraud"].to_numpy(), rate
        )
    return out


def shadow_recalls(rows: pl.DataFrame, rate: float) -> dict[str, ArmRecall] | None:
    """Champion and candidate on the same rows, when every row has both scores."""
    both = rows.filter(pl.col("shadow_probability").is_not_null())
    if both.is_empty():
        return None
    arms = both["arm"].fill_null(CONTROL).to_numpy()
    served = both["fraud_probability"].to_numpy()
    other = both["shadow_probability"].to_numpy()
    champion = np.where(arms == TREATMENT, other, served)
    candidate = np.where(arms == TREATMENT, served, other)
    labels = both["is_fraud"].to_numpy()
    return {
        "champion": recall_at_review_rate("champion", champion, labels, rate),
        "candidate": recall_at_review_rate("candidate", candidate, labels, rate),
    }


ATTACK = "velocity_attack"


def period_recalls(rows: pl.DataFrame, rate: float) -> dict[str, ArmRecall] | None:
    """Recall before the injected attack and from its first transaction on (FL-19 logs)."""
    if "scenario" not in rows.columns:
        return None
    attack = rows.filter(pl.col("scenario") == ATTACK)
    if attack.is_empty():
        return None
    start = attack["event_time"].min()
    out: dict[str, ArmRecall] = {}
    for name, part in (
        ("before the attack", rows.filter(pl.col("event_time") < start)),
        ("during the attack", rows.filter(pl.col("event_time") >= start)),
    ):
        out[name] = recall_at_review_rate(
            name, part["fraud_probability"].to_numpy(), part["is_fraud"].to_numpy(), rate
        )
    return out


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.1%}"


def _line(r: ArmRecall) -> str:
    return f"| {r.arm} | {r.transactions} | {r.frauds} | {r.caught} | {_pct(r.recall)} |"


def render(  # noqa: PLR0917 - one call site, every part of the report
    rate: float,
    arms: dict[str, ArmRecall],
    comparison: Comparison | None,
    verdict: str,
    needed: int | None,
    shadow: dict[str, ArmRecall] | None,
    periods: dict[str, ArmRecall] | None = None,
) -> str:
    header = "| | Transactions | Frauds | Caught | Recall |\n| --- | ---: | ---: | ---: | ---: |"
    lines = [
        "# Champion vs candidate (FL-21)",
        "",
        f"Recall at a {rate:.0%} review rate: each model flags its top {rate:.0%} of "
        "transactions, and recall is the share of frauds among them.",
        "",
        "## A/B test",
        "",
        header,
        *(_line(arms[a]) for a in (CONTROL, TREATMENT)),
        "",
    ]
    if comparison is None:
        lines.append("No A/B comparison: an arm has no labelled fraud (shadow mode?).")
    else:
        lines += [
            f"Difference (treatment - control): {comparison.difference:+.1%}, 95% interval "
            f"{comparison.ci_low:+.1%} to {comparison.ci_high:+.1%}, z = {comparison.z:.2f}, "
            f"p = {comparison.p_value:.3f}.",
            "",
            f"Smallest difference this sample detects (power 0.8): {comparison.mde:.1%}.",
            "",
            f"**Verdict: {verdict}.**",
        ]
        if needed:
            lines += [
                "",
                f"To detect the observed difference, each arm needs about {needed:,} "
                "labelled frauds.",
            ]
    if shadow is not None:
        lines += [
            "",
            "## Shadow comparison (same transactions, both models)",
            "",
            header,
            _line(shadow["champion"]),
            _line(shadow["candidate"]),
        ]
    if periods is not None:
        lines += [
            "",
            "## By period (the models as served)",
            "",
            header,
            *(_line(r) for r in periods.values()),
        ]
    lines += [
        "",
        "Decision rule (ADR-0017): promote only when the candidate is better and the 95% "
        "interval is above zero; keep the champion when it is significantly better; otherwise "
        "keep the test running (the champion's arm keeps most traffic meanwhile).",
    ]
    return "\n".join(lines) + "\n"


def _bootstrap(part: pl.DataFrame, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Draw whole customers with replacement and recompute the review quota on every draw."""
    ranked = part.sort("fraud_probability", descending=True, maintain_order=True)
    _, index = np.unique(ranked["customer_cluster"].to_numpy(), return_inverse=True)
    size = int(index.max()) + 1
    fraud = ranked["is_fraud"].to_numpy().astype(bool)
    values = np.empty(500)
    for i in range(values.size):
        weights = np.bincount(rng.integers(size, size=size), minlength=size)[index]
        ends = np.cumsum(weights)
        slots = math.ceil(ends[-1] * rate)
        selected = np.minimum(weights, np.maximum(0, slots - ends + weights))
        values[i] = selected[fraud].sum() / max(1, weights[fraud].sum())
    return values


def evidence(rows: pl.DataFrame, rate: float) -> dict[str, Any]:
    """Legacy or incomplete logs are useful descriptively but cannot authorise a rollout."""
    required = {
        "customer_cluster",
        "model_version",
        "transaction_id",
        "event_time",
        "arm",
        "shadow_probability",
    }
    rejected = {"eligible": False}
    if not required.issubset(rows.columns) or any(rows[k].null_count() for k in required):
        return rejected
    if (
        rows["transaction_id"].n_unique() != rows.height
        or set(rows["arm"]) != {CONTROL, TREATMENT}
        or rows.unique(["customer_cluster", "arm"]).height != rows["customer_cluster"].n_unique()
    ):
        return rejected
    rng = np.random.default_rng(42)
    versions, samples, counts = {}, {}, {}
    for arm in (CONTROL, TREATMENT):
        part = rows.filter(pl.col("arm") == arm)
        counts[arm] = part.filter(pl.col("is_fraud") == 1)["customer_cluster"].n_unique()
        if part["model_version"].n_unique() != 1 or counts[arm] < 30:
            return rejected
        versions[arm] = part["model_version"][0]
        samples[arm] = _bootstrap(part, rate, rng)
    low, high = np.quantile(samples[TREATMENT] - samples[CONTROL], [0.025, 0.975])
    return {
        "eligible": bool(low > 0 and versions[CONTROL] != versions[TREATMENT]),
        "versions": versions,
        "fraud_customers": counts,
        "first_event_time": str(rows["event_time"].min()),
        "cluster_interval": [float(low), float(high)],
    }


def analyse(log: pl.DataFrame, rate: float) -> tuple[str, dict[str, Any]]:
    rows = scored_rows(log)
    if "arm" not in rows.columns:  # a log from before FL-21
        rows = rows.with_columns(pl.lit(None, pl.String).alias("arm"))
    if "shadow_probability" not in rows.columns:
        rows = rows.with_columns(pl.lit(None, pl.Float64).alias("shadow_probability"))
    if rows.is_empty():
        msg = "no labelled, answered score requests in the log"
        raise ValueError(msg)
    arms = arm_recalls(rows, rate)
    comparison: Comparison | None = None
    verdict, needed = "inconclusive", None
    if arms[CONTROL].frauds and arms[TREATMENT].frauds:
        comparison = compare_recall(arms[CONTROL], arms[TREATMENT])
        verdict = decide(comparison)
        if verdict == "inconclusive" and comparison.difference:
            needed = frauds_needed(arms[CONTROL].recall, comparison.difference)
    shadow = shadow_recalls(rows, rate)
    proof = evidence(rows, rate)
    proof["eligible"] = bool(
        proof["eligible"]
        and verdict == "promote"
        and rows.height == log.filter(pl.col("kind") == "score").height
    )
    if "customer_cluster" in rows.columns and verdict == "promote" and not proof["eligible"]:
        verdict = "inconclusive"
    periods = period_recalls(rows, rate)
    report = render(rate, arms, comparison, verdict, needed, shadow, periods)
    if "cluster_interval" in proof:
        low, high = proof["cluster_interval"]
        report += f"\nCustomer bootstrap 95% interval {low:+.1%} to {high:+.1%}.\n"
    report += f"\nEligible for promotion: {proof['eligible']}.\n"
    data: dict[str, Any] = {
        "evidence": proof,
        "review_rate": rate,
        "arms": {k: asdict(v) for k, v in arms.items()},
        "comparison": None
        if comparison is None
        else {k: v for k, v in asdict(comparison).items() if k not in ("control", "treatment")},
        "verdict": verdict,
        "frauds_needed_per_arm": needed,
        "shadow": None if shadow is None else {k: asdict(v) for k, v in shadow.items()},
        "periods": None if periods is None else {k: asdict(v) for k, v in periods.items()},
    }
    return report, data


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--log", type=Path, default=Path("build/replay/run.parquet"))
    parser.add_argument("--review-rate", type=float, default=0.02)
    parser.add_argument("--out", type=Path, default=Path("reports/ab"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.log.exists():
        print(f"{args.log} not found: run make replay first", file=sys.stderr)
        return 2
    try:
        report, data = analyse(pl.read_parquet(args.log), args.review_rate)
    except ValueError as exc:
        print(f"ab-analysis: {exc}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ab_test.md").write_text(report, encoding="utf-8")
    (args.out / "ab_test.json").write_text(
        json.dumps(data, indent=2, default=str, allow_nan=True), encoding="utf-8"
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
