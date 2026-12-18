# ADR-0004: PR-AUC and recall at 1% FPR as the headline metrics, with a simple cost matrix

- Status: accepted; the block threshold is capped by
  [ADR-0015](0015-cap-on-blocked-legitimate-transactions.md)
- Date: 2026-12-15
- Story: FL-5

## Context

Fraud is a few percent of transactions. On such data:

- **Accuracy** rewards a model that never flags anything.
- **ROC-AUC** is dominated by the huge number of easy legitimate rows; two models can have
  close ROC-AUC and very different numbers of frauds caught at the alert volume a team can
  review.
- What the business runs is a **threshold**: every transaction above it is blocked or sent
  to review. Review capacity, not the model, sets how many false alarms are acceptable.
- The cost of a miss depends on the **amount**; the cost of a false alarm is roughly fixed
  per alert (review time and customer friction).

## Decision

`core/evaluation.evaluate(y_true, scores, amounts, costs)` returns, for every model:

1. **PR-AUC** (average precision, step definition, identical to scikit-learn's): the
   headline ranking metric.
2. **Recall at 1% FPR** and **precision at that threshold**: the operating point. The
   threshold is the lowest score whose false positive rate is at most 1%. Tied scores are
   never split, because a real rule cannot flag half of a tie.
3. **Expected savings** at that threshold:
   `recovered_share × (fraud amount caught) − false_alarm_cost × (false alarms)`, and
   **savings share** = savings / total fraud amount. Defaults: `false_alarm_cost = 5`
   (currency units of `amount`) and `recovered_share = 1.0`. Both are **assumptions**, set
   in `Settings` (`FRAUDLENS_FALSE_ALARM_COST`) and logged with every run so they can be
   changed once real costs are known.
4. **ROC-AUC** for reference only, plus **Brier score** and a 10-bin **reliability curve**,
   because scores are read as risks and FL-12 calibrates them.

Undefined metrics (for example PR-AUC with no fraud in the set) are NaN, not 0, and are
left out of MLflow. Every evaluation logs to MLflow with `data_version` and `git_sha` and
appends one row to `reports/model_comparison.md`. `make eval-dummy` adds a random-score row
as the floor any model must beat.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Accuracy or F1 at 0.5 | Accuracy ignores the class imbalance; a fixed 0.5 threshold has no business meaning. |
| ROC-AUC as headline | Too flat on imbalanced data; kept for reference. |
| Recall at a fixed alert budget (top k%) | Close to recall at FPR; FPR ties the threshold to legitimate customers affected, which is the constraint the business states. |
| Full cost matrix with per-transaction miss cost and customer-churn cost | Needs numbers we do not have; the two-parameter version captures the trade-off and can be extended without changing the interface. |
| scikit-learn inside `core` | Keeps `core` light and the tie handling explicit; scikit-learn is used in tests as the reference implementation instead. |

## Consequences

- Models are compared on the same split, the same threshold rule and the same costs; rows
  with different data versions are not comparable and the table shows the version.
- Savings depend on the assumed false-alarm cost; when it changes, earlier rows must be
  re-run, not compared.
- With few frauds in a test window, recall at 1% FPR moves in large steps; FL-6 and later
  stories report confidence intervals where it matters.
