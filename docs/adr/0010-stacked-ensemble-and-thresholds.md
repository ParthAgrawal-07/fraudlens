# ADR-0010: Stacked ensemble, calibration and the decision thresholds

- Status: accepted; point 2 amended by [ADR-0014](0014-meta-model-without-raw-signals.md),
  point 5 by [ADR-0015](0015-cap-on-blocked-legitimate-transactions.md)
- Date: 2026-12-16
- Story: FL-15

## Context

Sprint 3 left two kinds of model: the tuned LightGBM on point-in-time features (validation
PR-AUC 0.589 on IEEE-CIS) and two sequence models over each card's recent history (GRU
0.516, Temporal Transformer 0.462, means over three seeds). They see the data differently,
so a combination may beat either. The product then needs more than a ranking: a
probability that means what it says (the analysts and the API show it) and a rule that
turns it into approve, review or block at the lowest expected cost (ADR-0004: a missed
fraud costs its amount, a false alarm costs 5).

Every number used to choose these must come from data the base models did not train on,
and the test split must stay untouched until one final evaluation.

## Decision

1. **Stacking on validation, split in time.** The validation split is cut at its median
   timestamp (rows at the same instant stay together). The meta-model is fitted on the
   **earlier half**; calibration, the thresholds and the reported validation numbers use
   the **later half**. Base models are trained on train only, so neither half is in-sample
   for them, and the later half is out-of-sample for the meta-model too.
2. **Meta-model:** logistic regression (L2, `C` 1 by default) on standardised inputs: the
   LightGBM score and the sequence score as logits, plus four raw signals the base models
   may combine poorly (`log_amount`, `user_txn_count_24h`, `user_amount_zscore`,
   `device_fraud_rate`). Missing signals take the fitted mean, so they add nothing.
   Sequence scores are the mean probability over every seed checkpoint.
3. **The sequence model is a setting** (`--sequence-model`, `make ensemble
   SEQUENCE_MODEL=transformer`). The plan names the Transformer, but on the real data
   the GRU scored higher (PR-AUC 0.516 ± 0.009 against 0.462 ± 0.024 over three seeds),
   so the owner chose the GRU as the default on 2026-12-17.
4. **Calibration:** Platt scaling and isotonic regression are both fitted on the meta
   logit; the one with the lower Brier score in time-blocked cross-validation over the
   later half (5 contiguous blocks) is kept and refitted on all of it. Ties go to Platt.
   Both are implemented in `core/ensemble.py` with NumPy only (ADR-0004 keeps
   scikit-learn out of `core`); a test checks isotonic against scikit-learn.
5. **Thresholds and bands.** `block_at` is the calibrated probability that maximises
   expected savings on the later half (every distinct score is tried, plus flagging
   nothing). `review_at` is the threshold that keeps the false positive rate at 1%, the
   analyst-capacity budget used since ADR-0004, or `block_at` if that is lower. So:
   approve below `review_at`, send to review between the two, block at or above
   `block_at`.
6. **The test split is evaluated once.** The run scores test after everything above is
   fixed, writes `reports/final_test.md`, a `(test)` row in the comparison table and a
   guard file `reports/test_evaluation.json`. A second run refuses while the guard exists
   unless `--allow-test-reuse` is passed, which is recorded as the MLflow tag
   `test_reuse=true`.
7. **Artefacts.** The fitted ensemble is one JSON file (`EnsembleSpec`: meta-model
   coefficients, calibrator, bands, costs, the base-model versions and the data version),
   logged under `ensemble/` in the MLflow run and registered as `fraudlens-ensemble`. Its
   calibrated scores on train, validation and test go to `gold/ensemble/teacher_*.parquet`
   for distillation (FL-16).

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Simple average of the two scores | Ignores that the two models differ in strength and scale; a weighted, calibrated stack costs little more. |
| Cross-validated out-of-fold predictions on train for stacking | Would need every base model retrained per fold, including seeds of the GPU models; validation is already out-of-sample for them. |
| LightGBM as the meta-model | Too flexible for the number of frauds in half a validation split; a linear stack on logits is easy to audit. |
| One threshold, block or approve | The playbook asks for a review band; analysts have a fixed capacity, so a second, capacity-based threshold uses it. |
| Isotonic only (or Platt only) | Which one fits better depends on the data; choosing by cross-validated Brier is cheap and recorded. |

## Consequences

- The meta-model, calibration and thresholds each see half of validation, so with about
  1,870 frauds in validation each half has roughly 900; coefficients and thresholds will
  move between runs more than the base models do. The cross-validated Brier scores and
  the late-half metrics are logged so this can be checked.
- The teacher scores on train are in-sample for the base models; FL-16's student learns
  from them knowing that.
- The test number in `reports/final_test.md` is the one to quote. Rerunning after looking
  at it needs the explicit flag, and the run says so.
- Serving (FL-18) loads the spec from the registry and needs both base scores, so the
  ensemble is used offline and as the teacher; the student serves online.
