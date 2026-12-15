# ADR-0006: Gradient-boosted trees (LightGBM) tuned with Optuna on rolling time folds

- Status: accepted
- Date: 2026-12-15
- Story: FL-8

## Context

The FL-6 logistic regression is the baseline. Fraud on IEEE-CIS is tabular: a few hundred
numeric and categorical columns, many of them missing, with interactions (a new device on
a card that just made several purchases) that a linear model cannot express without hand
built crosses. The model has to be explainable per transaction (FL-9), fast enough to score
online (FL-16, FL-17), and tuned without peeking at the validation or test splits.

## Decision

1. **LightGBM** as the main tabular model. Missing values and pandas categoricals are
   handled natively, so there is no imputation step to keep in sync with serving. The
   category levels seen in training are stored as `feature_schema.json` next to the
   booster; a level not seen in training scores as missing.
2. **Imbalance** is a tuned choice, `class_weight` in {none, sqrt, balanced}, turned into
   `scale_pos_weight` = 1, sqrt(neg/pos) or neg/pos for each dataset. Up-weighting helps
   recall but distorts probabilities, so the tuner decides on PR-AUC rather than us.
3. **Optuna TPE** search (50 trials by default, seeded) over `num_leaves`,
   `learning_rate`, `min_child_samples`, `feature_fraction`, `bagging_fraction`,
   `lambda_l1` and `lambda_l2`.
4. **Objective: mean PR-AUC over rolling time folds of the training split**
   (`rolling_cv_folds`, 4 expanding windows with a 7-day gap, ADR-0003). Each fold trains
   with early stopping on its own validation block's average precision. Folds without a
   fraud case are skipped. The validation split is never seen during tuning.
5. **Refit** the best parameters on the whole training split for the mean number of rounds
   early stopping chose across folds, then evaluate once on validation through the FL-5
   harness and append the comparison row. Test stays untouched until Sprint 4.
6. **Tracking**: every trial is a nested MLflow run under the training run; the trial
   table, best parameters and config are artifacts of the training run, and an Optuna
   storage can be given with `--study-storage`. The booster is registered as
   `fraudlens-lgbm` with its data version as a model-version tag; `MlflowModelRegistry`
   loads it by version number, `latest` or an alias such as `champion`.
7. **Determinism**: `deterministic=True`, `force_col_wise=True`, a fixed thread count and
   the project seed for LightGBM and the sampler, so one machine reproduces a run.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| XGBoost or CatBoost | Comparable accuracy. LightGBM is faster on wide sparse data, reads pandas categoricals directly and has TreeSHAP contributions built in; CatBoost's ordered target statistics duplicate what FL-7 already does point-in-time. |
| Deep model first | Sprint 3 builds the Transformer and GRU on transaction sequences and compares them against this model. Trees are the strong, cheap tabular baseline to beat. |
| Random K-fold or a single holdout for tuning | Random folds leak the future into training; one holdout gives a noisy objective. Expanding windows mirror deployment. |
| Grid or random search | TPE finds good regions in far fewer trials for the same budget. |
| Early stopping on the validation split | Would make validation part of training; the reported number would be optimistic. |

## Consequences

- Tuning cost is `n_trials x n_folds` boosters; on the full data this is the slow part of
  `make train-lgbm`. `N_TRIALS` makes it adjustable, and CI runs 3 trials on the fixture.
- The number of rounds for the refit is an average from smaller folds, a common and
  slightly conservative choice; the refit has more data than any fold.
- Probabilities from up-weighted models are not calibrated. Calibration is reported per run
  (`calibration_val.json`) and revisited before thresholds are set for serving.
