# Final model on the test split

Written by `make ensemble` (FL-15), MLflow run `1decae5c5359470f978ef2d7c515f552`, data version `7c985bfa01bf`. The test split is evaluated once; `test_evaluation.json` records when.

## Later half of validation (calibration and threshold rows)

| Model | PR-AUC | Recall at 1% FPR | Brier | Savings at 1% FPR |
|---|---|---|---|---|
| lightgbm | 0.6084 | 52.8% | 0.0180 | 53,357 |
| gru | 0.5627 | 49.7% | 0.0242 | 49,168 |
| ensemble | 0.6170 | 52.9% | 0.0177 | 56,138 |

Meta-model weights (standardised inputs): `lgbm_score` +1.245, `sequence_score` +0.584, `log_amount` +0.081, `user_txn_count_24h` +0.042, `user_amount_zscore` +0.009, `device_fraud_rate` -0.079; intercept -4.836.
Calibration: **platt**, chosen by time-blocked 5-fold Brier score (platt 0.01783, isotonic 0.01795).
Threshold: block at **0.0294** (largest expected savings, 87,564 on these rows); review from **0.0294** (the 1%-FPR threshold, or the block threshold if that is lower).

## Test split (reported once)

| Metric | Value |
|---|---|
| Rows / frauds | 57,175 / 2,146 |
| PR-AUC | 0.3201 |
| Recall at 1% FPR | 24.2% |
| ROC-AUC | 0.9055 |
| Brier | 0.0328 |
| At the block threshold: recall / FPR | 81.8% / 15.32% |
| At the block threshold: expected savings | 246,455 of 331,656 fraud amount |
