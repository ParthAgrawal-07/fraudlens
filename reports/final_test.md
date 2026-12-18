# Final model on the test split

Written by `make ensemble` (FL-15), MLflow run `a3bffe698a7c4a848ce3485552859269`, data version `7c985bfa01bf`. The test split is evaluated once; `test_evaluation.json` records when.

## Later half of validation (calibration and threshold rows)

| Model | PR-AUC | Recall at 1% FPR | Brier | Savings at 1% FPR |
|---|---|---|---|---|
| lightgbm | 0.6084 | 52.8% | 0.0180 | 53,357 |
| gru | 0.5627 | 49.7% | 0.0242 | 49,168 |
| ensemble | 0.6185 | 52.9% | 0.0177 | 54,714 |

Meta-model weights (standardised inputs): `lgbm_score` +1.251, `sequence_score` +0.583; intercept -4.824.
Calibration: **platt**, chosen by time-blocked 5-fold Brier score (platt 0.01778, isotonic 0.01789).
Threshold: block at **0.0283** (largest expected savings, 86,707 on these rows); review from **0.0283** (the 1%-FPR threshold, or the block threshold if that is lower).

## Test split (reported once)

| Metric | Value |
|---|---|
| Rows / frauds | 57,175 / 2,146 |
| PR-AUC | 0.5558 |
| Recall at 1% FPR | 46.4% |
| ROC-AUC | 0.9183 |
| Brier | 0.0233 |
| At the block threshold: recall / FPR | 81.7% / 14.11% |
| At the block threshold: expected savings | 246,786 of 331,656 fraud amount |
