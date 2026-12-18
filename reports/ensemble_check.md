# Ensemble rolling check (validation only)

Written by `make ensemble-check` (ADR-0014). Each fold fits the meta-model on the
earlier blocks of validation and scores the next block; the test split is not read.

## PR-AUC per scored block

| Fold | Rows | Frauds | lightgbm | sequence | meta: two scores | meta: scores + signals |
|---|---|---|---|---|---|---|
| 1 | 13,047 | 494 | 0.5651 | 0.5396 | 0.5841 | 0.5791 |
| 2 | 13,639 | 378 | 0.4730 | 0.4481 | 0.4877 | 0.4878 |
| 3 | 16,974 | 587 | 0.6833 | 0.6238 | 0.6886 | 0.6870 |
| mean | | | **0.5738** | **0.5372** | **0.5868** | **0.5846** |

## Recall at 1% FPR per scored block

| Fold | lightgbm | sequence | meta: two scores | meta: scores + signals |
|---|---|---|---|---|
| 1 | 46.0% | 43.9% | 49.2% | 48.0% |
| 2 | 43.1% | 41.0% | 42.3% | 42.6% |
| 3 | 59.1% | 53.8% | 58.4% | 58.4% |

## How far the signals were extrapolated

Largest |standardised value| of each signal in the scored block, using the mean and
spread of the blocks the meta-model was fitted on. Values far above 10 mean the
meta-model read inputs well outside anything it was fitted on.

| Fold | `log_amount` | `user_txn_count_24h` | `user_amount_zscore` | `device_fraud_rate` |
|---|---|---|---|---|
| 1 | 4.4 | 12.9 | 5.1 | 12.2 |
| 2 | 4.3 | 13.3 | 73.8 | 12.4 |
| 3 | 4.3 | 15.7 | 4.3 | 12.8 |

Mean PR-AUC gain from adding the signals: **-0.0022**. ADR-0014 keeps the two-score
meta-model unless the signals add more than 0.01 and their extrapolation is bounded.
