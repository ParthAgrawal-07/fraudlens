# IEEE-CIS run, 2026-12-16

The small outputs of the first full-data run: the [GPU notebook](../../../notebooks/train_on_gpu.ipynb)
on Kaggle, from commit `4db2a3c`, data version `be5409a833af`. The findings are in
[docs/model_comparison.md](../../../docs/model_comparison.md).

| File | What it is |
|---|---|
| `comparison.json` | Everything `make compare` scored: every run, the summary over seeds, the history and amount slices and the latencies |
| `training_runs.csv` | One row per training run from MLflow: epochs, best epoch, training time and validation metrics at 1% FPR |
| `histories/*.json` | Per-epoch training loss, validation PR-AUC, learning rate and seconds for each GRU and Transformer seed |
| `lightgbm_optuna_trials.csv` | The 50 Optuna trials: parameters and mean fold PR-AUC |
| `lightgbm_best_params.json`, `lightgbm_config.json` | The chosen parameters and the search settings |
| `lightgbm_calibration_val.json` | Fraud rate against mean score in ten score bins on validation |
| `sequences_metadata.json` | Sequence store settings, vocabulary sizes and split sizes |

How long it took: the six sequence models trained on the GPU in about 35 minutes in all
(23 to 27 seconds an epoch), and the LightGBM search with its refit took about 4 hours 50
minutes on 4 CPU threads.

Not kept in git: the checkpoints (about 0.2 MB per GRU and 0.4 MB per Transformer seed),
the LightGBM booster (32 MB) and the MLflow database. They are in the results zip from
the Kaggle run. The validation PR-AUC in `training_runs.csv` is the trainer's own figure
on the GPU, with mixed precision; `comparison.json` scores the same checkpoints on the
CPU, so the two differ in the fourth decimal.
