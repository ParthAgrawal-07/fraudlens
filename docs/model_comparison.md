# Model comparison: LightGBM vs GRU vs Temporal Transformer

These numbers come from the full IEEE-CIS data, run on a Kaggle GPU with the
[GPU notebook](../notebooks/train_on_gpu.ipynb) on 2026-12-16 from commit `4db2a3c`. All
of them are on the validation split; the test split is still untouched (Sprint 4).

Written by `make compare` (FL-14). The tables between the markers are regenerated on every
run; the findings below them are written by hand from those tables.

<!-- BEGIN GENERATED: make compare -->

Data: IEEE-CIS, version `be5409a833af`. Validation split: 56,669 transactions, 1,870 frauds.

### Summary (mean ± standard deviation over seeds)

| Model | Runs | PR-AUC | Recall at 1.0% FPR | CPU latency p50 / p99 (ms) |
|---|---|---|---|---|
| LightGBM | 1 | 0.5889 | 50.2% | 27.66 / 32.54 |
| GRU | 3 | 0.5156 ± 0.0093 | 44.5% ± 0.9% | 1.40 / 2.28 |
| Temporal Transformer | 3 | 0.4618 ± 0.0236 | 39.2% ± 1.8% | 2.06 / 2.53 |

### Every run

| Run | Source | PR-AUC | Recall at 1.0% FPR | ROC-AUC | Brier |
|---|---|---|---|---|---|
| lightgbm | `fraudlens-lgbm v1` | 0.5889 | 50.2% | 0.9266 | 0.0197 |
| temporal-transformer-seed42 | `temporal-transformer-seed42.pt` | 0.4849 | 40.7% | 0.8837 | 0.0283 |
| temporal-transformer-seed43 | `temporal-transformer-seed43.pt` | 0.4629 | 39.5% | 0.8767 | 0.0286 |
| temporal-transformer-seed44 | `temporal-transformer-seed44.pt` | 0.4377 | 37.3% | 0.8722 | 0.0320 |
| gru-seed42 | `gru-seed42.pt` | 0.5072 | 43.5% | 0.8809 | 0.0268 |
| gru-seed43 | `gru-seed43.pt` | 0.5256 | 45.2% | 0.8748 | 0.0254 |
| gru-seed44 | `gru-seed44.pt` | 0.5138 | 44.8% | 0.8736 | 0.0258 |

### PR-AUC by user history length (earlier transactions)

| Band | Rows | Frauds | LightGBM | GRU | Temporal Transformer |
|---|---|---|---|---|---|
| 0 | 16,997 | 511 | 0.5273 | 0.4935 | 0.4812 |
| 1-5 | 22,271 | 773 | 0.5337 | 0.4467 | 0.4677 |
| 6-20 | 14,017 | 427 | 0.6849 | 0.5912 | 0.4220 |
| 21+ | 3,384 | 159 | 0.8986 | 0.6832 | 0.4867 |

### PR-AUC by amount band

| Band | Rows | Frauds | LightGBM | GRU | Temporal Transformer |
|---|---|---|---|---|---|
| under $50 | 18,319 | 682 | 0.6864 | 0.6179 | 0.5762 |
| $50 to $200 | 28,716 | 799 | 0.5240 | 0.4550 | 0.3893 |
| $200 to $1,000 | 8,819 | 369 | 0.5529 | 0.4720 | 0.4172 |
| $1,000 and over | 815 | 20 | 0.2442 | 0.1668 | 0.0764 |

Slices with no fraud (or only fraud) have no PR-AUC (n/a). Sequence-model slice values are the mean over seeds. Latency is one transaction at a time on one CPU thread, after 20 warm-up calls; for the sequence models it includes gathering the stored history, for LightGBM encoding the stored feature row.

<!-- END GENERATED: make compare -->

## Findings (IEEE-CIS run, 2026-12-16)

Every run is listed above; none was left out. Data version `be5409a833af`: 438,125
training and 56,669 validation transactions, 1,870 of them fraud (3.3%). Each sequence
model trained on the GPU for up to 20 epochs with early stopping (patience 3). LightGBM was
tuned with 50 Optuna trials on 4 rolling folds of the training split (best mean fold PR-AUC
0.595, 1,467 boosting rounds) and refitted on all of it. Latency was measured on Kaggle's
CPU, which is slower than the laptop used for the fixture run, so compare latencies only
within this table. The training runs, histories and LightGBM trials are kept in
[reports/runs/2026-12-16-ieee-cis](../reports/runs/2026-12-16-ieee-cis/).

1. **LightGBM is the best model, and the gap is larger than the noise.** Its PR-AUC is
   0.589 against 0.516 for the GRU and 0.462 for the Transformer. At 1% FPR it catches
   50.2% of frauds against 44.5% and 39.2%, and its expected saving there (ADR-0004) is
   117,563 against 95,198 to 103,454 for the GRU seeds and 81,965 to 91,985 for the
   Transformer seeds. The GRU's spread over seeds is 0.009, so a 0.07 gap is not seed
   luck. LightGBM has a single run, so its own spread over seeds is not measured.
2. **The GRU beats the Transformer on every metric and is steadier.** Its best seed
   reaches 0.526 against 0.485, and its spread over seeds is 0.009 against 0.024. This
   reverses the fixture run. The Transformer's runs stopped early: seed 44 after 6 epochs
   (best at epoch 3), seed 43 after 11 and seed 42 after 17. Its validation PR-AUC levels
   off and wobbles, and a patience of 3 ends the run. One GRU seed (43) was still improving
   when it reached the 20-epoch limit (best at epoch 18), so the GRU may gain from more
   epochs.
3. **The sequence models do not win on long histories, where they should.** LightGBM's
   PR-AUC rises with history length, from 0.53 for transactions with no earlier ones to
   0.90 with 21 or more. The GRU rises too, from 0.49 to 0.68, but is behind LightGBM in
   every band. The Transformer stays between 0.42 and 0.49 and is the weakest of the three
   from 6 earlier transactions on, so it is not making use of long histories. LightGBM sees
   a user's history through the point-in-time features (ADR-0005), and on this data those
   summaries work better than what either sequence model learns. The 21+ band has 159
   frauds: enough for the ranking, not for the second decimal.
4. **Large amounts are the weak spot for every model.** For $1,000 and over, PR-AUC is
   0.24 for LightGBM, 0.17 for the GRU and 0.08 for the Transformer, on 815 rows with 20
   frauds. This slice matters most for loss, and 20 frauds are too few to tune for, so it
   needs the test split or more data before any claim.
5. **LightGBM is the slowest to serve; both sequence models are fast.** On one CPU
   thread, one transaction at a time, LightGBM takes 27.7 ms at the median and 32.5 ms at
   p99, the GRU 1.4 and 2.3 ms, the Transformer 2.1 and 2.5 ms. The fixture run traced most
   of LightGBM's time to building a one-row Polars frame rather than to the trees, so the
   FL-18 scoring API should encode features without a DataFrame. That split has not been
   measured again on this data.
6. **LightGBM's scores are close to calibrated from 0.5 up and too low below it.** On
   validation, rows scored 0.1 to 0.2 (mean 0.14) are fraud 22.7% of the time, and rows
   under 0.1 (mean 0.005) 1.4% of the time; from 0.5 up, the fraud rate stays within about
   0.1 of the score. Brier score: 0.020 for LightGBM, 0.025 to 0.027 for the GRU and 0.028
   to 0.032 for the Transformer. Scores need a calibration step (FL-15) before they are
   read as probabilities.

## What this means and what is still open

- LightGBM is the strongest single model. FL-15 plans to stack it with the Transformer;
  on this data the GRU is the stronger and steadier sequence model, so it is the better
  partner to try first. The Transformer would need more than these settings (longer
  training, a larger patience or a different history encoding) to catch up.
- Still to measure: LightGBM over more than one seed, the logistic regression baseline on
  this data version (`make train-lr`; not run on Kaggle), the slow behavioural tests on
  the registered model (`make test-slow`), and the test split (Sprint 4).
