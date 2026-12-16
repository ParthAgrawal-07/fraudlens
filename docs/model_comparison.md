# Model comparison: LightGBM vs GRU vs Temporal Transformer

> **These numbers come from the 2,000-row synthetic fixture, not from IEEE-CIS.** The
> validation split has 205 rows and 7 frauds, so one fraud ranked differently moves PR-AUC
> by several points. They show that the comparison runs end to end and what it reports;
> they say nothing about which model is better. Run the
> [GPU notebook](../notebooks/train_on_gpu.ipynb) on the full data, then `make compare`,
> and rewrite the findings below from those tables.

Written by `make compare` (FL-14). The tables between the markers are regenerated on every
run; the findings below them are written by hand from those tables.

<!-- BEGIN GENERATED: make compare -->

Data: synthetic fixture (2,000 rows), not real data, version `9cf814737c51`. Validation split: 205 transactions, 7 frauds.

### Summary (mean ± standard deviation over seeds)

| Model | Runs | PR-AUC | Recall at 1.0% FPR | CPU latency p50 / p99 (ms) |
|---|---|---|---|---|
| LightGBM | 1 | 0.1300 | 14.3% | 9.71 / 13.21 |
| GRU | 3 | 0.0508 ± 0.0197 | 0.0% ± 0.0% | 0.60 / 0.82 |
| Temporal Transformer | 3 | 0.0597 ± 0.0056 | 0.0% ± 0.0% | 0.73 / 0.87 |

### Every run

| Run | Source | PR-AUC | Recall at 1.0% FPR | ROC-AUC | Brier |
|---|---|---|---|---|---|
| lightgbm | `fraudlens-lgbm v1` | 0.1300 | 14.3% | 0.6833 | 0.0332 |
| temporal-transformer-seed42 | `temporal-transformer-seed42.pt` | 0.0656 | 0.0% | 0.6385 | 0.0442 |
| temporal-transformer-seed43 | `temporal-transformer-seed43.pt` | 0.0545 | 0.0% | 0.6342 | 0.0463 |
| temporal-transformer-seed44 | `temporal-transformer-seed44.pt` | 0.0589 | 0.0% | 0.6681 | 0.0449 |
| gru-seed42 | `gru-seed42.pt` | 0.0732 | 0.0% | 0.6140 | 0.0475 |
| gru-seed43 | `gru-seed43.pt` | 0.0428 | 0.0% | 0.5498 | 0.0499 |
| gru-seed44 | `gru-seed44.pt` | 0.0365 | 0.0% | 0.4971 | 0.1119 |

### PR-AUC by user history length (earlier transactions)

| Band | Rows | Frauds | LightGBM | GRU | Temporal Transformer |
|---|---|---|---|---|---|
| 0 | 3 | 0 | n/a | n/a | n/a |
| 1-5 | 73 | 3 | 0.2001 | 0.1067 | 0.0565 |
| 6-20 | 129 | 4 | 0.0904 | 0.0468 | 0.1120 |
| 21+ | 0 | 0 | n/a | n/a | n/a |

### PR-AUC by amount band

| Band | Rows | Frauds | LightGBM | GRU | Temporal Transformer |
|---|---|---|---|---|---|
| under $50 | 110 | 3 | 0.0970 | 0.0674 | 0.0625 |
| $50 to $200 | 88 | 4 | 0.1912 | 0.0626 | 0.0936 |
| $200 to $1,000 | 7 | 0 | n/a | n/a | n/a |
| $1,000 and over | 0 | 0 | n/a | n/a | n/a |

Slices with no fraud (or only fraud) have no PR-AUC (n/a). Sequence-model slice values are the mean over seeds. Latency is one transaction at a time on one CPU thread, after 20 warm-up calls; for the sequence models it includes gathering the stored history, for LightGBM encoding the stored feature row.

<!-- END GENERATED: make compare -->

## Findings (fixture run, 2026-12-15)

Every run is listed above; none was left out. LightGBM was tuned with 30 Optuna trials and
each sequence model trained for up to 20 epochs with early stopping, all on CPU.

1. **LightGBM leads on the fixture, but the gap is not evidence.** Its PR-AUC is 0.130
   against 0.060 for the Transformer and 0.051 for the GRU. With 7 frauds in validation,
   a difference this size can come from where two or three frauds are ranked.
2. **Neither sequence model catches a fraud at 1% FPR.** At that rate only about two
   legitimate rows may be flagged, and LightGBM catches 1 of the 7 frauds there. This is
   the operating point the business cares about, so it is the first number to check on the
   real data.
3. **The GRU is unstable across seeds; the Transformer much less so.** GRU PR-AUC ranges
   from 0.037 to 0.073, and two of its three seeds stopped improving after the first epoch.
   The Transformer ranges from 0.055 to 0.066. Reporting one seed would have flattered
   either model, which is why all three are reported.
4. **Where the Transformer does not help:** for users with 1 to 5 earlier transactions it
   is the weakest of the three (PR-AUC 0.057 against 0.200 for LightGBM). It is ahead only
   for users with 6 to 20 earlier transactions (0.112 against 0.090), on 4 frauds. No
   fixture user has 21 or more earlier transactions, so the 21+ band, where a sequence
   model should gain most, cannot be judged here.
5. **Both sequence models are fast enough to serve one transaction at a time.** On one CPU
   thread they take under 1 ms at the median and under 1 ms at p99 (history gather
   included). LightGBM takes about 10 ms, almost all of it building and encoding a one-row
   Polars frame rather than walking the trees, so FL-16's serving path should encode
   features without a DataFrame.

## Before these findings can be trusted

- Train on the full IEEE-CIS data with the GPU notebook (three seeds per sequence model)
  and register a LightGBM tuned with the default 50 trials on the same splits.
- Run `make compare` and replace the findings above. Keep every run in the table.
- Check the 21+ history band and the $1,000 and over band, which are empty on the fixture.
