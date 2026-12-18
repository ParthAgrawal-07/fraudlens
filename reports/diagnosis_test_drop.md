# Diagnosis: test PR-AUC against validation

## 1. Scores by period

Each score cell is PR-AUC / ROC-AUC. If LightGBM alone falls as much as the ensemble,
the cause is in the data or features; if only the ensemble or GRU falls, it is the
stacking or the sequence model. The last column is the share of legitimate rows at or
above the block threshold 0.0294.

| Period | Rows | Frauds | Rate | LightGBM | GRU | Ensemble | Ens. recall @1% FPR | Ens. Brier | Mean ens. score | Legit >= block |
|---|---|---|---|---|---|---|---|---|---|---|
| val, first half (meta-model fit) | 28,334 | 972 | 3.43% | 0.571 / 0.929 | 0.541 / 0.904 | 0.591 / 0.936 | 51.5% | 0.0203 | 0.0311 | 11.4% |
| val, later half (calibration) | 28,335 | 898 | 3.17% | 0.608 / 0.925 | 0.563 / 0.889 | 0.617 / 0.930 | 52.9% | 0.0177 | 0.0317 | 12.5% |
| test | 57,175 | 2,146 | 3.75% | 0.535 / 0.911 | 0.514 / 0.881 | 0.320 / 0.906 | 24.2% | 0.0328 | 0.0463 | 15.3% |
| val week 1 | 17,990 | 610 | 3.39% | 0.566 / 0.928 | 0.536 / 0.906 | 0.588 / 0.935 | 53.0% | 0.0200 | 0.0306 | 11.3% |
| val week 2 | 18,609 | 594 | 3.19% | 0.525 / 0.920 | 0.503 / 0.887 | 0.546 / 0.929 | 45.3% | 0.0203 | 0.0311 | 12.7% |
| val week 3 | 20,070 | 666 | 3.32% | 0.662 / 0.931 | 0.607 / 0.898 | 0.667 / 0.935 | 57.1% | 0.0170 | 0.0323 | 11.9% |
| test week 1 | 19,482 | 666 | 3.42% | 0.484 / 0.902 | 0.436 / 0.868 | 0.470 / 0.909 | 34.5% | 0.0244 | 0.0354 | 15.1% |
| test week 2 | 19,941 | 733 | 3.68% | 0.564 / 0.914 | 0.537 / 0.891 | 0.213 / 0.888 | 0.0% | 0.0485 | 0.0638 | 17.0% |
| test week 3 | 17,752 | 747 | 4.21% | 0.553 / 0.916 | 0.560 / 0.882 | 0.579 / 0.921 | 52.7% | 0.0244 | 0.0386 | 13.6% |

## 2. Feature drift

PSI above 0.1 is a notable shift, above 0.25 a large one. 'Trend with day' is the rank
correlation of the feature with the transaction day inside train: a column near +1 or
-1 encodes the calendar date, so a model can learn thresholds that only hold for the
training months.

| Feature | PSI val->test | PSI train->test | Trend with day (train) | Median train | Median val | Median test |
|---|---|---|---|---|---|---|
| `device_fraud_rate` | 1.484 | 1.618 | +0.36 | 0.03422 | 0.06212 | 0.06437 |
| `product_fraud_rate` | 1.165 | 5.982 | +0.16 | 0.01686 | 0.01779 | 0.01777 |
| `d13` | 0.202 | 0.129 | +0.01 | 0 | 0 | 0 |
| `d8` | 0.195 | 0.171 | -0.10 | 41.25 | 48.12 | 26.67 |
| `d6` | 0.171 | 0.201 | +0.03 | 0 | 0 | 2 |
| `d7` | 0.150 | 0.072 | -0.02 | 0 | 1 | 0 |
| `d14` | 0.127 | 0.162 | +0.03 | 0 | 0 | 0 |
| `user_seconds_since_last` | 0.034 | 0.057 | +0.22 | 9.678e+04 | 4.41e+05 | 2.553e+05 |
| `d3` | 0.030 | 0.011 | +0.01 | 8 | 9 | 7 |
| `c8` | 0.017 | 0.007 | -0.13 | 0 | 0 | 0 |
| `c10` | 0.017 | 0.007 | -0.13 | 0 | 0 | 0 |
| `c4` | 0.016 | 0.003 | -0.11 | 0 | 0 | 0 |
| `user_amount_sum_7d` | 0.016 | 0.002 | -0.00 | 0 | 0 | 0 |
| `d5` | 0.016 | 0.004 | +0.01 | 9 | 12 | 9 |
| `user_txn_count_7d` | 0.015 | 0.002 | -0.00 | 0 | 0 | 0 |
| `user_txn_count_1h` | 0.014 | 0.002 | -0.01 | 0 | 0 | 0 |
| `user_txn_count_24h` | 0.014 | 0.000 | -0.03 | 0 | 0 | 0 |
| `user_amount_sum_1h` | 0.014 | 0.003 | -0.01 | 0 | 0 | 0 |
| `user_amount_sum_24h` | 0.013 | 0.000 | -0.03 | 0 | 0 | 0 |
| `d9` | 0.013 | 0.072 | -0.03 | 0.6667 | 0.6667 | 0.625 |
| `c5` | 0.013 | 0.000 | +0.07 | 0 | 0 | 0 |
| `d12` | 0.012 | 0.046 | +0.04 | 0 | 0 | 0 |
| `card2` | 0.012 | 0.017 | -0.03 | 361 | 360 | 361 |
| `c9` | 0.011 | 0.044 | +0.16 | 1 | 1 | 1 |
| `d10` | 0.010 | 0.037 | -0.00 | 10 | 32 | 33 |
| `card5` | 0.009 | 0.015 | -0.02 | 226 | 226 | 226 |
| `card1` | 0.009 | 0.009 | +0.00 | 9633 | 9766 | 1.006e+04 |
| `c13` | 0.009 | 0.022 | +0.08 | 2 | 4 | 3 |
| `d2` | 0.008 | 0.026 | -0.00 | 97 | 105 | 91 |
| `c6` | 0.007 | 0.010 | +0.05 | 1 | 1 | 1 |

## 3. Can a model tell validation from test?

A classifier trained to separate validation rows from test rows. AUC near 0.5 means
the two periods look alike; near 1.0 means some inputs give the period away. The run
is repeated with D columns turned into dates (`day - d`), for the columns where that
drifts less from train to validation: none.

**raw inputs**: AUC 0.926. Top inputs by gain: `product_fraud_rate` 55%, `device_fraud_rate` 13%, `d15` 6%, `d11` 2%, `d10` 2%, `c4` 2%, `d4` 1%, `card5` 1%.

**D columns as dates**: AUC 0.926. Top inputs by gain: `product_fraud_rate` 55%, `device_fraud_rate` 13%, `d15` 6%, `d11` 2%, `d10` 2%, `c4` 2%, `d4` 1%, `card5` 1%.

**raw inputs without c and d columns**: AUC 0.905. Top inputs by gain: `product_fraud_rate` 64%, `device_fraud_rate` 17%, `card5` 2%, `card1` 2%, `amount` 2%, `user_seconds_since_last` 2%, `addr1` 2%, `card2` 2%.

## 4. Quick refit: raw vs date-normalised D columns

Two default LightGBM models on the numeric inputs only (no tuning, no categoricals),
trained on train. Only the gap between validation and test matters here, not the level.

| Variant | Val PR-AUC | Test PR-AUC | Test / val |
|---|---|---|---|
| raw D columns | 0.547 | 0.506 | 0.92 |
| chosen D columns as dates (day - d) | 0.547 | 0.506 | 0.92 |
| no c or d columns | 0.288 | 0.243 | 0.84 |

