# Point-in-time features (FL-7)

One set of `FeatureSpec` definitions, two engines. Decisions: [ADR-0005](../adr/0005-point-in-time-features.md).

```mermaid
flowchart LR
    D[core/features/definitions.py<br/>FEATURE_SPECS] --> OFF[offline.compute_features<br/>Polars over Parquet]
    D --> ON[online.OnlineFeatureEngine<br/>Redis, FL-17]
    S[silver/transactions.parquet] --> OFF
    OFF --> J[join by transaction_id<br/>with gold train / val / test]
    J --> F[gold/features_train / val / test.parquet]
    F --> LR[make train-lr]
    F --> GBM[make train-lgbm]
    EV[scoring request] --> ON --> API[scoring API]
```

What each row at time `t` may read:

```mermaid
flowchart LR
    P[rows with event_time before t] -->|counts, sums, z-score,<br/>time since last, new flags| X[features of the row at t]
    L[labels with event_time + label_delay before t] -->|smoothed fraud rates| X
    N[rows at t or later] -. never .-> X
```

| Feature | Entity | Aggregation | Window |
|---|---|---|---|
| `user_txn_count_1h`, `_24h`, `_7d` | card (`user_key`) | count of earlier transactions | 1 h, 24 h, 7 d |
| `user_amount_sum_1h`, `_24h`, `_7d` | card | sum of earlier amounts | 1 h, 24 h, 7 d |
| `user_amount_zscore` | card | amount vs mean and std of all earlier amounts | all history |
| `user_seconds_since_last` | card | seconds since the latest earlier transaction | all history |
| `device_fraud_rate` | device | smoothed fraud rate from known labels | all history |
| `product_fraud_rate` | product + card type | smoothed fraud rate from known labels | all history |
| `new_device`, `new_address` | card | first time this device or address is seen for the card | all history |
