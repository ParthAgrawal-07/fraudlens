# Architecture overview

This page shows FraudLens at three levels. Decisions and their reasons live in the ADRs in
[`docs/adr`](../adr); this page is the map.

## System context

```mermaid
flowchart LR
    PAY["Payments service<br/>(caller)"] -- "POST /v1/score, /v1/labels" --> FL["FraudLens<br/>scoring API"]
    ANALYST["Fraud analyst"] -- "reads reasons and reports" --> FL
    FL -- "online features" --> REDIS[("Redis / Render Key Value")]
    FL -- "metrics" --> PROM["Prometheus + Grafana"]
    DEV["Developer<br/>make targets"] -- "train, evaluate, register" --> MLF[("MLflow<br/>local SQLite store")]
    DEV -- "make data (Kaggle API)" --> KAGGLE["Kaggle: IEEE-CIS<br/>(PaySim fallback)"]
    MLF -- "registered model" --> FL
```

## Delivery order

| Sprint | What exists afterwards |
|---|---|
| 1 | Scaffold and CI; rules and ADR process; versioned data (bronze, silver, `data/VERSION`); time-based splits with leakage tests; one evaluation harness |
| 2 | Logistic regression and tuned LightGBM on point-in-time features; SHAP reasons; behavioural tests |
| 3 | Sequence dataset; Temporal Transformer from scratch; GRU baseline; honest comparison |
| 4 | Calibrated ensemble; distilled ONNX student; Redis features with a skew test; `/v1/score` under 50 ms p99 |
| 5 | Replay with drift injection; drift detection; retrain with shadow and A/B; Render deployment |
| 6 | v2 optimizations measured against v1; launch material |

## Package layout

See [ADR-0001](../adr/0001-architecture.md) for the hexagonal layout and the component diagram.
