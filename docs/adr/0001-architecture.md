# ADR-0001: Hexagonal architecture with one feature module shared by training and serving

- Status: accepted
- Date: 2026-12-15
- Story: FL-2

## Context

FraudLens has two paths that must agree exactly: an offline path that builds features from
months of history and trains models, and an online path that scores one transaction in under
50 ms. The most common way such systems fail is training-serving skew: the same feature is
written twice (once in SQL or pandas for training, once in service code for serving), the two
drift apart, and the model silently sees different inputs in production.

The project also mixes fast-moving infrastructure (FastAPI, Redis, MLflow, ONNX Runtime,
Render) with logic that should outlive any of them (features, splits, metrics, scoring rules).

## Decision

1. **Hexagonal (ports and adapters).** `src/fraudlens/core` holds the domain logic: features,
   splits, evaluation, scoring rules and the model interfaces. It never imports FastAPI, Redis,
   MLflow, ONNX Runtime or any outer package.
2. **Ports are Protocols.** `fraudlens.core.ports` defines `Clock`, `MetricsSink`, `Model`
   (`predict_proba`), `FeatureStore` and `ModelRegistry` as `typing.Protocol`s. FL-1 created
   `core/ports/` as a package (one module per port family) that re-exports every port, so
   `from fraudlens.core.ports import Model` is the one import path the rules refer to as
   `core/ports.py`.
3. **Adapters** live in `src/fraudlens/adapters/<name>` and implement ports for real
   infrastructure. **Driving adapters** (`api/` for HTTP, `training/` for CLI commands) call the
   core. **Wiring** happens only in `src/fraudlens/bootstrap.py`.
4. **One feature module.** `core/features` declares each feature once as a `FeatureSpec`. An
   offline engine evaluates the specs with Polars over Parquet; an online engine evaluates the
   same specs against Redis state. A skew test (FL-17) replays history through both and
   compares row by row.
5. **Enforced, not hoped for.** `make arch` runs import-linter with three contracts (core is
   framework-free; core does not import outer layers; adapters do not import driving layers).
   It is part of `make check`, so a violation fails CI.
6. **Experiment tracking stays local.** MLflow 3.x refuses the plain `./mlruns` file store
   unless an opt-out flag is set, because that backend is in maintenance mode. FraudLens uses
   MLflow's supported SQLite backend in the same folder (`mlruns/mlflow.db`, artifacts in
   `mlruns/artifacts`): still a local file, no server, git-ignored.

```mermaid
flowchart LR
    subgraph driving["Driving adapters"]
        API["api/<br/>FastAPI /v1/score"]
        CLI["training/<br/>make data, splits, train, eval"]
    end
    subgraph core["core (pure Python, numpy, polars, pandera)"]
        FEAT["features/<br/>FeatureSpec list"]
        SPLIT["splits"]
        EVAL["evaluation"]
        SCORE["scoring rules"]
        PORTS{{"ports<br/>Clock · MetricsSink · Model<br/>FeatureStore · ModelRegistry"}}
    end
    subgraph driven["Driven adapters"]
        MLF["mlflow_sink<br/>(MLflow)"]
        RED["redis_features<br/>(Redis)"]
        ONNX["onnx_model<br/>(ONNX Runtime)"]
        KAG["kaggle download"]
    end
    BOOT["bootstrap.py<br/>composition root"]
    API --> core
    CLI --> core
    PORTS -. implemented by .-> MLF
    PORTS -. implemented by .-> RED
    PORTS -. implemented by .-> ONNX
    BOOT --> driving
    BOOT --> driven
```

The shared feature module prevents skew by construction:

```mermaid
flowchart TB
    SPEC["core/features/definitions.py<br/>FeatureSpec: name, entity, window, aggregation, dtype"]
    subgraph offline["Offline (training)"]
        PQ[("Parquet<br/>silver/gold")] --> OFF["OfflineEngine<br/>Polars, strictly-before windows"] --> TRAIN["training sets"]
    end
    subgraph online["Online (serving)"]
        TX["transaction"] --> ON["RedisOnlineFeatureEngine<br/>sorted sets, hashes"] --> SCORE["/v1/score"]
    end
    SPEC --> OFF
    SPEC --> ON
    OFF <-. "skew test: equal within 1e-6" .-> ON
```

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Feature store such as Feast | Solves the same skew problem with a registry, offline store and online store, but adds a service, a second schema language and an operational surface far larger than one developer's project needs. The point-in-time logic would also be hidden inside Feast, when understanding and testing it is part of the goal. ADR-0005 revisits this when FL-7 builds the module. |
| Separate SQL (or pandas) features for training and Python for serving | The classic source of skew: two implementations to keep equal by hand. Rejected. |
| Layered "service/repository" structure without ports | Easier at first, but framework types leak into domain code and tests need real infrastructure. Ports let unit tests use fakes and run in seconds on CPU. |
| One flat package | Fine for a prototype, but nothing would stop `core` importing Redis; the import contracts need package boundaries to check. |

## Consequences

- Core logic is unit-tested with fakes and synthetic fixtures; no Redis, MLflow or model server
  is needed for `make check`.
- Every new infrastructure dependency needs a port and an adapter, which is slightly more code.
- Feature logic changes in exactly one place; the skew test (FL-17) is the guard that keeps
  this true.
- If import-linter starts failing often, that is a sign a port is missing, not a reason to
  loosen the contract.
