# Data pipeline (FL-3)

`make data` turns the Kaggle download into one validated, versioned table that every later
story reads. `make data-fixture` runs the same code on 2,000 synthetic rows, which is what
tests and CI use. Decisions and limits are in [ADR-0002](../adr/0002-dataset-and-user-key.md).

## Flow

```mermaid
flowchart LR
    K[(Kaggle<br/>ieee-fraud-detection)] -->|kagglehub, your token| R[data/raw/ieee-cis<br/>train_transaction.csv<br/>train_identity.csv]
    F[tests/fixtures/make_fixture.py<br/>2,000 synthetic rows] -->|make data-fixture| R2[build/fixture-data/raw]
    R --> V1{pandera<br/>raw schemas}
    R2 --> V1
    V1 -->|fail: stop, name column and check| X[DataValidationError]
    V1 -->|pass| B[bronze/*.parquet<br/>typed, unchanged]
    B --> S[to_silver: join, rename,<br/>event_time, user/product/device keys]
    S --> P[silver/transactions.parquet]
    P --> V2{pandera<br/>silver schema}
    V2 -->|fail| X
    V2 -->|pass| H[VERSION = sha256 of silver<br/>silver/manifest.json]
    H --> M[(MLflow run<br/>tags: data_version, git_sha)]
```

## Who calls what

```mermaid
sequenceDiagram
    actor Dev as Developer
    participant CLI as training/data.py
    participant Pipe as training/data_pipeline.py
    participant DL as RawDataDownloader<br/>(KagglehubDownloader)
    participant Spec as DatasetSpec<br/>(IeeeCisSpec / PaySimSpec)
    participant Val as core/validation.py
    participant Sink as MetricsSink (MLflow)

    Dev->>CLI: make data DATASET=ieee-cis
    CLI->>Pipe: run(spec, layout, downloader)
    alt raw files missing or --force-download
        Pipe->>DL: download(source, data/raw/ieee-cis)
    end
    loop each raw table
        Pipe->>Spec: scan_raw(table, path)
        Pipe->>Val: validate(key columns, raw schema)
        Pipe->>Pipe: write bronze Parquet
    end
    Pipe->>Spec: to_silver(bronze tables)
    Pipe->>Val: validate(silver, SILVER_SCHEMA)
    Pipe->>Pipe: write VERSION and manifest.json
    Pipe-->>CLI: SilverSummary
    CLI->>Sink: tags data_version and git_sha, metrics rows and fraud_rate
```

## Main types

```mermaid
classDiagram
    class RawDataDownloader {
        <<Protocol, core/ports>>
        +download(source, destination)
    }
    class DatasetSpec {
        <<Protocol, core/datasets>>
        +name: str
        +source: KaggleSource
        +raw_files: Mapping
        +raw_schemas: Mapping
        +scan_raw(table, path) LazyFrame
        +to_silver(tables) LazyFrame
    }
    class KagglehubDownloader {
        <<adapter>>
    }
    class IeeeCisSpec
    class PaySimSpec
    class DataLayout {
        +raw_dir(dataset)
        +bronze_table(dataset, table)
        +silver_transactions
        +gold_split(name)
        +version_file
    }
    RawDataDownloader <|.. KagglehubDownloader
    DatasetSpec <|.. IeeeCisSpec
    DatasetSpec <|.. PaySimSpec
```

## Silver table

| Column | Type | Meaning |
|---|---|---|
| `transaction_id` | Int64, unique | `TransactionID` (PaySim: row number) |
| `event_time` | Datetime UTC | 2017-12-01 + `TransactionDT` seconds |
| `event_seconds` | Int64 | raw `TransactionDT`, kept for exact arithmetic |
| `is_fraud` | Int8 (0/1) | label |
| `amount` | Float64 ≥ 0 | `TransactionAmt` |
| `user_key` | String | `card1_addr1_accountStartDay`, see ADR-0002 |
| `product_key`, `device_key`, `address_key`, `merchant_key` | String, nullable | grouping keys for history features |
| everything else | typed | every remaining raw column, snake_case (`C13` becomes `c13`) |

Rows are sorted by `event_time`, then `transaction_id`.

## Commands

```bash
make data                         # IEEE-CIS; needs your Kaggle token and the competition rules accepted
make data DATASET=paysim          # fallback dataset
make data-fixture                 # synthetic, no network; writes build/fixture-data
uv run python -m fraudlens.training.data --force-download   # download again
```

## Splits (FL-4)

`make splits` reads silver and writes `gold/train.parquet`, `gold/val.parquet`,
`gold/test.parquet` and `gold/manifest.json`. Fractions are of the timeline; rows inside a
gap are in no split. Decisions: [ADR-0003](../adr/0003-time-based-splits.md).

```mermaid
gantt
    title 182-day timeline, 70/15/15 with 7-day gaps
    dateFormat  YYYY-MM-DD
    axisFormat  %b
    section Splits
    train (70%)            :a1, 2017-12-01, 127d
    gap                    :crit, g1, after a1, 7d
    validation             :a2, after g1, 20d
    gap                    :crit, g2, after a2, 7d
    test                   :a3, after g2, 21d
    section Tuning folds (train only)
    fold 0 train           :f0, 2017-12-01, 25d
    fold 0 val             :v0, after f0, 25d
```

```mermaid
flowchart LR
    S[silver/transactions.parquet] --> T[time_split<br/>train/val/test windows]
    T --> C{check_split<br/>disjoint, ordered, gap}
    C -->|LeakageError| X[stop, nothing written]
    C -->|pass| G[gold/*.parquet + manifest.json]
    G --> CV[rolling_cv_folds on train<br/>for tuning in FL-6+]
```
