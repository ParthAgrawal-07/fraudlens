# ADR-0002: IEEE-CIS as the dataset, PaySim as fallback, and a derived user key

- Status: accepted
- Date: 2026-12-15
- Story: FL-3

## Context

FraudLens needs labelled card transactions with timestamps and enough repeat customers to
build user-history features (velocity, amount drift, sequence models in FL-15). Two public
datasets fit:

- **IEEE-CIS Fraud Detection** (Vesta, Kaggle competition): real, anonymised e-commerce
  transactions; a transaction table and an identity table joined on `TransactionID`; about
  590k labelled rows and about 3.5% fraud according to the competition page (`make data`
  prints the exact counts for the files you download). Hundreds of engineered columns
  (`C*`, `D*`, `M*`, `V*`) with heavy missingness. There is **no customer id**: Vesta removed it.
- **PaySim**: a simulated mobile-money log with explicit customer names. Customers almost never
  repeat, so history features are weak, and the fraud patterns are simulated.

The competition's `test_*` files have no labels, so only `train_*` can be used for evaluation.
`TransactionDT` is a number of seconds from an unstated reference; the community convention is
2017-12-01, which puts the data in December 2017 to June 2018.

## Decision

1. **IEEE-CIS is the primary dataset**; only `train_transaction.csv` and `train_identity.csv`
   are used. **PaySim is an optional fallback** behind the same `DatasetSpec` interface
   (`make data DATASET=paysim`), so every later story works with either.
2. **Download** goes through the `RawDataDownloader` port; the adapter uses `kagglehub`, which
   reads the Kaggle token from `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`.
   FraudLens never reads, stores or logs the token. Raw files live in `data/raw/` and are
   never committed.
3. **Layers.** Raw CSV is validated (key columns: types, ranges, nullability, unique ids) and
   stored unchanged but typed as **bronze** Parquet. **Silver** is one table: transactions
   left-joined to identity, snake_case names, `event_time` as a UTC datetime
   (`2017-12-01 + TransactionDT seconds`), derived keys, sorted by time. Silver is validated
   again with pandera before anything downstream reads it. A failed check stops the run and
   names the column and the check.
4. **Explicit dtypes.** Every raw column's type comes from its name (`raw_dtype`), never from
   inference on the first rows; a literal `NaN` is read as missing.
5. **User key.** `user_key = card1 _ addr1 _ floor(day - D1)`, where `day` is the transaction
   day and `D1` is "days since the card's first transaction". The third part is the day the
   account started, which is (almost) constant for one customer and differs between customers
   who share a card range and billing area. Missing parts become `na`.
6. **Other keys** for later features: `product_key = ProductCD|card4|card6`,
   `device_key = DeviceInfo` (or `DeviceType` if missing), `address_key = addr1_addr2`.
   `merchant_key` is empty for IEEE-CIS (no merchant field) and `nameDest` for PaySim.
7. **Data version.** `data/VERSION` is the SHA-256 over the silver Parquet files (name and
   content hash of each). Every MLflow run carries it as the `data_version` tag, with
   `git_sha`, through `fraudlens.training.provenance.run_tags`.
8. **Tests and CI never download.** `tests/fixtures/make_fixture.py` writes 2,000 synthetic
   rows in the raw Kaggle layout and `make data-fixture` runs the real pipeline on them.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| PaySim as primary | Simulated fraud, almost no repeat customers, so the history features and the Temporal Transformer would have nothing to learn from. |
| Credit Card Fraud (ULB, 2013) | PCA-anonymised features, two days of data, no ids: no room for feature engineering or time-based evaluation. |
| `card1` alone as the user | `card1` is a card range shared by many people; history features would mix strangers. |
| `card1 + addr1 + P_emaildomain` | Common in competition notebooks, but the email domain is often missing and shared; account start day separates customers better and is stable over time. |
| Type inference on CSV read | Slow on 650 MB and fragile: a column that is empty in the first rows is read as text. |
| DVC for data versioning | More tooling than a single content hash needs at this size; can be added later without changing `data/VERSION`. |

## Consequences

- The user key is an **approximation**. Known limits: `D1` is missing for a small share of
  rows (their key ends in `na` and groups loosely); `D1` is rounded to days, so the start day
  can be off by one around midnight; two customers with the same card range, billing area
  and start day merge; one customer with two cards splits. Features built on it are
  "per approximate customer", and the EDA (FL-4) checks how many transactions each key has.
- The key uses only the row's own fields, so it cannot look at the future; a property test
  checks that adding other rows never changes a row's key.
- Silver keeps every raw column (about 430), so later stories can choose features without
  re-reading CSV. The silver value checks run on the core columns only, so validation never
  holds the whole wide table in memory.
- Switching datasets is a new `DatasetSpec` plus a fixture, not a pipeline change.
