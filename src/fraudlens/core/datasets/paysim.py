"""PaySim mobile-money simulation, the optional fallback dataset.

PaySim has no identity table and its customers rarely repeat (``nameOrig`` is almost unique
per transaction), so user history features are weak on it. It is here so the pipeline can run
on a second dataset behind the same interface, not as a replacement for IEEE-CIS.
"""

from collections.abc import Mapping
from pathlib import Path

import pandera.polars as pa
import polars as pl

from fraudlens.core.datasets.base import KaggleSource
from fraudlens.core.datasets.silver import EVENT_TIME_DTYPE, order_columns
from fraudlens.core.time import REFERENCE_START

LOG = "log"
SECONDS_PER_STEP = 3_600  # one PaySim step is one hour of simulated time
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

_RAW_DTYPES: dict[str, type[pl.DataType]] = {
    "step": pl.Int64,
    "type": pl.String,
    "amount": pl.Float64,
    "nameOrig": pl.String,
    "oldbalanceOrg": pl.Float64,
    "newbalanceOrig": pl.Float64,
    "nameDest": pl.String,
    "oldbalanceDest": pl.Float64,
    "newbalanceDest": pl.Float64,
    "isFraud": pl.Int64,
    "isFlaggedFraud": pl.Int64,
}

LOG_RAW_SCHEMA = pa.DataFrameSchema(
    {
        "step": pa.Column(pl.Int64, pa.Check.ge(1), nullable=False),
        "type": pa.Column(pl.String, pa.Check.isin(TRANSACTION_TYPES), nullable=False),
        "amount": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=False),
        "nameOrig": pa.Column(pl.String, nullable=False),
        "nameDest": pa.Column(pl.String, nullable=False),
        "isFraud": pa.Column(pl.Int64, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=False,
    name="raw.paysim.log",
)


class PaySimSpec:
    """Implements :class:`fraudlens.core.datasets.base.DatasetSpec` for PaySim."""

    name = "paysim"
    source = KaggleSource(kind="dataset", handle="ealaxi/paysim1")
    raw_files: Mapping[str, str] = {LOG: "PS_20174392719_1491204439457_log.csv"}
    raw_schemas: Mapping[str, pa.DataFrameSchema] = {LOG: LOG_RAW_SCHEMA}

    def scan_raw(self, table: str, path: Path) -> pl.LazyFrame:
        del table
        header = pl.read_csv(path, n_rows=0).columns
        return pl.scan_csv(path, schema={c: _RAW_DTYPES.get(c, pl.String) for c in header})

    def to_silver(self, tables: Mapping[str, pl.LazyFrame]) -> pl.LazyFrame:
        log = tables[LOG].with_row_index("row", offset=1)
        silver = log.select(
            transaction_id=pl.col("row").cast(pl.Int64),
            event_seconds=(pl.col("step") - 1) * SECONDS_PER_STEP,
            is_fraud=pl.col("isFraud").cast(pl.Int8),
            amount=pl.col("amount"),
            user_key=pl.col("nameOrig"),
            product_key=pl.col("type"),
            device_key=pl.lit(None, dtype=pl.String),
            address_key=pl.lit(None, dtype=pl.String),
            merchant_key=pl.col("nameDest"),
            old_balance_orig=pl.col("oldbalanceOrg"),
            new_balance_orig=pl.col("newbalanceOrig"),
            old_balance_dest=pl.col("oldbalanceDest"),
            new_balance_dest=pl.col("newbalanceDest"),
        ).with_columns(
            event_time=(
                pl.lit(REFERENCE_START).cast(EVENT_TIME_DTYPE)
                + pl.duration(seconds=pl.col("event_seconds"))
            )
        )
        return order_columns(silver)
