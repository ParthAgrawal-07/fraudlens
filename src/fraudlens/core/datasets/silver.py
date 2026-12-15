"""The silver schema: one row per transaction, the same for every source dataset.

Core columns are required and typed. Dataset-specific families (IEEE-CIS ``c1..c14``,
``d1..d15``, ``m1..m9``, ``v1..v339``, ``id_01..id_38``) are optional but typed when present,
so models can use them without the schema listing hundreds of columns by hand.
"""

import pandera.polars as pa
import polars as pl

EVENT_TIME_DTYPE = pl.Datetime("us", "UTC")

#: Columns every silver table has, in this order, followed by any extras.
CORE_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "event_time",
    "event_seconds",
    "is_fraud",
    "amount",
    "user_key",
    "product_key",
    "device_key",
    "address_key",
    "merchant_key",
)

SILVER_SCHEMA = pa.DataFrameSchema(
    {
        "transaction_id": pa.Column(pl.Int64, nullable=False, unique=True),
        "event_time": pa.Column(EVENT_TIME_DTYPE, nullable=False),
        "event_seconds": pa.Column(pl.Int64, pa.Check.ge(0), nullable=False),
        "is_fraud": pa.Column(pl.Int8, pa.Check.isin([0, 1]), nullable=False),
        "amount": pa.Column(pl.Float64, [pa.Check.ge(0.0), pa.Check.lt(1e9)], nullable=False),
        "user_key": pa.Column(pl.String, pa.Check.str_length(min_value=1), nullable=False),
        "product_key": pa.Column(pl.String, nullable=True),
        "device_key": pa.Column(pl.String, nullable=True),
        "address_key": pa.Column(pl.String, nullable=True),
        "merchant_key": pa.Column(pl.String, nullable=True),
        # optional IEEE-CIS families, typed when present
        r"^(card[1235]|addr[12]|dist[12])$": pa.Column(
            pl.Float64, regex=True, required=False, nullable=True
        ),
        r"^(card[46]|product_cd|p_email_domain|r_email_domain|device_type|device_info)$": (
            pa.Column(pl.String, regex=True, required=False, nullable=True)
        ),
        r"^(c\d+|d\d+|v\d+)$": pa.Column(pl.Float64, regex=True, required=False, nullable=True),
        r"^m\d+$": pa.Column(pl.String, regex=True, required=False, nullable=True),
    },
    strict=False,
    name="silver.transactions",
)


def order_columns(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Put the core columns first (in ``CORE_COLUMNS`` order) and sort rows by time."""
    names = frame.collect_schema().names()
    extras = [c for c in names if c not in CORE_COLUMNS]
    return frame.select([*CORE_COLUMNS, *extras]).sort(["event_time", "transaction_id"])
