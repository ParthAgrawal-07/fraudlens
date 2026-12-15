"""IEEE-CIS Fraud Detection (Vesta), the primary dataset.

Only the labelled ``train_*`` files are used: the competition's ``test_*`` files have no
labels and name identity columns differently (``id-01`` instead of ``id_01``).

Every column gets an explicit dtype from its name, so reading never depends on type
inference over the first rows of a 650 MB file.
"""

import re
from collections.abc import Mapping
from pathlib import Path

import pandera.polars as pa
import polars as pl
import polars.selectors as cs

from fraudlens.core.datasets.base import KaggleSource
from fraudlens.core.datasets.silver import EVENT_TIME_DTYPE, order_columns
from fraudlens.core.time import REFERENCE_START, SECONDS_PER_DAY

TRANSACTION = "transaction"
IDENTITY = "identity"

_INT_COLUMNS = {"TransactionID", "isFraud", "TransactionDT", "card1"}
_FLOAT_PATTERN = re.compile(r"^(TransactionAmt|card[235]|addr[12]|dist[12]|[CDV]\d+)$")
# identity columns that are numeric; the rest (id_12, id_15, id_16, id_23, id_27..31,
# id_33..38) hold categories such as "Found"/"NotFound" or browser names
_NUMERIC_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 32}
_ID_PATTERN = re.compile(r"^id_(\d{2})$")

_RENAMES = {
    "TransactionID": "transaction_id",
    "isFraud": "is_fraud",
    "TransactionDT": "event_seconds",
    "TransactionAmt": "amount",
    "ProductCD": "product_cd",
    "P_emaildomain": "p_email_domain",
    "R_emaildomain": "r_email_domain",
    "DeviceType": "device_type",
    "DeviceInfo": "device_info",
}

CARD_NETWORKS = ["visa", "mastercard", "american express", "discover"]
CARD_TYPES = ["credit", "debit", "debit or credit", "charge card"]
PRODUCT_CODES = ["W", "C", "R", "H", "S"]

TRANSACTION_RAW_SCHEMA = pa.DataFrameSchema(
    {
        "TransactionID": pa.Column(pl.Int64, nullable=False, unique=True),
        "isFraud": pa.Column(pl.Int64, pa.Check.isin([0, 1]), nullable=False),
        "TransactionDT": pa.Column(pl.Int64, pa.Check.ge(0), nullable=False),
        "TransactionAmt": pa.Column(pl.Float64, pa.Check.gt(0.0), nullable=False),
        "ProductCD": pa.Column(pl.String, pa.Check.isin(PRODUCT_CODES), nullable=False),
        "card1": pa.Column(pl.Int64, nullable=False),
        "card4": pa.Column(pl.String, pa.Check.isin(CARD_NETWORKS), nullable=True),
        "card6": pa.Column(pl.String, pa.Check.isin(CARD_TYPES), nullable=True),
        "addr1": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=True),
        "D1": pa.Column(pl.Float64, pa.Check.ge(0.0), nullable=True),
    },
    strict=False,
    name="raw.ieee-cis.train_transaction",
)

IDENTITY_RAW_SCHEMA = pa.DataFrameSchema(
    {
        "TransactionID": pa.Column(pl.Int64, nullable=False, unique=True),
        "DeviceType": pa.Column(pl.String, pa.Check.isin(["mobile", "desktop"]), nullable=True),
        "DeviceInfo": pa.Column(pl.String, nullable=True),
    },
    strict=False,
    name="raw.ieee-cis.train_identity",
)


def raw_dtype(column: str) -> type[pl.DataType]:
    """The dtype a raw IEEE-CIS column is read as, decided by its name."""
    if column in _INT_COLUMNS:
        return pl.Int64
    if _FLOAT_PATTERN.match(column):
        return pl.Float64
    match = _ID_PATTERN.match(column)
    if match and int(match.group(1)) in _NUMERIC_IDS:
        return pl.Float64
    return pl.String


def silver_name(column: str) -> str:
    """Silver column name: explicit renames, otherwise lower case (``C13`` -> ``c13``)."""
    return _RENAMES.get(column, column.lower())


def _int_text(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Int64).cast(pl.String)


def user_key_expr() -> pl.Expr:
    """Approximate customer id: ``card1 _ addr1 _ account-start day``.

    ``D1`` is the number of days since the card's first transaction, so
    ``floor(day - D1)`` is (almost) constant across one customer's transactions and
    separates different customers who share ``card1`` and ``addr1``. Where ``addr1`` or
    ``D1`` is missing the part becomes ``na``. Limits are recorded in ADR-0002.
    The key uses only the row's own fields, so it never looks at other (future) rows.
    """
    day = pl.col("TransactionDT") // SECONDS_PER_DAY
    account_start = (day - pl.col("D1")).floor()
    return pl.concat_str(
        [
            pl.col("card1").cast(pl.String),
            _int_text("addr1").fill_null("na"),
            account_start.cast(pl.Int64).cast(pl.String).fill_null("na"),
        ],
        separator="_",
    )


class IeeeCisSpec:
    """Implements :class:`fraudlens.core.datasets.base.DatasetSpec` for IEEE-CIS."""

    name = "ieee-cis"
    source = KaggleSource(kind="competition", handle="ieee-fraud-detection")
    raw_files: Mapping[str, str] = {
        TRANSACTION: "train_transaction.csv",
        IDENTITY: "train_identity.csv",
    }
    raw_schemas: Mapping[str, pa.DataFrameSchema] = {
        TRANSACTION: TRANSACTION_RAW_SCHEMA,
        IDENTITY: IDENTITY_RAW_SCHEMA,
    }

    def scan_raw(self, table: str, path: Path) -> pl.LazyFrame:
        del table  # both tables use the same naming rules
        header = pl.read_csv(path, n_rows=0).columns
        # a literal "NaN" in the CSV means missing, the same as an empty cell
        return pl.scan_csv(path, schema={c: raw_dtype(c) for c in header}).with_columns(
            cs.float().fill_nan(None)
        )

    def to_silver(self, tables: Mapping[str, pl.LazyFrame]) -> pl.LazyFrame:
        transactions = tables[TRANSACTION]
        identity = tables[IDENTITY]
        joined = transactions.join(identity, on="TransactionID", how="left", coalesce=True)
        derived = joined.with_columns(
            user_key=user_key_expr(),
            product_key=pl.concat_str(
                [
                    pl.col("ProductCD"),
                    pl.col("card4").fill_null("na"),
                    pl.col("card6").fill_null("na"),
                ],
                separator="|",
            ),
            device_key=pl.coalesce(pl.col("DeviceInfo"), pl.col("DeviceType")),
            address_key=pl.when(pl.col("addr1").is_not_null())
            .then(
                pl.concat_str(
                    [_int_text("addr1"), _int_text("addr2").fill_null("na")], separator="_"
                )
            )
            .otherwise(None),
            merchant_key=pl.lit(None, dtype=pl.String),
        )
        names = derived.collect_schema().names()
        renamed = derived.rename({c: silver_name(c) for c in names if silver_name(c) != c})
        typed = renamed.with_columns(
            pl.col("is_fraud").cast(pl.Int8),
            pl.col("card1").cast(pl.Float64),
            event_time=(
                pl.lit(REFERENCE_START).cast(EVENT_TIME_DTYPE)
                + pl.duration(seconds=pl.col("event_seconds"))
            ),
        )
        return order_columns(typed)
