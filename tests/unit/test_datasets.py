from pathlib import Path

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fraudlens.core.datasets import DATASETS, SILVER_SCHEMA
from fraudlens.core.datasets.ieee_cis import (
    IDENTITY,
    TRANSACTION,
    IeeeCisSpec,
    raw_dtype,
    silver_name,
    user_key_expr,
)
from fraudlens.core.datasets.paysim import LOG, PaySimSpec
from fraudlens.core.datasets.silver import CORE_COLUMNS
from fraudlens.core.time import SECONDS_PER_DAY
from fraudlens.core.validation import validate
from tests.fixtures.make_fixture import build_raw_paysim


def _silver(raw_ieee_dir: Path) -> pl.DataFrame:
    spec = IeeeCisSpec()
    tables = {
        table: spec.scan_raw(table, raw_ieee_dir / name) for table, name in spec.raw_files.items()
    }
    return spec.to_silver(tables).collect()


def test_registry_lists_both_datasets() -> None:
    assert set(DATASETS) == {"ieee-cis", "paysim"}
    assert DATASETS["ieee-cis"].source.kind == "competition"


@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        ("TransactionID", pl.Int64),
        ("card1", pl.Int64),
        ("TransactionAmt", pl.Float64),
        ("V258", pl.Float64),
        ("D15", pl.Float64),
        ("id_01", pl.Float64),
        ("id_12", pl.String),
        ("id_31", pl.String),
        ("M4", pl.String),
        ("DeviceInfo", pl.String),
    ],
)
def test_raw_dtype_by_name(column: str, dtype: type[pl.DataType]) -> None:
    assert raw_dtype(column) == dtype


def test_silver_names() -> None:
    assert silver_name("TransactionAmt") == "amount"
    assert silver_name("C13") == "c13"
    assert silver_name("id_31") == "id_31"


def test_ieee_silver_matches_schema_and_keeps_every_transaction(raw_ieee_dir: Path) -> None:
    silver = _silver(raw_ieee_dir)
    raw = pl.read_csv(raw_ieee_dir / "train_transaction.csv")
    validate(silver, SILVER_SCHEMA, table="silver")
    assert silver.height == raw.height
    assert silver.columns[: len(CORE_COLUMNS)] == list(CORE_COLUMNS)
    assert silver["event_time"].is_sorted()
    assert silver["is_fraud"].sum() == raw["isFraud"].sum()


def test_identity_join_is_left_and_fills_device(raw_ieee_dir: Path) -> None:
    silver = _silver(raw_ieee_dir)
    identity = pl.read_csv(raw_ieee_dir / "train_identity.csv")
    with_device = silver.filter(pl.col("device_type").is_not_null())
    assert with_device.height == identity.height
    assert silver.filter(pl.col("device_type").is_null())["device_key"].null_count() == (
        silver.height - identity.height
    )


def test_event_time_is_reference_plus_seconds(raw_ieee_dir: Path) -> None:
    silver = _silver(raw_ieee_dir)
    first = silver.row(0, named=True)
    assert first["event_time"].isoformat().startswith("2017-12-0")
    assert first["event_time"].tzinfo is not None


_rows = st.fixed_dictionaries(
    {
        "TransactionDT": st.integers(0, 200 * SECONDS_PER_DAY),
        "card1": st.integers(1_000, 18_000),
        "addr1": st.one_of(st.none(), st.floats(100, 540).map(round)),
        "D1": st.one_of(st.none(), st.integers(0, 640).map(float)),
    }
)


@given(st.lists(_rows, min_size=1, max_size=20), st.integers(0, 19))
def test_user_key_depends_only_on_its_own_row(rows: list[dict[str, float]], pick: int) -> None:
    """Point-in-time safety: adding other (e.g. future) rows never changes a row's key."""
    pick %= len(rows)
    schema = {"TransactionDT": pl.Int64, "card1": pl.Int64, "addr1": pl.Float64, "D1": pl.Float64}
    alone = pl.DataFrame([rows[pick]], schema=schema).select(user_key_expr())
    together = pl.DataFrame(rows, schema=schema).select(user_key_expr())
    assert alone.item() == together.item(pick, 0)


def test_user_key_is_stable_for_one_customer_over_time() -> None:
    # account opened on day 10; transactions on day 30 and day 75 report D1 = 20 and 65
    frame = pl.DataFrame(
        {
            "TransactionDT": [30 * SECONDS_PER_DAY + 5, 75 * SECONDS_PER_DAY + 99],
            "card1": [1234, 1234],
            "addr1": [299.0, 299.0],
            "D1": [20.0, 65.0],
        }
    )
    keys = frame.select(user_key_expr()).to_series().to_list()
    assert keys == ["1234_299_10", "1234_299_10"]


def test_user_key_marks_missing_parts() -> None:
    frame = pl.DataFrame(
        {"TransactionDT": [86_400], "card1": [7], "addr1": [None], "D1": [None]},
        schema={
            "TransactionDT": pl.Int64,
            "card1": pl.Int64,
            "addr1": pl.Float64,
            "D1": pl.Float64,
        },
    )
    assert frame.select(user_key_expr()).item() == "7_na_na"


def test_paysim_silver(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    build_raw_paysim().write_csv(path)
    spec = PaySimSpec()
    silver = spec.to_silver({LOG: spec.scan_raw(LOG, path)}).collect()
    validate(silver, SILVER_SCHEMA, table="silver paysim")
    assert silver["transaction_id"].min() == 1
    assert silver["event_seconds"].min() >= 0
    assert silver["merchant_key"].null_count() == 0


def test_raw_schema_rejects_bad_labels(raw_ieee_dir: Path) -> None:
    spec = IeeeCisSpec()
    frame = spec.scan_raw(TRANSACTION, raw_ieee_dir / "train_transaction.csv").collect()
    broken = frame.with_columns(pl.lit(2, dtype=pl.Int64).alias("isFraud"))
    with pytest.raises(ValueError, match="isFraud"):
        validate(broken, spec.raw_schemas[TRANSACTION], table="raw")
    assert IDENTITY in spec.raw_schemas
