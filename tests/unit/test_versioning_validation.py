from pathlib import Path

import pandera.polars as pa
import polars as pl
import pytest

from fraudlens.core.layout import DataLayout
from fraudlens.core.validation import DataValidationError, validate
from fraudlens.core.versioning import data_version, file_sha256, read_version


def test_layout_paths(tmp_path: Path) -> None:
    layout = DataLayout(tmp_path)
    assert layout.raw_dir("ieee-cis") == tmp_path / "raw" / "ieee-cis"
    assert layout.bronze_table("ieee-cis", "transaction").suffix == ".parquet"
    assert layout.silver_transactions.parent == layout.silver_dir
    assert layout.gold_split("train") == tmp_path / "gold" / "train.parquet"
    assert layout.version_file == tmp_path / "VERSION"


def test_version_changes_with_content_not_with_order(tmp_path: Path) -> None:
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    first = data_version([a, b])
    assert first == data_version([b, a])
    assert len(first) == 64
    b.write_bytes(b"changed")
    assert data_version([a, b]) != first
    assert file_sha256(a) == file_sha256(a)


def test_version_needs_unique_names(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    one, two = tmp_path / "f", tmp_path / "x" / "f"
    one.write_bytes(b"1")
    two.write_bytes(b"2")
    with pytest.raises(ValueError, match="unique"):
        data_version([one, two])


def test_read_version_explains_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        read_version(tmp_path / "VERSION")
    (tmp_path / "VERSION").write_text("abc\n", encoding="utf-8")
    assert read_version(tmp_path / "VERSION") == "abc"


def test_validation_error_names_column_and_check() -> None:
    schema = pa.DataFrameSchema({"amount": pa.Column(pl.Float64, pa.Check.ge(0.0))})
    frame = pl.DataFrame({"amount": [1.0, -2.0, -3.0]})
    with pytest.raises(DataValidationError) as info:
        validate(frame, schema, table="demo")
    message = str(info.value)
    assert "demo" in message
    assert "amount" in message


def test_validation_passes_clean_frames() -> None:
    schema = pa.DataFrameSchema({"amount": pa.Column(pl.Float64, pa.Check.ge(0.0))})
    validate(pl.DataFrame({"amount": [1.0]}), schema, table="demo")
