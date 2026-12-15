"""What a source dataset must provide to become silver data."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import pandera.polars as pa
import polars as pl


@dataclass(frozen=True)
class KaggleSource:
    """Where a dataset is downloaded from on Kaggle."""

    kind: Literal["competition", "dataset"]
    handle: str


class DatasetSpec(Protocol):
    """Pure description of a dataset: its files, raw schemas and how to build silver."""

    @property
    def name(self) -> str:
        """Short id used in paths and on the command line, for example ``ieee-cis``."""
        ...

    @property
    def source(self) -> KaggleSource: ...

    @property
    def raw_files(self) -> Mapping[str, str]:
        """Logical table name -> file name as downloaded."""
        ...

    @property
    def raw_schemas(self) -> Mapping[str, pa.DataFrameSchema]:
        """Logical table name -> schema checked on the raw table's key columns."""
        ...

    def scan_raw(self, table: str, path: Path) -> pl.LazyFrame:
        """Lazily read one raw file with explicit dtypes (no type guessing)."""
        ...

    def to_silver(self, tables: Mapping[str, pl.LazyFrame]) -> pl.LazyFrame:
        """Join and type the bronze tables into the silver schema."""
        ...
