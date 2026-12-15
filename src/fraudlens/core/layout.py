"""Where each data layer lives on disk (pure path arithmetic, no IO).

The medallion layout keeps every stage inspectable and rebuildable:

* ``raw/<dataset>/``    files exactly as downloaded (CSV)
* ``bronze/<dataset>/`` the same tables as typed Parquet, nothing else changed
* ``silver/``           one joined, typed, time-sorted ``transactions.parquet``
* ``gold/``             model-ready splits (FL-4) and features (FL-7)
* ``VERSION``           content hash of the silver layer
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataLayout:
    """Paths of every data layer under one root directory."""

    root: Path

    def raw_dir(self, dataset: str) -> Path:
        return self.root / "raw" / dataset

    def bronze_dir(self, dataset: str) -> Path:
        return self.root / "bronze" / dataset

    def bronze_table(self, dataset: str, table: str) -> Path:
        return self.bronze_dir(dataset) / f"{table}.parquet"

    @property
    def silver_dir(self) -> Path:
        return self.root / "silver"

    @property
    def silver_transactions(self) -> Path:
        return self.silver_dir / "transactions.parquet"

    @property
    def silver_manifest(self) -> Path:
        return self.silver_dir / "manifest.json"

    @property
    def gold_dir(self) -> Path:
        return self.root / "gold"

    def gold_split(self, name: str) -> Path:
        return self.gold_dir / f"{name}.parquet"

    @property
    def version_file(self) -> Path:
        return self.root / "VERSION"
