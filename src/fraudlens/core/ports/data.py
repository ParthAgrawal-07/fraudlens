"""Data download port."""

from pathlib import Path
from typing import Protocol

from fraudlens.core.datasets.base import KaggleSource


class RawDataDownloader(Protocol):
    """Fetches a dataset's raw files into a directory (Kaggle adapter in production)."""

    def download(self, source: KaggleSource, destination: Path) -> None:
        """Download and unpack every file of ``source`` into ``destination``."""
        ...
