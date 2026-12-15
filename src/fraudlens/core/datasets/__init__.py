"""Source datasets and the silver schema they are all converted into."""

from fraudlens.core.datasets.base import DatasetSpec, KaggleSource
from fraudlens.core.datasets.ieee_cis import IeeeCisSpec
from fraudlens.core.datasets.paysim import PaySimSpec
from fraudlens.core.datasets.silver import CORE_COLUMNS, SILVER_SCHEMA

DATASETS: dict[str, DatasetSpec] = {
    IeeeCisSpec.name: IeeeCisSpec(),
    PaySimSpec.name: PaySimSpec(),
}

__all__ = [
    "CORE_COLUMNS",
    "DATASETS",
    "SILVER_SCHEMA",
    "DatasetSpec",
    "IeeeCisSpec",
    "KaggleSource",
    "PaySimSpec",
]
