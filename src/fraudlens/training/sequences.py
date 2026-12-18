"""``make sequences``: the sequence dataset for the GRU and the Transformer (FL-11).

Built once, read every epoch. The builder

1. computes the FL-7 point-in-time features over the whole silver timeline (the same
   ``compute_features`` call as ``make features``, so rows in the gaps between splits still
   count as history) and adds the row-local model columns;
2. fits the numeric scaler and the categorical vocabularies on the **train split only**;
3. turns every silver transaction into one token row and every split row into a history of
   up to ``max_len`` strictly earlier transactions of the same user;
4. writes NumPy arrays under ``gold/sequences/`` that training opens memory-mapped.

:class:`SequenceDataset` gathers a batch of sequences with one fancy-index per array
(``__getitems__``), so a ``DataLoader`` never loops over rows in Python. The layout and the
padding rules are in ADR-0007.

Usage: ``python -m fraudlens.training.sequences [--max-len 32] [--min-count 1] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.features import FeatureConfig
from fraudlens.core.layout import DataLayout
from fraudlens.core.model_inputs import add_row_features
from fraudlens.core.sequences import (
    PAD_ID,
    PAD_INDEX,
    Float32Array,
    Int32Array,
    IntArray,
    NumericScaler,
    SequenceConfig,
    Vocabulary,
    fit_scaler,
    fit_vocabulary,
    log_time_gaps,
    user_histories,
)
from fraudlens.core.versioning import data_version, read_version
from fraudlens.training.artifacts import (
    cached_features,
    feature_path,
    feature_settings,
    split_signature,
    validate_features,
)
from fraudlens.training.model_run import model_inputs_for
from fraudlens.training.provenance import run_tags
from fraudlens.training.splits import SPLITS

USER_COLUMN = "user_key"
TIME_COLUMN = "event_seconds"
METADATA_FILE = "metadata.json"
Batch = dict[str, torch.Tensor]


def sequences_dir(layout: DataLayout) -> Path:
    return layout.gold_dir / "sequences"


@dataclass(frozen=True)
class SequenceMetadata:
    """Everything a model needs to know about the stored tokens (written as JSON)."""

    max_len: int
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    vocab_sizes: tuple[int, ...]
    numeric_width: int
    data_version: str
    rows: Mapping[str, int]
    feature_config: dict[str, float] = field(default_factory=dict)
    encoder_hash: str = ""
    split_hashes: dict[str, str] = field(default_factory=dict)

    def checkpoint_inputs(self) -> dict[str, str]:
        return {
            "data_version": self.data_version,
            "encoder_hash": self.encoder_hash,
            "feature_config": json.dumps(self.feature_config, sort_keys=True),
            "split_hashes": json.dumps(self.split_hashes, sort_keys=True),
        }

    def to_json(self) -> str:
        return json.dumps(
            {
                "max_len": self.max_len,
                "numeric_columns": list(self.numeric_columns),
                "categorical_columns": list(self.categorical_columns),
                "vocab_sizes": list(self.vocab_sizes),
                "numeric_width": self.numeric_width,
                "data_version": self.data_version,
                "rows": dict(self.rows),
                "feature_config": self.feature_config,
                "encoder_hash": self.encoder_hash,
                "split_hashes": self.split_hashes,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> SequenceMetadata:
        raw = json.loads(text)
        return cls(
            max_len=int(raw["max_len"]),
            numeric_columns=tuple(raw["numeric_columns"]),
            categorical_columns=tuple(raw["categorical_columns"]),
            vocab_sizes=tuple(int(v) for v in raw["vocab_sizes"]),
            numeric_width=int(raw["numeric_width"]),
            data_version=str(raw["data_version"]),
            feature_config=raw["feature_config"],
            encoder_hash=raw["encoder_hash"],
            split_hashes=raw["split_hashes"],
            rows={str(k): int(v) for k, v in raw["rows"].items()},
        )

    @property
    def seq_len(self) -> int:
        return self.max_len + 1


@dataclass(frozen=True)
class SplitArrays:
    """One split's sequences: indices into the token table and what goes with them."""

    rows: IntArray  # (n,) token row of the current transaction
    history: Int32Array  # (n, max_len) token rows of earlier transactions, PAD_INDEX = empty
    gaps: Float32Array  # (n, max_len) log1p seconds to the current transaction, 0 = empty
    length: IntArray  # (n,) number of real history slots
    labels: npt.NDArray[np.int8]  # (n,)
    transaction_id: IntArray  # (n,)


def timeline(layout: DataLayout, config: FeatureConfig) -> pl.DataFrame:
    """Silver with FL-7 features and row-local columns, in silver row order."""
    silver = pl.read_parquet(layout.silver_transactions)
    features = cached_features(layout, silver, config)
    joined = silver.join(features, on="transaction_id", how="left", maintain_order="left")
    return add_row_features(joined)


def build(
    layout: DataLayout,
    sequence_config: SequenceConfig,
    feature_config: FeatureConfig | None = None,
    *,
    min_count: int = 1,
) -> SequenceMetadata:
    """Write ``gold/sequences/`` and return its metadata."""
    config = feature_config or FeatureConfig()
    for split in SPLITS:
        if feature_path(layout, split).is_file() and validate_features(layout, split)[
            "config"
        ] != feature_settings(config):
            raise ValueError("feature settings differ; rebuild features with matching settings")
    frame = timeline(layout, config)
    split_ids = {
        name: pl.read_parquet(layout.gold_split(name), columns=["transaction_id"])["transaction_id"]
        for name in SPLITS
    }
    row_of = pl.DataFrame({"transaction_id": frame["transaction_id"]}).with_row_index("row")
    train_rows = _rows_for(row_of, split_ids["train"])
    train = frame[train_rows.tolist()]

    inputs = model_inputs_for(frame)
    scaler = fit_scaler(train, inputs.numeric)
    vocabs = [fit_vocabulary(train[c], c, min_count=min_count) for c in inputs.categorical]
    numeric = scaler.transform(frame)
    categorical = _encode(frame, vocabs)

    histories = user_histories(frame[USER_COLUMN], frame[TIME_COLUMN], sequence_config)
    gaps = log_time_gaps(histories, frame[TIME_COLUMN].to_numpy())

    out = sequences_dir(layout)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens_numeric.npy", numeric)
    np.save(out / "tokens_categorical.npy", categorical)
    labels = frame["is_fraud"].cast(pl.Int8).to_numpy()
    tx_ids = frame["transaction_id"].to_numpy().astype(np.int64)
    rows_per_split: dict[str, int] = {}
    for name in SPLITS:
        rows = _rows_for(row_of, split_ids[name])
        rows_per_split[name] = int(rows.size)
        _save_split(
            out,
            name,
            SplitArrays(
                rows=rows,
                history=histories.index[rows].astype(np.int32),
                gaps=gaps[rows],
                length=histories.length[rows],
                labels=labels[rows],
                transaction_id=tx_ids[rows],
            ),
        )
    (out / "scaler.json").write_text(_scaler_json(scaler), encoding="utf-8")
    (out / "vocabularies.json").write_text(
        json.dumps({v.column: dict(v.ids) for v in vocabs}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    metadata = SequenceMetadata(
        max_len=sequence_config.max_len,
        numeric_columns=scaler.columns,
        categorical_columns=inputs.categorical,
        vocab_sizes=tuple(v.size for v in vocabs),
        numeric_width=scaler.width,
        data_version=read_version(layout.version_file),
        rows=rows_per_split,
        feature_config=feature_settings(config),
        encoder_hash=data_version([out / "scaler.json", out / "vocabularies.json"]),
        split_hashes={name: split_signature(layout, name)["split"] for name in SPLITS},
    )
    (out / METADATA_FILE).write_text(metadata.to_json(), encoding="utf-8")
    return metadata


def _rows_for(row_of: pl.DataFrame, ids: pl.Series) -> IntArray:
    rows = (
        pl.DataFrame({"transaction_id": ids})
        .join(row_of, on="transaction_id", how="left", maintain_order="left")
        .get_column("row")
    )
    if rows.null_count():
        msg = "a split row is missing from silver; rebuild the splits"
        raise ValueError(msg)
    return rows.to_numpy().astype(np.int64)


def _encode(frame: pl.DataFrame, vocabs: Sequence[Vocabulary]) -> Int32Array:
    if not vocabs:
        return np.zeros((frame.height, 0), dtype=np.int32)
    return np.stack([v.encode(frame[v.column]) for v in vocabs], axis=1).astype(np.int32)


def _scaler_json(scaler: NumericScaler) -> str:
    return json.dumps(
        {"columns": list(scaler.columns), "mean": list(scaler.mean), "std": list(scaler.std)},
        indent=2,
    )


def _save_split(out: Path, name: str, arrays: SplitArrays) -> None:
    for field_name in ("rows", "history", "gaps", "length", "labels", "transaction_id"):
        np.save(out / f"{name}_{field_name}.npy", getattr(arrays, field_name))


class SequenceStore:
    """The arrays of ``gold/sequences/``, memory-mapped (nothing is read until indexed)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.metadata = SequenceMetadata.from_json(
            (directory / METADATA_FILE).read_text(encoding="utf-8")
        )
        self.numeric = cast(Float32Array, np.load(directory / "tokens_numeric.npy", mmap_mode="r"))
        self.categorical = cast(
            Int32Array, np.load(directory / "tokens_categorical.npy", mmap_mode="r")
        )

    @classmethod
    def open(cls, layout: DataLayout) -> SequenceStore:
        directory = sequences_dir(layout)
        store = cls(directory)
        meta = store.metadata
        if (
            meta.data_version != read_version(layout.version_file)
            or meta.encoder_hash
            != data_version([directory / "scaler.json", directory / "vocabularies.json"])
            or meta.split_hashes
            != {name: split_signature(layout, name)["split"] for name in SPLITS}
        ):
            raise ValueError("stale sequence inputs; run make sequences")
        return store

    def split(self, name: str) -> SplitArrays:
        def load(field_name: str) -> Any:
            return np.load(self.directory / f"{name}_{field_name}.npy", mmap_mode="r")

        return SplitArrays(
            rows=load("rows"),
            history=load("history"),
            gaps=load("gaps"),
            length=load("length"),
            labels=load("labels"),
            transaction_id=load("transaction_id"),
        )


class SequenceDataset(Dataset[Batch]):
    """Sequences of one split as tensors.

    Item ``i`` (and every batch, with a leading batch dimension ``B``) holds:

    * ``numeric``: ``(S, W)`` float, scaled values and missing flags, zeros in padding;
    * ``categorical``: ``(S, C)`` long, :data:`PAD_ID` in padding;
    * ``time_gap``: ``(S,)`` float, ``log1p`` seconds to the current transaction (0 for it);
    * ``pad_mask``: ``(S,)`` bool, ``True`` on padding slots;
    * ``label``: ``()`` float, 1.0 for fraud;
    * ``history_length``: ``()`` long, real history slots.

    ``S = max_len + 1``: the history, oldest first and left-padded, then the current
    transaction in the last slot.
    """

    def __init__(self, store: SequenceStore, split: str) -> None:
        self.store = store
        self.arrays = store.split(split)

    def __len__(self) -> int:
        return int(self.arrays.rows.shape[0])

    def __getitem__(self, index: int) -> Batch:
        batch = self.__getitems__([index])
        return {key: value[0] for key, value in batch.items()}

    def __getitems__(self, indices: Sequence[int]) -> Batch:
        return self.gather(indices, self.store.metadata.max_len)

    def gather(self, indices: Sequence[int], limit: int) -> Batch:
        """Slice history indices before gathering the wider token tensors."""
        idx = np.asarray(indices, dtype=np.int64)
        history = np.asarray(self.arrays.history[idx, -limit:], dtype=np.int64)
        current = np.asarray(self.arrays.rows[idx], dtype=np.int64)[:, None]
        rows = np.concatenate([history, current], axis=1)
        pad = rows == PAD_INDEX
        safe = np.where(pad, 0, rows)
        numeric = np.asarray(self.store.numeric[safe.ravel()]).reshape(*rows.shape, -1)
        numeric = np.where(pad[..., None], np.float32(0.0), numeric)
        categorical = np.asarray(self.store.categorical[safe.ravel()]).reshape(*rows.shape, -1)
        categorical = np.where(pad[..., None], PAD_ID, categorical)
        gaps = np.concatenate(
            [np.asarray(self.arrays.gaps[idx, -limit:]), np.zeros((idx.size, 1), dtype=np.float32)],
            axis=1,
        )
        return {
            "numeric": torch.from_numpy(np.ascontiguousarray(numeric, dtype=np.float32)),
            "categorical": torch.from_numpy(np.ascontiguousarray(categorical, dtype=np.int64)),
            "time_gap": torch.from_numpy(np.ascontiguousarray(gaps, dtype=np.float32)),
            "pad_mask": torch.from_numpy(pad),
            "label": torch.from_numpy(np.asarray(self.arrays.labels[idx], dtype=np.float32)),
            "history_length": torch.from_numpy(
                np.asarray(np.minimum(self.arrays.length[idx], limit), dtype=np.int64)
            ),
        }


def collate_sequences(items: Batch | Sequence[Batch]) -> Batch:
    """Stack single items, or pass through a batch that ``__getitems__`` already built."""
    if isinstance(items, Mapping):
        return dict(items)
    if not items:
        msg = "cannot collate an empty batch"
        raise ValueError(msg)
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def make_loader(
    dataset: SequenceDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[Batch]:
    """A ``DataLoader`` whose shuffling is reproducible from ``seed``.

    Shuffling only reorders the training *sequences* inside an epoch; each sequence is still
    built from strictly earlier transactions, so the time order of the data is never mixed.
    """
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_sequences,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def summary(metadata: SequenceMetadata, store: SequenceStore) -> dict[str, object]:
    lengths = {name: np.asarray(store.split(name).length) for name in SPLITS}
    return {
        "max_len": metadata.max_len,
        "numeric_columns": len(metadata.numeric_columns),
        "numeric_width": metadata.numeric_width,
        "categorical_columns": list(metadata.categorical_columns),
        "vocab_sizes": list(metadata.vocab_sizes),
        "rows": dict(metadata.rows),
        "mean_history_length": {
            name: float(values.mean()) if values.size else 0.0 for name, values in lengths.items()
        },
        "share_no_history": {
            name: float((values == 0).mean()) if values.size else 0.0
            for name, values in lengths.items()
        },
    }


def run(
    settings: Settings,
    sequence_config: SequenceConfig,
    feature_config: FeatureConfig,
    *,
    min_count: int = 1,
    use_mlflow: bool = True,
) -> dict[str, object]:
    layout = DataLayout(settings.data_dir)
    metadata = build(layout, sequence_config, feature_config, min_count=min_count)
    result = summary(metadata, SequenceStore.open(layout))
    if use_mlflow:
        with build_metrics_sink(settings, run_name="sequences") as sink:
            sink.set_tags({**run_tags(layout.version_file), "stage": "sequences"})
            sink.log_params(
                {
                    "max_len": sequence_config.max_len,
                    "min_count": min_count,
                    "label_delay_days": feature_config.label_delay / timedelta(days=1),
                    "prior_strength": feature_config.prior_strength,
                    "numeric_width": metadata.numeric_width,
                    "n_categorical": len(metadata.categorical_columns),
                }
            )
            sink.log_text(metadata.to_json(), "sequences_metadata.json")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-len", type=int, default=SequenceConfig().max_len)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--label-delay-days", type=float, default=7.0)
    parser.add_argument("--prior-strength", type=float, default=20.0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    feature_config = FeatureConfig(
        label_delay=timedelta(days=args.label_delay_days), prior_strength=args.prior_strength
    )
    result = run(
        Settings(),
        SequenceConfig(max_len=args.max_len),
        feature_config,
        min_count=args.min_count,
        use_mlflow=not args.no_mlflow,
    )
    print(json.dumps(result, indent=2))  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
