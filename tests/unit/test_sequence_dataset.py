"""FL-11: the stored sequence dataset and its PyTorch Dataset on the synthetic fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from fraudlens.config import Settings
from fraudlens.core.features import FeatureConfig
from fraudlens.core.layout import DataLayout
from fraudlens.core.sequences import PAD_ID, PAD_INDEX, UNK_ID, SequenceConfig
from fraudlens.training import sequences
from fraudlens.training.sequences import (
    SequenceDataset,
    SequenceStore,
    collate_sequences,
    make_loader,
)

MAX_LEN = 8


@pytest.fixture(scope="module")
def store(sequences_data_dir: Path) -> SequenceStore:
    return SequenceStore.open(DataLayout(sequences_data_dir))


@pytest.fixture(scope="module")
def silver(sequences_data_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(DataLayout(sequences_data_dir).silver_transactions)


def test_metadata_describes_the_arrays(store: SequenceStore) -> None:
    meta = store.metadata
    assert meta.max_len == MAX_LEN
    assert meta.seq_len == MAX_LEN + 1
    assert store.numeric.shape[1] == meta.numeric_width == 2 * len(meta.numeric_columns)
    assert store.categorical.shape[1] == len(meta.categorical_columns) == len(meta.vocab_sizes)
    assert "user_txn_count_24h" in meta.numeric_columns  # FL-7 features are tokens too
    for split, rows in meta.rows.items():
        assert store.split(split).history.shape == (rows, MAX_LEN)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_every_history_slot_is_an_earlier_transaction_of_the_same_user(
    store: SequenceStore, silver: pl.DataFrame, split: str
) -> None:
    arrays = store.split(split)
    users = silver["user_key"].to_numpy()
    seconds = silver["event_seconds"].to_numpy()
    history = np.asarray(arrays.history)
    current = np.asarray(arrays.rows)
    real = history != PAD_INDEX
    rows, slots = np.nonzero(real)
    earlier = history[rows, slots]
    assert (seconds[earlier] < seconds[current[rows]]).all()
    assert (users[earlier] == users[current[rows]]).all()
    assert (real.sum(axis=1) == np.asarray(arrays.length)).all()


def test_split_rows_point_at_their_own_transactions(
    store: SequenceStore, silver: pl.DataFrame, sequences_data_dir: Path
) -> None:
    arrays = store.split("val")
    gold = pl.read_parquet(DataLayout(sequences_data_dir).gold_split("val"))
    assert np.asarray(arrays.transaction_id).tolist() == gold["transaction_id"].to_list()
    ids = silver["transaction_id"].to_numpy()[np.asarray(arrays.rows)]
    assert ids.tolist() == gold["transaction_id"].to_list()
    assert np.asarray(arrays.labels).tolist() == gold["is_fraud"].to_list()


def test_dataset_items_have_documented_shapes(store: SequenceStore) -> None:
    dataset = SequenceDataset(store, "val")
    item = dataset[0]
    seq = MAX_LEN + 1
    assert item["numeric"].shape == (seq, store.metadata.numeric_width)
    assert item["categorical"].shape == (seq, len(store.metadata.categorical_columns))
    assert item["time_gap"].shape == (seq,)
    assert item["pad_mask"].shape == (seq,)
    assert item["pad_mask"].dtype == torch.bool
    assert item["label"].shape == ()
    assert not item["pad_mask"][-1]  # the current transaction is never padding
    assert item["time_gap"][-1] == 0.0


def test_padding_slots_are_zeroed_and_marked(store: SequenceStore) -> None:
    dataset = SequenceDataset(store, "train")
    batch = dataset.__getitems__(list(range(len(dataset))))
    pad = batch["pad_mask"]
    assert (pad.sum(dim=1) == MAX_LEN - batch["history_length"]).all()
    assert (batch["numeric"][pad] == 0).all()
    assert (batch["categorical"][pad] == PAD_ID).all()
    assert (batch["time_gap"][pad] == 0).all()
    assert (batch["categorical"][~pad] != PAD_ID).all()


def test_a_user_with_no_history_is_all_padding_plus_the_current_row(store: SequenceStore) -> None:
    dataset = SequenceDataset(store, "train")
    lengths = np.asarray(store.split("train").length)
    first = int(np.flatnonzero(lengths == 0)[0])
    item = dataset[first]
    assert item["pad_mask"].tolist() == [True] * MAX_LEN + [False]


def test_vocabularies_are_fitted_on_train_only(sequences_data_dir: Path) -> None:
    layout = DataLayout(sequences_data_dir)
    vocab = json.loads(
        (layout.gold_dir / "sequences" / "vocabularies.json").read_text(encoding="utf-8")
    )
    train = pl.read_parquet(layout.gold_split("train"))
    for column, ids in vocab.items():
        seen = {v if v is not None else "<null>" for v in train[column].cast(pl.String).to_list()}
        assert set(ids) <= seen
        assert min(ids.values(), default=2) >= 2  # 0 and 1 are padding and <unk>
    assert UNK_ID == 1


def test_collate_stacks_items_and_passes_batches_through(store: SequenceStore) -> None:
    dataset = SequenceDataset(store, "val")
    stacked = collate_sequences([dataset[0], dataset[1]])
    assert stacked["numeric"].shape[0] == 2
    batched = dataset.__getitems__([0, 1])
    assert torch.equal(collate_sequences(batched)["numeric"], stacked["numeric"])
    with pytest.raises(ValueError, match="empty"):
        collate_sequences([])


def test_loader_shuffling_is_reproducible(store: SequenceStore) -> None:
    dataset = SequenceDataset(store, "train")

    def first_labels(seed: int) -> list[float]:
        loader = make_loader(dataset, batch_size=32, shuffle=True, seed=seed)
        return next(iter(loader))["history_length"].tolist()

    assert first_labels(7) == first_labels(7)
    total = sum(
        b["label"].shape[0] for b in make_loader(dataset, batch_size=50, shuffle=False, seed=0)
    )
    assert total == len(dataset)


def test_run_writes_the_store_and_a_summary(features_data_dir: Path, tmp_path: Path) -> None:
    import shutil  # noqa: PLC0415

    root = tmp_path / "data"
    shutil.copytree(features_data_dir, root)
    summary = sequences.run(
        Settings(data_dir=root), SequenceConfig(max_len=4), FeatureConfig(), use_mlflow=False
    )
    assert summary["max_len"] == 4
    assert (root / "gold" / "sequences" / "metadata.json").exists()


def test_cli_logs_to_mlflow(
    features_data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: tuple[str, Path],
) -> None:
    import shutil  # noqa: PLC0415

    root = tmp_path / "data"
    shutil.copytree(features_data_dir, root)
    uri, artifacts = mlflow_store
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(root))
    monkeypatch.setenv("FRAUDLENS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("FRAUDLENS_MLFLOW_ARTIFACT_ROOT", str(artifacts))
    assert sequences.main(["--max-len", "3"]) == 0
    meta = json.loads((root / "gold" / "sequences" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["max_len"] == 3
