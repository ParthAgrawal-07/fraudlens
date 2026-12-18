"""FL-13: the training loop, checkpoints and the train_sequence entry point on the fixture."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.models import GruConfig, build_model
from fraudlens.training import train_sequence
from fraudlens.training.checkpoints import load_checkpoint, save_checkpoint
from fraudlens.training.losses import LossConfig, make_loss
from fraudlens.training.sequences import SequenceDataset, SequenceStore, make_loader
from fraudlens.training.trainer import (
    Trainer,
    TrainerConfig,
    predict,
    seed_everything,
    warmup_cosine,
)
from tests.unit.test_transformer import VOCABS, W, make_batch

TINY_GRU = {"d_model": 8, "hidden": 8, "time_hidden": 4, "dropout": 0.0}
TINY_TRANSFORMER = {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "time_hidden": 4}


def test_warmup_cosine_rises_then_decays_to_zero() -> None:
    factor = warmup_cosine(total_steps=100, warmup_steps=10)
    assert factor(0) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(1.0)
    assert factor(10) == pytest.approx(1.0)
    assert factor(55) == pytest.approx(0.5)
    assert factor(100) == pytest.approx(0.0, abs=1e-12)
    values = [factor(step) for step in range(10, 101)]
    assert all(a >= b for a, b in itertools.pairwise(values))
    assert warmup_cosine(10, 0)(0) == pytest.approx(1.0)


def synthetic_loader(
    n: int, seed: int, signal: bool = True, shuffle: bool = False
) -> tuple[DataLoader, np.ndarray]:
    """Sequences whose label is written in the current row's first numeric value."""
    batch = make_batch(batch=n, max_len=3, lengths=[i % 4 for i in range(n)], seed=seed)
    labels = (torch.arange(n) % 5 == 0).float()
    if signal:
        batch["numeric"][:, -1, 0] = labels * 4 - 2
    data = TensorDataset(
        batch["numeric"], batch["categorical"], batch["time_gap"], batch["pad_mask"], labels
    )

    def collate(items: list[tuple[torch.Tensor, ...]]) -> dict[str, torch.Tensor]:
        cols = list(zip(*items, strict=True))
        keys = ["numeric", "categorical", "time_gap", "pad_mask", "label"]
        return {key: torch.stack(list(col)) for key, col in zip(keys, cols, strict=True)}

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        data, batch_size=32, shuffle=shuffle, collate_fn=collate, generator=generator
    )
    return loader, labels.numpy()


def fit(seed: int, epochs: int = 15, patience: int = 20, signal: bool = True) -> tuple:
    seed_everything(seed)
    train, _ = synthetic_loader(160, seed=1, signal=signal, shuffle=True)
    val, val_labels = synthetic_loader(80, seed=2, signal=signal)
    model = build_model("gru", W, VOCABS, TINY_GRU)
    loss, _ = make_loss(LossConfig(), positives=1, negatives=4)
    config = TrainerConfig(epochs=epochs, lr=1e-2, patience=patience, device="cpu")
    trainer = Trainer(model, loss, config)
    return trainer, trainer.fit(train, val, val_labels), val, val_labels


def test_trainer_learns_a_simple_signal() -> None:
    _, result, _, _ = fit(seed=0, epochs=40, patience=40)
    assert result.best_val_pr_auc > 0.95
    assert result.history[-1].train_loss < result.history[0].train_loss
    assert result.device == "cpu"


def test_training_on_cpu_is_reproducible_from_the_seed() -> None:
    a, _, val, _ = fit(seed=3, epochs=3)
    b, _, _, _ = fit(seed=3, epochs=3)
    device = torch.device("cpu")
    assert np.array_equal(predict(a.model, val, device), predict(b.model, val, device))


def test_early_stopping_keeps_the_best_epoch() -> None:
    trainer, result, val, val_labels = fit(seed=5, epochs=12, patience=2, signal=False)
    assert result.stopped_early
    assert len(result.history) == result.best_epoch + 2
    best = max(log.val_pr_auc for log in result.history)
    assert result.best_val_pr_auc == pytest.approx(best)
    from fraudlens.core.evaluation import average_precision  # noqa: PLC0415

    restored = average_precision(val_labels, predict(trainer.model, val, torch.device("cpu")))
    assert restored == pytest.approx(best)


def test_trainer_refuses_a_validation_split_without_fraud() -> None:
    train, _ = synthetic_loader(32, seed=1)
    model = build_model("gru", W, VOCABS, TINY_GRU)
    loss, _ = make_loss(LossConfig(), positives=1, negatives=4)
    trainer = Trainer(model, loss, TrainerConfig(epochs=1, device="cpu"))
    with pytest.raises(ValueError, match="no fraud"):
        trainer.fit(train, train, np.zeros(32))


@pytest.mark.parametrize(("kind", "params"), [("gru", TINY_GRU), ("transformer", TINY_TRANSFORMER)])
def test_checkpoint_round_trip_gives_the_same_scores(
    tmp_path: Path, kind: str, params: dict[str, float]
) -> None:
    torch.manual_seed(0)
    model = build_model(kind, W, VOCABS, params).eval()  # type: ignore[arg-type]
    path = save_checkpoint(
        tmp_path / "m.pt",
        model,
        kind=kind,  # type: ignore[arg-type]
        params=params,
        numeric_width=W,
        vocab_sizes=VOCABS,
        max_len=5,
        info={"seed": 1, "val_pr_auc": 0.5},
    )
    loaded = load_checkpoint(path)
    batch = make_batch(batch=3, max_len=5)
    with torch.no_grad():
        assert torch.equal(model(**batch), loaded.model(**batch))
    assert loaded.kind == kind
    assert loaded.max_len == 5
    assert loaded.info == {"seed": 1, "val_pr_auc": 0.5}


def test_checkpoint_with_an_unknown_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"kind": "lstm"}, path)
    with pytest.raises(ValueError, match="unknown model kind"):
        load_checkpoint(path)


def test_config_records_its_parameters() -> None:
    params = TrainerConfig(epochs=2).params()
    assert params["epochs"] == 2
    assert {"lr", "batch_size", "patience", "clip_norm", "warmup_frac"} <= set(params)
    assert GruConfig().params()["hidden"] == 64


@pytest.mark.parametrize(("kind", "params"), [("gru", TINY_GRU), ("transformer", TINY_TRANSFORMER)])
def test_train_one_on_the_fixture_saves_a_checkpoint_and_a_comparison_row(
    sequences_data_dir: Path, tmp_path: Path, kind: str, params: dict[str, float]
) -> None:
    settings = Settings(
        data_dir=sequences_data_dir,
        reports_dir=tmp_path / "reports",
        checkpoint_dir=tmp_path / "checkpoints",
    )
    run = train_sequence.train_one(
        settings,
        kind=kind,  # type: ignore[arg-type]
        seed=7,
        model_params=params,
        trainer_config=TrainerConfig(epochs=2, batch_size=128, device="cpu"),
        use_mlflow=False,
    )
    assert 0.0 <= run.result.pr_auc <= 1.0
    assert run.checkpoint == tmp_path / "checkpoints" / f"{train_sequence.run_name(kind, 7)}.pt"  # type: ignore[arg-type]
    assert load_checkpoint(run.checkpoint).info["seed"] == 7
    table = (tmp_path / "reports" / "model_comparison.md").read_text(encoding="utf-8")
    assert f"{train_sequence.run_name(kind, 7)} (val)" in table  # type: ignore[arg-type]
    store = SequenceStore.open(DataLayout(sequences_data_dir))
    val = SequenceDataset(store, "val")
    loaded = load_checkpoint(run.checkpoint)
    scores = predict(
        loaded.model, make_loader(val, batch_size=256, shuffle=False, seed=0), torch.device("cpu")
    )
    assert scores.shape == (len(val),)
    assert not math.isnan(float(scores.mean()))


def test_cli_logs_the_run_history_and_checkpoint_to_mlflow(
    sequences_data_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_store: tuple[str, Path],
) -> None:
    import mlflow  # noqa: PLC0415

    uri, artifacts = mlflow_store
    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(sequences_data_dir))
    monkeypatch.setenv("FRAUDLENS_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("FRAUDLENS_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setenv("FRAUDLENS_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("FRAUDLENS_MLFLOW_ARTIFACT_ROOT", str(artifacts))
    argv = ["--model", "gru", "--seeds", "11", "--epochs", "1", "--device", "cpu"]
    argv += ["--loss", "weighted_bce", "--set", "hidden=8", "--set", "dropout=0.0"]
    assert train_sequence.main(argv) == 0
    client = mlflow.MlflowClient(tracking_uri=uri)
    runs = client.search_runs(
        [e.experiment_id for e in client.search_experiments()],
        filter_string="tags.model = 'gru-seed11'",
    )
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["loss"] == "weighted_bce"
    assert run.data.params["hidden"] == "8"
    assert run.data.params["seed"] == "11"
    assert "pos_weight" in run.data.params
    assert 0.0 <= run.data.metrics["val_pr_auc"] <= 1.0
    assert run.data.metrics["epochs_run"] == 1.0
    names = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"history.json", "checkpoint"} <= names
    history = json.loads(
        Path(client.download_artifacts(run.info.run_id, "history.json", str(tmp_path))).read_text(
            encoding="utf-8"
        )
    )
    assert history[0]["epoch"] == 1


def test_set_parses_ints_and_floats() -> None:
    assert train_sequence._parse_sets(["hidden=8", "dropout=0.25"]) == {
        "hidden": 8,
        "dropout": 0.25,
    }
    with pytest.raises(ValueError, match="key=value"):
        train_sequence._parse_sets(["hidden"])
