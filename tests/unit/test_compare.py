"""FL-14: the LightGBM vs GRU vs Transformer comparison (bands, summaries, the doc, end to end)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fraudlens.config import Settings
from fraudlens.training import compare, lgbm, train_sequence
from fraudlens.training.compare import (
    AMOUNT_BANDS,
    BEGIN,
    END,
    HISTORY_BANDS,
    RunMetrics,
    ScoredRun,
    band_labels,
    slice_pr_auc,
    slice_rows,
    summarise,
    write_doc,
)
from fraudlens.training.trainer import TrainerConfig

TINY = {
    "gru": {"d_model": 8, "hidden": 8, "time_hidden": 4},
    "transformer": {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "time_hidden": 4},
}


def test_history_bands_include_both_ends() -> None:
    lengths = np.array([0, 1, 5, 6, 20, 21, 32])
    labels = band_labels(lengths, HISTORY_BANDS, integer=True)
    assert labels.tolist() == ["0", "1-5", "1-5", "6-20", "6-20", "21+", "21+"]


def test_amount_bands_include_the_lower_end_only() -> None:
    amounts = np.array([0.5, 49.99, 50.0, 199.99, 200.0, 1000.0, 5000.0])
    labels = band_labels(amounts, AMOUNT_BANDS, integer=False)
    assert labels.tolist() == [
        "under $50",
        "under $50",
        "$50 to $200",
        "$50 to $200",
        "$200 to $1,000",
        "$1,000 and over",
        "$1,000 and over",
    ]
    with pytest.raises(ValueError, match="outside"):
        band_labels(np.array([-1.0]), AMOUNT_BANDS, integer=False)


def test_slice_pr_auc_is_undefined_without_both_classes() -> None:
    assert math.isnan(slice_pr_auc(np.zeros(4), np.linspace(0, 1, 4)))
    assert math.isnan(slice_pr_auc(np.ones(4), np.linspace(0, 1, 4)))
    assert slice_pr_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_slice_rows_average_seeds_and_count_frauds() -> None:
    labels = np.array([0, 1, 0, 1, 0, 0])
    groups = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)
    perfect = np.array([0.1, 0.9, 0.2, 0.9, 0.1, 0.2])
    worst = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.9])
    runs = [
        ScoredRun("gru", "gru-seed1", 1, "x", perfect),
        ScoredRun("gru", "gru-seed2", 2, "y", worst),
    ]
    rows = slice_rows("history", groups, ["a", "b", "c"], labels, runs)
    assert [(r.band, r.rows, r.frauds) for r in rows] == [("a", 3, 1), ("b", 3, 1), ("c", 0, 0)]
    assert rows[0].pr_auc["gru"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert math.isnan(rows[2].pr_auc["gru"])
    assert "lightgbm" not in rows[0].pr_auc


def test_summarise_reports_mean_and_sample_spread() -> None:
    def run(family: str, pr_auc: float, recall: float) -> RunMetrics:
        return RunMetrics(family, family, None, "", pr_auc, recall, 0.5, 0.1)

    summary = summarise([run("gru", 0.1, 0.2), run("gru", 0.3, 0.4), run("lightgbm", 0.5, 0.6)])
    assert [s.family for s in summary] == ["lightgbm", "gru"]
    gru = summary[1]
    assert gru.pr_auc_mean == pytest.approx(0.2)
    assert gru.pr_auc_std == pytest.approx(math.sqrt(0.02))
    assert math.isnan(summary[0].pr_auc_std)


def test_write_doc_keeps_the_hand_written_findings(tmp_path: Path) -> None:
    path = tmp_path / "docs" / "model_comparison.md"
    write_doc(path, f"{BEGIN}\nfirst\n{END}")
    assert "## Findings" in path.read_text(encoding="utf-8")
    path.write_text(
        f"# Title\n\n{BEGIN}\nold\n{END}\n\n## Findings\n\n1. Mine.\n", encoding="utf-8"
    )
    write_doc(path, f"{BEGIN}\nnew\n{END}")
    assert (
        path.read_text(encoding="utf-8")
        == f"# Title\n\n{BEGIN}\nnew\n{END}\n\n## Findings\n\n1. Mine.\n"
    )


@pytest.fixture
def trained(sequences_data_dir: Path, tmp_path: Path, mlflow_store: tuple[str, Path]) -> Settings:
    """LightGBM registered in a throwaway MLflow store plus two seeds of each sequence model."""
    uri, artifacts = mlflow_store
    settings = Settings(
        data_dir=sequences_data_dir,
        reports_dir=tmp_path / "reports",
        checkpoint_dir=tmp_path / "checkpoints",
        mlflow_tracking_uri=uri,
        mlflow_artifact_root=artifacts,
    )
    fast = lgbm.LgbmConfig(n_trials=2, max_rounds=100, early_stopping_rounds=10, num_threads=2)
    lgbm.run(settings, fast)
    for kind, params in TINY.items():
        for seed in (1, 2):
            train_sequence.train_one(
                settings,
                kind=kind,  # type: ignore[arg-type]
                seed=seed,
                model_params=params,
                trainer_config=TrainerConfig(epochs=1, batch_size=256, device="cpu"),
                use_mlflow=False,
            )
    return settings


def test_compare_scores_every_run_on_the_same_rows(trained: Settings, tmp_path: Path) -> None:
    result = compare.compare(trained, latency_samples=30)
    names = [m.name for m in result.runs]
    assert names == [
        "lightgbm",
        "temporal-transformer-seed1",
        "temporal-transformer-seed2",
        "gru-seed1",
        "gru-seed2",
    ]
    assert result.runs[0].source == "fraudlens-lgbm v1"
    assert {s.family: s.runs for s in result.summary} == {
        "lightgbm": 1,
        "gru": 2,
        "transformer": 2,
    }
    assert len(result.slices) == len(HISTORY_BANDS) + len(AMOUNT_BANDS)
    for dimension in ("history", "amount"):
        rows = [s for s in result.slices if s.dimension == dimension]
        assert sum(r.rows for r in rows) == result.rows
        assert sum(r.frauds for r in rows) == result.frauds
    assert [lat.family for lat in result.latency] == ["lightgbm", "gru", "transformer"]
    assert all(0 < lat.p50_ms <= lat.p99_ms for lat in result.latency)

    tables = compare.render_tables(result, data_label="fixture")
    for name in names:
        assert f"| {name} |" in tables
    assert "Data: fixture" in tables
    assert '"family": "gru"' in result.to_json()


def test_cli_writes_the_doc_and_logs_to_mlflow(
    trained: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlflow  # noqa: PLC0415

    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(trained.data_dir))
    monkeypatch.setenv("FRAUDLENS_CHECKPOINT_DIR", str(trained.checkpoint_dir))
    monkeypatch.setenv("FRAUDLENS_MLFLOW_TRACKING_URI", trained.mlflow_tracking_uri)
    monkeypatch.setenv("FRAUDLENS_MLFLOW_ARTIFACT_ROOT", str(trained.mlflow_artifact_root))
    output = tmp_path / "model_comparison.md"
    argv = ["--output", str(output), "--latency-samples", "25", "--data-label", "fixture"]
    assert compare.main(argv) == 0
    assert BEGIN in output.read_text(encoding="utf-8")
    client = mlflow.MlflowClient(tracking_uri=trained.mlflow_tracking_uri)
    runs = client.search_runs(
        [e.experiment_id for e in client.search_experiments()],
        filter_string="tags.stage = 'compare'",
    )
    assert len(runs) == 1
    assert "gru_val_pr_auc_mean" in runs[0].data.metrics
    assert "transformer_latency_p99_ms" in runs[0].data.metrics


def test_checkpoints_from_another_sequence_length_are_refused(
    trained: Settings, tmp_path: Path
) -> None:
    import torch  # noqa: PLC0415

    path = next(trained.checkpoint_dir.glob("gru-seed1.pt"))
    raw = torch.load(path, weights_only=True)
    raw["max_len"] = 99
    torch.save(raw, path)
    with pytest.raises(ValueError, match="max_len 99"):
        compare.compare(trained, lgbm_version=None, latency_samples=5)


def test_nothing_to_compare_is_an_error(sequences_data_dir: Path, tmp_path: Path) -> None:
    settings = Settings(data_dir=sequences_data_dir, checkpoint_dir=tmp_path / "none")
    with pytest.raises(ValueError, match="nothing to compare"):
        compare.compare(settings, lgbm_version=None)
