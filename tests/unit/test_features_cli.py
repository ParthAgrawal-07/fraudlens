import json
import shutil
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

from fraudlens.config import Settings
from fraudlens.core.features import FEATURE_SPECS, FeatureConfig, compute_features, feature_names
from fraudlens.core.layout import DataLayout
from fraudlens.training import baseline_lr, features
from fraudlens.training.model_run import load_split, model_inputs_for


@pytest.fixture
def data_root(gold_data_dir: Path, tmp_path: Path) -> Path:
    root = tmp_path / "data"
    shutil.copytree(gold_data_dir, root)
    return root


@pytest.fixture
def settings(data_root: Path, tmp_path: Path, mlflow_store: tuple[str, Path]) -> Settings:
    uri, artifacts = mlflow_store
    return Settings(
        data_dir=data_root,
        reports_dir=tmp_path / "reports",
        mlflow_tracking_uri=uri,
        mlflow_artifact_root=artifacts,
    )


def test_feature_tables_keep_split_rows_and_add_every_feature(settings: Settings) -> None:
    summary = features.run(settings, FeatureConfig())
    layout = DataLayout(settings.data_dir)
    for split in ("train", "val", "test"):
        gold = pl.read_parquet(layout.gold_split(split))
        table = pl.read_parquet(features.features_path(layout, split))
        assert table.height == gold.height
        assert table.columns == [*gold.columns, *feature_names()]
        assert table.select(gold.columns).equals(gold)
    assert summary["rows"] == {
        s: pl.read_parquet(layout.gold_split(s)).height for s in ("train", "val", "test")
    }


def test_validation_rows_see_history_from_the_training_period(settings: Settings) -> None:
    """Features come from the whole timeline, so they equal the engine's values on silver
    (point-in-time correctness itself is covered by the property tests)."""
    features.run(settings, FeatureConfig(), use_mlflow=False)
    layout = DataLayout(settings.data_dir)
    val = pl.read_parquet(features.features_path(layout, "val"))
    full = compute_features(pl.read_parquet(layout.silver_transactions))
    expected = full.filter(pl.col("transaction_id").is_in(val["transaction_id"].implode()))
    got = val.select(expected.columns).sort("transaction_id")
    assert got.equals(expected.sort("transaction_id"), null_equal=True)
    # some validation rows have a previous transaction before the validation window
    previous = val.select(
        pl.col("event_time") - pl.duration(seconds=pl.col("user_seconds_since_last"))
    ).to_series()
    assert previous.min() < val["event_time"].min()


def test_mlflow_run_and_cli(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import mlflow  # noqa: PLC0415

    features.run(settings, FeatureConfig(label_delay=timedelta(days=3)))
    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    experiment = client.get_experiment_by_name("fraudlens")
    assert experiment is not None
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.data.tags["stage"] == "features"
    assert run.data.params["label_delay_days"] == "3.0"
    assert run.data.params["n_features"] == str(len(FEATURE_SPECS))
    assert "null_share_user_amount_zscore" in run.data.metrics

    monkeypatch.setenv("FRAUDLENS_DATA_DIR", str(settings.data_dir))
    assert features.main(["--no-mlflow", "--prior-strength", "5"]) == 0
    assert '"prior_strength": 5.0' in capsys.readouterr().out


def test_existing_feature_columns_are_refused(settings: Settings) -> None:
    layout = DataLayout(settings.data_dir)
    path = layout.gold_split("val")
    pl.read_parquet(path).with_columns(new_device=pl.lit(1.0)).write_parquet(path)
    with pytest.raises(ValueError, match="already has feature columns"):
        features.run(settings, FeatureConfig(), use_mlflow=False)


def test_models_train_on_the_features_once_they_exist(settings: Settings) -> None:
    layout = DataLayout(settings.data_dir)
    assert not set(feature_names()) & set(model_inputs_for(load_split(layout, "train")).columns)
    features.run(settings, FeatureConfig(), use_mlflow=False)
    inputs = model_inputs_for(load_split(layout, "train"))
    assert set(feature_names()) <= set(inputs.numeric)
    outcome = baseline_lr.run(settings, use_mlflow=False)
    assert set(feature_names()) <= set(outcome.model.feature_names)


def test_feature_tables_from_a_lazy_pruned_scan_match_the_full_table(settings: Settings) -> None:
    """FL-27: the lazy, column-pruned build gives exactly the features of the eager one."""
    layout = DataLayout(settings.data_dir)
    silver = pl.read_parquet(layout.silver_transactions)
    expected = compute_features(silver, FEATURE_SPECS, FeatureConfig())
    lazy = features.build_feature_tables(layout, FeatureConfig())  # scans silver lazily
    for split, table in lazy.items():
        ids = pl.read_parquet(layout.gold_split(split)).select("transaction_id")
        want = ids.join(expected, on="transaction_id", how="left", maintain_order="left")
        assert table.select(want.columns).equals(want), split


def test_rerunning_features_writes_byte_identical_files(settings: Settings) -> None:
    """FL-27: the output is reproducible, so a speed-up can be proven by file hashes."""
    from fraudlens.core.versioning import file_sha256  # noqa: PLC0415

    layout = DataLayout(settings.data_dir)
    features.run(settings, FeatureConfig(), use_mlflow=False)
    first = {s: file_sha256(features.features_path(layout, s)) for s in ("train", "val", "test")}
    for cached in layout.gold_dir.glob("timeline_features.*"):
        cached.unlink()
    features.run(settings, FeatureConfig(), use_mlflow=False)
    second = {s: file_sha256(features.features_path(layout, s)) for s in ("train", "val", "test")}
    assert first == second


@pytest.mark.parametrize("broken", ['{"source":', "null", "{}", "old"])
def test_timeline_cache_recovers_from_incomplete_or_old_metadata(
    settings: Settings, broken: str
) -> None:
    layout = DataLayout(settings.data_dir)
    config = FeatureConfig()
    first = features.build_feature_tables(layout, config)
    path = layout.gold_dir / "timeline_features.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if broken == "old":
        meta["source"]["format"] = 1
        broken = json.dumps(meta)
    path.write_text(broken, encoding="utf-8")
    rebuilt = features.build_feature_tables(layout, config)
    assert first["val"].equals(rebuilt["val"])
    assert json.loads(path.read_text(encoding="utf-8"))["source"]["format"] == 2
