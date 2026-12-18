import importlib.util
import math
import shutil
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from fraudlens.core.datasets import IeeeCisSpec
from fraudlens.core.layout import DataLayout
from fraudlens.training import data_pipeline, eda
from tests.fixtures.make_fixture import build_silver_fixture

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def silver() -> pl.DataFrame:
    return build_silver_fixture()


def test_overview(silver: pl.DataFrame) -> None:
    ov = eda.overview(silver)
    assert ov.rows == 2_000
    assert math.isclose(ov.fraud_rate, ov.fraud_rows / ov.rows)
    assert math.isclose(ov.legit_per_fraud, (ov.rows - ov.fraud_rows) / ov.fraud_rows)
    assert 150 < ov.days < 190


def test_weekly_rate_counts_every_row(silver: pl.DataFrame) -> None:
    weekly = eda.weekly_fraud_rate(silver)
    assert weekly["rows"].sum() == silver.height
    assert weekly["fraud_rate"].is_between(0, 1).all()


def test_amount_by_class_has_both_classes(silver: pl.DataFrame) -> None:
    table = eda.amount_by_class(silver)
    assert table["is_fraud"].to_list() == [0, 1]
    assert (table["p25"] <= table["median"]).all()


def test_missingness_is_sorted_and_positive(silver: pl.DataFrame) -> None:
    table = eda.missingness(silver)
    assert table["missing"].is_sorted(descending=True)
    assert (table["missing"] > 0).all()
    assert "transaction_id" not in table["column"].to_list()


def test_missingness_signal_on_a_hand_made_frame() -> None:
    frame = pl.DataFrame({"x": [None, None, 1.0, 1.0], "is_fraud": [1, 0, 0, 0]})
    assert eda.missingness_signal(frame, "x") == (0.5, 0.0)


def test_category_risk_filters_small_groups() -> None:
    frame = pl.DataFrame({"c": ["a"] * 40 + ["b"] * 5, "is_fraud": [1] * 4 + [0] * 41})
    table = eda.category_risk(frame, "c", min_rows=30)
    assert table["value"].to_list() == ["a"]
    assert table["fraud_rate"].item() == pytest.approx(0.1)


def test_insights_are_built_from_the_data(silver: pl.DataFrame) -> None:
    found = eda.insights(silver)
    assert len(found) >= 5
    ov = eda.overview(silver)
    assert f"{ov.fraud_rate:.2%}" in found[0].finding
    assert all(i.feature_idea for i in found)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eda_script", ROOT / "scripts" / "eda.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_and_charts_render(tmp_path: Path, raw_ieee_dir: Path) -> None:
    layout = DataLayout(tmp_path / "data")
    shutil.copytree(raw_ieee_dir, layout.raw_dir("ieee-cis"))

    class NoDownload:
        def download(self, *_args: object) -> None:
            raise AssertionError

    data_pipeline.run(IeeeCisSpec(), layout, NoDownload())
    script = _load_script()
    report = script.write_report(layout.root, tmp_path / "docs", synthetic=True)
    text = report.read_text(encoding="utf-8")
    assert "Synthetic data" in text
    assert text.count("![") == 4
    for image in ("fraud_rate_by_week", "amount_by_class", "missingness_top20", "category_risk"):
        assert (tmp_path / "docs" / "img" / f"eda_{image}.png").stat().st_size > 1_000
    assert "## Insights and feature ideas" in text
