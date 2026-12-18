"""``make retrain``, ``make ab-analysis`` and ``make promote`` on the fixture (FL-21)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest
from mlflow.tracking import MlflowClient

from fraudlens.core.abtest import CONTROL, TREATMENT
from fraudlens.core.layout import DataLayout
from fraudlens.core.replay import ATTACK_ID_BASE, AttackConfig, injected_rows
from fraudlens.core.serving import ServingBundle
from fraudlens.core.splits import EVENT_TIME
from fraudlens.core.time import REFERENCE_START
from fraudlens.training import promote, retrain
from fraudlens.training.distill import REGISTERED_MODEL
from tests.conftest import workspace_settings

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- pieces -------------------------------------------------------------------------------------


def test_attack_rows_get_silver_columns_and_their_own_event_seconds() -> None:
    silver = pl.DataFrame(
        {
            "transaction_id": [1],
            "event_time": [REFERENCE_START + timedelta(seconds=50)],
            "event_seconds": [50],
            "is_fraud": [0],
            "amount": [1.0],
            "user_key": ["u"],
            "device_key": ["d"],
        },
        schema_overrides={"is_fraud": pl.Int8, "event_time": pl.Datetime("us", "UTC")},
    )
    attacks = pl.DataFrame(
        {
            "transaction_id": [ATTACK_ID_BASE],
            "event_time": [REFERENCE_START + timedelta(seconds=900)],
            "event_seconds": [50],  # copied from the template row
            "is_fraud": [True],
            "amount": [2.5],
            "user_key": ["u"],
            "scenario": ["velocity_attack"],
        },
        schema_overrides={"event_time": pl.Datetime("us", "UTC")},
    )
    aligned = retrain.align_attacks(attacks, silver)
    assert aligned.schema == silver.schema
    assert aligned["event_seconds"].to_list() == [900]
    assert aligned["is_fraud"].to_list() == [1]
    assert aligned["device_key"].to_list() == [None]


def test_window_is_cut_by_time() -> None:
    times = [REFERENCE_START + timedelta(minutes=i) for i in range(20)]
    ids = [*range(15), *(ATTACK_ID_BASE + i for i in range(5))]
    recent = pl.DataFrame({"transaction_id": ids[::-1], "event_time": times[::-1]})
    window = retrain.split_window(recent, retrain.RetrainConfig(labelled_fraction=0.5))
    assert window.holdout.to_list() == ids[10:]
    assert window.early.to_list() == ids[8:10]
    assert window.fit_recent.to_list() == ids[:8]
    assert window.cutoff == times[9]
    assert window.attack_rows == 5
    with pytest.raises(ValueError, match="at least 10"):
        retrain.split_window(recent.head(5), retrain.RetrainConfig())


@pytest.mark.parametrize(
    "kwargs", [{"labelled_fraction": 1.0}, {"early_fraction": 0.0}, {"review_rate": 0.0}]
)
def test_config_rejects_impossible_settings(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        retrain.RetrainConfig(**kwargs)  # type: ignore[arg-type]


# --- end to end -----------------------------------------------------------------------------------


@pytest.fixture
def workspace(served_root: Path, tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    shutil.copytree(served_root, root)
    return root


def test_retrain_writes_a_drop_in_candidate_and_registers_it(workspace: Path) -> None:
    settings = workspace_settings(workspace).model_copy(update={"bundle_dir": workspace / "bundle"})
    layout = DataLayout(settings.data_dir)
    test_rows = pl.read_parquet(layout.gold_split("test")).sort(EVENT_TIME).to_dicts()
    span = (test_rows[-1][EVENT_TIME] - test_rows[0][EVENT_TIME]).total_seconds() / 60
    # starts at 40% of the rows and lasts past the end, so it straddles the label cutoff
    attack = AttackConfig(
        start_seconds=0.4 * len(test_rows) / 50, users=5, per_user=6, minutes=span, seed=3
    )
    attacks_path = workspace / "attacks.parquet"
    _script("replay").write_attacks(injected_rows(test_rows, rps=50, attack=attack), attacks_path)

    outcome = retrain.run(settings, attacks_path, retrain.RetrainConfig(epochs=1, device="cpu"))

    bundle = ServingBundle.load(settings.bundle_dir)
    candidate_dir = settings.bundle_dir / retrain.CANDIDATE_DIR
    card = json.loads((candidate_dir / "student.json").read_text(encoding="utf-8"))
    champion = json.loads((settings.bundle_dir / "student.json").read_text(encoding="utf-8"))
    for key in ("numeric_columns", "categorical_columns", "vocab_sizes", "history", "params"):
        assert card[key] == champion[key]
    assert card["retrained_from"] == bundle.label
    assert card["window"]["attack_rows"] == 30
    assert 0 < card["window"]["attack_rows_holdout"] < 30
    assert outcome.window["holdout"] > 0
    assert outcome.parity_max_abs < 1e-4
    assert outcome.candidate.recall.transactions == outcome.window["holdout"]
    assert outcome.candidate.attack_recall.transactions > 0
    report = (settings.reports_dir / retrain.REPORT_FILE).read_text(encoding="utf-8")
    assert "| Candidate |" in report

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    version = client.get_model_version_by_alias(REGISTERED_MODEL, "candidate").version
    assert str(version) == card["model_version"] == outcome.candidate_version
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version) == (
        bundle.model_version
    )

    evidence = workspace / "ab.json"
    first = datetime.fromisoformat(card["window"]["labels_until"])
    proof = {
        "eligible": True,
        "versions": {"control": bundle.label, "treatment": f"{REGISTERED_MODEL}:{version}"},
        "first_event_time": first.isoformat(),
    }
    report = {"verdict": "promote", "evidence": proof}
    with pytest.raises(ValueError, match="fresh holdout"):
        promote.validate_evidence(report, card, bundle.model_version, str(version))
    proof["first_event_time"] = (first + timedelta(seconds=1)).isoformat()
    evidence.write_text(json.dumps(report), encoding="utf-8")
    previous, new = promote.deploy(settings, client, evidence, None)
    assert (previous, new) == (bundle.model_version, card["model_version"])
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version) == new
    assert ServingBundle.load(settings.bundle_dir).model_version == new
    assert promote.deploy(settings, client, evidence, previous) == (new, previous)
    assert ServingBundle.load(settings.bundle_dir).label == bundle.label


def test_ab_analysis_reads_arms_and_shadow_scores(tmp_path: Path) -> None:
    ab = _script("ab_analysis")
    rng = np.random.default_rng(1)
    n = 4000
    fraud = rng.random(n) < 0.1
    arm = np.where(rng.random(n) < 0.5, TREATMENT, CONTROL)
    noise = rng.random(n)
    champion = np.where(fraud, 0.5 * noise + 0.3, 0.6 * noise)
    candidate = np.where(fraud, 0.5 * noise + 0.5, 0.6 * noise)
    served = np.where(arm == TREATMENT, candidate, champion)
    shadow = np.where(arm == TREATMENT, champion, candidate)
    log = pl.DataFrame(
        {
            "kind": ["score"] * n,
            "status": [200] * n,
            "is_fraud": fraud,
            "fraud_probability": served,
            "shadow_probability": shadow,
            "arm": arm,
        }
    )
    report, data = ab.analyse(log, 0.1)
    assert data["verdict"] == "promote"
    assert data["shadow"]["candidate"]["caught"] > data["shadow"]["champion"]["caught"]
    assert "Verdict: promote" in report

    assert not data["evidence"]["eligible"]
    fresh = log.with_columns(
        pl.Series("transaction_id", range(n)),
        pl.Series("customer_cluster", [str(i) for i in range(n)]),
        pl.lit(REFERENCE_START).alias("event_time"),
        pl.Series("model_version", np.where(arm == TREATMENT, "student:2", "student:1")),
    )
    _, checked = ab.analyse(fresh, 0.1)
    assert checked["evidence"]["eligible"]
    assert checked["evidence"]["cluster_interval"][0] > 0
    duplicated = pl.concat([fresh, fresh.head(1)])
    assert not ab.analyse(duplicated, 0.1)[1]["evidence"]["eligible"]

    path = tmp_path / "run.parquet"
    log.with_columns(pl.lit(CONTROL).alias("arm")).write_parquet(path)
    assert ab.main(["--log", str(path), "--out", str(tmp_path / "ab")]) == 0
    saved = json.loads((tmp_path / "ab" / "ab_test.json").read_text(encoding="utf-8"))
    assert saved["comparison"] is None  # shadow mode: one arm only
    assert saved["shadow"] is not None
    assert ab.main(["--log", str(tmp_path / "missing.parquet")]) == 2
