"""``make bundle``: assemble the directory the scoring API serves (FL-18).

Run ``make student`` first. The bundle holds

* the registered ``fraudlens-student`` (``student.onnx`` and its card ``student.json``);
* ``scaler.json`` and ``vocabularies.json`` from ``gold/sequences`` (the token encoding the
  student was trained on);
* calibration and thresholds measured on this ONNX student;
* ``surrogate.json``: a ridge regression on the student's logit that gives the reasons
  (ADR-0013), fitted on train rows and checked on validation rows;
* ``bundle.json``: versions, history length and the feature config;
* ``score_reference.json``: the student's scores on the validation sample, the reference
  the drift job (FL-20) compares live scores with.

It also writes ``reports/bundle.md`` with the surrogate's fidelity. The Docker image copies
the directory in (``FRAUDLENS_BUNDLE_DIR``, default ``bundle/``).

Usage: ``python -m fraudlens.training.bundle [--model-version champion] [--rows 50000]
[--alpha 0.001] [--output bundle] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.layout import DataLayout
from fraudlens.core.policy import StudentPolicy
from fraudlens.core.serving import (
    BUNDLE_FILE,
    ONNX_FILE,
    SCALER_FILE,
    SURROGATE_FILE,
    VOCAB_FILE,
    ServingBundle,
    bundle_metadata,
)
from fraudlens.core.surrogate import LinearSurrogate, fit_surrogate, r2_score
from fraudlens.core.versioning import file_sha256
from fraudlens.models.student import STUDENT_INPUTS
from fraudlens.training.artifacts import parse_settings
from fraudlens.training.distill import REGISTERED_MODEL, load_spec, to_numpy
from fraudlens.training.provenance import run_tags
from fraudlens.training.sequences import SequenceDataset, SequenceStore, sequences_dir

REPORT_FILE = "bundle.md"
CARD_FILE = "student.json"
#: The student's validation scores, for the drift job (FL-20).
SCORE_REFERENCE_FILE = "score_reference.json"
BATCH = 4096
_EPS = 1e-6


@dataclass(frozen=True)
class BundleConfig:
    model_version: str = "champion"
    rows: int = 50_000  # train rows the surrogate is fitted on (a seeded sample)
    check_rows: int = 20_000  # validation rows its fidelity is measured on
    alpha: float = 1e-3
    seed: int = 42

    def __post_init__(self) -> None:
        if self.rows < 2 or self.check_rows < 2:
            msg = "rows and check_rows must be at least 2"
            raise ValueError(msg)


@dataclass(frozen=True)
class BundleOutcome:
    directory: Path
    bundle: ServingBundle
    fidelity: dict[str, float]
    run_id: str


def _logit(p: npt.ArrayLike) -> npt.NDArray[np.float64]:
    q = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(q / (1 - q))


def _sample(size: int, rows: int, seed: int) -> npt.NDArray[np.int64]:
    if size <= rows:
        return np.arange(size, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(size, rows, replace=False)).astype(np.int64)


def student_rows(
    store: SequenceStore, split: str, indices: npt.NDArray[np.int64], model: OnnxModel, history: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """The current token of each row and the student's probability for it."""
    dataset = SequenceDataset(store, split)
    numeric, categorical, scores = [], [], []
    for start in range(0, indices.size, BATCH):
        batch = dataset.gather(indices[start : start + BATCH].tolist(), history)
        arrays = to_numpy(batch)
        numeric.append(arrays["numeric"][:, -1])
        categorical.append(arrays["categorical"][:, -1].astype(np.int64))
        scores.append(model.predict_tensors(arrays))
    return np.concatenate(numeric), np.concatenate(categorical), np.concatenate(scores)


def score_reference_json(probabilities: npt.ArrayLike, *, split: str) -> str:
    """The scores the drift job compares live scores with, rounded to 6 decimals."""
    values = np.asarray(probabilities, dtype=np.float64).ravel()
    return json.dumps(
        {"split": split, "rows": int(values.size), "scores": np.round(values, 6).tolist()},
        separators=(",", ":"),
    )


def _check_card(card: dict[str, Any], metadata_columns: tuple[tuple[str, ...], ...]) -> None:
    numeric, categorical = metadata_columns
    if tuple(card["inputs"]) != STUDENT_INPUTS:
        msg = f"the registered student reads {card['inputs']}, not {list(STUDENT_INPUTS)}"
        raise ValueError(msg)
    if (
        tuple(card["numeric_columns"]) != numeric
        or tuple(card["categorical_columns"]) != categorical
    ):
        msg = "the registered student was trained on other columns; run make sequences/student"
        raise ValueError(msg)


def _replace_dir(source: Path, target: Path) -> None:
    """Move ``source`` to ``target``, replacing an earlier bundle (never another folder)."""
    if target.exists():
        if any(target.iterdir()) and not (target / BUNDLE_FILE).is_file():
            msg = f"{target} exists and is not a bundle; choose another --output"
            raise FileExistsError(msg)
        # Keep the previous complete bundle until the new directory is in place.
        with tempfile.TemporaryDirectory(dir=target.parent) as backup:
            old = Path(backup) / "previous"
            target.rename(old)
            try:
                source.rename(target)
            except BaseException:
                old.rename(target)
                raise
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))


def _policy(staging: Path, card: dict[str, Any], settings: Settings) -> StudentPolicy:
    if file_sha256(staging / "student.onnx") != card.get("onnx_sha256"):
        raise ValueError("student ONNX checksum mismatch")
    policy = StudentPolicy.load(card["policy"])
    if policy.block_fpr > settings.max_block_fpr or policy.review_rate > settings.review_capacity:
        raise ValueError("registered student exceeds deployment limits")
    return policy


def run(
    settings: Settings,
    config: BundleConfig | None = None,
    *,
    output: Path | None = None,
    use_mlflow: bool = True,
) -> BundleOutcome:
    config = config or BundleConfig()
    layout = DataLayout(settings.data_dir)
    target = output or settings.bundle_dir
    store = SequenceStore.open(layout)
    meta = store.metadata
    spec = load_spec(layout)
    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)

    with tempfile.TemporaryDirectory(dir=target.parent if target.parent.exists() else None) as tmp:
        staging = Path(tmp) / "bundle"
        staging.mkdir()
        version, card = registry.download_student(REGISTERED_MODEL, config.model_version, staging)
        if (
            card.get("encoder_hash") != meta.encoder_hash
            or card.get("feature_config") != meta.feature_config
            or card.get("data_version") != meta.data_version
            or card.get("split_hashes") != meta.split_hashes
            or spec.data_version != meta.data_version
        ):
            raise ValueError("stale student or encoder fingerprint; rebuild from matching data")
        policy = _policy(staging, card, settings)
        _check_card(card, (meta.numeric_columns, meta.categorical_columns))
        if dict(card["teacher"]) != dict(spec.base_models):
            msg = (
                "the registered student was distilled from another ensemble than "
                "gold/ensemble/ensemble.json; run make student again"
            )
            raise ValueError(msg)
        history = int(card["history"])
        for name in (SCALER_FILE, VOCAB_FILE):
            shutil.copyfile(sequences_dir(layout) / name, staging / name)
        model = OnnxModel(staging / ONNX_FILE)

        train_idx = _sample(meta.rows["train"], config.rows, config.seed)
        x_num, x_cat, p_train = student_rows(store, "train", train_idx, model, history)
        p_train = policy.apply(p_train)
        surrogate = fit_surrogate(
            x_num,
            x_cat,
            _logit(p_train),
            numeric_columns=meta.numeric_columns,
            categorical_columns=meta.categorical_columns,
            vocab_sizes=meta.vocab_sizes,
            alpha=config.alpha,
        )
        val_idx = _sample(meta.rows["val"], config.check_rows, config.seed + 1)
        v_num, v_cat, p_val = student_rows(store, "val", val_idx, model, history)
        p_val = policy.apply(p_val)
        fidelity = _fidelity(surrogate, v_num, v_cat, p_val)
        surrogate = replace(surrogate, fidelity=fidelity)
        (staging / SURROGATE_FILE).write_text(surrogate.to_json(), encoding="utf-8")
        (staging / SCORE_REFERENCE_FILE).write_text(
            score_reference_json(p_val, split="val"), encoding="utf-8"
        )

        document = bundle_metadata(
            model_name=REGISTERED_MODEL,
            model_version=version,
            data_version=meta.data_version,
            history=history,
            feature_config=parse_settings(meta.feature_config),
            bands=policy.bands,
            categorical_columns=meta.categorical_columns,
            created_at=datetime.now(UTC),
            extra={
                "policy": policy.to_dict(),
                "checksums": {p.name: file_sha256(p) for p in staging.iterdir() if p.is_file()},
                "teacher": dict(spec.base_models),
                "surrogate_fidelity": fidelity,
            },
        )
        (staging / BUNDLE_FILE).write_text(json.dumps(document, indent=2), encoding="utf-8")
        ServingBundle.load(staging)  # the API must be able to read what we wrote
        _replace_dir(staging, target)

    bundle = ServingBundle.load(target)
    run_id = ""
    if use_mlflow:
        with build_metrics_sink(settings, run_name="serving-bundle") as sink:
            run_id = sink.run_id
            sink.set_tags({**run_tags(layout.version_file), "stage": "bundle"})
            sink.log_params(
                {
                    "student_version": version,
                    "surrogate_alpha": config.alpha,
                    "surrogate_rows": int(train_idx.size),
                    "seed": config.seed,
                }
            )
            sink.log_metrics({f"surrogate_{k}": v for k, v in fidelity.items()})
            sink.log_text((target / BUNDLE_FILE).read_text(encoding="utf-8"), "bundle/bundle.json")
            sink.log_text(
                (target / SURROGATE_FILE).read_text(encoding="utf-8"), "bundle/surrogate.json"
            )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / REPORT_FILE).write_text(
        render_report(bundle, fidelity, run_id), encoding="utf-8"
    )
    return BundleOutcome(directory=target, bundle=bundle, fidelity=fidelity, run_id=run_id)


def _fidelity(
    surrogate: LinearSurrogate,
    numeric: npt.NDArray[np.float32],
    categorical: npt.NDArray[np.int64],
    probabilities: npt.NDArray[np.float64],
) -> dict[str, float]:
    target = _logit(probabilities)
    predicted = surrogate.batch_logits(numeric, categorical)
    return {
        **surrogate.fidelity,
        "r2_val": r2_score(target, predicted),
        "prob_mae_val": float(np.abs(1 / (1 + np.exp(-predicted)) - probabilities).mean()),
        "rows_val": float(target.size),
    }


def render_report(bundle: ServingBundle, fidelity: dict[str, float], run_id: str) -> str:
    files = sorted(p for p in bundle.directory.iterdir() if p.is_file())
    policy = bundle.policy
    if policy is None:
        raise ValueError("missing serving policy")
    sizes = "\n".join(f"| `{p.name}` | {p.stat().st_size:,} |" for p in files)
    return f"""# Serving bundle

Built by `make bundle` for the scoring API (FL-18). MLflow run: `{run_id or "not logged"}`.

| | |
|---|---|
| Model | `{bundle.label}` |
| Data version | `{bundle.data_version}` |
| History | {bundle.history} earlier transactions per user |
| Label delay | {bundle.feature_config.label_delay} |
| Prior strength | {bundle.feature_config.prior_strength:g} |
| Review at | {bundle.bands.review_at:.4f} |
| Block at | {bundle.bands.block_at:.4f} |
| Policy sample block FPR | {policy.block_fpr:.2%} of {policy.legitimate} legitimate rows |
| Policy sample reviewed | {policy.review_rate:.2%} |

## Explanation surrogate

The reasons come from a ridge regression on the student's logit (ADR-0013). How closely
it follows the student:

| Rows | R² of the logit | Mean absolute probability gap |
|---|---|---|
| Train sample ({int(fidelity["rows_fit"]):,} rows, fitted) | {fidelity["r2_fit"]:.3f} | |
| Validation sample ({int(fidelity["rows_val"]):,} rows) | {fidelity["r2_val"]:.3f} \
| {fidelity["prob_mae_val"]:.4f} |

The score itself always comes from the student; the surrogate only orders the reasons.

## Files

| File | Bytes |
|---|---|
{sizes}
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--model-version", default=BundleConfig.model_version)
    parser.add_argument("--rows", type=int, default=BundleConfig.rows)
    parser.add_argument("--alpha", type=float, default=BundleConfig.alpha)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings()
    outcome = run(
        settings,
        BundleConfig(model_version=args.model_version, rows=args.rows, alpha=args.alpha),
        output=args.output,
        use_mlflow=not args.no_mlflow,
    )
    print(
        f"Bundle {outcome.bundle.label} -> {outcome.directory} "
        f"(surrogate R² on validation {outcome.fidelity['r2_val']:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
