"""``make retrain``: retrain the student on recent labelled data, including an attack (FL-21).

The champion is the student in ``bundle/``. A replay (``make replay`` with
``--scenario velocity_attack``) leaves the injected attack rows next to its run log; those
rows are the new fraud pattern the champion has not seen. The run

1. rebuilds the timeline: silver plus the attack rows, with the FL-7 point-in-time features
   computed over both, so the attackers' velocity features are what the API saw;
2. encodes every token with the **champion's** scaler and vocabularies, so the candidate
   reads exactly the inputs the champion reads and the API can score both from one
   encoding (shadow mode and the A/B test need that);
3. splits the recent window (the test split plus the attack rows) by time: the first
   ``labelled_fraction`` has labels by now, the rest is the hold-out neither model trained
   on. The last ``early_fraction`` of the labelled part is kept for early stopping;
4. trains a new student with the champion's architecture on the champion's training rows
   (soft targets from the ensemble, as ``make student`` did) plus the labelled recent rows
   (hard labels: no teacher has scored them);
5. compares champion and candidate on the hold-out: PR-AUC, recall at a fixed review rate,
   and recall on the attack rows alone;
6. exports the candidate to ONNX, checks parity, registers it as a new
   ``fraudlens-student`` version with the MLflow alias ``candidate`` (the served version gets
   ``champion`` if it has no alias yet), and writes ``bundle/candidate/`` and
   ``reports/retrain.md``.

The API loads ``bundle/candidate/`` with ``FRAUDLENS_CANDIDATE_DIR``: in shadow mode first,
then in an A/B test (ADR-0017).

Usage: ``python -m fraudlens.training.retrain --attacks build/replay/run_attacks.parquet
[--labelled-fraction 0.5] [--epochs 10] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.abtest import ArmRecall, recall_at_review_rate, review_indices
from fraudlens.core.evaluation import EvalResult
from fraudlens.core.features import FEATURE_SPECS, compute_features
from fraudlens.core.layout import DataLayout
from fraudlens.core.model_inputs import add_row_features
from fraudlens.core.replay import ATTACK_ID_BASE
from fraudlens.core.sequences import SequenceConfig, log_time_gaps, user_histories
from fraudlens.core.serving import ServingBundle
from fraudlens.core.time import REFERENCE_START
from fraudlens.core.versioning import file_sha256, read_version
from fraudlens.models.student import STUDENT_INPUTS, StudentConfig, StudentModel
from fraudlens.training.distill import (
    CARD_FILE,
    EVAL_BATCH,
    ONNX_FILE,
    REGISTERED_MODEL,
    SoftLoss,
    TeacherDataset,
    distillation_loss,
    export_onnx,
    log_student,
    parity,
    to_numpy,
)
from fraudlens.training.ensemble import ensemble_dir
from fraudlens.training.model_run import evaluate_scores
from fraudlens.training.policy import fit_policy
from fraudlens.training.provenance import run_tags
from fraudlens.training.sequences import (
    TIME_COLUMN,
    USER_COLUMN,
    SequenceMetadata,
    SequenceStore,
    SplitArrays,
    _encode,
    _rows_for,
    _save_split,
    _scaler_json,
    make_loader,
)
from fraudlens.training.trainer import Trainer, TrainerConfig, TrainResult, seed_everything

REPORT_FILE = "retrain.md"
CANDIDATE_DIR = "candidate"
CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"
FIT, EARLY, HOLDOUT = "fit", "early", "holdout"


@dataclass(frozen=True)
class RetrainConfig:
    labelled_fraction: float = 0.5  # of the recent window whose labels have arrived
    early_fraction: float = 0.2  # of the labelled part, held for early stopping
    review_rate: float = 0.02  # share of transactions analysts review (recall is measured here)
    alpha: float = 0.5  # weight of the hard-label loss, as in make student
    temperature: float = 2.0
    soft: SoftLoss = "kl"
    epochs: int = 10
    batch_size: int = 512
    lr: float = 2e-3
    patience: int = 3
    seed: int = 42
    device: str = "auto"
    parity_rows: int = 1000
    parity_tol: float = 1e-4

    def __post_init__(self) -> None:
        for name in ("labelled_fraction", "early_fraction"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                msg = f"{name} must be in (0, 1), got {value}"
                raise ValueError(msg)
        if not 0.0 < self.review_rate <= 1.0:
            msg = f"review_rate must be in (0, 1], got {self.review_rate}"
            raise ValueError(msg)


@dataclass(frozen=True)
class ModelScore:
    """One model on the hold-out."""

    result: EvalResult
    recall: ArmRecall  # at the review rate, every hold-out row
    attack_recall: ArmRecall  # at the same threshold share, attack rows only


@dataclass(frozen=True)
class RetrainOutcome:
    config: RetrainConfig
    champion_label: str
    candidate_version: str
    window: Mapping[str, Any]
    train: TrainResult
    champion: ModelScore
    candidate: ModelScore
    parity_max_abs: float
    candidate_dir: Path
    run_id: str = ""
    notes: list[str] = field(default_factory=list)


# --- data -----------------------------------------------------------------------------------


def align_attacks(attacks: pl.DataFrame, silver: pl.DataFrame) -> pl.DataFrame:
    """The injected rows in the silver schema, with ``event_seconds`` from their new times.

    An attack row copies a real row of its victim, so its ``event_seconds`` is the template's;
    the timeline orders by ``event_seconds``, so it is recomputed from ``event_time``.
    """
    columns = []
    for name, dtype in silver.schema.items():
        if name in attacks.columns:
            columns.append(attacks[name].cast(dtype, strict=False))
        else:
            columns.append(pl.Series(name, [None] * attacks.height, dtype=dtype))
    aligned = pl.DataFrame(columns)
    seconds = (pl.col("event_time") - pl.lit(REFERENCE_START)).dt.total_seconds()
    return aligned.with_columns(seconds.cast(silver.schema[TIME_COLUMN]).alias(TIME_COLUMN))


def extended_timeline(
    silver: pl.DataFrame, attacks: pl.DataFrame | None, bundle: ServingBundle
) -> pl.DataFrame:
    """Silver (plus attacks) with point-in-time features and row-local columns, by time."""
    frame = silver if attacks is None else pl.concat([silver, align_attacks(attacks, silver)])
    frame = frame.sort(TIME_COLUMN, "transaction_id", maintain_order=True)
    features = compute_features(frame, FEATURE_SPECS, bundle.feature_config)
    joined = frame.join(features, on="transaction_id", how="left", maintain_order="left")
    return add_row_features(joined)


@dataclass(frozen=True)
class Window:
    """Transaction ids of each part, in time order."""

    fit_recent: pl.Series
    early: pl.Series
    holdout: pl.Series
    cutoff: datetime
    attack_rows: int

    @property
    def holdout_attack_rows(self) -> int:
        return int((self.holdout >= ATTACK_ID_BASE).sum())

    def describe(self) -> dict[str, Any]:
        return {
            "fit_recent": self.fit_recent.len(),
            "early": self.early.len(),
            "holdout": self.holdout.len(),
            "labels_until": self.cutoff.isoformat(),
            "attack_rows": self.attack_rows,
            "attack_rows_labelled": self.attack_rows - self.holdout_attack_rows,
            "attack_rows_holdout": self.holdout_attack_rows,
        }


def split_window(recent: pl.DataFrame, config: RetrainConfig) -> Window:
    """Cut the recent window by time into labelled (fit, early) and hold-out rows."""
    ordered = recent.sort("event_time", "transaction_id")
    n = ordered.height
    if n < 10:
        msg = f"the recent window has {n} rows; need at least 10"
        raise ValueError(msg)
    labelled = max(2, math.floor(n * config.labelled_fraction))
    times = ordered["event_time"].to_list()
    while labelled > 0 and times[labelled - 1] == times[labelled]:
        labelled -= 1
    early = max(1, math.floor(labelled * config.early_fraction))
    while early < labelled and times[labelled - early - 1] == times[labelled - early]:
        early += 1
    if early >= labelled:
        raise ValueError("not enough distinct timestamps for a disjoint holdout")
    ids = ordered["transaction_id"]
    return Window(
        fit_recent=ids[: labelled - early],
        early=ids[labelled - early : labelled],
        holdout=ids[labelled:],
        cutoff=ordered["event_time"][labelled - 1],
        attack_rows=int((ids >= ATTACK_ID_BASE).sum()),
    )


def write_workspace(
    out: Path,
    frame: pl.DataFrame,
    bundle: ServingBundle,
    parts: Mapping[str, pl.Series],
    data_version: str,
) -> SequenceStore:
    """A ``gold/sequences``-shaped folder for ``parts``, encoded with the champion's encoders."""
    histories = user_histories(
        frame[USER_COLUMN], frame[TIME_COLUMN], SequenceConfig(max_len=bundle.history)
    )
    gaps = log_time_gaps(histories, frame[TIME_COLUMN].to_numpy())
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens_numeric.npy", bundle.scaler.transform(frame))
    np.save(out / "tokens_categorical.npy", _encode(frame, bundle.vocabularies))
    labels = frame["is_fraud"].cast(pl.Int8).to_numpy()
    tx_ids = frame["transaction_id"].to_numpy().astype(np.int64)
    row_of = pl.DataFrame({"transaction_id": frame["transaction_id"]}).with_row_index("row")
    rows_per_part: dict[str, int] = {}
    for name, ids in parts.items():
        rows = _rows_for(row_of, ids)
        rows_per_part[name] = int(rows.size)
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
    (out / "scaler.json").write_text(_scaler_json(bundle.scaler), encoding="utf-8")
    metadata = SequenceMetadata(
        max_len=bundle.history,
        numeric_columns=bundle.scaler.columns,
        categorical_columns=tuple(v.column for v in bundle.vocabularies),
        vocab_sizes=tuple(v.size for v in bundle.vocabularies),
        numeric_width=bundle.scaler.width,
        data_version=data_version,
        rows=rows_per_part,
    )
    (out / "metadata.json").write_text(metadata.to_json(), encoding="utf-8")
    return SequenceStore(out)


def fit_targets(
    layout: DataLayout, train_ids: pl.Series, recent_labels: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64] | None, bool]:
    """Soft targets for the champion's training rows (the ensemble's scores, if
    ``make ensemble`` left them) followed by the recent rows' labels."""
    recent = np.asarray(recent_labels, dtype=np.float64)
    path = ensemble_dir(layout) / "teacher_train.parquet"
    if path.exists():
        teacher = pl.read_parquet(path)
        if teacher["transaction_id"].to_list() == train_ids.to_list():
            soft = teacher["teacher_probability"].to_numpy().astype(np.float64)
            return np.concatenate([soft, recent]), True
    return None, False


# --- scoring ---------------------------------------------------------------------------------


def score_onnx(runtime: OnnxModel, dataset: TeacherDataset) -> npt.NDArray[np.float64]:
    loader = make_loader(dataset, batch_size=EVAL_BATCH, shuffle=False, seed=0)
    parts = [runtime.predict_tensors(to_numpy(batch)) for batch in loader]
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts).astype(np.float64)


def model_score(
    name: str,
    frame: pl.DataFrame,
    scores: npt.NDArray[np.float64],
    settings: Settings,
    rate: float,
) -> ModelScore:
    labels = frame["is_fraud"].to_numpy().astype(bool)
    attack = (frame["transaction_id"] >= ATTACK_ID_BASE).to_numpy()
    overall = recall_at_review_rate(name, scores, labels, rate)
    flagged = np.zeros(scores.size, dtype=bool)
    flagged[review_indices(scores, rate)] = True
    caught = int((flagged & attack & labels).sum())
    frauds = int((attack & labels).sum())
    return ModelScore(
        result=evaluate_scores(frame, scores, settings),
        recall=overall,
        attack_recall=ArmRecall(name, int(attack.sum()), frauds, caught, overall.threshold),
    )


# --- the run -----------------------------------------------------------------------------------


def run(  # noqa: PLR0915 - one recipe, read top to bottom
    settings: Settings,
    attacks_path: Path | None,
    config: RetrainConfig | None = None,
    *,
    use_mlflow: bool = True,
    out_dir: Path | None = None,
) -> RetrainOutcome:
    config = config or RetrainConfig()
    layout = DataLayout(settings.data_dir)
    bundle = ServingBundle.load(settings.bundle_dir)
    card = json.loads((settings.bundle_dir / CARD_FILE).read_text(encoding="utf-8"))
    meta = SequenceStore.open(layout).metadata
    if (
        bundle.data_version != meta.data_version
        or card.get("split_hashes") != meta.split_hashes
        or bundle.encoder_hash != meta.encoder_hash
        or card.get("feature_config") != meta.feature_config
    ):
        raise ValueError("retraining inputs differ from champion")
    notes: list[str] = []

    silver = pl.read_parquet(layout.silver_transactions)
    attacks = None
    if attacks_path is not None:
        attacks = pl.read_parquet(attacks_path)
    else:
        notes.append("No attack rows were given: the window is the test split alone.")
    frame = extended_timeline(silver, attacks, bundle)

    train_ids = pl.read_parquet(layout.gold_split("train"), columns=["transaction_id"])[
        "transaction_id"
    ]
    recent_ids = pl.read_parquet(layout.gold_split("test"), columns=["transaction_id"])[
        "transaction_id"
    ]
    if attacks is not None:
        recent_ids = pl.concat([recent_ids, attacks["transaction_id"].cast(pl.Int64)])
    recent = frame.filter(pl.col("transaction_id").is_in(recent_ids.implode()))
    window = split_window(recent, config)
    if attacks is not None and not 0 < window.holdout_attack_rows < window.attack_rows:
        notes.append(
            "The attack does not straddle the label cutoff, so the candidate either never saw "
            "it or is never tested on it. Replay with a later --start or a longer "
            "--attack-minutes, or change --labelled-fraction."
        )

    fit_ids = pl.concat([train_ids, window.fit_recent])
    data_version = read_version(layout.version_file)
    workspace = settings.checkpoint_dir / "retrain" / "sequences"
    store = write_workspace(
        workspace,
        frame,
        bundle,
        {FIT: fit_ids, EARLY: window.early, HOLDOUT: window.holdout},
        data_version,
    )
    recent_labels = np.asarray(store.split(FIT).labels)[train_ids.len() :]
    targets, soft = fit_targets(layout, train_ids, recent_labels)
    if targets is None:
        notes.append(
            "No ensemble scores matched the training split, so every row trained on its label."
        )
        targets = np.asarray(store.split(FIT).labels, dtype=np.float64)
    history = bundle.history
    datasets = {
        FIT: TeacherDataset(store, FIT, targets, history),
        EARLY: TeacherDataset(store, EARLY, np.asarray(store.split(EARLY).labels), history),
        HOLDOUT: TeacherDataset(store, HOLDOUT, np.asarray(store.split(HOLDOUT).labels), history),
    }

    # --- train a new student with the champion's architecture --------------------------------
    seed_everything(config.seed)
    params = {**card["params"], "history": history}
    student_config = StudentConfig(**params)
    meta = store.metadata
    model = StudentModel(meta.numeric_width, meta.vocab_sizes, student_config)
    trainer = Trainer(
        model,
        distillation_loss(config.alpha if soft else 1.0, config.temperature, config.soft),
        TrainerConfig(
            epochs=config.epochs,
            batch_size=config.batch_size,
            lr=config.lr,
            patience=config.patience,
            device=config.device,
        ),
        target_key="target",
    )
    train_loader = make_loader(
        datasets[FIT], batch_size=config.batch_size, shuffle=True, seed=config.seed
    )
    early_loader = make_loader(datasets[EARLY], batch_size=EVAL_BATCH, shuffle=False, seed=0)
    y_early = np.asarray(store.split(EARLY).labels)
    train_result = trainer.fit(train_loader, early_loader, y_early)
    model.cpu().eval()

    # --- champion vs candidate on the hold-out -------------------------------------------------
    holdout_frame = frame.join(
        pl.DataFrame({"transaction_id": window.holdout}).with_row_index("order"),
        on="transaction_id",
    ).sort("order")
    champion_scores = score_onnx(OnnxModel(bundle.onnx_path), datasets[HOLDOUT])
    if bundle.policy:
        champion_scores = bundle.policy.apply(champion_scores)
    champion = model_score("champion", holdout_frame, champion_scores, settings, config.review_rate)

    # --- export and register -------------------------------------------------------------------
    out = out_dir or settings.bundle_dir / CANDIDATE_DIR
    onnx_path = out / ONNX_FILE
    example = datasets[FIT].__getitems__(list(range(min(4, len(datasets[FIT])))))
    export_onnx(model, example, onnx_path)
    worst, checked = parity(model, OnnxModel(onnx_path), datasets[FIT], config.parity_rows)
    if worst > config.parity_tol:
        msg = f"ONNX and PyTorch differ by {worst:.2e} (> {config.parity_tol:.0e}) on {checked}"
        raise AssertionError(msg)

    early_frame = frame.join(
        pl.DataFrame({"transaction_id": window.early}).with_row_index("order"), on="transaction_id"
    ).sort("order")
    runtime = OnnxModel(onnx_path)
    policy = fit_policy(
        score_onnx(runtime, datasets[EARLY]), y_early, early_frame["amount"].to_numpy(), settings
    )
    candidate_scores = score_onnx(runtime, datasets[HOLDOUT])
    candidate = model_score(
        "candidate", holdout_frame, policy.apply(candidate_scores), settings, config.review_rate
    )
    new_card = {
        **card,
        "policy": policy.to_dict(),
        "onnx_sha256": file_sha256(onnx_path),
        "inputs": list(STUDENT_INPUTS),
        "params": student_config.params(),
        "data_version": data_version,
        "retrained_from": bundle.label,
        "window": window.describe(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    run_id, version = "", "candidate"
    if use_mlflow:
        with build_metrics_sink(settings, run_name="retrain-student") as sink:
            run_id = sink.run_id
            sink.set_tags(
                {**run_tags(layout.version_file), "stage": "retrain", "model": REGISTERED_MODEL}
            )
            sink.log_params(
                {
                    "retrained_from": bundle.label,
                    "labelled_fraction": config.labelled_fraction,
                    "review_rate": config.review_rate,
                    "attack_rows": window.attack_rows,
                    "soft_targets": soft,
                    "epochs": config.epochs,
                    "seed": config.seed,
                }
            )
            sink.log_metrics(_metrics(champion, candidate, train_result, worst))
            version = log_student(new_card, onnx_path, run_id)
            notes.extend(set_aliases(version, bundle.model_version))
    new_card["model_version"] = version
    (out / CARD_FILE).write_text(json.dumps(new_card, indent=2), encoding="utf-8")

    outcome = RetrainOutcome(
        config=config,
        champion_label=bundle.label,
        candidate_version=version,
        window=window.describe(),
        train=train_result,
        champion=champion,
        candidate=candidate,
        parity_max_abs=worst,
        candidate_dir=out,
        run_id=run_id,
        notes=notes,
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / REPORT_FILE).write_text(render_report(outcome), encoding="utf-8")
    return outcome


def _metrics(
    champion: ModelScore, candidate: ModelScore, train: TrainResult, parity_max_abs: float
) -> dict[str, float]:
    values: dict[str, float] = {
        "best_epoch": float(train.best_epoch),
        "parity_max_abs": parity_max_abs,
        **champion.result.metrics(prefix="holdout_champion_"),
        **candidate.result.metrics(prefix="holdout_candidate_"),
        "holdout_champion_recall_at_rate": champion.recall.recall,
        "holdout_candidate_recall_at_rate": candidate.recall.recall,
        "holdout_champion_attack_recall": champion.attack_recall.recall,
        "holdout_candidate_attack_recall": candidate.attack_recall.recall,
    }
    return {k: v for k, v in values.items() if not math.isnan(v)}


def set_aliases(candidate_version: str, served_version: str) -> list[str]:
    """``candidate`` on the new version; ``champion`` on the served one if nothing has it."""
    client = MlflowClient()
    client.set_registered_model_alias(REGISTERED_MODEL, CANDIDATE_ALIAS, candidate_version)
    notes = [f"MLflow alias `{CANDIDATE_ALIAS}` -> version {candidate_version}."]
    try:
        client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    except MlflowException:
        if served_version.isdigit():
            client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, served_version)
            notes.append(f"MLflow alias `{CHAMPION_ALIAS}` -> version {served_version} (served).")
    return notes


# --- the report --------------------------------------------------------------------------------


def _num(value: float, spec: str = ".4f") -> str:
    return "n/a" if math.isnan(value) else format(value, spec)


def _recall(r: ArmRecall) -> str:
    return f"{_num(r.recall, '.1%')} ({r.caught} of {r.frauds})"


def render_report(outcome: RetrainOutcome) -> str:
    c, n = outcome.champion, outcome.candidate
    rate = outcome.config.review_rate
    w = outcome.window
    lines = [
        "# Retraining on recent labelled data (FL-21)",
        "",
        f"Champion: `{outcome.champion_label}`. Candidate: `{REGISTERED_MODEL}` version "
        f"`{outcome.candidate_version}`, in `{outcome.candidate_dir}`.",
        "",
        f"The recent window (test split plus {w['attack_rows']} injected attack rows) was cut "
        f"by time. Labels are assumed to have arrived until {w['labels_until']}: "
        f"{w['fit_recent']} of those rows were added to training and {w['early']} kept for "
        f"early stopping. The {w['holdout']} later rows are the hold-out below; neither "
        "model trained on them.",
        "",
        f"| Hold-out | PR-AUC | Recall at {rate:.0%} reviewed | Attack recall at the same "
        "threshold |",
        "| --- | ---: | ---: | ---: |",
        f"| Champion | {_num(c.result.pr_auc)} | {_recall(c.recall)} | "
        f"{_recall(c.attack_recall)} |",
        f"| Candidate | {_num(n.result.pr_auc)} | {_recall(n.recall)} | "
        f"{_recall(n.attack_recall)} |",
        "",
        f"Best epoch {outcome.train.best_epoch}. ONNX parity: max difference "
        f"{outcome.parity_max_abs:.1e}.",
        "",
        "This is an offline check on one hold-out. The decision to promote comes from the "
        "A/B test on live traffic (`make ab-analysis`, ADR-0017).",
    ]
    if outcome.notes:
        lines += ["", "Notes:", "", *(f"- {note}" for note in outcome.notes)]
    if outcome.run_id:
        lines += ["", f"MLflow run `{outcome.run_id}`."]
    return "\n".join(lines) + "\n"


# --- CLI -----------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--attacks", type=Path, default=None, help="attack rows of a replay")
    parser.add_argument("--labelled-fraction", type=float, default=0.5)
    parser.add_argument("--early-fraction", type=float, default=0.2)
    parser.add_argument("--review-rate", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None, help="default: <bundle>/candidate")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    attacks = args.attacks
    if attacks is not None and not attacks.exists():
        print(f"{attacks} not found: run make replay with --scenario velocity_attack first")
        return 2
    config = RetrainConfig(
        labelled_fraction=args.labelled_fraction,
        early_fraction=args.early_fraction,
        review_rate=args.review_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    outcome = run(Settings(), attacks, config, use_mlflow=not args.no_mlflow, out_dir=args.out)
    print(render_report(outcome))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
