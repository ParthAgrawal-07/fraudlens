"""``make compare``: LightGBM vs GRU vs Temporal Transformer on the validation split (FL-14).

Scores the registered ``fraudlens-lgbm`` model and every GRU and Transformer checkpoint in
``checkpoints/`` (one per seed) on the same validation rows, through the FL-5 harness. It
reports every run, the mean and spread over seeds, PR-AUC by user history length and by
amount band, and CPU latency for one transaction at a time. The tables are written between
two markers in ``docs/model_comparison.md``; the written findings outside them are kept.

Usage: ``python -m fraudlens.training.compare [--lgbm-version latest] [--skip-lgbm]
[--latency-samples 300] [--output docs/model_comparison.md] [--no-mlflow]``
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch

from fraudlens.adapters.lightgbm_model import LightgbmModel
from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.bootstrap import build_metrics_sink
from fraudlens.config import Settings
from fraudlens.core.evaluation import average_precision
from fraudlens.core.layout import DataLayout
from fraudlens.core.versioning import read_version
from fraudlens.models import MODEL_KINDS, MODEL_NAMES, ModelKind
from fraudlens.training.checkpoints import load_checkpoint
from fraudlens.training.lgbm import REGISTERED_MODEL
from fraudlens.training.model_run import evaluate_scores, load_split
from fraudlens.training.provenance import run_tags
from fraudlens.training.sequences import SequenceDataset, SequenceStore, make_loader
from fraudlens.training.trainer import predict

FAMILIES = ("lightgbm", "gru", "transformer")
FAMILY_LABELS = {"lightgbm": "LightGBM", "gru": "GRU", "transformer": "Temporal Transformer"}
#: (lowest, highest or None, label); history length is the number of earlier transactions.
HISTORY_BANDS: tuple[tuple[int, int | None, str], ...] = (
    (0, 0, "0"),
    (1, 5, "1-5"),
    (6, 20, "6-20"),
    (21, None, "21+"),
)
#: (lowest, highest or None, label) in US dollars, lowest inclusive.
AMOUNT_BANDS: tuple[tuple[float, float | None, str], ...] = (
    (0.0, 50.0, "under $50"),
    (50.0, 200.0, "$50 to $200"),
    (200.0, 1000.0, "$200 to $1,000"),
    (1000.0, None, "$1,000 and over"),
)
BEGIN = "<!-- BEGIN GENERATED: make compare -->"
END = "<!-- END GENERATED: make compare -->"
SEED_PATTERN = re.compile(r"-seed(\d+)\.pt$")


@dataclass(frozen=True)
class ScoredRun:
    family: str
    name: str
    seed: int | None
    source: str
    scores: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class RunMetrics:
    family: str
    name: str
    seed: int | None
    source: str
    pr_auc: float
    recall_at_fpr: float
    roc_auc: float
    brier: float


@dataclass(frozen=True)
class FamilySummary:
    family: str
    runs: int
    pr_auc_mean: float
    pr_auc_std: float
    recall_mean: float
    recall_std: float


@dataclass(frozen=True)
class SliceRow:
    dimension: str
    band: str
    rows: int
    frauds: int
    pr_auc: Mapping[str, float]  # family -> mean PR-AUC over its runs (NaN if undefined)


@dataclass(frozen=True)
class Latency:
    family: str
    samples: int
    p50_ms: float
    p99_ms: float


@dataclass(frozen=True)
class Comparison:
    data_version: str
    rows: int
    frauds: int
    max_fpr: float
    runs: list[RunMetrics]
    summary: list[FamilySummary]
    slices: list[SliceRow]
    latency: list[Latency]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=_json_default)


def _json_default(value: object) -> object:
    if isinstance(value, float) and math.isnan(value):
        return None
    msg = f"cannot serialise {type(value).__name__}"
    raise TypeError(msg)


# --- bands and slices -----------------------------------------------------------------


def band_labels(
    values: np.ndarray, bands: Sequence[tuple[float, float | None, str]], *, integer: bool
) -> np.ndarray:
    """The label of the band each value falls in (bands are contiguous and cover >= 0)."""
    labels = np.empty(values.shape[0], dtype=object)
    for low, high, label in bands:
        if high is None:
            inside = values >= low
        elif integer:
            inside = (values >= low) & (values <= high)
        else:
            inside = (values >= low) & (values < high)
        labels[inside] = label
    if any(label is None for label in labels):
        msg = "some values fall outside every band"
        raise ValueError(msg)
    return labels


def slice_pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """PR-AUC, or NaN when the slice has no fraud or only fraud."""
    positives = int(labels.sum())
    if positives == 0 or positives == labels.shape[0]:
        return math.nan
    return average_precision(labels, scores)


def slice_rows(
    dimension: str,
    groups: np.ndarray,
    order: Sequence[str],
    labels: np.ndarray,
    runs: Sequence[ScoredRun],
) -> list[SliceRow]:
    rows: list[SliceRow] = []
    for band in order:
        inside = groups == band
        y = labels[inside]
        per_family: dict[str, float] = {}
        for family in FAMILIES:
            values = [slice_pr_auc(y, run.scores[inside]) for run in runs if run.family == family]
            defined = [v for v in values if not math.isnan(v)]
            if values:
                per_family[family] = float(np.mean(defined)) if defined else math.nan
        rows.append(
            SliceRow(
                dimension=dimension,
                band=band,
                rows=int(inside.sum()),
                frauds=int(y.sum()),
                pr_auc=per_family,
            )
        )
    return rows


def summarise(metrics: Sequence[RunMetrics]) -> list[FamilySummary]:
    out: list[FamilySummary] = []
    for family in FAMILIES:
        runs = [m for m in metrics if m.family == family]
        if not runs:
            continue
        pr = np.array([m.pr_auc for m in runs])
        rec = np.array([m.recall_at_fpr for m in runs])
        out.append(
            FamilySummary(
                family=family,
                runs=len(runs),
                pr_auc_mean=float(pr.mean()),
                pr_auc_std=float(pr.std(ddof=1)) if len(runs) > 1 else math.nan,
                recall_mean=float(rec.mean()),
                recall_std=float(rec.std(ddof=1)) if len(runs) > 1 else math.nan,
            )
        )
    return out


# --- scoring --------------------------------------------------------------------------


def checkpoint_paths(directory: Path, kind: ModelKind) -> list[tuple[int, Path]]:
    """``(seed, path)`` for every ``<model>-seed<N>.pt`` checkpoint of ``kind``, by seed."""
    found = []
    for path in directory.glob(f"{MODEL_NAMES[kind]}-seed*.pt"):
        match = SEED_PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def score_checkpoints(
    settings: Settings, store: SequenceStore, kind: ModelKind
) -> list[tuple[ScoredRun, torch.nn.Module]]:
    dataset = SequenceDataset(store, "val")
    loader = make_loader(dataset, batch_size=2048, shuffle=False, seed=0)
    out = []
    for seed, path in checkpoint_paths(settings.checkpoint_dir, kind):
        checkpoint = load_checkpoint(path)
        if any(checkpoint.info.get(k) != v for k, v in store.metadata.checkpoint_inputs().items()):
            raise ValueError(f"stale checkpoint inputs in {path}; retrain {kind}")
        if checkpoint.kind != kind or checkpoint.max_len != store.metadata.max_len:
            msg = (
                f"{path} was trained on max_len {checkpoint.max_len}, but gold/sequences has "
                f"{store.metadata.max_len}; train it again or rebuild the sequences"
            )
            raise ValueError(msg)
        scores = predict(checkpoint.model, loader, torch.device("cpu"))
        run = ScoredRun(
            family=kind,
            name=f"{MODEL_NAMES[kind]}-seed{seed}",
            seed=seed,
            source=str(path),
            scores=scores,
        )
        out.append((run, checkpoint.model))
    return out


def load_lightgbm(settings: Settings, version: str) -> tuple[LightgbmModel, str]:
    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    resolved = registry.resolve(REGISTERED_MODEL, version)
    if registry.data_version(REGISTERED_MODEL, resolved) != read_version(
        DataLayout(settings.data_dir).version_file
    ):
        raise ValueError("registered LightGBM data version mismatch")
    return registry.load(REGISTERED_MODEL, resolved), f"{REGISTERED_MODEL} v{resolved}"


# --- latency --------------------------------------------------------------------------


def time_calls(call: Callable[[int], object], indices: Sequence[int], warmup: int = 20) -> Latency:
    for index in indices[:warmup]:
        call(index)
    timings = []
    for index in indices:
        started = time.perf_counter()
        call(index)
        timings.append((time.perf_counter() - started) * 1000)
    values = np.asarray(timings)
    return Latency(
        family="",
        samples=len(indices),
        p50_ms=float(np.percentile(values, 50)),
        p99_ms=float(np.percentile(values, 99)),
    )


def sequence_latency(
    model: torch.nn.Module, dataset: SequenceDataset, indices: Sequence[int]
) -> Latency:
    """Batch of one: gather the stored history, build tensors and run the model on CPU."""
    model.eval()
    keys = ("numeric", "categorical", "time_gap", "pad_mask")

    @torch.no_grad()
    def call(index: int) -> object:
        batch = dataset.__getitems__([index])
        return model(*(batch[key] for key in keys))

    return time_calls(call, indices)


def lightgbm_latency(model: LightgbmModel, frame: pl.DataFrame, indices: Sequence[int]) -> Latency:
    """Batch of one: encode one feature row and predict on CPU."""
    rows = [frame.slice(i, 1) for i in indices]
    by_index = dict(zip(indices, rows, strict=True))
    return time_calls(lambda i: model.predict_frame(by_index[i]), indices)


# --- the comparison -------------------------------------------------------------------


def compare(
    settings: Settings,
    *,
    lgbm_version: str | None = "latest",
    latency_samples: int = 300,
    seed: int = 0,
) -> Comparison:
    layout = DataLayout(settings.data_dir)
    frame = load_split(layout, "val")
    store = SequenceStore.open(layout)
    dataset = SequenceDataset(store, "val")
    if frame["transaction_id"].to_list() != np.asarray(dataset.arrays.transaction_id).tolist():
        msg = "gold/sequences is out of date with gold/val.parquet; run make sequences again"
        raise ValueError(msg)
    labels = frame["is_fraud"].to_numpy().astype(np.int64)

    runs: list[ScoredRun] = []
    models: dict[str, Callable[[Sequence[int]], Latency]] = {}
    if lgbm_version is not None:
        booster, source = load_lightgbm(settings, lgbm_version)
        runs.append(ScoredRun("lightgbm", "lightgbm", None, source, booster.predict_frame(frame)))
        models["lightgbm"] = lambda idx: lightgbm_latency(booster, frame, idx)
    for kind in MODEL_KINDS:
        scored = score_checkpoints(settings, store, kind)
        runs.extend(run for run, _ in scored)
        if scored:
            models[kind] = functools.partial(sequence_latency, scored[0][1], dataset)
    if not runs:
        msg = "nothing to compare: no registered LightGBM and no checkpoints"
        raise ValueError(msg)

    metrics = []
    max_fpr = math.nan
    for run in runs:
        result = evaluate_scores(frame, run.scores, settings)
        max_fpr = result.max_fpr
        metrics.append(
            RunMetrics(
                family=run.family,
                name=run.name,
                seed=run.seed,
                source=run.source,
                pr_auc=result.pr_auc,
                recall_at_fpr=result.recall_at_fpr,
                roc_auc=result.roc_auc,
                brier=result.brier,
            )
        )

    history = np.asarray(dataset.arrays.length).astype(np.int64)
    amount = frame["amount"].to_numpy().astype(np.float64)
    slices = slice_rows(
        "history",
        band_labels(history, HISTORY_BANDS, integer=True),
        [b[2] for b in HISTORY_BANDS],
        labels,
        runs,
    ) + slice_rows(
        "amount",
        band_labels(amount, AMOUNT_BANDS, integer=False),
        [b[2] for b in AMOUNT_BANDS],
        labels,
        runs,
    )

    rng = np.random.default_rng(seed)
    count = min(latency_samples, frame.height)
    indices = [int(i) for i in rng.choice(frame.height, size=count, replace=False)]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        latency = []
        for family in FAMILIES:
            if family in models:
                measured = models[family](indices)
                latency.append(Latency(family, measured.samples, measured.p50_ms, measured.p99_ms))
    finally:
        torch.set_num_threads(threads)

    return Comparison(
        data_version=read_version(layout.version_file)[:12],
        rows=frame.height,
        frauds=int(labels.sum()),
        max_fpr=max_fpr,
        runs=metrics,
        summary=summarise(metrics),
        slices=slices,
        latency=latency,
    )


# --- writing --------------------------------------------------------------------------


def _num(value: float, digits: int = 4) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.1%}"


def _spread(mean: float, std: float, fmt: Callable[[float], str]) -> str:
    return fmt(mean) if math.isnan(std) else f"{fmt(mean)} ± {fmt(std)}"


def render_tables(result: Comparison, *, data_label: str) -> str:
    fpr = _pct(result.max_fpr)
    lines = [
        BEGIN,
        "",
        f"Data: {data_label}, version `{result.data_version}`. Validation split: "
        f"{result.rows:,} transactions, {result.frauds:,} frauds.",
        "",
        "### Summary (mean ± standard deviation over seeds)",
        "",
        f"| Model | Runs | PR-AUC | Recall at {fpr} FPR | CPU latency p50 / p99 (ms) |",
        "|---|---|---|---|---|",
    ]
    latency = {lat.family: lat for lat in result.latency}
    for row in result.summary:
        lat = latency.get(row.family)
        lat_text = f"{lat.p50_ms:.2f} / {lat.p99_ms:.2f}" if lat else "n/a"
        lines.append(
            f"| {FAMILY_LABELS[row.family]} | {row.runs} "
            f"| {_spread(row.pr_auc_mean, row.pr_auc_std, _num)} "
            f"| {_spread(row.recall_mean, row.recall_std, _pct)} | {lat_text} |"
        )
    lines += [
        "",
        "### Every run",
        "",
        f"| Run | Source | PR-AUC | Recall at {fpr} FPR | ROC-AUC | Brier |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {m.name} | `{Path(m.source).name if m.family != 'lightgbm' else m.source}` "
        f"| {_num(m.pr_auc)} | {_pct(m.recall_at_fpr)} | {_num(m.roc_auc)} | {_num(m.brier)} |"
        for m in result.runs
    ]
    families = [row.family for row in result.summary]
    for dimension, title in (
        ("history", "PR-AUC by user history length (earlier transactions)"),
        ("amount", "PR-AUC by amount band"),
    ):
        header = " | ".join(FAMILY_LABELS[f] for f in families)
        lines += [
            "",
            f"### {title}",
            "",
            f"| Band | Rows | Frauds | {header} |",
            "|---|---|---|" + "---|" * len(families),
        ]
        for band in (s for s in result.slices if s.dimension == dimension):
            cells = " | ".join(_num(band.pr_auc.get(f, math.nan)) for f in families)
            lines.append(f"| {band.band} | {band.rows:,} | {band.frauds:,} | {cells} |")
    lines += [
        "",
        "Slices with no fraud (or only fraud) have no PR-AUC (n/a). Sequence-model slice "
        "values are the mean over seeds. Latency is one transaction at a time on one CPU "
        "thread, after 20 warm-up calls; for the sequence models it includes gathering the "
        "stored history, for LightGBM encoding the stored feature row.",
        "",
        END,
    ]
    return "\n".join(lines)


DEFAULT_DOC = """# Model comparison: LightGBM vs GRU vs Temporal Transformer

Written by `make compare` (FL-14). The tables between the markers are regenerated on every
run; the findings below them are written by hand from those tables.

{tables}

## Findings

Not written yet: run `make compare` on the full data and write five findings here.
"""


def write_doc(path: Path, tables: str) -> None:
    """Replace the generated block in ``path``, keeping everything around it."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if BEGIN in text and END in text:
            head, rest = text.split(BEGIN, 1)
            _, tail = rest.split(END, 1)
            path.write_text(head + tables + tail, encoding="utf-8")
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_DOC.format(tables=tables), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lgbm-version", default="latest", help="version number or alias")
    parser.add_argument("--skip-lgbm", action="store_true", help="compare checkpoints only")
    parser.add_argument("--latency-samples", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("docs/model_comparison.md"))
    parser.add_argument(
        "--data-label", default="IEEE-CIS", help="how the doc names the data, e.g. fixture"
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    settings = Settings()
    result = compare(
        settings,
        lgbm_version=None if args.skip_lgbm else args.lgbm_version,
        latency_samples=args.latency_samples,
    )
    tables = render_tables(result, data_label=args.data_label)
    write_doc(args.output, tables)
    if not args.no_mlflow:
        with build_metrics_sink(settings, run_name="compare-models") as sink:
            sink.set_tags(
                {**run_tags(DataLayout(settings.data_dir).version_file), "stage": "compare"}
            )
            metrics: dict[str, float] = {}
            for row in result.summary:
                metrics[f"{row.family}_val_pr_auc_mean"] = row.pr_auc_mean
                metrics[f"{row.family}_val_recall_mean"] = row.recall_mean
            for lat in result.latency:
                metrics[f"{lat.family}_latency_p50_ms"] = lat.p50_ms
                metrics[f"{lat.family}_latency_p99_ms"] = lat.p99_ms
            sink.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
            sink.log_text(result.to_json(), "comparison.json")
            sink.log_text(tables, "model_comparison_tables.md")
    print(tables)  # CLI output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
