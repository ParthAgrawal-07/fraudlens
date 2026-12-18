"""Compare registered LightGBM, calibrated ONNX and experimental int8 on late validation.

Timing includes local row encoding or sequence gathering. Redis and HTTP are excluded.
The int8 copy is temporary. Its calibration is held fixed to measure decision changes.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic

from fraudlens.adapters.mlflow_registry import MlflowModelRegistry
from fraudlens.adapters.onnx_model import OnnxModel
from fraudlens.config import Settings
from fraudlens.core.abtest import recall_at_review_rate
from fraudlens.core.ensemble import time_halves
from fraudlens.core.evaluation import FloatArray, average_precision
from fraudlens.core.layout import DataLayout
from fraudlens.core.serving import ServingBundle
from fraudlens.training.distill import to_numpy
from fraudlens.training.model_run import load_split
from fraudlens.training.sequences import SequenceDataset, SequenceStore


def measure(
    predict: Callable[[list[int]], FloatArray],
    rows: list[int],
    labels: np.ndarray[Any, Any],
    rate: float,
) -> tuple[dict[str, Any], FloatArray]:
    scores = np.concatenate([predict(rows[i : i + 256]) for i in range(0, len(rows), 256)])
    recall = recall_at_review_rate("validation", scores, labels, rate)
    result: dict[str, Any] = {
        "pr_auc": average_precision(labels, scores) if recall.frauds else None,
        "recall": recall.recall if recall.frauds else None,
    }
    for batch in (1, 16):
        if len(rows) < batch:
            continue
        times = []
        for i in range(105):
            start = (i * batch) % (len(rows) - batch + 1)
            tick = perf_counter()
            predict(rows[start : start + batch])
            if i >= 5:
                times.append((perf_counter() - tick) * 1000)
        result[f"batch_{batch}"] = {
            "p50_ms": float(np.median(times)),
            "p99_ms": float(np.quantile(times, 0.99)),
            "rows_per_second": float(batch * 1000 / np.mean(times)),
        }
    return result, scores


def compare(settings: Settings) -> dict[str, Any]:
    layout = DataLayout(settings.data_dir)
    bundle = ServingBundle.load(settings.bundle_dir)
    policy = bundle.policy
    store = SequenceStore.open(layout)
    frame = load_split(layout, "val")
    card = json.loads((bundle.directory / "student.json").read_text(encoding="utf-8"))
    if (
        policy is None
        or store.metadata.encoder_hash != bundle.encoder_hash
        or card["split_hashes"] != store.metadata.split_hashes
        or not np.array_equal(frame["transaction_id"].to_numpy(), store.split("val").transaction_id)
    ):
        raise ValueError("bundle and validation inputs must match")
    rows = np.flatnonzero(time_halves(frame["event_seconds"].to_numpy()).second).tolist()
    labels = frame["is_fraud"].to_numpy()[rows]
    rate = settings.review_capacity
    name, _, version = card["teacher"]["lgbm_score"].rpartition(" v")
    registry = MlflowModelRegistry(settings.mlflow_tracking_uri)
    if registry.data_version(name, version) != bundle.data_version:
        raise ValueError("LightGBM data version mismatch")
    tree = registry.load(name, version)
    native, _ = measure(lambda ids: tree.predict_frame(frame[ids]), rows, labels, rate)
    native["model_bytes"] = len(tree.booster.model_to_string().encode())
    dataset = SequenceDataset(store, "val")

    def benchmark(path: Path) -> tuple[dict[str, Any], FloatArray]:
        model = OnnxModel(path)

        def score(ids: list[int]) -> FloatArray:
            batch = dataset.gather(ids, bundle.history)
            return policy.apply(model.predict_tensors(to_numpy(batch)))

        result, scores = measure(score, rows, labels, rate)
        result["model_bytes"] = path.stat().st_size
        result["blocked"] = int((scores >= bundle.bands.block_at).sum())
        result["reviewed"] = int(
            ((scores >= bundle.bands.review_at) & (scores < bundle.bands.block_at)).sum()
        )
        return result, scores

    served, baseline = benchmark(bundle.onnx_path)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "int8.onnx"
        quantize_dynamic(
            str(bundle.onnx_path),
            str(copy),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        experimental, changed = benchmark(copy)
    experimental["decision_changes"] = sum(
        bundle.bands.decide(a) != bundle.bands.decide(b)
        for a, b in zip(baseline, changed, strict=True)
    )
    experimental["max_absolute_change"] = float(np.max(np.abs(baseline - changed)))
    return {
        "split": "late validation (policy fit sample)",
        "rows": len(rows),
        "review_rate": rate,
        "data_version": bundle.data_version,
        f"{name}:{version}": native,
        bundle.label: served,
        "experimental_int8": experimental,
    }


if __name__ == "__main__":
    settings = Settings()
    output = settings.reports_dir / "serving_comparison.json"
    report = json.dumps(compare(settings), indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)
