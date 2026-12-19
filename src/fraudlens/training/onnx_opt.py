"""Optimize the bundle's student for serving (FL-25): ``make optimize-onnx``.

1. Save the graph after ONNX Runtime's offline optimizations (``student.opt.onnx``) and
   check it gives the same probabilities as the exported graph.
2. Quantize the exported graph to INT8 (dynamic quantization of the weights:
   ``onnxruntime.quantization.quantize_dynamic``; activations are quantized at run time).
3. Score late validation with FP32 and INT8, after the bundle's calibration: parity (max
   absolute difference), decisions that change, PR-AUC and recall at 1% FPR.
4. Keep INT8 only if its PR-AUC is less than one point below FP32 (ADR-0020); record the
   verdict either way in ``bundle/optimized/manifest.json`` and ``reports/quantization.md``.

The API uses these files only when ``FRAUDLENS_OPTIMIZATIONS`` names them (``onnx_opt``,
``int8``); a rejected INT8 copy makes ``int8`` fail at startup instead of serving it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from fraudlens.adapters.onnx_model import OnnxModel, save_optimized, tuned_options
from fraudlens.config import Settings
from fraudlens.core.optimized import (
    INT8_FILE,
    MANIFEST_FILE,
    OPT_FILE,
    OPTIMIZED_DIR,
    QuantizationVerdict,
    judge_int8,
)
from fraudlens.core.serving import ServingBundle
from fraudlens.core.versioning import file_sha256
from fraudlens.training.serving_eval import (
    LateValidation,
    calibrated_scores,
    late_validation,
    metrics,
)

#: The optimized graph must match the exported one to float32 rounding.
OPT_TOLERANCE = 1e-5


def quantize(source: Path, target: Path) -> None:
    """Dynamic INT8 quantization of ``source`` into ``target``.

    The graph is pre-processed first (shape inference and ONNX Runtime's basic
    optimizations, the step ``onnxruntime.quantization`` recommends): the exported student
    unrolls its GRU into one Gemm per history slot, all sharing two weight matrices, and
    without folding them the quantizer stores a copy per node and the file barely shrinks.
    Every operator type dynamic quantization supports is quantized (Gemm, MatMul, Gather).
    """
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(source), str(prepared))
        quantize_dynamic(str(prepared), str(target), weight_type=QuantType.QInt8)


def latency(
    path: Path, data: LateValidation, options: ort.SessionOptions | None, repeats: int = 3
) -> dict[str, float]:
    """Session load time and one-row inference p50/p99 in milliseconds (first 20 skipped)."""
    started = time.perf_counter()
    model = OnnxModel(path, options=options)
    loaded = (time.perf_counter() - started) * 1000
    rows = [
        {name: value[i : i + 1] for name, value in batch.items()}
        for batch in data.batches
        for i in range(len(next(iter(batch.values()))))
    ][:500]
    times = []
    for _ in range(repeats):
        for row in rows:
            tick = time.perf_counter()
            model.predict_tensors(row)
            times.append((time.perf_counter() - tick) * 1000)
    kept = times[20:] or times
    return {
        "load_ms": loaded,
        "p50_ms": float(np.median(kept)) if kept else 0.0,
        "p99_ms": float(np.quantile(kept, 0.99)) if kept else 0.0,
    }


def optimize(settings: Settings) -> QuantizationVerdict:
    bundle = ServingBundle.load(settings.bundle_dir)
    data = late_validation(settings, bundle)
    target = bundle.directory / OPTIMIZED_DIR
    with tempfile.TemporaryDirectory(dir=bundle.directory) as tmp:
        work = Path(tmp)
        save_optimized(bundle.onnx_path, work / OPT_FILE)
        quantize(bundle.onnx_path, work / INT8_FILE)
        fp32 = calibrated_scores(OnnxModel(bundle.onnx_path).predict_tensors, data, bundle)
        opt = calibrated_scores(OnnxModel(work / OPT_FILE).predict_tensors, data, bundle)
        int8 = calibrated_scores(OnnxModel(work / INT8_FILE).predict_tensors, data, bundle)
        opt_diff = float(np.max(np.abs(fp32 - opt))) if len(fp32) else 0.0
        if opt_diff > OPT_TOLERANCE:
            msg = f"the optimized graph differs from the exported one by {opt_diff:.2e}"
            raise ArithmeticError(msg)
        before, after = metrics(data.labels, fp32), metrics(data.labels, int8)
        verdict = judge_int8(
            pr_auc_fp32=before.pr_auc,
            pr_auc_int8=after.pr_auc,
            recall_fp32=before.recall_at_1pct_fpr,
            recall_int8=after.recall_at_1pct_fpr,
            max_abs_diff=float(np.max(np.abs(fp32 - int8))) if len(fp32) else 0.0,
            decision_changes=int(
                sum(
                    bundle.bands.decide(a) != bundle.bands.decide(b)
                    for a, b in zip(fp32, int8, strict=True)
                )
            ),
            rows=data.rows,
        )
        timings = {
            "student.onnx (v1 session)": latency(bundle.onnx_path, data, None),
            f"{OPT_FILE} (onnx_opt)": latency(
                work / OPT_FILE, data, tuned_options(settings.onnx_threads)
            ),
            f"{INT8_FILE} (int8, onnx_opt)": latency(
                work / INT8_FILE, data, tuned_options(settings.onnx_threads)
            ),
        }
        manifest = {
            "source_sha256": file_sha256(bundle.onnx_path),
            "model": bundle.label,
            "created_at": datetime.now(UTC).isoformat(),
            "opt_max_abs_diff": opt_diff,
            "sizes_bytes": {
                "student.onnx": bundle.onnx_path.stat().st_size,
                OPT_FILE: (work / OPT_FILE).stat().st_size,
                INT8_FILE: (work / INT8_FILE).stat().st_size,
            },
            "latency_ms": timings,
            "int8": verdict.to_json(),
            "checksums": {name: file_sha256(work / name) for name in (OPT_FILE, INT8_FILE)},
        }
        (work / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        work.rename(target)
        target.chmod(0o755)  # mkdtemp makes it private; the API image runs as another user
        Path(tmp).mkdir()  # the context manager removes it again
    write_report(settings, bundle, manifest)
    return verdict


def write_report(settings: Settings, bundle: ServingBundle, manifest: dict[str, object]) -> Path:
    verdict = QuantizationVerdict(**manifest["int8"])  # type: ignore[arg-type]
    sizes: dict[str, int] = manifest["sizes_bytes"]  # type: ignore[assignment]

    def num(value: float | None, pattern: str = ".4f") -> str:
        return "n/a" if value is None else format(value, pattern)

    lines = [
        "# ONNX optimization and INT8 quantization (FL-25)",
        "",
        f"Written by `make optimize-onnx` on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC for "
        f"`{bundle.label}` (data version `{bundle.data_version[:12]}`), on {verdict.rows:,} "
        "late-validation rows after the bundle's calibration.",
        "",
        f"**INT8 {'kept' if verdict.kept else 'rejected'}**: {verdict.reason}.",
        "",
        "| Model | File | Size KB | PR-AUC | Recall @ 1% FPR |",
        "|---|---|---:|---:|---:|",
        f"| FP32 (exported) | student.onnx | {sizes['student.onnx'] / 1e3:.1f} | "
        f"{num(verdict.pr_auc_fp32)} | {num(verdict.recall_fp32, '.3f')} |",
        f"| FP32, offline optimized | {OPT_FILE} | {sizes[OPT_FILE] / 1e3:.1f} | "
        f"{num(verdict.pr_auc_fp32)} | {num(verdict.recall_fp32, '.3f')} |",
        f"| INT8, dynamic | {INT8_FILE} | {sizes[INT8_FILE] / 1e3:.1f} | "
        f"{num(verdict.pr_auc_int8)} | {num(verdict.recall_int8, '.3f')} |",
        "",
        f"- Optimized graph vs exported: max absolute difference "
        f"{manifest['opt_max_abs_diff']:.2e} (must be within {OPT_TOLERANCE:g}).",
        f"- INT8 vs FP32: max absolute difference {verdict.max_abs_diff:.2e}; "
        f"{verdict.decision_changes} of {verdict.rows:,} decisions change (allow, review, "
        "block at the bundle's thresholds).",
        "- The rule (ADR-0020): keep INT8 only if PR-AUC drops by less than one point.",
        "",
        "One row at a time on this machine (milliseconds; inference only, no encoding):",
        "",
        "| Model and session | Load | p50 | p99 |",
        "|---|---:|---:|---:|",
    ]
    timings: dict[str, dict[str, float]] = manifest["latency_ms"]  # type: ignore[assignment]
    lines += [
        f"| {name} | {t['load_ms']:.1f} | {t['p50_ms']:.3f} | {t['p99_ms']:.3f} |"
        for name, t in timings.items()
    ]
    lines.append("")
    path = settings.reports_dir / "quantization.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.parse_args(argv)
    verdict = optimize(Settings())
    print(f"INT8 {'kept' if verdict.kept else 'rejected'}: {verdict.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
