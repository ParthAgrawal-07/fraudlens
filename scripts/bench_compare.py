"""v1 vs v2 of the scoring API from one command (FL-24): ``make bench-compare``.

For each mode (v1: no optimizations; v2: the names in ``--v2``, ``all`` for every known
one) it

1. scores late validation offline with the model the API builds in that mode
   (:func:`fraudlens.bootstrap.build_student_model`): PR-AUC, recall at 1% FPR and the
   size of the model file the API loads;
2. starts the stack: a fresh ``redis-server`` on a free port (or the empty database
   ``--redis-url`` names) and one uvicorn worker with ``FRAUDLENS_OPTIMIZATIONS`` set,
   and checks ``/ready`` reports exactly that mode;
3. runs the same Locust profile against it (``--rps`` steps of ``--seconds`` each,
   :func:`scripts.load_test.run_step`), then stops the API and Redis.

It prints one table and writes it to ``docs/perf/bench-compare.md`` with the raw numbers
in ``reports/bench_compare.json``. Max RPS is the highest achieved rate of a step whose
p99 stayed within ``--p99-budget-ms`` with no failures and at least 90% of its target.

The test split is not used: it is evaluated once (``reports/test_evaluation.json``,
ADR-0010). Offline numbers come from the second half of validation in time, the sample
``make bench-models`` (PR #63) already uses.

    make fixture-model && make bench-compare DATA_DIR=build/fixture-data \\
        FRAUDLENS_BUNDLE_DIR=build/bundle
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_test import Step, run_step

from fraudlens.bootstrap import build_student_model
from fraudlens.config import OPTIMIZATIONS, Settings
from fraudlens.core.ensemble import time_halves
from fraudlens.core.evaluation import average_precision, operating_point
from fraudlens.core.layout import DataLayout
from fraudlens.core.serving import ServingBundle

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModeResult:
    mode: str
    optimizations: list[str]
    rows: int = 0
    frauds: int = 0
    pr_auc: float | None = None
    recall_at_1pct_fpr: float | None = None
    model_mb: float = 0.0
    offline_ms_per_row: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list)
    reference_rps: int = 0
    p50_ms: float | None = None
    p99_ms: float | None = None
    max_rps: float | None = None


def resolve_modes(modes: Sequence[str], v2: str) -> dict[str, frozenset[str]]:
    """Mode name -> optimization names. ``v2`` is ``all`` or a comma-separated list."""
    names = OPTIMIZATIONS if v2 == "all" else frozenset(n.strip() for n in v2.split(",") if n)
    unknown = sorted(names - OPTIMIZATIONS)
    if unknown:
        msg = f"unknown optimizations {unknown}; known: {sorted(OPTIMIZATIONS)}"
        raise ValueError(msg)
    table = {"v1": frozenset[str](), "v2": names}
    missing = [m for m in modes if m not in table]
    if missing:
        msg = f"modes must be v1 or v2, got {missing}"
        raise ValueError(msg)
    return {m: table[m] for m in modes}


def max_rps(steps: Sequence[Step], budget: float, min_share: float = 0.9) -> float | None:
    """Highest achieved rate of a step within the p99 budget, error free, near its target."""
    good = [
        s.rps
        for s in steps
        if s.requests > 0 and not s.failures and s.p99 <= budget and s.rps >= min_share * s.target
    ]
    return max(good) if good else None


def offline(settings: Settings, optimizations: frozenset[str], result: ModeResult) -> None:
    """Late-validation metrics of the model the API builds in this mode."""
    from fraudlens.training.distill import to_numpy  # noqa: PLC0415 - needs PyTorch
    from fraudlens.training.model_run import load_split  # noqa: PLC0415
    from fraudlens.training.sequences import SequenceDataset, SequenceStore  # noqa: PLC0415

    mode = settings.model_copy(update={"optimizations": optimizations})
    bundle = ServingBundle.load(mode.bundle_dir)
    layout = DataLayout(mode.data_dir)
    store = SequenceStore.open(layout)
    frame = load_split(layout, "val")
    if store.metadata.encoder_hash != bundle.encoder_hash or not np.array_equal(
        frame["transaction_id"].to_numpy(), store.split("val").transaction_id
    ):
        raise ValueError("bundle and validation inputs must match")
    rows = np.flatnonzero(time_halves(frame["event_seconds"].to_numpy()).second).tolist()
    labels = frame["is_fraud"].to_numpy()[rows]
    dataset = SequenceDataset(store, "val")
    model = build_student_model(mode, bundle)
    chunks, started = [], time.perf_counter()
    for i in range(0, len(rows), 256):
        batch = to_numpy(dataset.gather(rows[i : i + 256], bundle.history))
        raw = model.predict_tensors(batch)
        chunks.append(bundle.policy.apply(raw) if bundle.policy else raw)
    elapsed = time.perf_counter() - started
    scores = np.concatenate(chunks) if chunks else np.zeros(0)
    result.rows, result.frauds = len(rows), int(labels.sum())
    result.offline_ms_per_row = elapsed * 1000 / max(len(rows), 1)
    if 0 < result.frauds < len(rows):
        result.pr_auc = average_precision(labels, scores)
        result.recall_at_1pct_fpr = operating_point(labels, scores, 0.01).recall
    result.model_mb = getattr(model, "size_bytes", bundle.onnx_path.stat().st_size) / 1e6


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(url: str, timeout: float = 60) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/ready", timeout=2) as response:  # noqa: S310
                body: dict[str, Any] = json.loads(response.read())
                return body
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.25)
    msg = f"{url} did not become ready in {timeout:g} s"
    raise TimeoutError(msg)


@contextmanager
def redis_server(url: str | None) -> Iterator[str]:
    """``url`` (its database flushed first), or a throwaway ``redis-server``."""
    if url:
        from redis import Redis  # noqa: PLC0415

        Redis.from_url(url).flushdb()
        yield url
        return
    binary = shutil.which("redis-server")
    if binary is None:
        msg = "redis-server not found: install Redis or pass --redis-url"
        raise RuntimeError(msg)
    port = _free_port()
    with tempfile.TemporaryDirectory() as workdir:
        process = subprocess.Popen(  # noqa: S603 - fixed argv
            [binary, "--port", str(port), "--save", "", "--appendonly", "no", "--dir", workdir],
            stdout=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.3)
            yield f"redis://127.0.0.1:{port}/0"
        finally:
            process.terminate()
            process.wait(10)


@dataclass(frozen=True)
class RunningApi:
    url: str
    pid: int


@contextmanager
def api(settings: Settings, redis_url: str, optimizations: frozenset[str]) -> Iterator[RunningApi]:
    """One uvicorn worker (one process) serving the bundle in ``optimizations`` mode."""
    port = _free_port()
    env = {
        **os.environ,
        "FRAUDLENS_BUNDLE_DIR": str(settings.bundle_dir),
        "FRAUDLENS_REDIS_URL": redis_url,
        "FRAUDLENS_OPTIMIZATIONS": ",".join(sorted(optimizations)),
        "FRAUDLENS_LOG_LEVEL": "WARNING",
    }
    command = [
        sys.executable, "-m", "uvicorn", "fraudlens.bootstrap:build_app", "--factory",
        "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--no-access-log",
        "--log-level", "warning",
    ]  # fmt: skip
    process = subprocess.Popen(command, env=env, cwd=ROOT)  # noqa: S603 - fixed argv
    url = f"http://127.0.0.1:{port}"
    try:
        ready = _wait_ready(url)
        if sorted(ready.get("optimizations", [])) != sorted(optimizations):
            msg = f"the API reports {ready.get('optimizations')}, expected {sorted(optimizations)}"
            raise RuntimeError(msg)
        yield RunningApi(url, process.pid)
    finally:
        process.terminate()
        process.wait(15)


def online(
    settings: Settings, optimizations: frozenset[str], result: ModeResult, args: argparse.Namespace
) -> None:
    with (
        redis_server(args.redis_url) as redis_url,
        api(settings, redis_url, optimizations) as running,
    ):
        url = running.url
        steps = []
        with tempfile.TemporaryDirectory() as workdir:
            for rps in sorted(args.rps):
                step = run_step(url, rps, args.seconds, Path(workdir))
                print(
                    f"  {result.mode} {rps:>4} req/s: {step.rps:6.1f} achieved, "
                    f"p50 {step.p50:g} ms, p99 {step.p99:g} ms, {step.failures} failures",
                    flush=True,
                )
                steps.append(step)
    result.steps = [asdict(s) for s in steps]
    reference = min(steps, key=lambda s: abs(s.target - args.reference_rps))
    result.reference_rps = reference.target
    result.p50_ms, result.p99_ms = reference.p50, reference.p99
    result.max_rps = max_rps(steps, args.p99_budget_ms)


def _fmt(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else format(value, pattern)


def table(results: Sequence[ModeResult], budget: float) -> list[str]:
    ref = results[0].reference_rps if results else 0
    lines = [
        f"| Mode | Optimizations | p50 ms @{ref} | p99 ms @{ref} | Max RPS, p99 ≤ {budget:g} ms "
        "| Model MB | PR-AUC | Recall @ 1% FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {r.mode} | {', '.join(r.optimizations) or '(none)'} | {_fmt(r.p50_ms, 'g')} | "
        f"{_fmt(r.p99_ms, 'g')} | {_fmt(r.max_rps, '.0f')} | {r.model_mb:.3f} | "
        f"{_fmt(r.pr_auc, '.4f')} | {_fmt(r.recall_at_1pct_fpr, '.3f')} |"
        for r in results
    )
    return lines


def render(results: Sequence[ModeResult], args: argparse.Namespace, bundle: ServingBundle) -> str:
    when = datetime.now(UTC)
    lines = [
        "# v1 vs v2 (FL-24)",
        "",
        f"Written by `make bench-compare` on {when:%Y-%m-%d %H:%M} UTC for `{bundle.label}` "
        f"(data version `{bundle.data_version[:12]}`, data in `{args.data_dir}`).",
        "",
        *(
            [
                "> Synthetic fixture data: these numbers check the harness, not the model. "
                "Run it on the real data for results.",
                "",
            ]
            if "fixture" in str(args.data_dir)
            else []
        ),
        *table(results, args.p99_budget_ms),
        "",
        f"- Load: Locust steps of {', '.join(map(str, sorted(args.rps)))} target req/s, "
        f"{args.seconds} s each, against one uvicorn worker and a fresh Redis per mode "
        "(`POST /v1/score`, a fresh transaction each time).",
        f"- Offline: {results[0].rows if results else 0:,} late-validation rows, "
        f"{results[0].frauds if results else 0} frauds, scored in batches of 256 by the model "
        "the API builds in that mode, after the bundle's calibration.",
        f"- Machine: {os.cpu_count()} CPUs, {platform.system()} {platform.machine()}, Python "
        f"{platform.python_version()}. Locust, the API and Redis share it, so compare rows "
        "from one run rather than across machines.",
        "",
        "Per step:",
        "",
        "| Mode | Target | Achieved | Failures | p50 ms | p95 ms | p99 ms | features ms "
        "| model ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for s in r.steps:
            stage = s["stage_ms"]
            lines.append(
                f"| {r.mode} | {s['target']} | {s['rps']:.1f} | {s['failures']} | {s['p50']:g} | "
                f"{s['p95']:g} | {s['p99']:g} | {stage.get('features', float('nan')):.2f} | "
                f"{stage.get('model', float('nan')):.2f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--modes", nargs="+", default=["v1", "v2"])
    parser.add_argument("--v2", default="all", help="'all' or comma-separated names")
    parser.add_argument("--rps", type=int, nargs="+", default=[25, 50, 100, 200, 300, 400])
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--reference-rps", type=int, default=50, help="step for p50/p99")
    parser.add_argument("--p99-budget-ms", type=float, default=50.0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("bundle"))
    parser.add_argument("--redis-url", default=None, help="an empty Redis to use instead")
    parser.add_argument("--offline-only", action="store_true", help="skip the load test")
    parser.add_argument("--output", type=Path, default=Path("docs/perf/bench-compare.md"))
    parser.add_argument("--json", type=Path, default=Path("reports/bench_compare.json"))
    args = parser.parse_args(argv)
    os.environ["FRAUDLENS_DATA_DIR"] = str(args.data_dir)
    os.environ["FRAUDLENS_BUNDLE_DIR"] = str(args.bundle_dir)
    settings = Settings(data_dir=args.data_dir, bundle_dir=args.bundle_dir)
    bundle = ServingBundle.load(settings.bundle_dir)
    results = []
    for mode, names in resolve_modes(args.modes, args.v2).items():
        print(f"{mode}: optimizations {sorted(names) or '(none)'}", flush=True)
        result = ModeResult(mode=mode, optimizations=sorted(names))
        offline(settings, names, result)
        if not args.offline_only:
            online(settings, names, result, args)
        results.append(result)
    print("\n".join(table(results, args.p99_budget_ms)))
    for path, text in (
        (args.output, render(results, args, bundle)),
        (args.json, json.dumps([asdict(r) for r in results], indent=2) + "\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
