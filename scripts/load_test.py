"""Step the load on a running scoring API and write docs/perf/v1-load.md (FL-18).

For each target rate in ``--rps`` it runs the Locust file headless for ``--seconds``
(one client per request per second), reads Locust's latency percentiles and achieved
rate, and reads the server's own per-stage timings from ``/metrics`` before and after.
The report names the first rate at which p99 latency goes over ``--p99-budget-ms``.

    make serve &                       # or docker compose up
    make load-test LOAD_STEPS="25 50 100 200" LOAD_SECONDS=30
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families

LOCUSTFILE = Path(__file__).resolve().parent.parent / "tests" / "load" / "locustfile.py"
STAGES = ("features", "model", "explain", "record", "monitor")


@dataclass(frozen=True)
class Step:
    target: int
    requests: int
    failures: int
    rps: float
    p50: float
    p95: float
    p99: float
    stage_ms: dict[str, float]


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310 - our own API
        return str(response.read().decode())


def _stage_totals(host: str) -> dict[str, tuple[float, float]]:
    totals: dict[str, tuple[float, float]] = {}
    for family in text_string_to_metric_families(_get(f"{host}/metrics")):
        if family.name != "fraudlens_score_stage_seconds":
            continue
        sums: dict[str, float] = {}
        counts: dict[str, float] = {}
        for sample in family.samples:
            stage = sample.labels.get("stage", "")
            if sample.name.endswith("_sum"):
                sums[stage] = sample.value
            elif sample.name.endswith("_count"):
                counts[stage] = sample.value
        totals = {s: (sums.get(s, 0.0), counts.get(s, 0.0)) for s in sums}
    return totals


def run_step(host: str, rps: int, seconds: int, workdir: Path) -> Step:
    before = _stage_totals(host)
    prefix = workdir / f"step_{rps}"
    command = [
        sys.executable, "-m", "locust", "-f", str(LOCUSTFILE), "--headless",
        "-u", str(rps), "-r", str(rps), "--run-time", f"{seconds}s",
        "--host", host, "--csv", str(prefix), "--only-summary", "--stop-timeout", "5",
        "--loglevel", "WARNING",
    ]  # fmt: skip
    subprocess.run(command, check=False, stdout=subprocess.DEVNULL)  # noqa: S603 - fixed argv
    after = _stage_totals(host)
    with (prefix.parent / f"{prefix.name}_stats.csv").open(encoding="utf-8") as handle:
        row = next(r for r in csv.DictReader(handle) if r["Name"] == "Aggregated")
    stage_ms = {}
    for stage in STAGES:
        s0, c0 = before.get(stage, (0.0, 0.0))
        s1, c1 = after.get(stage, (0.0, 0.0))
        stage_ms[stage] = (s1 - s0) / (c1 - c0) * 1000 if c1 > c0 else float("nan")
    return Step(
        target=rps,
        requests=int(row["Request Count"]),
        failures=int(row["Failure Count"]),
        rps=float(row["Requests/s"]),
        p50=float(row["50%"]),
        p95=float(row["95%"]),
        p99=float(row["99%"]),
        stage_ms=stage_ms,
    )


def chart(steps: Sequence[Step], budget: float, cap: float = 200) -> list[str]:
    """A Mermaid line chart of p50, p95 and p99 per step, with the budget as a flat line."""

    def series(values: Sequence[float]) -> str:
        return "[" + ", ".join(f"{min(v, cap):g}" for v in values) + "]"

    return [
        "```mermaid",
        "xychart-beta",
        '    title "Latency by request rate (ms): p50, p95, p99 and the budget"',
        '    x-axis "Target requests/s" [' + ", ".join(str(s.target) for s in steps) + "]",
        f'    y-axis "ms" 0 --> {cap:g}',
        f"    line {series([s.p50 for s in steps])}",
        f"    line {series([s.p95 for s in steps])}",
        f"    line {series([s.p99 for s in steps])}",
        f"    line {series([budget] * len(steps))}",
        "```",
        "",
        f"Lines from the bottom: p50, p95, p99, then the {budget:g} ms budget. Values above "
        f"{cap:g} ms are drawn at {cap:g}; the table has the real ones.",
    ]


def render(steps: Sequence[Step], *, host: str, seconds: int, budget: float, notes: str) -> str:
    ready = json.loads(_get(f"{host}/ready"))
    crossed = next((s for s in steps if s.p99 > budget), None)
    lines = [
        "# Scoring API load test (v1)",
        "",
        f"Written by `make load-test` on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC against "
        f"`{ready.get('model_version')}`. Each step runs for {seconds} s at a fixed target rate "
        "(Locust clients each sending at random intervals averaging one second, "
        "`POST /v1/score` with a fresh transaction from the silver table each time).",
        "",
    ]
    if crossed is None:
        lines.append(
            f"**p99 stayed at or under {budget:g} ms up to {steps[-1].rps:.0f} requests/s**, "
            "the highest rate tried."
        )
    else:
        lines.append(
            f"**p99 first goes over {budget:g} ms at a target of {crossed.target} requests/s** "
            f"({crossed.rps:.0f} achieved, p99 {crossed.p99:g} ms)."
        )
    lines += [
        "",
        "| Target req/s | Achieved req/s | Requests | Failures | p50 ms | p95 ms | p99 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in steps:
        mark = " ⚠" if s.p99 > budget else ""
        lines.append(
            f"| {s.target} | {s.rps:.1f} | {s.requests:,} | {s.failures:,} | {s.p50:g} | "
            f"{s.p95:g} | {s.p99:g}{mark} |"
        )
    lines += ["", *chart(steps, budget)]
    lines += [
        "",
        "Mean server time per scoring stage (from `/metrics`, milliseconds):",
        "",
        "| Target req/s | " + " | ".join(STAGES) + " |",
        "|---:|" + "---:|" * len(STAGES),
    ]
    for s in steps:
        lines.append(f"| {s.target} | " + " | ".join(f"{s.stage_ms[k]:.2f}" for k in STAGES) + " |")
    lines += [
        "",
        "## Setup",
        "",
        f"- Machine: {os.cpu_count()} CPUs, {platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}. Locust, the API and Redis share it.",
        f"- {notes}" if notes else "- API: `make serve` (one uvicorn worker).",
        "- Latency is what Locust measured end to end, so it includes the client's own time.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--rps", type=int, nargs="+", default=[25, 50, 100, 200, 300, 400])
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--p99-budget-ms", type=float, default=50.0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--notes", default="", help="a line about how the API was run")
    parser.add_argument("--output", type=Path, default=Path("docs/perf/v1-load.md"))
    parser.add_argument(
        "--enforce",
        action="store_true",
        help="Fail on missed p99, errors or insufficient throughput",
    )
    parser.add_argument(
        "--min-throughput", type=float, default=0.9, help="Minimum achieved fraction of target RPS"
    )
    args = parser.parse_args(argv)
    os.environ["FRAUDLENS_DATA_DIR"] = str(args.data_dir)
    steps = []
    with tempfile.TemporaryDirectory() as workdir:
        for rps in sorted(args.rps):
            step = run_step(args.host, rps, args.seconds, Path(workdir))
            steps.append(step)
            print(
                f"{rps:>5} req/s target: {step.rps:7.1f} achieved, "
                f"p50 {step.p50:g} ms, p95 {step.p95:g} ms, p99 {step.p99:g} ms, "
                f"{step.failures} failures"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render(
            steps, host=args.host, seconds=args.seconds, budget=args.p99_budget_ms, notes=args.notes
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    if args.enforce and any(
        s.failures
        or s.requests <= 0
        or not (s.p99 <= args.p99_budget_ms and s.rps >= args.min_throughput * s.target)
        for s in steps
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
