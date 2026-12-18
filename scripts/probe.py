"""Measure a deployed API from the outside: cold start and request latency (FL-22).

    uv run python scripts/probe.py --url https://fraudlens-api.onrender.com
    make probe PROBE_URL=https://fraudlens-api.onrender.com

1. Cold start: the time from the first ``GET /ready`` until it answers 200. On a free
   Render instance that has been idle for 15 minutes or more, this includes waking it.
   Run it after a pause to measure a real cold start; the report says what it saw.
2. Latency: ``--requests`` sequential ``POST /v1/score`` calls for the demo customers,
   timed end to end from this machine (network included) -> p50, p95, p99, max.

Writes ``reports/render_probe.md`` (``--out``) and prints it. The transaction ids are
made from the current time, so the probe can be run again without clashing.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from fraudlens.core.demo import DEMO_CUSTOMERS

#: Statuses that mean "not up yet": Render answers 502/503 while it wakes an instance.
WAITING = frozenset({404, 502, 503, 504})


@dataclass(frozen=True)
class ProbeResult:
    url: str
    cold_start_s: float
    ready_attempts: int
    model_version: str | None
    latencies_ms: list[float]
    errors: int

    def percentile(self, q: float) -> float:
        ordered = sorted(self.latencies_ms)
        if not ordered:
            return float("nan")
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[index]


def wait_ready(
    client: httpx.Client, *, timeout_s: float, pause_s: float = 1.0
) -> tuple[float, int, str | None]:
    """Seconds until ``/ready`` answers 200, the number of attempts and the model version."""
    started = time.perf_counter()
    attempts = 0
    while True:
        attempts += 1
        try:
            response = client.get("/ready", timeout=max(1.0, timeout_s))
        except httpx.TransportError:
            response = None
        if response is not None and response.status_code == 200:
            version = response.json().get("model_version")
            return time.perf_counter() - started, attempts, version
        if response is not None and response.status_code not in WAITING:
            msg = f"/ready answered {response.status_code}: {response.text[:200]}"
            raise RuntimeError(msg)
        if time.perf_counter() - started > timeout_s:
            msg = f"/ready did not answer 200 within {timeout_s:.0f} s"
            raise TimeoutError(msg)
        time.sleep(pause_s)


def score_latencies(client: httpx.Client, *, requests: int) -> tuple[list[float], int]:
    """End-to-end milliseconds of ``requests`` sequential scores, and how many failed."""
    base = time.time_ns() // 1000
    latencies: list[float] = []
    errors = 0
    for i in range(requests):
        customer = DEMO_CUSTOMERS[i % len(DEMO_CUSTOMERS)]
        body = {"transaction_id": base + i, "amount": 20.0 + i % 50, "user_key": customer.user_key}
        started = time.perf_counter()
        response = client.post("/v1/score", json=body)
        elapsed = (time.perf_counter() - started) * 1000
        if response.status_code == 200:
            latencies.append(elapsed)
        else:
            errors += 1
    return latencies, errors


def probe(client: httpx.Client, url: str, *, requests: int, timeout_s: float) -> ProbeResult:
    cold, attempts, version = wait_ready(client, timeout_s=timeout_s)
    latencies, errors = score_latencies(client, requests=requests)
    return ProbeResult(url, cold, attempts, version, latencies, errors)


def render(result: ProbeResult, when: datetime) -> str:
    ok = len(result.latencies_ms)
    lines = [
        "# Probe of the deployed API",
        "",
        f"Measured {when:%Y-%m-%d %H:%M} UTC against `{result.url}` from this machine "
        "(network included), model `" + str(result.model_version) + "`.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Time until `/ready` answered 200 | {result.cold_start_s:.1f} s "
        f"({result.ready_attempts} attempts) |",
        f"| Score requests answered | {ok} of {ok + result.errors} |",
    ]
    if ok:
        lines += [
            f"| p50 latency | {result.percentile(0.50):.0f} ms |",
            f"| p95 latency | {result.percentile(0.95):.0f} ms |",
            f"| p99 latency | {result.percentile(0.99):.0f} ms |",
            f"| max latency | {max(result.latencies_ms):.0f} ms |",
            f"| mean latency | {statistics.fmean(result.latencies_ms):.0f} ms |",
        ]
    lines += [
        "",
        "The first line is a cold start only when the instance was asleep (idle for 15",
        "minutes or more on the free plan); otherwise it is one round trip.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", required=True, help="base URL of the deployed API")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for /ready")
    parser.add_argument("--out", type=Path, default=Path("reports/render_probe.md"))
    args = parser.parse_args(argv)
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    url = args.url.rstrip("/")
    with httpx.Client(base_url=url, timeout=30.0) as client:
        try:
            result = probe(client, url, requests=args.requests, timeout_s=args.timeout)
        except (RuntimeError, TimeoutError) as error:
            print(f"probe failed: {error}", file=sys.stderr)
            return 2
    report = render(result, datetime.now(UTC))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
