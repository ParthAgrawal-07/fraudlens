"""Replay test-period transactions into a running scoring API (FL-19).

Reads the test split (``DATA_DIR/gold/test.parquet``) in event-time order, sends each row
to ``POST /v1/score`` at ``--rps`` requests per second with asyncio and httpx (at most
``--concurrency`` in flight), sends its label to ``POST /v1/labels`` ``--label-delay``
seconds later, and writes every request and answer to a Parquet run log.

``--scenario velocity_attack --start 60`` mixes in a velocity attack from the row the
replay reaches 60 seconds in: a few cards suddenly make many small purchases from new
devices, all labelled fraud (``fraudlens.core.replay.velocity_attack``).

The API rejects a transaction id it has already scored, so replay into a fresh Redis
database (or flush it) each time. A replay is one client far past the default 600
requests a minute (ADR-0023), so start the API with its rate limit off:

    FRAUDLENS_RATE_LIMIT_PER_MINUTE=0 FRAUDLENS_REDIS_URL=redis://localhost:6379/3 make serve &
    make replay REPLAY_ROWS=5000 REPLAY_RPS=50 REPLAY_FLAGS="--scenario velocity_attack --start 30"

``--fail-on-error`` exits 1 after writing the run log when any request was not answered
200, so an automated run cannot pass on refused traffic (FL-81).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from fraudlens.core.layout import DataLayout
from fraudlens.core.replay import (
    SCENARIOS,
    AttackConfig,
    ReplayRecord,
    Response,
    injected_rows,
    plan,
    run,
)
from fraudlens.core.splits import EVENT_TIME

LOG_SCHEMA: dict[str, Any] = {
    "kind": pl.String,
    "transaction_id": pl.Int64,
    "scenario": pl.String,
    "event_time": pl.Datetime("us", "UTC"),
    "is_fraud": pl.Boolean,
    "scheduled_s": pl.Float64,
    "sent_s": pl.Float64,
    "latency_ms": pl.Float64,
    "status": pl.Int64,
    "fraud_probability": pl.Float64,
    "decision": pl.String,
    "model_version": pl.String,
    "error": pl.String,
    "arm": pl.String,
    "shadow_probability": pl.Float64,
    "customer_cluster": pl.String,
}
ATTACK_SUFFIX = "_attacks.parquet"


class HttpTransport:
    """The API over HTTP with one shared httpx client."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def score(self, body: Mapping[str, Any]) -> Response:
        return await self._post("/v1/score", body)

    async def label(self, body: Mapping[str, Any]) -> Response:
        return await self._post("/v1/labels", body)

    async def _post(self, path: str, body: Mapping[str, Any]) -> Response:
        answer = await self.client.post(path, json=dict(body))
        try:
            parsed = answer.json()
        except ValueError:
            parsed = None
        return Response(answer.status_code, parsed if isinstance(parsed, dict) else None)


def load_rows(data_dir: Path, split: str, limit: int | None) -> list[dict[str, Any]]:
    path = DataLayout(data_dir).gold_split(split)
    if not path.exists():
        sys.exit(f"{path} not found: run make splits first")
    frame = pl.read_parquet(path).sort(EVENT_TIME, "transaction_id", maintain_order=True)
    if limit is not None:
        frame = frame.head(limit)
    return frame.to_dicts()


def model_columns(bundle_dir: Path) -> list[str] | None:
    """The columns the bundle's student reads; ``None`` (send all) without a bundle."""
    path = bundle_dir / "student.json"
    if not path.exists():
        return None
    student = json.loads(path.read_text(encoding="utf-8"))
    return [*student["numeric_columns"], *student["categorical_columns"]]


def write_log(records: Sequence[ReplayRecord], path: Path) -> pl.DataFrame:
    frame = pl.DataFrame([asdict(r) for r in records], schema=LOG_SCHEMA, orient="row")
    frame = frame.sort("sent_s")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return frame


def attacks_path(log: Path) -> Path:
    """Where the injected attack rows of a run go: next to the run log."""
    return log.with_name(log.stem + ATTACK_SUFFIX)


def write_attacks(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """The injected rows with every gold column, for ``make retrain`` (FL-21)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(list(rows), infer_schema_length=None).write_parquet(path)


def summary(frame: pl.DataFrame) -> str:
    scores = frame.filter(pl.col("kind") == "score")
    ok = scores.filter(pl.col("status") == 200)
    lines = [
        f"score requests: {scores.height} ({ok.height} answered 200)",
        f"label requests: {frame.height - scores.height}",
    ]
    if ok.height:
        p50, p99 = (ok["latency_ms"].quantile(q) for q in (0.5, 0.99))
        lines.append(f"latency p50 {p50:.1f} ms, p99 {p99:.1f} ms")
        for scenario, part in ok.group_by("scenario", maintain_order=True):
            decisions = Counter(part["decision"].to_list())
            lines.append(f"  {scenario[0]}: {part.height} scored, decisions {dict(decisions)}")
    failed = Counter(frame.filter(pl.col("status") != 200)["status"].to_list())
    if failed:
        lines.append(f"non-200 answers by status: {dict(failed)}")
    if 429 in failed:
        lines.append(
            "429 means the API's rate limit refused the request: "
            "start it with FRAUDLENS_RATE_LIMIT_PER_MINUTE=0"
        )
    return "\n".join(lines)


async def _replay(args: argparse.Namespace) -> list[ReplayRecord]:
    rows = load_rows(args.data_dir, args.split, args.rows)
    if args.candidate_dir:
        card = json.loads((args.candidate_dir / "student.json").read_text(encoding="utf-8"))
        cutoff = datetime.fromisoformat(card["window"]["labels_until"])
        rows = [r for r in rows if r[EVENT_TIME] > cutoff]
        if not rows:
            raise ValueError("no holdout transactions after the candidate cutoff")
    attack = None
    if args.scenario == "velocity_attack":
        attack = AttackConfig(
            start_seconds=args.start,
            users=args.attack_users,
            per_user=args.attack_per_user,
            minutes=args.attack_minutes,
            seed=args.seed + int(bool(args.candidate_dir)),
            id_offset=1_000_000_000 if args.candidate_dir else 0,
        )
        attacks = injected_rows(rows, rps=args.rps, attack=attack)
        write_attacks(attacks, attacks_path(args.log))
        print(f"{len(attacks)} attack rows: {attacks_path(args.log)}", flush=True)
    schedule = plan(
        rows,
        rps=args.rps,
        label_delay_seconds=args.label_delay,
        attack=attack,
        columns=model_columns(args.bundle_dir),
    )
    print(f"replaying {len(rows)} rows ({len(schedule)} requests) to {args.host}", flush=True)
    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.host, timeout=args.timeout, limits=limits) as client:
        return await run(schedule, HttpTransport(client), concurrency=args.concurrency)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("bundle"))
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--rows", type=int, default=None, help="replay only the first N rows")
    parser.add_argument("--rps", type=float, default=50.0, help="score requests per second")
    parser.add_argument("--concurrency", type=int, default=32, help="requests in flight at most")
    parser.add_argument(
        "--label-delay", type=float, default=30.0, help="seconds from a score to its label"
    )
    parser.add_argument("--scenario", default="none", choices=SCENARIOS)
    parser.add_argument(
        "--start", type=float, default=60.0, help="replay seconds before the attack starts"
    )
    parser.add_argument("--attack-users", type=int, default=25)
    parser.add_argument("--attack-per-user", type=int, default=12)
    parser.add_argument("--attack-minutes", type=float, default=10.0)
    parser.add_argument("--candidate-dir", type=Path, help="Replay only fresh holdout transactions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--log", type=Path, default=Path("build/replay/run.parquet"))
    parser.add_argument(
        "--fail-on-error", action="store_true", help="exit 1 unless every request got a 200"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    records = asyncio.run(_replay(args))
    frame = write_log(records, args.log)
    print(summary(frame))
    print(f"run log: {args.log}")
    failed = sum(record.status != 200 for record in records)
    if args.fail_on_error and failed:
        sys.exit(f"{failed} of {len(records)} requests were not answered 200")


if __name__ == "__main__":
    main()
