"""Locust load test for ``POST /v1/score`` (FL-18).

Each simulated client sends about one transaction per second (``poisson(1)``), so the
number of clients is the target request rate. Transactions are rows of the silver
table under ``FRAUDLENS_DATA_DIR`` (the synthetic fixture unless you point it at real
data; a seeded sample of at most ``SAMPLE_ROWS`` of them), each sent with a fresh
transaction id and no ``event_time``, so the API stamps it with the time it arrives.

Two requests in flight for the same user can reach the feature store in the other order
from the one they were stamped in, and the API then answers 409 out-of-order. A real
client avoids that by sending ``event_time`` or keeping one user's requests in sequence;
here each simulated client gets its own copy of every entity key (``user_key`` and the
rest), so one client's requests never race another's.

    uv run locust -f tests/load/locustfile.py --host http://127.0.0.1:8000

``scripts/load_test.py`` (``make load-test``) runs it headless at increasing rates.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
from locust import FastHttpUser, events, poisson, task

DROP = {"transaction_id", "event_time", "event_seconds", "is_fraud"}
#: The full IEEE-CIS table (590k rows, 440 columns) does not fit in memory as dictionaries.
SAMPLE_ROWS = 10_000
_rows: list[dict[str, Any]] = []
_ids = itertools.count(int(time.time() * 1000) * 1000)
_clients = itertools.count()


def _model_columns(frame: pl.DataFrame) -> list[str]:
    """The columns to send: what the bundle's student reads, plus the id and entity keys.

    The API takes at most 256 extra fields, fewer than the real silver table has. Without a
    bundle on this machine (testing a remote API) every column is sent.
    """
    path = Path(os.environ.get("FRAUDLENS_BUNDLE_DIR", "bundle")) / "student.json"
    if not path.exists():
        return frame.columns
    student = json.loads(path.read_text(encoding="utf-8"))
    read = {*student["numeric_columns"], *student["categorical_columns"], "amount"}
    return [c for c in frame.columns if c in read or c.endswith("_key")]


def _load_rows() -> list[dict[str, Any]]:
    data_dir = Path(os.environ.get("FRAUDLENS_DATA_DIR", "data"))
    path = data_dir / "silver" / "transactions.parquet"
    frame = pl.read_parquet(path)
    frame = frame.sample(min(SAMPLE_ROWS, frame.height), seed=42)
    frame = frame.select(_model_columns(frame))
    rows = []
    for row in frame.to_dicts():
        body: dict[str, Any] = {}
        for key, value in row.items():
            if key in DROP or value is None or isinstance(value, datetime | bool):
                continue
            if isinstance(value, float) and not math.isfinite(value):
                continue
            body[key] = value
        rows.append(body)
    return rows


@events.init.add_listener
def _on_init(**_kwargs: Any) -> None:
    _rows.extend(_load_rows())


class ScoringClient(FastHttpUser):
    # Random (exponential) gaps averaging one second: arrivals look like independent
    # customers. A fixed one-second pace would keep every client in step, so all of them
    # would hit the API in the same millisecond each second.
    wait_time = poisson(1)

    def on_start(self) -> None:
        self.namespace = f"c{next(_clients)}:"
        time.sleep(random.random())  # noqa: S311 - Locust starts all clients at once

    @task
    def score(self) -> None:
        body = dict(random.choice(_rows))  # noqa: S311 - sampling, not security
        for key, value in body.items():
            if key.endswith("_key") and isinstance(value, str):
                body[key] = self.namespace + value
        body["transaction_id"] = next(_ids)
        with self.client.post("/v1/score", json=body, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"{response.status_code}: {response.text[:200]}")
