#!/usr/bin/env python3
"""Prove that several API instances behave as one (FL-90): make scale-check, and a CI step.

Starts a Compose project of its own (the image fraudlens-api:dev must exist), with Redis,
three instances and the load balancer, then checks that

1. every instance gets requests;
2. a payment scored by one instance is a duplicate for the others;
3. no payment is lost or scored twice while one instance is killed, and the balancer finds
   the instance again when it is back;
4. the instances share one rate limit, which a forged X-Forwarded-For does not get around.

Standard library only, so it needs nothing but Docker and Python.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = os.environ.get("LB_PORT", "8010")
URL = f"http://127.0.0.1:{PORT}"
PROJECT = f"fl-scale-{int(time.time())}"
RATE_PER_MINUTE = 60
BURST = 60  # FRAUDLENS_RATE_LIMIT_BURST's default
PAYMENTS = 40
NO_ANSWER = 0


def compose(*args: str) -> str:
    env = {
        **os.environ,
        "COMPOSE_PROJECT_NAME": PROJECT,
        "LB_PORT": PORT,
        "REPLICAS": "3",
        "FRAUDLENS_RATE_LIMIT_PER_MINUTE": str(RATE_PER_MINUTE),
    }
    files = ["-f", "docker-compose.yml", "-f", "docker-compose.scale.yml"]
    done = subprocess.run(
        ["docker", "compose", *files, *args],
        cwd=ROOT, env=env, check=True, text=True, stdout=subprocess.PIPE,
    )  # fmt: skip
    return done.stdout


def ask(
    path: str, body: dict[str, object] | None = None, headers: dict[str, str] | None = None
) -> tuple[int, str]:
    """The status and the instance that answered. Every request is a connection of its own."""
    request = urllib.request.Request(
        URL + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"content-type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.headers.get("x-served-by", "")
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("x-served-by", "")
    except OSError:
        return NO_ANSWER, ""


def payment(transaction_id: int) -> dict[str, object]:
    return {"transaction_id": transaction_id, "amount": 20.0, "user_key": "scale-check"}


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"::error::{message}")


def instances(wanted: int) -> set[str]:
    """Who answers /health, once ``wanted`` instances do (or after 20 seconds)."""
    deadline = time.monotonic() + 20
    seen: set[str] = set()
    while len(seen) != wanted and time.monotonic() < deadline:
        seen = {name for status, name in (ask("/health") for _ in range(12)) if status == 200}
    return seen


def check_shared_state() -> None:
    first = ask("/v1/score", payment(1))
    again = [ask("/v1/score", payment(1)) for _ in range(3)]
    expect(first[0] == 200, f"the first score answered {first}")
    expect({status for status, _ in again} == {409}, f"a duplicate was not refused: {again}")
    print(f"2. scored by {first[1]}, refused as a duplicate by {sorted({n for _, n in again})}")


def check_a_lost_instance() -> None:
    victim = compose("ps", "-q", "api").split()[0]
    retried = 0
    for i in range(PAYMENTS):
        if i == PAYMENTS // 4:
            subprocess.run(["docker", "kill", victim], check=True, stdout=subprocess.DEVNULL)
        body, key = payment(100 + i), {"idempotency-key": f"scale-{i}"}
        status, _ = ask("/v1/score", body, key)
        if status != 200:  # what a payment system does: ask again with the same key
            retried += 1
            time.sleep(0.5)
            status, _ = ask("/v1/score", body, key)
        expect(status == 200, f"payment {i} answered {status} with an instance down")
    expect(len(instances(2)) == 2, "the killed instance still gets requests")
    compose("up", "-d", "--no-build", "--wait", "api")
    expect(len(instances(3)) == 3, "the instance that came back gets no requests")
    print(f"3. {PAYMENTS} of {PAYMENTS} payments scored with an instance killed, {retried} retried")


def check_shared_limit() -> None:
    time.sleep(1)
    sent = 3 * BURST
    start = time.monotonic()
    with ThreadPoolExecutor(12) as pool:
        answers = list(
            pool.map(
                lambda i: ask("/v1/cases/none", None, {"x-forwarded-for": f"198.51.100.{i}"}),
                range(sent),
            )
        )
    most = BURST + RATE_PER_MINUTE / 60 * (time.monotonic() - start) + 1
    allowed = sum(status == 404 for status, _ in answers)
    limited = sum(status == 429 for status, _ in answers)
    expect(allowed + limited == sent, f"unexpected answers: {sorted({s for s, _ in answers})}")
    expect(0 < allowed <= most, f"{allowed} requests passed a limit of {BURST}")
    refused_by = {name for status, name in answers if status == 429}
    expect(len(refused_by) == 3, f"only {sorted(refused_by)} limited")
    print(f"4. {allowed} of {sent} requests passed one limit of {BURST} shared by 3 instances")


def main() -> None:
    try:
        compose("up", "-d", "--no-build", "--wait", "redis", "api", "lb")
        names = instances(3)
        expect(len(names) == 3, f"only {sorted(names)} answered")
        print(f"1. requests reach {', '.join(sorted(names))}")
        check_shared_state()
        check_a_lost_instance()
        check_shared_limit()
    except BaseException:
        print(compose("logs", "--tail", "40"))
        raise
    finally:
        compose("stop", "--timeout", "3")
    print(f"left over: the stopped Compose project {PROJECT}")


if __name__ == "__main__":
    main()
