"""Flamegraph of ``POST /v1/score`` under load with py-spy (FL-24): ``make profile``.

Starts the stack like ``make bench-compare`` (fresh Redis, one uvicorn worker, the mode
in ``--optimizations``), drives it with Locust at ``--rps`` for ``--seconds`` and samples
the worker with ``py-spy record`` meanwhile. Writes the flamegraph to ``--output``
(``docs/perf/v1.svg``) and the three functions with the most samples of their own (the
leaf frame, idle threads left out) to ``--hotspots`` (``docs/perf/v1-hotspots.md``).

py-spy is in the dev dependencies. Sampling another process needs ptrace rights: on
Linux run as the process owner (the script starts the API itself, so that holds); in a
container you may need ``--cap-add SYS_PTRACE``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_compare import api, redis_server
from load_test import run_step

from fraudlens.config import Settings

#: Leaf frames that only mean a thread was waiting for work.
IDLE = (
    "wait (threading.py",
    "select (selectors.py",
    "_worker (",
    "run_forever",
    "epoll",
    "(asyncio/runners.py",  # the event loop blocked in its native poll
)


def hotspots(collapsed: str, top: int = 3) -> list[tuple[str, int, float]]:
    """``(function, samples, share)`` of the leaf frames with the most samples.

    ``collapsed`` is py-spy's raw format: one ``frame;frame;...;leaf count`` per line.
    """
    leaves: Counter[str] = Counter()
    total = 0
    for line in collapsed.splitlines():
        stack, _, count = line.rpartition(" ")
        if not stack or not count.isdigit():
            continue
        leaf = stack.split(";")[-1].strip()
        if any(marker in leaf for marker in IDLE):
            continue
        leaves[leaf] += int(count)
        total += int(count)
    return [(name, n, n / total) for name, n in leaves.most_common(top)] if total else []


def tidy_svg(path: Path) -> None:
    """Drop this machine's paths from the flamegraph's title and end it with a newline."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r">[^<>]*py-spy record [^<>]*<", ">py-spy record (make profile)<", text, count=1)
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--rps", type=int, default=50)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--rate", type=int, default=200, help="py-spy samples per second")
    parser.add_argument("--optimizations", default="", help="comma-separated, empty is v1")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("bundle"))
    parser.add_argument("--redis-url", default=None)
    parser.add_argument("--output", type=Path, default=Path("docs/perf/v1.svg"))
    parser.add_argument("--hotspots", type=Path, default=Path("docs/perf/v1-hotspots.md"))
    args = parser.parse_args(argv)
    py_spy = shutil.which("py-spy")
    if py_spy is None:
        print("py-spy not found: run `uv sync` (it is a dev dependency)", file=sys.stderr)
        return 2
    os.environ["FRAUDLENS_DATA_DIR"] = str(args.data_dir)
    os.environ["FRAUDLENS_BUNDLE_DIR"] = str(args.bundle_dir)
    settings = Settings(data_dir=args.data_dir, bundle_dir=args.bundle_dir)
    names = frozenset(n.strip() for n in args.optimizations.split(",") if n.strip())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        redis_server(args.redis_url) as redis_url,
        api(settings, redis_url, names) as running,
        tempfile.TemporaryDirectory() as workdir,
    ):
        url, pid = running.url, running.pid
        raw = Path(workdir) / "profile.txt"
        common = [py_spy, "record", "--pid", str(pid), "--rate", str(args.rate)]
        duration = ["--duration", str(args.seconds), "--nonblocking"]
        recorders = [
            subprocess.Popen([*common, *duration, "-o", str(args.output)]),  # noqa: S603
            subprocess.Popen([*common, *duration, "--format", "raw", "-o", str(raw)]),  # noqa: S603
        ]
        time.sleep(1)
        load = threading.Thread(target=run_step, args=(url, args.rps, args.seconds, Path(workdir)))
        load.start()
        load.join()
        for recorder in recorders:
            recorder.wait(args.seconds + 60)
        top = hotspots(raw.read_text(encoding="utf-8"))
    tidy_svg(args.output)
    mode = ",".join(sorted(names)) or "v1 (no optimizations)"
    lines = [
        f"# Scoring hotspots: {mode}",
        "",
        f"Written by `make profile` on {datetime.now(UTC):%Y-%m-%d %H:%M} UTC: py-spy at "
        f"{args.rate} samples/s on the API worker while Locust sent {args.rps} req/s for "
        f"{args.seconds} s. Flamegraph: [{args.output.name}]({args.output.name}).",
        "",
        "Functions with the most samples of their own (idle threads left out). Samples count "
        "every thread, so a call made by many request threads at once, or one that waits on "
        "native code or the network, weighs more than its CPU time:",
        "",
        "| # | Function | Samples | Share of busy samples |",
        "|---:|---|---:|---:|",
    ]
    lines += [f"| {i} | `{n}` | {c:,} | {s:.1%} |" for i, (n, c, s) in enumerate(top, 1)]
    args.hotspots.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
