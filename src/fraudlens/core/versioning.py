"""Content-addressed data versions.

The data version is a SHA-256 over the bytes of the silver Parquet files (with their names),
so any change to any value, column or row changes the version. It is written to
``data/VERSION`` and logged as the ``data_version`` tag of every MLflow run.

Parquet bytes also depend on the writer (Polars version, compression), which is pinned by
``uv.lock``; rebuilding with a different lock file may change the hash without changing the
data. That is the safe direction: a version can be "new" for nothing, never "same" by accident.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def data_version(files: Iterable[Path]) -> str:
    """Hash a set of files into one version string, independent of the order given."""
    paths = sorted(files, key=lambda p: p.name)
    if not paths:
        msg = "data_version needs at least one file"
        raise ValueError(msg)
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        msg = f"file names must be unique to version them, got {names}"
        raise ValueError(msg)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(file_sha256(path).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def read_version(version_file: Path) -> str:
    """Read ``data/VERSION``; fail with a hint if ``make data`` has not run."""
    if not version_file.exists():
        msg = f"{version_file} not found; run `make data` (or `make data-fixture`) first"
        raise FileNotFoundError(msg)
    return version_file.read_text(encoding="utf-8").strip()
