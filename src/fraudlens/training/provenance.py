"""Provenance tags every MLflow run carries: data version and git sha."""

import shutil
import subprocess
from pathlib import Path

from fraudlens.core.versioning import read_version


def git_sha(repo: Path = Path()) -> str:
    """The current commit, with ``-dirty`` if there are uncommitted changes; ``unknown`` if
    git is unavailable (for example in an exported tarball)."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        sha = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            [git, "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603
            [git, "status", "--porcelain", "--untracked-files=no"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def run_tags(version_file: Path, repo: Path = Path()) -> dict[str, str]:
    return {"data_version": read_version(version_file), "git_sha": git_sha(repo)}
