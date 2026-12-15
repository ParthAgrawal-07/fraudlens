"""RawDataDownloader adapter backed by ``kagglehub``.

Credentials are read by kagglehub itself (``~/.kaggle/kaggle.json`` or the
``KAGGLE_USERNAME``/``KAGGLE_KEY`` environment variables); FraudLens never reads or logs them.
For a competition such as IEEE-CIS you must also accept its rules once on kaggle.com.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from fraudlens.core.datasets.base import KaggleSource


class DownloadError(RuntimeError):
    """The dataset could not be downloaded; the message says what to check."""


_HINT = (
    "Check that (1) your Kaggle API token is in ~/.kaggle/kaggle.json or in "
    "KAGGLE_USERNAME/KAGGLE_KEY, and (2) for a competition you have accepted its rules on "
    "kaggle.com (for IEEE-CIS: kaggle.com/competitions/ieee-fraud-detection/rules)."
)


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract a zip, refusing members that would land outside ``destination``."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                msg = f"refusing to extract {member.filename!r} outside {root}"
                raise DownloadError(msg)
        zf.extractall(root)  # every member path was checked above


class KagglehubDownloader:
    """Implements :class:`fraudlens.core.ports.RawDataDownloader`."""

    def download(self, source: KaggleSource, destination: Path) -> None:
        import kagglehub  # noqa: PLC0415 - imported lazily so tests and CI never load it

        destination.mkdir(parents=True, exist_ok=True)
        try:
            if source.kind == "competition":
                kagglehub.competition_download(source.handle, output_dir=str(destination))
            else:
                kagglehub.dataset_download(source.handle, output_dir=str(destination))
        except Exception as exc:
            msg = f"downloading {source.kind} {source.handle!r} failed: {exc}. {_HINT}"
            raise DownloadError(msg) from exc
        for archive in sorted(destination.glob("*.zip")):
            safe_extract(archive, destination)
            archive.unlink()
