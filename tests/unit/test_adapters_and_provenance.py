import subprocess
import zipfile
from pathlib import Path

import pytest

from fraudlens.adapters.kaggle_download import DownloadError, KagglehubDownloader, safe_extract
from fraudlens.core.datasets.base import KaggleSource
from fraudlens.training.provenance import git_sha, run_tags


def test_safe_extract_refuses_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(DownloadError, match="outside"):
        safe_extract(archive, tmp_path / "dest")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_extracts_normal_members(tmp_path: Path) -> None:
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("train_identity.csv", "TransactionID\n1\n")
    safe_extract(archive, tmp_path / "dest")
    assert (
        (tmp_path / "dest" / "train_identity.csv")
        .read_text(encoding="utf-8")
        .startswith("TransactionID")
    )


def test_download_failure_explains_token_and_rules(tmp_path: Path) -> None:
    # conftest makes every kagglehub download raise, standing in for a missing token
    source = KaggleSource(kind="competition", handle="ieee-fraud-detection")
    with pytest.raises(DownloadError, match=r"kaggle\.json.*accepted its rules"):
        KagglehubDownloader().download(source, tmp_path / "raw")


def test_downloader_unzips_and_removes_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kagglehub  # noqa: PLC0415

    def fake(handle: str, output_dir: str) -> str:
        with zipfile.ZipFile(Path(output_dir) / f"{handle.replace('/', '-')}.zip", "w") as zf:
            zf.writestr("log.csv", "step\n1\n")
        return output_dir

    monkeypatch.setattr(kagglehub, "dataset_download", fake)
    KagglehubDownloader().download(KaggleSource(kind="dataset", handle="a/b"), tmp_path)
    assert (tmp_path / "log.csv").exists()
    assert not list(tmp_path.glob("*.zip"))


def test_git_sha_in_a_repo(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)  # noqa: S603, S607
    (tmp_path / "f").write_text("x", encoding="utf-8")
    for args in (["add", "f"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)  # noqa: S603, S607
    sha = git_sha(tmp_path)
    assert len(sha) == 40
    (tmp_path / "f").write_text("y", encoding="utf-8")
    assert git_sha(tmp_path).endswith("-dirty")


def test_git_sha_outside_a_repo(tmp_path: Path) -> None:
    assert git_sha(tmp_path) == "unknown"


def test_run_tags(tmp_path: Path) -> None:
    (tmp_path / "VERSION").write_text("v1\n", encoding="utf-8")
    assert run_tags(tmp_path / "VERSION", tmp_path) == {"data_version": "v1", "git_sha": "unknown"}
