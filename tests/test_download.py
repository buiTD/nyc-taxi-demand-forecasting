"""Tests for the idempotent download skip logic (no network access)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from scripts.download_data import fetch

URL = "https://example.com/yellow_tripdata_2026-07.parquet"


def _fake_curl(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    """Emulate curl writing the -o target file, returning success."""
    out = cmd[cmd.index("-o") + 1]
    Path(out).write_bytes(b"y" * 200)
    return subprocess.CompletedProcess(cmd, 0)


def test_skip_when_size_matches(tmp_path: Path) -> None:
    dest = tmp_path / "file.parquet"
    dest.write_bytes(b"x" * 100)
    with patch("scripts.download_data.remote_size", return_value=100):
        assert fetch(URL, dest) == "skip"
    assert dest.read_bytes() == b"x" * 100


def test_download_when_size_differs(tmp_path: Path) -> None:
    dest = tmp_path / "file.parquet"
    dest.write_bytes(b"x" * 100)
    with (
        patch("scripts.download_data.remote_size", return_value=200),
        patch("scripts.download_data.subprocess.run", side_effect=_fake_curl),
    ):
        assert fetch(URL, dest) == "download"
    assert dest.read_bytes() == b"y" * 200


def test_download_when_file_absent(tmp_path: Path) -> None:
    dest = tmp_path / "file.parquet"
    with (
        patch("scripts.download_data.remote_size", return_value=200),
        patch("scripts.download_data.subprocess.run", side_effect=_fake_curl),
    ):
        assert fetch(URL, dest) == "download"
    assert dest.read_bytes() == b"y" * 200
