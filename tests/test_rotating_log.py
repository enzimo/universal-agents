"""Unit tests for symlink-safe size-based log rotation in rotating_log.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from access_control import safe_open
from access_control.safe_open import UnsafePath
from rotating_log import append_rotating_log, prepare_rotating_log


def test_append_rotating_log_rotates_and_caps_backups_and_mode(tmp_path: Path) -> None:
    for index in range(10):
        payload = f"entry-{index:02d}-".encode("utf-8") + (b"x" * 20) + b"\n"
        append_rotating_log(tmp_path, ("logs", "service.log"), payload, max_bytes=64, backup_count=3, mode=0o600)

    logs_dir = tmp_path / "logs"
    active = logs_dir / "service.log"
    backups = [logs_dir / f"service.log.{i}" for i in range(1, 4)]
    assert active.is_file()
    assert all(path.is_file() for path in backups)
    assert not (logs_dir / "service.log.4").exists()

    for path in [active, *backups]:
        assert path.stat().st_size <= 64
        assert path.stat().st_mode & 0o077 == 0

    assert b"entry-09-" in active.read_bytes()


def test_append_rotating_log_splits_chunk_larger_than_max_bytes(tmp_path: Path) -> None:
    data = b"A" * 100 + b"B" * 100 + b"C" * 50
    written = append_rotating_log(tmp_path, ("logs", "burst.log"), data, max_bytes=100, backup_count=2)
    assert written == 250

    logs_dir = tmp_path / "logs"
    assert (logs_dir / "burst.log").read_bytes() == b"C" * 50
    assert (logs_dir / "burst.log.1").read_bytes() == b"B" * 100
    assert (logs_dir / "burst.log.2").read_bytes() == b"A" * 100
    assert not (logs_dir / "burst.log.3").exists()


def test_prepare_rotating_log_rotates_oversized_existing_log(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    active = logs_dir / "sidecar.log"
    active.write_bytes(b"old" * 40)

    offset = prepare_rotating_log(tmp_path, ("logs", "sidecar.log"), max_bytes=100, backup_count=3)

    assert offset == 0
    assert active.stat().st_size == 0
    assert active.stat().st_mode & 0o077 == 0
    assert (logs_dir / "sidecar.log.1").read_bytes() == b"old" * 40


def test_rotating_log_refuses_symlinks_on_active_backup_and_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("do-not-touch", encoding="utf-8")

    # Symlink at active log path
    logs_dir = tmp_path / "case1" / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "app.log").symlink_to(outside)
    with pytest.raises(UnsafePath) as exc_info:
        append_rotating_log(tmp_path / "case1", ("logs", "app.log"), b"hello\n", max_bytes=100, backup_count=3)
    assert exc_info.value.reason == safe_open.REASON_LINK
    assert outside.read_text(encoding="utf-8") == "do-not-touch"

    # Symlink at backup slot (.log.2)
    logs_dir2 = tmp_path / "case2" / "logs"
    logs_dir2.mkdir(parents=True)
    (logs_dir2 / "app.log").write_bytes(b"x" * 80)
    (logs_dir2 / "app.log.2").symlink_to(outside)
    with pytest.raises(UnsafePath) as exc_info:
        append_rotating_log(tmp_path / "case2", ("logs", "app.log"), b"y" * 50, max_bytes=100, backup_count=3)
    assert exc_info.value.reason == safe_open.REASON_LINK
    assert outside.read_text(encoding="utf-8") == "do-not-touch"
    assert (logs_dir2 / "app.log").read_bytes() == b"x" * 80

    # Symlink at target parent directory (logs/)
    case3 = tmp_path / "case3"
    case3.mkdir()
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    (case3 / "logs").symlink_to(real_dir)
    with pytest.raises(UnsafePath) as exc_info:
        prepare_rotating_log(case3, ("logs", "app.log"), max_bytes=100, backup_count=3)
    assert exc_info.value.reason == safe_open.REASON_LINK
    assert not (real_dir / "app.log").exists()


def test_rotating_log_refuses_fifo_and_hardlink_without_blocking(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    fifo = logs_dir / "pipe.log"
    os.mkfifo(fifo)
    with pytest.raises(UnsafePath) as exc_info:
        append_rotating_log(tmp_path, ("logs", "pipe.log"), b"line\n", max_bytes=100, backup_count=3)
    assert exc_info.value.reason == safe_open.REASON_NOT_REGULAR_FILE

    target = tmp_path / "shared.txt"
    target.write_text("original", encoding="utf-8")
    os.link(target, logs_dir / "hardlink.log")
    with pytest.raises(UnsafePath) as exc_info:
        prepare_rotating_log(tmp_path, ("logs", "hardlink.log"), max_bytes=100, backup_count=3)
    assert exc_info.value.reason == safe_open.REASON_SEVERAL_LINKS
    assert target.read_text(encoding="utf-8") == "original"


def test_rotating_log_validates_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        prepare_rotating_log(tmp_path, ("app.log",), max_bytes=0, backup_count=3)
    with pytest.raises(ValueError, match="backup_count"):
        append_rotating_log(tmp_path, ("app.log",), b"x", max_bytes=10, backup_count=-1)
