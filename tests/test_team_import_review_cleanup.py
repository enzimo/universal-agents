"""Tests for link-safe 30-day cleanup of finished runtime/team-import/review folders."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import fcntl
import logging
import os
from pathlib import Path

import pytest

from ua_kernel.instance_layout import InstanceLayout
from team_transfer.review_cleanup import (
    TEAM_IMPORT_REVIEW_RETENTION_DAYS,
    prune_finished_team_import_reviews,
)

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _set_tree_mtime(path: Path, timestamp: float) -> None:
    for root, dirs, files in os.walk(path, topdown=False):
        root_path = Path(root)
        for name in files:
            os.utime(root_path / name, (timestamp, timestamp), follow_symlinks=False)
        for name in dirs:
            os.utime(root_path / name, (timestamp, timestamp), follow_symlinks=False)
    os.utime(path, (timestamp, timestamp), follow_symlinks=False)


def _make_review(review_dir: Path, name: str, *, age_days: float, recent_file_days: float | None = None) -> Path:
    folder = review_dir / name
    (folder / "schedules").mkdir(parents=True)
    (folder / "review.json").write_text('{"schema_version": 1}', encoding="utf-8")
    sched = folder / "schedules" / "item.md"
    sched.write_text("# schedule\n", encoding="utf-8")
    old_ts = (NOW - timedelta(days=age_days)).timestamp()
    _set_tree_mtime(folder, old_ts)
    if recent_file_days is not None:
        recent_ts = (NOW - timedelta(days=recent_file_days)).timestamp()
        os.utime(sched, (recent_ts, recent_ts))
    return folder


def _write_receipt(layout: InstanceLayout, *, age_days: float) -> Path:
    layout.team_import_dir.mkdir(parents=True, exist_ok=True)
    receipt = layout.team_import_receipt_path
    receipt.write_text('{"source_mac": "abc"}', encoding="utf-8")
    ts = (NOW - timedelta(days=age_days)).timestamp()
    os.utime(receipt, (ts, ts))
    return receipt


def test_prunes_finished_reviews_older_than_30_days_and_preserves_active_ones(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert TEAM_IMPORT_REVIEW_RETENTION_DAYS == 30
    layout = InstanceLayout.at(tmp_path)
    _write_receipt(layout, age_days=45)
    old_review = _make_review(layout.team_import_review_dir, "mac_old_000001", age_days=45)
    active_review = _make_review(
        layout.team_import_review_dir, "mac_edited_002", age_days=45, recent_file_days=5
    )

    with caplog.at_level(logging.INFO):
        result = prune_finished_team_import_reviews(layout, now=NOW.timestamp())

    assert result.reviews_removed == 1
    assert not old_review.exists()
    assert active_review.exists()
    assert layout.team_import_review_dir.is_dir()
    assert layout.team_import_receipt_path.is_file()
    assert "event=team_import_reviews_pruned" in caplog.text


def test_preserves_reviews_without_receipt_or_with_recent_receipt_or_in_progress_marker(
    tmp_path: Path,
) -> None:
    # 1. No receipt (ongoing/pending onboarding)
    layout1 = InstanceLayout.at(tmp_path / "no_receipt")
    review1 = _make_review(layout1.team_import_review_dir, "mac_pending", age_days=60)
    res1 = prune_finished_team_import_reviews(layout1, now=NOW.timestamp())
    assert res1.reviews_removed == 0
    assert review1.exists()

    # 2. Recent receipt (<=30 days)
    layout2 = InstanceLayout.at(tmp_path / "recent_receipt")
    _write_receipt(layout2, age_days=10)
    review2 = _make_review(layout2.team_import_review_dir, "mac_recent_rcpt", age_days=60)
    res2 = prune_finished_team_import_reviews(layout2, now=NOW.timestamp())
    assert res2.reviews_removed == 0
    assert review2.exists()

    # 3. in-progress.json present (even as a broken symlink) halts pruning.
    layout3 = InstanceLayout.at(tmp_path / "in_progress")
    _write_receipt(layout3, age_days=60)
    review3 = _make_review(layout3.team_import_review_dir, "mac_in_prog", age_days=60)
    layout3.team_import_marker_path.symlink_to(tmp_path / "does_not_exist.json")
    res3 = prune_finished_team_import_reviews(layout3, now=NOW.timestamp())
    assert res3.reviews_removed == 0
    assert res3.skipped == 1
    assert review3.exists()


def test_preserves_reviews_when_locked_and_refuses_symlinks_or_fifo_lock(tmp_path: Path) -> None:
    # Held import.lock skips cleanly.
    layout1 = InstanceLayout.at(tmp_path / "locked")
    _write_receipt(layout1, age_days=60)
    review1 = _make_review(layout1.team_import_review_dir, "mac_locked", age_days=60)
    layout1.team_import_lock_path.write_text("", encoding="utf-8")
    with layout1.team_import_lock_path.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        res1 = prune_finished_team_import_reviews(layout1, now=NOW.timestamp())
    assert res1.reviews_removed == 0
    assert res1.skipped == 1
    assert review1.exists()

    # FIFO at import.lock is refused without blocking.
    layout2 = InstanceLayout.at(tmp_path / "fifo_lock")
    _write_receipt(layout2, age_days=60)
    review2 = _make_review(layout2.team_import_review_dir, "mac_fifo", age_days=60)
    os.mkfifo(layout2.team_import_lock_path)
    res2 = prune_finished_team_import_reviews(layout2, now=NOW.timestamp())
    assert res2.reviews_removed == 0
    assert res2.skipped == 1
    assert review2.exists()

    # Symlink inside review/ and symlinked review/ dir never touch targets.
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "keep.txt"
    outside_file.write_text("keep", encoding="utf-8")
    old_ts = (NOW - timedelta(days=90)).timestamp()
    os.utime(outside_file, (old_ts, old_ts))

    layout3 = InstanceLayout.at(tmp_path / "symlink_entry")
    _write_receipt(layout3, age_days=60)
    layout3.team_import_review_dir.mkdir(parents=True)
    link_entry = layout3.team_import_review_dir / "mac_link"
    link_entry.symlink_to(outside_dir)
    res3 = prune_finished_team_import_reviews(layout3, now=NOW.timestamp())
    assert res3.reviews_removed == 0
    assert res3.skipped == 1
    assert outside_file.exists()

    layout4 = InstanceLayout.at(tmp_path / "symlink_review_dir")
    _write_receipt(layout4, age_days=60)
    layout4.team_import_review_dir.symlink_to(outside_dir)
    res4 = prune_finished_team_import_reviews(layout4, now=NOW.timestamp())
    assert res4.reviews_removed == 0
    assert res4.skipped == 1
    assert outside_file.exists()


def test_preserves_review_when_mtime_walk_hits_depth_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import team_transfer.review_cleanup as review_cleanup

    monkeypatch.setattr(review_cleanup, "MAX_DEPTH", 2)
    layout = InstanceLayout.at(tmp_path)
    _write_receipt(layout, age_days=60)
    deep_review = layout.team_import_review_dir / "mac_deep"
    nested = deep_review / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (nested / "leaf.txt").write_text("recent", encoding="utf-8")
    old_ts = (NOW - timedelta(days=60)).timestamp()
    _set_tree_mtime(deep_review, old_ts)

    result = prune_finished_team_import_reviews(layout, now=NOW.timestamp())
    assert result.reviews_removed == 0
    assert result.failures == 1
    assert deep_review.exists()


def test_records_flock_oserror_as_failure_without_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    layout = InstanceLayout.at(tmp_path)
    _write_receipt(layout, age_days=60)
    review = _make_review(layout.team_import_review_dir, "mac_flock_err", age_days=60)

    def _fail_flock(_fd: int, _op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", _fail_flock)
    result = prune_finished_team_import_reviews(layout, now=NOW.timestamp())
    assert result.reviews_removed == 0
    assert result.failures == 1
    assert review.exists()
