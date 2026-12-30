"""Let several pytest processes share one run, each test file running in exactly one of them.

``scripts/run_tests_in_parallel.py`` starts the processes with
``-p tests.shared_test_files --share-files DIR``. Every process collects the
whole selection, then takes the next unclaimed test file each time it finishes
one, so a slow file never leaves the other processes idle. A file is claimed by
creating a file with its number in ``DIR``, which the operating system lets
only one process do.

Whole files are shared, never single tests: module fixtures and tests that rely
on their file's order behave as they do in one process.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

STOP_FILE = "stop"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("share", "sharing one run between processes")
    group.addoption("--share-files", metavar="DIR", required=True, help="Folder where processes claim test files.")
    group.addoption("--share-worker", metavar="N", required=True, type=int, help="This process's number.")


def files_in_run_order(items: list[pytest.Item]) -> list[list[pytest.Item]]:
    """Tests grouped by file, largest source first so that no long file starts last.

    Every process must compute the same order, because a claim names a position.
    """

    groups: dict[Path, list[pytest.Item]] = {}
    for item in items:
        groups.setdefault(item.path, []).append(item)
    return [groups[path] for path in sorted(groups, key=lambda path: (-path.stat().st_size, str(path)))]


class _SharedRun:
    def __init__(self, folder: Path, worker: int) -> None:
        self.folder = folder
        self.worker = worker

    def claim(self, position: int) -> bool:
        try:
            os.close(os.open(self.folder / f"{position}.claimed", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        return True

    def stopped(self) -> bool:
        return (self.folder / STOP_FILE).exists()

    def claimed_items(self, items: list[pytest.Item]) -> Iterator[pytest.Item]:
        for position, group in enumerate(files_in_run_order(items)):
            if self.stopped():
                return
            if self.claim(position):
                yield from group

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self, session: pytest.Session) -> bool:
        """pytest's own loop (``_pytest.main.pytest_runtestloop``) over this process's share."""

        if session.testsfailed and not session.config.option.continue_on_collection_errors:
            raise session.Interrupted(f"{session.testsfailed} error(s) during collection")
        ran = 0
        try:
            claimed = self.claimed_items(session.items)
            item = next(claimed, None)
            while item is not None:
                # Claim the next file before the last test of this one: pytest
                # keeps session fixtures alive only when it knows a test follows.
                following = next(claimed, None)
                item.config.hook.pytest_runtest_protocol(item=item, nextitem=following)
                ran += 1
                if session.shouldfail:
                    (self.folder / STOP_FILE).touch()
                    raise session.Failed(session.shouldfail)
                if session.shouldstop:
                    (self.folder / STOP_FILE).touch()
                    raise session.Interrupted(session.shouldstop)
                item = following
        finally:
            # The parent compares these, so a file no process ran cannot go unnoticed.
            (self.folder / f"worker-{self.worker}.json").write_text(
                json.dumps({"collected": len(session.items), "ran": ran}), encoding="utf-8"
            )
        return True


def pytest_configure(config: pytest.Config) -> None:
    run = _SharedRun(Path(config.getoption("--share-files")), config.getoption("--share-worker"))
    config.pluginmanager.register(run, "shared_test_files_run")
