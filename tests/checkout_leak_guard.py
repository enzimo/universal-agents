"""Fail a test run that leaves new files at the top of the checkout.

Tests keep what they write under ``tmp_path``. One that relies on a default
location (an agent without an instance root, a database path of ``"."``, a
setting such as ``RTK_DB_PATH=":memory:"`` taken as a file name) writes into
the current folder instead, and such files were committed by accident before.
``tests/conftest.py`` lists the checkout's top-level entries when the session
starts and, when it ends, fails the run for every new entry git does not ignore.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def top_level_entries(root: Path) -> set[str]:
    return {entry.name for entry in os.scandir(root)}


def leaked_entries(root: Path, before: set[str]) -> list[str] | None:
    """New top-level entries git does not ignore, or None when git cannot tell."""

    new = top_level_entries(root) - before
    if not new:
        return []
    try:
        result = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            cwd=root,
            input="\n".join(sorted(new)) + "\n",
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # 0: some names are ignored, 1: none are; anything else is an error (not a git checkout).
    if result.returncode not in (0, 1):
        return None
    ignored = set(result.stdout.splitlines())
    return sorted(name for name in new if name not in ignored)
