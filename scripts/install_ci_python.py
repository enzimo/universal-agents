"""Install a hash-locked Python environment in CI with uv instead of pip.

``pip`` took about three minutes per job for the development lock, because it
downloads and unpacks one package at a time. uv installs the same lock, with
the same required hashes, in parallel. ``pip`` first installs uv itself from the
version and hashes in ``requirements-dev.lock.txt``.

The runtime-install jobs in ``tests.yml`` keep using ``pip`` on purpose: they
check that an ordinary ``pip install`` of the runtime lock works.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LOG = logging.getLogger("ua.ci.python")
REPO_ROOT = Path(__file__).resolve().parents[1]
UV_LOCK = REPO_ROOT / "requirements-dev.lock.txt"


def uv_requirement(lock_text: str) -> str:
    """uv's own entry in a lock file: the pinned version and every hash line."""

    match = re.search(r"^uv==[^\n]*(?:(?<=\\)\n[^\n]*)*", lock_text, re.MULTILINE)
    if match is None:
        raise ValueError(f"{UV_LOCK.name} does not pin uv")
    return match.group(0) + "\n"


def install(lock: Path, python: str) -> None:
    with tempfile.TemporaryDirectory(prefix="ua-uv-") as name:
        folder = Path(name)
        requirement = folder / "uv.txt"
        requirement.write_text(uv_requirement(UV_LOCK.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--require-hashes", "--no-deps", "-r", str(requirement)],
            check=True,
        )
        # uv's cache contains links, and the runner refuses to start its next
        # job when it finds a link in the caches it keeps. So uv's cache lives
        # only as long as this call.
        environment = {**os.environ, "UV_CACHE_DIR": str(folder / "cache")}
        subprocess.run(
            [sys.executable, "-m", "uv", "pip", "install", "--python", python, "--require-hashes",
             "--link-mode", "copy", "--compile-bytecode", "--no-progress", "-r", str(lock)],
            check=True,
            env=environment,
        )
    LOG.info("Installed %s", lock.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lock", type=Path, help="Lock file with hashes")
    parser.add_argument("--python", default=sys.executable, help="Install into this interpreter's environment")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    install(args.lock, args.python)


if __name__ == "__main__":
    main()
