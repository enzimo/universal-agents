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


def package_requirement(lock_text: str, name: str, *, lock_name: str = UV_LOCK.name) -> str:
    """One package's entry in a lock file: its pinned version and every hash line."""

    pattern = rf"^{re.escape(name)}==[^\n]*(?:(?<=\\)\n[^\n]*)*"
    match = re.search(pattern, lock_text, re.MULTILINE)
    if match is None:
        raise ValueError(f"{lock_name} does not pin {name}")
    return match.group(0) + "\n"


def uv_requirement(lock_text: str) -> str:
    """uv's own entry in a lock file: the pinned version and every hash line."""

    return package_requirement(lock_text, "uv", lock_name=UV_LOCK.name)


def cache_parent_for_python(python: str) -> str | None:
    """Return a writable directory on the same filesystem as the target venv, without following symlinks.

    A venv's ``bin/python`` is normally a symlink to the system or tool-cache interpreter;
    dereferencing it would place the temporary cache outside the workspace (for example in
    ``/`` for ``/usr/bin/python3``). Using ``abspath`` keeps the cache beside the venv.
    """

    python_path = Path(os.path.abspath(python))
    if python_path.parent.name not in {"bin", "Scripts"}:
        return None
    candidate = python_path.parent.parent.parent
    if candidate.is_dir() and os.access(candidate, os.W_OK):
        return str(candidate)
    return None


def install(lock: Path, python: str, *, only: list[str] | None = None) -> None:
    # Keep uv's short-lived cache on the same filesystem as the target environment
    # so --link-mode hardlink avoids copying ~600 MiB of unpacked wheels across a
    # spinning build disk. Removing the cache afterward leaves the environment's
    # hardlinked files intact (nlink=1) and leaves zero symlinks in retained caches.
    temp_dir_parent = cache_parent_for_python(python)
    with tempfile.TemporaryDirectory(prefix=".ua-uv-", dir=temp_dir_parent) as name:
        folder = Path(name)
        requirement = folder / "uv.txt"
        requirement.write_text(uv_requirement(UV_LOCK.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--require-hashes", "--no-deps", "-r", str(requirement)],
            check=True,
        )
        # uv's cache contains symlinks, and the runner refuses to start its next
        # job when it finds a link in the caches it keeps. So uv's cache lives
        # only as long as this call.
        environment = {**os.environ, "UV_CACHE_DIR": str(folder / "cache")}
        target_lock = lock
        extra_args: list[str] = []
        if only:
            lock_text = lock.read_text(encoding="utf-8")
            subset = folder / "only.txt"
            subset.write_text(
                "".join(package_requirement(lock_text, pkg, lock_name=lock.name) for pkg in only),
                encoding="utf-8",
            )
            target_lock = subset
            extra_args.append("--no-deps")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--require-hashes",
                "--link-mode",
                "hardlink",
                "--no-progress",
                *extra_args,
                "-r",
                str(target_lock),
            ],
            check=True,
            env=environment,
        )
    LOG.info("Installed %s%s", lock.name, f" ({', '.join(only)})" if only else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lock", type=Path, help="Lock file with hashes")
    parser.add_argument("--python", default=sys.executable, help="Install into this interpreter's environment")
    parser.add_argument(
        "--only",
        nargs="+",
        help="Install only these standalone pinned packages from the lock file (--no-deps)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    install(args.lock, args.python, only=args.only)


if __name__ == "__main__":
    main()
