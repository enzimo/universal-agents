"""Run one pytest selection in several processes and report it as one result.

``scripts/run_tests.sh`` calls this when ``UA_TEST_PROCESSES`` is above 1.
Every argument is passed on to pytest. ``tests/shared_test_files.py`` shares the
test files out. Each process writes its output to its own file; this script
prints a failed process's output in full and every process's closing lines, so
messages from different processes never mix.

It is a script of our own, not pytest-xdist, because the runs need only whole
files shared between processes on one machine, and this adds no dependency.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LOG = logging.getLogger("ua.tests.parallel")
REPO_ROOT = Path(__file__).resolve().parents[1]
CLOSING_LINES = 30
PROGRESS_SECONDS = 60


def start(worker: int, folder: Path, pytest_args: list[str]) -> subprocess.Popen[bytes]:
    command = [
        sys.executable, "-m", "pytest", "-p", "tests.shared_test_files",
        "--share-files", str(folder), "--share-worker", str(worker),
    ]
    junit = [arg for arg in pytest_args if arg.startswith("--junitxml=")]
    rest = [arg for arg in pytest_args if arg not in junit]
    for arg in junit:
        report = Path(arg.partition("=")[2])
        command.append(f"--junitxml={report.with_name(f'{report.stem}-{worker}{report.suffix}')}")
    with (folder / f"worker-{worker}.log").open("wb") as output:
        return subprocess.Popen(
            [*command, *rest], cwd=REPO_ROOT, stdout=output, stderr=subprocess.STDOUT,
        )


def wait(processes: list[subprocess.Popen[bytes]], folder: Path) -> None:
    started = last = time.monotonic()
    while any(process.poll() is None for process in processes):
        time.sleep(0.5)
        if time.monotonic() - last >= PROGRESS_SECONDS:
            last = time.monotonic()
            claimed = len(list(folder.glob("*.claimed")))
            LOG.info("%d s: %d test files started", last - started, claimed)


def missed_tests(folder: Path, processes: int) -> str | None:
    """Why the processes together did not run exactly the collected tests, or None."""

    rows = []
    for worker in range(processes):
        path = folder / f"worker-{worker}.json"
        if not path.is_file():
            return f"process {worker} ended before it reported what it ran"
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    collected = {row["collected"] for row in rows}
    if len(collected) != 1:
        return f"the processes collected different tests: {sorted(collected)}"
    ran = sum(row["ran"] for row in rows)
    if ran != rows[0]["collected"]:
        return f"{ran} of {rows[0]['collected']} collected tests ran"
    return None


def report(folder: Path, codes: list[int]) -> None:
    for worker, code in enumerate(codes):
        lines = (folder / f"worker-{worker}.log").read_text(encoding="utf-8", errors="replace").splitlines()
        shown = lines if code else lines[-CLOSING_LINES:]
        print(f"===== process {worker}: exit code {code} =====", *shown, sep="\n", flush=True)


def run(processes: int, pytest_args: list[str]) -> int:
    with tempfile.TemporaryDirectory(prefix="ua-shared-tests-") as name:
        folder = Path(name)
        started = time.monotonic()
        running = [start(worker, folder, pytest_args) for worker in range(processes)]
        try:
            wait(running, folder)
        finally:
            for process in running:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
            for process in running:
                process.wait()
        codes = [process.returncode for process in running]
        report(folder, codes)
        failed = [code for code in codes if code]
        problem = None if failed else missed_tests(folder, processes)
        LOG.info("%d processes finished in %d s, exit codes %s", processes, time.monotonic() - started, codes)
        if problem:
            LOG.error("Tests are missing from this run: %s", problem)
            return 1
        return failed[0] if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, required=True)
    args, pytest_args = parser.parse_known_args()
    if args.processes < 1:
        parser.error("--processes must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return run(args.processes, pytest_args)


if __name__ == "__main__":
    sys.exit(main())
