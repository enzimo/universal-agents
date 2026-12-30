"""The parallel test run runs every test exactly once and never hides a failure."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.run_tests_in_parallel import missed_tests

REPO_ROOT = Path(__file__).resolve().parents[1]


def _suite(folder: Path, files: dict[str, str]) -> Path:
    suite = folder / "suite"
    suite.mkdir()
    (suite / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    for name, body in files.items():
        (suite / name).write_text(body, encoding="utf-8")
    return suite


def _run(suite: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "scripts/run_tests_in_parallel.py", "--processes", "3", "-p", "no:cacheprovider",
         "-q", *args, str(suite)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, check=False,
    )


def _recording_test(log: Path, name: str) -> str:
    # O_APPEND keeps short lines from several processes whole.
    return (
        "import os, pytest, time\n"
        "@pytest.mark.parametrize('n', range(3))\n"
        "def test_it(n):\n"
        f"    with open({str(log)!r}, 'a') as stream:\n"
        f"        stream.write(f'{name} {{n}} {{os.getpid()}}\\n')\n"
        "    time.sleep(0.05)\n"
    )


def test_every_test_runs_once_and_each_file_stays_in_one_process(tmp_path: Path) -> None:
    log = tmp_path / "ran.txt"
    names = [f"test_sample_{number}" for number in range(8)]
    suite = _suite(tmp_path, {f"{name}.py": _recording_test(log, name) for name in names})

    result = _run(suite, f"--junitxml={tmp_path / 'report.xml'}")

    assert result.returncode == 0, result.stdout + result.stderr
    rows = [line.split() for line in log.read_text(encoding="utf-8").splitlines()]
    assert sorted((name, n) for name, n, _pid in rows) == [(name, str(n)) for name in names for n in range(3)]
    for name in names:
        assert len({pid for row_name, _n, pid in rows if row_name == name}) == 1
    assert len({pid for _name, _n, pid in rows}) > 1
    assert sorted(path.name for path in tmp_path.glob("report-*.xml")) == [f"report-{n}.xml" for n in range(3)]


def test_a_failure_in_one_process_fails_the_run_and_shows_its_output(tmp_path: Path) -> None:
    files = {f"test_good_{number}.py": "def test_ok():\n    pass\n" for number in range(4)}
    files["test_bad.py"] = "def test_broken():\n    assert 'left' == 'right'\n"
    result = _run(_suite(tmp_path, files))
    assert result.returncode == 1
    assert "test_broken" in result.stdout
    assert "'left' == 'right'" in result.stdout


def test_a_collection_error_fails_the_run(tmp_path: Path) -> None:
    files = {"test_good.py": "def test_ok():\n    pass\n", "test_bad.py": "import no_such_module_anywhere\n"}
    assert _run(_suite(tmp_path, files)).returncode != 0


def test_missing_tests_are_reported(tmp_path: Path) -> None:
    def write(worker: int, collected: int, ran: int) -> None:
        (tmp_path / f"worker-{worker}.json").write_text(json.dumps({"collected": collected, "ran": ran}))

    write(0, 10, 6)
    assert "before it reported" in str(missed_tests(tmp_path, 2))
    write(1, 10, 3)
    assert "9 of 10" in str(missed_tests(tmp_path, 2))
    write(1, 11, 4)
    assert "different tests" in str(missed_tests(tmp_path, 2))
    write(1, 10, 4)
    assert missed_tests(tmp_path, 2) is None
