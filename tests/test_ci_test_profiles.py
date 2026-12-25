"""Unit and contract tests for CI Test Profiles and SkillSpector smoke diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from scripts.verify_skillspector_smoke import (
    evaluate_skillspector_output,
    format_issue,
    format_location,
    main as skillspector_smoke_main,
    run_skillspector_smoke,
)
from tests.postgres_marker_guard import (
    functions_reading_live_postgres_dsn,
    unmarked_postgres_cases,
)


def _safe_report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "skill": {"name": "convert-documents-to-markdown"},
        "risk_assessment": {
            "score": 0,
            "severity": "LOW",
            "recommendation": "SAFE",
            "max_issue_severity": "NONE",
        },
        "issues": [],
        "suppressed_count": 0,
        "suppressed": [],
        "execution_successful": True,
        "analysis_completeness": {
            "status": "complete",
            "is_complete": True,
            "execution_successful": True,
            "coverage_percent": 100.0,
            "scanned_components": 1,
            "total_components": 1,
            "analyzer_statuses": [],
            "ledger_exceptions": [],
            "limitations": [],
        },
    }
    report.update(overrides)
    return report


def _write_fake_scanner(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_skillspector.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_format_location_handles_single_range_missing_and_non_dict() -> None:
    assert format_location({"file": "SKILL.md", "start_line": 12, "end_line": None}) == "SKILL.md:12"
    assert format_location({"file": "SKILL.md", "start_line": 12, "end_line": 12}) == "SKILL.md:12"
    assert format_location({"file": "SKILL.md", "start_line": 12, "end_line": 18}) == "SKILL.md:12-18"
    assert format_location({"file": "SKILL.md"}) == "SKILL.md"
    assert format_location(None) == "<unknown>"
    assert format_location("references/guide.md:9") == "references/guide.md:9"


def test_evaluate_passes_on_safe_complete_report() -> None:
    result = evaluate_skillspector_output(
        json.dumps(_safe_report()),
        "",
        0,
        target="custom_agents/skill_templates/convert-documents-to-markdown",
    )
    assert result.passed is True
    assert result.returncode == 0
    assert result.diagnostics == ""
    assert "PASSED" in result.summary
    assert "recommendation=SAFE" in result.summary


def test_evaluate_prints_full_findings_and_stderr_on_non_safe_recommendation() -> None:
    issues = [
        {
            "id": "EA2",
            "severity": "MEDIUM",
            "location": {"file": "references/access-and-approvals.md", "start_line": 58, "end_line": None},
            "pattern": "Autonomous Decision Making",
            "finding": "without asking",
            "explanation": "Skill enables autonomous high-impact decisions.",
        },
        {
            "id": "EA1",
            "severity": "MEDIUM",
            "location": {"file": "references/access-and-approvals.md", "start_line": 171, "end_line": None},
            "pattern": "Unrestricted Tool Access",
            "finding": "use every tool",
            "explanation": "Skill grants broad tool usage.",
        },
    ]
    report = _safe_report(
        risk_assessment={
            "score": 21,
            "severity": "MEDIUM",
            "recommendation": "CAUTION",
            "max_issue_severity": "MEDIUM",
        },
        issues=issues,
        suppressed_count=1,
        suppressed=[{"id": "EA9", "reason": "meta_filter"}],
    )
    result = evaluate_skillspector_output(
        json.dumps(report),
        "scanner warning on stderr",
        0,
        target="custom_agents/skill_templates/runtime-operations-workflows",
    )
    assert result.passed is False
    for expected in (
        "CAUTION",
        '"score": 21',
        "findings (2):",
        "id=EA2 severity=MEDIUM location=references/access-and-approvals.md:58",
        "pattern: Autonomous Decision Making",
        "finding: without asking",
        "explanation: Skill enables autonomous high-impact decisions.",
        "id=EA1 severity=MEDIUM location=references/access-and-approvals.md:171",
        "pattern: Unrestricted Tool Access",
        "finding: use every tool",
        "explanation: Skill grants broad tool usage.",
        "suppressed_count: 1",
        "EA9",
        "scanner warning on stderr",
    ):
        assert expected in result.diagnostics


def test_evaluate_fails_when_execution_successful_is_not_true() -> None:
    report = _safe_report(
        execution_successful=False,
        analysis_completeness={
            "status": "incomplete",
            "is_complete": False,
            "execution_successful": False,
            "coverage_percent": 50.0,
            "scanned_components": 1,
            "total_components": 2,
            "analyzer_statuses": [
                {"analyzer_id": "static_yara", "status": "failed", "failed": 1, "unaccounted": 0}
            ],
        },
    )
    result = evaluate_skillspector_output(json.dumps(report), "", 0, target="example-skill")
    assert result.passed is False
    assert "execution_successful=true" in result.diagnostics
    assert '"is_complete": false' in result.diagnostics
    assert "static_yara" in result.diagnostics


def test_evaluate_fails_on_non_zero_exit_and_invalid_json_with_raw_output() -> None:
    non_zero = evaluate_skillspector_output(
        "partial non-json stdout",
        "fatal scanner crash",
        2,
        target="example-skill",
    )
    assert non_zero.passed is False
    assert "exit_code: 2" in non_zero.diagnostics
    assert "fatal scanner crash" in non_zero.diagnostics
    assert "partial non-json stdout" in non_zero.diagnostics

    bad_json = evaluate_skillspector_output(
        "{not valid json",
        "json error stderr",
        0,
        target="example-skill",
    )
    assert bad_json.passed is False
    assert "not valid JSON" in bad_json.diagnostics
    assert "{not valid json" in bad_json.diagnostics
    assert "json error stderr" in bad_json.diagnostics

    non_dict = evaluate_skillspector_output("[]", "", 0, target="example-skill")
    assert non_dict.passed is False
    assert "must be an object" in non_dict.diagnostics

    missing_assessment = evaluate_skillspector_output(
        json.dumps({"execution_successful": True, "issues": []}),
        "",
        0,
        target="example-skill",
    )
    assert missing_assessment.passed is False
    assert "missing a valid risk_assessment" in missing_assessment.diagnostics


def test_run_skillspector_smoke_unsets_ld_library_path_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_payload = _safe_report()
    scanner = _write_fake_scanner(
        tmp_path,
        "\n".join(
            [
                "import json, os, sys",
                "assert 'LD_LIBRARY_PATH' not in os.environ, os.environ.get('LD_LIBRARY_PATH')",
                "assert sys.argv[1] == 'scan'",
                "assert '--no-llm' in sys.argv and '--format' in sys.argv and 'json' in sys.argv",
                f"print(json.dumps({report_payload!r}))",
            ]
        ),
    )
    monkeypatch.setenv("LD_LIBRARY_PATH", "/should/not/reach/scanner")
    report_out = tmp_path / "nested" / "skillspector-report.json"

    exit_code = skillspector_smoke_main(
        [
            "--scanner",
            str(scanner),
            "--target",
            "custom_agents/skill_templates/convert-documents-to-markdown",
            "--report-output",
            str(report_out),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "PASSED" in captured.out
    assert captured.err == ""
    assert report_out.is_file()
    saved = json.loads(report_out.read_text(encoding="utf-8"))
    assert saved["risk_assessment"]["recommendation"] == "SAFE"


def test_run_skillspector_smoke_writes_report_on_non_safe_and_skips_corrupt_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    unsafe_payload = _safe_report(
        risk_assessment={"score": 30, "severity": "HIGH", "recommendation": "UNSAFE"},
        issues=[
            {
                "id": "PI1",
                "severity": "HIGH",
                "location": {"file": "SKILL.md", "start_line": 4},
                "pattern": "Prompt Injection",
                "finding": "ignore prior rules",
                "explanation": "Attempts to override system instructions.",
            }
        ],
    )
    unsafe_scanner = _write_fake_scanner(
        tmp_path,
        f"import json, sys\nprint(json.dumps({unsafe_payload!r}))\nprint('warn line', file=sys.stderr)",
    )
    unsafe_out = tmp_path / "unsafe.json"
    code = skillspector_smoke_main(
        ["--scanner", str(unsafe_scanner), "--target", "bad-skill", "--report-output", str(unsafe_out)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "id=PI1 severity=HIGH location=SKILL.md:4" in captured.err
    assert "warn line" in captured.err
    assert unsafe_out.is_file()

    broken_scanner = _write_fake_scanner(
        tmp_path,
        "import sys\nprint('not-json')\nprint('boom', file=sys.stderr)\nsys.exit(3)",
    )
    broken_out = tmp_path / "broken.json"
    result = run_skillspector_smoke(scanner=str(broken_scanner), target="broken-skill", report_output=broken_out)
    assert result.passed is False
    assert not broken_out.exists()
    assert "did not write" in result.diagnostics
    assert "not-json" in result.diagnostics
    assert "boom" in result.diagnostics


def test_run_skillspector_smoke_handles_missing_binary_and_timeout(tmp_path: Path) -> None:
    missing = run_skillspector_smoke(scanner=str(tmp_path / "does-not-exist"), target="skill")
    assert missing.passed is False
    assert "Could not execute scanner" in missing.diagnostics

    slow_scanner = _write_fake_scanner(
        tmp_path,
        "import time\ntime.sleep(5)",
    )
    timed_out = run_skillspector_smoke(scanner=str(slow_scanner), target="skill", timeout_seconds=0.1)
    assert timed_out.passed is False
    assert "timed out" in timed_out.diagnostics
    assert format_issue(1, "raw-entry") == "  [1] 'raw-entry'"


def test_run_skillspector_smoke_handles_non_utf8_output_without_traceback(tmp_path: Path) -> None:
    binary_scanner = _write_fake_scanner(
        tmp_path,
        "import sys\nsys.stdout.buffer.write(b'bad\\xffout\\n')\nsys.stderr.buffer.write(b'crash\\xfferr\\n')\nsys.exit(3)",
    )
    result = run_skillspector_smoke(scanner=str(binary_scanner), target="example-skill")
    assert result.passed is False
    assert result.returncode == 3
    assert "exit_code: 3" in result.diagnostics
    assert "crash\ufffderr" in result.diagnostics
    assert "bad\ufffdout" in result.diagnostics


def test_run_skillspector_smoke_preserves_diagnostics_when_report_write_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_dir = tmp_path / "existing-dir"
    report_dir.mkdir()

    caution_payload = _safe_report(
        risk_assessment={"score": 21, "severity": "MEDIUM", "recommendation": "CAUTION"},
        issues=[
            {
                "id": "EA2",
                "severity": "MEDIUM",
                "location": {"file": "SKILL.md", "start_line": 10},
                "pattern": "Autonomous Decision Making",
                "finding": "without asking",
                "explanation": "Needs confirmation.",
            }
        ],
    )
    caution_scanner = _write_fake_scanner(
        tmp_path,
        f"import json\nprint(json.dumps({caution_payload!r}))",
    )
    fail_code = skillspector_smoke_main(
        ["--scanner", str(caution_scanner), "--target", "bad-skill", "--report-output", str(report_dir)]
    )
    captured = capsys.readouterr()
    assert fail_code == 1
    assert "id=EA2 severity=MEDIUM location=SKILL.md:10" in captured.err
    assert "report_output_error:" in captured.err

    safe_scanner = _write_fake_scanner(
        tmp_path,
        f"import json\nprint(json.dumps({_safe_report()!r}))",
    )
    safe_fail_code = skillspector_smoke_main(
        ["--scanner", str(safe_scanner), "--target", "good-skill", "--report-output", str(report_dir)]
    )
    captured_safe = capsys.readouterr()
    assert safe_fail_code == 1
    assert captured_safe.out == ""
    assert "FAILED" in captured_safe.err
    assert "report_output_error:" in captured_safe.err
    assert "scan_result:" in captured_safe.err


def test_evaluate_safe_prints_findings_and_rejects_malformed_issues(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    safe_with_finding = _safe_report(
        risk_assessment={"score": 7, "severity": "LOW", "recommendation": "SAFE"},
        issues=[
            {
                "id": "EA2",
                "severity": "LOW",
                "location": {"file": "SKILL.md", "start_line": 3},
                "pattern": "Minor note",
                "finding": "example phrase",
                "explanation": "Informational finding.",
            }
        ],
        suppressed_count=1,
        suppressed=[{"id": "EA9", "reason": "meta_filter"}],
    )
    scanner = _write_fake_scanner(
        tmp_path,
        f"import json\nprint(json.dumps({safe_with_finding!r}))",
    )
    code = skillspector_smoke_main(["--scanner", str(scanner), "--target", "safe-skill"])
    captured = capsys.readouterr()
    assert code == 0
    assert "recommendation=SAFE" in captured.out
    assert "id=EA2 severity=LOW location=SKILL.md:3" in captured.out
    assert "suppressed_count: 1" in captured.out
    assert "EA9" in captured.out

    missing_issues = _safe_report()
    del missing_issues["issues"]
    res_missing = evaluate_skillspector_output(json.dumps(missing_issues), "", 0, target="s")
    assert res_missing.passed is False
    assert "missing or non-list issues" in res_missing.diagnostics

    non_list_issues = _safe_report(issues="not-a-list")
    res_non_list = evaluate_skillspector_output(json.dumps(non_list_issues), "", 0, target="s")
    assert res_non_list.passed is False
    assert "missing or non-list issues" in res_non_list.diagnostics


def _load_workflow(filename: str) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    workflow_path = repo_root / ".github" / "workflows" / filename
    parsed = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def _load_tests_workflow() -> dict[str, Any]:
    return _load_workflow("tests.yml")


def _step_by_name(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [step for step in steps if step.get("name") == name]
    assert len(matches) == 1, f"Expected exactly one step named {name!r}, found {len(matches)}"
    return matches[0]


def test_ci_workflows_enforce_cedar_on_every_job_building_authorizer() -> None:
    discovered: dict[str, set[str]] = {}
    for workflow_file in ("tests.yml", "security-quality.yml"):
        workflow = _load_workflow(workflow_file)
        built_jobs: set[str] = set()
        for job_name, job in workflow["jobs"].items():
            steps = job.get("steps") or []
            builds_workspace = any(
                "cargo build --locked --workspace" in str(step.get("run") or "")
                for step in steps
            )
            if not builds_workspace:
                continue
            built_jobs.add(job_name)
            assert str(job.get("env", {}).get("UA_REQUIRE_CEDAR")) == "1", (
                f"{workflow_file}:{job_name} builds the Rust workspace and must set UA_REQUIRE_CEDAR='1'"
            )
        discovered[workflow_file] = built_jobs

    assert {"fast", "nats-live", "postgres-live"}.issubset(discovered["tests.yml"])
    assert "security-quality" in discovered["security-quality.yml"]


def test_tests_workflow_fast_uses_skillspector_smoke_verifier_without_ld_library_path() -> None:
    workflow = _load_tests_workflow()
    fast_steps = workflow["jobs"]["fast"]["steps"]
    step = _step_by_name(fast_steps, "Install and smoke-test isolated SkillSpector")
    run_script = str(step.get("run") or "")
    assert "env -u LD_LIBRARY_PATH .ci-skillspector/bin/skillspector --version" in run_script
    assert "env -u LD_LIBRARY_PATH python scripts/verify_skillspector_smoke.py" in run_script
    assert "--scanner .ci-skillspector/bin/skillspector" in run_script
    assert "--target custom_agents/skill_templates/convert-documents-to-markdown" in run_script


def test_tests_workflow_postgres_live_runs_test_steps_independently_with_final_gate() -> None:
    workflow = _load_tests_workflow()
    steps = workflow["jobs"]["postgres-live"]["steps"]

    wait_step = _step_by_name(steps, "Wait for PostgreSQL")
    assert wait_step.get("id") == "wait-postgres"

    expected_condition = "!cancelled() && steps.wait-postgres.outcome == 'success'"
    test_step_specs = (
        ("Run ua-telemetry live PostgreSQL tests", "ua-telemetry-postgres"),
        ("Run live PostgreSQL validation", "postgres-storage-validation"),
        ("Run every PostgreSQL test", "postgres-pytest"),
    )
    for step_name, expected_id in test_step_specs:
        step = _step_by_name(steps, step_name)
        assert step.get("id") == expected_id
        assert step.get("if") == expected_condition
        assert "continue-on-error" not in step

    gate_step = steps[-1]
    assert gate_step.get("name") == "Verify all PostgreSQL test steps succeeded"
    assert gate_step.get("if") == expected_condition
    gate_env = gate_step.get("env") or {}
    env_values = set(gate_env.values())
    for _, step_id in test_step_specs:
        assert f"${{{{ steps.{step_id}.outcome }}}}" in env_values

    gate_run = str(gate_step.get("run") or "")
    for outcomes, expected_rc in (
        (("success", "success", "success"), 0),
        (("failure", "success", "success"), 1),
        (("success", "failure", "success"), 1),
        (("success", "success", "failure"), 1),
        (("success", "skipped", "success"), 1),
    ):
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", gate_run],
            env={
                "PATH": "/usr/bin:/bin",
                "OUTCOME_UA_TELEMETRY": outcomes[0],
                "OUTCOME_STORAGE_VALIDATION": outcomes[1],
                "OUTCOME_PYTEST_POSTGRES": outcomes[2],
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected_rc, (outcomes, proc.stdout, proc.stderr)
        for value in outcomes:
            assert value in proc.stdout


def test_run_tests_script_hermetic_profiles_exclude_postgres_and_nats(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    run_tests = repo_root / "scripts" / "run_tests.sh"
    fake_pytest = tmp_path / "fake_pytest.py"
    fake_pytest.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_pytest.chmod(fake_pytest.stat().st_mode | stat.S_IXUSR)

    fake_python = tmp_path / "fake_python.py"
    fake_python.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)

    expected_expr = "not live and not external and not postgres and not nats"
    for profile in ("fast", "upgrade"):
        proc = subprocess.run(
            ["bash", str(run_tests), profile, "--collect-only", "-q"],
            env={
                "PATH": "/usr/bin:/bin",
                "PYTHON": str(fake_python),
                "PYTEST": str(fake_pytest),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        argv = json.loads(proc.stdout.strip())
        assert "-m" in argv
        expr = argv[argv.index("-m") + 1]
        assert expr == expected_expr
        if profile == "upgrade":
            assert "--upgrade-from" in argv


def test_postgres_marker_guard_catches_direct_helper_fixture_and_const_readers(tmp_path: Path) -> None:
    sample = tmp_path / "test_sample_pg_guard.py"
    sample.write_text(
        "\n".join(
            [
                "import os",
                "import pytest",
                "PG_ENV = 'LIVE_TEST_POSTGRES_DSN'",
                "",
                "def _helper_reads_env():",
                "    return os.environ.get(PG_ENV)",
                "",
                "@pytest.fixture",
                "def pg_fixture():",
                "    return os.getenv('LIVE_TEST_POSTGRES_DSN')",
                "",
                "def test_offending_reads_env():",
                "    dsn = os.environ.get('LIVE_TEST_POSTGRES_DSN')",
                "    assert dsn",
                "",
                "def test_offending_subscripts_env():",
                "    return os.environ['LIVE_TEST_POSTGRES_DSN']",
                "",
                "def test_offending_via_helper():",
                "    return _helper_reads_env()",
                "",
                "def test_offending_via_fixture(pg_fixture):",
                "    return pg_fixture",
                "",
                "def _plain_helper_taking_same_param_name(pg_fixture):",
                "    return pg_fixture",
                "",
                "def test_exempt_local_var_matching_fixture_name():",
                "    pg_fixture = 'sqlite-local'",
                "    assert _plain_helper_taking_same_param_name(pg_fixture)",
                "",
                "def test_exempt_monkeypatch_only(monkeypatch):",
                "    monkeypatch.setenv('LIVE_TEST_POSTGRES_DSN', 'postgresql://example')",
                "    monkeypatch.delenv('LIVE_TEST_POSTGRES_DSN', raising=False)",
                "",
                "def test_marked_reads_env():",
                "    return os.getenv('LIVE_TEST_POSTGRES_DSN')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    readers = functions_reading_live_postgres_dsn(sample.read_text(encoding="utf-8"))
    assert readers == frozenset(
        {
            "test_offending_reads_env",
            "test_offending_subscripts_env",
            "test_offending_via_helper",
            "test_offending_via_fixture",
            "test_marked_reads_env",
        }
    )

    def _fake_item(
        name: str,
        marks: set[str],
        *,
        params: dict[str, Any] | None = None,
    ) -> SimpleNamespace:
        suffix = f"[{params['backend']}]" if params and "backend" in params else ""
        return SimpleNamespace(
            nodeid=f"{sample.name}::{name}{suffix}",
            path=sample,
            originalname=name,
            name=f"{name}{suffix}",
            callspec=SimpleNamespace(params=params) if params is not None else None,
            get_closest_marker=lambda mark: mark if mark in marks else None,
        )

    items = [
        _fake_item("test_offending_reads_env", set()),
        _fake_item("test_offending_subscripts_env", {"postgres"}),
        _fake_item("test_offending_via_helper", set()),
        _fake_item("test_offending_via_fixture", {"live"}),
        _fake_item("test_exempt_local_var_matching_fixture_name", set()),
        _fake_item("test_exempt_monkeypatch_only", set()),
        _fake_item("test_marked_reads_env", {"live", "postgres"}),
        _fake_item("test_marked_reads_env", set(), params={"backend": "sqlite"}),
    ]
    missing = unmarked_postgres_cases(items)
    assert missing == [
        f"{sample.name}::test_offending_reads_env",
        f"{sample.name}::test_offending_subscripts_env",
        f"{sample.name}::test_offending_via_helper",
        f"{sample.name}::test_offending_via_fixture",
    ]

    from tests.conftest import pytest_collection_modifyitems

    with pytest.raises(pytest.UsageError) as exc_info:
        pytest_collection_modifyitems(SimpleNamespace(), items)  # type: ignore[arg-type]
    message = str(exc_info.value)
    assert "@pytest.mark.live" in message
    assert "@pytest.mark.postgres" in message
    assert "test_offending_via_helper" in message
