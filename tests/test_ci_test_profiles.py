"""Unit and contract tests for CI Test Profiles and SkillSpector smoke diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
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
            "partially_inspected_files": 0,
            "entirely_uninspected_files": 0,
            "analyzer_statuses": [],
            "ledger_exceptions": [],
            "scope_exclusions": [],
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
            "partially_inspected_files": 1,
            "entirely_uninspected_files": 0,
            "ledger_exceptions": [],
            "scope_exclusions": [],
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


@pytest.mark.parametrize(
    ("completeness_override", "expected_fragment"),
    [
        (None, "missing a valid analysis_completeness"),
        ("invalid", "missing a valid analysis_completeness"),
        ({"execution_successful": False}, "analysis_completeness.execution_successful"),
        ({"is_complete": False}, "analysis_completeness.is_complete"),
        ({"status": "partial"}, "analysis_completeness.status"),
        ({"coverage_percent": 95.0}, "analysis_completeness.coverage_percent"),
        ({"partially_inspected_files": 1}, "analysis_completeness.partially_inspected_files"),
        ({"entirely_uninspected_files": 1}, "analysis_completeness.entirely_uninspected_files"),
        ({"ledger_exceptions": ["exc-1"]}, "analysis_completeness.ledger_exceptions"),
        ({"scope_exclusions": ["skip-1"]}, "analysis_completeness.scope_exclusions"),
        (
            {
                "analyzer_statuses": [
                    {"analyzer_id": "static_yara", "status": "completed", "failed": 0, "unaccounted": 1}
                ]
            },
            "failed or incomplete analyzer",
        ),
    ],
)
def test_evaluate_fails_closed_on_missing_or_incomplete_analysis_completeness(
    completeness_override: Any,
    expected_fragment: str,
) -> None:
    report = _safe_report()
    if completeness_override is None:
        del report["analysis_completeness"]
    elif isinstance(completeness_override, dict):
        report["analysis_completeness"] = {**report["analysis_completeness"], **completeness_override}
    else:
        report["analysis_completeness"] = completeness_override

    result = evaluate_skillspector_output(json.dumps(report), "", 0, target="example-skill")
    assert result.passed is False
    assert expected_fragment in result.diagnostics


def test_evaluate_fails_on_non_zero_exit_even_with_valid_safe_json() -> None:
    result = evaluate_skillspector_output(
        json.dumps(_safe_report()),
        "scanner exited unexpectedly after writing json",
        1,
        target="example-skill",
    )
    assert result.passed is False
    assert result.returncode == 1
    assert "exit_code: 1" in result.diagnostics
    assert "exited with status 1" in result.diagnostics
    assert "scanner exited unexpectedly after writing json" in result.diagnostics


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
    assert [p.name for p in report_out.parent.iterdir()] == ["skillspector-report.json"]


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


def test_run_skillspector_smoke_removes_stale_report_on_failed_non_json_oserror_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_out = tmp_path / "reused-report.json"

    # 1. Invalid JSON removes stale prior SAFE report.
    report_out.write_text(json.dumps(_safe_report()), encoding="utf-8")
    broken_scanner = _write_fake_scanner(tmp_path, "import sys\nprint('not-json')\nsys.exit(2)")
    res_broken = run_skillspector_smoke(scanner=str(broken_scanner), target="skill", report_output=report_out)
    assert res_broken.passed is False
    assert not report_out.exists()

    # 2. Missing binary (OSError) removes stale prior SAFE report.
    report_out.write_text(json.dumps(_safe_report()), encoding="utf-8")
    res_missing = run_skillspector_smoke(
        scanner=str(tmp_path / "missing-bin"), target="skill", report_output=report_out
    )
    assert res_missing.passed is False
    assert not report_out.exists()

    # 3. TimeoutExpired removes stale prior SAFE report.
    report_out.write_text(json.dumps(_safe_report()), encoding="utf-8")
    slow_scanner = _write_fake_scanner(tmp_path, "import time\ntime.sleep(5)")
    res_timeout = run_skillspector_smoke(
        scanner=str(slow_scanner), target="skill", report_output=report_out, timeout_seconds=0.1
    )
    assert res_timeout.passed is False
    assert not report_out.exists()

    # 4. Write failure (e.g. os.replace ENOSPC) removes stale prior SAFE report and cleans temp files.
    report_out.write_text(json.dumps(_safe_report()), encoding="utf-8")
    safe_scanner = _write_fake_scanner(tmp_path, f"import json\nprint(json.dumps({_safe_report()!r}))")

    def _fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("scripts.verify_skillspector_smoke.os.replace", _fail_replace)
    res_write_fail = run_skillspector_smoke(
        scanner=str(safe_scanner), target="skill", report_output=report_out
    )
    assert res_write_fail.passed is False
    assert "No space left on device" in res_write_fail.diagnostics
    assert not report_out.exists()
    assert not list(tmp_path.glob("*.tmp"))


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
            builds_authorizer = any(
                "cargo build --locked" in str(step.get("run") or "")
                or "cargo test --locked --workspace" in str(step.get("run") or "")
                for step in steps
            )
            if not builds_authorizer:
                continue
            built_jobs.add(job_name)
            assert str(job.get("env", {}).get("UA_REQUIRE_CEDAR")) == "1", (
                f"{workflow_file}:{job_name} builds or tests Cedar and must set UA_REQUIRE_CEDAR='1'"
            )
        discovered[workflow_file] = built_jobs

    assert {"fast", "nats-live", "postgres-live"}.issubset(discovered["tests.yml"])
    assert "security-rust" in discovered["security-quality.yml"]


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
        ("Run ua-telemetry live PostgreSQL tests", "ua-telemetry-postgres", 15),
        ("Run live PostgreSQL validation", "postgres-storage-validation", 10),
        ("Run every PostgreSQL test", "postgres-pytest", 25),
    )
    for step_name, expected_id, expected_timeout in test_step_specs:
        step = _step_by_name(steps, step_name)
        assert step.get("id") == expected_id
        assert step.get("if") == expected_condition
        assert step.get("timeout-minutes") == expected_timeout
        assert "continue-on-error" not in step

    gate_step = steps[-1]
    assert gate_step.get("name") == "Verify all PostgreSQL test steps succeeded"
    assert gate_step.get("if") == expected_condition
    gate_env = gate_step.get("env") or {}
    env_values = set(gate_env.values())
    for _, step_id, _ in test_step_specs:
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


def _dockerfile_stage(filename: str, stage: str) -> str:
    text = (Path(__file__).resolve().parents[1] / filename).read_text(encoding="utf-8")
    matches = [part for part in re.split(r"(?m)^(?=FROM )", text) if part.partition("\n")[0].endswith(f" AS {stage}")]
    assert len(matches) == 1, f"{filename} must define the stage {stage} once"
    return matches[0]


def test_ci_builds_every_image_stage_both_dockerfiles_share() -> None:
    """tests.yml builds these stages from one Dockerfile, which covers both only while they are the same."""

    steps = _load_tests_workflow()["jobs"]["docs-image-build"]["steps"]
    script = "\n".join(str(step.get("run") or "") for step in steps)
    built = re.findall(r"--dockerfile (\S+) --target (\S+)", script)
    assert sorted(built) == [("Dockerfile.bundle", "rust-tools-builder"), ("Dockerfile.bundle", "user-docs-builder")]
    for stage in ("user-docs-builder", "rust-tools-builder", "external-rust-tools-builder"):
        assert _dockerfile_stage("Dockerfile", stage) == _dockerfile_stage("Dockerfile.bundle", stage), (
            f"The stage {stage} differs between the Dockerfiles"
        )


def test_dockerfiles_copy_rust_binaries_after_system_python_and_node_layers() -> None:
    """Keep compiled Rust binary copies below apt/pip/npm so Rust edits never bust those layers."""

    for filename in ("Dockerfile", "Dockerfile.bundle"):
        text = (Path(__file__).resolve().parents[1] / filename).read_text(encoding="utf-8")
        final_stage = re.split(r"(?m)^(?=FROM )", text)[-1]
        assert "sh.rustup.rs" not in final_stage
        pip_pos = final_stage.index("requirements.lock.txt")
        npm_pos = final_stage.index("npm ci --omit=dev")
        ext_copy = final_stage.index("COPY --from=external-rust-tools-builder")
        rust_copy = final_stage.index("COPY --from=rust-tools-builder")
        app_copy = final_stage.index("COPY . /app")
        assert pip_pos < npm_pos < ext_copy < rust_copy < app_copy, filename


def test_release_candidates_run_the_upgrade_tests_and_avoid_duplicate_rc_image_stage_builds() -> None:
    workflow = _load_tests_workflow()
    triggers = workflow[True]  # YAML reads the key "on" as a boolean.
    assert triggers["push"] == {"tags": ["v*.*.*-rc.*"]}
    assert triggers["workflow_dispatch"]["inputs"]["release_checks"]["default"] is False

    # publish-container.yml already builds Dockerfile.bundle on v*.*.*-rc.* tag pushes.
    publish_triggers = _load_workflow("publish-container.yml")[True]
    assert "v*.*.*" in publish_triggers["push"]["tags"]
    assert workflow["jobs"]["docs-image-build"]["if"] == "inputs.release_checks"

    wanted = "(github.event_name == 'push' || inputs.release_checks)"
    assert workflow["jobs"]["fast"]["strategy"]["matrix"]["profile"] == (
        """${{ fromJSON(needs.nightly.outputs.passed == 'true' && '["upgrade"]' || """
        + wanted + """ && '["fast", "upgrade"]' || '["fast"]') }}"""
    )


def test_release_candidates_leave_out_only_checks_that_passed_on_their_commit_at_night() -> None:
    not_covered_at_night = {"docs-image-build", "fast"}  # fast still runs the upgrade tests
    for filename in ("tests.yml", "security-quality.yml"):
        jobs = dict(_load_workflow(filename)["jobs"])
        lookup = jobs.pop("nightly")
        assert lookup["uses"] == "./.github/workflows/nightly-pass.yml"
        assert lookup["if"] == "github.event_name == 'push'"
        for name, job in jobs.items():
            if name == "docs-image-build":
                assert "needs" not in job
                continue
            assert job["needs"] == "nightly", name
            # Without !cancelled(), a skipped or failed lookup would skip the checks too.
            assert job["if"].startswith("${{ !cancelled() && "), name
            leaves_out = "needs.nightly.outputs.passed != 'true' && " in job["if"]
            assert leaves_out is (name not in not_covered_at_night), name

    # A called workflow cannot hold more access than its caller gives it: without this,
    # GitHub refuses to start the nightly checks at all.
    for job in _load_workflow("nightly-checks.yml")["jobs"].values():
        if "uses" in job:
            assert job["permissions"] == {"actions": "read", "contents": "read"}


@pytest.mark.parametrize(
    ("answer", "exit_code", "expected", "message"),
    [
        ("https://github.example/runs/1", 0, "passed=true", "::notice::"),
        ("", 0, "passed=false", ""),
        ("", 1, "passed=false", "::warning::"),
    ],
)
def test_nightly_pass_lookup_runs_everything_unless_it_finds_a_recent_pass_of_the_commit(
    tmp_path: Path, answer: str, exit_code: int, expected: str, message: str
) -> None:
    steps = _load_workflow("nightly-pass.yml")["jobs"]["lookup"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "lookup")
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/request\necho "{answer}"\nexit {exit_code}\n', encoding="utf-8")
    gh.chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "GITHUB_REPOSITORY": "example/repo",
            "GITHUB_SHA": "abc123",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.read_text(encoding="utf-8").strip() == expected
    assert result.stdout.startswith(message) and bool(result.stdout) is bool(message)
    request = (tmp_path / "request").read_text(encoding="utf-8")
    for part in ("nightly-checks.yml", "head_sha=abc123", "branch=main", "status=success", "now - 7 * 86400"):
        assert part in request


def test_nightly_checks_call_both_workflows_without_cancelling_each_other() -> None:
    nightly = _load_workflow("nightly-checks.yml")
    assert nightly[True]["schedule"] == [{"cron": "0 1 * * *", "timezone": "America/Chicago"}]
    called = {job["uses"].rsplit("/", 1)[1] for job in nightly["jobs"].values() if "uses" in job}
    assert called == {"tests.yml", "security-quality.yml"}
    groups = set()
    for name in called:
        workflow = _load_workflow(name)
        assert "workflow_call" in workflow[True]
        # In a called workflow github.workflow is the caller's name, the same for both.
        assert "github.workflow" not in workflow["concurrency"]["group"]
        groups.add(workflow["concurrency"]["group"])
    assert len(groups) == len(called)


@pytest.mark.parametrize(("passed_runs", "expected"), [("0", "run=true"), ("1", "run=false")])
def test_nightly_checks_skip_only_a_commit_that_already_passed(
    tmp_path: Path, passed_runs: str, expected: str
) -> None:
    job = _load_workflow("nightly-checks.yml")["jobs"]["needed"]
    script = next(step["run"] for step in job["steps"] if step.get("id") == "passed")
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/request\necho {passed_runs}\n', encoding="utf-8")
    gh.chmod(0o755)
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "GITHUB_REPOSITORY": "example/repo",
            "GITHUB_SHA": "abc123",
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    assert output.read_text(encoding="utf-8").strip() == expected
    request = (tmp_path / "request").read_text(encoding="utf-8")
    assert "head_sha=abc123" in request and "status=success" in request


def test_policy_and_port_type_checks_run_in_one_workflow() -> None:
    """Both workflows start together, so each of these checks belongs to the fast test job only."""

    fast = "\n".join(str(step.get("run") or "") for step in _load_tests_workflow()["jobs"]["fast"]["steps"])
    assert "validate-access" in fast
    assert "scripts/run_tests.sh" in fast  # Its fast profile starts with scripts/check_port_types.py.
    security_jobs = _load_workflow("security-quality.yml")["jobs"]
    security_script = "\n".join(
        str(step.get("run") or "")
        for job in security_jobs.values()
        for step in (job.get("steps") or [])
    )
    assert "validate-access" not in security_script
    assert "check_port_types" not in security_script


def test_security_quality_splits_python_checks_onto_light_lane_and_skips_python_setup_for_rust() -> None:
    jobs = _load_workflow("security-quality.yml")["jobs"]
    assert set(jobs) == {"nightly", "security-python", "security-rust"}
    assert "ua-light" in jobs["security-python"]["runs-on"]
    assert "ua-test" in jobs["security-rust"]["runs-on"]
    rust_steps = jobs["security-rust"]["steps"]
    rust_script = "\n".join(str(step.get("run") or "") for step in rust_steps)
    assert not any("setup-python" in str(step.get("uses") or "") for step in rust_steps)
    assert "install_ci_python.py" not in rust_script
    assert "cargo build --locked --workspace" not in rust_script
    assert jobs["security-rust"]["env"]["CARGO_PROFILE_DEV_DEBUG"] == "line-tables-only"
    py_script = "\n".join(str(step.get("run") or "") for step in jobs["security-python"]["steps"])
    assert "--only ruff complexipy vulture" in py_script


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


@pytest.mark.parametrize(("processes", "shared"), [(None, False), ("1", False), ("4", True)])
def test_run_tests_script_shares_whole_files_between_processes(
    tmp_path: Path, processes: str | None, shared: bool
) -> None:
    fake = tmp_path / "fake.py"
    fake.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": "/usr/bin:/bin", "PYTHON": "/usr/bin/true", "PYTEST": str(fake)}
    if processes is not None:
        env["UA_TEST_PROCESSES"] = processes
    run_tests = Path(__file__).resolve().parents[1] / "scripts" / "run_tests.sh"

    def arguments(profile: str) -> list[str]:
        result = subprocess.run(["bash", str(run_tests), profile], env=env, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    for profile in ("fast", "upgrade", "live-nats", "postgres"):
        argv = arguments(profile)
        assert ("-n" in argv) is shared
        if shared:
            assert argv[argv.index("-n") + 1] == processes
            assert argv[argv.index("--dist") + 1] == "loadfile"
    assert "-n" not in arguments("external")


def test_tests_workflow_live_nats_and_postgres_run_in_parallel_with_memory_tmp() -> None:
    workflow = _load_tests_workflow()
    nats_step = _step_by_name(workflow["jobs"]["nats-live"]["steps"], "Run live NATS profile")
    assert int(nats_step["env"]["UA_TEST_PROCESSES"]) > 1
    assert "./scripts/run_tests.sh live-nats" in str(nats_step["run"])

    pg_step = _step_by_name(workflow["jobs"]["postgres-live"]["steps"], "Run every PostgreSQL test")
    assert int(pg_step["env"]["UA_TEST_PROCESSES"]) > 1
    assert "./scripts/run_tests.sh postgres" in str(pg_step["run"])


def test_tests_workflow_fast_keeps_test_files_in_memory_and_uses_several_processes() -> None:
    step = _step_by_name(_load_tests_workflow()["jobs"]["fast"]["steps"], "Run hermetic test profile")
    command = str(step["run"])
    assert command.startswith(".github/runner/with_memory_tmp.sh 2g ./scripts/run_tests.sh")
    # Without this, pytest keeps every test's files until the run ends and fills the memory folder.
    assert "tmp_path_retention_policy=failed" in command
    assert int(step["env"]["UA_TEST_PROCESSES"]) > 1


def test_photon_sidecar_discovers_every_js_unit_test_in_tests_directory() -> None:
    step = _step_by_name(_load_tests_workflow()["jobs"]["photon-sidecar"]["steps"], "Test browser page lifecycle")
    command = str(step["run"])
    assert "tests/*.test.mjs" in command
    assert "tests/*.test.cjs" in command
    assert "node --test" in command


@pytest.mark.parametrize("processes", [1, 2])
def test_ci_shows_several_failures_and_prints_each_before_the_run_ends(tmp_path: Path, processes: int) -> None:
    script = "\n".join(
        str(step.get("run") or "") for job in _load_tests_workflow()["jobs"].values() for step in job.get("steps") or []
    )
    assert script.count("--maxfail=10") == 3
    assert not re.search(r"pytest.* -x|run_tests.* -x", script)

    # The last test kills pytest, as a job's time limit does, so no summary is printed.
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "test_sample.py").write_text(
        "import os, signal, time\n"
        "def test_one():\n    assert 'first problem' == ''\n"
        "def test_two():\n    assert 'second problem' == ''\n"
        "def test_stopped():\n"
        "    time.sleep(1)\n"
        "    os.kill(int(os.environ['SAMPLE_PYTEST_PID']), signal.SIGKILL)\n"
        "    time.sleep(1)\n",
        encoding="utf-8",
    )
    start = (
        "import os, sys, pytest\n"
        "os.environ['SAMPLE_PYTEST_PID'] = str(os.getpid())\n"
        "sys.exit(pytest.main(sys.argv[1:]))\n"
    )
    command = [sys.executable, "-c", start, "-p", "tests.conftest", "--rootdir", str(tmp_path), "-q", "--tb=short",
               "-p", "no:cacheprovider", str(tmp_path / "test_sample.py")]
    if processes > 1:
        pytest.importorskip("xdist")
        command += ["-n", str(processes), "--dist", "loadfile"]
    search_path = os.pathsep.join(filter(None, [str(root), str(root / "tests"), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(command, cwd=root, env={**os.environ, "PYTHONPATH": search_path, "GITHUB_ACTIONS": "true"},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == -signal.SIGKILL, result.stdout + result.stderr
    for problem in ("first problem", "second problem"):
        assert problem in result.stdout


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


def test_postgres_marker_guard_scopes_nested_helpers_classes_module_reads_and_usefixtures(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "test_scoped_pg_guard.py"
    sample.write_text(
        "\n".join(
            [
                "import os",
                "import pytest",
                "MODULE_DSN = os.environ.get('UA_TEST_POSTGRES_DSN')",
                "",
                "@pytest.fixture(name='renamed_pg')",
                "def _internal_pg_fixture():",
                "    return os.environ.get('POSTGRES_TEST_DSN')",
                "",
                "def test_nested_run_reads_dsn():",
                "    async def _run():",
                "        return os.environ.get('TEST_POSTGRES_DSN')",
                "    return _run",
                "",
                "def test_unrelated_nested_run_is_not_polluted():",
                "    async def _run():",
                "        return 'sqlite-only'",
                "    return _run",
                "",
                "def test_reads_module_level_dsn():",
                "    assert MODULE_DSN",
                "",
                "@pytest.mark.usefixtures('renamed_pg')",
                "def test_via_usefixtures_and_renamed_fixture():",
                "    assert True",
                "",
                "class TestPgClass:",
                "    def _self_dsn(self):",
                "        return os.environ.get('LIVE_TEST_POSTGRES_DSN')",
                "",
                "    def test_calls_self_helper(self):",
                "        return self._self_dsn()",
                "",
                "    def test_clean_method(self):",
                "        return 'ok'",
                "",
                "@pytest.mark.usefixtures('renamed_pg')",
                "class TestClassUsefixtures:",
                "    def test_inherits_class_usefixtures(self):",
                "        return True",
                "",
                "if True:",
                "    def _conditional_helper():",
                "        return os.environ.get('LIVE_TEST_POSTGRES_DSN')",
                "",
                "def test_calls_conditional_helper():",
                "    return _conditional_helper()",
                "",
                "class _BasePgClass:",
                "    @pytest.fixture",
                "    def base_pg_fix(self):",
                "        return os.environ.get('LIVE_TEST_POSTGRES_DSN')",
                "",
                "    def _base_helper(self):",
                "        return os.environ.get('LIVE_TEST_POSTGRES_DSN')",
                "",
                "class TestSubPgClass(_BasePgClass):",
                "    def test_uses_base_fixture(self, base_pg_fix):",
                "        return base_pg_fix",
                "",
                "    def test_calls_base_helper(self):",
                "        return self._base_helper()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    readers = functions_reading_live_postgres_dsn(sample.read_text(encoding="utf-8"))
    assert readers == frozenset(
        {
            "test_nested_run_reads_dsn",
            "test_reads_module_level_dsn",
            "test_via_usefixtures_and_renamed_fixture",
            "TestPgClass::test_calls_self_helper",
            "TestClassUsefixtures::test_inherits_class_usefixtures",
            "test_calls_conditional_helper",
            "TestSubPgClass::test_uses_base_fixture",
            "TestSubPgClass::test_calls_base_helper",
        }
    )

    def _cls_item(cls_name: str | None, func_name: str, marks: set[str]) -> SimpleNamespace:
        nodeid = f"{sample.name}::{cls_name}::{func_name}" if cls_name else f"{sample.name}::{func_name}"
        cls_obj = type(cls_name, (), {}) if cls_name else None
        return SimpleNamespace(
            nodeid=nodeid,
            path=sample,
            cls=cls_obj,
            originalname=func_name,
            name=func_name,
            callspec=None,
            get_closest_marker=lambda mark: mark if mark in marks else None,
        )

    items = [
        _cls_item(None, "test_nested_run_reads_dsn", set()),
        _cls_item(None, "test_unrelated_nested_run_is_not_polluted", set()),
        _cls_item(None, "test_reads_module_level_dsn", set()),
        _cls_item(None, "test_via_usefixtures_and_renamed_fixture", {"live", "postgres"}),
        _cls_item("TestPgClass", "test_calls_self_helper", set()),
        _cls_item("TestPgClass", "test_clean_method", set()),
        _cls_item("TestClassUsefixtures", "test_inherits_class_usefixtures", set()),
        _cls_item(None, "test_calls_conditional_helper", set()),
        _cls_item("TestSubPgClass", "test_uses_base_fixture", set()),
        _cls_item("TestSubPgClass", "test_calls_base_helper", set()),
    ]
    assert unmarked_postgres_cases(items) == [
        f"{sample.name}::test_nested_run_reads_dsn",
        f"{sample.name}::test_reads_module_level_dsn",
        f"{sample.name}::TestPgClass::test_calls_self_helper",
        f"{sample.name}::TestClassUsefixtures::test_inherits_class_usefixtures",
        f"{sample.name}::test_calls_conditional_helper",
        f"{sample.name}::TestSubPgClass::test_uses_base_fixture",
        f"{sample.name}::TestSubPgClass::test_calls_base_helper",
    ]
