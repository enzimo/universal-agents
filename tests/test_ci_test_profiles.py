"""Unit and contract tests for CI Test Profiles and SkillSpector smoke diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import sys
from typing import Any

import pytest

from scripts.verify_skillspector_smoke import (
    evaluate_skillspector_output,
    format_issue,
    format_location,
    main as skillspector_smoke_main,
    run_skillspector_smoke,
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
