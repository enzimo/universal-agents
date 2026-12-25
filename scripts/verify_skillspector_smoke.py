#!/usr/bin/env python3
"""Verify a SkillSpector static scan smoke check and print full diagnostics on failure.

Runs ``<scanner> scan <target> --no-llm --format json`` with ``LD_LIBRARY_PATH``
removed from the child process environment, optionally writes the parsed JSON
report atomically to disk (removing any stale prior report on failed/non-JSON
runs), and exits 0 only when the scanner exits 0, reports
``execution_successful: true``, reports a complete ``analysis_completeness``
record, and yields ``risk_assessment.recommendation == "SAFE"``.

Findings are never suppressed or downgraded: on any failure, the full
``risk_assessment``, every finding (id, severity, location, pattern, finding,
explanation), completeness/suppression metadata, and stderr/raw output are
printed so CI logs immediately show the root cause.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

DEFAULT_SCANNER = "skillspector"
DEFAULT_TARGET = "custom_agents/skill_templates/convert-documents-to-markdown"
DEFAULT_TIMEOUT_SECONDS = 120
_ALLOWED_ANALYZER_STATUSES = frozenset({"completed", "not_applicable", "disabled"})


@dataclass(frozen=True)
class SmokeCheckResult:
    """Outcome of running and evaluating a SkillSpector static smoke scan."""

    passed: bool
    summary: str
    diagnostics: str
    returncode: int | None
    report: dict[str, Any] | None


def format_location(location: Any) -> str:
    """Format a SkillSpector issue location dict as ``file:line``."""

    if not isinstance(location, dict):
        return str(location) if location else "<unknown>"
    file_path = str(location.get("file") or "<unknown>")
    start_line = location.get("start_line")
    end_line = location.get("end_line")
    if start_line is None:
        return file_path
    if end_line is not None and end_line != start_line:
        return f"{file_path}:{start_line}-{end_line}"
    return f"{file_path}:{start_line}"


def format_issue(index: int, issue: Any) -> str:
    """Format one SkillSpector finding with every diagnostic field intact."""

    if not isinstance(issue, dict):
        return f"  [{index}] {issue!r}"
    issue_id = issue.get("id") or "<no-id>"
    severity = issue.get("severity") or "<no-severity>"
    location = format_location(issue.get("location"))
    pattern = issue.get("pattern") or "<no-pattern>"
    finding = issue.get("finding") or "<no-finding>"
    explanation = issue.get("explanation") or "<no-explanation>"
    return (
        f"  [{index}] id={issue_id} severity={severity} location={location}\n"
        f"      pattern: {pattern}\n"
        f"      finding: {finding}\n"
        f"      explanation: {explanation}"
    )


def _bad_analyzers(completeness: dict[str, Any]) -> list[Any]:
    analyzer_statuses = completeness.get("analyzer_statuses")
    if not isinstance(analyzer_statuses, list):
        return []
    return [
        entry
        for entry in analyzer_statuses
        if not isinstance(entry, dict)
        or entry.get("failed")
        or entry.get("unaccounted")
        or entry.get("status") not in _ALLOWED_ANALYZER_STATUSES
    ]


def _format_completeness_lines(report: dict[str, Any]) -> list[str]:
    """Summarize execution_successful and analysis_completeness for failure diagnostics."""

    lines = [f"execution_successful: {report.get('execution_successful')!r}"]
    completeness = report.get("analysis_completeness")
    if completeness is None:
        return lines
    if not isinstance(completeness, dict):
        lines.append(f"analysis_completeness: {completeness!r}")
        return lines
    compact = {
        key: completeness[key]
        for key in (
            "status",
            "is_complete",
            "execution_successful",
            "coverage_percent",
            "scanned_components",
            "total_components",
            "partially_inspected_files",
            "entirely_uninspected_files",
            "ledger_exceptions",
            "scope_exclusions",
            "limitations",
        )
        if key in completeness
    }
    lines.append(f"analysis_completeness: {json.dumps(compact, sort_keys=True)}")
    incomplete = _bad_analyzers(completeness)
    if incomplete:
        lines.append(f"incomplete_analyzers: {json.dumps(incomplete, sort_keys=True)}")
    return lines


def _format_suppressed_lines(report: dict[str, Any]) -> list[str]:
    """Include suppressed finding metadata whenever present in the report."""

    suppressed_count = report.get("suppressed_count")
    suppressed = report.get("suppressed")
    if not suppressed_count and not suppressed:
        return []
    lines = [f"suppressed_count: {suppressed_count!r}"]
    if suppressed:
        lines.append(f"suppressed: {json.dumps(suppressed, indent=2, sort_keys=True)}")
    return lines


def _parse_report(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse SkillSpector JSON stdout into a dict, returning an error string on failure."""

    stripped = stdout.strip()
    if not stripped:
        return None, "SkillSpector produced empty stdout."
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"SkillSpector stdout is not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, f"SkillSpector JSON root must be an object, got {type(parsed).__name__}."
    return parsed, None


def _is_zero_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == 0


def _collect_completeness_reasons(report: dict[str, Any]) -> list[str]:
    """Fail closed when analysis_completeness is missing, partial, or reports analyzer failures."""

    completeness = report.get("analysis_completeness")
    if not isinstance(completeness, dict):
        return ["SkillSpector report is missing a valid analysis_completeness object."]

    reasons: list[str] = []
    if completeness.get("execution_successful") is not True:
        reasons.append(
            f"analysis_completeness.execution_successful was {completeness.get('execution_successful')!r}, expected True."
        )
    if completeness.get("is_complete") is not True:
        reasons.append(
            f"analysis_completeness.is_complete was {completeness.get('is_complete')!r}, expected True."
        )
    if completeness.get("status") != "complete":
        reasons.append(
            f"analysis_completeness.status was {completeness.get('status')!r}, expected 'complete'."
        )
    coverage = completeness.get("coverage_percent")
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or float(coverage) != 100.0:
        reasons.append(
            f"analysis_completeness.coverage_percent was {coverage!r}, expected 100.0."
        )
    for field_name in ("partially_inspected_files", "entirely_uninspected_files"):
        if not _is_zero_int(completeness.get(field_name)):
            reasons.append(
                f"analysis_completeness.{field_name} was {completeness.get(field_name)!r}, expected 0."
            )
    for list_field in ("ledger_exceptions", "scope_exclusions"):
        value = completeness.get(list_field)
        if not isinstance(value, list) or value:
            reasons.append(
                f"analysis_completeness.{list_field} was {value!r}, expected an empty list."
            )
    analyzer_statuses = completeness.get("analyzer_statuses")
    if not isinstance(analyzer_statuses, list):
        reasons.append("analysis_completeness.analyzer_statuses is missing or not a list.")
    else:
        bad = _bad_analyzers(completeness)
        if bad:
            reasons.append(
                f"analysis_completeness reported {len(bad)} failed or incomplete analyzer(s)."
            )
    return reasons


def _collect_failure_reasons(
    returncode: int,
    report: dict[str, Any] | None,
    parse_error: str | None,
) -> list[str]:
    """Determine every reason a SkillSpector smoke run failed."""

    reasons: list[str] = []
    if returncode != 0:
        reasons.append(f"SkillSpector exited with status {returncode}.")
    if parse_error is not None:
        reasons.append(parse_error)
        return reasons
    assert report is not None
    if report.get("execution_successful") is not True:
        reasons.append(
            f"SkillSpector report did not mark execution_successful=true (got {report.get('execution_successful')!r})."
        )
    reasons.extend(_collect_completeness_reasons(report))
    assessment = report.get("risk_assessment")
    if not isinstance(assessment, dict):
        reasons.append("SkillSpector report is missing a valid risk_assessment object.")
        return reasons
    recommendation = assessment.get("recommendation")
    if recommendation != "SAFE":
        reasons.append(
            f"SkillSpector recommendation was {recommendation!r}, expected 'SAFE'."
        )
    if not isinstance(report.get("issues"), list):
        reasons.append(
            f"SkillSpector report has a missing or non-list issues field (got {type(report.get('issues')).__name__})."
        )
    return reasons


def _format_failure_diagnostics(
    *,
    target: str,
    returncode: int,
    stdout: str,
    stderr: str,
    report: dict[str, Any] | None,
    reasons: list[str],
) -> str:
    """Build complete failure diagnostics including risk_assessment, findings, and raw output."""

    lines = [
        f"SkillSpector smoke check FAILED for target: {target}",
        f"exit_code: {returncode}",
        "reasons:",
        *(f"  - {reason}" for reason in reasons),
    ]
    show_raw_stdout = report is None or returncode != 0
    if report is not None:
        assessment = report.get("risk_assessment")
        lines.append(
            f"risk_assessment: {json.dumps(assessment, indent=2, sort_keys=True)}"
        )
        lines.extend(_format_completeness_lines(report))
        issues = report.get("issues")
        if isinstance(issues, list):
            lines.append(f"findings ({len(issues)}):")
            for idx, issue in enumerate(issues, start=1):
                lines.append(format_issue(idx, issue))
            if not issues:
                show_raw_stdout = True
        else:
            lines.append(f"findings (malformed issues field): {issues!r}")
            show_raw_stdout = True
        lines.extend(_format_suppressed_lines(report))

    lines.append("stderr:")
    lines.append(stderr.rstrip() if stderr.strip() else "  <empty>")
    if show_raw_stdout:
        lines.append("raw_stdout:")
        lines.append(stdout.rstrip() if stdout.strip() else "  <empty>")
    return "\n".join(lines)


def evaluate_skillspector_output(
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    target: str,
) -> SmokeCheckResult:
    """Evaluate captured SkillSpector output without suppressing any findings."""

    report, parse_error = _parse_report(stdout)
    reasons = _collect_failure_reasons(returncode, report, parse_error)
    if not reasons:
        assert report is not None
        assessment = report["risk_assessment"]
        issues = report["issues"]
        summary_lines = [
            (
                f"SkillSpector smoke check PASSED for {target}: "
                f"recommendation={assessment.get('recommendation')} "
                f"severity={assessment.get('severity')} "
                f"score={assessment.get('score')} "
                f"issues={len(issues)}"
            )
        ]
        if issues:
            summary_lines.append(f"findings ({len(issues)}):")
            for idx, issue in enumerate(issues, start=1):
                summary_lines.append(format_issue(idx, issue))
        summary_lines.extend(_format_suppressed_lines(report))
        return SmokeCheckResult(
            passed=True,
            summary="\n".join(summary_lines),
            diagnostics="",
            returncode=returncode,
            report=report,
        )

    diagnostics = _format_failure_diagnostics(
        target=target,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        report=report,
        reasons=reasons,
    )
    return SmokeCheckResult(
        passed=False,
        summary=f"SkillSpector smoke check FAILED for {target}: {'; '.join(reasons)}",
        diagnostics=diagnostics,
        returncode=returncode,
        report=report,
    )


def _remove_stale_report(report_output: Path) -> str | None:
    """Remove any stale pre-existing file at ``report_output`` when no new report is written."""

    try:
        report_output.unlink()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"report_output_error: could not remove stale report at {report_output}: {exc}"
    return None


def _write_report_output(report_output: Path, report: dict[str, Any] | None) -> str | None:
    """Write parsed JSON report atomically; remove any stale report when stdout was not valid JSON."""

    if report is None:
        notes = [
            f"report_output_note: did not write {report_output} because SkillSpector stdout was not valid JSON."
        ]
        stale_error = _remove_stale_report(report_output)
        if stale_error is not None:
            notes.append(stale_error)
        return "\n".join(notes)

    tmp_path: Path | None = None
    try:
        report_output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=report_output.parent,
            prefix=f".{report_output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
            handle.flush()
        os.replace(tmp_path, report_output)
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        notes = [f"report_output_error: could not write report to {report_output}: {exc}"]
        if report_output.is_file() or report_output.is_symlink():
            stale_error = _remove_stale_report(report_output)
            if stale_error is not None:
                notes.append(stale_error)
        return "\n".join(notes)
    return None


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _append_stale_report_cleanup(diagnostics: str, report_output: Path | None) -> str:
    if report_output is None:
        return diagnostics
    stale_error = _remove_stale_report(report_output)
    if stale_error is None:
        return diagnostics
    return f"{diagnostics}\n{stale_error}"


def run_skillspector_smoke(
    *,
    scanner: str = DEFAULT_SCANNER,
    target: str | Path = DEFAULT_TARGET,
    report_output: Path | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> SmokeCheckResult:
    """Execute SkillSpector static scan with ``LD_LIBRARY_PATH`` unset and evaluate the result."""

    target_str = str(target)
    command = [scanner, "scan", target_str, "--no-llm", "--format", "json"]
    child_env = dict(os.environ)
    child_env.pop("LD_LIBRARY_PATH", None)

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            env=child_env,
            timeout=timeout_seconds,
        )
    except OSError as exc:
        diagnostics = _append_stale_report_cleanup(
            f"SkillSpector smoke check FAILED for target: {target_str}\n"
            f"reasons:\n  - Could not execute scanner {scanner!r}: {exc}",
            report_output,
        )
        return SmokeCheckResult(
            passed=False,
            summary=f"SkillSpector smoke check FAILED for {target_str}: {exc}",
            diagnostics=diagnostics,
            returncode=None,
            report=None,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_text = _coerce_text(exc.stdout)
        stderr_text = _coerce_text(exc.stderr)
        diagnostics = _append_stale_report_cleanup(
            "\n".join(
                [
                    f"SkillSpector smoke check FAILED for target: {target_str}",
                    f"reasons:\n  - SkillSpector timed out after {timeout_seconds}s.",
                    "stderr:",
                    stderr_text.rstrip() if stderr_text.strip() else "  <empty>",
                    "raw_stdout:",
                    stdout_text.rstrip() if stdout_text.strip() else "  <empty>",
                ]
            ),
            report_output,
        )
        return SmokeCheckResult(
            passed=False,
            summary=f"SkillSpector smoke check FAILED for {target_str}: timed out after {timeout_seconds}s",
            diagnostics=diagnostics,
            returncode=None,
            report=None,
        )

    result = evaluate_skillspector_output(
        completed.stdout,
        completed.stderr,
        completed.returncode,
        target=target_str,
    )
    if report_output is not None:
        note = _write_report_output(report_output, result.report)
        if note is not None:
            if result.passed:
                failure_summary = f"SkillSpector smoke check FAILED for {target_str}: {note}"
                diagnostics = "\n".join(
                    [
                        failure_summary,
                        "scan_result:",
                        result.summary,
                    ]
                )
                result = SmokeCheckResult(
                    passed=False,
                    summary=failure_summary,
                    diagnostics=diagnostics,
                    returncode=result.returncode,
                    report=result.report,
                )
            else:
                result = SmokeCheckResult(
                    passed=result.passed,
                    summary=result.summary,
                    diagnostics=f"{result.diagnostics}\n{note}",
                    returncode=result.returncode,
                    report=result.report,
                )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scanner",
        default=DEFAULT_SCANNER,
        help="Path or executable name for SkillSpector (default: %(default)s).",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help="Skill directory to scan (default: %(default)s).",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional file path to write the parsed SkillSpector JSON report.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Scanner timeout in seconds (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout <= 0:
        print("--timeout must be greater than 0.", file=sys.stderr)
        return 2
    result = run_skillspector_smoke(
        scanner=args.scanner,
        target=args.target,
        report_output=args.report_output,
        timeout_seconds=args.timeout,
    )
    if result.passed:
        print(result.summary)
        return 0
    print(result.diagnostics, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
