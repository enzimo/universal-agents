#!/usr/bin/env python3
"""Summarize the live tool presentation comparison (tests/test_live_tool_presentation.py).

Reads the JSON Lines report and prints, per model and presentation: runs,
successes, mean input and output tokens per task, mean model calls, failed and
unknown tool calls, calls made from scripts, and calls that went through
``call_tool`` or were ``use_tools`` or ``describe_tools`` (rows from reports
before these counts existed count 0); then the change in input tokens against
``full_definitions`` in the same report, optionally against an external
``--baseline`` report's ``full_definitions`` rows matched by ``(model, task)``
(comparing per-task means over tasks present in both files and listing any
omitted tasks), and each task's success per presentation.

Run: ``.venv/bin/python scripts/summarize_tool_presentation_report.py <report.jsonl> [--baseline <baseline.jsonl>] [--markdown]``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

BASELINE = "full_definitions"
# Per-row call counts the summary adds up per model and presentation.
COUNTED = ("failed_calls", "unknown_calls", "script_calls", "call_tool_calls", "use_tools_calls", "describe_tools_calls")
ORDER = ("full_definitions", "index", "index_and_scripts")


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _task_input_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean ``inputTokens`` per task across rows that include token counts."""

    by_task: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if "inputTokens" in row and row.get("task") is not None:
            by_task[str(row["task"])].append(int(row["inputTokens"]))
    return {task: mean(values) for task, values in by_task.items()}


def _baseline_input_tokens_by_model_task(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean ``inputTokens`` per ``(model, task)`` across ``full_definitions`` baseline rows."""

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("presentation") == BASELINE and "inputTokens" in row and row.get("task") is not None:
            by_model[str(row["model"])].append(row)
    return {model: _task_input_means(model_rows) for model, model_rows in by_model.items()}


def _pct_delta(value: float, base: float | None) -> str:
    return f"{(value - base) / base:+.0%}" if base else "n/a"


def _compare_to_baseline(
    report_by_task: dict[str, float],
    baseline_by_task: dict[str, float] | None,
) -> str:
    """Compare per-task mean input tokens against the baseline on matching tasks only."""

    if not report_by_task or not baseline_by_task:
        return "n/a"
    matched = sorted(report_by_task.keys() & baseline_by_task.keys())
    only_in_report = sorted(report_by_task.keys() - baseline_by_task.keys())
    only_in_baseline = sorted(baseline_by_task.keys() - report_by_task.keys())
    delta = (
        _pct_delta(mean(report_by_task[t] for t in matched), mean(baseline_by_task[t] for t in matched))
        if matched
        else "n/a"
    )
    if not only_in_report and not only_in_baseline:
        return delta
    total_tasks = len(report_by_task.keys() | baseline_by_task.keys())
    omitted: list[str] = []
    if only_in_report:
        omitted.append(f"not in baseline: {', '.join(only_in_report)}")
    if only_in_baseline:
        omitted.append(f"not in report: {', '.join(only_in_baseline)}")
    return f"{delta} over {len(matched)}/{total_tasks} tasks; {'; '.join(omitted)}"


def _mean_or_zero(values: list[int | float], *, digits: int | None = None) -> int | float:
    if not values:
        return 0
    avg = mean(values)
    return round(avg) if digits is None else round(avg, digits)


def _summarize_group(model: str, presentation: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [row for row in items if "inputTokens" in row]
    totals = {field: sum(row.get(field) or 0 for row in items) for field in COUNTED}
    return {
        "model": model,
        "presentation": presentation,
        "runs": len(items),
        "successes": sum(1 for row in items if row.get("success")),
        "input_tokens": _mean_or_zero([row["inputTokens"] for row in measured]),
        "output_tokens": _mean_or_zero([row["outputTokens"] for row in measured]),
        "model_calls": _mean_or_zero([row.get("model_calls") or 0 for row in items], digits=1),
        **totals,
        "seconds": _mean_or_zero([row.get("seconds") or 0 for row in items], digits=1),
    }


def summarize(
    rows: list[dict[str, Any]],
    *,
    baseline_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["presentation"])].append(row)
    summary = [
        _summarize_group(model, presentation, items)
        for (model, presentation), items in sorted(groups.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1])))
    ]
    in_report_baseline = {row["model"]: row["input_tokens"] for row in summary if row["presentation"] == BASELINE}
    external_baseline = _baseline_input_tokens_by_model_task(baseline_rows) if baseline_rows is not None else None
    for row in summary:
        row["input_vs_full"] = _pct_delta(row["input_tokens"], in_report_baseline.get(row["model"]))
        if external_baseline is not None:
            report_by_task = _task_input_means(groups[(row["model"], row["presentation"])])
            row["input_vs_baseline"] = _compare_to_baseline(report_by_task, external_baseline.get(row["model"]))
    return summary


def per_task(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, str]]:
    table: dict[tuple[str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        table[(row["model"], row["task"])][row["presentation"]].append(bool(row.get("success")))
    return {
        key: {presentation: f"{sum(values)}/{len(values)}" for presentation, values in by_presentation.items()}
        for key, by_presentation in sorted(table.items())
    }


def _parse_args(argv: list[str]) -> argparse.Namespace | None:
    parser = argparse.ArgumentParser(
        prog=argv[0] if argv else "summarize_tool_presentation_report.py",
        description="Summarize the live tool presentation comparison report.",
    )
    parser.add_argument("report", type=Path, help="JSON Lines report written by test_live_tool_presentation.py")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "Optional baseline JSON Lines report; matches (model, task) against that file's "
            "full_definitions rows, compares per-task mean input tokens over matching tasks, "
            "and lists any tasks omitted from the comparison."
        ),
    )
    parser.add_argument("--markdown", action="store_true", help="Print the summary as a Markdown table.")
    try:
        return parser.parse_args(argv[1:])
    except SystemExit:
        return None


def _print_summary(summary: list[dict[str, Any]], columns: list[str], *, markdown: bool) -> None:
    if markdown:
        print("| " + " | ".join(columns) + " |")
        print("|" + "---|" * len(columns))
        for row in summary:
            print("| " + " | ".join(str(row[column]) for column in columns) + " |")
        return
    for row in summary:
        print("  ".join(f"{column}={row[column]}" for column in columns))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    args = _parse_args(argv)
    if args is None:
        return 2
    if not args.report.is_file():
        print(f"Report not found: {args.report}", file=sys.stderr)
        return 2
    baseline_rows: list[dict[str, Any]] | None = None
    if args.baseline is not None:
        if not args.baseline.is_file():
            print(f"Baseline report not found: {args.baseline}", file=sys.stderr)
            return 2
        baseline_rows = load(args.baseline)
    rows = load(args.report)
    columns = ["model", "presentation", "runs", "successes", "input_tokens", "input_vs_full"]
    if baseline_rows is not None:
        columns.append("input_vs_baseline")
    columns.extend(["output_tokens", "model_calls", *COUNTED, "seconds"])
    _print_summary(summarize(rows, baseline_rows=baseline_rows), columns, markdown=args.markdown)
    print()
    for (model, task), cells in per_task(rows).items():
        print(f"{model:<36} {task:<26} " + "  ".join(f"{p}={cells.get(p, '-')}" for p in ORDER))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
