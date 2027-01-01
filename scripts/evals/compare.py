"""Spread-aware comparison of two agent evaluation result files."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from scripts.evals.schema import EvalRunReport, TaskAttemptResult

MIN_REPEATS_FOR_DECISION = 3
RECOMMENDED_REPEATS = 5

VERDICT_NO_DIFFERENCE = "no difference shown"
VERDICT_IMPROVED = "improved"
VERDICT_REGRESSED = "regressed"
VERDICT_CHANGED = "changed"
VERDICT_CHANGED_COMPLETION_FELL = "changed (completion fell)"

# (metric_name, direction) where direction is "lower" or "neutral".
_NUMERIC_METRICS: tuple[tuple[str, str], ...] = (
    ("total_tokens", "lower"),
    ("input_tokens", "lower"),
    ("cached_tokens", "neutral"),
    ("output_tokens", "lower"),
    ("model_calls", "lower"),
    ("tool_calls", "lower"),
    ("repeated_identical_calls", "lower"),
    ("seconds", "lower"),
)


class CompletionComparison(BaseModel):
    """Per-task or overall completion comparison with raw counts and spread verdict."""

    model_config = ConfigDict(extra="forbid")

    baseline_passed: int
    baseline_total: int
    candidate_passed: int
    candidate_total: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    baseline_spread: float
    verdict: str
    reason: str
    counts_label: str


class MetricComparison(BaseModel):
    """Spread- and range-aware comparison of one numeric metric."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    baseline_spread: float
    baseline_min: float
    baseline_max: float
    candidate_min: float
    candidate_max: float
    baseline_samples: int
    candidate_samples: int
    verdict: str
    reason: str


class TaskComparison(BaseModel):
    """Comparison summary for one task present in both reports."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    baseline_repeats: int
    candidate_repeats: int
    completion: CompletionComparison
    metrics: dict[str, MetricComparison]


class ComparisonReport(BaseModel):
    """Full comparison output between a baseline and candidate EvalRunReport."""

    model_config = ConfigDict(extra="forbid")

    baseline_commit: str
    candidate_commit: str
    baseline_dirty: bool | None
    candidate_dirty: bool | None
    matched_tasks: list[str]
    only_in_baseline: list[str]
    only_in_candidate: list[str]
    warnings: list[str] = Field(default_factory=list)
    chance_note: str
    overall: TaskComparison | None
    tasks: list[TaskComparison]


def baseline_spread(samples: Sequence[float]) -> float:
    """Return ``max(largest deviation from mean, sample stdev)`` for ``samples``."""

    if len(samples) < 2:
        return 0.0
    mean = statistics.fmean(samples)
    max_dev = max(abs(value - mean) for value in samples)
    stdev = statistics.stdev(samples)
    return max(max_dev, stdev)


def _ranges_overlap(
    baseline: Sequence[float],
    candidate: Sequence[float],
) -> bool:
    return not (max(candidate) < min(baseline) or min(candidate) > max(baseline))


def _compare_completion(
    *,
    baseline_passed: int,
    baseline_total: int,
    candidate_passed: int,
    candidate_total: int,
    baseline_repeat_rates: Sequence[float],
    candidate_repeat_count: int,
) -> CompletionComparison:
    base_rate = baseline_passed / baseline_total if baseline_total else 0.0
    cand_rate = candidate_passed / candidate_total if candidate_total else 0.0
    delta = cand_rate - base_rate
    spread = baseline_spread(baseline_repeat_rates)
    counts_label = f"{baseline_passed}/{baseline_total} to {candidate_passed}/{candidate_total}"

    base_repeats = len(baseline_repeat_rates)
    if base_repeats < MIN_REPEATS_FOR_DECISION or candidate_repeat_count < MIN_REPEATS_FOR_DECISION:
        verdict = VERDICT_NO_DIFFERENCE
        reason = (
            f"fewer than {MIN_REPEATS_FOR_DECISION} repeats "
            f"({base_repeats} vs {candidate_repeat_count})"
        )
    else:
        effective_gap = abs(delta) * min(baseline_total, candidate_total)
        if effective_gap <= 1.0 + 1e-9:
            verdict = VERDICT_NO_DIFFERENCE
            reason = f"completion gap is at most 1 attempt ({counts_label})"
        elif abs(delta) <= spread:
            verdict = VERDICT_NO_DIFFERENCE
            reason = f"within baseline spread ({counts_label})"
        else:
            verdict = VERDICT_IMPROVED if delta > 0 else VERDICT_REGRESSED
            reason = f"gap exceeds 1 attempt and baseline spread ({counts_label})"

    return CompletionComparison(
        baseline_passed=baseline_passed,
        baseline_total=baseline_total,
        candidate_passed=candidate_passed,
        candidate_total=candidate_total,
        baseline_rate=round(base_rate, 4),
        candidate_rate=round(cand_rate, 4),
        delta=round(delta, 4),
        baseline_spread=round(spread, 4),
        verdict=verdict,
        reason=reason,
        counts_label=counts_label,
    )


def _numeric_verdict(
    direction: str,
    baseline: Sequence[float],
    candidate: Sequence[float],
    delta: float,
    spread: float,
    *,
    completion_fell: bool,
) -> tuple[str, str]:
    if len(baseline) < MIN_REPEATS_FOR_DECISION or len(candidate) < MIN_REPEATS_FOR_DECISION:
        return (
            VERDICT_NO_DIFFERENCE,
            f"fewer than {MIN_REPEATS_FOR_DECISION} repeats ({len(baseline)} vs {len(candidate)})",
        )
    if abs(delta) <= spread:
        return VERDICT_NO_DIFFERENCE, "within baseline spread"
    if _ranges_overlap(baseline, candidate):
        return VERDICT_NO_DIFFERENCE, "observed ranges overlap"
    if direction != "lower":
        return VERDICT_CHANGED, "outside baseline spread with non-overlapping ranges"
    if delta >= 0:
        return VERDICT_REGRESSED, "outside baseline spread with non-overlapping ranges"
    if completion_fell:
        return VERDICT_CHANGED_COMPLETION_FELL, "lower than baseline, but completion fell"
    return VERDICT_IMPROVED, "outside baseline spread with non-overlapping ranges"


def _compare_numeric_metric(
    metric: str,
    direction: str,
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    completion_fell: bool,
) -> MetricComparison:
    base_mean = statistics.fmean(baseline) if baseline else 0.0
    cand_mean = statistics.fmean(candidate) if candidate else 0.0
    delta = cand_mean - base_mean
    spread = baseline_spread(baseline)
    verdict, reason = _numeric_verdict(
        direction, baseline, candidate, delta, spread, completion_fell=completion_fell
    )

    return MetricComparison(
        metric=metric,
        baseline_mean=round(base_mean, 4),
        candidate_mean=round(cand_mean, 4),
        delta=round(delta, 4),
        baseline_spread=round(spread, 4),
        baseline_min=round(min(baseline) if baseline else 0.0, 4),
        baseline_max=round(max(baseline) if baseline else 0.0, 4),
        candidate_min=round(min(candidate) if candidate else 0.0, 4),
        candidate_max=round(max(candidate) if candidate else 0.0, 4),
        baseline_samples=len(baseline),
        candidate_samples=len(candidate),
        verdict=verdict,
        reason=reason,
    )


def _metric_value(attempt: TaskAttemptResult, metric: str) -> float:
    if metric == "total_tokens":
        return float(attempt.input_tokens + attempt.output_tokens)
    return float(getattr(attempt, metric))


def _group_attempts(report: EvalRunReport) -> dict[str, list[TaskAttemptResult]]:
    grouped: dict[str, list[TaskAttemptResult]] = defaultdict(list)
    for attempt in report.attempts:
        grouped[attempt.task_id].append(attempt)
    for attempts in grouped.values():
        attempts.sort(key=lambda item: item.repeat_index)
    return dict(grouped)


def _settings_warnings(baseline: EvalRunReport, candidate: EvalRunReport) -> list[str]:
    warnings: list[str] = []
    if baseline.mode != candidate.mode:
        warnings.append(
            f"Run modes differ: baseline={baseline.mode!r}, candidate={candidate.mode!r}."
        )
    if (
        baseline.settings.model_provider != candidate.settings.model_provider
        or baseline.settings.model_id != candidate.settings.model_id
    ):
        warnings.append(
            "Models differ: "
            f"baseline={baseline.settings.model_provider}/{baseline.settings.model_id}, "
            f"candidate={candidate.settings.model_provider}/{candidate.settings.model_id}."
        )

    base_settings = baseline.settings.model_dump()
    cand_settings = candidate.settings.model_dump()
    differing_settings = [
        key
        for key in base_settings
        if key not in {"model_provider", "model_id"} and base_settings[key] != cand_settings[key]
    ]
    if differing_settings:
        details = ", ".join(
            f"{key} ({base_settings[key]!r} vs {cand_settings[key]!r})"
            for key in differing_settings
        )
        warnings.append(f"Settings differ: {details}.")

    if baseline.task_suite_version != candidate.task_suite_version:
        warnings.append(
            "Task suite versions differ: "
            f"baseline={baseline.task_suite_version!r}, "
            f"candidate={candidate.task_suite_version!r}."
        )
    return warnings


def _task_metadata_warnings(
    matched_tasks: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]],
    cand_by_task: dict[str, list[TaskAttemptResult]],
) -> list[str]:
    warnings: list[str] = []
    for task_id in matched_tasks:
        base_ver = base_by_task[task_id][0].task_version
        cand_ver = cand_by_task[task_id][0].task_version
        if base_ver != cand_ver:
            warnings.append(
                f"Task {task_id!r} version differs: baseline={base_ver!r}, candidate={cand_ver!r}."
            )
        base_agent = base_by_task[task_id][0].agent_type
        cand_agent = cand_by_task[task_id][0].agent_type
        if base_agent != cand_agent:
            warnings.append(
                f"Task {task_id!r} agent_type differs: baseline={base_agent!r}, candidate={cand_agent!r}."
            )
    return warnings


def _collect_warnings(
    baseline: EvalRunReport,
    candidate: EvalRunReport,
    matched_tasks: Sequence[str],
    only_in_baseline: Sequence[str],
    only_in_candidate: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]],
    cand_by_task: dict[str, list[TaskAttemptResult]],
) -> list[str]:
    warnings = _settings_warnings(baseline, candidate)
    warnings.extend(_task_metadata_warnings(matched_tasks, base_by_task, cand_by_task))
    if only_in_baseline:
        warnings.append(
            "Tasks only in baseline (excluded from overall): " + ", ".join(only_in_baseline) + "."
        )
    if only_in_candidate:
        warnings.append(
            "Tasks only in candidate (excluded from overall): " + ", ".join(only_in_candidate) + "."
        )
    dirty_sides = [
        label
        for label, dirty in (("baseline", baseline.git_dirty), ("candidate", candidate.git_dirty))
        if dirty
    ]
    if dirty_sides:
        warnings.append(
            "Uncommitted changes were present when running: "
            + ", ".join(dirty_sides)
            + "; commit SHA alone does not uniquely identify the code."
        )
    if baseline.stopped_by_call_limit or candidate.stopped_by_call_limit:
        warnings.append("At least one run stopped early at its model-call limit.")
    return warnings


def _build_chance_note(
    matched_count: int,
    base_repeats: int,
    cand_repeats: int,
) -> str:
    if matched_count == 0:
        return "No matched tasks to compare."
    if base_repeats < MIN_REPEATS_FOR_DECISION or cand_repeats < MIN_REPEATS_FOR_DECISION:
        return (
            f"At least {MIN_REPEATS_FOR_DECISION} repeats in both files are required before "
            f"calling a difference real (found {base_repeats} vs {cand_repeats}). "
            f"Use {RECOMMENDED_REPEATS} or more repeats for a decision."
        )
    non_overlap_prob = 2.0 / math.comb(base_repeats + cand_repeats, base_repeats)
    expected_false = non_overlap_prob * matched_count
    base_note = (
        f"With {base_repeats} vs {cand_repeats} repeats across {matched_count} matched task(s), "
        f"non-overlapping ranges occur by chance at most {non_overlap_prob * 100:.1f}% per "
        f"independent metric per task (~{expected_false:.1f} chance flag(s) per metric across "
        f"the suite)."
    )
    if min(base_repeats, cand_repeats) < RECOMMENDED_REPEATS:
        return (
            f"{base_note} Recommend {RECOMMENDED_REPEATS} or more repeats before making a "
            "tuning decision."
        )
    return base_note


def _compare_task_group(
    task_id: str,
    base_attempts: Sequence[TaskAttemptResult],
    cand_attempts: Sequence[TaskAttemptResult],
) -> TaskComparison:
    base_passed = sum(1 for item in base_attempts if item.passed)
    cand_passed = sum(1 for item in cand_attempts if item.passed)
    completion = _compare_completion(
        baseline_passed=base_passed,
        baseline_total=len(base_attempts),
        candidate_passed=cand_passed,
        candidate_total=len(cand_attempts),
        baseline_repeat_rates=[1.0 if item.passed else 0.0 for item in base_attempts],
        candidate_repeat_count=len(cand_attempts),
    )
    completion_fell = completion.candidate_rate < completion.baseline_rate
    metrics = {
        name: _compare_numeric_metric(
            name,
            direction,
            [_metric_value(item, name) for item in base_attempts],
            [_metric_value(item, name) for item in cand_attempts],
            completion_fell=completion_fell,
        )
        for name, direction in _NUMERIC_METRICS
    }
    return TaskComparison(
        task_id=task_id,
        baseline_repeats=len(base_attempts),
        candidate_repeats=len(cand_attempts),
        completion=completion,
        metrics=metrics,
    )


def _compare_overall(
    matched_tasks: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]],
    cand_by_task: dict[str, list[TaskAttemptResult]],
) -> TaskComparison | None:
    if not matched_tasks:
        return None
    base_complete = min(len(base_by_task[tid]) for tid in matched_tasks)
    cand_complete = min(len(cand_by_task[tid]) for tid in matched_tasks)
    if base_complete == 0 or cand_complete == 0:
        return None

    base_repeat_rates = [
        sum(1 for tid in matched_tasks if base_by_task[tid][idx].passed) / len(matched_tasks)
        for idx in range(base_complete)
    ]
    base_passed = sum(
        1 for idx in range(base_complete) for tid in matched_tasks if base_by_task[tid][idx].passed
    )
    cand_passed = sum(
        1 for idx in range(cand_complete) for tid in matched_tasks if cand_by_task[tid][idx].passed
    )
    completion = _compare_completion(
        baseline_passed=base_passed,
        baseline_total=base_complete * len(matched_tasks),
        candidate_passed=cand_passed,
        candidate_total=cand_complete * len(matched_tasks),
        baseline_repeat_rates=base_repeat_rates,
        candidate_repeat_count=cand_complete,
    )
    completion_fell = completion.candidate_rate < completion.baseline_rate

    metrics: dict[str, MetricComparison] = {}
    for name, direction in _NUMERIC_METRICS:
        base_totals = [
            sum(_metric_value(base_by_task[tid][idx], name) for tid in matched_tasks)
            for idx in range(base_complete)
        ]
        cand_totals = [
            sum(_metric_value(cand_by_task[tid][idx], name) for tid in matched_tasks)
            for idx in range(cand_complete)
        ]
        metrics[name] = _compare_numeric_metric(
            name,
            direction,
            base_totals,
            cand_totals,
            completion_fell=completion_fell,
        )

    return TaskComparison(
        task_id="overall",
        baseline_repeats=base_complete,
        candidate_repeats=cand_complete,
        completion=completion,
        metrics=metrics,
    )


def compare_reports(
    baseline: EvalRunReport,
    candidate: EvalRunReport,
) -> ComparisonReport:
    """Compare two evaluation reports per matched task and overall across repeat totals."""

    base_by_task = _group_attempts(baseline)
    cand_by_task = _group_attempts(candidate)

    ordered_base = list(base_by_task.keys())
    matched_tasks = [tid for tid in ordered_base if tid in cand_by_task]
    only_in_baseline = [tid for tid in ordered_base if tid not in cand_by_task]
    only_in_candidate = [tid for tid in cand_by_task if tid not in base_by_task]

    warnings = _collect_warnings(
        baseline,
        candidate,
        matched_tasks,
        only_in_baseline,
        only_in_candidate,
        base_by_task,
        cand_by_task,
    )
    task_rows = [
        _compare_task_group(tid, base_by_task[tid], cand_by_task[tid])
        for tid in matched_tasks
    ]
    overall = _compare_overall(matched_tasks, base_by_task, cand_by_task)
    base_repeats = overall.baseline_repeats if overall is not None else 0
    cand_repeats = overall.candidate_repeats if overall is not None else 0

    return ComparisonReport(
        baseline_commit=baseline.git_commit,
        candidate_commit=candidate.git_commit,
        baseline_dirty=baseline.git_dirty,
        candidate_dirty=candidate.git_dirty,
        matched_tasks=matched_tasks,
        only_in_baseline=only_in_baseline,
        only_in_candidate=only_in_candidate,
        warnings=warnings,
        chance_note=_build_chance_note(len(matched_tasks), base_repeats, cand_repeats),
        overall=overall,
        tasks=task_rows,
    )


def _format_row_lines(label: str, row: TaskComparison) -> list[str]:
    comp = row.completion
    tokens = row.metrics["total_tokens"]
    calls = row.metrics["tool_calls"]
    model_calls = row.metrics["model_calls"]
    repeated = row.metrics["repeated_identical_calls"]
    secs = row.metrics["seconds"]
    return [
        f"{label} (repeats: {row.baseline_repeats} vs {row.candidate_repeats})",
        f"  completion: {comp.counts_label} (delta {comp.delta:+.2%}, spread {comp.baseline_spread:.2%}) -> {comp.verdict}",
        (
            f"  total_tokens: {tokens.baseline_mean:.1f} -> {tokens.candidate_mean:.1f} "
            f"(delta {tokens.delta:+.1f}, spread {tokens.baseline_spread:.1f}, "
            f"completion {comp.counts_label}) -> {tokens.verdict}"
        ),
        (
            f"  model_calls: {model_calls.baseline_mean:.2f} -> {model_calls.candidate_mean:.2f} "
            f"(delta {model_calls.delta:+.2f}, spread {model_calls.baseline_spread:.2f}, "
            f"completion {comp.counts_label}) -> {model_calls.verdict}"
        ),
        (
            f"  tool_calls: {calls.baseline_mean:.2f} -> {calls.candidate_mean:.2f} "
            f"(delta {calls.delta:+.2f}, spread {calls.baseline_spread:.2f}, "
            f"completion {comp.counts_label}) -> {calls.verdict}"
        ),
        (
            f"  repeated_identical_calls: {repeated.baseline_mean:.2f} -> {repeated.candidate_mean:.2f} "
            f"(delta {repeated.delta:+.2f}, spread {repeated.baseline_spread:.2f}, "
            f"completion {comp.counts_label}) -> {repeated.verdict}"
        ),
        (
            f"  seconds: {secs.baseline_mean:.3f} -> {secs.candidate_mean:.3f} "
            f"(delta {secs.delta:+.3f}, spread {secs.baseline_spread:.3f}, "
            f"completion {comp.counts_label}) -> {secs.verdict}"
        ),
    ]


def format_comparison_text(report: ComparisonReport) -> str:
    """Format a comparison report as plain text for terminal output."""

    lines = [
        f"Baseline commit: {report.baseline_commit}"
        + (" (dirty)" if report.baseline_dirty else ""),
        f"Candidate commit: {report.candidate_commit}"
        + (" (dirty)" if report.candidate_dirty else ""),
        f"Matched tasks: {len(report.matched_tasks)}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        for warning in report.warnings:
            lines.append(f"  - {warning}")
    lines.append(f"Note: {report.chance_note}")

    if report.overall is not None:
        lines.append("")
        lines.extend(_format_row_lines("Overall (matched repeat totals)", report.overall))

    for task_row in report.tasks:
        lines.append("")
        lines.extend(_format_row_lines(f"Task: {task_row.task_id}", task_row))

    return "\n".join(lines) + "\n"
