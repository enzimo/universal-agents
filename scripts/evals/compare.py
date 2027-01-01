"""Spread-aware comparison of two agent evaluation result files."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from scripts.evals.schema import (
    OUTCOME_BUDGET_EXCEEDED,
    OUTCOME_ERROR,
    EvalRunReport,
    TaskAttemptResult,
)

MIN_REPEATS_FOR_DECISION = 3
RECOMMENDED_REPEATS = 5
FISHER_ALPHA = 0.10

VERDICT_NO_DIFFERENCE = "no difference shown"
VERDICT_IMPROVED = "improved"
VERDICT_REGRESSED = "regressed"
VERDICT_CHANGED = "changed"
VERDICT_CHANGED_COMPLETION_FELL = "changed (completion fell)"
VERDICT_CHANGED_COMPLETION_ROSE = "changed (completion rose)"

# (metric_name, direction, format_precision)
_NUMERIC_METRICS: tuple[tuple[str, str, int], ...] = (
    ("total_tokens", "lower", 1),
    ("cached_tokens", "neutral", 1),
    ("model_calls", "lower", 2),
    ("tool_calls", "lower", 2),
    ("repeated_identical_calls", "lower", 2),
    ("seconds", "lower", 3),
)


@dataclass(frozen=True)
class CompletionComparison:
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


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    baseline_spread: float
    verdict: str
    reason: str


@dataclass(frozen=True)
class TaskComparison:
    task_id: str
    baseline_repeats: int
    candidate_repeats: int
    completion: CompletionComparison
    metrics: dict[str, MetricComparison]


@dataclass(frozen=True)
class ComparisonReport:
    baseline_commit: str
    candidate_commit: str
    baseline_dirty: bool | None
    candidate_dirty: bool | None
    matched_tasks: list[str]
    only_in_baseline: list[str]
    only_in_candidate: list[str]
    warnings: list[str]
    chance_note: str
    overall: TaskComparison | None
    tasks: list[TaskComparison]


def baseline_spread(samples: Sequence[float]) -> float:
    """Return ``max(largest deviation from mean, sample stdev)`` for ``samples``."""

    if len(samples) < 2:
        return 0.0
    mean = statistics.fmean(samples)
    return max(max(abs(value - mean) for value in samples), statistics.stdev(samples))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for a 2x2 table ``[[a, b], [c, d]]``."""

    row1, row2 = a + b, c + d
    col1, total = a + c, row1 + row2
    if total == 0 or row1 == 0 or row2 == 0:
        return 1.0
    denom = math.comb(total, col1)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_obs = math.comb(row1, a) * math.comb(row2, col1 - a) / denom
    cutoff = p_obs * (1.0 + 1e-12)
    p_val = sum(
        math.comb(row1, x) * math.comb(row2, col1 - x) / denom
        for x in range(lo, hi + 1)
        if (math.comb(row1, x) * math.comb(row2, col1 - x) / denom) <= cutoff
    )
    return min(1.0, p_val)


def _ranges_overlap(baseline: Sequence[float], candidate: Sequence[float]) -> bool:
    return not (max(candidate) < min(baseline) or min(candidate) > max(baseline))


def _incomparable_verdict(
    base_attempts: Sequence[TaskAttemptResult],
    cand_attempts: Sequence[TaskAttemptResult],
) -> str | None:
    parts: list[str] = []
    for side, attempts in (("baseline", base_attempts), ("candidate", cand_attempts)):
        errors = sum(1 for item in attempts if item.outcome == OUTCOME_ERROR)
        budgets = sum(1 for item in attempts if item.outcome == OUTCOME_BUDGET_EXCEEDED)
        if errors:
            noun = "attempt" if errors == 1 else "attempts"
            parts.append(f"{errors} {side} {noun} ended in an error")
        if budgets:
            noun = "attempt" if budgets == 1 else "attempts"
            parts.append(f"{budgets} {side} {noun} hit the call limit")
    if not parts:
        return None
    return "not comparable: " + "; ".join(parts)


def _compare_completion(
    *,
    baseline_passed: int,
    baseline_total: int,
    candidate_passed: int,
    candidate_total: int,
    baseline_repeat_rates: Sequence[float],
    candidate_repeat_rates: Sequence[float],
    is_overall: bool,
    incomparable: str | None,
) -> CompletionComparison:
    base_rate = baseline_passed / baseline_total if baseline_total else 0.0
    cand_rate = candidate_passed / candidate_total if candidate_total else 0.0
    delta = cand_rate - base_rate
    spread = baseline_spread(baseline_repeat_rates)
    counts_label = f"{baseline_passed}/{baseline_total} to {candidate_passed}/{candidate_total}"

    verdict, reason = _completion_verdict(
        baseline_passed=baseline_passed,
        baseline_total=baseline_total,
        candidate_passed=candidate_passed,
        candidate_total=candidate_total,
        baseline_repeat_rates=baseline_repeat_rates,
        candidate_repeat_rates=candidate_repeat_rates,
        delta=delta,
        spread=spread,
        counts_label=counts_label,
        is_overall=is_overall,
        incomparable=incomparable,
    )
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


def _completion_verdict(
    *,
    baseline_passed: int,
    baseline_total: int,
    candidate_passed: int,
    candidate_total: int,
    baseline_repeat_rates: Sequence[float],
    candidate_repeat_rates: Sequence[float],
    delta: float,
    spread: float,
    counts_label: str,
    is_overall: bool,
    incomparable: str | None,
) -> tuple[str, str]:
    if incomparable is not None:
        return incomparable, incomparable
    base_n, cand_n = len(baseline_repeat_rates), len(candidate_repeat_rates)
    if base_n < MIN_REPEATS_FOR_DECISION or cand_n < MIN_REPEATS_FOR_DECISION:
        return (
            VERDICT_NO_DIFFERENCE,
            f"fewer than {MIN_REPEATS_FOR_DECISION} repeats ({base_n} vs {cand_n})",
        )
    if abs(delta) * min(baseline_total, candidate_total) <= 1.0 + 1e-9:
        return VERDICT_NO_DIFFERENCE, f"completion gap is at most 1 attempt ({counts_label})"
    if abs(delta) <= spread:
        return VERDICT_NO_DIFFERENCE, f"within baseline spread ({counts_label})"
    if is_overall:
        if _ranges_overlap(baseline_repeat_rates, candidate_repeat_rates):
            return VERDICT_NO_DIFFERENCE, f"per-repeat completion rates overlap ({counts_label})"
    else:
        p_val = fisher_exact_two_sided(
            baseline_passed,
            baseline_total - baseline_passed,
            candidate_passed,
            candidate_total - candidate_passed,
        )
        if p_val > FISHER_ALPHA + 1e-12:
            return VERDICT_NO_DIFFERENCE, f"Fisher exact p={p_val:.3f} > {FISHER_ALPHA:.1f} ({counts_label})"
    verdict = VERDICT_IMPROVED if delta > 0 else VERDICT_REGRESSED
    return verdict, f"outside spread and significance checks ({counts_label})"


def _compare_numeric_metric(
    metric: str,
    direction: str,
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    completion_delta: float,
    incomparable: str | None,
) -> MetricComparison:
    base_mean = statistics.fmean(baseline) if baseline else 0.0
    cand_mean = statistics.fmean(candidate) if candidate else 0.0
    delta = cand_mean - base_mean
    spread = baseline_spread(baseline)

    if incomparable is not None:
        verdict, reason = incomparable, incomparable
    elif len(baseline) < MIN_REPEATS_FOR_DECISION or len(candidate) < MIN_REPEATS_FOR_DECISION:
        verdict = VERDICT_NO_DIFFERENCE
        reason = f"fewer than {MIN_REPEATS_FOR_DECISION} repeats ({len(baseline)} vs {len(candidate)})"
    elif abs(delta) <= spread:
        verdict, reason = VERDICT_NO_DIFFERENCE, "within baseline spread"
    elif _ranges_overlap(baseline, candidate):
        verdict, reason = VERDICT_NO_DIFFERENCE, "observed ranges overlap"
    elif direction != "lower":
        verdict, reason = VERDICT_CHANGED, "outside baseline spread with non-overlapping ranges"
    elif delta < 0:
        if completion_delta < 0:
            verdict, reason = VERDICT_CHANGED_COMPLETION_FELL, "lower than baseline, but completion fell"
        else:
            verdict, reason = VERDICT_IMPROVED, "outside baseline spread with non-overlapping ranges"
    elif completion_delta > 0:
        verdict, reason = VERDICT_CHANGED_COMPLETION_ROSE, "higher than baseline, while completion rose"
    else:
        verdict, reason = VERDICT_REGRESSED, "outside baseline spread with non-overlapping ranges"

    return MetricComparison(
        metric=metric,
        baseline_mean=round(base_mean, 4),
        candidate_mean=round(cand_mean, 4),
        delta=round(delta, 4),
        baseline_spread=round(spread, 4),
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


def _run_warnings(baseline: EvalRunReport, candidate: EvalRunReport) -> list[str]:
    warnings: list[str] = []
    if baseline.mode != candidate.mode:
        warnings.append(f"Run modes differ: baseline={baseline.mode!r}, candidate={candidate.mode!r}.")
    if (baseline.settings.model_provider, baseline.settings.model_id) != (
        candidate.settings.model_provider,
        candidate.settings.model_id,
    ):
        warnings.append(
            f"Models differ: baseline={baseline.settings.model_provider}/{baseline.settings.model_id}, "
            f"candidate={candidate.settings.model_provider}/{candidate.settings.model_id}."
        )
    base_s, cand_s = baseline.settings.model_dump(), candidate.settings.model_dump()
    diffs = [
        f"{k} ({base_s[k]!r} vs {cand_s[k]!r})"
        for k in base_s
        if k not in {"model_provider", "model_id"} and base_s[k] != cand_s[k]
    ]
    if diffs:
        warnings.append("Settings differ: " + ", ".join(diffs) + ".")
    if baseline.task_suite_version != candidate.task_suite_version:
        warnings.append(
            f"Task suite versions differ: baseline={baseline.task_suite_version!r}, "
            f"candidate={candidate.task_suite_version!r}."
        )
    dirty_sides = [
        side for side, dirty in (("baseline", baseline.git_dirty), ("candidate", candidate.git_dirty)) if dirty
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


def _task_warnings(
    matched_tasks: Sequence[str],
    only_in_baseline: Sequence[str],
    only_in_candidate: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]],
    cand_by_task: dict[str, list[TaskAttemptResult]],
) -> list[str]:
    warnings: list[str] = []
    for tid in matched_tasks:
        if base_by_task[tid][0].task_version != cand_by_task[tid][0].task_version:
            warnings.append(
                f"Task {tid!r} version differs: "
                f"baseline={base_by_task[tid][0].task_version!r}, candidate={cand_by_task[tid][0].task_version!r}."
            )
        if base_by_task[tid][0].agent_type != cand_by_task[tid][0].agent_type:
            warnings.append(
                f"Task {tid!r} agent_type differs: "
                f"baseline={base_by_task[tid][0].agent_type!r}, candidate={cand_by_task[tid][0].agent_type!r}."
            )
        problem = _incomparable_verdict(base_by_task[tid], cand_by_task[tid])
        if problem is not None:
            warnings.append(f"Task {tid!r} is {problem}.")
    if only_in_baseline:
        warnings.append("Tasks only in baseline (excluded from overall): " + ", ".join(only_in_baseline) + ".")
    if only_in_candidate:
        warnings.append("Tasks only in candidate (excluded from overall): " + ", ".join(only_in_candidate) + ".")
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
    return _run_warnings(baseline, candidate) + _task_warnings(
        matched_tasks, only_in_baseline, only_in_candidate, base_by_task, cand_by_task
    )


def _build_chance_note(matched_count: int, base_repeats: int, cand_repeats: int) -> str:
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
    note = (
        f"With {base_repeats} vs {cand_repeats} repeats across {matched_count} matched task(s), "
        f"numeric metrics require non-overlapping ranges (<= {non_overlap_prob * 100:.1f}% by chance "
        f"per metric per task, ~{expected_false:.1f} chance flag(s) across the suite). "
        f"Overall completion requires non-overlapping per-repeat rates; per-task completion requires "
        f"two-sided Fisher exact p <= {FISHER_ALPHA:.1f} (at 3 repeats, only 3/3 vs 0/3 qualifies)."
    )
    if min(base_repeats, cand_repeats) < RECOMMENDED_REPEATS:
        return f"{note} Recommend {RECOMMENDED_REPEATS} or more repeats before making a tuning decision."
    return note


def _compare_task_group(
    task_id: str,
    base_attempts: Sequence[TaskAttemptResult],
    cand_attempts: Sequence[TaskAttemptResult],
) -> TaskComparison:
    incomparable = _incomparable_verdict(base_attempts, cand_attempts)
    completion = _compare_completion(
        baseline_passed=sum(1 for item in base_attempts if item.passed),
        baseline_total=len(base_attempts),
        candidate_passed=sum(1 for item in cand_attempts if item.passed),
        candidate_total=len(cand_attempts),
        baseline_repeat_rates=[1.0 if item.passed else 0.0 for item in base_attempts],
        candidate_repeat_rates=[1.0 if item.passed else 0.0 for item in cand_attempts],
        is_overall=False,
        incomparable=incomparable,
    )
    metrics = {
        name: _compare_numeric_metric(
            name,
            direction,
            [_metric_value(item, name) for item in base_attempts],
            [_metric_value(item, name) for item in cand_attempts],
            completion_delta=completion.delta,
            incomparable=incomparable,
        )
        for name, direction, _prec in _NUMERIC_METRICS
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
    base_n = min(len(base_by_task[tid]) for tid in matched_tasks)
    cand_n = min(len(cand_by_task[tid]) for tid in matched_tasks)
    if base_n == 0 or cand_n == 0:
        return None

    base_flat = [base_by_task[tid][idx] for idx in range(base_n) for tid in matched_tasks]
    cand_flat = [cand_by_task[tid][idx] for idx in range(cand_n) for tid in matched_tasks]
    incomparable = _incomparable_verdict(base_flat, cand_flat)

    base_rates = [
        sum(1 for tid in matched_tasks if base_by_task[tid][idx].passed) / len(matched_tasks)
        for idx in range(base_n)
    ]
    cand_rates = [
        sum(1 for tid in matched_tasks if cand_by_task[tid][idx].passed) / len(matched_tasks)
        for idx in range(cand_n)
    ]
    completion = _compare_completion(
        baseline_passed=sum(1 for item in base_flat if item.passed),
        baseline_total=len(base_flat),
        candidate_passed=sum(1 for item in cand_flat if item.passed),
        candidate_total=len(cand_flat),
        baseline_repeat_rates=base_rates,
        candidate_repeat_rates=cand_rates,
        is_overall=True,
        incomparable=incomparable,
    )
    metrics = {
        name: _compare_numeric_metric(
            name,
            direction,
            [sum(_metric_value(base_by_task[tid][idx], name) for tid in matched_tasks) for idx in range(base_n)],
            [sum(_metric_value(cand_by_task[tid][idx], name) for tid in matched_tasks) for idx in range(cand_n)],
            completion_delta=completion.delta,
            incomparable=incomparable,
        )
        for name, direction, _prec in _NUMERIC_METRICS
    }
    return TaskComparison(
        task_id="overall",
        baseline_repeats=base_n,
        candidate_repeats=cand_n,
        completion=completion,
        metrics=metrics,
    )


def compare_reports(baseline: EvalRunReport, candidate: EvalRunReport) -> ComparisonReport:
    """Compare two evaluation reports per matched task and overall across repeat totals."""

    base_by_task = _group_attempts(baseline)
    cand_by_task = _group_attempts(candidate)

    ordered_base = list(base_by_task.keys())
    matched_tasks = [tid for tid in ordered_base if tid in cand_by_task]
    only_in_baseline = [tid for tid in ordered_base if tid not in cand_by_task]
    only_in_candidate = [tid for tid in cand_by_task if tid not in base_by_task]

    warnings = _collect_warnings(
        baseline, candidate, matched_tasks, only_in_baseline, only_in_candidate, base_by_task, cand_by_task
    )
    task_rows = [_compare_task_group(tid, base_by_task[tid], cand_by_task[tid]) for tid in matched_tasks]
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
    lines = [
        f"{label} (repeats: {row.baseline_repeats} vs {row.candidate_repeats})",
        f"  completion: {comp.counts_label} (delta {comp.delta:+.2%}, spread {comp.baseline_spread:.2%}) -> {comp.verdict}",
    ]
    for name, _direction, prec in _NUMERIC_METRICS:
        m = row.metrics[name]
        lines.append(
            f"  {name}: {m.baseline_mean:.{prec}f} -> {m.candidate_mean:.{prec}f} "
            f"(delta {m.delta:+.{prec}f}, spread {m.baseline_spread:.{prec}f}, "
            f"completion {comp.counts_label}) -> {m.verdict}"
        )
    return lines


def format_comparison_text(report: ComparisonReport) -> str:
    """Format a comparison report as plain text for terminal output."""

    lines = [
        f"Baseline commit: {report.baseline_commit}" + (" (dirty)" if report.baseline_dirty else ""),
        f"Candidate commit: {report.candidate_commit}" + (" (dirty)" if report.candidate_dirty else ""),
        f"Matched tasks: {len(report.matched_tasks)}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in report.warnings)
    lines.append(f"Note: {report.chance_note}")

    if report.overall is not None:
        lines.append("")
        lines.extend(_format_row_lines("Overall (matched repeat totals)", report.overall))
    for task_row in report.tasks:
        lines.append("")
        lines.extend(_format_row_lines(f"Task: {task_row.task_id}", task_row))
    return "\n".join(lines) + "\n"
