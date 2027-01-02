"""Spread-aware comparison of two agent evaluation result files.

Decision rules (single source of truth):
- Incomparability: any ``error`` or ``budget_exceeded`` attempt marks its task and overall ``not comparable``
  (never dropped). Unfinished repeats, incomplete runs, or early call-limit stops also mark overall ``not comparable``
  while unaffected per-task rows still report verdicts.
- Minimum repeats: >= ``MIN_REPEATS_FOR_DECISION`` (3) per side (``RECOMMENDED_REPEATS = 5``).
- Per-task completion: >= 3 repeats/side, ``|delta| * min(n_b, n_c) > 1``, two-sided Fisher exact ``p <= 0.10``
  (no continuous spread gate on binary 0/1 outcomes).
- Overall completion & numeric metrics: >= 3 repeats/side, ``|delta| > baseline_spread``, non-overlapping ranges
  (overall completion also requires ``|delta| * min(n_b, n_c) > 1``; ``seconds`` also requires
  ``|delta| >= max(MIN_SECONDS_ABS_DELTA, MIN_SECONDS_REL_DELTA * |baseline_mean|)`` so sub-250 ms or <5% timing
  jitter is reported as ``no difference shown``).
- Provider retries: when ``failed_model_calls > 0``, ``model_calls`` and ``seconds`` are ``not comparable`` and warned;
  when a failed or empty call also consumed tokens (``failed_model_call_tokens > 0``), ``total_tokens`` and
  ``cached_tokens`` are ``not comparable`` too.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import statistics

from scripts.evals.schema import OUTCOME_BUDGET_EXCEEDED, OUTCOME_ERROR, EvalRunReport, TaskAttemptResult

MIN_REPEATS_FOR_DECISION = 3
RECOMMENDED_REPEATS = 5
FISHER_ALPHA = 0.10
MIN_SECONDS_ABS_DELTA = 0.25
MIN_SECONDS_REL_DELTA = 0.05

VERDICT_NO_DIFFERENCE = "no difference shown"
VERDICT_IMPROVED = "improved"
VERDICT_REGRESSED = "regressed"
VERDICT_CHANGED = "changed"
VERDICT_CHANGED_COMPLETION_FELL = "changed (completion fell)"
VERDICT_CHANGED_COMPLETION_ROSE = "changed (completion rose)"

_NUMERIC_METRICS: tuple[tuple[str, str, int], ...] = (
    ("total_tokens", "lower", 1), ("cached_tokens", "neutral", 1), ("model_calls", "lower", 2),
    ("tool_calls", "lower", 2), ("repeated_identical_calls", "lower", 2), ("seconds", "lower", 3),
)
_RETRY_AFFECTED_METRICS = frozenset({"model_calls", "seconds"})
_RETRY_TOKEN_METRICS = frozenset({"total_tokens", "cached_tokens"})


@dataclass(frozen=True)
class CompletionComparison:
    baseline_passed: int
    baseline_total: int
    candidate_passed: int
    candidate_total: int
    delta: float
    baseline_spread: float
    verdict: str
    counts_label: str


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    baseline_spread: float
    verdict: str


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
    return max(max(abs(v - mean) for v in samples), statistics.stdev(samples))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for a 2x2 table ``[[a, b], [c, d]]``."""
    row1, row2 = a + b, c + d
    col1, total = a + c, row1 + row2
    if total == 0 or row1 == 0 or row2 == 0:
        return 1.0
    denom, lo, hi = math.comb(total, col1), max(0, col1 - row2), min(row1, col1)
    cutoff = (math.comb(row1, a) * math.comb(row2, col1 - a) / denom) * (1.0 + 1e-12)
    probs = (math.comb(row1, x) * math.comb(row2, col1 - x) / denom for x in range(lo, hi + 1))
    return min(1.0, sum(p for p in probs if p <= cutoff))


def _ranges_overlap(baseline: Sequence[float], candidate: Sequence[float]) -> bool:
    return not (max(candidate) < min(baseline) or min(candidate) > max(baseline))


def _attempt_problem_parts(side: str, attempts: Sequence[TaskAttemptResult]) -> list[str]:
    parts: list[str] = []
    if errors := sum(1 for item in attempts if item.outcome == OUTCOME_ERROR):
        parts.append(f"{errors} {side} {'attempt' if errors == 1 else 'attempts'} ended in an error")
    if budgets := sum(1 for item in attempts if item.outcome == OUTCOME_BUDGET_EXCEEDED):
        parts.append(f"{budgets} {side} {'attempt' if budgets == 1 else 'attempts'} hit the call limit")
    return parts


def _incomparable_verdict(base: Sequence[TaskAttemptResult], cand: Sequence[TaskAttemptResult]) -> str | None:
    parts = _attempt_problem_parts("baseline", base) + _attempt_problem_parts("candidate", cand)
    return "not comparable: " + "; ".join(parts) if parts else None


def _retry_incomparable_verdict(base: Sequence[TaskAttemptResult], cand: Sequence[TaskAttemptResult]) -> str | None:
    parts = [
        f"{failed} failed {side} model {'call' if failed == 1 else 'calls'} triggered retries"
        for side, attempts in (("baseline", base), ("candidate", cand))
        if (failed := sum(int(item.failed_model_calls) for item in attempts))
    ]
    return "not comparable: " + "; ".join(parts) if parts else None


def _retry_affected_metrics(base: Sequence[TaskAttemptResult], cand: Sequence[TaskAttemptResult]) -> frozenset[str]:
    if any(int(item.failed_model_call_tokens) > 0 for item in (*base, *cand)):
        return _RETRY_AFFECTED_METRICS | _RETRY_TOKEN_METRICS
    return _RETRY_AFFECTED_METRICS


def _overall_incomparable_verdict(
    baseline: EvalRunReport, candidate: EvalRunReport, matched_tasks: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]], cand_by_task: dict[str, list[TaskAttemptResult]],
) -> str | None:
    parts: list[str] = []
    for side, report, by_task in (("baseline", baseline, base_by_task), ("candidate", candidate, cand_by_task)):
        all_attempts = [attempt for tid in matched_tasks for attempt in by_task[tid]]
        side_parts = _attempt_problem_parts(side, all_attempts)
        parts.extend(side_parts)
        counts = [len(by_task[tid]) for tid in matched_tasks]
        if counts and min(counts) != max(counts):
            parts.append(f"{side} has an unfinished repeat ({min(counts)}-{max(counts)} attempts per task)")
        if report.stopped_by_call_limit and not any("call limit" in p for p in side_parts):
            parts.append(f"{side} stopped early at the call limit")
        expected_total = report.repeats * len(report.selected_tasks) if report.selected_tasks else 0
        if expected_total and len(report.attempts) < expected_total and not report.stopped_by_call_limit and min(counts) == max(counts):
            parts.append(f"{side} run is incomplete ({len(report.attempts)}/{expected_total} attempts)")
    return "not comparable: " + "; ".join(parts) if parts else None


def _compare_completion(
    *, baseline_passed: int, baseline_total: int, candidate_passed: int, candidate_total: int,
    baseline_rates: Sequence[float], candidate_rates: Sequence[float], is_overall: bool, incomparable: str | None,
) -> CompletionComparison:
    base_rate = baseline_passed / baseline_total if baseline_total else 0.0
    cand_rate = candidate_passed / candidate_total if candidate_total else 0.0
    delta, spread = cand_rate - base_rate, baseline_spread(baseline_rates)

    if incomparable is not None:
        verdict = incomparable
    elif (
        len(baseline_rates) < MIN_REPEATS_FOR_DECISION
        or len(candidate_rates) < MIN_REPEATS_FOR_DECISION
        or abs(delta) * min(baseline_total, candidate_total) <= 1.0 + 1e-9
    ):
        verdict = VERDICT_NO_DIFFERENCE
    elif is_overall:
        verdict = (
            VERDICT_NO_DIFFERENCE
            if abs(delta) <= spread or _ranges_overlap(baseline_rates, candidate_rates)
            else (VERDICT_IMPROVED if delta > 0 else VERDICT_REGRESSED)
        )
    else:
        p_val = fisher_exact_two_sided(baseline_passed, baseline_total - baseline_passed, candidate_passed, candidate_total - candidate_passed)
        verdict = VERDICT_NO_DIFFERENCE if p_val > FISHER_ALPHA + 1e-12 else (VERDICT_IMPROVED if delta > 0 else VERDICT_REGRESSED)

    return CompletionComparison(
        baseline_passed, baseline_total, candidate_passed, candidate_total,
        round(delta, 4), round(spread, 4), verdict, f"{baseline_passed}/{baseline_total} to {candidate_passed}/{candidate_total}",
    )


def _compare_numeric_metric(
    metric: str, direction: str, baseline: Sequence[float], candidate: Sequence[float],
    *, completion_delta: float, incomparable: str | None,
) -> MetricComparison:
    base_mean = statistics.fmean(baseline) if baseline else 0.0
    cand_mean = statistics.fmean(candidate) if candidate else 0.0
    delta, spread = cand_mean - base_mean, baseline_spread(baseline)
    min_delta = max(MIN_SECONDS_ABS_DELTA, MIN_SECONDS_REL_DELTA * abs(base_mean)) if metric == "seconds" else 0.0

    if incomparable is not None:
        verdict = incomparable
    elif (
        len(baseline) < MIN_REPEATS_FOR_DECISION
        or len(candidate) < MIN_REPEATS_FOR_DECISION
        or abs(delta) <= spread
        or abs(delta) < min_delta
        or _ranges_overlap(baseline, candidate)
    ):
        verdict = VERDICT_NO_DIFFERENCE
    elif direction != "lower":
        verdict = VERDICT_CHANGED
    elif delta < 0:
        verdict = VERDICT_CHANGED_COMPLETION_FELL if completion_delta < 0 else VERDICT_IMPROVED
    else:
        verdict = VERDICT_CHANGED_COMPLETION_ROSE if completion_delta > 0 else VERDICT_REGRESSED

    return MetricComparison(metric, round(base_mean, 4), round(cand_mean, 4), round(delta, 4), round(spread, 4), verdict)


def _metric_value(attempt: TaskAttemptResult, metric: str) -> float:
    return float(attempt.input_tokens + attempt.output_tokens) if metric == "total_tokens" else float(getattr(attempt, metric))


def _group_attempts(report: EvalRunReport) -> dict[str, list[TaskAttemptResult]]:
    grouped: dict[str, list[TaskAttemptResult]] = defaultdict(list)
    for attempt in report.attempts:
        grouped[attempt.task_id].append(attempt)
    for attempts in grouped.values():
        attempts.sort(key=lambda item: item.repeat_index)
    return dict(grouped)


def _collect_warnings(
    baseline: EvalRunReport, candidate: EvalRunReport, matched_tasks: Sequence[str],
    only_in_baseline: Sequence[str], only_in_candidate: Sequence[str],
    base_by_task: dict[str, list[TaskAttemptResult]], cand_by_task: dict[str, list[TaskAttemptResult]],
) -> list[str]:
    warnings: list[str] = []
    if baseline.mode != candidate.mode:
        warnings.append(f"Run modes differ: baseline={baseline.mode!r}, candidate={candidate.mode!r}.")
    if (baseline.settings.model_provider, baseline.settings.model_id) != (candidate.settings.model_provider, candidate.settings.model_id):
        warnings.append(
            f"Models differ: baseline={baseline.settings.model_provider}/{baseline.settings.model_id}, "
            f"candidate={candidate.settings.model_provider}/{candidate.settings.model_id}."
        )
    base_s, cand_s = baseline.settings.model_dump(), candidate.settings.model_dump()
    diffs = [f"{k} ({base_s[k]!r} vs {cand_s[k]!r})" for k in base_s if k not in {"model_provider", "model_id"} and base_s[k] != cand_s[k]]
    if diffs:
        warnings.append("Settings differ: " + ", ".join(diffs) + ".")
    if baseline.task_suite_version != candidate.task_suite_version:
        warnings.append(f"Task suite versions differ: baseline={baseline.task_suite_version!r}, candidate={candidate.task_suite_version!r}.")
    dirty_sides = [side for side, dirty in (("baseline", baseline.git_dirty), ("candidate", candidate.git_dirty)) if dirty]
    if dirty_sides:
        warnings.append("Uncommitted changes were present when running: " + ", ".join(dirty_sides) + "; commit SHA alone does not uniquely identify the code.")
    if baseline.stopped_by_call_limit or candidate.stopped_by_call_limit:
        warnings.append("At least one run stopped early at its model-call limit.")
    incomplete = [
        side for side, rep in (("baseline", baseline), ("candidate", candidate))
        if rep.selected_tasks and len(rep.attempts) < rep.repeats * len(rep.selected_tasks) and not rep.stopped_by_call_limit
    ]
    if incomplete:
        warnings.append(f"Incomplete run (fewer attempts than repeats * selected_tasks): {', '.join(incomplete)}.")

    for tid in matched_tasks:
        b0, c0 = base_by_task[tid][0], cand_by_task[tid][0]
        if b0.task_version != c0.task_version:
            warnings.append(f"Task {tid!r} version differs: baseline={b0.task_version!r}, candidate={c0.task_version!r}.")
        if b0.agent_type != c0.agent_type:
            warnings.append(f"Task {tid!r} agent_type differs: baseline={b0.agent_type!r}, candidate={c0.agent_type!r}.")
        if (problem := _incomparable_verdict(base_by_task[tid], cand_by_task[tid])) is not None:
            warnings.append(f"Task {tid!r} is {problem}.")
        if (retry_note := _retry_incomparable_verdict(base_by_task[tid], cand_by_task[tid])) is not None:
            affected = "call count, time, and tokens" if _RETRY_TOKEN_METRICS <= _retry_affected_metrics(base_by_task[tid], cand_by_task[tid]) else "call count and time"
            warnings.append(f"Task {tid!r} {affected} are {retry_note}.")
    if only_in_baseline:
        warnings.append("Tasks only in baseline (excluded from overall): " + ", ".join(only_in_baseline) + ".")
    if only_in_candidate:
        warnings.append("Tasks only in candidate (excluded from overall): " + ", ".join(only_in_candidate) + ".")
    return warnings


def _build_chance_note(matched_count: int, base_repeats: int, cand_repeats: int) -> str:
    if matched_count == 0:
        return "No matched tasks to compare."
    if base_repeats < MIN_REPEATS_FOR_DECISION or cand_repeats < MIN_REPEATS_FOR_DECISION:
        return (
            f"At least {MIN_REPEATS_FOR_DECISION} repeats in both files are required before calling a difference real "
            f"(found {base_repeats} vs {cand_repeats}). Use {RECOMMENDED_REPEATS} or more repeats for a decision."
        )
    non_overlap_prob = 2.0 / math.comb(base_repeats + cand_repeats, base_repeats)
    note = (
        f"With {base_repeats} vs {cand_repeats} repeats across {matched_count} matched task(s), "
        f"numeric metrics require non-overlapping ranges (<= {non_overlap_prob * 100:.1f}% by chance "
        f"per metric per task, ~{non_overlap_prob * matched_count:.1f} chance flag(s) across the suite). "
        f"Overall completion requires non-overlapping per-repeat rates; per-task completion requires "
        f"two-sided Fisher exact p <= {FISHER_ALPHA:.1f} (at 3 repeats, only 3/3 vs 0/3 qualifies)."
    )
    if min(base_repeats, cand_repeats) < RECOMMENDED_REPEATS:
        return f"{note} Recommend {RECOMMENDED_REPEATS} or more repeats before making a tuning decision."
    return note


def _compare_task_group(
    task_id: str, base_attempts: Sequence[TaskAttemptResult], cand_attempts: Sequence[TaskAttemptResult]
) -> TaskComparison:
    incomparable = _incomparable_verdict(base_attempts, cand_attempts)
    retry_note = _retry_incomparable_verdict(base_attempts, cand_attempts)
    retry_metrics = _retry_affected_metrics(base_attempts, cand_attempts)
    completion = _compare_completion(
        baseline_passed=sum(1 for x in base_attempts if x.passed), baseline_total=len(base_attempts),
        candidate_passed=sum(1 for x in cand_attempts if x.passed), candidate_total=len(cand_attempts),
        baseline_rates=[1.0 if x.passed else 0.0 for x in base_attempts],
        candidate_rates=[1.0 if x.passed else 0.0 for x in cand_attempts],
        is_overall=False, incomparable=incomparable,
    )
    metrics = {
        name: _compare_numeric_metric(
            name, direction, [_metric_value(x, name) for x in base_attempts], [_metric_value(x, name) for x in cand_attempts],
            completion_delta=completion.delta,
            incomparable=incomparable or (retry_note if name in retry_metrics else None),
        )
        for name, direction, _prec in _NUMERIC_METRICS
    }
    return TaskComparison(task_id, len(base_attempts), len(cand_attempts), completion, metrics)


def _compare_overall(
    baseline: EvalRunReport,
    candidate: EvalRunReport,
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
    base_all = [attempt for tid in matched_tasks for attempt in base_by_task[tid]]
    cand_all = [attempt for tid in matched_tasks for attempt in cand_by_task[tid]]
    incomparable = _overall_incomparable_verdict(baseline, candidate, matched_tasks, base_by_task, cand_by_task)
    retry_note = _retry_incomparable_verdict(base_all, cand_all)
    retry_metrics = _retry_affected_metrics(base_all, cand_all)
    base_rates = [sum(1 for t in matched_tasks if base_by_task[t][i].passed) / len(matched_tasks) for i in range(base_n)]
    cand_rates = [sum(1 for t in matched_tasks if cand_by_task[t][i].passed) / len(matched_tasks) for i in range(cand_n)]
    completion = _compare_completion(
        baseline_passed=sum(1 for x in base_all if x.passed), baseline_total=len(base_all),
        candidate_passed=sum(1 for x in cand_all if x.passed), candidate_total=len(cand_all),
        baseline_rates=base_rates, candidate_rates=cand_rates, is_overall=True, incomparable=incomparable,
    )
    metrics = {
        name: _compare_numeric_metric(
            name, direction,
            [sum(_metric_value(base_by_task[t][i], name) for t in matched_tasks) for i in range(base_n)],
            [sum(_metric_value(cand_by_task[t][i], name) for t in matched_tasks) for i in range(cand_n)],
            completion_delta=completion.delta,
            incomparable=incomparable or (retry_note if name in retry_metrics else None),
        )
        for name, direction, _prec in _NUMERIC_METRICS
    }
    return TaskComparison("overall", base_n, cand_n, completion, metrics)


def compare_reports(baseline: EvalRunReport, candidate: EvalRunReport) -> ComparisonReport:
    """Compare two evaluation reports per matched task and overall across repeat totals."""

    base_by_task, cand_by_task = _group_attempts(baseline), _group_attempts(candidate)
    ordered_base = list(base_by_task)
    matched = [tid for tid in ordered_base if tid in cand_by_task]
    only_base = [tid for tid in ordered_base if tid not in cand_by_task]
    only_cand = [tid for tid in cand_by_task if tid not in base_by_task]
    warnings = _collect_warnings(baseline, candidate, matched, only_base, only_cand, base_by_task, cand_by_task)
    rows = [_compare_task_group(tid, base_by_task[tid], cand_by_task[tid]) for tid in matched]
    overall = _compare_overall(baseline, candidate, matched, base_by_task, cand_by_task)
    note = _build_chance_note(len(matched), overall.baseline_repeats if overall else 0, overall.candidate_repeats if overall else 0)
    return ComparisonReport(
        baseline.git_commit, candidate.git_commit, baseline.git_dirty, candidate.git_dirty,
        matched, only_base, only_cand, warnings, note, overall, rows,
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
            f"(delta {m.delta:+.{prec}f}, spread {m.baseline_spread:.{prec}f}, completion {comp.counts_label}) -> {m.verdict}"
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
        lines.extend(["Warnings:", *(f"  - {w}" for w in report.warnings)])
    lines.append(f"Note: {report.chance_note}")
    if report.overall is not None:
        lines.extend(["", *_format_row_lines("Overall (matched repeat totals)", report.overall)])
    for task_row in report.tasks:
        lines.extend(["", *_format_row_lines(f"Task: {task_row.task_id}", task_row)])
    return "\n".join(lines) + "\n"
