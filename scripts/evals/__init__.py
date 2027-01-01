"""Small agent evaluation runner modules.

Checkpoint 1 exports the versioned result schema, redaction helpers, and
spread-aware report comparison utilities. Later checkpoints add the real-agent
turn harness, built-in tasks, and run orchestrator.
"""

from __future__ import annotations

from scripts.evals.compare import (
    MIN_REPEATS_FOR_DECISION,
    RECOMMENDED_REPEATS,
    VERDICT_CHANGED,
    VERDICT_IMPROVED,
    VERDICT_NO_DIFFERENCE,
    VERDICT_REGRESSED,
    ComparisonReport,
    CompletionComparison,
    MetricComparison,
    TaskComparison,
    baseline_spread,
    compare_reports,
    format_comparison_text,
)
from scripts.evals.schema import (
    MODE_LIVE,
    MODE_REPLAY,
    OUTCOME_BUDGET_EXCEEDED,
    OUTCOME_ERROR,
    OUTCOME_FAILED,
    OUTCOME_PASSED,
    SCHEMA_VERSION,
    TASK_SUITE_VERSION,
    EvalRunReport,
    SettingsSnapshot,
    TaskAttemptResult,
    detect_git_state,
    load_report,
    sanitize_report,
    sanitize_text,
    save_report,
)

__all__ = [
    "ComparisonReport",
    "CompletionComparison",
    "EvalRunReport",
    "MIN_REPEATS_FOR_DECISION",
    "MODE_LIVE",
    "MODE_REPLAY",
    "MetricComparison",
    "OUTCOME_BUDGET_EXCEEDED",
    "OUTCOME_ERROR",
    "OUTCOME_FAILED",
    "OUTCOME_PASSED",
    "RECOMMENDED_REPEATS",
    "SCHEMA_VERSION",
    "SettingsSnapshot",
    "TASK_SUITE_VERSION",
    "TaskAttemptResult",
    "TaskComparison",
    "VERDICT_CHANGED",
    "VERDICT_IMPROVED",
    "VERDICT_NO_DIFFERENCE",
    "VERDICT_REGRESSED",
    "baseline_spread",
    "compare_reports",
    "detect_git_state",
    "format_comparison_text",
    "load_report",
    "sanitize_report",
    "sanitize_text",
    "save_report",
]
