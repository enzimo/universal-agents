"""Tests for the agent evaluation runner (schema, redaction, and comparison)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.evals.compare import (
    VERDICT_CHANGED,
    VERDICT_CHANGED_COMPLETION_FELL,
    VERDICT_CHANGED_COMPLETION_ROSE,
    VERDICT_IMPROVED,
    VERDICT_NO_DIFFERENCE,
    VERDICT_REGRESSED,
    baseline_spread,
    compare_reports,
    fisher_exact_two_sided,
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
    EvalRunReport,
    SettingsSnapshot,
    TaskAttemptResult,
    format_exception_failure_reason,
    load_report,
    save_report,
)


def _make_settings(**overrides: Any) -> SettingsSnapshot:
    base: dict[str, Any] = {
        "model_provider": "openai",
        "model_id": "test-model-v1",
        "litellm_api_mode": "responses",
        "reasoning_effort": "medium",
        "disable_reasoning": False,
        "supports_image_input": True,
        "max_output_tokens": 1024,
        "default_agent_type": "CodeWritingAgent",
        "tool_presentation": "full_definitions",
        "authorization_enabled": False,
        "max_tool_calls": 12,
        "max_model_calls": 30,
    }
    base.update(overrides)
    return SettingsSnapshot(**base)


def _make_attempt(
    task_id: str,
    repeat_index: int,
    *,
    passed: bool = True,
    outcome: str | None = None,
    input_tokens: int = 1000,
    cached_tokens: int = 200,
    output_tokens: int = 150,
    model_calls: int = 2,
    tool_calls: int = 2,
    repeated_identical_calls: int = 0,
    seconds: float = 1.25,
    task_version: str = "1.0.0",
    agent_type: str = "CodeWritingAgent",
    failure_reasons: list[str] | None = None,
) -> TaskAttemptResult:
    resolved_outcome = outcome or (OUTCOME_PASSED if passed else OUTCOME_FAILED)
    resolved_passed = resolved_outcome == OUTCOME_PASSED
    return TaskAttemptResult(
        task_id=task_id,
        task_version=task_version,
        agent_type=agent_type,
        repeat_index=repeat_index,
        outcome=resolved_outcome,
        passed=resolved_passed,
        failure_reasons=failure_reasons or ([] if resolved_passed else ["wrong answer"]),
        input_tokens=input_tokens,
        cached_tokens=min(cached_tokens, input_tokens),
        output_tokens=output_tokens,
        model_calls=model_calls,
        tool_calls=tool_calls,
        repeated_identical_calls=repeated_identical_calls,
        seconds=seconds,
    )


def _make_report(
    attempts: list[TaskAttemptResult],
    *,
    mode: str = MODE_LIVE,
    repeats: int = 3,
    git_commit: str = "abc123def456",
    git_dirty: bool | None = False,
    task_suite_version: str = "1.0.0",
    stopped_by_call_limit: bool = False,
    settings: SettingsSnapshot | None = None,
) -> EvalRunReport:
    selected = list(dict.fromkeys(item.task_id for item in attempts))
    return EvalRunReport(
        schema_version=SCHEMA_VERSION,
        mode=mode,
        git_commit=git_commit,
        git_dirty=git_dirty,
        task_suite_version=task_suite_version,
        repeats=repeats,
        selected_tasks=selected,
        stopped_by_call_limit=stopped_by_call_limit,
        settings=settings or _make_settings(),
        attempts=attempts,
    )


# -- Schema and redaction tests -----------------------------------------------------------------


def test_save_and_load_report_redacts_hosts_bearer_tokens_secrets_and_personal_details(
    tmp_path: Path,
) -> None:
    planted_env_secret = "custom-eval-secret-token-998877"
    planted_api_key = "sk-evaltestsecret0123456789abcdef"
    planted_bearer = "abcdefghijklmnop1234567890"
    planted_assigned = "abcd1234efgh5678"
    planted_host = "llm.private.example"
    planted_ip = "192.168.1.20"
    planted_db = "postgresql://u:secretpw@db.example/x"
    planted_email = "alice@example.com"
    planted_intl_phone = "+1-555-0199"
    planted_us_phone = "(555) 123-4567"
    planted_home = "/home/alice/private-notes/secret.txt"
    planted_url = "https://litellm.corp.example:8443/v1/chat/completions"

    report = _make_report(
        [
            _make_attempt(
                "read_large_file_slice",
                1,
                passed=False,
                failure_reasons=[
                    f"Cannot connect to host {planted_host}:443",
                    f"Authorization: Bearer {planted_bearer}",
                    f"api_key={planted_assigned} key={planted_api_key} custom={planted_env_secret}",
                    f"{planted_db} and {planted_ip}:4000 via {planted_url}",
                    f"contact {planted_email} or {planted_intl_phone} or {planted_us_phone} at {planted_home}",
                ],
            )
        ],
        mode=MODE_REPLAY,
        repeats=1,
        git_dirty=True,
    )

    out_path = tmp_path / "results" / "run.json"
    save_report(report, out_path, extra_secrets=[planted_env_secret])

    raw_text = out_path.read_text(encoding="utf-8")
    for sensitive in (
        planted_env_secret,
        planted_api_key,
        planted_bearer,
        planted_assigned,
        planted_host,
        planted_ip,
        "secretpw",
        "db.example",
        planted_email,
        planted_intl_phone,
        planted_us_phone,
        planted_home,
        "litellm.corp.example",
    ):
        assert sensitive not in raw_text, f"Leaked {sensitive!r} in saved report"

    loaded = load_report(out_path)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.git_dirty is True
    assert "[REDACTED_HOST]" in loaded.attempts[0].failure_reasons[0]
    assert loaded.attempts[0].failure_reasons[1] == "Authorization: Bearer [REDACTED]"


def test_format_exception_failure_reason_omits_exception_message() -> None:
    exc = ConnectionError("Cannot connect to host llm.private.example:443 Bearer secret1234567890")
    reason = format_exception_failure_reason(exc, label="model_error")
    assert reason == "model_error: ConnectionError"
    assert "llm.private.example" not in reason
    assert "secret1234567890" not in reason


def test_settings_snapshot_forbids_extra_and_cached_cannot_exceed_input() -> None:
    with pytest.raises(ValidationError):
        SettingsSnapshot(
            model_provider="litellm",
            model_id="gpt-4.1-mini",
            litellm_api_base="https://private-proxy.internal.example/v1",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError, match="cached_tokens"):
        TaskAttemptResult(
            task_id="t",
            task_version="1.0.0",
            agent_type="CodeWritingAgent",
            repeat_index=1,
            outcome=OUTCOME_PASSED,
            passed=True,
            input_tokens=500,
            cached_tokens=600,
            output_tokens=100,
        )


def test_load_report_rejects_unsupported_schema_version(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_report(bad_path)


# -- Comparison engine tests --------------------------------------------------------------------


def test_compare_requires_three_repeats_and_respects_spread_and_non_overlap() -> None:
    baseline = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=900, cached_tokens=0, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=1000, cached_tokens=0, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=1100, cached_tokens=0, output_tokens=0),
        ]
    )
    two_repeats = _make_report(
        [_make_attempt("task_a", r, input_tokens=400, cached_tokens=0, output_tokens=0) for r in (1, 2)],
        repeats=2,
    )
    assert compare_reports(baseline, two_repeats).tasks[0].metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE

    overlapping = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=700, cached_tokens=0, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=900, cached_tokens=0, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=950, cached_tokens=0, output_tokens=0),
        ]
    )
    assert compare_reports(baseline, overlapping).tasks[0].metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE

    clean = _make_report(
        [
            _make_attempt("task_a", 1, input_tokens=680, cached_tokens=500, output_tokens=0),
            _make_attempt("task_a", 2, input_tokens=700, cached_tokens=500, output_tokens=0),
            _make_attempt("task_a", 3, input_tokens=720, cached_tokens=500, output_tokens=0),
        ]
    )
    clean_comp = compare_reports(baseline, clean)
    assert clean_comp.tasks[0].metrics["total_tokens"].verdict == VERDICT_IMPROVED
    assert clean_comp.tasks[0].metrics["cached_tokens"].verdict == VERDICT_CHANGED
    assert "cached_tokens:" in format_comparison_text(clean_comp)
    assert baseline_spread([900.0, 1000.0, 1100.0]) == pytest.approx(100.0)


def test_compare_completion_fisher_exact_overall_overlap_and_completion_shift_labels() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, passed=True, input_tokens=1000, output_tokens=0) for r in (1, 2, 3)]
    )
    # 3/3 -> 1/3 at 3 repeats has Fisher exact p=0.40 > 0.10 -> 'no difference shown',
    # and lower tokens when completion fell is NOT called 'improved'.
    assert fisher_exact_two_sided(3, 0, 1, 2) == pytest.approx(0.4)
    two_fail = _make_report(
        [
            _make_attempt("task_a", 1, passed=True, input_tokens=500, output_tokens=0),
            _make_attempt("task_a", 2, passed=False, input_tokens=500, output_tokens=0),
            _make_attempt("task_a", 3, passed=False, input_tokens=500, output_tokens=0),
        ]
    )
    comp_two = compare_reports(baseline, two_fail)
    assert comp_two.tasks[0].completion.counts_label == "3/3 to 1/3"
    assert comp_two.tasks[0].completion.verdict == VERDICT_NO_DIFFERENCE
    assert comp_two.tasks[0].metrics["total_tokens"].verdict == VERDICT_CHANGED_COMPLETION_FELL

    # 3/3 -> 0/3 has Fisher exact p=0.10 <= 0.10 -> 'regressed'.
    assert fisher_exact_two_sided(3, 0, 0, 3) == pytest.approx(0.1)
    all_fail = _make_report(
        [_make_attempt("task_a", r, passed=False, input_tokens=500, output_tokens=0) for r in (1, 2, 3)]
    )
    comp_all_fail = compare_reports(baseline, all_fail)
    assert comp_all_fail.tasks[0].completion.verdict == VERDICT_REGRESSED

    # Reverse: 0/3 at 500 tokens -> 3/3 at 2000 tokens: completion improved, tokens 'changed (completion rose)'.
    comp_rose = compare_reports(
        all_fail,
        _make_report(
            [_make_attempt("task_a", r, passed=True, input_tokens=2000, output_tokens=0) for r in (1, 2, 3)]
        ),
    )
    assert comp_rose.tasks[0].completion.verdict == VERDICT_IMPROVED
    assert comp_rose.tasks[0].metrics["total_tokens"].verdict == VERDICT_CHANGED_COMPLETION_ROSE

    # Overall 36/36 -> 34/36 across 12 tasks x 3 repeats with one 12/12 repeat overlaps [1.0, 1.0, 1.0].
    base_12 = [_make_attempt(f"t{i}", r, passed=True) for i in range(12) for r in (1, 2, 3)]
    cand_12 = [
        _make_attempt(f"t{i}", r, passed=not (i == 0 and r in (1, 2)))
        for i in range(12)
        for r in (1, 2, 3)
    ]
    overall_comp = compare_reports(_make_report(base_12), _make_report(cand_12))
    assert overall_comp.overall is not None
    assert overall_comp.overall.completion.counts_label == "36/36 to 34/36"
    assert overall_comp.overall.completion.verdict == VERDICT_NO_DIFFERENCE
    assert "Fisher exact" in overall_comp.chance_note


def test_compare_marks_error_and_budget_exceeded_not_comparable() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, passed=True, input_tokens=1000, output_tokens=0) for r in (1, 2, 3)]
    )
    errored = _make_report(
        [
            _make_attempt("task_a", r, outcome=OUTCOME_ERROR, input_tokens=0, output_tokens=0)
            for r in (1, 2, 3)
        ]
    )
    comp_err = compare_reports(baseline, errored)
    expected = "not comparable: 3 candidate attempts ended in an error"
    assert comp_err.tasks[0].completion.verdict == expected
    assert comp_err.tasks[0].metrics["total_tokens"].verdict == expected
    assert comp_err.overall is not None
    assert comp_err.overall.completion.verdict == expected
    assert any("ended in an error" in w for w in comp_err.warnings)

    budget_hit = _make_report(
        [
            _make_attempt("task_a", 1, outcome=OUTCOME_BUDGET_EXCEEDED, input_tokens=400, output_tokens=0),
            _make_attempt("task_a", 2, passed=True, input_tokens=1000, output_tokens=0),
            _make_attempt("task_a", 3, passed=True, input_tokens=1000, output_tokens=0),
        ]
    )
    comp_budget = compare_reports(baseline, budget_hit)
    assert comp_budget.tasks[0].completion.verdict == "not comparable: 1 candidate attempt hit the call limit"
    assert comp_budget.tasks[0].metrics["total_tokens"].verdict == "not comparable: 1 candidate attempt hit the call limit"


def test_compare_overall_uses_repeat_totals_over_mixed_task_sizes_and_excludes_unmatched() -> None:
    sizes = {"tiny": 200, "small": 800, "medium": 3_000, "large": 12_000, "xlarge": 30_000, "huge": 50_000}
    noise = (0.98, 1.00, 1.02)
    base_attempts = [
        _make_attempt(tid, idx, input_tokens=int(tok * mult), cached_tokens=0, output_tokens=0)
        for tid, tok in sizes.items()
        for idx, mult in enumerate(noise, start=1)
    ] + [_make_attempt("only_base", idx, input_tokens=99_000, output_tokens=0) for idx in (1, 2, 3)]
    cand_attempts = [
        _make_attempt(tid, idx, input_tokens=int(tok * 0.70 * mult), cached_tokens=0, output_tokens=0)
        for tid, tok in sizes.items()
        for idx, mult in enumerate(noise, start=1)
    ] + [_make_attempt("only_cand", idx, input_tokens=100, output_tokens=0) for idx in (1, 2, 3)]

    comp = compare_reports(_make_report(base_attempts), _make_report(cand_attempts))
    assert comp.only_in_baseline == ["only_base"]
    assert comp.only_in_candidate == ["only_cand"]
    assert comp.overall is not None
    assert comp.overall.metrics["total_tokens"].verdict == VERDICT_IMPROVED
    assert comp.overall.metrics["total_tokens"].baseline_spread < 3_000


def test_compare_warns_on_mismatched_settings_model_versions_and_dirty_checkout() -> None:
    baseline = _make_report(
        [_make_attempt("task_a", r, task_version="1.0.0", agent_type="CodeWritingAgent") for r in (1, 2, 3)],
        mode=MODE_LIVE,
        git_dirty=True,
        task_suite_version="1.0.0",
        settings=_make_settings(model_id="model-a", tool_presentation="full_definitions"),
    )
    candidate = _make_report(
        [_make_attempt("task_a", r, task_version="1.1.0", agent_type="TeamArchitect") for r in (1, 2, 3)],
        mode=MODE_REPLAY,
        git_dirty=False,
        task_suite_version="1.1.0",
        stopped_by_call_limit=True,
        settings=_make_settings(model_id="model-b", tool_presentation="index"),
    )
    joined = "\n".join(compare_reports(baseline, candidate).warnings)
    for expected in (
        "Run modes differ",
        "Models differ",
        "tool_presentation",
        "Task suite versions differ",
        "version differs",
        "agent_type differs",
        "Uncommitted changes",
        "model-call limit",
    ):
        assert expected in joined


def test_compare_seeded_null_distribution_numeric_and_completion() -> None:
    rng = random.Random(20270101)
    numeric_trials = 200
    num_flag_3 = 0
    num_flag_5 = 0
    for _ in range(numeric_trials):
        b3 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), cached_tokens=0, output_tokens=0) for r in range(1, 4)]
        c3 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), cached_tokens=0, output_tokens=0) for r in range(1, 4)]
        if compare_reports(_make_report(b3, repeats=3), _make_report(c3, repeats=3)).tasks[0].metrics["total_tokens"].verdict != VERDICT_NO_DIFFERENCE:
            num_flag_3 += 1
        b5 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), cached_tokens=0, output_tokens=0) for r in range(1, 6)]
        c5 = [_make_attempt("t", r, input_tokens=max(1, int(rng.gauss(1000, 50))), cached_tokens=0, output_tokens=0) for r in range(1, 6)]
        if compare_reports(_make_report(b5, repeats=5), _make_report(c5, repeats=5)).tasks[0].metrics["total_tokens"].verdict != VERDICT_NO_DIFFERENCE:
            num_flag_5 += 1
    assert num_flag_3 / numeric_trials <= 0.14
    assert num_flag_5 / numeric_trials <= 0.03

    # 12 tasks at 90% true pass rate: low false-flag rates at both 3 and 10 repeats.
    comp_trials = 200
    for repeats, max_overall, max_any_task in ((3, 0.10, 0.08), (10, 0.05, 0.18)):
        overall_flags = 0
        any_task_flags = 0
        for _ in range(comp_trials):
            base = [
                _make_attempt(f"t{i}", r, passed=(rng.random() < 0.90))
                for i in range(12)
                for r in range(1, repeats + 1)
            ]
            cand = [
                _make_attempt(f"t{i}", r, passed=(rng.random() < 0.90))
                for i in range(12)
                for r in range(1, repeats + 1)
            ]
            res = compare_reports(_make_report(base, repeats=repeats), _make_report(cand, repeats=repeats))
            assert res.overall is not None
            if res.overall.completion.verdict != VERDICT_NO_DIFFERENCE:
                overall_flags += 1
            if any(row.completion.verdict != VERDICT_NO_DIFFERENCE for row in res.tasks):
                any_task_flags += 1
        assert overall_flags / comp_trials <= max_overall
        assert any_task_flags / comp_trials <= max_any_task
