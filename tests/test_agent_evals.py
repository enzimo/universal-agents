"""Tests for the agent evaluation runner (schema, redaction, and comparison)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from custom_agents.conversation_compaction.llm_compactor import clone_model_with_cache_config
from custom_tools.code_sandbox import CodeSandboxStatus
from runtime_settings.code_sandbox_contract import CODE_SANDBOX_OFF, CODE_SANDBOX_REQUIRED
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
from scripts.evals.harness import (
    CallBudget,
    EvalBudgetExceededError,
    EvalToolMetricsHook,
    ScriptedEvalModel,
    ScriptedReply,
    ScriptedStepContext,
    ScriptedToolCall,
    UsageAccumulator,
    extract_tool_results,
    load_live_model_spec,
    meter_model_stream,
    normalize_usage_counts,
    require_code_sandbox,
    run_agent_turn,
    tool_result_text,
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
from ua_kernel.instance_layout import InstanceLayout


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


# -- Real-agent harness, metering, token normalization, and isolation tests ---------------------


def test_harness_runs_real_built_agent_with_definition_prompt_tools_and_message_dependent_reply(
    tmp_path: Path,
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    (layout.agents_dir / "note.txt").write_text("ALPHA_VALUE=4291\n", encoding="utf-8")

    def _answer_from_tool(ctx: ScriptedStepContext) -> ScriptedReply:
        results = extract_tool_results(ctx.messages)
        assert results, "Expected file_read tool result in conversation messages"
        text = tool_result_text(results[-1])
        assert "ALPHA_VALUE=4291" in text
        return ScriptedReply(
            answer="The value is 4291.",
            usage={"inputTokens": 700, "cacheReadInputTokens": 300, "outputTokens": 80, "totalTokens": 780},
        )

    model = ScriptedEvalModel(
        steps=[
            ScriptedReply(
                tool_calls=(ScriptedToolCall("file_read", {"path": "note.txt"}),),
                usage={"inputTokens": 500, "outputTokens": 40, "totalTokens": 540},
            ),
            _answer_from_tool,
        ]
    )
    budget = CallBudget(max_model_calls=5)
    result = run_agent_turn(
        layout=layout,
        agent_type="CodeWritingAgent",
        model=model,
        budget=budget,
        prompt="Read note.txt and report ALPHA_VALUE.",
    )

    assert result.outcome == OUTCOME_PASSED
    assert "4291" in result.answer_text
    assert result.model_calls == 2
    assert result.input_tokens == 1200
    assert result.cached_tokens == 300
    assert result.output_tokens == 120
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "file_read"
    assert result.tool_calls[0].ok is True
    assert result.repeated_identical_calls == 0
    # Verify real checked-in CodeWritingAgent prompt and standard UA tools reached the model (C01).
    assert model.captured_system_prompts
    assert len(model.captured_system_prompts[0]) > 1000
    assert {"file_read", "file_write", "shell"}.issubset(set(model.captured_tool_names[0]))


def test_harness_stream_budget_stops_mid_turn_and_covers_compaction_clones(tmp_path: Path) -> None:
    # 1. Mid-turn budget limit (max_model_calls=1) preserves call 1 tokens and stops before call 2.
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    (layout.agents_dir / "note.txt").write_text("hello\n", encoding="utf-8")

    model = ScriptedEvalModel(
        steps=[
            ScriptedReply(
                tool_calls=(ScriptedToolCall("file_read", {"path": "note.txt"}),),
                usage={"inputTokens": 600, "outputTokens": 50, "totalTokens": 650},
            ),
            ScriptedReply(answer="never reached"),
        ]
    )
    budget = CallBudget(max_model_calls=1)
    result = run_agent_turn(
        layout=layout,
        agent_type="CodeWritingAgent",
        model=model,
        budget=budget,
        prompt="Read note.txt.",
    )
    assert result.outcome == OUTCOME_BUDGET_EXCEEDED
    assert budget.exceeded is True
    assert result.model_calls == 1
    assert result.input_tokens == 600
    assert result.output_tokens == 50

    # 2. Direct model.stream and clone_model_with_cache_config (compaction path) share the meter.
    import asyncio

    direct_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(answer="first", usage={"inputTokens": 300, "outputTokens": 30, "totalTokens": 330}),
            ScriptedReply(answer="second", usage={"inputTokens": 400, "outputTokens": 40, "totalTokens": 440}),
        ]
    )
    direct_budget = CallBudget(max_model_calls=2)
    direct_usage = UsageAccumulator()
    meter_model_stream(direct_model, budget=direct_budget, usage=direct_usage)

    async def _drain(m: Any) -> None:
        async for _ in m.stream(messages=[]):
            pass

    asyncio.run(_drain(direct_model))
    cloned = clone_model_with_cache_config(direct_model, None)
    asyncio.run(_drain(cloned))
    assert direct_budget.model_calls == 2
    assert direct_usage.input_tokens == 700
    assert direct_usage.output_tokens == 70
    with pytest.raises(EvalBudgetExceededError):
        asyncio.run(_drain(cloned))
    assert direct_budget.exceeded is True


def test_tool_metrics_hook_unwraps_call_tool_and_counts_repeated_identical_calls() -> None:
    from types import SimpleNamespace

    hook = EvalToolMetricsHook()
    ok_res = {"status": "success", "content": [{"text": "{}"}]}
    for idx in range(2):
        tu = {
            "toolUseId": f"id_{idx}",
            "name": "call_tool",
            "input": {"name": "file_read", "inputs": {"path": "a.txt", "start_line": 1}},
        }
        hook._before_tool(SimpleNamespace(tool_use=tu))
        hook._after_tool(SimpleNamespace(tool_use=tu, result=ok_res))

    assert [c.tool_name for c in hook.calls] == ["file_read", "file_read"]
    assert all(c.via_call_tool for c in hook.calls)
    assert hook.repeated_identical_calls == 1


def test_anthropic_and_openai_cached_usage_normalize_to_same_total_tokens() -> None:
    # Same 20,000-token prompt: uncached vs 19,500 cached read vs 19,500 cache write.
    anth_uncached = normalize_usage_counts(
        {"inputTokens": 20_000, "outputTokens": 300, "totalTokens": 20_300},
        is_anthropic=True,
    )
    anth_cache_read = normalize_usage_counts(
        {"inputTokens": 500, "cacheReadInputTokens": 19_500, "outputTokens": 300, "totalTokens": 20_300},
        is_anthropic=True,
    )
    anth_cache_write = normalize_usage_counts(
        {"inputTokens": 500, "cacheWriteInputTokens": 19_500, "outputTokens": 300, "totalTokens": 20_300},
        is_anthropic=True,
    )
    openai_cache_read = normalize_usage_counts(
        {"inputTokens": 20_000, "cacheReadInputTokens": 19_500, "outputTokens": 300, "totalTokens": 20_300},
        is_anthropic=False,
    )
    litellm_anth_cache_read = normalize_usage_counts(
        {"inputTokens": 500, "cacheReadInputTokens": 19_500, "outputTokens": 300, "totalTokens": 20_300},
        is_anthropic=False,
    )

    assert anth_uncached == (20_000, 0, 300)
    assert anth_cache_read == (20_000, 19_500, 300)
    assert anth_cache_write == (20_000, 0, 300)
    assert openai_cache_read == (20_000, 19_500, 300)
    assert litellm_anth_cache_read == (20_000, 19_500, 300)

    # Comparing 3 uncached vs 3 warm-cache runs must NOT report a token improvement.
    base = _make_report(
        [_make_attempt("t", r, input_tokens=20_000, cached_tokens=0, output_tokens=300) for r in (1, 2, 3)]
    )
    warm = _make_report(
        [_make_attempt("t", r, input_tokens=20_000, cached_tokens=19_500, output_tokens=300) for r in (1, 2, 3)]
    )
    comp = compare_reports(base, warm)
    assert comp.tasks[0].metrics["total_tokens"].verdict == VERDICT_NO_DIFFERENCE
    assert comp.tasks[0].metrics["cached_tokens"].verdict == VERDICT_CHANGED
    assert "cached_tokens:" in format_comparison_text(comp)


def test_live_config_isolation_sandbox_guard_and_provider_error_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other_instance = tmp_path / "do-not-touch-instance"
    cfg_path = tmp_path / "live_config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "schema_version: 20",
                "llm:",
                "  provider: litellm",
                "  model_id: gpt-4.1-mini",
                "  litellm_api_base: https://llm.private.example:8443/v1",
                "  litellm_api_mode: responses",
                "  max_output_tokens: 512",
                "storage:",
                "  backend: sqlite",
                "  sqlite:",
                f"    path: {other_instance / 'prod.db'}",
                "agent:",
                f"  instance_root: {other_instance}",
                "  tool_presentation: full_definitions",
            ]
        ),
        encoding="utf-8",
    )
    env_path = tmp_path / "live.env"
    env_path.write_text("LITELLM_API_KEY=sk-live-secret-9988776655443322\n", encoding="utf-8")

    # Blank paths fail closed.
    with pytest.raises(ValueError, match="--config"):
        load_live_model_spec("   ")
    with pytest.raises(ValueError, match="--env-file"):
        load_live_model_spec(cfg_path, env_file="  ")

    spec, env_values = load_live_model_spec(cfg_path, env_file=env_path)
    assert spec.provider == "litellm"
    assert spec.model_id == "gpt-4.1-mini"
    assert "sk-live-secret-9988776655443322" in spec.extra_secrets
    assert "llm.private.example" in spec.extra_secrets
    assert env_values["LITELLM_API_KEY"] == "sk-live-secret-9988776655443322"

    # Sandbox guard refuses when off or unavailable.
    with patch(
        "scripts.evals.harness.code_sandbox_status",
        return_value=CodeSandboxStatus(CODE_SANDBOX_OFF, False, 0, "off"),
    ):
        with pytest.raises(RuntimeError, match="code sandbox"):
            require_code_sandbox()
    with patch(
        "scripts.evals.harness.code_sandbox_status",
        return_value=CodeSandboxStatus(CODE_SANDBOX_REQUIRED, False, 0, "no landlock"),
    ):
        with pytest.raises(RuntimeError, match="code sandbox"):
            require_code_sandbox()

    # Pollute shell env with another instance and run a turn whose model raises with host + bearer.
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(other_instance))
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(other_instance / "ws"))
    monkeypatch.setenv("NATS_URL", "nats://prod.internal:4222")

    failing_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(
                error=ConnectionError(
                    "Cannot connect to host llm.private.example:443 "
                    "Authorization: Bearer abcdefghijklmnop1234567890"
                )
            )
        ]
    )
    layout = InstanceLayout.at(tmp_path / "throwaway")
    outcome = run_agent_turn(
        layout=layout,
        agent_type="CodeWritingAgent",
        model=failing_model,
        budget=CallBudget(max_model_calls=3),
        prompt="Say hello.",
    )
    # Shell env restored and other_instance completely untouched.
    assert not other_instance.exists()
    assert outcome.outcome == OUTCOME_ERROR
    assert outcome.failure_reasons == ["model_error: ConnectionError"]

    # Save through save_report and confirm zero host or token leakage.
    out_path = tmp_path / "live_error_report.json"
    report = _make_report(
        [
            TaskAttemptResult(
                task_id="read_large_file_slice",
                task_version="1.0.0",
                agent_type="CodeWritingAgent",
                repeat_index=1,
                outcome=outcome.outcome,
                passed=False,
                failure_reasons=outcome.failure_reasons,
                input_tokens=outcome.input_tokens,
                cached_tokens=outcome.cached_tokens,
                output_tokens=outcome.output_tokens,
                model_calls=outcome.model_calls,
                tool_calls=len(outcome.tool_calls),
                repeated_identical_calls=outcome.repeated_identical_calls,
                seconds=outcome.seconds,
            )
        ],
        mode=MODE_LIVE,
        repeats=1,
        settings=spec.to_settings_snapshot(),
    )
    save_report(report, out_path, extra_secrets=spec.extra_secrets)
    saved_text = out_path.read_text(encoding="utf-8")
    assert "llm.private.example" not in saved_text
    assert "abcdefghijklmnop1234567890" not in saved_text
    assert "sk-live-secret-9988776655443322" not in saved_text
