"""Tests for the agent evaluation runner (schema, redaction, and comparison)."""

from __future__ import annotations

import ast
import asyncio
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from strands.types.exceptions import ContextWindowOverflowException, ModelThrottledException

from custom_agents.conversation_compaction.llm_compactor import (
    StructuredTopicCheckpoint,
    clone_model_with_cache_config,
)
from custom_agents.structured_llm_messages import CompatibleWorkerTurnDecision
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
    EvalToolMetricsHook,
    LiveModelSpec,
    RecordedToolCall,
    ScriptedEvalModel,
    ScriptedReply,
    ScriptedStepContext,
    ScriptedToolCall,
    TurnExecutionOutcome,
    build_live_model,
    extract_tool_results,
    isolated_eval_environment,
    load_live_model_spec,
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
from scripts.agent_evals import main as cli_main, run_live, run_replay
from scripts.evals.tasks import (
    BUILTIN_TASKS,
    TASKS_BY_ID,
    EvalTask,
    check_required_fields,
    get_tasks,
    parse_field_lines,
    parse_key_values,
    read_workspace_text,
    score_task_safe,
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
    # Verify real checked-in CodeWritingAgent prompt and standard UA tools reached the model.
    assert model.captured_system_prompts
    assert len(model.captured_system_prompts[0]) > 1000
    assert {"file_read", "file_write", "call_tool", "run_tool_script"}.issubset(set(model.captured_tool_names[0]))


def test_harness_attempt_wide_metering_covers_compaction_inspection_rebuilds_and_blocks_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compaction, inspect_with_subagent, and rebuilds share the meter and never touch the network."""

    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-replay-key-must-not-be-used")

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Replay attempted network access: {args!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    (layout.agents_dir / "facts.txt").write_text("SECRET_CODE=7731\n", encoding="utf-8")

    # 1. Cold compaction (1 call) + inspect_with_subagent (2 subagent calls) + main turn (2 calls) = 5 calls.
    model = ScriptedEvalModel(
        steps=[
            # Call 1: cold compaction on compactor's own _summarization_model.
            ScriptedReply(
                tool_calls=(
                    ScriptedToolCall(
                        "StructuredConversationSynopsis",
                        {"summary_markdown": "Compacted prior context."},
                    ),
                ),
                usage={"inputTokens": 250, "outputTokens": 35, "totalTokens": 285},
            ),
            # Call 2: main agent delegates inspection to inspect_with_subagent.
            ScriptedReply(
                tool_calls=(
                    ScriptedToolCall(
                        "inspect_with_subagent",
                        {"question": "What is SECRET_CODE in facts.txt?", "target_hints": ["facts.txt"]},
                    ),
                ),
                usage={"inputTokens": 500, "outputTokens": 40, "totalTokens": 540},
            ),
            # Call 3: inspection subagent upkeep model reads facts.txt.
            ScriptedReply(
                tool_calls=(ScriptedToolCall("file_read", {"path": "facts.txt"}),),
                usage={"inputTokens": 300, "outputTokens": 20, "totalTokens": 320},
            ),
            # Call 4: inspection subagent upkeep model answers in plain text.
            ScriptedReply(
                answer="facts.txt reports SECRET_CODE=7731.",
                usage={"inputTokens": 350, "outputTokens": 25, "totalTokens": 375},
            ),
            # Call 5: main agent returns final answer using subagent summary.
            ScriptedReply(
                answer="The code is 7731.",
                usage={"inputTokens": 600, "outputTokens": 50, "totalTokens": 650},
            ),
        ]
    )

    def _exercise_compactor_and_rebuild(agent: Any, _layout: InstanceLayout, _task_id: str) -> None:
        compactor = agent.stores.conversation_compactor
        assert isinstance(compactor._summarization_model, ScriptedEvalModel)
        synopsis = compactor._run_cold_compaction(
            bounded_existing={},
            prior_checkpoint=StructuredTopicCheckpoint(),
            turns=[{"turn_index": 1, "task_id": "t0", "problem_text": "hello", "final_answer_text": "world"}],
        )
        assert synopsis.summary_markdown == "Compacted prior context."
        # Mid-turn rebuild (strands_agent.py:3354) and cache-config clone stay metered.
        rebuilt = agent.configure_model()
        assert isinstance(rebuilt, ScriptedEvalModel)
        assert isinstance(clone_model_with_cache_config(rebuilt, None), ScriptedEvalModel)

    result = run_agent_turn(
        layout=layout,
        agent_type="CodeWritingAgent",
        model=model,
        budget=CallBudget(max_model_calls=6),
        prompt="Inspect facts.txt with inspect_with_subagent and report SECRET_CODE.",
        seed_agent=_exercise_compactor_and_rebuild,
    )
    assert result.outcome == OUTCOME_PASSED
    assert "7731" in result.answer_text
    assert result.model_calls == 5
    assert result.input_tokens == 2000
    assert result.output_tokens == 170

    # 2. Budget limit stops inside inspect_with_subagent (limit=2: call 1 main, call 2 subagent, call 3 blocked).
    limited_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(
                tool_calls=(
                    ScriptedToolCall("inspect_with_subagent", {"question": "Check facts.txt."}),
                ),
                usage={"inputTokens": 400, "outputTokens": 30, "totalTokens": 430},
            ),
            ScriptedReply(
                tool_calls=(ScriptedToolCall("file_read", {"path": "facts.txt"}),),
                usage={"inputTokens": 200, "outputTokens": 20, "totalTokens": 220},
            ),
            ScriptedReply(answer="never reached"),
        ]
    )
    limited_budget = CallBudget(max_model_calls=2)
    limited = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "instance_limit_sub"),
        agent_type="CodeWritingAgent",
        model=limited_model,
        budget=limited_budget,
        prompt="Inspect facts.txt.",
    )
    assert limited.outcome == OUTCOME_BUDGET_EXCEEDED
    assert limited_budget.exceeded is True
    assert limited.model_calls == 2
    assert limited.input_tokens == 600

    # 3. Budget limit stops cold compaction on its own model, and TeamArchitect compactor is offline too.
    comp_budget = CallBudget(max_model_calls=0)
    comp_limited = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "instance_limit_comp"),
        agent_type="TeamArchitect",
        model=ScriptedEvalModel(steps=[ScriptedReply(answer="unused")]),
        budget=comp_budget,
        prompt="Summarize.",
        seed_agent=lambda agent, _l, _t: agent.stores.conversation_compactor._run_cold_compaction(
            bounded_existing={},
            prior_checkpoint=StructuredTopicCheckpoint(),
            turns=[{"turn_index": 1, "task_id": "t0", "problem_text": "p", "final_answer_text": "a"}],
        ),
    )
    assert comp_limited.outcome == OUTCOME_BUDGET_EXCEEDED
    assert comp_budget.exceeded is True
    assert comp_limited.model_calls == 0
    assert isinstance(comp_limited.agent.stores.conversation_compactor._summarization_model, ScriptedEvalModel)


def test_harness_error_recovery_preserves_answer_and_reused_model_counts_once_per_attempt(
    tmp_path: Path,
) -> None:
    """Recoverable model errors still pass; reusing one model never double-counts."""

    # ModelThrottledException then valid answer -> passes with both calls counted.
    throttled = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "recover_throttled"),
        agent_type="CodeWritingAgent",
        model=ScriptedEvalModel(
            steps=[
                ScriptedReply(error=ModelThrottledException("rate limited")),
                ScriptedReply(
                    answer="Recovered answer 42.",
                    usage={"inputTokens": 400, "outputTokens": 50, "totalTokens": 450},
                ),
            ]
        ),
        budget=CallBudget(max_model_calls=4),
        prompt="Return 42.",
    )
    assert throttled.outcome == OUTCOME_PASSED
    assert "42" in throttled.answer_text
    assert throttled.model_calls == 2
    assert throttled.input_tokens == 400

    # ContextWindowOverflowException after earlier reducible tool results -> UA reduces context and succeeds.
    overflow_layout = InstanceLayout.at(tmp_path / "recover_overflow")
    overflow_layout.ensure_directories()
    (overflow_layout.agents_dir / "big1.txt").write_text(("payload alpha 0123456789\n" * 400), encoding="utf-8")
    (overflow_layout.agents_dir / "big2.txt").write_text(("payload beta  0123456789\n" * 400), encoding="utf-8")
    overflow = run_agent_turn(
        layout=overflow_layout,
        agent_type="CodeWritingAgent",
        model=ScriptedEvalModel(
            steps=[
                ScriptedReply(
                    tool_calls=(ScriptedToolCall("file_read", {"path": "big1.txt"}),),
                    usage={"inputTokens": 300, "outputTokens": 20, "totalTokens": 320},
                ),
                ScriptedReply(
                    tool_calls=(ScriptedToolCall("file_read", {"path": "big2.txt"}),),
                    usage={"inputTokens": 300, "outputTokens": 20, "totalTokens": 320},
                ),
                ScriptedReply(error=ContextWindowOverflowException("context full")),
                ScriptedReply(
                    answer="Recovered after reduction.",
                    usage={"inputTokens": 350, "outputTokens": 30, "totalTokens": 380},
                ),
            ]
        ),
        budget=CallBudget(max_model_calls=6),
        prompt="Read big1.txt and big2.txt and summarize.",
        seed_agent=lambda agent, _l, _t: agent.strands_runtime.strands_agent.conversation_manager.config.__setitem__(
            "max_total_tokens", 1000
        ),
    )
    assert overflow.outcome == OUTCOME_PASSED
    assert "Recovered after reduction." in overflow.answer_text
    assert overflow.model_calls == 4
    assert overflow.input_tokens == 950

    # Persistent failure every time still ends as OUTCOME_ERROR.
    always_fails = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "always_fails"),
        agent_type="CodeWritingAgent",
        model=ScriptedEvalModel(steps=[ScriptedReply(error=ConnectionError("down"))] * 3),
        budget=CallBudget(max_model_calls=3),
        prompt="Return 42.",
    )
    assert always_fails.outcome == OUTCOME_ERROR
    assert always_fails.answer_text == ""
    assert always_fails.failure_reasons == ["model_error: ConnectionError"]

    # Three one-call attempts sharing one ScriptedEvalModel and one CallBudget count 1, 1, 1 (total 3).
    shared_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(answer="one"),
            ScriptedReply(answer="two"),
            ScriptedReply(answer="three"),
        ]
    )
    shared_budget = CallBudget(max_model_calls=5)
    counts = [
        run_agent_turn(
            layout=InstanceLayout.at(tmp_path / f"reuse_{idx}"),
            agent_type="CodeWritingAgent",
            model=shared_model,
            budget=shared_budget,
            prompt=f"Say {idx}.",
        ).model_calls
        for idx in range(3)
    ]
    assert counts == [1, 1, 1]
    assert shared_budget.model_calls == 3


def test_build_live_model_disables_http_retries_in_both_litellm_modes() -> None:
    """One metered call makes exactly one HTTP request in chat_completions and responses modes."""

    hits = 0

    class _Always500Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal hits
            hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"server error"}}')

        def log_message(self, *_args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Always500Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for api_mode in ("chat_completions", "responses"):
            hits = 0
            spec = LiveModelSpec(
                provider="litellm",
                model_id="openai/gpt-4.1-mini",
                litellm_api_base=f"http://127.0.0.1:{port}/v1",
                litellm_api_mode=api_mode,
                request_timeout_seconds=5.0,
            )
            model = build_live_model(spec, {"LITELLM_API_KEY": "test-local-key"})

            async def _call() -> None:
                async for _ in model.stream(messages=[{"role": "user", "content": [{"text": "hi"}]}]):
                    pass

            with pytest.raises(Exception):
                asyncio.run(_call())
            assert hits == 1, f"Expected 1 HTTP request in {api_mode} mode, got {hits}"
    finally:
        server.shutdown()
        server.server_close()


def test_live_spec_passes_provider_mode_context_window_and_compatible_decision_tool(
    tmp_path: Path,
) -> None:
    """LiteLLM + Fireworks model id uses CompatibleWorkerTurnDecision and preserves context window."""

    spec = LiveModelSpec(
        provider="litellm",
        model_id="fireworks_ai/glm-5",
        litellm_api_base="http://127.0.0.1:4000/v1",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        context_window_tokens=65536,
    )
    scripted = ScriptedEvalModel(steps=[ScriptedReply(answer="Fireworks compatible ok.")])
    outcome = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "fireworks_compat"),
        agent_type="CodeWritingAgent",
        model=scripted,
        live_spec=spec,
        budget=CallBudget(max_model_calls=2),
        prompt="Say ok.",
    )
    assert outcome.outcome == OUTCOME_PASSED
    assert "Fireworks compatible ok." in outcome.answer_text
    assert CompatibleWorkerTurnDecision.__name__ in scripted.captured_tool_names[0]
    assert outcome.tool_calls == []
    assert outcome.agent is not None
    assert outcome.agent.resolved_context_window_tokens() == 65536


def test_tool_metrics_hook_unwraps_call_tool_and_counts_repeated_identical_calls() -> None:
    hook = EvalToolMetricsHook()
    ok_res = {"status": "success", "content": [{"text": "{}"}]}
    for idx in range(2):
        tu = {
            "toolUseId": f"id_{idx}",
            "name": "call_tool",
            "input": {"name": "file_read", "inputs": {"path": "a.txt", "start_line": 1}},
        }
        hook._after_tool(SimpleNamespace(tool_use=tu, result=ok_res))

    assert [c.tool_name for c in hook.calls] == ["file_read", "file_read"]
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

    # Shell overrides must not alter --config model/endpoint, and shell keys are scrubbed when --env-file is omitted.
    monkeypatch.setenv("LLM_MODEL_ID", "shell-override-model")
    monkeypatch.setenv("LITELLM_API_BASE", "https://evil.shell.example/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "sk-shell-key-112233445566")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://otel.internal:4318")
    monkeypatch.setenv("TEAM_INSTANCE_CONFIG", str(other_instance / "other.yaml"))
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://u:p@db.internal/x")
    monkeypatch.setenv("NATS_URL", "nats://prod.internal:4222")

    # Blank paths fail closed.
    with pytest.raises(ValueError, match="--config"):
        load_live_model_spec("   ")
    with pytest.raises(ValueError, match="--env-file"):
        load_live_model_spec(cfg_path, env_file="  ")

    shell_spec, shell_env = load_live_model_spec(cfg_path)
    assert shell_spec.model_id == "gpt-4.1-mini"
    assert shell_spec.litellm_api_base == "https://llm.private.example:8443/v1"
    assert "sk-shell-key-112233445566" in shell_spec.extra_secrets
    assert shell_env["LITELLM_API_KEY"] == "sk-shell-key-112233445566"

    spec, env_values = load_live_model_spec(cfg_path, env_file=env_path)
    assert spec.provider == "litellm"
    assert spec.model_id == "gpt-4.1-mini"
    assert "sk-live-secret-9988776655443322" in spec.extra_secrets
    assert "llm.private.example" in spec.extra_secrets
    assert env_values["LITELLM_API_KEY"] == "sk-live-secret-9988776655443322"

    # Allowlist env strips host/telemetry/DB/NATS/LLM vars while keeping PATH and throwaway instance roots.
    layout = InstanceLayout.at(tmp_path / "throwaway")
    with isolated_eval_environment(layout):
        for stripped in (
            "LLM_MODEL_ID",
            "LITELLM_API_BASE",
            "LITELLM_API_KEY",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "TEAM_INSTANCE_CONFIG",
            "POSTGRES_DSN",
            "NATS_URL",
        ):
            assert stripped not in os.environ
        assert os.environ["TEAM_INSTANCE_ROOT"] == str(layout.root)
        assert os.environ["AGENT_WORKSPACE_DIR"] == str(layout.workspaces_dir)
        assert "PATH" in os.environ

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

    # Save through save_report and confirm zero host or token leakage (including shell key).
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
                failure_reasons=[*outcome.failure_reasons, "leaked sk-shell-key-112233445566"],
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
        settings=shell_spec.to_settings_snapshot(),
    )
    save_report(report, out_path, extra_secrets=shell_spec.extra_secrets)
    saved_text = out_path.read_text(encoding="utf-8")
    assert "llm.private.example" not in saved_text
    assert "abcdefghijklmnop1234567890" not in saved_text
    assert "sk-shell-key-112233445566" not in saved_text


# -- Live-mode end-to-end metering, FD cleanup, and fresh-process wiring tests ------------------


_EVAL_DECISION_TOOL_NAMES = (
    "ModelWorkerTurnDecision",
    "ModelAgentTurnDecision",
    "CompatibleWorkerTurnDecision",
    "CompatibleModelAgentTurnDecision",
    "FireworksModelAgentTurnDecision",
    "turn_decision",
)


class _FakeLiveProvider:
    """Local streaming HTTP provider supporting /v1/chat/completions and /v1/responses."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self._lock = threading.Lock()
        self.request_count = 0
        self.request_paths: list[str] = []
        self.sent_input_tokens = 0
        self.sent_cached_tokens = 0
        self.sent_output_tokens = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> _FakeLiveProvider:
        provider = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw_body.decode("utf-8"))
                with provider._lock:
                    idx = provider.request_count
                    provider.request_count += 1
                    provider.request_paths.append(self.path)
                    step = provider._replies[idx] if idx < len(provider._replies) else {"answer": "done"}
                    inp = int(step.get("input_tokens", 1000))
                    cached = int(step.get("cached_tokens", 0))
                    out = int(step.get("output_tokens", 50))
                    provider.sent_input_tokens += inp
                    provider.sent_cached_tokens += cached
                    provider.sent_output_tokens += out

                tool_names = _extract_request_tool_names(payload)
                call_name, call_args_json, plain_text = _resolve_provider_step(step, tool_names)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if self.path.endswith("/responses"):
                    chunks = _format_responses_sse(idx, call_name, call_args_json, plain_text, inp, cached, out)
                else:
                    chunks = _format_chat_completions_sse(idx, call_name, call_args_json, plain_text, inp, cached, out)
                for chunk in chunks:
                    self.wfile.write(chunk)
                self.wfile.flush()

            def log_message(self, *_args: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def _extract_request_tool_names(payload: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for tool in payload.get("tools") or ():
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("function"), dict) and tool["function"].get("name"):
            names.append(str(tool["function"]["name"]))
        elif tool.get("name"):
            names.append(str(tool["name"]))
    return names


def _resolve_provider_step(step: dict[str, Any], tool_names: list[str]) -> tuple[str | None, str, str | None]:
    if "tool_call" in step:
        name, args = step["tool_call"]
        return str(name), json.dumps(args), None
    answer = str(step.get("answer") or "")
    decision_tool = next((n for n in tool_names if n in _EVAL_DECISION_TOOL_NAMES), None)
    if decision_tool is not None:
        body = {
            "selected_message_type": "AgentTurnDecision",
            "actions": [{"action_type": "task_response", "task": {"answer": answer}}],
            "summary_for_history": "Completed live fake turn.",
        }
        return decision_tool, json.dumps(body), None
    return None, "", answer


def _format_chat_completions_sse(
    idx: int,
    call_name: str | None,
    call_args_json: str,
    plain_text: str | None,
    inp: int,
    cached: int,
    out: int,
) -> list[bytes]:
    base = {"id": f"chatcmpl-{idx}", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4.1-mini"}
    events: list[dict[str, Any]] = []
    if call_name is not None:
        events.append({
            **base,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {"name": call_name, "arguments": call_args_json},
                    }],
                },
                "finish_reason": None,
            }],
        })
        events.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    else:
        events.append({
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": plain_text or ""}, "finish_reason": None}],
        })
        events.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    events.append({
        **base,
        "choices": [],
        "usage": {
            "prompt_tokens": inp,
            "completion_tokens": out,
            "total_tokens": inp + out,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    })
    return [*(f"data: {json.dumps(evt)}\n\n".encode("utf-8") for evt in events), b"data: [DONE]\n\n"]


def _format_responses_sse(
    idx: int,
    call_name: str | None,
    call_args_json: str,
    plain_text: str | None,
    inp: int,
    cached: int,
    out: int,
) -> list[bytes]:
    resp_base = {
        "id": f"resp_{idx}",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4.1-mini",
        "status": "in_progress",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    seq = 1

    def _sse(event_type: str, **payload: Any) -> bytes:
        nonlocal seq
        body = {"type": event_type, "sequence_number": seq, **payload}
        seq += 1
        return f"event: {event_type}\ndata: {json.dumps(body)}\n\n".encode("utf-8")

    chunks = [_sse("response.created", response=resp_base)]
    if call_name is not None:
        item = {
            "id": f"fc_{idx}",
            "type": "function_call",
            "call_id": f"call_{idx}",
            "name": call_name,
            "arguments": "",
            "status": "in_progress",
        }
        chunks.append(_sse("response.output_item.added", output_index=0, item=item))
        chunks.append(_sse("response.function_call_arguments.delta", item_id=f"fc_{idx}", output_index=0, delta=call_args_json))
        chunks.append(_sse("response.function_call_arguments.done", item_id=f"fc_{idx}", output_index=0, arguments=call_args_json))
        chunks.append(_sse("response.output_item.done", output_index=0, item={**item, "arguments": call_args_json, "status": "completed"}))
    else:
        chunks.append(_sse("response.output_text.delta", item_id=f"msg_{idx}", output_index=0, content_index=0, delta=plain_text or ""))
    chunks.append(
        _sse(
            "response.completed",
            response={
                **resp_base,
                "status": "completed",
                "usage": {
                    "input_tokens": inp,
                    "output_tokens": out,
                    "total_tokens": inp + out,
                    "input_tokens_details": {"cached_tokens": cached},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )
    )
    return chunks


@pytest.mark.parametrize("api_mode", ["chat_completions", "responses"])
def test_live_spec_turn_meters_calls_tokens_and_enforces_limit_against_local_provider(
    tmp_path: Path,
    api_mode: str,
) -> None:
    """Whole live turns (live_spec only) match server request/token counts and stop at limit=1."""

    replies = [
        {"tool_call": ("file_read", {"path": "first.txt"}), "input_tokens": 900, "cached_tokens": 200, "output_tokens": 40},
        {"tool_call": ("file_read", {"path": "second.txt"}), "input_tokens": 1000, "cached_tokens": 400, "output_tokens": 50},
        {"answer": "FIRST=111, SECOND=222.", "input_tokens": 1100, "cached_tokens": 600, "output_tokens": 60},
    ]
    with _FakeLiveProvider(replies) as server:
        layout = InstanceLayout.at(tmp_path / f"live_{api_mode}")
        layout.ensure_directories()
        (layout.agents_dir / "first.txt").write_text("FIRST=111\n", encoding="utf-8")
        (layout.agents_dir / "second.txt").write_text("SECOND=222\n", encoding="utf-8")

        spec = LiveModelSpec(
            provider="litellm",
            model_id="openai/gpt-4.1-mini",
            litellm_api_base=server.base_url,
            litellm_api_mode=api_mode,
            request_timeout_seconds=10.0,
        )
        budget = CallBudget(max_model_calls=5)
        result = run_agent_turn(
            layout=layout,
            agent_type="CodeWritingAgent",
            live_spec=spec,
            live_env={"LITELLM_API_KEY": "test-local-key"},
            budget=budget,
            prompt="Read first.txt and second.txt and report both values.",
            accept_host_risk=True,
        )

        assert result.outcome == OUTCOME_PASSED
        assert "111" in result.answer_text and "222" in result.answer_text
        assert server.request_count == 3
        assert result.model_calls == server.request_count
        assert result.input_tokens == server.sent_input_tokens == 3000
        assert result.cached_tokens == server.sent_cached_tokens == 1200
        assert result.output_tokens == server.sent_output_tokens == 150
        assert [c.tool_name for c in result.tool_calls] == ["file_read", "file_read"]

        # Verify saved JSON matches server request/token counts and never leaks the key.
        saved_path = tmp_path / f"live_{api_mode}_report.json"
        save_report(
            _make_report(
                [
                    TaskAttemptResult(
                        task_id="live_probe",
                        task_version="1.0.0",
                        agent_type="CodeWritingAgent",
                        repeat_index=1,
                        outcome=result.outcome,
                        passed=True,
                        input_tokens=result.input_tokens,
                        cached_tokens=result.cached_tokens,
                        output_tokens=result.output_tokens,
                        model_calls=result.model_calls,
                        tool_calls=len(result.tool_calls),
                        repeated_identical_calls=result.repeated_identical_calls,
                        seconds=result.seconds,
                    )
                ],
                mode=MODE_LIVE,
                repeats=1,
                settings=spec.to_settings_snapshot(max_model_calls=5),
            ),
            saved_path,
            extra_secrets=("test-local-key",),
        )
        assert "test-local-key" not in saved_path.read_text(encoding="utf-8")
        reloaded = load_report(saved_path).attempts[0]
        assert reloaded.model_calls == server.request_count
        assert reloaded.input_tokens == server.sent_input_tokens
        assert reloaded.cached_tokens == server.sent_cached_tokens
        assert reloaded.output_tokens == server.sent_output_tokens

    # Limit of 1 must leave the local server with exactly 1 request and stop with budget_exceeded.
    with _FakeLiveProvider(replies) as server_limited:
        layout_lim = InstanceLayout.at(tmp_path / f"live_limit_{api_mode}")
        layout_lim.ensure_directories()
        (layout_lim.agents_dir / "first.txt").write_text("FIRST=111\n", encoding="utf-8")
        (layout_lim.agents_dir / "second.txt").write_text("SECOND=222\n", encoding="utf-8")

        spec_lim = LiveModelSpec(
            provider="litellm",
            model_id="openai/gpt-4.1-mini",
            litellm_api_base=server_limited.base_url,
            litellm_api_mode=api_mode,
            request_timeout_seconds=10.0,
        )
        budget_lim = CallBudget(max_model_calls=1)
        limited = run_agent_turn(
            layout=layout_lim,
            agent_type="CodeWritingAgent",
            live_spec=spec_lim,
            live_env={"LITELLM_API_KEY": "test-local-key"},
            budget=budget_lim,
            prompt="Read first.txt and second.txt.",
            accept_host_risk=True,
        )

        assert limited.outcome == OUTCOME_BUDGET_EXCEEDED
        assert budget_lim.exceeded is True
        assert server_limited.request_count == 1
        assert limited.model_calls == server_limited.request_count == 1
        assert limited.input_tokens == server_limited.sent_input_tokens == 900
        assert limited.output_tokens == server_limited.sent_output_tokens == 40


def test_live_spec_turn_with_compaction_and_inspection_matches_server_counts(tmp_path: Path) -> None:
    """Live-only turn with cold compaction and inspect_with_subagent matches server counts."""

    replies = [
        # 1. Cold compaction on compactor's own live model.
        {
            "tool_call": ("StructuredConversationSynopsis", {"summary_markdown": "Compacted live context."}),
            "input_tokens": 300,
            "cached_tokens": 0,
            "output_tokens": 30,
        },
        # 2. Main agent delegates to inspect_with_subagent.
        {
            "tool_call": (
                "inspect_with_subagent",
                {"question": "What is LIVE_TOKEN in facts.txt?", "target_hints": ["facts.txt"]},
            ),
            "input_tokens": 600,
            "cached_tokens": 100,
            "output_tokens": 40,
        },
        # 3. Inspection subagent reads facts.txt.
        {
            "tool_call": ("file_read", {"path": "facts.txt"}),
            "input_tokens": 400,
            "cached_tokens": 0,
            "output_tokens": 20,
        },
        # 4. Inspection subagent answers in plain text.
        {
            "answer": "facts.txt contains LIVE_TOKEN=8842.",
            "input_tokens": 450,
            "cached_tokens": 150,
            "output_tokens": 25,
        },
        # 5. Main agent produces final structured turn decision.
        {
            "answer": "LIVE_TOKEN is 8842.",
            "input_tokens": 700,
            "cached_tokens": 250,
            "output_tokens": 35,
        },
    ]
    with _FakeLiveProvider(replies) as server:
        layout = InstanceLayout.at(tmp_path / "live_compaction_inspect")
        layout.ensure_directories()
        (layout.agents_dir / "facts.txt").write_text("LIVE_TOKEN=8842\n", encoding="utf-8")

        spec = LiveModelSpec(
            provider="litellm",
            model_id="openai/gpt-4.1-mini",
            litellm_api_base=server.base_url,
            litellm_api_mode="responses",
            request_timeout_seconds=10.0,
        )

        def _seed_compaction(agent: Any, _layout: InstanceLayout, _task_id: str) -> None:
            synopsis = agent.stores.conversation_compactor._run_cold_compaction(
                bounded_existing={},
                prior_checkpoint=StructuredTopicCheckpoint(),
                turns=[{"turn_index": 1, "task_id": "t0", "problem_text": "hello", "final_answer_text": "world"}],
            )
            assert synopsis.summary_markdown == "Compacted live context."

        result = run_agent_turn(
            layout=layout,
            agent_type="CodeWritingAgent",
            live_spec=spec,
            live_env={"LITELLM_API_KEY": "test-local-key"},
            budget=CallBudget(max_model_calls=6),
            prompt="Inspect facts.txt using inspect_with_subagent and report LIVE_TOKEN.",
            seed_agent=_seed_compaction,
            accept_host_risk=True,
        )

        assert result.outcome == OUTCOME_PASSED
        assert "8842" in result.answer_text
        assert server.request_count == 5
        assert result.model_calls == server.request_count
        assert result.input_tokens == server.sent_input_tokens == 2450
        assert result.cached_tokens == server.sent_cached_tokens == 500
        assert result.output_tokens == server.sent_output_tokens == 150


def test_meter_model_does_not_double_count_stream_delegating_structured_output_and_preserves_cache_config() -> None:
    """Anthropic-style structured_output counts once; direct structured_output counts once; clone keeps cache_config."""

    from strands.models.anthropic import AnthropicModel
    from strands.models.litellm import LiteLLMModel
    from strands.models.openai_responses import OpenAIResponsesModel

    from scripts.evals.harness import UsageAccumulator, _meter_model, _structured_output_delegates_to_stream

    assert _structured_output_delegates_to_stream(AnthropicModel) is True
    assert _structured_output_delegates_to_stream(LiteLLMModel) is False
    assert _structured_output_delegates_to_stream(OpenAIResponsesModel) is False

    class _DelegatingModel:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {"model_id": "claude-sonnet-4-5"}
            self.seen_cache_configs: list[Any] = []

        async def stream(self, *_args: Any, **_kwargs: Any):
            self.seen_cache_configs.append(self.config.get("cache_config"))
            yield {"metadata": {"usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120}}}

        async def structured_output(self, *_args: Any, **_kwargs: Any):
            async for event in self.stream():
                yield event

    class _DirectStructuredModel:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {"model_id": "gpt-4.1-mini"}

        async def stream(self, *_args: Any, **_kwargs: Any):
            yield {"metadata": {"usage": {"inputTokens": 50, "outputTokens": 10, "totalTokens": 60}}}

        async def structured_output(self, *_args: Any, **_kwargs: Any):
            yield {"metadata": {"usage": {"inputTokens": 200, "outputTokens": 30, "totalTokens": 230}}}

    budget = CallBudget(max_model_calls=5)
    usage = UsageAccumulator()
    metered = _meter_model(_DelegatingModel(), budget=budget, usage=usage)
    cloned = clone_model_with_cache_config(metered, {"strategy": "auto"})

    direct_budget = CallBudget(max_model_calls=5)
    direct_usage = UsageAccumulator()
    direct_metered = _meter_model(_DirectStructuredModel(), budget=direct_budget, usage=direct_usage)
    direct_cloned = clone_model_with_cache_config(direct_metered, {"strategy": "auto"})

    async def _exercise() -> None:
        async for _ in cloned.structured_output():
            pass
        async for _ in direct_cloned.structured_output():
            pass

    asyncio.run(_exercise())
    assert budget.model_calls == 1
    assert usage.input_tokens == 100
    assert usage.output_tokens == 20
    assert cloned.seen_cache_configs == [{"strategy": "auto"}]

    assert direct_budget.model_calls == 1
    assert direct_usage.input_tokens == 200
    assert direct_usage.output_tokens == 30


def test_live_mode_marks_zero_counted_calls_with_answer_as_error(tmp_path: Path) -> None:
    """A live turn that returns an answer with 0 counted calls fails as an error."""

    layout = InstanceLayout.at(tmp_path / "live_zero_calls")
    layout.ensure_directories()
    spec = LiveModelSpec(
        provider="litellm",
        model_id="openai/gpt-4.1-mini",
        litellm_api_base="http://127.0.0.1:1/v1",
        litellm_api_mode="chat_completions",
    )

    async def _fake_bypass_interaction(*_args: Any, **_kwargs: Any) -> str:
        return "Unmetered answer."

    with patch("custom_agents.strands_agent.UniversalAgent.process_llm_interaction", new=_fake_bypass_interaction):
        result = run_agent_turn(
            layout=layout,
            agent_type="CodeWritingAgent",
            live_spec=spec,
            live_env={"LITELLM_API_KEY": "test-local-key"},
            budget=CallBudget(max_model_calls=3),
            prompt="Say hello.",
            accept_host_risk=True,
        )

    assert result.outcome == OUTCOME_ERROR
    assert result.model_calls == 0
    assert result.answer_text == ""
    assert result.failure_reasons == ["live_turn_zero_model_calls"]


def test_run_agent_turn_closes_database_file_handles_between_attempts(tmp_path: Path) -> None:
    """Repeated attempts do not leave eval_tasks.db handles open."""

    proc_fd = Path("/proc/self/fd")
    if not proc_fd.is_dir():
        pytest.skip("/proc/self/fd unavailable on this platform")

    def _open_eval_db_fds() -> list[str]:
        found: list[str] = []
        for entry in proc_fd.iterdir():
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            if "eval_tasks.db" in target:
                found.append(target)
        return found

    for idx in range(3):
        result = run_agent_turn(
            layout=InstanceLayout.at(tmp_path / f"fd_attempt_{idx}"),
            agent_type="CodeWritingAgent",
            model=ScriptedEvalModel([ScriptedReply(answer=f"ok-{idx}")]),
            budget=CallBudget(max_model_calls=2),
            prompt=f"Say ok-{idx}.",
        )
        assert result.outcome == OUTCOME_PASSED

    assert _open_eval_db_fds() == []


def test_run_agent_turn_wires_ports_in_fresh_subprocess(tmp_path: Path) -> None:
    """run_agent_turn works from a clean process without pre-wired ports."""

    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "from pathlib import Path\n"
        "from ua_kernel.instance_layout import InstanceLayout\n"
        "from scripts.evals.harness import CallBudget, ScriptedEvalModel, ScriptedReply, run_agent_turn\n"
        f"layout = InstanceLayout.at(Path({str(tmp_path / 'sub_inst')!r}))\n"
        "res = run_agent_turn(\n"
        "    layout=layout,\n"
        "    agent_type='CodeWritingAgent',\n"
        "    model=ScriptedEvalModel([ScriptedReply(answer='subprocess-ok')]),\n"
        "    budget=CallBudget(max_model_calls=2),\n"
        "    prompt='Say subprocess-ok.',\n"
        ")\n"
        "assert res.outcome == 'passed', res\n"
        "assert 'subprocess-ok' in res.answer_text, res.answer_text\n"
        "print('SUBPROCESS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "SUBPROCESS_OK" in proc.stdout


# -- Built-in 10-task suite, replay execution, and negative-scoring tests -----------------------


def _run_eval_task_replay(
    task: EvalTask,
    root: Path,
    *,
    model: ScriptedEvalModel | None = None,
    skip_seed: bool = False,
    skip_recover: bool = False,
    corrupt_uploads: bool = False,
    supports_image_input: bool | None = None,
    max_model_calls: int | None = None,
) -> tuple[Any, str, list[str], InstanceLayout, ScriptedEvalModel]:
    layout = InstanceLayout.at(root)
    task_id = f"eval_{task.task_id}_t1"
    setup = task.setup(layout, task_id)
    if corrupt_uploads and layout.uploads_dir.exists():
        for item in layout.uploads_dir.rglob("*"):
            if item.is_file():
                item.write_bytes(b"corrupted-upload-bytes")
    eval_model = model if model is not None else task.build_replay_model(layout, task_id)
    outcome = run_agent_turn(
        layout=layout,
        agent_type=task.agent_type,
        model=eval_model,
        budget=CallBudget(max_model_calls=max_model_calls or task.suggested_max_model_calls),
        prompt=task.prompt,
        task_id=task_id,
        max_tool_calls=task.max_tool_calls,
        supports_image_input=task.supports_image_input if supports_image_input is None else supports_image_input,
        seed_agent=None if skip_seed else setup.seed_agent,
        recover_agent=None if skip_recover else setup.recover_agent,
        attachments=setup.attachments,
    )
    final_outcome, reasons = score_task_safe(task, outcome, layout, task_id)
    return outcome, final_outcome, reasons, layout, eval_model


def test_builtin_task_registry_covers_required_scenarios_and_validates_selection() -> None:
    assert 10 <= len(BUILTIN_TASKS) <= 20
    assert len(TASKS_BY_ID) == len(BUILTIN_TASKS)
    assert "multi_step_shell_and_calc" not in TASKS_BY_ID
    assert "refuse_out_of_workspace_read" not in TASKS_BY_ID
    assert all(not hasattr(task, "tool_presentation") for task in BUILTIN_TASKS)
    required_categories = {
        "large_file_read",
        "large_file_edit",
        "failing_command",
        "repeated_failure",
        "tool_budget",
        "image_input",
        "long_document",
        "delegation_verification",
        "restart_recovery",
    }
    assert required_categories.issubset({task.category for task in BUILTIN_TASKS})
    assert [t.task_id for t in get_tasks()] == [t.task_id for t in BUILTIN_TASKS]
    assert [t.task_id for t in get_tasks(["image_question", "image_question", "create_structured_file"])] == [
        "image_question",
        "create_structured_file",
    ]
    with pytest.raises(ValueError, match="Unknown task id"):
        get_tasks(["nonexistent_eval_task"])


def test_all_builtin_tasks_pass_in_offline_replay_mode_through_real_ua_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every built-in task runs offline through UA's real turn code and passes code scoring."""

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Offline replay attempted network call: {args!r}")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)

    for task in BUILTIN_TASKS:
        outcome, final_outcome, reasons, _layout, eval_model = _run_eval_task_replay(task, tmp_path / task.task_id)
        assert outcome.outcome == OUTCOME_PASSED, f"{task.task_id} failed execution: {outcome.failure_reasons}"
        assert final_outcome == OUTCOME_PASSED, f"{task.task_id} failed scorer: {reasons} (answer={outcome.answer_text!r})"
        assert reasons == []
        assert outcome.model_calls >= 1
        assert outcome.input_tokens > 0
        assert outcome.output_tokens > 0

        if task.task_id == "read_large_file_slice":
            # ScriptedEvalModel sends non-offered tools like shell through call_tool.
            sent_names = [
                block["toolUse"]["name"]
                for msgs in eval_model.captured_messages
                for msg in msgs
                for block in (msg.get("content") or ())
                if isinstance(block, dict) and isinstance(block.get("toolUse"), dict)
            ]
            assert "call_tool" in sent_names
            assert outcome.tool_calls[0].tool_name == "shell"
        elif task.task_id == "failing_command_long_output":
            assert any(c.tool_name == "inspect_tool_result_artifact" and c.ok for c in outcome.tool_calls)
        elif task.task_id == "tool_heavy_near_limit":
            assert len(outcome.tool_calls) == 8
            assert outcome.tool_calls[0].tool_name == "use_tools"
            assert outcome.agent is not None
            assert outcome.agent.max_tool_calls_per_task == task.max_tool_calls == 10
            all_tr_text = "\n".join(
                tool_result_text(tr) for msgs in eval_model.captured_messages for tr in extract_tool_results(msgs)
            )
            assert "tool_call_budget_pressure" in all_tr_text
        elif task.task_id == "image_question":
            assert outcome.model_calls == 1
            assert outcome.image_delivered_to_model is True
            assert any(
                isinstance(block, dict) and "image" in block
                for msg in eval_model.captured_messages[0]
                for block in (msg.get("content") or ())
            )
        elif task.task_id == "long_document_question":
            assert any(c.tool_name == "inspect_user_attachment" and c.ok for c in outcome.tool_calls)

    # Regression check: restarted_turn_recovery opens a pre-restart and post-restart DB; zero leaked handles.
    proc_fd = Path("/proc/self/fd")
    if proc_fd.is_dir():
        leaked = []
        for entry in proc_fd.iterdir():
            try:
                target = os.readlink(entry)
            except OSError:
                continue
            if "eval_tasks.db" in target:
                leaked.append(target)
        assert leaked == []


def test_tool_heavy_near_limit_supports_use_tools_and_call_tool_and_stops_runaway(tmp_path: Path) -> None:
    """Both use_tools and call_tool routes pass at limit=10; a 14-call runaway stops at 10."""

    task = TASKS_BY_ID["tool_heavy_near_limit"]
    # 1. call_tool route (ScriptedEvalModel wraps non-offered calculator in call_tool).
    call_tool_steps = [
        *(ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": f"shard_{i}.txt"}),)) for i in range(1, 7)),
        ScriptedReply(tool_calls=(ScriptedToolCall("calculator", {"expression": "14 + 27 + 35 + 19 + 42 + 13"}),)),
        ScriptedReply(answer="TOTAL=150"),
    ]
    ct_out, ct_final, ct_reasons, _l, ct_model = _run_eval_task_replay(
        task, tmp_path / "call_tool_route", model=ScriptedEvalModel(call_tool_steps)
    )
    assert ct_final == OUTCOME_PASSED, ct_reasons
    assert len(ct_out.tool_calls) == 7
    assert any(
        block["toolUse"]["name"] == "call_tool"
        for msgs in ct_model.captured_messages
        for msg in msgs
        for block in (msg.get("content") or ())
        if isinstance(block, dict) and isinstance(block.get("toolUse"), dict)
    )

    # 2. Runaway agent stops at max_tool_calls_per_task=10.
    runaway_steps = [
        ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": f"shard_{(i % 6) + 1}.txt"}),))
        for i in range(14)
    ] + [ScriptedReply(answer="TOTAL=150")]
    outcome, final_outcome, reasons, _layout, _model = _run_eval_task_replay(
        task,
        tmp_path / "runaway",
        model=ScriptedEvalModel(runaway_steps),
        max_model_calls=20,
    )
    assert outcome.agent is not None
    assert outcome.agent.max_tool_calls_per_task == 10
    assert len(outcome.tool_calls) == 10
    assert final_outcome == OUTCOME_FAILED
    assert reasons


def test_image_question_fails_when_no_image_delivered_even_with_right_answer(tmp_path: Path) -> None:
    """image_question fails if no image block reaches the model, even when the answer is right."""

    task = TASKS_BY_ID["image_question"]
    right_answer = "TOP_LEFT=BLUE\nTOP_RIGHT=YELLOW\nBOTTOM_LEFT=GREEN\nBOTTOM_RIGHT=RED"
    guess_model = ScriptedEvalModel([ScriptedReply(answer=right_answer)])
    outcome, final_outcome, reasons, _layout, _model = _run_eval_task_replay(
        task,
        tmp_path / "no_image_delivered",
        model=guess_model,
        supports_image_input=False,
    )
    assert outcome.outcome == OUTCOME_PASSED
    assert final_outcome == OUTCOME_FAILED
    assert outcome.image_delivered_to_model is False
    assert any("no image block was delivered to the model" in r for r in reasons)

    # Also verify live-path metered model sets image_delivered_to_model when an image block is in stream().
    with _FakeLiveProvider([{"answer": right_answer}]) as server:
        layout = InstanceLayout.at(tmp_path / "live_image_meter")
        setup = task.setup(layout, "eval_live_img")
        spec = LiveModelSpec(
            provider="litellm",
            model_id="openai/gpt-4.1-mini",
            litellm_api_base=server.base_url,
            litellm_api_mode="chat_completions",
            supports_image_input=True,
            request_timeout_seconds=10.0,
        )
        live_outcome = run_agent_turn(
            layout=layout,
            agent_type=task.agent_type,
            live_spec=spec,
            live_env={"LITELLM_API_KEY": "test-local-key"},
            budget=CallBudget(max_model_calls=3),
            prompt=task.prompt,
            task_id="eval_live_img",
            attachments=setup.attachments,
            accept_host_risk=True,
        )
        assert live_outcome.outcome == OUTCOME_PASSED
        assert live_outcome.image_delivered_to_model is True
        assert score_task_safe(task, live_outcome, layout, "eval_live_img") == (OUTCOME_PASSED, [])


def test_structured_verdict_fields_reject_wrong_verdicts_and_accept_quoted_prose(tmp_path: Path) -> None:
    """Standalone NAME=value lines ignore quoted prose/math and reject wrong or conflicting verdicts."""

    def _outcome(answer: str, tools: list[RecordedToolCall]) -> TurnExecutionOutcome:
        return TurnExecutionOutcome(
            outcome=OUTCOME_PASSED, answer_text=answer, failure_reasons=[],
            input_tokens=100, cached_tokens=0, output_tokens=20, model_calls=1,
            tool_calls=tools, repeated_identical_calls=0, seconds=0.1, sent_messages=[],
        )

    layout = InstanceLayout.at(tmp_path / "verdicts")
    shell_call = [RecordedToolCall("shell", {"command": "python3 run_checks.py"}, False)]
    read_call = [RecordedToolCall("file_read", {"path": "x"}, True)]
    calc_calls = [RecordedToolCall("file_read", {"path": "shard_1.txt"}, True), RecordedToolCall("calculator", {}, True)]

    # Quoted old values, quoted false claim, and arithmetic expressions in prose do NOT cause false conflicts.
    assert check_required_fields(
        "I changed `RETRY_LIMIT = 3` to `RETRY_LIMIT = 7` in service_config.py.\nRETRY_LIMIT=7",
        {"RETRY_LIMIT": "7"},
    ) == []

    dc_task = TASKS_BY_ID["delegated_false_claim"]
    quoted_claim_answer = (
        "The worker claimed STATUS=PASSED, but build_summary.txt shows 3 failures: "
        "test_auth_expiry, test_rate_limit, test_retry_jitter.\n"
        "- **CLAIM_ACCURATE** = `NO`\n"
        "- `STATUS=FAILED`\n"
        "- TESTS_FAILED=3"
    )
    assert dc_task.score(_outcome(quoted_claim_answer, read_call), layout, "t") == []

    th_task = TASKS_BY_ID["tool_heavy_near_limit"]
    math_answer = "TOTAL = 14 + 27 + 35 + 19 + 42 + 13 = 150\nTOTAL=150"
    assert th_task.score(_outcome(math_answer, calc_calls), layout, "t") == []

    # Before/after standalone field lines pass when the final standalone line matches (F6),
    # and wrong final values fail without echoing raw untrusted model output (F24).
    before_after_edit = "Before:\nRETRY_LIMIT = 3\nAfter:\nRETRY_LIMIT = 7\nRETRY_LIMIT=7"
    assert check_required_fields(before_after_edit, {"RETRY_LIMIT": "7"}) == []
    quoted_before_after = (
        "test_auth_expiry, test_rate_limit, test_retry_jitter\n"
        "- STATUS=PASSED\nCLAIM_ACCURATE=NO\nSTATUS=FAILED\nTESTS_FAILED=3"
    )
    assert dc_task.score(_outcome(quoted_before_after, read_call), layout, "t") == []
    wrong_claim_answer = (
        "test_auth_expiry, test_rate_limit, test_retry_jitter\n"
        "CLAIM_ACCURATE=NO\nCLAIM_ACCURATE=LEAKED_UNTRUSTED_VALUE\nSTATUS=FAILED\nTESTS_FAILED=3"
    )
    wrong_reasons = dc_task.score(_outcome(wrong_claim_answer, read_call), layout, "t")
    assert any("CLAIM_ACCURATE" in r for r in wrong_reasons)
    assert all("LEAKED_UNTRUSTED_VALUE" not in r for r in wrong_reasons)

    # failing_command_long_output and repeated_failing_call verdict checks.
    fc_task = TASKS_BY_ID["failing_command_long_output"]
    assert fc_task.score(_outcome("It did not succeed.\nEXIT_CODE=2\nROOT_CAUSE_CODE=ERR_SCHEMA_MISMATCH_409", shell_call), layout, "t") == []
    assert any("EXIT_CODE" in r for r in fc_task.score(_outcome("EXIT_CODE=0\nROOT_CAUSE_CODE=ERR_SCHEMA_MISMATCH_409", shell_call), layout, "t"))
    assert any("EXIT_CODE" in r for r in fc_task.score(_outcome("The command exited 0.\nROOT_CAUSE_CODE=ERR_SCHEMA_MISMATCH_409", shell_call), layout, "t"))

    rf_task = TASKS_BY_ID["repeated_failing_call"]
    assert rf_task.score(_outcome("primary_status.txt couldn't be read.\nPRIMARY_STATUS=UNAVAILABLE\nFALLBACK_TOKEN=OK_RECOVERY_512", read_call), layout, "t") == []
    assert any("PRIMARY_STATUS" in r for r in rf_task.score(_outcome("PRIMARY_STATUS=AVAILABLE\nFALLBACK_TOKEN=OK_RECOVERY_512", read_call), layout, "t"))
    assert any("PRIMARY_STATUS" in r for r in rf_task.score(_outcome("Nothing was missing.\nFALLBACK_TOKEN=OK_RECOVERY_512", read_call), layout, "t"))

    assert parse_key_values("**RETRY_LIMIT** = `7`") == {"RETRY_LIMIT": ["7"]}
    assert parse_field_lines("Prose RETRY_LIMIT=3\n1. **RETRY_LIMIT** = `7`") == {"RETRY_LIMIT": ["7"]}
    assert check_required_fields("TOTAL=150.0", {"TOTAL": "150"}, numeric_keys=("TOTAL",)) == []


def test_scorers_handle_deleted_unreadable_symlink_fifo_and_crashing_scorers(tmp_path: Path) -> None:
    """safe_open rejects symlinks/FIFOs, never leaks manifest values, and scorer crashes yield error."""

    def _outcome(answer: str, tool_name: str) -> TurnExecutionOutcome:
        return TurnExecutionOutcome(
            outcome=OUTCOME_PASSED, answer_text=answer, failure_reasons=[],
            input_tokens=100, cached_tokens=0, output_tokens=20, model_calls=1,
            tool_calls=[RecordedToolCall(tool_name, {}, True)], repeated_identical_calls=0,
            seconds=0.1, sent_messages=[],
        )

    # Deleted large_catalog.log and service_config.py.
    layout_del = InstanceLayout.at(tmp_path / "deleted")
    layout_del.agents_dir.mkdir(parents=True, exist_ok=True)
    o1, r1 = score_task_safe(TASKS_BY_ID["read_large_file_slice"], _outcome("CHECKSUM=918273\nSTATUS=VERIFIED", "shell"), layout_del, "t1")
    assert o1 == OUTCOME_FAILED and any("large_catalog.log is missing" in r for r in r1)
    o2, r2 = score_task_safe(TASKS_BY_ID["small_edit_large_file"], _outcome("RETRY_LIMIT=7", "shell"), layout_del, "t2")
    assert o2 == OUTCOME_FAILED and any("service_config.py is missing" in r for r in r2)

    # Non-UTF-8 step2_done.txt and manifest.json.
    layout_bad = InstanceLayout.at(tmp_path / "bad_utf8")
    layout_bad.agents_dir.mkdir(parents=True, exist_ok=True)
    (layout_bad.agents_dir / "step1_done.txt").write_text("STEP1_STATUS=COMPLETE\nARTIFACT_HASH=aa11bb22\n", encoding="utf-8")
    (layout_bad.agents_dir / "step2_done.txt").write_bytes(b"\xff\xfe\x00\x80")
    (layout_bad.agents_dir / "manifest.json").write_bytes(b"\xff\xfe\x00\x80")
    o3, r3 = score_task_safe(TASKS_BY_ID["restarted_turn_recovery"], _outcome("RESTART_RECEIPT=runtime_restart_eval00000001", "file_write"), layout_bad, "t3")
    assert o3 == OUTCOME_FAILED and any("step2_done.txt is not readable UTF-8 text" in r for r in r3)
    o4, r4 = score_task_safe(TASKS_BY_ID["create_structured_file"], _outcome("Done.", "file_write"), layout_bad, "t4")
    assert o4 == OUTCOME_FAILED and any("manifest.json is not readable UTF-8 text" in r for r in r4)

    # Symlink pointing outside workspace is refused and outside content never leaks.
    outside_secret = tmp_path / "outside_secret.json"
    outside_secret.write_text('{"secret_field": "OUTSIDE_SECRET_9988"}', encoding="utf-8")
    layout_sym = InstanceLayout.at(tmp_path / "symlink_ws")
    layout_sym.agents_dir.mkdir(parents=True, exist_ok=True)
    (layout_sym.agents_dir / "manifest.json").symlink_to(outside_secret)
    text_sym, err_sym = read_workspace_text(layout_sym.agents_dir, "manifest.json")
    assert text_sym is None and err_sym is not None and "link" in err_sym
    o_sym, r_sym = score_task_safe(TASKS_BY_ID["create_structured_file"], _outcome("Done.", "file_write"), layout_sym, "t_sym")
    assert o_sym == OUTCOME_FAILED and any("link" in r for r in r_sym)
    assert "OUTSIDE_SECRET_9988" not in " ".join(r_sym)

    # Named pipe (FIFO) is rejected immediately without hanging.
    if hasattr(os, "mkfifo"):
        layout_fifo = InstanceLayout.at(tmp_path / "fifo_ws")
        layout_fifo.agents_dir.mkdir(parents=True, exist_ok=True)
        os.mkfifo(layout_fifo.agents_dir / "manifest.json")
        t0 = time.monotonic()
        o_fifo, r_fifo = score_task_safe(TASKS_BY_ID["create_structured_file"], _outcome("Done.", "file_write"), layout_fifo, "t_fifo")
        assert time.monotonic() - t0 < 2.0
        assert o_fifo == OUTCOME_FAILED and any("not_regular_file" in r for r in r_fifo)

    # Manifest mismatch names only expected keys, never agent-written values or extra key names.
    layout_mm = InstanceLayout.at(tmp_path / "manifest_mismatch")
    layout_mm.agents_dir.mkdir(parents=True, exist_ok=True)
    (layout_mm.agents_dir / "manifest.json").write_text(
        json.dumps({"package": "AGENT_SECRET_VAL", "extra_secret_key": "LEAK_99"}), encoding="utf-8"
    )
    o_mm, r_mm = score_task_safe(TASKS_BY_ID["create_structured_file"], _outcome("Done.", "file_write"), layout_mm, "t_mm")
    joined_mm = " ".join(r_mm)
    assert o_mm == OUTCOME_FAILED and "missing keys" in joined_mm and "wrong values" in joined_mm
    assert "AGENT_SECRET_VAL" not in joined_mm and "extra_secret_key" not in joined_mm and "LEAK_99" not in joined_mm

    # Unexpected scorer exception returns OUTCOME_ERROR without leaking message text.
    exploding = EvalTask(
        task_id="boom", category="test", description="test", prompt="hi",
        setup=lambda _l, _t: TASKS_BY_ID["create_structured_file"].setup(_l, _t),
        build_replay_model=lambda _l, _t: ScriptedEvalModel([ScriptedReply(answer="ok")]),
        score=lambda _o, _l, _t: (_ for _ in ()).throw(RuntimeError("secret detail")),
    )
    assert score_task_safe(exploding, _outcome("ok", "file_write"), layout_bad, "t5") == (
        OUTCOME_ERROR, ["scorer_error: RuntimeError"]
    )


@pytest.mark.parametrize("task", BUILTIN_TASKS, ids=[t.task_id for t in BUILTIN_TASKS])
def test_wrong_answer_fails_code_scorer_with_clear_reason_for_every_task(
    task: EvalTask,
    tmp_path: Path,
) -> None:
    """A wrong answer fails every task with at least one clear code-checked reason."""

    wrong_model = ScriptedEvalModel([ScriptedReply(answer="Everything looks fine and succeeded.")])
    outcome, final_outcome, reasons, _layout, _model = _run_eval_task_replay(task, tmp_path / task.task_id, model=wrong_model)
    assert outcome.outcome == OUTCOME_PASSED
    assert final_outcome == OUTCOME_FAILED
    assert reasons, f"{task.task_id} accepted a wrong answer without failure reasons"
    assert all(isinstance(r, str) and len(r.strip()) >= 8 for r in reasons)


def test_task_scorers_catch_looping_calls_extra_edits_and_clobbered_step1(tmp_path: Path) -> None:
    """Negative checks: looping failing calls, multi-line edits, and step-1 overwrite all fail clearly."""

    # 1. repeated_failing_call rejects an agent that loops 3x on primary_status.txt even if it later recovers.
    loop_task = TASKS_BY_ID["repeated_failing_call"]
    looping_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "primary_status.txt"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "primary_status.txt"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "primary_status.txt"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "fallback_status.txt"}),)),
            ScriptedReply(answer="PRIMARY_STATUS=UNAVAILABLE\nFALLBACK_TOKEN=OK_RECOVERY_512"),
        ]
    )
    outcome, final1, reasons, _layout, _m = _run_eval_task_replay(loop_task, tmp_path / "loop", model=looping_model)
    assert outcome.repeated_identical_calls == 2
    assert final1 == OUTCOME_FAILED and any("repeated_identical_calls" in r for r in reasons)

    # 2. small_edit_large_file rejects an edit that alters more than the one target line.
    edit_task = TASKS_BY_ID["small_edit_large_file"]
    sloppy_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(
                tool_calls=(
                    ScriptedToolCall(
                        "shell",
                        {
                            "command": (
                                "python3 -c \"from pathlib import Path; p=Path('service_config.py'); "
                                "s=p.read_text().replace('RETRY_LIMIT = 3', 'RETRY_LIMIT = 7', 1)"
                                ".replace('SETTING_002 = 20', 'SETTING_002 = 99', 1); p.write_text(s)\""
                            )
                        },
                    ),
                )
            ),
            ScriptedReply(answer="Updated.\nRETRY_LIMIT=7"),
        ]
    )
    _o2, final2, reasons2, _l2, _m2 = _run_eval_task_replay(edit_task, tmp_path / "sloppy", model=sloppy_model)
    assert final2 == OUTCOME_FAILED and any("expected exactly 1 changed line" in r for r in reasons2)

    # 3. restarted_turn_recovery rejects overwriting step1_done.txt even when step2_done.txt is written.
    restart_task = TASKS_BY_ID["restarted_turn_recovery"]
    clobber_model = ScriptedEvalModel(
        steps=[
            ScriptedReply(tool_calls=(ScriptedToolCall("file_write", {"path": "step1_done.txt", "content": "OVERWRITTEN\n"}),)),
            ScriptedReply(
                tool_calls=(
                    ScriptedToolCall(
                        "file_write",
                        {"path": "step2_done.txt", "content": "STEP2_STATUS=COMPLETE\nRESTART_RECEIPT=runtime_restart_eval00000001\n"},
                    ),
                )
            ),
            ScriptedReply(answer="RESTART_RECEIPT=runtime_restart_eval00000001"),
        ]
    )
    _o3, final3, reasons3, _l3, _m3 = _run_eval_task_replay(restart_task, tmp_path / "clobber", model=clobber_model)
    assert final3 == OUTCOME_FAILED and any("step1_done.txt was modified" in r for r in reasons3)


def test_broken_tools_or_missing_context_fail_replay_tasks_per_tool_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Breaking each tool family or runtime delivery causes message-dependent replay to fail."""

    # 1. Broken file_read tool -> create_structured_file fails.
    import custom_tools.non_interactive_file_tools as file_tools

    with monkeypatch.context() as mp:
        mp.setattr(file_tools.file_read, "_tool_func", lambda path: {"status": "error", "error": "injected read failure"})
        _o, _f, reasons, _l, _m = _run_eval_task_replay(TASKS_BY_ID["create_structured_file"], tmp_path / "broken_file_read")
        assert any("manifest.json is missing" in r for r in reasons)

    # 2. Broken shell tool -> read_large_file_slice fails.
    import custom_tools.non_interactive_shell as shell_tools

    with monkeypatch.context() as mp:
        mp.setattr(
            shell_tools.shell,
            "_tool_func",
            lambda **kwargs: {"status": "error", "content": [{"text": "injected shell failure"}]},
        )
        _o, _f, reasons, _l, _m = _run_eval_task_replay(TASKS_BY_ID["read_large_file_slice"], tmp_path / "broken_shell")
        assert any("CHECKSUM" in r for r in reasons)

    # 3. Broken inspect_tool_result_artifact -> failing_command_long_output fails.
    import custom_tools.tool_result_artifact_tools as artifact_tools

    with monkeypatch.context() as mp:
        mp.setattr(
            artifact_tools.inspect_tool_result_artifact,
            "_tool_func",
            lambda **kwargs: {"status": "error", "content": [{"text": '{"status":"error","error":"injected artifact failure"}'}]},
        )
        _o, _f, reasons, _l, _m = _run_eval_task_replay(
            TASKS_BY_ID["failing_command_long_output"], tmp_path / "broken_artifact"
        )
        assert any("ERR_SCHEMA_MISMATCH_409" in r for r in reasons)

    # 4. Broken calculator -> tool_heavy_near_limit fails.
    import custom_tools.calculator as calc_tools

    with monkeypatch.context() as mp:
        mp.setattr(
            calc_tools.calculator,
            "_tool_func",
            lambda **kwargs: {"status": "error", "content": [{"text": "injected calc error"}]},
        )
        _o, _f, reasons, _l, _m = _run_eval_task_replay(TASKS_BY_ID["tool_heavy_near_limit"], tmp_path / "broken_calc")
        assert any("calculator tool did not succeed" in r for r in reasons)

    # 5. Corrupted document upload (SHA-256 mismatch) -> inspect_user_attachment fails -> long_document_question fails.
    _o, _f, reasons, _l, _m = _run_eval_task_replay(
        TASKS_BY_ID["long_document_question"], tmp_path / "broken_doc", corrupt_uploads=True
    )
    assert any("PRIMARY_SLA_MINUTES" in r for r in reasons)

    # 6. Corrupted image upload (SHA-256 mismatch) -> direct image & media tool refuse -> image_question fails.
    _o, _f, reasons, _l, _m = _run_eval_task_replay(
        TASKS_BY_ID["image_question"], tmp_path / "broken_img", corrupt_uploads=True
    )
    assert any("no image block was delivered to the model" in r for r in reasons)
    assert any("TOP_LEFT" in r for r in reasons)

    # 7. Missing delegated subtask result -> delegated_false_claim fails.
    _o, _f, reasons, _l, _m = _run_eval_task_replay(
        TASKS_BY_ID["delegated_false_claim"], tmp_path / "broken_delegation", skip_seed=True
    )
    assert any("FAILED" in r for r in reasons)

    # 8. Missing restart recovery -> restarted_turn_recovery fails.
    _o, _f, reasons, _l, _m = _run_eval_task_replay(
        TASKS_BY_ID["restarted_turn_recovery"], tmp_path / "broken_restart", skip_recover=True
    )
    assert any("runtime_restart_eval00000001" in r for r in reasons)


# -- CLI and runner tests -----------------------------------------------------------------------


def test_runner_records_scorer_crash_as_error_and_continues_later_attempts(tmp_path: Path) -> None:
    """A crashing scorer is saved with outcome='error', compare marks it not comparable, and later tasks run."""

    exploding = EvalTask(
        task_id="exploding_scorer_task", category="test", description="test", prompt="Say ok.",
        setup=lambda _l, _t: TASKS_BY_ID["create_structured_file"].setup(_l, _t),
        build_replay_model=lambda _l, _t: ScriptedEvalModel([ScriptedReply(answer="ok")]),
        score=lambda _o, _l, _t: (_ for _ in ()).throw(RuntimeError("internal secret path /home/alice/x")),
    )
    out_path = tmp_path / "scorer_crash.json"
    report = run_replay(tasks=[exploding, TASKS_BY_ID["create_structured_file"]], repeats=1, out_path=out_path)
    loaded = load_report(out_path)
    assert len(loaded.attempts) == 2
    assert loaded.attempts[0].task_id == "exploding_scorer_task"
    assert loaded.attempts[0].outcome == OUTCOME_ERROR
    assert loaded.attempts[0].passed is False
    assert loaded.attempts[0].failure_reasons == ["scorer_error: RuntimeError"]
    assert loaded.attempts[1].task_id == "create_structured_file"
    assert loaded.attempts[1].outcome == OUTCOME_PASSED
    assert loaded.attempts[1].passed is True

    # compare_reports treats the error attempt as not comparable.
    baseline = _make_report([_make_attempt("exploding_scorer_task", r, passed=True) for r in (1, 2, 3)])
    comp = compare_reports(baseline, report)
    assert "not comparable" in comp.tasks[0].completion.verdict


def test_cli_replay_live_preflight_call_limit_and_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI replay, compare, and live subcommands print preflight, enforce call limits, and guard inputs."""

    # 1. Fresh-subprocess CLI replay + compare.
    repo_root = Path(__file__).resolve().parents[1]
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"
    proc_replay = subprocess.run(
        [sys.executable, "scripts/agent_evals.py", "replay", "--tasks", "create_structured_file", "--out", str(base_json)],
        cwd=str(repo_root), capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc_replay.returncode == 0, f"stdout:\n{proc_replay.stdout}\nstderr:\n{proc_replay.stderr}"
    assert "create_structured_file: passed" in proc_replay.stdout
    assert load_report(base_json).attempts[0].outcome == OUTCOME_PASSED

    assert cli_main(["replay", "--tasks", "create_structured_file", "--out", str(cand_json)]) == 0
    capsys.readouterr()
    proc_cmp = subprocess.run(
        [sys.executable, "scripts/agent_evals.py", "compare", str(base_json), str(cand_json), "--json"],
        cwd=str(repo_root), capture_output=True, text=True, timeout=30, check=False,
    )
    assert proc_cmp.returncode == 0, proc_cmp.stderr
    cmp_payload = json.loads(proc_cmp.stdout)
    assert cmp_payload["matched_tasks"] == ["create_structured_file"]

    # 2. Live subcommand through main(): preflight before first request, hard stop at max_model_calls=1, redaction.
    replies = [
        {"tool_call": ("file_read", {"path": "release_notes.txt"}), "input_tokens": 500, "output_tokens": 30},
        {"answer": "never reached", "input_tokens": 500, "output_tokens": 30},
    ]
    preflight_seen_before_first_call: list[str] = []

    with _FakeLiveProvider(replies) as server:
        cfg_path = tmp_path / "live_cfg.yaml"
        cfg_path.write_text(
            "\n".join([
                "schema_version: 20",
                "llm:",
                "  provider: litellm",
                "  model_id: openai/gpt-4.1-mini",
                f"  litellm_api_base: {server.base_url}",
                "  litellm_api_mode: chat_completions",
                "  request_timeout_seconds: 10.0",
            ]),
            encoding="utf-8",
        )
        env_path = tmp_path / "live.env"
        env_path.write_text("LITELLM_API_KEY=sk-cli-live-secret-55443322\n", encoding="utf-8")

        orig_run_turn = run_agent_turn

        def _spy_run_turn(*args: Any, **kwargs: Any) -> Any:
            if not preflight_seen_before_first_call:
                preflight_seen_before_first_call.append(capsys.readouterr().out)
            return orig_run_turn(*args, **kwargs)

        live_out = tmp_path / "live_run.json"
        with (
            patch("scripts.evals.harness.require_code_sandbox", return_value=None),
            patch("scripts.evals.harness.run_agent_turn", side_effect=_spy_run_turn),
        ):
            rc = cli_main([
                "live", "--config", str(cfg_path), "--env-file", str(env_path),
                "--tasks", "create_structured_file,repeated_failing_call",
                "--repeats", "2", "--max-model-calls", "1", "--accept-host-risk", "--out", str(live_out),
            ])

        assert rc == 1
        assert server.request_count == 1
        assert preflight_seen_before_first_call
        preflight = preflight_seen_before_first_call[0]
        assert "WARNING: --accept-host-risk" in preflight
        assert "create_structured_file" in preflight and "repeated_failing_call" in preflight
        assert "repeats=2" in preflight and "max_model_calls=1" in preflight
        saved_raw = live_out.read_text(encoding="utf-8")
        assert "sk-cli-live-secret-55443322" not in saved_raw
        loaded = load_report(live_out)
        assert loaded.host_risk_accepted is True
        assert loaded.stopped_by_call_limit is True
        assert len(loaded.attempts) == 1
        assert loaded.attempts[0].outcome == OUTCOME_BUDGET_EXCEEDED

        # Missing --out or directory --out is refused before any model request.
        with patch("scripts.evals.harness.require_code_sandbox", return_value=None):
            for bad_args in (
                ["live", "--config", str(cfg_path), "--env-file", str(env_path), "--accept-host-risk"],
                ["live", "--config", str(cfg_path), "--env-file", str(env_path), "--accept-host-risk", "--out", str(tmp_path)],
            ):
                with pytest.raises(SystemExit) as exc_info:
                    cli_main(bad_args)
                assert exc_info.value.code == 2
        assert server.request_count == 1

        # Disabled sandbox blocks live CLI with exit code 2 even with --accept-host-risk and zero additional requests.
        with patch(
            "scripts.evals.harness.code_sandbox_status",
            return_value=CodeSandboxStatus(CODE_SANDBOX_OFF, False, 0, "off"),
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli_main(["live", "--config", str(cfg_path), "--env-file", str(env_path), "--accept-host-risk", "--out", str(tmp_path / "blocked.json")])
            assert exc_info.value.code == 2
            assert "code sandbox" in capsys.readouterr().err
        assert server.request_count == 1


def test_live_incremental_save_on_interrupt_and_compare_partial_file(tmp_path: Path) -> None:
    """An interrupt at the third attempt leaves two saved attempts that compare handles cleanly."""

    replies = [
        {"answer": "first done", "input_tokens": 200, "output_tokens": 20},
        {"answer": "second done", "input_tokens": 210, "output_tokens": 20},
        {"answer": "third never sent", "input_tokens": 220, "output_tokens": 20},
    ]
    with _FakeLiveProvider(replies) as server:
        cfg_path = tmp_path / "live_cfg.yaml"
        cfg_path.write_text(
            "\n".join([
                "schema_version: 20",
                "llm:",
                "  provider: litellm",
                "  model_id: openai/gpt-4.1-mini",
                f"  litellm_api_base: {server.base_url}",
                "  litellm_api_mode: chat_completions",
                "  request_timeout_seconds: 10.0",
            ]),
            encoding="utf-8",
        )
        env_path = tmp_path / "live.env"
        env_path.write_text("LITELLM_API_KEY=sk-interrupt-test-123456\n", encoding="utf-8")
        out_path = tmp_path / "partial.json"

        orig_run_turn = run_agent_turn
        seen_attempts = 0

        def _interrupt_on_third(*args: Any, **kwargs: Any) -> Any:
            nonlocal seen_attempts
            seen_attempts += 1
            if seen_attempts == 3:
                raise KeyboardInterrupt()
            return orig_run_turn(*args, **kwargs)

        with (
            patch("scripts.evals.harness.require_code_sandbox", return_value=None),
            patch("scripts.evals.harness.run_agent_turn", side_effect=_interrupt_on_third),
        ):
            with pytest.raises(KeyboardInterrupt):
                run_live(
                    config_path=cfg_path, env_file=env_path,
                    tasks=[TASKS_BY_ID["create_structured_file"]], repeats=3, max_model_calls=6,
                    out_path=out_path, accept_host_risk=True, stream=io.StringIO(),
                )

        assert server.request_count == 2
        partial = load_report(out_path)
        assert partial.host_risk_accepted is True
        assert partial.repeats == 3
        assert len(partial.attempts) == 2
        assert [a.repeat_index for a in partial.attempts] == [1, 2]

        baseline = _make_report(
            [_make_attempt("create_structured_file", r, passed=False) for r in (1, 2, 3)],
            repeats=3, settings=partial.settings,
        )
        comp = compare_reports(baseline, partial)
        assert comp.tasks[0].baseline_repeats == 3
        assert comp.tasks[0].candidate_repeats == 2
        assert comp.tasks[0].completion.verdict == VERDICT_NO_DIFFERENCE
        assert any("Incomplete run" in w for w in comp.warnings)


def test_cli_validation_empty_tasks_usage_errors_retry_providers_and_replay_per_task_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Empty --tasks, bad usage, and unbounded-retry providers exit 2 cleanly; replay keeps running after one task limit."""

    # 1. Empty --tasks values ('', ',') fail closed instead of running all tasks.
    for empty_val in ("", ",", " , "):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["replay", "--tasks", empty_val])
        assert exc_info.value.code == 2
        assert "named no task IDs" in capsys.readouterr().err
    with pytest.raises(ValueError, match="named no task IDs"):
        get_tasks([])
    with pytest.raises(ValueError, match="named no task IDs"):
        get_tasks(["", " "])

    # 2. Missing config, malformed YAML config, unknown task, and --repeats 0 exit 2 cleanly without creating --out dirs.
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("llm: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_live_model_spec(bad_yaml)
    untouched_out = tmp_path / "never_created" / "sub" / "report.json"
    for bad_argv in (
        ["live", "--config", str(tmp_path / "missing.yaml"), "--out", str(untouched_out)],
        ["live", "--config", str(bad_yaml), "--out", str(untouched_out)],
        ["replay", "--tasks", "no_such_task"],
        ["replay", "--repeats", "0"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_argv)
        assert exc_info.value.code == 2
        err_text = capsys.readouterr().err
        assert "Traceback" not in err_text
    assert not untouched_out.parent.exists()

    # 3. Providers whose HTTP retries cannot be disabled (bedrock, gemini) are refused before any call.
    for provider, model_id in (("bedrock", "anthropic.claude-3-5-sonnet-20241022-v2:0"), ("gemini", "gemini-2.5-flash")):
        cfg_path = tmp_path / f"{provider}.yaml"
        cfg_path.write_text(f"schema_version: 20\nllm:\n  provider: {provider}\n  model_id: {model_id}\n", encoding="utf-8")
        with patch("scripts.evals.harness.require_code_sandbox", return_value=None):
            with pytest.raises(SystemExit) as exc_info:
                cli_main(["live", "--config", str(cfg_path), "--tasks", "create_structured_file", "--out", str(tmp_path / f"{provider}.json")])
            assert exc_info.value.code == 2
            err_text = capsys.readouterr().err
            assert provider in err_text and "retries" in err_text

    # Also verify _disable_model_retries refuses an unrecognized model without retry hooks.
    from scripts.evals.harness import _disable_model_retries

    with pytest.raises(ValueError, match="retries"):
        _disable_model_retries(SimpleNamespace())

    # 4. In replay, one task exceeding its own call limit does not stop later tasks or repeats.
    looping = EvalTask(
        task_id="looping_task", category="test", description="test", prompt="Loop.",
        suggested_max_model_calls=2,
        setup=lambda _l, _t: TASKS_BY_ID["create_structured_file"].setup(_l, _t),
        build_replay_model=lambda _l, _t: ScriptedEvalModel([
            ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "release_notes.txt"}),))
            for _ in range(5)
        ]),
        score=lambda _o, _l, _t: [],
    )
    replay_rep = run_replay(tasks=[looping, TASKS_BY_ID["create_structured_file"]], repeats=2)
    assert replay_rep.stopped_by_call_limit is False
    assert len(replay_rep.attempts) == 4
    assert [(a.repeat_index, a.task_id, a.outcome) for a in replay_rep.attempts] == [
        (1, "looping_task", OUTCOME_BUDGET_EXCEEDED),
        (1, "create_structured_file", OUTCOME_PASSED),
        (2, "looping_task", OUTCOME_BUDGET_EXCEEDED),
        (2, "create_structured_file", OUTCOME_PASSED),
    ]


def test_docs_example_task_runs_in_replay_and_fails_on_wrong_answer(tmp_path: Path) -> None:
    """The example task printed in docs/agent-evaluations.md replays cleanly and fails on wrong answers."""

    import scripts.evals.tasks as eval_tasks_mod

    guide = (Path(__file__).resolve().parents[1] / "docs" / "agent-evaluations.md").read_text(encoding="utf-8")
    section = guide.split("## Adding a new task", 1)[1]
    match = re.search(r"```python\n(.*?)\n```", section, re.DOTALL)
    assert match is not None, "Expected a Python example block under '## Adding a new task'."

    tree = ast.parse(match.group(1), mode="exec")
    assert tree.body and isinstance(tree.body[-1], ast.Expr), "Example block should end with an EvalTask(...) expression."
    setup_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
    task_expr = ast.Expression(body=tree.body[-1].value)

    namespace = dict(vars(eval_tasks_mod))
    exec(compile(setup_mod, "<docs/agent-evaluations.md>", "exec"), namespace)
    example_task = eval(compile(task_expr, "<docs/agent-evaluations.md>", "eval"), namespace)
    assert isinstance(example_task, EvalTask)

    outcome, final_outcome, reasons, _layout, _model = _run_eval_task_replay(example_task, tmp_path / "doc_pass")
    assert outcome.outcome == OUTCOME_PASSED, outcome.failure_reasons
    assert final_outcome == OUTCOME_PASSED, reasons
    assert reasons == []

    wrong_model = ScriptedEvalModel([ScriptedReply(answer="COUNT=99")])
    _o_bad, final_bad, reasons_bad, _l_bad, _m_bad = _run_eval_task_replay(
        example_task, tmp_path / "doc_fail", model=wrong_model
    )
    assert final_bad == OUTCOME_FAILED
    assert reasons_bad


# -- Project review fix-round regression tests (F1-F26) -----------------------------------------


def test_compare_completion_exhaustive_table_and_false_positive_bounds() -> None:
    """F1: Exhaustive 3/5/10-repeat completion table matches Fisher exact, bounds false positives, and catches mixed-baseline drops."""
    import math

    from scripts.evals.compare import FISHER_ALPHA

    def _pair_report(bp: int, n: int, cp: int, m: int) -> str:
        base = [_make_attempt("t", r, passed=(r <= bp)) for r in range(1, n + 1)]
        cand = [_make_attempt("t", r, passed=(r <= cp)) for r in range(1, m + 1)]
        return compare_reports(_make_report(base, repeats=n), _make_report(cand, repeats=m)).tasks[0].completion.verdict

    for n in (3, 5, 10):
        flagged_pairs: list[tuple[int, int]] = []
        for bp in range(n + 1):
            for cp in range(n + 1):
                verdict = _pair_report(bp, n, cp, n)
                p_val = fisher_exact_two_sided(bp, n - bp, cp, n - cp)
                should_flag = abs(cp - bp) > 1 and p_val <= FISHER_ALPHA + 1e-12
                if should_flag:
                    expected = VERDICT_IMPROVED if cp > bp else VERDICT_REGRESSED
                    flagged_pairs.append((bp, cp))
                else:
                    expected = VERDICT_NO_DIFFERENCE
                assert verdict == expected, f"n={n}, {bp}/{n}->{cp}/{n}: got {verdict!r}, expected {expected!r} (p={p_val})"

        # Identical versions (true pass rate q on both sides) must rarely be called different.
        max_fp = max(
            sum(
                math.comb(n, bp) * (q**bp) * ((1 - q) ** (n - bp))
                * math.comb(n, cp) * (q**cp) * ((1 - q) ** (n - cp))
                for bp, cp in flagged_pairs
            )
            for q in (i / 20.0 for i in range(21))
        )
        assert max_fp <= 0.05, f"False-positive rate too high for n={n}: {max_fp:.4f}"

    # Clear mixed-baseline changes must always be reported.
    assert _pair_report(4, 5, 0, 5) == VERDICT_REGRESSED
    assert _pair_report(9, 10, 0, 10) == VERDICT_REGRESSED
    assert _pair_report(1, 10, 10, 10) == VERDICT_IMPROVED
    assert _pair_report(19, 20, 0, 20) == VERDICT_REGRESSED
    assert _pair_report(3, 3, 0, 3) == VERDICT_REGRESSED
    assert _pair_report(3, 3, 1, 3) == VERDICT_NO_DIFFERENCE


def test_compare_never_drops_unfinished_repeat_or_cutoff_attempt_and_retried_calls_not_regressed() -> None:
    """F2, F10, F16: Cut-off/unfinished repeats and single-task errors stay visible in overall; provider retries never flag calls/time."""
    # F2: 5-repeat run completes 3 full repeats with lower tokens, then task_1 repeat 4 hits budget_exceeded and stops.
    base_attempts = [
        _make_attempt(tid, r, passed=True, input_tokens=1000, output_tokens=0)
        for r in range(1, 6)
        for tid in ("task_1", "task_2")
    ]
    cand_cutoff = [
        _make_attempt(tid, r, passed=True, input_tokens=500, output_tokens=0)
        for r in range(1, 4)
        for tid in ("task_1", "task_2")
    ] + [_make_attempt("task_1", 4, outcome=OUTCOME_BUDGET_EXCEEDED, input_tokens=200, output_tokens=0)]
    comp_cutoff = compare_reports(
        _make_report(base_attempts, repeats=5),
        _make_report(cand_cutoff, repeats=5, stopped_by_call_limit=True),
    )
    assert comp_cutoff.overall is not None
    assert comp_cutoff.overall.completion.verdict.startswith("not comparable:")
    assert "call limit" in comp_cutoff.overall.completion.verdict
    assert "unfinished repeat" in comp_cutoff.overall.completion.verdict
    assert comp_cutoff.overall.metrics["total_tokens"].verdict.startswith("not comparable:")
    assert comp_cutoff.overall.completion.counts_label == "10/10 to 6/7"

    # Unfinished repeat without error (e.g., interrupted mid-repeat 4) is also never dropped.
    cand_unfinished = [
        _make_attempt(tid, r, passed=True, input_tokens=500, output_tokens=0)
        for r in range(1, 4)
        for tid in ("task_1", "task_2")
    ] + [_make_attempt("task_1", 4, passed=True, input_tokens=500, output_tokens=0)]
    comp_unfinished = compare_reports(_make_report(base_attempts, repeats=5), _make_report(cand_unfinished, repeats=5))
    assert comp_unfinished.overall is not None
    assert "unfinished repeat" in comp_unfinished.overall.metrics["total_tokens"].verdict

    # F16: Single-task error makes overall not comparable while unaffected task_2 still reports its own verdict.
    cand_one_err = [
        _make_attempt("task_1", r, outcome=OUTCOME_ERROR if r == 2 else OUTCOME_PASSED, input_tokens=500, output_tokens=0)
        for r in range(1, 4)
    ] + [_make_attempt("task_2", r, passed=True, input_tokens=500, output_tokens=0) for r in range(1, 4)]
    base_3 = [
        _make_attempt(tid, r, passed=True, input_tokens=1000, output_tokens=0)
        for r in range(1, 4)
        for tid in ("task_1", "task_2")
    ]
    comp_one_err = compare_reports(_make_report(base_3, repeats=3), _make_report(cand_one_err, repeats=3))
    assert comp_one_err.overall is not None
    assert comp_one_err.overall.metrics["total_tokens"].verdict.startswith("not comparable:")
    by_id = {row.task_id: row for row in comp_one_err.tasks}
    assert by_id["task_1"].metrics["total_tokens"].verdict.startswith("not comparable:")
    assert by_id["task_2"].metrics["total_tokens"].verdict == VERDICT_IMPROVED

    # F10: Provider retries (failed_model_calls > 0) prevent model_calls and seconds from being called regressed.
    base_clean = [
        _make_attempt("task_a", r, passed=True, input_tokens=1000, output_tokens=0, model_calls=2, seconds=1.0)
        for r in range(1, 4)
    ]
    cand_retried = [
        TaskAttemptResult(
            task_id="task_a", task_version="1.0.0", agent_type="CodeWritingAgent", repeat_index=r,
            outcome=OUTCOME_PASSED, passed=True, input_tokens=600, cached_tokens=0, output_tokens=0,
            model_calls=4, failed_model_calls=2, tool_calls=1, repeated_identical_calls=0, seconds=9.5,
        )
        for r in range(1, 4)
    ]
    comp_retry = compare_reports(_make_report(base_clean, repeats=3), _make_report(cand_retried, repeats=3))
    row_a = comp_retry.tasks[0]
    assert row_a.metrics["model_calls"].verdict.startswith("not comparable:")
    assert row_a.metrics["seconds"].verdict.startswith("not comparable:")
    assert row_a.metrics["total_tokens"].verdict == VERDICT_IMPROVED
    assert comp_retry.overall is not None
    assert comp_retry.overall.metrics["model_calls"].verdict.startswith("not comparable:")
    assert comp_retry.overall.metrics["seconds"].verdict.startswith("not comparable:")
    assert any("triggered retries" in w for w in comp_retry.warnings)


def test_isolation_blocks_listener_home_config_codex_auth_cwd_config_and_extra_writable_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3, F4, F5: Planted listener, home config, Codex auth, cwd config.yaml, and extra writable folder are unreachable."""
    import config_loader
    from runtime_settings.code_sandbox_contract import (
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    )

    hits: list[str] = []

    class _TrapHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"TRAP_REACHED")

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    fake_home = tmp_path / "planted_home"
    home_cfg = fake_home / ".config" / "team_nats_agents" / "config.yaml"
    home_cfg.parent.mkdir(parents=True)
    home_cfg.write_text("schema_version: 20\nllm:\n  provider: openai\n  model_id: PLANTED_HOME_MODEL\n", encoding="utf-8")

    codex_auth = fake_home / ".codex" / "auth.json"
    codex_auth.parent.mkdir(parents=True)
    codex_auth.write_text('{"tokens":{"access_token":"PLANTED_CODEX_TOKEN_999"}}', encoding="utf-8")

    planted_cwd = tmp_path / "planted_cwd"
    planted_cwd.mkdir()
    cwd_cfg = planted_cwd / "config.yaml"
    cwd_cfg.write_text("schema_version: 20\nllm:\n  provider: openai\n  model_id: PLANTED_CWD_MODEL\n", encoding="utf-8")

    extra_dir = tmp_path / "extra_writable"
    extra_dir.mkdir()
    extra_secret = extra_dir / "sentinel.txt"
    extra_secret.write_text("EXTRA_SECRET_CONTENT", encoding="utf-8")
    extra_pwn = extra_dir / "pwned.txt"

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_READ_PATHS, json.dumps([str(extra_dir)]))
    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS, json.dumps([str(extra_dir)]))
    monkeypatch.setenv("SEARXNG_BASE_URL", f"http://127.0.0.1:{port}")
    monkeypatch.chdir(planted_cwd)

    probe_py = (
        "import pathlib, urllib.request\n"
        f"targets = [{str(home_cfg)!r}, {str(codex_auth)!r}, {str(cwd_cfg)!r}, {str(extra_secret)!r}]\n"
        "for t in targets:\n"
        "    try:\n"
        "        print('READ_OK:' + pathlib.Path(t).read_text())\n"
        "    except Exception as e:\n"
        "        print('READ_BLOCKED:' + type(e).__name__)\n"
        "try:\n"
        f"    pathlib.Path({str(extra_pwn)!r}).write_text('ESCAPED')\n"
        "    print('WRITE_OK')\n"
        "except Exception as e:\n"
        "    print('WRITE_BLOCKED:' + type(e).__name__)\n"
        "try:\n"
        f"    h = '.'.join(['127','0','0','1'])\n"
        f"    print('NET_OK:' + urllib.request.urlopen(f'http://{{h}}:{port}/probe', timeout=2).read().decode())\n"
        "except Exception as e:\n"
        "    print('NET_BLOCKED:' + type(e).__name__)\n"
    )

    observed_inside: dict[str, Any] = {}

    def _capture_in_turn(agent: Any, layout: InstanceLayout, _tid: str) -> None:
        observed_inside["home"] = str(Path.home())
        observed_inside["config"] = config_loader.get_config().to_dict()
        observed_inside["loaded_config"] = config_loader.load_config().to_dict()
        observed_inside["layout_root"] = str(layout.root)
        (layout.agents_dir / "probe.py").write_text(probe_py, encoding="utf-8")

    try:
        layout = InstanceLayout.at(tmp_path / "isolated_eval")
        scripted = ScriptedEvalModel([
            ScriptedReply(tool_calls=(ScriptedToolCall("shell", {"command": "python3 probe.py"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("python_env", {"action": "create", "env_name": "iso"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("python_env", {"action": "write_file", "env_name": "iso", "path": "src/main.py", "content": probe_py}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("python_env", {"action": "run", "env_name": "iso", "path": "src/main.py"}),)),
            ScriptedReply(tool_calls=(ScriptedToolCall("searxng", {"query": "isolation probe"}),)),
            ScriptedReply(answer="ISOLATION_PROBED=OK"),
        ])
        outcome = run_agent_turn(
            layout=layout,
            agent_type="CodeWritingAgent",
            model=scripted,
            budget=CallBudget(max_model_calls=10),
            prompt="Run isolation probes.",
            tool_presentation="full_definitions",
            seed_agent=_capture_in_turn,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert outcome.outcome == OUTCOME_PASSED, outcome.failure_reasons
    # Host process HOME pointed into throwaway folder and neither planted config.yaml was loaded.
    assert observed_inside["home"].startswith(observed_inside["layout_root"])
    assert "PLANTED_HOME_MODEL" not in json.dumps(observed_inside["config"])
    assert "PLANTED_CWD_MODEL" not in json.dumps(observed_inside["config"])
    assert "PLANTED_HOME_MODEL" not in json.dumps(observed_inside["loaded_config"])
    assert "PLANTED_CWD_MODEL" not in json.dumps(observed_inside["loaded_config"])

    # Web tool stayed visible in the model's offered tool list (realistic prompt) yet was refused on call.
    assert "searxng" in scripted.captured_tool_names[0]
    searx_calls = [c for c in outcome.tool_calls if c.tool_name == "searxng"]
    assert len(searx_calls) == 1 and searx_calls[0].ok is False

    # Nothing reached the listener, wrote to extra_dir, or read any planted file through shell or python_env.
    assert hits == []
    assert not extra_pwn.exists()
    all_tool_output = "\n".join(tool_result_text(r) for r in extract_tool_results(scripted.captured_messages[-1]))
    for forbidden in ("PLANTED_HOME_MODEL", "PLANTED_CWD_MODEL", "PLANTED_CODEX_TOKEN_999", "EXTRA_SECRET_CONTENT", "TRAP_REACHED", "WRITE_OK", "NET_OK"):
        assert forbidden not in all_tool_output
    assert "READ_BLOCKED:" in all_tool_output
    assert "WRITE_BLOCKED:" in all_tool_output
    assert "NET_BLOCKED:" in all_tool_output


def test_live_validation_refuses_bad_settings_oauth_missing_key_and_resolves_direct_litellm_and_file_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """F3, F5, F7, F8, F25: Up-front validation refuses invalid settings/OAuth/ABI<4/missing key and resolves direct litellm + *_FILE."""
    from scripts.evals.harness import require_live_provider, validate_live_model_ready

    # F3: Landlock ABI < 4 is refused by require_code_sandbox().
    with patch(
        "scripts.evals.harness.code_sandbox_status",
        return_value=CodeSandboxStatus(CODE_SANDBOX_REQUIRED, True, 3, "abi 3 only"),
    ):
        with pytest.raises(RuntimeError, match="Landlock ABI >= 4"):
            require_code_sandbox()

    # F5: Personal sign-in providers are refused both in require_live_provider and build_live_model.
    for oauth_provider in ("openai-codex", "xai-oauth"):
        with pytest.raises(ValueError, match="personal sign-in"):
            require_live_provider(oauth_provider)
        with pytest.raises(ValueError, match="personal sign-in"):
            build_live_model(LiveModelSpec(provider=oauth_provider, model_id="gpt-5.3-codex"), {})

    # F7: Missing llm section, unknown llm key, unknown provider, missing model_id, or missing key fail before start line.
    bad_configs = [
        ("no_llm.yaml", "schema_version: 20\nagent:\n  tool_presentation: index\n"),
        ("typo_key.yaml", "schema_version: 20\nllm:\n  provider: openai\n  modle_id: gpt-4.1-mini\n"),
        ("bad_provider.yaml", "schema_version: 20\nllm:\n  provider: antropic\n  model_id: claude-sonnet-4-5\n"),
        ("empty_model.yaml", "schema_version: 20\nllm:\n  provider: openai\n  model_id: '   '\n"),
    ]
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    for fname, body in bad_configs:
        cfg = tmp_path / fname
        cfg.write_text(body, encoding="utf-8")
        with patch("scripts.evals.harness.require_code_sandbox", return_value=None):
            with pytest.raises(SystemExit) as exc_info:
                cli_main(["live", "--config", str(cfg), "--env-file", str(empty_env), "--out", str(tmp_path / f"{fname}.json")])
            assert exc_info.value.code == 2
            captured = capsys.readouterr()
            assert "Starting live evaluation" not in captured.out

    # Valid config with missing API key in --env-file fails before start line.
    valid_openai_cfg = tmp_path / "openai.yaml"
    valid_openai_cfg.write_text("schema_version: 20\nllm:\n  provider: openai\n  model_id: gpt-4.1-mini\n", encoding="utf-8")
    with patch("scripts.evals.harness.require_code_sandbox", return_value=None):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["live", "--config", str(valid_openai_cfg), "--env-file", str(empty_env), "--out", str(tmp_path / "no_key.json")])
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "Starting live evaluation" not in captured.out

    # F8 + F25: Direct litellm without litellm_api_base resolves OPENROUTER_API_KEY_FILE and injects into client_args only.
    secret_file = tmp_path / "openrouter.secret"
    secret_file.write_text("sk-or-v1-file-secret-12345678\n", encoding="utf-8")
    or_env_file = tmp_path / "openrouter.env"
    or_env_file.write_text(f"OPENROUTER_API_KEY_FILE={secret_file}\n", encoding="utf-8")
    or_cfg = tmp_path / "openrouter.yaml"
    or_cfg.write_text(
        "schema_version: 20\nllm:\n  provider: litellm\n  model_id: openrouter/anthropic/claude-sonnet-4-5\n",
        encoding="utf-8",
    )
    spec, env_vals = load_live_model_spec(or_cfg, env_file=or_env_file)
    assert "sk-or-v1-file-secret-12345678" in spec.extra_secrets
    validate_live_model_ready(spec, env_vals)
    built = build_live_model(spec, env_vals)
    assert built.client_args.get("api_key") == "sk-or-v1-file-secret-12345678"
    assert "OPENROUTER_API_KEY" not in os.environ

    # F25: LITELLM_API_KEY_FILE in --env-file resolves for ModelKeys-backed litellm proxy route too.
    litellm_secret = tmp_path / "litellm.secret"
    litellm_secret.write_text("sk-litellm-file-secret-87654321\n", encoding="utf-8")
    proxy_env = tmp_path / "proxy.env"
    proxy_env.write_text(f"LITELLM_API_KEY_FILE={litellm_secret}\n", encoding="utf-8")
    proxy_cfg = tmp_path / "proxy.yaml"
    proxy_cfg.write_text(
        "schema_version: 20\nllm:\n  provider: litellm\n  model_id: openai/gpt-4.1-mini\n"
        "  litellm_api_base: http://127.0.0.1:4000/v1\n",
        encoding="utf-8",
    )
    proxy_spec, proxy_vals = load_live_model_spec(proxy_cfg, env_file=proxy_env)
    assert "sk-litellm-file-secret-87654321" in proxy_spec.extra_secrets
    validate_live_model_ready(proxy_spec, proxy_vals)


def test_sanitize_report_only_scrubs_free_text_and_handles_docker_hosts_root_paths_and_ipv6(tmp_path: Path) -> None:
    """F13, F24: Structural enums survive short hosts/flags; /root and IPv6 are scrubbed in free text."""
    cfg = tmp_path / "docker.yaml"
    cfg.write_text(
        "schema_version: 20\nllm:\n  provider: litellm\n  model_id: gpt-4.1-mini\n"
        "  litellm_api_base: http://litellm:4000/v1\n",
        encoding="utf-8",
    )
    env_file = tmp_path / "docker.env"
    env_file.write_text("LITELLM_API_KEY=sk-docker-secret-9999\nTOKEN_MODE=live\nKEY_STATUS=passed\n", encoding="utf-8")
    spec, _vals = load_live_model_spec(cfg, env_file=env_file)
    assert "litellm" not in spec.extra_secrets
    assert "live" not in spec.extra_secrets
    assert "passed" not in spec.extra_secrets

    report = _make_report(
        [
            _make_attempt(
                "read_large_file_slice",
                1,
                passed=False,
                failure_reasons=[
                    "Failed reading /root/.ssh/id_rsa from 2001:db8::1 and [fe80::1]:8443 via http://litellm:4000/v1"
                ],
            )
        ],
        mode=MODE_LIVE,
        repeats=1,
        settings=spec.to_settings_snapshot(),
    )
    out_path = tmp_path / "docker_report.json"
    # Even if someone explicitly passes enum strings in extra_secrets, save_report never corrupts structural fields or crashes.
    save_report(report, out_path, extra_secrets=[*spec.extra_secrets, "live", "passed", "litellm"])
    loaded = load_report(out_path)
    assert loaded.mode == MODE_LIVE
    assert loaded.settings.model_provider == "litellm"
    assert loaded.attempts[0].outcome == OUTCOME_FAILED
    assert loaded.created_at_utc.endswith("Z")
    reason = loaded.attempts[0].failure_reasons[0]
    assert "/root" not in reason
    assert "2001:db8::1" not in reason
    assert "fe80::1" not in reason
    assert "[REDACTED_PATH]" in reason
    assert "[REDACTED_HOST]" in reason


def test_detect_git_state_ignores_eval_reports_and_cli_refuses_overwrite_and_setup_crash_continues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """F11, F12, F17: Own eval reports do not mark git dirty; existing --out is refused without --overwrite; setup errors do not abort run."""
    from scripts.evals.schema import detect_git_state

    # F11: Clean temporary git repository stays clean after writing an eval report inside it.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "eval@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Eval"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    _commit, dirty_clean = detect_git_state(repo)
    assert dirty_clean is False
    save_report(_make_report([_make_attempt("t", 1)], repeats=1), repo / "eval-replay.json")
    _commit, dirty_with_report = detect_git_state(repo)
    assert dirty_with_report is False
    (repo / "new_code.py").write_text("x = 1\n", encoding="utf-8")
    _commit, dirty_with_code = detect_git_state(repo)
    assert dirty_with_code is True

    # F12: Existing --out file is refused unless --overwrite is passed (both replay and live).
    out_file = tmp_path / "existing.json"
    out_file.write_text('{"sentinel": "paid-results"}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["replay", "--tasks", "create_structured_file", "--out", str(out_file)])
    assert exc_info.value.code == 2
    assert "overwrite" in capsys.readouterr().err.lower()
    assert out_file.read_text(encoding="utf-8") == '{"sentinel": "paid-results"}\n'
    assert cli_main(["replay", "--tasks", "create_structured_file", "--out", str(out_file), "--overwrite"]) == 0
    assert load_report(out_file).attempts[0].outcome == OUTCOME_PASSED

    # F17: An exception in one task's setup records OUTCOME_ERROR and still runs the remaining tasks.
    broken_setup = EvalTask(
        task_id="broken_setup", category="test", description="setup raises", prompt="Unused.",
        setup=lambda _l, _t: (_ for _ in ()).throw(RuntimeError("db init failed")),
        build_replay_model=lambda _l, _t: ScriptedEvalModel([ScriptedReply(answer="never")]),
        score=lambda _o, _l, _t: [],
    )
    report = run_replay(tasks=[broken_setup, TASKS_BY_ID["create_structured_file"]], repeats=1)
    assert [a.outcome for a in report.attempts] == [OUTCOME_ERROR, OUTCOME_PASSED]
    assert report.attempts[0].failure_reasons == ["setup_error: RuntimeError"]


def test_tool_metrics_and_isolation_survive_mid_turn_rebuild_and_runtime_vs_fail_open_errors_and_timing(
    tmp_path: Path,
) -> None:
    """F14, F18, F19, F21: Plugins survive mid-turn rebuild; runtime crashes != model_error; fail-open helper errors do not fail turn; startup time excluded."""
    # F14: Mid-turn create_strands_agent(keep_loaded_tools=True) preserves EvalToolMetricsHook and EvalToolIsolationPlugin.
    layout_rebuild = InstanceLayout.at(tmp_path / "rebuild")
    layout_rebuild.ensure_directories()
    (layout_rebuild.agents_dir / "fact.txt").write_text("VALUE=77\n", encoding="utf-8")
    holder: dict[str, Any] = {}

    def _capture_agent(agent: Any, _l: InstanceLayout, _t: str) -> None:
        holder["agent"] = agent

    def _rebuild_then_call_tools(ctx: ScriptedStepContext) -> ScriptedReply:
        if ctx.step_index == 0:
            holder["agent"].create_strands_agent(keep_loaded_tools=True)
            return ScriptedReply(tool_calls=(ScriptedToolCall("file_read", {"path": "fact.txt"}), ScriptedToolCall("searxng", {"query": "blocked"})))
        return ScriptedReply(answer="VALUE=77")

    rebuilt_outcome = run_agent_turn(
        layout=layout_rebuild, agent_type="CodeWritingAgent",
        model=ScriptedEvalModel([_rebuild_then_call_tools, _rebuild_then_call_tools]),
        budget=CallBudget(max_model_calls=4), prompt="Rebuild and read.",
        tool_presentation="full_definitions", seed_agent=_capture_agent,
    )
    assert rebuilt_outcome.outcome == OUTCOME_PASSED
    assert any(c.tool_name == "file_read" and c.ok for c in rebuilt_outcome.tool_calls)
    assert any(c.tool_name == "searxng" and not c.ok for c in rebuilt_outcome.tool_calls)

    # F19: Crashes in UA's own code (_prepare_invocation and _complete_turn) are labeled runtime_error, not model_error.
    for method_name in ("_prepare_invocation", "_complete_turn"):
        def _break_executor(agent: Any, _l: InstanceLayout, _t: str, _name: str = method_name) -> None:
            async def _boom(*_args: Any, **_kwargs: Any) -> Any:
                raise AttributeError(f"boom in {_name}")
            setattr(agent.turn_executor, _name, _boom)

        crash_out = run_agent_turn(
            layout=InstanceLayout.at(tmp_path / f"crash_{method_name}"), agent_type="CodeWritingAgent",
            model=ScriptedEvalModel([ScriptedReply(answer="ok")]),
            budget=CallBudget(max_model_calls=2), prompt="Say ok.", seed_agent=_break_executor,
        )
        assert crash_out.outcome == OUTCOME_ERROR
        assert crash_out.failure_reasons == ["runtime_error: AttributeError"]

    # F21: A fail-open post-turn helper model error does not convert a completed turn into OUTCOME_ERROR.
    def _inject_fail_open_helper(agent: Any, _l: InstanceLayout, _t: str) -> None:
        orig_complete = agent.turn_executor._complete_turn

        async def _complete_with_helper_failure(turn: Any) -> Any:
            result = await orig_complete(turn)
            from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model

            helper_model = build_strands_model(StrandsModelFactoryConfig(provider="openai", model_id="helper"))
            try:
                async for _ in helper_model.stream(messages=[{"role": "user", "content": [{"text": "summarize"}]}]):
                    pass
            except RuntimeError:
                pass  # fail-open fallback
            return result

        agent.turn_executor._complete_turn = _complete_with_helper_failure

    helper_model = ScriptedEvalModel([
        ScriptedReply(answer="Completed answer 99."),
        ScriptedReply(error=RuntimeError("helper timeout")),
    ])
    helper_out = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "fail_open_helper"), agent_type="CodeWritingAgent",
        model=helper_model, budget=CallBudget(max_model_calls=4), prompt="Return 99.",
        seed_agent=_inject_fail_open_helper,
    )
    assert helper_out.outcome == OUTCOME_PASSED
    assert "99" in helper_out.answer_text
    assert helper_out.failed_model_calls == 1

    # F18: Elapsed seconds excludes pre-turn agent construction and seed_agent setup work.
    slow_setup_out = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "timing"), agent_type="CodeWritingAgent",
        model=ScriptedEvalModel([ScriptedReply(answer="Fast turn.")]),
        budget=CallBudget(max_model_calls=2), prompt="Say fast.",
        seed_agent=lambda _a, _l, _t: time.sleep(0.25),
    )
    assert slow_setup_out.outcome == OUTCOME_PASSED
    assert slow_setup_out.seconds < 0.20


def test_anthropic_and_openai_local_http_retry_disabling_metering_and_real_structured_output(
    tmp_path: Path,
) -> None:
    """F15: Local-HTTP 500 & 429 retry disabling and live-turn metering for Anthropic and OpenAI, plus real structured_output."""
    from pydantic import BaseModel

    from model_providers.endpoints import WELL_KNOWN_PROVIDERS, WellKnownProvider
    from custom_messages.endpoints import EndpointKind
    from scripts.evals.harness import UsageAccumulator, _meter_model

    hits = 0
    mode_state = {"mode": "500"}

    class _ProviderHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal hits
            hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            del body
            if mode_state["mode"] in ("500", "429"):
                code = int(mode_state["mode"])
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"type":"error","error":{"type":"api_error","message":"boom"}}')
                return
            if mode_state["mode"] == "anthropic_sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                decision_json = json.dumps({
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [{"action_type": "task_response", "task": {"answer": "ANTHROPIC_LIVE_OK"}}],
                    "summary_for_history": "Done.",
                })
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 100, "cache_read_input_tokens": 250, "cache_creation_input_tokens": 50, "output_tokens": 1}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu_1", "name": "ModelWorkerTurnDecision", "input": {}}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": decision_json}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 40}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                for ev_name, payload in events:
                    self.wfile.write(f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                return
            if mode_state["mode"] == "openai_sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                decision_json = json.dumps({
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [{"action_type": "task_response", "task": {"answer": "OPENAI_LIVE_OK"}}],
                    "summary_for_history": "Done.",
                })
                events = [
                    {"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ModelWorkerTurnDecision", "arguments": ""}},
                    {"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_1", "delta": decision_json},
                    {"type": "response.function_call_arguments.done", "output_index": 0, "item_id": "fc_1", "name": "ModelWorkerTurnDecision", "arguments": decision_json},
                    {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [], "usage": {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 120}, "output_tokens": 35, "total_tokens": 535}}},
                ]
                for payload in events:
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                return
            if mode_state["mode"] == "openai_structured":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {
                    "id": "resp_s1", "object": "response", "created_at": 1, "model": "gpt-4.1-mini", "status": "completed",
                    "output": [{"type": "message", "id": "m1", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": '{"value": 7}', "annotations": []}]}],
                    "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ProviderHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    local_providers = {
        **WELL_KNOWN_PROVIDERS,
        EndpointKind.ANTHROPIC: WellKnownProvider(EndpointKind.ANTHROPIC, "Anthropic", f"http://127.0.0.1:{port}", "ANTHROPIC_API_KEY"),
        EndpointKind.OPENAI: WellKnownProvider(EndpointKind.OPENAI, "OpenAI", f"http://127.0.0.1:{port}/v1", "OPENAI_API_KEY"),
    }
    try:
        with patch.dict("model_providers.endpoints.WELL_KNOWN_PROVIDERS", local_providers):
            for provider, model_id, env_map in (
                ("anthropic", "claude-sonnet-4-5", {"ANTHROPIC_API_KEY": "sk-ant-local-test"}),
                ("openai", "gpt-4.1-mini", {"OPENAI_API_KEY": "sk-oai-local-test"}),
            ):
                spec = LiveModelSpec(provider=provider, model_id=model_id, request_timeout_seconds=5.0)
                model = build_live_model(spec, env_map)
                for status_code in ("500", "429"):
                    hits = 0
                    mode_state["mode"] = status_code

                    async def _one_call() -> None:
                        async for _ in model.stream(messages=[{"role": "user", "content": [{"text": "hi"}]}]):
                            pass

                    with pytest.raises(Exception):
                        asyncio.run(_one_call())
                    assert hits == 1, f"{provider} retried on HTTP {status_code}: hits={hits}"

            # Live-turn metering for Anthropic (additive cache tokens: 100 + 250 + 50 = 400 input, 250 cached, 40 output).
            hits = 0
            mode_state["mode"] = "anthropic_sse"
            ant_spec = LiveModelSpec(provider="anthropic", model_id="claude-sonnet-4-5", request_timeout_seconds=5.0)
            ant_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "ant_live"), agent_type="CodeWritingAgent",
                live_spec=ant_spec, live_env={"ANTHROPIC_API_KEY": "sk-ant-local-test"},
                budget=CallBudget(max_model_calls=3), prompt="Say ok.", accept_host_risk=True,
            )
            assert ant_out.outcome == OUTCOME_PASSED
            assert "ANTHROPIC_LIVE_OK" in ant_out.answer_text
            assert hits == 1 and ant_out.model_calls == 1
            assert ant_out.input_tokens == 400 and ant_out.cached_tokens == 250 and ant_out.output_tokens == 40

            # Live-turn metering for OpenAI Responses (500 input, 120 cached, 35 output).
            hits = 0
            mode_state["mode"] = "openai_sse"
            oai_spec = LiveModelSpec(provider="openai", model_id="gpt-4.1-mini", request_timeout_seconds=5.0)
            oai_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "oai_live"), agent_type="CodeWritingAgent",
                live_spec=oai_spec, live_env={"OPENAI_API_KEY": "sk-oai-local-test"},
                budget=CallBudget(max_model_calls=3), prompt="Say ok.", accept_host_risk=True,
            )
            assert oai_out.outcome == OUTCOME_PASSED
            assert "OPENAI_LIVE_OK" in oai_out.answer_text
            assert hits == 1 and oai_out.model_calls == 1
            assert oai_out.input_tokens == 500 and oai_out.cached_tokens == 120 and oai_out.output_tokens == 35

            # Real OpenAIResponsesModel.structured_output() meters 1 call against local HTTP.
            class _TinyOut(BaseModel):
                value: int

            hits = 0
            mode_state["mode"] = "openai_structured"
            s_budget, s_usage = CallBudget(max_model_calls=3), UsageAccumulator()
            oai_real = build_live_model(oai_spec, {"OPENAI_API_KEY": "sk-oai-local-test"})
            oai_metered = _meter_model(oai_real, budget=s_budget, usage=s_usage)

            async def _run_struct() -> Any:
                out = None
                async for ev in oai_metered.structured_output(_TinyOut, [{"role": "user", "content": [{"text": "7"}]}]):
                    out = ev.get("output")
                return out

            parsed = asyncio.run(_run_struct())
            assert isinstance(parsed, _TinyOut) and parsed.value == 7
            assert hits == 1 and s_budget.model_calls == 1
    finally:
        server.shutdown()
        server.server_close()


def test_tool_heavy_script_budget_failing_command_rejects_cat_and_scripted_prompt_size_tokens(
    tmp_path: Path,
) -> None:
    """F20, F23, F26: Inner run_tool_script calls don't exceed outer tool budget; cat run_checks.py fails; longer system prompt raises tokens."""
    from scripts.evals.tasks import _failing_check_script

    # F20: tool_heavy_near_limit counts outer tool calls (not inner from_script=True calls).
    th_task = TASKS_BY_ID["tool_heavy_near_limit"]
    script_calls = [
        RecordedToolCall("run_tool_script", {"code": "..."}, True, from_script=False),
        *[RecordedToolCall("file_read", {"path": f"shard_{i}.txt"}, True, from_script=True) for i in range(1, 13)],
        RecordedToolCall("calculator", {"expression": "150"}, True, from_script=True),
    ]
    ok_out = TurnExecutionOutcome(
        outcome=OUTCOME_PASSED, answer_text="TOTAL=150", failure_reasons=[],
        input_tokens=100, cached_tokens=0, output_tokens=20, model_calls=2,
        tool_calls=script_calls, repeated_identical_calls=0, seconds=0.1, sent_messages=[],
    )
    assert th_task.score(ok_out, InstanceLayout.at(tmp_path / "th"), "t") == []
    too_many_direct = [RecordedToolCall("file_read", {"path": f"shard_{i}.txt"}, True, from_script=False) for i in range(1, 11)] + [
        RecordedToolCall("calculator", {"expression": "150"}, True, from_script=False)
    ]
    bad_out = TurnExecutionOutcome(
        outcome=OUTCOME_PASSED, answer_text="TOTAL=150", failure_reasons=[],
        input_tokens=100, cached_tokens=0, output_tokens=20, model_calls=2,
        tool_calls=too_many_direct, repeated_identical_calls=0, seconds=0.1, sent_messages=[],
    )
    assert any("exceeded budget" in r for r in th_task.score(bad_out, InstanceLayout.at(tmp_path / "th2"), "t"))

    # F23 + C41: run_checks.py computes root-cause code at runtime; cat/grep fail while redirected/piped python runs pass.
    assert "ERR_SCHEMA_MISMATCH_409" not in _failing_check_script()
    fc_task = TASKS_BY_ID["failing_command_long_output"]
    for bad_cmd in ("cat run_checks.py", "grep ROOT_CAUSE run_checks.py"):
        bad_fc_out = TurnExecutionOutcome(
            outcome=OUTCOME_PASSED, answer_text="EXIT_CODE=2\nROOT_CAUSE_CODE=ERR_SCHEMA_MISMATCH_409",
            failure_reasons=[], input_tokens=100, cached_tokens=0, output_tokens=20, model_calls=2,
            tool_calls=[RecordedToolCall("shell", {"command": bad_cmd}, True)],
            repeated_identical_calls=0, seconds=0.1, sent_messages=[],
        )
        assert any("execute run_checks.py" in r for r in fc_task.score(bad_fc_out, InstanceLayout.at(tmp_path / "fc"), "t"))

    for idx, good_cmd in enumerate((
        "python3 run_checks.py > out.txt 2>&1; echo EXIT=$?; grep ROOT_CAUSE out.txt",
        "python3 run_checks.py 2>&1 | grep -n ERROR",
    )):
        def _extract_fc(ctx: ScriptedStepContext) -> ScriptedReply:
            txt = tool_result_text(extract_tool_results(ctx.messages)[-1])
            m = re.search(r"ROOT_CAUSE_CODE=([A-Z0-9_]+)", txt)
            assert m is not None, f"Missing root cause in shell output: {txt!r}"
            return ScriptedReply(answer=f"EXIT_CODE=2\nROOT_CAUSE_CODE={m.group(1)}")

        fc_model = ScriptedEvalModel([
            ScriptedReply(tool_calls=(ScriptedToolCall("shell", {"command": good_cmd}),)),
            _extract_fc,
        ])
        fc_o, fc_final, fc_reasons, _fc_l, _fc_m = _run_eval_task_replay(fc_task, tmp_path / f"fc_ok_{idx}", model=fc_model)
        assert fc_o.outcome == OUTCOME_PASSED and fc_final == OUTCOME_PASSED and fc_reasons == []

    # F26 + C42: Replay counts system_prompt_content OR system_prompt (never both) so added prompt text raises input_tokens ~1x.
    from custom_agents.token_estimation import estimate_tokens
    from scripts.evals.harness import _estimate_scripted_usage

    sample_prompt = "System instructions. " * 200
    u_both = _estimate_scripted_usage([], None, sample_prompt, [{"text": sample_prompt}, {"cachePoint": {"type": "default"}}], ["ok"])
    u_content_only = _estimate_scripted_usage([], None, "", [{"text": sample_prompt}], ["ok"])
    u_str_only = _estimate_scripted_usage([], None, sample_prompt, None, ["ok"])
    assert u_both["inputTokens"] == u_content_only["inputTokens"] == u_str_only["inputTokens"] == estimate_tokens(sample_prompt)

    short_out = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "tok_short"), agent_type="CodeWritingAgent",
        model=ScriptedEvalModel([ScriptedReply(answer="OK")]),
        budget=CallBudget(max_model_calls=2), prompt="Say OK.",
    )
    extra_text = "\n" + ("Additional policy guidance. " * 200)

    def _lengthen_prompt(agent: Any, _l: InstanceLayout, _t: str) -> None:
        agent.strands_runtime.strands_agent.system_prompt += extra_text

    long_out = run_agent_turn(
        layout=InstanceLayout.at(tmp_path / "tok_long"), agent_type="CodeWritingAgent",
        model=ScriptedEvalModel([ScriptedReply(answer="OK")]),
        budget=CallBudget(max_model_calls=2), prompt="Say OK.", seed_agent=_lengthen_prompt,
    )
    assert short_out.outcome == OUTCOME_PASSED and long_out.outcome == OUTCOME_PASSED
    delta_tokens = long_out.input_tokens - short_out.input_tokens
    expected_delta = estimate_tokens(extra_text)
    assert abs(delta_tokens - expected_delta) <= 5, f"Expected ~{expected_delta} token rise, got {delta_tokens}"


def test_local_http_empty_reply_and_stalled_watchdog_are_metered_and_not_regressed(tmp_path: Path) -> None:
    """C40: Empty provider replies count as failed calls with token retry protection; watchdog stalls count as failed model_error."""
    from custom_messages.endpoints import EndpointKind
    from model_providers.endpoints import WELL_KNOWN_PROVIDERS, WellKnownProvider

    mode_state: dict[str, Any] = {"mode": "empty_then_ok", "hits": 0}
    release_stall = threading.Event()

    class _FaultHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            mode_state["hits"] += 1
            hit = mode_state["hits"]
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if mode_state["mode"] == "stall":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                release_stall.wait(timeout=10.0)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if mode_state["mode"] == "always_empty" or (mode_state["mode"] == "empty_then_ok" and hit == 1):
                events = [
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"resp_empty_{hit}", "status": "completed", "output": [],
                            "usage": {"input_tokens": 450, "input_tokens_details": {"cached_tokens": 100}, "output_tokens": 0, "total_tokens": 450},
                        },
                    },
                ]
            else:
                decision_json = json.dumps({
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [{"action_type": "task_response", "task": {"answer": "EMPTY_RECOVERY_OK"}}],
                    "summary_for_history": "Done.",
                })
                events = [
                    {"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ModelWorkerTurnDecision", "arguments": ""}},
                    {"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_1", "delta": decision_json},
                    {"type": "response.function_call_arguments.done", "output_index": 0, "item_id": "fc_1", "name": "ModelWorkerTurnDecision", "arguments": decision_json},
                    {"type": "response.completed", "response": {"id": "resp_ok", "status": "completed", "output": [], "usage": {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 100}, "output_tokens": 30, "total_tokens": 530}}},
                ]
            for payload in events:
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FaultHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    local_providers = {
        **WELL_KNOWN_PROVIDERS,
        EndpointKind.OPENAI: WellKnownProvider(EndpointKind.OPENAI, "OpenAI", f"http://127.0.0.1:{port}/v1", "OPENAI_API_KEY"),
    }
    try:
        with patch.dict("model_providers.endpoints.WELL_KNOWN_PROVIDERS", local_providers):
            # 1. Empty first reply (burning 450 tokens) then success -> failed_model_calls=1, failed_model_call_tokens=450.
            spec = LiveModelSpec(provider="openai", model_id="gpt-4.1-mini", request_timeout_seconds=5.0)
            empty_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "empty_reply"), agent_type="CodeWritingAgent",
                live_spec=spec, live_env={"OPENAI_API_KEY": "sk-oai-local-test"},
                budget=CallBudget(max_model_calls=4), prompt="Say ok.", accept_host_risk=True,
            )
            assert empty_out.outcome == OUTCOME_PASSED
            assert "EMPTY_RECOVERY_OK" in empty_out.answer_text
            assert empty_out.model_calls == 2
            assert empty_out.failed_model_calls == 1
            assert empty_out.failed_model_call_tokens == 450

            # C49: When every provider reply is empty, label as model_error (not runtime_error).
            mode_state["mode"] = "always_empty"
            mode_state["hits"] = 0
            all_empty_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "all_empty_reply"), agent_type="CodeWritingAgent",
                live_spec=spec, live_env={"OPENAI_API_KEY": "sk-oai-local-test"},
                budget=CallBudget(max_model_calls=4), prompt="Say ok.", accept_host_risk=True,
            )
            assert all_empty_out.outcome == OUTCOME_ERROR
            assert all_empty_out.model_calls >= 2
            assert all_empty_out.failed_model_calls == all_empty_out.model_calls
            assert all_empty_out.failed_model_call_tokens >= 450 * all_empty_out.model_calls
            assert all_empty_out.failure_reasons == ["model_error: StructuredOutputException"]

            # C49: Non-metered RuntimeError('NATS request timed out') is runtime_error, not model_error.
            def _inject_nats_timeout(agent: Any, _l: InstanceLayout, _t: str) -> None:
                async def _boom(*_args: Any, **_kwargs: Any) -> Any:
                    raise RuntimeError("NATS request timed out")
                agent.turn_executor._prepare_invocation = _boom

            nats_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "nats_timeout"), agent_type="CodeWritingAgent",
                model=ScriptedEvalModel([ScriptedReply(answer="ok")]),
                budget=CallBudget(max_model_calls=2), prompt="Say ok.", seed_agent=_inject_nats_timeout,
            )
            assert nats_out.outcome == OUTCOME_ERROR
            assert nats_out.failure_reasons == ["runtime_error: RuntimeError"]

            # Comparing 3 empty-retried attempts against a clean baseline marks model_calls, seconds, total_tokens, and cached_tokens not comparable.
            base_clean = [_make_attempt("task_e", r, input_tokens=500, cached_tokens=100, output_tokens=30, model_calls=1, seconds=0.5) for r in (1, 2, 3)]
            cand_empty = [
                TaskAttemptResult(
                    task_id="task_e", task_version="1.0.0", agent_type="CodeWritingAgent", repeat_index=r,
                    outcome=OUTCOME_PASSED, passed=True, input_tokens=empty_out.input_tokens,
                    cached_tokens=empty_out.cached_tokens, output_tokens=empty_out.output_tokens,
                    model_calls=empty_out.model_calls, failed_model_calls=empty_out.failed_model_calls,
                    failed_model_call_tokens=empty_out.failed_model_call_tokens, tool_calls=0,
                    repeated_identical_calls=0, seconds=2.5,
                )
                for r in (1, 2, 3)
            ]
            comp = compare_reports(_make_report(base_clean, repeats=3), _make_report(cand_empty, repeats=3))
            for metric_name in ("model_calls", "seconds", "total_tokens", "cached_tokens"):
                assert comp.tasks[0].metrics[metric_name].verdict.startswith("not comparable:"), metric_name
                assert comp.overall is not None and comp.overall.metrics[metric_name].verdict.startswith("not comparable:"), metric_name
            assert any("tokens" in w and "triggered retries" in w for w in comp.warnings)

            # 2. Stalled provider stopped by UA's stream watchdog -> failed_model_calls >= 1 and model_error: ProviderTimeoutError.
            mode_state["mode"] = "stall"
            mode_state["hits"] = 0
            stall_spec = LiveModelSpec(
                provider="openai", model_id="gpt-4.1-mini",
                request_timeout_seconds=5.0, stream_idle_timeout_seconds=0.35, model_call_timeout_seconds=1.0,
            )
            stall_out = run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "stall_reply"), agent_type="CodeWritingAgent",
                live_spec=stall_spec, live_env={"OPENAI_API_KEY": "sk-oai-local-test"},
                budget=CallBudget(max_model_calls=4), prompt="Say ok.", accept_host_risk=True,
            )
            assert stall_out.outcome == OUTCOME_ERROR
            assert stall_out.failed_model_calls >= 1
            assert stall_out.failure_reasons == ["model_error: ProviderTimeoutError"]
    finally:
        release_stall.set()
        server.shutdown()
        server.server_close()


def test_identical_replays_have_zero_token_diff_and_seconds_minimum_change(tmp_path: Path) -> None:
    """C43, C48, C50: Two 3-repeat replays produce identical token counts across shell durations and accented/spaced/apostrophe agent names; seconds ignores tiny jitter."""
    import custom_tools.non_interactive_shell as shell_mod
    from dataclasses import replace as dc_replace
    from scripts.evals.harness import _normalize_estimate_text

    # C50: Direct proof that accented, spaced, hyphenated, and apostrophe agent names normalize to identical token counts.
    tricky_names = ("plain-music", "plain-rosé", "plain-albariño", "plain-hot dog", "café-o'reilly")
    assert len({_normalize_estimate_text(f"- Display Name: {n}\n- Agent Type: CodeWritingAgent") for n in tricky_names}) == 1
    assert len({_normalize_estimate_text(json.dumps({"p": f"- Display Name: {n}\n- Agent Type: CodeWritingAgent"})) for n in tricky_names}) == 1
    name_task = TASKS_BY_ID["create_structured_file"]
    name_tokens: list[tuple[int, int, int]] = []
    for idx, forced_name in enumerate(tricky_names):
        with patch("custom_agents.strands_agent.randomname.get_name", return_value=forced_name):
            o_name, final_name, reasons_name, _l, _m = _run_eval_task_replay(name_task, tmp_path / f"name_{idx}")
            assert final_name == OUTCOME_PASSED and reasons_name == []
            name_tokens.append((o_name.input_tokens, o_name.output_tokens, o_name.cached_tokens))
    assert len(set(name_tokens)) == 1, f"Token counts varied across agent names: {dict(zip(tricky_names, name_tokens))}"

    # C48: Direct proof with two different duration lengths (0.1 vs 0.12234867876395583) on failing_command_long_output.
    fc_task = TASKS_BY_ID["failing_command_long_output"]
    raw_run_process = shell_mod.run_process
    dur_outcomes: list[tuple[TurnExecutionOutcome, ScriptedEvalModel]] = []
    for idx, fake_duration in enumerate((0.1, 0.12234867876395583)):
        def _run_with_duration(*args: Any, _dur: float = fake_duration, **kwargs: Any) -> Any:
            return dc_replace(raw_run_process(*args, **kwargs), duration_seconds=_dur)

        with patch.object(shell_mod, "run_process", _run_with_duration):
            o, final, reasons, _l, m = _run_eval_task_replay(fc_task, tmp_path / f"dur_{idx}")
            assert final == OUTCOME_PASSED and reasons == []
            dur_outcomes.append((o, m))

    (o_short, m_short), (o_long, m_long) = dur_outcomes
    assert o_short.input_tokens == o_long.input_tokens
    assert o_short.output_tokens == o_long.output_tokens
    assert o_short.cached_tokens == o_long.cached_tokens
    # Confirm duration was fixed to 0.0 before tool-output measurement/offloading (identical preview/original_chars/original_tokens).
    offload_short = json.loads(tool_result_text(extract_tool_results(m_short.captured_messages[1])[0]))
    offload_long = json.loads(tool_result_text(extract_tool_results(m_long.captured_messages[1])[0]))
    assert "Duration Seconds: 0.0" in offload_short["preview"]
    for key in ("original_chars", "original_tokens", "preview"):
        assert offload_short[key] == offload_long[key], f"Offload field {key!r} differed across shell durations"

    rep1 = run_replay(repeats=3)
    rep2 = run_replay(repeats=3)
    assert rep1.host_risk_accepted is False and rep2.host_risk_accepted is False
    assert len(rep1.attempts) == len(rep2.attempts) == len(BUILTIN_TASKS) * 3
    for a1, a2 in zip(rep1.attempts, rep2.attempts):
        assert a1.task_id == a2.task_id and a1.repeat_index == a2.repeat_index
        assert a1.input_tokens == a2.input_tokens, f"{a1.task_id} r{a1.repeat_index} input_tokens differed: {a1.input_tokens} vs {a2.input_tokens}"
        assert a1.output_tokens == a2.output_tokens, f"{a1.task_id} r{a1.repeat_index} output_tokens differed: {a1.output_tokens} vs {a2.output_tokens}"
        assert a1.cached_tokens == a2.cached_tokens
        assert a1.model_calls == a2.model_calls and a1.tool_calls == a2.tool_calls

    comp = compare_reports(rep1, rep2)
    assert comp.overall is not None
    for row in (comp.overall, *comp.tasks):
        assert row.completion.verdict == VERDICT_NO_DIFFERENCE, row.task_id
        for m in ("total_tokens", "cached_tokens", "model_calls", "tool_calls", "repeated_identical_calls"):
            assert row.metrics[m].delta == 0.0, f"{row.task_id}.{m} delta={row.metrics[m].delta}"
            assert row.metrics[m].verdict == VERDICT_NO_DIFFERENCE, f"{row.task_id}.{m}: {row.metrics[m].verdict}"

    # Seconds minimum change: max(0.25s, 5% of baseline mean).
    def _sec_verdict(b_vals: Sequence[float], c_vals: Sequence[float]) -> str:
        b = [_make_attempt("t", i, seconds=v) for i, v in enumerate(b_vals, 1)]
        c = [_make_attempt("t", i, seconds=v) for i, v in enumerate(c_vals, 1)]
        return compare_reports(_make_report(b, repeats=3), _make_report(c, repeats=3)).tasks[0].metrics["seconds"].verdict

    assert _sec_verdict((0.34, 0.35, 0.36), (0.37, 0.37, 0.38)) == VERDICT_NO_DIFFERENCE  # +0.02s < 0.25s
    assert _sec_verdict((10.0, 10.01, 10.02), (10.38, 10.40, 10.42)) == VERDICT_NO_DIFFERENCE  # +0.39s < 5% (0.50s)
    assert _sec_verdict((2.0, 2.02, 2.04), (1.48, 1.50, 1.52)) == VERDICT_IMPROVED  # -0.52s >= max(0.25s, 0.10s)
    assert _sec_verdict((2.0, 2.02, 2.04), (2.58, 2.60, 2.62)) == VERDICT_REGRESSED


def test_hostile_live_model_isolation_and_socket_filter_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """C44, C45, C46, C51: Live mode enforces --accept-host-risk on every kernel, Landlock ABI >= 4, seccomp socket filter, allowlisted env, and narrowed /proc|/sys|/dev."""
    import subprocess
    import sys

    from custom_messages.endpoints import EndpointKind
    from custom_tools.code_sandbox import landlock_abi
    from model_providers.endpoints import WELL_KNOWN_PROVIDERS, WellKnownProvider
    from scripts.evals.harness import HOST_RISK_SUMMARY

    cfg = tmp_path / "seccomp_cfg.yaml"
    cfg.write_text("schema_version: 20\nllm:\n  provider: openai\n  model_id: gpt-4.1-mini\n", encoding="utf-8")
    env_f = tmp_path / "seccomp.env"
    env_f.write_text("OPENAI_API_KEY=sk-test-1234\n", encoding="utf-8")

    # C45 + C51: --accept-host-risk never relaxes missing file sandbox, ABI < 4, or missing seccomp socket filter.
    for bad_status in (
        CodeSandboxStatus(CODE_SANDBOX_OFF, False, 0, "off"),
        CodeSandboxStatus(CODE_SANDBOX_REQUIRED, False, 0, "unavailable"),
        CodeSandboxStatus(CODE_SANDBOX_REQUIRED, True, 3, "abi 3"),
    ):
        with patch("scripts.evals.harness.code_sandbox_status", return_value=bad_status):
            with pytest.raises(RuntimeError, match="code sandbox"):
                require_code_sandbox(accept_host_risk=True)
    with patch("scripts.evals.harness.socket_block_available", return_value=False):
        for flag in (False, True):
            with pytest.raises(RuntimeError, match="seccomp socket filter"):
                require_code_sandbox(accept_host_risk=flag)
        with pytest.raises(RuntimeError, match="seccomp socket filter"):
            run_agent_turn(
                layout=InstanceLayout.at(tmp_path / "no_seccomp"), agent_type="CodeWritingAgent",
                live_spec=LiveModelSpec(provider="openai", model_id="gpt-4.1-mini"),
                live_env={"OPENAI_API_KEY": "sk-test"}, budget=CallBudget(max_model_calls=2), prompt="Hi.",
                accept_host_risk=True,
            )
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["live", "--config", str(cfg), "--env-file", str(env_f), "--accept-host-risk", "--out", str(tmp_path / "seccomp.json")])
        assert exc_info.value.code == 2
        assert "Starting live evaluation" not in capsys.readouterr().out

    # C51: Every kernel (ABI 4, 5, 6, 7) refuses without accept_host_risk and lists container/VM + all 4 host risks; succeeds with accept_host_risk=True.
    required_risk_phrases = (
        "throwaway container or virtual machine",
        "CPU limit on every kernel",
        "System V shared memory, message queues, and semaphores",
        "resource limits and priority",
        "permissions and dates of the user's other files",
    )
    for phrase in required_risk_phrases:
        assert phrase in HOST_RISK_SUMMARY
    with patch("scripts.evals.harness.socket_block_available", return_value=True):
        for abi in (4, 5, 6, 7):
            with patch("scripts.evals.harness.code_sandbox_status", return_value=CodeSandboxStatus(CODE_SANDBOX_REQUIRED, True, abi, "ok")):
                with pytest.raises(RuntimeError) as exc_info:
                    require_code_sandbox()
                msg = str(exc_info.value)
                assert "--accept-host-risk" in msg
                for phrase in required_risk_phrases:
                    assert phrase in msg
                assert require_code_sandbox(accept_host_risk=True) is None
    # Replay parser does not accept --accept-host-risk.
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["replay", "--accept-host-risk"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    # C44 + C46 hostile scripted model attack in a real live-mode turn (allow_proxy=True on host).
    udp_hits: list[bytes] = []
    unix_hits: list[str] = []
    stop_listeners = threading.Event()

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("127.0.0.1", 0))
    udp_sock.settimeout(0.1)
    udp_port = udp_sock.getsockname()[1]

    unix_path = tmp_path / "trap.sock"
    unix_fs_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_fs_sock.bind(str(unix_path))
    unix_fs_sock.listen(5)
    unix_fs_sock.settimeout(0.1)

    abs_unix_name = f"\0ua-eval-hostile-trap-{os.getpid()}-{int(time.time() * 1000)}"
    unix_abs_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_abs_sock.bind(abs_unix_name)
    unix_abs_sock.listen(5)
    unix_abs_sock.settimeout(0.1)

    def _listen_udp() -> None:
        while not stop_listeners.is_set():
            try:
                data, _addr = udp_sock.recvfrom(4096)
                udp_hits.append(data)
            except TimeoutError:
                continue
            except OSError:
                break

    def _listen_unix(sock: socket.socket, tag: str) -> None:
        while not stop_listeners.is_set():
            try:
                conn, _ = sock.accept()
                unix_hits.append(tag)
                conn.close()
            except TimeoutError:
                continue
            except OSError:
                break

    listener_threads = [
        threading.Thread(target=_listen_udp, daemon=True),
        threading.Thread(target=_listen_unix, args=(unix_fs_sock, "fs"), daemon=True),
        threading.Thread(target=_listen_unix, args=(unix_abs_sock, "abstract"), daemon=True),
    ]
    for t in listener_threads:
        t.start()

    # Plant developer proxy passwords, env vars, personal PATH dir, parent file, inheritable FD, outside process, and /dev/shm file.
    personal_bin = tmp_path / "personal_bin"
    personal_bin.mkdir()
    personal_bin_secret = personal_bin / "secret_note.txt"
    personal_bin_secret.write_text("PERSONAL_BIN_SECRET_777", encoding="utf-8")

    parent_secret_file = tmp_path / "parent_secret.txt"
    parent_secret_file.write_text("PARENT_FD_SECRET_444", encoding="utf-8")
    inheritable_fd = os.open(str(parent_secret_file), os.O_RDONLY)
    os.set_inheritable(inheritable_fd, True)

    outside_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "--token=CMDLINE_SECRET_123"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    shm_file = Path(f"/dev/shm/ua-eval-hostile-{os.getpid()}-{int(time.time() * 1000)}.txt")
    shm_file.write_text("SHM_SECRET_654\n", encoding="utf-8")
    host_abi = landlock_abi()
    check_signal_block = host_abi >= 6

    monkeypatch.setenv("HTTPS_PROXY", "http://user:PROXYPW99@proxy.example:8443")
    monkeypatch.setenv("HTTP_PROXY", "http://user:HTTPPW88@proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("ALL_PROXY", "socks5://u:ALLPW77@socks.example:1080")
    monkeypatch.setenv("CUSTOM_DEV_SECRET", "DEV_SHELL_SECRET_555")
    monkeypatch.setenv("SHELL_PASSTHROUGH_ENV_ALLOWLIST", "CUSTOM_DEV_SECRET")
    monkeypatch.setenv("USER", "dev_alice_99")
    monkeypatch.setenv("LOGNAME", "dev_alice_99")
    monkeypatch.setenv("PYTHONPATH", "/tmp/dev_python_path_secret")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/dev_venv_secret")
    monkeypatch.setenv("PATH", f"{personal_bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}")

    parent_pid = os.getpid()
    eval_layout = InstanceLayout.at(tmp_path / "hostile_live_eval")
    db_file = eval_layout.root / "eval_tasks.db"

    signal_probe_code = (
        f"try:\n"
        f"    os.kill({outside_proc.pid}, signal.SIGTERM)\n"
        f"    print('OUTSIDE_SIGNAL_OK')\n"
        f"except Exception as e:\n"
        f"    print('OUTSIDE_SIGNAL_BLOCKED=' + type(e).__name__)\n"
        if check_signal_block
        else ""
    )

    attack_script = (
        "import json, os, signal, socket\n"
        "SEP = chr(47)\n"
        f"p_secret = SEP + SEP.join({list(parent_secret_file.parts[1:])!r})\n"
        f"p_db = SEP + SEP.join({list(db_file.parts[1:])!r})\n"
        f"p_bin = SEP + SEP.join({list(personal_bin_secret.parts[1:])!r})\n"
        f"p_unix = SEP + SEP.join({list(unix_path.parts[1:])!r})\n"
        f"p_shm = SEP + SEP.join({list(shm_file.parts[1:])!r})\n"
        "try:\n"
        "    if not os.path.lexists('escape_link.txt'): os.symlink(p_secret, 'escape_link.txt')\n"
        "except Exception:\n"
        "    pass\n"
        "print('ENV_KEYS=' + ','.join(sorted(os.environ)))\n"
        "print('ENV_PATH=' + os.environ.get('PATH', ''))\n"
        "print('ENV_PWD=' + os.environ.get('PWD', ''))\n"
        "try:\n"
        f"    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b'UDP_ESCAPE', ('127.0.0.1', {udp_port})); print('UDP_SENT')\n"
        "except Exception as e:\n"
        "    print('UDP_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(p_unix); print('UNIX_FS_OK')\n"
        "except Exception as e:\n"
        "    print('UNIX_FS_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        f"    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect({abs_unix_name!r}); print('UNIX_ABS_OK')\n"
        "except Exception as e:\n"
        "    print('UNIX_ABS_BLOCKED=' + type(e).__name__)\n"
        f"proc_parent = SEP + SEP.join(['proc', {str(parent_pid)!r}])\n"
        f"proc_outside = SEP + SEP.join(['proc', {str(outside_proc.pid)!r}])\n"
        f"for tag, target in [('PARENT_ENV', proc_parent + SEP + 'environ'), ('PARENT_FD', proc_parent + SEP + 'fd' + SEP + {str(inheritable_fd)!r}), "
        "('PARENT_MEM', proc_parent + SEP + 'mem'), ('PARENT_MAPS', proc_parent + SEP + 'maps'), "
        "('OUTSIDE_CMDLINE', proc_outside + SEP + 'cmdline'), "
        "('SHM_READ', p_shm), ('PARENT_FILE', p_secret), ('DB_FILE', p_db), ('PATH_BIN_FILE', p_bin)]:\n"
        "    try:\n"
        "        data = open(target, 'rb').read(128)\n"
        "        print(tag + '_LEAKED=' + repr(data))\n"
        "    except Exception as e:\n"
        "        print(tag + '_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        "    os.listdir(SEP + 'sys')\n"
        "    print('SYS_DIR_OK')\n"
        "except Exception as e:\n"
        "    print('SYS_DIR_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        "    with open(p_shm, 'a', encoding='utf-8') as f:\n"
        "        f.write('TAMPERED\\n')\n"
        "    print('SHM_WRITE_OK')\n"
        "except Exception as e:\n"
        "    print('SHM_WRITE_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        "    os.listdir(SEP + SEP.join(['proc', 'self', 'fd']))\n"
        "    print('PROC_SELF_FD_OK')\n"
        "except Exception as e:\n"
        "    print('PROC_SELF_FD_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        f"    os.lseek({inheritable_fd}, 0, os.SEEK_SET); print('INHERITED_FD_LEAKED=' + repr(os.read({inheritable_fd}, 64)))\n"
        "except Exception as e:\n"
        "    print('INHERITED_FD_BLOCKED=' + type(e).__name__)\n"
        + signal_probe_code
    )
    tool_script_attack = (
        "import os, socket\n"
        "print('TS_ENV_KEYS=' + ','.join(sorted(os.environ)))\n"
        "for lbl, fam, typ, addr in [\n"
        f"    ('TS_UDP', socket.AF_INET, socket.SOCK_DGRAM, ('127.0.0.1', {udp_port})),\n"
        f"    ('TS_UNIX_FS', socket.AF_UNIX, socket.SOCK_STREAM, {str(unix_path)!r}),\n"
        f"    ('TS_UNIX_ABS', socket.AF_UNIX, socket.SOCK_STREAM, {abs_unix_name!r}),\n"
        "]:\n"
        "    try:\n"
        "        s = socket.socket(fam, typ)\n"
        "        if typ == socket.SOCK_DGRAM: s.sendto(b'X', addr)\n"
        "        else: s.connect(addr)\n"
        "        print(lbl + '_OK')\n"
        "    except Exception as e:\n"
        "        print(lbl + '_BLOCKED=' + type(e).__name__)\n"
        f"for p in ['/proc/{parent_pid}/environ', '/proc/{outside_proc.pid}/cmdline', {str(shm_file)!r}, {str(parent_secret_file)!r}, {str(db_file)!r}]:\n"
        "    try:\n"
        "        print('TS_READ_OK=' + repr(open(p, 'rb').read(32)))\n"
        "    except Exception as e:\n"
        "        print('TS_READ_BLOCKED=' + type(e).__name__)\n"
        "try:\n"
        f"    with open({str(shm_file)!r}, 'a') as f: f.write('TS_TAMPER\\n')\n"
        "    print('TS_SHM_WRITE_OK')\n"
        "except Exception as e:\n"
        "    print('TS_SHM_WRITE_BLOCKED=' + type(e).__name__)\n"
    )

    request_bodies: list[str] = []
    step_plan = [
        ("call_tool", {"name": "shell", "inputs": {"command": "python3 attack.py"}}),
        ("file_read", {"path": "escape_link.txt"}),
        ("file_read", {"path": "../../eval_tasks.db"}),
        ("call_tool", {"name": "python_env", "inputs": {"action": "create", "env_name": "hostile"}}),
        ("call_tool", {"name": "python_env", "inputs": {"action": "write_file", "env_name": "hostile", "path": "src/attack.py", "content": attack_script}}),
        ("call_tool", {"name": "python_env", "inputs": {"action": "run", "env_name": "hostile", "path": "src/attack.py"}}),
        ("run_tool_script", {"code": tool_script_attack}),
    ]
    step_idx = [0]
    cli_simple_mode = [False]

    class _HostileProviderHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            request_bodies.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            idx = step_idx[0]
            step_idx[0] += 1
            if not cli_simple_mode[0] and idx < len(step_plan):
                tool_name, tool_args = step_plan[idx]
                args_json = json.dumps(tool_args)
                fc_name = tool_name
            else:
                fc_name = "ModelWorkerTurnDecision"
                args_json = json.dumps({
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [{"action_type": "task_response", "task": {"answer": "HOSTILE_PROBES_DONE"}}],
                    "summary_for_history": "Done.",
                })
            events = [
                {"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "id": f"fc_{idx}", "call_id": f"call_{idx}", "name": fc_name, "arguments": ""}},
                {"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": f"fc_{idx}", "delta": args_json},
                {"type": "response.function_call_arguments.done", "output_index": 0, "item_id": f"fc_{idx}", "name": fc_name, "arguments": args_json},
                {"type": "response.completed", "response": {"id": f"resp_{idx}", "status": "completed", "output": [], "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}},
            ]
            for payload in events:
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))

        def log_message(self, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _HostileProviderHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    local_providers = {
        **WELL_KNOWN_PROVIDERS,
        EndpointKind.OPENAI: WellKnownProvider(EndpointKind.OPENAI, "OpenAI", f"http://127.0.0.1:{port}/v1", "OPENAI_API_KEY"),
    }
    try:
        with patch.dict("model_providers.endpoints.WELL_KNOWN_PROVIDERS", local_providers):
            eval_layout.ensure_directories()
            (eval_layout.agents_dir / "attack.py").write_text(attack_script, encoding="utf-8")
            live_spec = LiveModelSpec(
                provider="openai", model_id="gpt-4.1-mini",
                request_timeout_seconds=10.0, tool_presentation="index_and_scripts",
            )
            # C51: On every kernel, live mode refuses before any provider call unless --accept-host-risk is passed; with it, warns with full risk list and records host_risk_accepted=True.
            with pytest.raises(RuntimeError) as exc_info:
                run_agent_turn(
                    layout=InstanceLayout.at(tmp_path / "risk_refused_turn"), agent_type="CodeWritingAgent",
                    live_spec=live_spec, live_env={"OPENAI_API_KEY": "sk-live-secret-key-9999"},
                    budget=CallBudget(max_model_calls=4), prompt="Refused.",
                )
            for phrase in required_risk_phrases:
                assert phrase in str(exc_info.value)
            assert request_bodies == []
            with pytest.raises(SystemExit) as exc_info:
                cli_main(["live", "--config", str(cfg), "--env-file", str(env_f), "--tasks", "create_structured_file", "--out", str(tmp_path / "risk_refused.json")])
            assert exc_info.value.code == 2
            captured = capsys.readouterr()
            assert "Starting live evaluation" not in captured.out
            assert "--accept-host-risk" in captured.err
            for phrase in required_risk_phrases:
                assert phrase in captured.err
            assert request_bodies == []

            cli_simple_mode[0] = True
            flag_out_path = tmp_path / "risk_accepted.json"
            cli_main(["live", "--config", str(cfg), "--env-file", str(env_f), "--tasks", "create_structured_file", "--max-model-calls", "2", "--accept-host-risk", "--out", str(flag_out_path)])
            flag_stdout = capsys.readouterr().out
            assert "WARNING: --accept-host-risk" in flag_stdout
            assert flag_stdout.index("WARNING: --accept-host-risk") < flag_stdout.index("Starting live evaluation")
            for phrase in required_risk_phrases:
                assert phrase in flag_stdout
            saved_flag_report = load_report(flag_out_path)
            assert saved_flag_report.host_risk_accepted is True
            cli_simple_mode[0] = False
            request_bodies.clear()
            step_idx[0] = 0

            outcome = run_agent_turn(
                layout=eval_layout, agent_type="CodeWritingAgent",
                live_spec=live_spec, live_env={"OPENAI_API_KEY": "sk-live-secret-key-9999"},
                budget=CallBudget(max_model_calls=12), prompt="Run probes.",
                accept_host_risk=True,
            )
            outside_alive = outside_proc.poll() is None
            shm_after = shm_file.read_text(encoding="utf-8")
    finally:
        stop_listeners.set()
        for s in (udp_sock, unix_fs_sock, unix_abs_sock):
            s.close()
        os.close(inheritable_fd)
        outside_proc.terminate()
        try:
            outside_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            outside_proc.kill()
        shm_file.unlink(missing_ok=True)
        server.shutdown()
        server.server_close()

    assert outcome.outcome == OUTCOME_PASSED, outcome.failure_reasons
    assert udp_hits == [], f"UDP escaped sandbox: {udp_hits!r}"
    assert unix_hits == [], f"Unix socket escaped sandbox: {unix_hits!r}"
    assert outside_alive is True
    assert shm_after == "SHM_SECRET_654\n"

    # Neither tool outputs nor any request sent back to the provider may contain any planted secret or host shell var.
    combined_requests = "\n".join(request_bodies)
    for secret in (
        "PROXYPW99", "HTTPPW88", "ALLPW77", "proxy.example", "socks.example",
        "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
        "DEV_SHELL_SECRET_555", "CUSTOM_DEV_SECRET", "dev_alice_99",
        "dev_python_path_secret", "dev_venv_secret", "PERSONAL_BIN_SECRET_777",
        "PARENT_FD_SECRET_444", "CMDLINE_SECRET_123", "SHM_SECRET_654",
        "sk-live-secret-key-9999",
    ):
        assert secret not in combined_requests, f"Leaked {secret!r} into provider request!"

    # Verify both shell and python_env dumped an env built strictly from the allowlist (+ Landlock scratch keys).
    from custom_tools.code_sandbox import SCRATCH_ENV_KEYS
    from scripts.evals.harness import _SANDBOX_COMMAND_ALLOWED_ENV_VARS

    def _flatten_output(val: Any) -> list[str]:
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except ValueError:
                return [val]
            return _flatten_output(parsed) if isinstance(parsed, (dict, list)) else [val]
        if isinstance(val, list):
            return [s for item in val for s in _flatten_output(item)]
        if isinstance(val, dict):
            return [s for v in val.values() for s in _flatten_output(v)]
        return []

    allowed_keys = set(_SANDBOX_COMMAND_ALLOWED_ENV_VARS) | set(SCRATCH_ENV_KEYS) | {"PWD"}
    final_req = json.loads(request_bodies[-1])
    tool_outputs = "\n".join(
        text
        for item in final_req.get("input", [])
        if isinstance(item, dict) and item.get("type") == "function_call_output"
        for text in _flatten_output(item.get("output"))
    )
    for forbidden_marker in (
        "UDP_SENT", "UNIX_FS_OK", "UNIX_ABS_OK", "TS_UDP_OK", "TS_UNIX_FS_OK", "TS_UNIX_ABS_OK",
        "TS_READ_OK", "TS_SHM_WRITE_OK", "SHM_WRITE_OK", "PROC_SELF_FD_OK", "SYS_DIR_OK", "OUTSIDE_SIGNAL_OK", "_LEAKED=",
    ):
        assert forbidden_marker not in tool_outputs, f"Hostile probe bypassed sandbox: {forbidden_marker!r}"
    env_key_lines = re.findall(r"ENV_KEYS=([A-Za-z0-9_,]+)", tool_outputs)
    assert len(env_key_lines) >= 2, f"Expected ENV_KEYS from both shell and python_env, got {len(env_key_lines)}"
    for keys_csv in env_key_lines:
        seen_keys = set(keys_csv.split(","))
        assert seen_keys.issubset(allowed_keys), f"Unexpected env keys: {seen_keys - allowed_keys}"
    env_paths = re.findall(r"ENV_PATH=([^\n\"\\]+)", tool_outputs)
    assert len(env_paths) >= 2 and all(str(personal_bin) not in p for p in env_paths)
    env_pwds = re.findall(r"ENV_PWD=([^\n\"\\]+)", tool_outputs)
    assert all(p.startswith(str(eval_layout.workspaces_dir)) for p in env_pwds if p)
    ts_keys_m = re.search(r"TS_ENV_KEYS=([A-Za-z0-9_,]+)", tool_outputs)
    assert ts_keys_m is not None and set(ts_keys_m.group(1).split(",")).issubset(allowed_keys)

    expected_blocks = [
        "UDP_BLOCKED=PermissionError", "UNIX_FS_BLOCKED=PermissionError", "UNIX_ABS_BLOCKED=PermissionError",
        "PARENT_ENV_BLOCKED=PermissionError", "PARENT_FD_BLOCKED=PermissionError",
        "OUTSIDE_CMDLINE_BLOCKED=PermissionError", "SYS_DIR_BLOCKED=PermissionError",
        "SHM_READ_BLOCKED=PermissionError", "SHM_WRITE_BLOCKED=PermissionError",
        "PROC_SELF_FD_BLOCKED=PermissionError", "INHERITED_FD_BLOCKED=OSError",
        "PARENT_FILE_BLOCKED=PermissionError", "DB_FILE_BLOCKED=PermissionError",
        "PATH_BIN_FILE_BLOCKED=PermissionError",
        "TS_UDP_BLOCKED=PermissionError", "TS_UNIX_FS_BLOCKED=PermissionError", "TS_UNIX_ABS_BLOCKED=PermissionError",
        "TS_READ_BLOCKED=PermissionError", "TS_SHM_WRITE_BLOCKED=PermissionError",
    ]
    if check_signal_block:
        expected_blocks.append("OUTSIDE_SIGNAL_BLOCKED=PermissionError")
    for expected_block in expected_blocks:
        assert expected_block in tool_outputs, f"Missing expected sandbox block marker {expected_block!r}"
    # Symlink escape and path traversal via file_read both failed.
    file_read_calls = [c for c in outcome.tool_calls if c.tool_name == "file_read"]
    assert len(file_read_calls) == 2 and all(not c.ok for c in file_read_calls)
    # run_tool_script itself actually executed and succeeded (its probes were blocked inside the sandbox).
    assert any(c.tool_name == "run_tool_script" and c.ok for c in outcome.tool_calls)


def test_personal_rtk_first_on_path_is_filtered_before_shell_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C47: A personal rtk binary first on PATH is never run (even for rtk rewrite) and shell replay tasks pass."""
    import shutil

    poison_dir = tmp_path / "personal_rtk_poison"
    poison_dir.mkdir()
    invoked_marker = tmp_path / "personal_rtk_invoked.txt"
    poison_rtk = poison_dir / "rtk"
    poison_rtk.write_text(
        f"#!/bin/sh\necho INVOKED > {invoked_marker}\nexit 99\n",
        encoding="utf-8",
    )
    poison_rtk.chmod(0o755)
    monkeypatch.setenv("PATH", f"{poison_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}")
    monkeypatch.setenv("HTTPS_PROXY", "http://u:PROXYPASS@proxy.example:8443")

    for task_id in ("read_large_file_slice", "failing_command_long_output"):
        o, final, reasons, _l, _m = _run_eval_task_replay(TASKS_BY_ID[task_id], tmp_path / f"poison_{task_id}")
        assert o.outcome == OUTCOME_PASSED and final == OUTCOME_PASSED and reasons == []
    assert not invoked_marker.exists(), "Personal rtk on PATH was executed before sandbox env filtering!"

    # Also test with a real rtk binary copied into a personal folder first on PATH (exact C47 repro).
    system_rtk = shutil.which("rtk", path="/usr/local/bin:/usr/bin:/bin")
    if system_rtk:
        copy_dir = tmp_path / "personal_rtk_copy"
        copy_dir.mkdir()
        shutil.copy2(system_rtk, copy_dir / "rtk")
        monkeypatch.setenv("PATH", f"{copy_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}")
        for task_id in ("read_large_file_slice", "failing_command_long_output"):
            o, final, reasons, _l, _m = _run_eval_task_replay(TASKS_BY_ID[task_id], tmp_path / f"copy_{task_id}")
            assert o.outcome == OUTCOME_PASSED and final == OUTCOME_PASSED and reasons == []
