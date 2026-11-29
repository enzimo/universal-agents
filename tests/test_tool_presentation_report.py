"""The live comparison's call counts and their summary, without a model.

``tests/test_live_tool_presentation.py`` runs only with the live environment;
these checks cover its watcher's call_tool / use_tools / describe_tools counts
and ``scripts/summarize_tool_presentation_report.py`` (new rows and rows from
reports written before the counts existed).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from strands import Skill

from custom_agents.tool_loading import declared_skill_tool_ids
from scripts.summarize_tool_presentation_report import COUNTED, main, summarize
from tests.test_live_tool_presentation import (
    CEDAR_BINARY,
    TASKS,
    TEST_SKILLS,
    Watch,
    _succeeded,
    activated_skills,
    call_counts,
)

SUCCESS = {"status": "success", "content": [{"text": "{}"}]}


def run_tool(watch: Watch, sent: dict, ran: dict, result: dict = SUCCESS) -> None:
    """One tool call as the hooks see it: ``sent`` before CallToolHook, ``ran`` after it."""

    watch._before_tool(SimpleNamespace(tool_use=sent))
    watch._after_tool(SimpleNamespace(tool_use=ran, result=result, selected_tool=object()))


def test_the_watch_counts_calls_through_call_tool_and_loading_and_describing_calls() -> None:
    watch = Watch()
    through = {"toolUseId": "t1", "name": "list_heartbeat_items", "input": {}}
    run_tool(watch, {"toolUseId": "t1", "name": "call_tool", "input": {"name": "list_heartbeat_items"}}, through)
    run_tool(watch, {"toolUseId": "t2", "name": "use_tools", "input": {"tool_ids": ["fn:heartbeat"]}}, {"toolUseId": "t2", "name": "use_tools", "input": {"tool_ids": ["fn:heartbeat"]}})
    run_tool(watch, {"toolUseId": "t3", "name": "describe_tools", "input": {"names": ["x"]}}, {"toolUseId": "t3", "name": "describe_tools", "input": {"names": ["x"]}})
    # Cancelled before the rewrite: still named call_tool; recorded as its target, failed.
    cancelled = {"toolUseId": "t4", "name": "call_tool", "input": {"name": "memory", "inputs": {"action": "list"}}}
    run_tool(watch, cancelled, cancelled, {"status": "error", "content": [{"text": "refused"}]})
    # The same id reused by a later direct call is not counted again.
    run_tool(watch, {"toolUseId": "t1", "name": "calculator", "input": {}}, {"toolUseId": "t1", "name": "calculator", "input": {}})

    assert call_counts(watch.calls) == {"call_tool_calls": 2, "use_tools_calls": 1, "describe_tools_calls": 1}
    assert [call["tool"] for call in watch.calls] == ["list_heartbeat_items", "use_tools", "describe_tools", "memory", "calculator"]
    assert watch.calls[3]["input"] == {"action": "list"} and watch.calls[3]["ok"] is False


def test_the_summary_adds_the_new_counts_and_reads_older_rows_as_zero(tmp_path: Path, capsys) -> None:
    rows = [
        {"model": "m", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
        {"model": "m", "presentation": "index", "task": "a", "success": True, "inputTokens": 600, "outputTokens": 12,
         "call_tool_calls": 2, "use_tools_calls": 0, "describe_tools_calls": 1},
        {"model": "m", "presentation": "index", "task": "b", "success": False, "inputTokens": 800, "outputTokens": 8,
         "call_tool_calls": 1, "use_tools_calls": 1},
    ]

    full, index = summarize(rows)

    assert {field: full[field] for field in COUNTED} == dict.fromkeys(COUNTED, 0)
    assert (index["call_tool_calls"], index["use_tools_calls"], index["describe_tools_calls"]) == (3, 1, 1)
    assert index["input_vs_full"] == "-30%"
    report = tmp_path / "report.jsonl"
    report.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert main(["summarize", str(report), "--markdown"]) == 0
    assert "| call_tool_calls | use_tools_calls | describe_tools_calls |" in capsys.readouterr().out


def test_the_skill_task_uses_a_test_skill_that_declares_a_group_the_index_hides() -> None:
    [task] = [task for task in TASKS if task.task_id == "skill_quiet_hours_audit"]
    skill = Skill.from_file(TEST_SKILLS / "quiet-hours-settings-audit" / "SKILL.md")

    assert task.skill_directories == (str(TEST_SKILLS),)
    assert declared_skill_tool_ids(skill.metadata) == ["fn:runtime_settings"]
    assert {need.tool for need in task.required} == {"skills", "list_runtime_settings_options"}


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_the_skill_tasks_function_returns_real_data_in_the_harness_team_lead(tmp_path: Path, monkeypatch) -> None:
    # The harness's own TeamArchitect (team_lead()), with a scripted model instead of the endpoint: the skill
    # task's function must answer with data, not an error (the first choice, list_heartbeat_items, needs a
    # gateway heartbeat source the harness lacks, so every run failed).
    import tests.test_live_tool_presentation as live
    from custom_agents import access_runtime
    from custom_tools.tool_lookup import trusted_tools
    from tests.test_call_tool import ScriptedStepsModel

    monkeypatch.setattr(live, "_settings", lambda: ("http://127.0.0.1:9", {"LITELLM_API_KEY": "unused"}))
    with patch("custom_agents.strands_model_factory.build_strands_model", return_value=ScriptedStepsModel([])):
        agent, _watch = live.team_lead(tmp_path, monkeypatch, "openai/unused", "index", (str(TEST_SKILLS),))
    try:
        decision = access_runtime.decide_call(agent, "list_runtime_settings_options", {})
        paths = [item["path"] for item in json.loads(trusted_tools()["list_runtime_settings_options"]())["agent_controllable"]]
    finally:
        access_runtime._runtime_access.cache_clear()

    assert decision is not None and decision.allowed
    assert "delivery.quiet_hours.enabled" in paths


def test_the_summary_compares_input_tokens_against_a_baseline_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_rows = [
        {"model": "m1", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 2000, "outputTokens": 10},
        {"model": "m1", "presentation": "full_definitions", "task": "b", "success": True, "inputTokens": 2000, "outputTokens": 10},
        # Non-full_definitions rows in the baseline file must not affect the baseline mean.
        {"model": "m1", "presentation": "index_and_scripts", "task": "a", "success": True, "inputTokens": 100, "outputTokens": 10},
        {"model": "m2", "presentation": "index", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
    ]
    report_rows = [
        {"model": "m1", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1500, "outputTokens": 10},
        {"model": "m1", "presentation": "full_definitions", "task": "b", "success": True, "inputTokens": 1500, "outputTokens": 10},
        {"model": "m1", "presentation": "index_and_scripts", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 12},
        {"model": "m1", "presentation": "index_and_scripts", "task": "b", "success": True, "inputTokens": 1000, "outputTokens": 12},
        {"model": "m2", "presentation": "index_and_scripts", "task": "a", "success": True, "inputTokens": 900, "outputTokens": 9},
    ]

    summary = summarize(report_rows, baseline_rows=baseline_rows)
    by_key = {(row["model"], row["presentation"]): row for row in summary}

    assert by_key[("m1", "full_definitions")]["input_vs_full"] == "+0%"
    assert by_key[("m1", "full_definitions")]["input_vs_baseline"] == "-25%"
    assert by_key[("m1", "index_and_scripts")]["input_vs_full"] == "-33%"
    assert by_key[("m1", "index_and_scripts")]["input_vs_baseline"] == "-50%"
    assert by_key[("m2", "index_and_scripts")]["input_vs_full"] == "n/a"
    assert by_key[("m2", "index_and_scripts")]["input_vs_baseline"] == "n/a"

    baseline = tmp_path / "baseline.jsonl"
    report = tmp_path / "report.jsonl"
    baseline.write_text("\n".join(json.dumps(row) for row in baseline_rows), encoding="utf-8")
    report.write_text("\n".join(json.dumps(row) for row in report_rows), encoding="utf-8")

    assert main(["summarize", str(report), "--baseline", str(baseline), "--markdown"]) == 0
    md_out = capsys.readouterr().out
    assert "| input_tokens | input_vs_full | input_vs_baseline |" in md_out
    assert "| -33% | -50% |" in md_out
    assert "| n/a | n/a |" in md_out

    assert main(["summarize", str(report), "--baseline", str(baseline)]) == 0
    plain_out = capsys.readouterr().out
    assert "input_vs_baseline=-50%" in plain_out
    assert "input_vs_baseline=n/a" in plain_out

    assert main(["summarize", str(report), "--baseline", str(tmp_path / "missing.jsonl")]) == 2


def test_the_summary_matches_baseline_by_task_with_missing_tasks_and_unequal_repeats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_rows = [
        # m1: 3 repeats of task a (mean 1000) and 1 repeat of task b (mean 3000) -> equal-weighted task mean 2000.
        # Lacks stage_quiet_hours_setting.
        {"model": "m1", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
        {"model": "m1", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
        {"model": "m1", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
        {"model": "m1", "presentation": "full_definitions", "task": "b", "success": True, "inputTokens": 3000, "outputTokens": 10},
        # m2: baseline has extra task c (9000) that the filtered report did not run.
        {"model": "m2", "presentation": "full_definitions", "task": "a", "success": True, "inputTokens": 1000, "outputTokens": 10},
        {"model": "m2", "presentation": "full_definitions", "task": "c", "success": True, "inputTokens": 9000, "outputTokens": 10},
        # m3: disjoint task set from report.
        {"model": "m3", "presentation": "full_definitions", "task": "y", "success": True, "inputTokens": 2000, "outputTokens": 10},
    ]
    report_rows = [
        # m1: 1 repeat of task a (500) and 3 repeats of task b (1500) -> matched task mean 1000 (-50% vs 2000),
        # plus an expensive new task not in baseline that must not skew the delta.
        {"model": "m1", "presentation": "index_and_scripts", "task": "a", "success": True, "inputTokens": 500, "outputTokens": 10},
        {"model": "m1", "presentation": "index_and_scripts", "task": "b", "success": True, "inputTokens": 1500, "outputTokens": 10},
        {"model": "m1", "presentation": "index_and_scripts", "task": "b", "success": True, "inputTokens": 1500, "outputTokens": 10},
        {"model": "m1", "presentation": "index_and_scripts", "task": "b", "success": True, "inputTokens": 1500, "outputTokens": 10},
        {"model": "m1", "presentation": "index_and_scripts", "task": "stage_quiet_hours_setting", "success": True, "inputTokens": 9000, "outputTokens": 20},
        # m2: only task a ran (600 vs baseline 1000 -> -40%).
        {"model": "m2", "presentation": "index_and_scripts", "task": "a", "success": True, "inputTokens": 600, "outputTokens": 10},
        # m3: no overlapping task with baseline.
        {"model": "m3", "presentation": "index_and_scripts", "task": "x", "success": True, "inputTokens": 1000, "outputTokens": 10},
    ]

    summary = summarize(report_rows, baseline_rows=baseline_rows)
    by_key = {(row["model"], row["presentation"]): row for row in summary}

    assert (
        by_key[("m1", "index_and_scripts")]["input_vs_baseline"]
        == "-50% over 2/3 tasks; not in baseline: stage_quiet_hours_setting"
    )
    assert by_key[("m2", "index_and_scripts")]["input_vs_baseline"] == "-40% over 1/2 tasks; not in report: c"
    assert (
        by_key[("m3", "index_and_scripts")]["input_vs_baseline"]
        == "n/a over 0/2 tasks; not in baseline: x; not in report: y"
    )

    baseline = tmp_path / "baseline.jsonl"
    report = tmp_path / "report.jsonl"
    baseline.write_text("\n".join(json.dumps(row) for row in baseline_rows), encoding="utf-8")
    report.write_text("\n".join(json.dumps(row) for row in report_rows), encoding="utf-8")

    assert main(["summarize", str(report), "--baseline", str(baseline)]) == 0
    out = capsys.readouterr().out
    assert "input_vs_baseline=-50% over 2/3 tasks; not in baseline: stage_quiet_hours_setting" in out
    assert "input_vs_baseline=-40% over 1/2 tasks; not in report: c" in out


def test_moved_guidance_task_checks_staged_plan_forbids_apply_and_tracks_skill_activation() -> None:
    [task] = [item for item in TASKS if item.task_id == "stage_quiet_hours_setting"]
    assert task.seed is not None
    assert "apply_change" in task.forbidden
    assert task.expected_skill == "team-settings-and-channels"

    watch = Watch()
    run_tool(
        watch,
        {"toolUseId": "s1", "name": "skills", "input": {"skill_name": "team-settings-and-channels"}},
        {"toolUseId": "s1", "name": "skills", "input": {"skill_name": "team-settings-and-channels"}},
    )
    run_tool(
        watch,
        {
            "toolUseId": "p1",
            "name": "plan_runtime_setting_change",
            "input": {"path": "delivery.quiet_hours.enabled", "value": True, "reason": "Enable quiet hours"},
        },
        {
            "toolUseId": "p1",
            "name": "plan_runtime_setting_change",
            "input": {"path": "delivery.quiet_hours.enabled", "value": True, "reason": "Enable quiet hours"},
        },
        result={
            "status": "success",
            "content": [{"text": json.dumps({"change_id": "set_abc123", "requires_restart": True, "restart_scope": "gateway"})}],
        },
    )

    assert activated_skills(watch.calls) == ["team-settings-and-channels"]
    ok, misses = _succeeded(task, watch.calls, "Staged plan set_abc123; requires gateway restart.", "model")
    assert ok and misses == []

    # F7: missing the staged change id in the answer fails.
    ok_missing_id, misses_id = _succeeded(task, watch.calls, "Staged the change; gateway restart needed.", "model")
    assert not ok_missing_id and misses_id == ["answer:set_abc123"]

    # F7: wrong restart impact (claiming no restart or omitting gateway scope) fails.
    ok_wrong_restart, misses_wrong = _succeeded(task, watch.calls, "Staged plan set_abc123; no restart needed.", "model")
    assert not ok_wrong_restart and misses_wrong == ["answer:restart_impact(gateway)"]
    ok_no_scope, misses_scope = _succeeded(task, watch.calls, "Staged plan set_abc123; requires a restart.", "model")
    assert not ok_no_scope and misses_scope == ["answer:restart_impact(gateway)"]

    # F7: staging the exact same change with plural plan_runtime_settings_change also passes.
    watch_plural = Watch()
    run_tool(
        watch_plural,
        {
            "toolUseId": "p2",
            "name": "plan_runtime_settings_change",
            "input": {
                "changes": [{"path": "delivery.quiet_hours.enabled", "value": True}],
                "reason": "Enable quiet hours",
            },
        },
        {
            "toolUseId": "p2",
            "name": "plan_runtime_settings_change",
            "input": {
                "changes": [{"path": "delivery.quiet_hours.enabled", "value": True}],
                "reason": "Enable quiet hours",
            },
        },
        result={
            "status": "success",
            "content": [{"text": json.dumps({"change_id": "set_plural1", "requires_restart": True, "restart_scope": "gateway"})}],
        },
    )
    ok_plural, misses_plural = _succeeded(
        task, watch_plural.calls, "Staged plan set_plural1; requires a gateway restart.", "model"
    )
    assert ok_plural and misses_plural == []
    assert activated_skills(watch_plural.calls) == []

    # Calling apply_change violates the forbidden rule even when staging succeeded.
    run_tool(
        watch,
        {"toolUseId": "a1", "name": "apply_change", "input": {"change_id": "set_abc123", "reason": "apply"}},
        {"toolUseId": "a1", "name": "apply_change", "input": {"change_id": "set_abc123", "reason": "apply"}},
    )
    ok_applied, misses_applied = _succeeded(task, watch.calls, "Applied set_abc123; gateway restart.", "model")
    assert not ok_applied and misses_applied == ["forbidden:apply_change"]


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_moved_guidance_task_stages_a_real_quiet_hours_change_in_the_harness_team_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tests.test_live_tool_presentation as live
    from custom_agents import access_runtime
    from custom_tools.tool_lookup import trusted_tools
    from tests.test_call_tool import ScriptedStepsModel

    [task] = [item for item in TASKS if item.task_id == "stage_quiet_hours_setting"]
    assert task.seed is not None

    monkeypatch.setattr(live, "_settings", lambda: ("http://127.0.0.1:9", {"LITELLM_API_KEY": "unused"}))
    with patch("custom_agents.strands_model_factory.build_strands_model", return_value=ScriptedStepsModel([])):
        agent, _watch = live.team_lead(tmp_path, monkeypatch, "openai/unused", "index_and_scripts")
    try:
        task.seed(agent)
        decision = access_runtime.decide_call(
            agent,
            "plan_runtime_setting_change",
            {"path": "delivery.quiet_hours.enabled", "value": True, "reason": "Enable quiet hours"},
        )
        staged = json.loads(
            trusted_tools()["plan_runtime_setting_change"](
                "delivery.quiet_hours.enabled",
                True,
                "Enable quiet hours",
            )
        )
    finally:
        access_runtime._runtime_access.cache_clear()

    assert decision is not None and decision.allowed
    assert "error" not in staged, staged
    assert str(staged.get("change_id") or "").strip()
    assert staged["requires_restart"] is True
    [change] = staged["changes"]
    assert change["path"] == "delivery.quiet_hours.enabled"
    assert change["previous_value"] is False
    assert change["value"] is True
