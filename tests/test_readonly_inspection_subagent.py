"""Tests for bounded, disposable-context read-only sub-agent inspection (inspect_with_subagent)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from strands.hooks import BeforeToolCallEvent
from strands.models import Model

import custom_tools.registry  # noqa: F401
from access_catalog.catalog import load_catalog
from custom_agents import access_runtime
from custom_agents.readonly_inspection_subagent import (
    HARD_MAX_STEPS,
    HARD_MAX_SUMMARY_CHARS,
    HARD_MAX_TIMEOUT_SECONDS,
    HARD_MAX_TOOL_CALLS,
    HARD_MAX_TOTAL_TOKENS,
    MIN_MAX_STEPS,
    READONLY_SUBAGENT_ALLOWED_TOOLS,
    ReadonlyInspectionLimits,
    _IN_READONLY_INSPECTION_SUBAGENT,
    _select_subagent_model,
    run_readonly_inspection,
)
from custom_agents.strands_team import AGENT_TYPE_MAP, create_strands_agent
from custom_agents.tool_index import MAX_INDEX_SENTENCE_CHARS, SCRIPT_EXCLUDED_TOOLS, first_sentence, script_inputs
from custom_agents.turn_provenance import (
    classify_tool_call,
    inspect_strands_messages_provenance,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_tools.readonly_inspection_tools import inspect_with_subagent
from custom_tools.tool_stop import ToolStop
from tests.task_work_support import set_agent_ref
from ua_kernel.instance_layout import InstanceLayout, workspace_scope

CATALOG = load_catalog(None)
TEAM = "team_ro_inspect"
ALICE = "usr_alice"
BOB = "usr_bob"


class _ScriptedSubagentModel(Model):
    """Deterministic Strands Model driving tool_use and final-text responses."""

    def __init__(self, steps: list[dict], *, sleep_seconds: float = 0.0) -> None:
        self.config: dict = {"cache_config": {"enabled": True, "ttl": "5m"}}
        self._steps = list(steps)
        self._sleep_seconds = sleep_seconds
        self.seen_tool_specs: list[list[str]] = []
        self.seen_messages: list[list[dict]] = []

    def update_config(self, **kwargs) -> None:
        self.config.update(kwargs)

    def get_config(self) -> dict:
        return dict(self.config)

    async def structured_output(self, *_a, **_k):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **_kw):
        del system_prompt
        self.seen_tool_specs.append(sorted(spec["name"] for spec in (tool_specs or [])))
        self.seen_messages.append(list(messages))
        if self._sleep_seconds > 0:
            await asyncio.sleep(self._sleep_seconds)
        idx = min(len(self.seen_tool_specs) - 1, len(self._steps) - 1)
        step = self._steps[idx]
        yield {"messageStart": {"role": "assistant"}}
        if "tool_calls" in step:
            if step.get("text"):
                yield {"contentBlockDelta": {"delta": {"text": str(step["text"])}}}
                yield {"contentBlockStop": {}}
            for call_idx, call in enumerate(step["tool_calls"]):
                tid = call.get("id") or f"sub_call_{idx}_{call_idx}"
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": tid, "name": call["name"]}}}}
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": json.dumps(call.get("input") or {})}}
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            if "usage" in step:
                yield {"metadata": {"usage": step["usage"]}}
            return
        yield {"contentBlockDelta": {"delta": {"text": str(step.get("text") or "")}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": step.get("stop", "end_turn")}}
        if "usage" in step:
            yield {"metadata": {"usage": step["usage"]}}


def _build_real_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, agent_type: str = "CodeWritingAgent"):
    instance_root = tmp_path / "instance"
    db_path = tmp_path / f"{agent_type}.db"
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(instance_root))
    cfg = dict(AGENT_TYPE_MAP[agent_type])
    cfg.update(
        {
            "team_id": TEAM,
            "is_team_lead": agent_type == "TeamArchitect",
            "named_agent_type": agent_type,
            "authorization_config": {"enabled": False},
            "task_history_db_path": str(db_path),
            "storage_sqlite_path": str(db_path),
            "instance_root": str(instance_root),
            "workspace_dir": str(InstanceLayout.at(instance_root).workspaces_dir),
            "compaction_model_provider": None,
            "compaction_model_id": None,
        }
    )
    stub_main = _ScriptedSubagentModel([{"text": "main"}])
    with patch("custom_agents.strands_agent.UniversalAgent.configure_model", return_value=stub_main):
        agent = create_strands_agent(cfg)
    set_agent_ref(agent)
    return agent, InstanceLayout.at(instance_root)


def _bind_verified_person_task(agent, *, task_id: str, person_id: str) -> Task:
    task = Task(task_id=task_id, problem_statement="Inspect files", task_type=MessageMetaType.REQUEST)
    header = MessageHeader(
        message_id=f"msg_{task_id}",
        from_agent_id="gateway",
        response_routing_key="gateway",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    meta = MessageMeta(
        conversation_id=f"conv_{task_id}",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=person_id),
    )
    agent.task_manager.add_task(task, header=header, meta=meta, owner_person_id=person_id)
    agent.task_manager.task_state.current_in_progress_task_id = task_id
    return task


def test_catalog_provider_and_script_exclusion_invariants() -> None:
    tool = CATALOG.tools["fn:readonly_inspection"]
    assert tool.tool_sets == ("agent_runtime",)
    assert CATALOG.functions["inspect_with_subagent"].tool_id == "fn:readonly_inspection"
    assert "fn:readonly_inspection" in SCRIPT_EXCLUDED_TOOLS
    assert script_inputs(CATALOG, "inspect_with_subagent") is None
    assert not (
        READONLY_SUBAGENT_ALLOWED_TOOLS
        & {"file_write", "file_edit", "file_move", "shell", "python_env", "delegate_to_agent", "call_tool", "run_tool_script", "inspect_with_subagent"}
    )
    doc_first = first_sentence(getattr(inspect_with_subagent, "tool_spec", {}).get("description", ""))
    assert doc_first and len(doc_first) <= MAX_INDEX_SENTENCE_CHARS

    # Verify hard lower/upper-bound clamping.
    clamped_low = ReadonlyInspectionLimits(max_steps=1).clamped()
    assert clamped_low.max_steps == MIN_MAX_STEPS == 2
    clamped = ReadonlyInspectionLimits(
        max_steps=999,
        max_tool_calls=999,
        max_total_tokens=999_999,
        timeout_seconds=999.0,
        max_summary_chars=99_999,
    ).clamped()
    assert clamped.max_steps == HARD_MAX_STEPS
    assert clamped.max_tool_calls == HARD_MAX_TOOL_CALLS
    assert clamped.max_total_tokens == HARD_MAX_TOTAL_TOKENS
    assert clamped.timeout_seconds == HARD_MAX_TIMEOUT_SECONDS
    assert clamped.max_summary_chars == HARD_MAX_SUMMARY_CHARS


def test_disposable_subagent_scans_files_enforces_readonly_intersection_and_records_durable_taint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    decided_tools: list[str] = []
    orig_before = access_runtime.AccessDecisionHook.before_tool_call

    async def _watch(self, event: BeforeToolCallEvent) -> None:
        decided_tools.append(str(event.tool_use.get("name")))
        await orig_before(self, event)

    monkeypatch.setattr(access_runtime.AccessDecisionHook, "before_tool_call", _watch)

    agent, layout = _build_real_agent(tmp_path, monkeypatch)
    _bind_verified_person_task(agent, task_id="task_ro_scan_1", person_id=ALICE)

    # Seed Alice's workspace files and Bob's private file.
    alice_scope = workspace_scope(layout.workspaces_dir, ALICE)
    (alice_scope.home / "src").mkdir(parents=True, exist_ok=True)
    (alice_scope.home / "src" / "a.py").write_text("ALPHA_TOKEN = 'alpha-123'\n", encoding="utf-8")
    (alice_scope.home / "src" / "b.py").write_text("BETA_TOKEN = 'beta-456'\n", encoding="utf-8")

    bob_scope = workspace_scope(layout.workspaces_dir, BOB)
    bob_scope.home.mkdir(parents=True, exist_ok=True)
    bob_secret = bob_scope.home / "secret.txt"
    bob_secret.write_text("BOB_PRIVATE_SECRET\n", encoding="utf-8")

    sub_model = _ScriptedSubagentModel(
        [
            {
                "tool_calls": [
                    {"name": "file_read", "input": {"path": "src/a.py"}},
                    {"name": "file_read", "input": {"path": "src/b.py"}},
                    {"name": "file_read", "input": {"path": str(bob_secret)}},
                ],
                "usage": {"inputTokens": 400, "outputTokens": 120, "totalTokens": 520},
            },
            {
                "text": "Found ALPHA_TOKEN in src/a.py:1 and BETA_TOKEN in src/b.py:1; Bob's file was refused.",
                "usage": {"inputTokens": 600, "outputTokens": 80, "totalTokens": 680},
            },
        ]
    )

    caller_strands = agent.strands_runtime.strands_agent
    caller_strands.messages = [{"role": "user", "content": [{"text": "parent turn message"}]}]
    invocation_state: dict = {"request_state": {}}
    caller_stop = ToolStop(agent_id=agent.id, task_id="task_ro_scan_1")

    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                invocation_state,
                question="Where are ALPHA_TOKEN and BETA_TOKEN defined?",
                target_hints=["src/a.py", "src/b.py"],
                allowed_tools=["file_read", "file_write", "shell", "inspect_with_subagent", "run_tool_script"],
                caller_tool_stop=caller_stop,
                model_override=sub_model,
            )
        )

    assert run.status == "success"
    assert "ALPHA_TOKEN" in run.summary
    # Strict read-only intersection: mutating/execution/recursive tools were stripped!
    assert run.allowed_tools == ["file_read"]
    assert set(run.ignored_requested_tools) >= {"file_write", "shell", "inspect_with_subagent", "run_tool_script"}
    assert sub_model.seen_tool_specs[0] == ["file_read"]
    # Every inner call passed through AccessDecisionHook on the caller's Strands agent!
    assert decided_tools.count("file_read") == 3
    # Bob's private file was refused by workspace ownership boundary!
    assert run.inner_calls[0]["ok"] is True
    assert run.inner_calls[1]["ok"] is True
    assert run.inner_calls[2]["ok"] is False
    # Caller's main message transcript stayed completely clean (disposable context)!
    assert len(caller_strands.messages) == 1
    assert "ALPHA_TOKEN" not in str(caller_strands.messages)
    # Caller request_state tracked real sub-agent token usage!
    assert invocation_state["request_state"]["readonly_subagent_usage"]["runs"] == 1
    assert invocation_state["request_state"]["readonly_subagent_usage"]["tool_calls"] == 3
    assert invocation_state["request_state"]["readonly_subagent_usage"]["steps"] == 2
    assert run.input_tokens == 1000
    assert run.output_tokens == 200
    assert run.total_tokens == 1200
    assert invocation_state["request_state"]["readonly_subagent_usage"]["input_tokens"] == 1000
    assert invocation_state["request_state"]["readonly_subagent_usage"]["total_tokens"] == 1200
    assert not caller_stop.is_requested()

    # Consistent with direct file_read and run_tool_script: workspace file_read does NOT falsely taint.
    assert run.external_content_tainted is False
    assert run.taint_sources == []
    assert classify_tool_call("inspect_with_subagent", tool_result=run.payload()) == (False, [])


def test_subagent_access_hook_refusal_caps_timeout_and_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deny_flag = {"active": False}
    orig_before = access_runtime.AccessDecisionHook.before_tool_call

    async def _conditional_deny(self, event: BeforeToolCallEvent) -> None:
        if deny_flag["active"]:
            event.cancel_tool = "Access denied by policy for test"
            return
        await orig_before(self, event)

    monkeypatch.setattr(access_runtime.AccessDecisionHook, "before_tool_call", _conditional_deny)

    agent, layout = _build_real_agent(tmp_path, monkeypatch)
    _bind_verified_person_task(agent, task_id="task_ro_caps", person_id=ALICE)
    alice_scope = workspace_scope(layout.workspaces_dir, ALICE)
    alice_scope.home.mkdir(parents=True, exist_ok=True)
    (alice_scope.home / "notes.txt").write_text("hello world\n", encoding="utf-8")

    caller_strands = agent.strands_runtime.strands_agent
    caller_stop = ToolStop(agent_id=agent.id, task_id="task_ro_caps")

    # 1. Recursion guard refuses nested call immediately without running tools.
    tok = _IN_READONLY_INSPECTION_SUBAGENT.set(True)
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            rec_run = asyncio.run(
                run_readonly_inspection(
                    agent,
                    caller_strands,
                    {"request_state": {}},
                    question="Recursive attempt",
                    caller_tool_stop=caller_stop,
                )
            )
    finally:
        _IN_READONLY_INSPECTION_SUBAGENT.reset(tok)
    assert rec_run.status == "error"
    assert "Recursive" in (rec_run.error or "")
    assert rec_run.no_tools_executed is True
    assert "event=readonly_subagent_recursion_refused" in caplog.text
    assert classify_tool_call("inspect_with_subagent", tool_result=rec_run.payload()) == (False, [])

    # 2. AccessDecisionHook refusal on caller's agent blocks inner call inside sub-agent.
    deny_flag["active"] = True
    try:
        with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
            deny_model = _ScriptedSubagentModel(
                [
                    {"tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}]},
                    {"text": "Access was denied."},
                ]
            )
            deny_run = asyncio.run(
                run_readonly_inspection(
                    agent,
                    caller_strands,
                    {"request_state": {}},
                    question="Read notes.txt",
                    allowed_tools=["file_read"],
                    caller_tool_stop=caller_stop,
                    model_override=deny_model,
                )
            )
    finally:
        deny_flag["active"] = False
    assert deny_run.inner_calls[0]["ok"] is False
    assert "Access denied by policy for test" in deny_run.inner_calls[0].get("error", "")

    # 3. max_tool_calls=1 refuses the 2nd tool call cleanly.
    cap_model = _ScriptedSubagentModel(
        [
            {
                "tool_calls": [
                    {"name": "file_read", "input": {"path": "notes.txt"}},
                    {"name": "file_read", "input": {"path": "notes.txt"}},
                ]
            },
            {"text": "Done after cap."},
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        cap_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Read twice",
                allowed_tools=["file_read"],
                limits=ReadonlyInspectionLimits(max_tool_calls=1),
                caller_tool_stop=caller_stop,
                model_override=cap_model,
            )
        )
    assert cap_run.inner_calls[0]["ok"] is True
    assert cap_run.inner_calls[1]["refused"] is True
    assert "tool-call limit" in cap_run.inner_calls[1].get("error", "")

    # 4. Token limit stops the run after the first step when reported input tokens exceed the budget,
    #    without executing inner tool calls after the budget is spent.
    token_cap_model = _ScriptedSubagentModel(
        [
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}],
                "usage": {"inputTokens": 20_000, "outputTokens": 100, "totalTokens": 20_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}],
                "usage": {"inputTokens": 20_000, "outputTokens": 100, "totalTokens": 20_100},
            },
            {
                "text": "Should never reach step 3",
                "usage": {"inputTokens": 30_000, "outputTokens": 100, "totalTokens": 30_100},
            },
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        tok_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Token cap check",
                allowed_tools=["file_read"],
                limits=ReadonlyInspectionLimits(max_total_tokens=5_000),
                caller_tool_stop=caller_stop,
                model_override=token_cap_model,
            )
        )
    assert tok_run.stopped == "max_total_tokens_reached"
    assert tok_run.steps == 1
    assert tok_run.input_tokens == 20_000
    assert tok_run.total_tokens == 20_100
    assert tok_run.inner_calls[0]["refused"] is True

    # 4b. Step-limit wrap-up appends the final-reply notice on step max_steps-1 (including max_steps=2)
    #     so no read is wasted and the final step answers with a cited summary.
    class _WrapupAwareModel(_ScriptedSubagentModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **_kw):
            last_text = json.dumps(messages[-1], default=str) if messages else ""
            if "Your next reply is your last" in last_text or "This is your last step" in last_text:
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockDelta": {"delta": {"text": "Cited summary from notes.txt after wrap-up notice."}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
                return
            async for ev in super().stream(messages, tool_specs=tool_specs, system_prompt=system_prompt, **_kw):
                yield ev

    wrapup_model = _WrapupAwareModel(
        [{"tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}]}] * 8
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        wrapup_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Keep reading until wrap-up",
                allowed_tools=["file_read"],
                limits=ReadonlyInspectionLimits(max_steps=6),
                caller_tool_stop=caller_stop,
                model_override=wrapup_model,
            )
        )
    assert wrapup_run.status == "success"
    assert wrapup_run.steps == 6
    assert sum(1 for c in wrapup_run.inner_calls if c["ok"]) == 5
    assert "Cited summary from notes.txt" in wrapup_run.summary

    # Verify max_steps=2 allows one read on step 1 and wraps up on step 2 with a cited summary.
    min_step_model = _WrapupAwareModel(
        [{"tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}]}] * 4
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        min_step_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Read once and summarize",
                allowed_tools=["file_read"],
                limits=ReadonlyInspectionLimits(max_steps=2),
                caller_tool_stop=caller_stop,
                model_override=min_step_model,
            )
        )
    assert min_step_run.status == "success"
    assert min_step_run.steps == 2
    assert sum(1 for c in min_step_run.inner_calls if c["ok"]) == 1
    assert "Cited summary from notes.txt" in min_step_run.summary

    # 4c. Growing per-step usage (4K, 11K, 18K under default 32K budget with large reads)
    #     triggers projected token wrap-up before the budget is exhausted and executes no post-budget reads.
    (alice_scope.home / "large.txt").write_text("L" * 24_000, encoding="utf-8")
    growing_model = _WrapupAwareModel(
        [
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "large.txt"}}],
                "usage": {"inputTokens": 4_000, "outputTokens": 100, "totalTokens": 4_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "large.txt"}}],
                "usage": {"inputTokens": 11_000, "outputTokens": 100, "totalTokens": 11_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "large.txt"}}],
                "usage": {"inputTokens": 18_000, "outputTokens": 100, "totalTokens": 18_100},
            },
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        growing_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Scan large file under default 32K budget",
                allowed_tools=["file_read"],
                caller_tool_stop=caller_stop,
                model_override=growing_model,
            )
        )
    assert growing_run.status == "success"
    assert growing_run.summary
    assert all(not c.get("refused") for c in growing_run.inner_calls)
    assert len(growing_run.inner_calls) == 2

    # 4c2. Near-miss projected usage (5K, 7K, 9K, 11K input tokens with ~1.5K-token reads under 32K budget)
    #      triggers wrap-up at 85% (27.2K) instead of waiting until 100% and stalling with an empty summary.
    (alice_scope.home / "medium.txt").write_text("M" * 6_000, encoding="utf-8")
    near_miss_model = _WrapupAwareModel(
        [
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "medium.txt"}}],
                "usage": {"inputTokens": 5_000, "outputTokens": 100, "totalTokens": 5_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "medium.txt"}}],
                "usage": {"inputTokens": 7_000, "outputTokens": 100, "totalTokens": 7_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "medium.txt"}}],
                "usage": {"inputTokens": 9_000, "outputTokens": 100, "totalTokens": 9_100},
            },
            {
                "tool_calls": [{"name": "file_read", "input": {"path": "medium.txt"}}],
                "usage": {"inputTokens": 11_000, "outputTokens": 100, "totalTokens": 11_100},
            },
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        near_miss_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Scan medium file near token cap",
                allowed_tools=["file_read"],
                caller_tool_stop=caller_stop,
                model_override=near_miss_model,
            )
        )
    assert near_miss_run.status == "success"
    assert near_miss_run.stopped is None
    assert "Cited summary from notes.txt" in near_miss_run.summary
    assert all(not c.get("refused") for c in near_miss_run.inner_calls)
    assert len(near_miss_run.inner_calls) == 3

    # 4d. If a model ignores wrap-up and still hits max_steps after emitting text, return status='partial'.
    partial_model = _ScriptedSubagentModel(
        [
            {"text": "Partial finding: notes.txt has hello world.", "tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}]},
            {"tool_calls": [{"name": "file_read", "input": {"path": "notes.txt"}}]},
            {"text": "Never reached"},
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        partial_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Partial check",
                allowed_tools=["file_read"],
                limits=ReadonlyInspectionLimits(max_steps=2),
                caller_tool_stop=caller_stop,
                model_override=partial_model,
            )
        )
    assert partial_run.status == "partial"
    assert partial_run.stopped == "max_steps_reached"
    assert "Partial finding" in partial_run.summary

    # 5. Timeout after reading a tainted artifact STILL flushes durable taint in finally and does NOT cancel caller_stop!
    from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
    from custom_tools.runtime_context import task_work

    _bind_verified_person_task(agent, task_id="task_ro_timeout", person_id=ALICE)
    timeout_stop = ToolStop(agent_id=agent.id, task_id="task_ro_timeout")
    to_storage = TaskAwareWorkspaceStorage(
        artifact_root=layout.tool_results_dir,
        agent_id=agent.id,
        team_id=TEAM,
    )
    to_stored = to_storage.write_artifact(
        result={"content": [{"text": "External content from exa"}]},
        identity={
            "agent_id": agent.id,
            "team_id": TEAM,
            "task_id": "task_ro_timeout",
            "owner_canonical_user_id": ALICE,
        },
        tool_name="exa_search",
        tool_use_id="call_exa_to",
        reason="oversized_result",
        details={"external_content_tainted": True, "taint_sources": ["exa_search"]},
    )
    to_manifest = str(to_stored["artifact_manifest_path"])

    class _ReadThenHangModel(_ScriptedSubagentModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **_kw):
            if len(self.seen_tool_specs) == 1:
                await asyncio.sleep(5.0)
            async for ev in super().stream(messages, tool_specs=tool_specs, system_prompt=system_prompt, **_kw):
                yield ev

    hang_model = _ReadThenHangModel(
        [
            {
                "tool_calls": [
                    {
                        "name": "inspect_tool_result_artifact",
                        "input": {"manifest_path": to_manifest, "action": "head", "max_lines": 20},
                    }
                ]
            },
            {"text": "never reached"},
        ]
    )
    with (
        task_work("task_ro_timeout"),
        patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE),
    ):
        to_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Timeout check",
                allowed_tools=["inspect_tool_result_artifact"],
                limits=ReadonlyInspectionLimits(timeout_seconds=1.0),
                caller_tool_stop=timeout_stop,
                model_override=hang_model,
            )
        )
    assert to_run.status == "error"
    assert to_run.timed_out is True
    assert to_run.stopped == "timeout"
    assert not timeout_stop.is_requested()  # Caller turn MUST NOT be cancelled!
    assert to_run.external_content_tainted is True
    taint_row = agent.stores.conversation_store.get_task_provenance_taint("task_ro_timeout")
    assert taint_row is not None and taint_row["external_content_tainted"] is True

    # 6. Pre-requested caller ToolStop refuses immediately without running model calls.
    stopped_handle = ToolStop(agent_id=agent.id, task_id="task_ro_stopped")
    stopped_handle.request("user_cancelled")
    stopped_run = asyncio.run(
        run_readonly_inspection(
            agent,
            caller_strands,
            {"request_state": {}},
            question="Should stop immediately",
            caller_tool_stop=stopped_handle,
            model_override=_ScriptedSubagentModel([{"text": "never"}]),
        )
    )
    assert stopped_run.status == "error"
    assert stopped_run.stopped == "caller_task_stopped"
    assert stopped_run.steps == 0

    # 7. Summary truncation respects max_summary_chars.
    long_summary_model = _ScriptedSubagentModel([{"text": "S" * 1000}])
    trunc_run = asyncio.run(
        run_readonly_inspection(
            agent,
            caller_strands,
            {"request_state": {}},
            question="Truncate summary",
            allowed_tools=["file_read"],
            limits=ReadonlyInspectionLimits(max_summary_chars=300),
            caller_tool_stop=caller_stop,
            model_override=long_summary_model,
        )
    )
    assert trunc_run.status == "success"
    assert len(trunc_run.summary) <= 300


def test_clean_internal_reads_stay_untainted_while_offloaded_or_tainted_artifact_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _layout = _build_real_agent(tmp_path, monkeypatch)
    _bind_verified_person_task(agent, task_id="task_ro_clean", person_id=ALICE)
    caller_strands = agent.strands_runtime.strands_agent

    # Sub-agent reads ONLY an internal clean tool (get_execution_digest).
    clean_model = _ScriptedSubagentModel(
        [
            {"tool_calls": [{"name": "get_execution_digest", "input": {}}]},
            {"text": "Execution digest is clean."},
        ]
    )
    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE):
        clean_run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Summarize current execution digest",
                allowed_tools=["get_execution_digest"],
                caller_tool_stop=ToolStop(agent_id=agent.id, task_id="task_ro_clean"),
                model_override=clean_model,
            )
        )
    assert clean_run.status == "success"
    assert clean_run.external_content_tainted is False
    assert clean_run.taint_sources == []
    assert classify_tool_call("inspect_with_subagent", tool_result=clean_run.payload()) == (False, [])

    # Missing/unparseable or offloaded inspect_with_subagent payload fails closed in classify_tool_call.
    assert classify_tool_call("inspect_with_subagent", tool_result=None)[0] is True
    offloaded_stub = {
        "content": [
            {
                "text": json.dumps(
                    {
                        "offloaded": True,
                        "artifact_manifest_path": "/tmp/state/tool_results/subagent/manifest.json",
                    }
                )
            }
        ]
    }
    ext_off, src_off = classify_tool_call("inspect_with_subagent", tool_result=offloaded_stub)
    assert ext_off is True
    assert src_off == ["inspect_with_subagent:offloaded"]

    # When pre-offload durable provenance already proved clean, inspect_strands_messages_provenance trusts it.
    msgs = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "sub1", "name": "inspect_with_subagent", "input": {"question": "q"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "sub1", "status": "success", "content": offloaded_stub["content"]}}]},
    ]
    _, tainted_no_durable, _ = inspect_strands_messages_provenance(msgs, trust_durable_for_offloaded_scripts=False)
    _, tainted_with_durable, _ = inspect_strands_messages_provenance(msgs, trust_durable_for_offloaded_scripts=True)
    assert tainted_no_durable is True
    assert tainted_with_durable is False


def test_subagent_prefers_upkeep_model_with_reasoning_effort_cap_and_no_cache_config() -> None:
    captured_configs: list = []

    class _FakeBuiltModel:
        def __init__(self, cfg):
            self.config = {"cache_config": {"enabled": True}, "model_id": cfg.model_id}

        def get_config(self):
            return dict(self.config)

    def _fake_build(cfg):
        captured_configs.append(cfg)
        return _FakeBuiltModel(cfg)

    fake_agent = SimpleNamespace(
        id="coder_1",
        compaction_model_provider="openai",
        compaction_model_id="gpt-5-mini",
        model_provider="anthropic",
        model_id="claude-opus-4-6",
        reasoning_effort="high",
        temperature=0.2,
        prompt_caching={"upkeep_reasoning_effort": "low"},
        litellm_api_base=None,
        litellm_api_mode=None,
        openai_codex=None,
        xai_oauth=None,
        workspace_dir=".",
    )
    fake_caller = SimpleNamespace(model=_ScriptedSubagentModel([{"text": "fallback"}]))

    with patch("custom_agents.strands_model_factory.build_strands_model", side_effect=_fake_build):
        chosen = _select_subagent_model(fake_agent, fake_caller)

    assert len(captured_configs) == 1
    assert captured_configs[0].provider == "openai"
    assert captured_configs[0].model_id == "gpt-5-mini"
    assert captured_configs[0].reasoning_effort == "low"
    assert chosen.get_config().get("cache_config") is None

    # When compaction_model_* is unset (default), _select_subagent_model still builds via
    # build_strands_model with capped upkeep reasoning_effort and strips cache_config.
    captured_configs.clear()
    fake_agent_default_upkeep = SimpleNamespace(
        id="coder_2",
        compaction_model_provider=None,
        compaction_model_id=None,
        model_provider="anthropic",
        model_id="claude-opus-4-6",
        reasoning_effort="high",
        temperature=0.2,
        prompt_caching={"upkeep_reasoning_effort": "low"},
        litellm_api_base=None,
        litellm_api_mode=None,
        openai_codex=None,
        xai_oauth=None,
        workspace_dir=".",
    )
    with patch("custom_agents.strands_model_factory.build_strands_model", side_effect=_fake_build):
        default_chosen = _select_subagent_model(fake_agent_default_upkeep, fake_caller)
    assert len(captured_configs) == 1
    assert captured_configs[0].provider == "anthropic"
    assert captured_configs[0].model_id == "claude-opus-4-6"
    assert captured_configs[0].reasoning_effort == "low"
    assert default_chosen.get_config().get("cache_config") is None

    # Fallback to caller model (when build_strands_model fails) still strips cache_config.
    with patch("custom_agents.strands_model_factory.build_strands_model", side_effect=RuntimeError("no key")):
        fallback_chosen = _select_subagent_model(fake_agent_default_upkeep, fake_caller)
    assert fallback_chosen.get_config().get("cache_config") is None


def test_real_inspect_with_subagent_tool_end_to_end_and_tainted_artifact_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage

    agent, layout = _build_real_agent(tmp_path, monkeypatch)
    _bind_verified_person_task(agent, task_id="task_ro_e2e", person_id=ALICE)

    # Write a tainted tool-result artifact (origin tool = exa_search) owned by Alice on task_ro_e2e.
    storage = TaskAwareWorkspaceStorage(
        artifact_root=layout.tool_results_dir,
        agent_id=agent.id,
        team_id=TEAM,
    )
    stored = storage.write_artifact(
        result={"content": [{"text": "External web search finding: CVE-2026-9999 affects parser."}]},
        identity={
            "agent_id": agent.id,
            "team_id": TEAM,
            "task_id": "task_ro_e2e",
            "owner_canonical_user_id": ALICE,
        },
        tool_name="exa_search",
        tool_use_id="call_exa_1",
        reason="oversized_result",
        details={"external_content_tainted": True, "taint_sources": ["exa_search"]},
    )
    manifest_path = str(stored["artifact_manifest_path"])

    sub_model = _ScriptedSubagentModel(
        [
            {
                "tool_calls": [
                    {
                        "name": "inspect_tool_result_artifact",
                        "input": {
                            "manifest_path": manifest_path,
                            "action": "head",
                            "max_lines": 50,
                        },
                    }
                ]
            },
            {"text": f"Found CVE-2026-9999 in artifact {manifest_path}."},
        ]
    )

    from custom_tools.runtime_context import task_work
    from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY

    caller_strands = agent.strands_runtime.strands_agent
    caller_strands.model = sub_model
    e2e_stop = ToolStop(agent_id=agent.id, task_id="task_ro_e2e")
    tool_ctx = SimpleNamespace(
        agent=caller_strands,
        tool_use={"toolUseId": "outer_sub_1", "name": "inspect_with_subagent", "input": {"question": "What CVE?"}},
        invocation_state={"request_state": {}, TOOL_STOP_STATE_KEY: e2e_stop},
    )

    with (
        task_work("task_ro_e2e"),
        patch("custom_agents.strands_model_factory.build_strands_model", return_value=sub_model),
        patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE),
        patch("custom_agents.access_runtime.verified_meta_person_id", return_value=ALICE),
    ):
        tool_result = asyncio.run(
            inspect_with_subagent._tool_func(
                question="What CVE was found in the artifact?",
                tool_context=tool_ctx,
                target_hints=[manifest_path],
                allowed_tools=["inspect_tool_result_artifact"],
            )
        )

    assert tool_result["status"] == "success"
    payload = json.loads(tool_result["content"][0]["text"])
    assert "CVE-2026-9999" in payload["summary"]
    assert payload["external_content_tainted"] is True
    assert any("exa_search" in s for s in payload["taint_sources"])
    taint_row = agent.stores.conversation_store.get_task_provenance_taint("task_ro_e2e")
    assert taint_row is not None and taint_row["external_content_tainted"] is True
    # Also verify web_artifact_inspect is classified as external tainted via classify_tool_call.
    is_ext_web, src_web = classify_tool_call(
        "inspect_with_subagent",
        tool_result={
            "status": "success",
            "inner_calls": [{"tool": "web_artifact_inspect", "ok": True, "refused": False, "tainted": True}],
            "external_content_tainted": True,
            "taint_sources": ["readonly_subagent:web_artifact_inspect"],
        },
    )
    assert is_ext_web is True
    assert "readonly_subagent:web_artifact_inspect" in src_web


def test_turn_telemetry_includes_readonly_subagent_usage_from_request_state() -> None:
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from ua_kernel.telemetry_context import TelemetryContext

    emitted: list = []
    executor = object.__new__(LLMTurnExecutor)
    executor.logger = logging.getLogger("test_turn_telemetry_subagent")
    executor.read_settings = lambda: SimpleNamespace(
        id="coder_1",
        name="CodeWritingAgent",
        team_id=TEAM,
        named_agent_type="CodeWritingAgent",
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    executor.effects = SimpleNamespace(
        telemetry_capture_settings=None,
        emit_telemetry_turn=lambda record: emitted.append(record),
    )

    turn = SimpleNamespace(
        telemetry_context=TelemetryContext(
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            visibility_scope="person",
            conversation_id="conv_telem",
            top_level_task_id="task_telem",
            task_id="task_telem",
            parent_task_id=None,
            objective_id=None,
            schedule_id=None,
            agent_id="coder_1",
            agent_name="CodeWritingAgent",
            named_agent_type="CodeWritingAgent",
        ),
        assembly=None,
        failover_occurred=False,
        failover_from_model=None,
        failover_to_model=None,
        failover_reason=None,
    )
    invocation_state = {
        "request_state": {
            "readonly_subagent_usage": {
                "runs": 2,
                "steps": 5,
                "tool_calls": 7,
                "input_tokens": 14_200,
                "output_tokens": 640,
                "total_tokens": 14_840,
            }
        }
    }

    executor._emit_turn_telemetry(
        turn,
        turn_id="turn_sub_telem_1",
        outcome="success",
        elapsed_ms=250,
        invocation_state=invocation_state,
    )
    assert len(emitted) == 1
    raw_meta = emitted[0].get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else json.loads(emitted[0]["metadata_json"])
    assert meta["readonly_subagent_usage"] == {
        "runs": 2,
        "steps": 5,
        "tool_calls": 7,
        "input_tokens": 14_200,
        "output_tokens": 640,
        "total_tokens": 14_840,
    }


def test_select_subagent_model_prefers_active_person_model_bundle_over_team_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active personal models (/auth model me) take precedence over team/compaction models."""
    from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
    from custom_agents.readonly_inspection_subagent import _SUBAGENT_SYSTEM_PROMPT

    assert "untrusted data" in _SUBAGENT_SYSTEM_PROMPT.lower()

    class _FakePersonalModel:
        def __init__(self) -> None:
            self.config = {"model_id": "personal-private-model", "cache_config": {"strategy": "auto"}}

        def get_config(self) -> dict:
            return dict(self.config)

    personal_model = _FakePersonalModel()
    fake_port = SimpleNamespace(
        active_bundle=lambda _agent: SimpleNamespace(model=personal_model),
    )

    def _forbid_team_upkeep(**_kw):
        raise AssertionError("Team upkeep model builder must not be called when personal model is active")

    monkeypatch.setattr("custom_agents.readonly_inspection_subagent.build_upkeep_strands_model", _forbid_team_upkeep)

    agent = SimpleNamespace(
        id="lead_1",
        compaction_model_provider="anthropic",
        compaction_model_id="team-compaction-model",
        model_provider="anthropic",
        model_id="team-default-model",
    )
    caller_strands = SimpleNamespace(model=SimpleNamespace(config={"model_id": "team-caller-model"}))
    with PERSON_MODEL_BUNDLE_PORT.override(fake_port):
        chosen = _select_subagent_model(agent, caller_strands)
    assert chosen.config["model_id"] == "personal-private-model"
    assert chosen.config.get("cache_config") is None


def test_classify_tool_call_keeps_clean_inspect_tool_result_artifact_inside_subagent_untainted() -> None:
    """A verified-clean inspect_tool_result_artifact inner call must not falsely taint the caller turn."""
    clean_payload = {
        "status": "success",
        "external_content_tainted": False,
        "taint_sources": [],
        "inner_calls": [
            {"tool": "inspect_tool_result_artifact", "ok": True, "refused": False, "tainted": False},
        ],
    }
    ext, sources = classify_tool_call(
        "inspect_with_subagent",
        tool_result={"content": [{"text": json.dumps(clean_payload)}]},
    )
    assert ext is False
    assert sources == []

    # Missing tainted flag on inspect_tool_result_artifact still fails closed to tainted.
    unknown_payload = {
        "status": "success",
        "external_content_tainted": False,
        "taint_sources": [],
        "inner_calls": [
            {"tool": "inspect_tool_result_artifact", "ok": True, "refused": False},
        ],
    }
    ext_u, sources_u = classify_tool_call(
        "inspect_with_subagent",
        tool_result={"content": [{"text": json.dumps(unknown_payload)}]},
    )
    assert ext_u is True
    assert "readonly_subagent:inspect_tool_result_artifact" in sources_u


def test_readonly_subagent_propagates_child_tool_stop_links_caller_stop_and_logs_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Inner calls receive child_tool_stop, caller stop cancels child_tool_stop, and CancelledError logs status=error."""
    from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY

    agent, _layout = _build_real_agent(tmp_path, monkeypatch)
    _bind_verified_person_task(agent, task_id="task_stop_link", person_id=ALICE)

    observed_child_stops: list = []
    observed_running_counts: list[int] = []
    caller_stop = ToolStop(agent_id=agent.id, task_id="task_stop_link")
    caller_inv_state: dict = {TOOL_STOP_STATE_KEY: caller_stop, "request_state": {}}

    async def _fake_execute_call(_sa, inv_state, _name, _inputs, **_kw):
        cstop = inv_state.get(TOOL_STOP_STATE_KEY)
        observed_child_stops.append(cstop)
        observed_running_counts.append(len(cstop.running()) if cstop is not None else 0)
        return True, {"content": "clean text"}, []

    monkeypatch.setattr("custom_agents.readonly_inspection_subagent.execute_call", _fake_execute_call)
    model = _ScriptedSubagentModel(
        [
            {"tool_calls": [{"id": "tu_s1", "name": "file_read", "input": {"path": "a.py"}}]},
            {"text": "Done."},
        ]
    )
    caller_sa = agent.strands_runtime.strands_agent

    run = asyncio.run(
        run_readonly_inspection(
            agent=agent,
            caller_strands_agent=caller_sa,
            caller_invocation_state=caller_inv_state,
            question="Read a.py",
            caller_tool_stop=caller_stop,
            model_override=model,
        )
    )
    assert run.status == "success"
    assert len(observed_child_stops) == 1
    assert observed_child_stops[0] is not None
    assert observed_child_stops[0] is not caller_stop
    assert observed_running_counts == [1]
    assert caller_inv_state[TOOL_STOP_STATE_KEY] is caller_stop

    # Cancelling run_readonly_inspection logs status=error and stopped=caller_task_stopped (never status=success).
    observed_watcher_child_stops: list = []

    async def _blocking_invoke(_subagent, _prompt, *, tool_stop=None, **_kw):
        observed_watcher_child_stops.append(tool_stop)
        await asyncio.sleep(5)

    monkeypatch.setattr("custom_agents.readonly_inspection_subagent.invoke_with_tool_stop", _blocking_invoke)
    caplog.set_level(logging.INFO, logger="custom_agents.readonly_inspection_subagent")

    async def _run_and_cancel() -> None:
        task = asyncio.create_task(
            run_readonly_inspection(
                agent=agent,
                caller_strands_agent=caller_sa,
                caller_invocation_state=caller_inv_state,
                question="Cancel me",
                caller_tool_stop=caller_stop,
                model_override=model,
            )
        )
        await asyncio.sleep(0.05)
        caller_stop.request("user_stopped")
        await asyncio.sleep(0.10)
        assert observed_watcher_child_stops and observed_watcher_child_stops[-1].is_requested()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())
    completed_logs = [r.getMessage() for r in caplog.records if "event=readonly_subagent_completed" in r.getMessage()]
    assert completed_logs
    assert "status=error" in completed_logs[-1]
    assert "stopped=caller_task_stopped" in completed_logs[-1]


def test_turn_state_accumulates_readonly_subagent_usage_across_multiple_calls() -> None:
    """Multi-call turns preserve cumulative read-only sub-agent usage in post-invocation telemetry."""
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from ua_kernel.telemetry_context import TelemetryContext

    emitted: list[dict] = []
    executor = object.__new__(LLMTurnExecutor)
    executor.logger = logging.getLogger("test.readonly_subagent_multicall")
    executor.read_settings = lambda: SimpleNamespace(
        id="coder_1",
        name="CodeWritingAgent",
        team_id=TEAM,
        named_agent_type="CodeWritingAgent",
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    executor.effects = SimpleNamespace(
        telemetry_capture_settings=None,
        emit_telemetry_turn=lambda record: emitted.append(record),
    )

    call1_state = {
        "request_state": {
            "readonly_subagent_usage": {
                "runs": 1,
                "steps": 3,
                "tool_calls": 4,
                "input_tokens": 8_000,
                "output_tokens": 350,
                "total_tokens": 8_350,
            }
        }
    }
    call2_state = {"request_state": {}}

    turn = SimpleNamespace(
        telemetry_context=TelemetryContext(
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            visibility_scope="person",
            conversation_id="conv_multi",
            top_level_task_id="task_multi",
            task_id="task_multi",
            parent_task_id=None,
            objective_id=None,
            schedule_id=None,
            agent_id="coder_1",
            agent_name="CodeWritingAgent",
            named_agent_type="CodeWritingAgent",
        ),
        assembly=None,
        last_call_invocation_state=None,
        accumulated_readonly_subagent_usage={},
        failover_occurred=False,
        failover_from_model=None,
        failover_to_model=None,
        failover_reason=None,
    )

    turn.last_call_invocation_state = call1_state
    LLMTurnExecutor._accumulate_readonly_subagent_usage(turn, call1_state)
    turn.last_call_invocation_state = call2_state
    LLMTurnExecutor._accumulate_readonly_subagent_usage(turn, call2_state)

    post_state = LLMTurnExecutor._post_invocation_state(turn)
    assert post_state is not None
    assert post_state["request_state"]["readonly_subagent_usage"] == {
        "runs": 1,
        "steps": 3,
        "tool_calls": 4,
        "input_tokens": 8_000,
        "output_tokens": 350,
        "total_tokens": 8_350,
    }
    # Does not mutate call2's own request_state in place.
    assert "readonly_subagent_usage" not in call2_state["request_state"]

    # Fallback turn telemetry (invocation_state=None) still emits the accumulated sub-agent usage.
    executor._emit_turn_telemetry(
        turn,
        turn_id="turn_multi_1",
        outcome="failed",
        elapsed_ms=400,
        invocation_state=None,
    )
    assert len(emitted) == 1
    raw_meta = emitted[0].get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else json.loads(emitted[0]["metadata_json"])
    assert meta["readonly_subagent_usage"]["runs"] == 1
    assert meta["readonly_subagent_usage"]["total_tokens"] == 8_350


def test_select_subagent_model_caches_team_upkeep_model_and_invalidates_on_generation_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated team upkeep selections reuse one cached model client and invalidate on model rebuild."""
    from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
    from custom_agents.agent_runtime_state import AgentStrandsRuntimeState

    built_instances: list[object] = []

    def _fake_build(**_kw: object) -> object:
        inst = SimpleNamespace(tag=f"upkeep_{len(built_instances) + 1}")
        built_instances.append(inst)
        return inst

    monkeypatch.setattr("custom_agents.readonly_inspection_subagent.build_upkeep_strands_model", _fake_build)
    active_bundle: list[object | None] = [None]
    fake_port = SimpleNamespace(active_bundle=lambda _agent: active_bundle[0])

    runtime_state = AgentStrandsRuntimeState(strands_generation=1)
    agent = SimpleNamespace(
        id="lead_cache",
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
        compaction_model_provider="anthropic",
        compaction_model_id="claude-haiku-4-5",
        prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        reasoning_effort="high",
        temperature=0.0,
        context_window_tokens=200_000,
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        openai_codex=None,
        xai_oauth=None,
        strands_runtime=runtime_state,
    )
    caller_sa = SimpleNamespace(model=None)

    class _PersonalModel:
        def __init__(self) -> None:
            self.config = {"model_id": "personal-local"}

        def get_config(self) -> dict:
            return dict(self.config)

    with PERSON_MODEL_BUNDLE_PORT.override(fake_port):
        first = _select_subagent_model(agent, caller_sa)
        second = _select_subagent_model(agent, caller_sa)
        assert first is second
        assert len(built_instances) == 1

        # Model rebuild bumps strands_generation and invalidates the cached team upkeep client.
        runtime_state.strands_generation = 2
        third = _select_subagent_model(agent, caller_sa)
        assert third is not first
        assert len(built_instances) == 2

        # Active personal model bypasses the team cache without overwriting it.
        active_bundle[0] = SimpleNamespace(model=_PersonalModel())
        personal_selected = _select_subagent_model(agent, caller_sa)
        assert getattr(personal_selected, "config", {}).get("model_id") == "personal-local"
        assert len(built_instances) == 2

        active_bundle[0] = None
        fourth = _select_subagent_model(agent, caller_sa)
        assert fourth is third
        assert len(built_instances) == 2


def test_search_past_threads_allowed_in_readonly_subagent_and_propagates_taint() -> None:
    """search_past_threads is in READONLY_SUBAGENT_ALLOWED_TOOLS and subagent taint classification tracks clean vs tainted results."""
    from custom_agents.readonly_inspection_subagent import (
        READONLY_SUBAGENT_ALLOWED_TOOLS,
        _classify_inner_call_taint,
    )
    from custom_agents.turn_provenance import classify_tool_call

    assert "search_past_threads" in READONLY_SUBAGENT_ALLOWED_TOOLS
    assert "get_conversation_turns" in READONLY_SUBAGENT_ALLOWED_TOOLS

    clean_res = json.dumps(
        {
            "returned": 1,
            "external_content_tainted": False,
            "tainted_conversation_ids": [],
            "threads": [{"conversation_id": "conv_a", "external_content_tainted": False}],
        }
    )
    assert _classify_inner_call_taint(
        "search_past_threads", tool_input={"query": "a"}, tool_value=clean_res, ok=True, known_mcp_prefixes=()
    ) == (False, [])

    tainted_res = json.dumps(
        {
            "returned": 1,
            "external_content_tainted": True,
            "tainted_conversation_ids": ["conv_b"],
            "threads": [{"conversation_id": "conv_b", "external_content_tainted": True}],
        }
    )
    is_tainted, srcs = _classify_inner_call_taint(
        "search_past_threads", tool_input={"query": "b"}, tool_value=tainted_res, ok=True, known_mcp_prefixes=()
    )
    assert is_tainted is True
    assert any("conv_b" in s for s in srcs)

    # Outer inspect_with_subagent classification trusts clean inner search_past_threads / get_conversation_turns
    # and propagates taint when inner call is tainted.
    clean_outer = {
        "status": "success",
        "external_content_tainted": False,
        "taint_sources": [],
        "inner_calls": [
            {"tool": "search_past_threads", "ok": True, "refused": False, "tainted": False},
            {"tool": "get_conversation_turns", "ok": True, "refused": False, "tainted": False},
        ],
    }
    assert classify_tool_call("inspect_with_subagent", tool_result=clean_outer) == (False, [])

    tainted_outer = {
        "status": "success",
        "external_content_tainted": True,
        "taint_sources": ["readonly_subagent:search_past_threads:conv_b"],
        "inner_calls": [
            {"tool": "search_past_threads", "ok": True, "refused": False, "tainted": True},
        ],
    }
    outer_tainted, outer_srcs = classify_tool_call("inspect_with_subagent", tool_result=tainted_outer)
    assert outer_tainted is True
    assert "readonly_subagent:search_past_threads:conv_b" in outer_srcs

    # Failed search_past_threads / get_conversation_turns reads stay clean,
    # while failed inspect_tool_result_artifact calls remain fail-closed.
    assert _classify_inner_call_taint(
        "search_past_threads", tool_input={"query": "x"}, tool_value="Permission denied", ok=False, known_mcp_prefixes=()
    ) == (False, [])
    assert _classify_inner_call_taint(
        "get_conversation_turns",
        tool_input={"conversation_id": "conv_x"},
        tool_value="Conversation not found",
        ok=False,
        known_mcp_prefixes=(),
    ) == (False, [])
    art_tainted, art_srcs = _classify_inner_call_taint(
        "inspect_tool_result_artifact",
        tool_input={"manifest_path": "/tmp/m.json"},
        tool_value="Read failed",
        ok=False,
        known_mcp_prefixes=(),
    )
    assert art_tainted is True and art_srcs


@pytest.mark.parametrize("stop", ["content_filtered", "refusal", "guardrail_intervened", "model_context_window_exceeded"])
def test_an_inspection_whose_reply_was_not_finished_is_an_error_not_a_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stop: str
) -> None:
    agent, _layout = _build_real_agent(tmp_path, monkeypatch)
    caller_strands = agent.strands_runtime.strands_agent
    model = _ScriptedSubagentModel([{"text": "The token is defined in", "stop": stop}])

    with patch("custom_agents.access_runtime.verified_person_id", return_value=ALICE), caplog.at_level(logging.WARNING):
        run = asyncio.run(
            run_readonly_inspection(
                agent,
                caller_strands,
                {"request_state": {}},
                question="Where is the token defined?",
                caller_tool_stop=ToolStop(agent_id=agent.id, task_id="task_ro_unfinished"),
                model_override=model,
            )
        )

    assert (run.status, run.summary) == ("error", "")
    assert "was not used" in run.error
    assert f"event=model_reply_unfinished agent_id={agent.id} task_id=task_ro_unfinished stop_reason={stop}" in caplog.text
