"""Tests for per-turn provenance, default-external tool taint classification, and durable root-task taint capture."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from custom_agents.conversation_runtime import _finalize_conversation_turn_storage
from custom_agents.conversation_store import ConversationStore
from custom_agents.turn_provenance import (
    ORIGIN_AGENT,
    ORIGIN_EXTERNAL_TAINTED,
    ORIGIN_PERSON,
    ORIGIN_SYSTEM,
    ORIGIN_UNKNOWN,
    TurnProvenanceHook,
    classify_tool_call,
    inspect_strands_messages_provenance,
    resolve_provenance_root_task_ids,
)
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    create_conversation_repository,
    delete_conversation_turn_batch_in_tx,
)
from storage.sql_dialect import SQLITE


def test_default_external_classifier_allowlists_internal_tools_and_unwraps_wrappers() -> None:
    """Trusted internal tools stay clean; web/shell/MCP/unknown tools and unresolvable wrappers taint by default."""
    # Trusted internal tools
    assert classify_tool_call("knowledge_search") == (False, [])
    assert classify_tool_call("read_memory_facts") == (False, [])
    assert classify_tool_call("calculator") == (False, [])
    assert classify_tool_call("delegate_to_agent") == (False, [])

    class StructuredOutputTool:
        pass

    assert classify_tool_call("CustomStructuredDecision", selected_tool=StructuredOutputTool()) == (False, [])

    # External tools: web, shell, python, SSH, MCP, unknown
    assert classify_tool_call("exa_search") == (True, ["exa_search"])
    assert classify_tool_call("brave_web_search_artifact") == (True, ["brave_web_search_artifact"])
    assert classify_tool_call("shell") == (True, ["shell"])
    assert classify_tool_call("python_env") == (True, ["python_env"])
    assert classify_tool_call("run_execution_ssh_command") == (True, ["run_execution_ssh_command"])
    assert classify_tool_call("mcp:gmail_read") == (True, ["mcp:gmail_read"])
    assert classify_tool_call("brand_new_unrecognized_tool") == (True, ["brand_new_unrecognized_tool"])
    assert classify_tool_call("gmail_get_message", known_mcp_prefixes=("gmail",)) == (
        True,
        ["mcp:gmail_get_message"],
    )

    class MCPAgentTool:
        tool_type = "mcp"

    assert classify_tool_call("custom_read", selected_tool=MCPAgentTool()) == (True, ["mcp:custom_read"])

    # call_tool unwrapping
    assert classify_tool_call("call_tool", tool_input={"name": "knowledge_search", "inputs": {}}) == (False, [])
    assert classify_tool_call("call_tool", tool_input={"name": "exa_search", "inputs": {}}) == (
        True,
        ["exa_search"],
    )
    assert classify_tool_call("call_tool", tool_input={"name": "unknown_tool"}) == (True, ["unknown_tool"])
    assert classify_tool_call("call_tool", tool_input={}) == (True, ["call_tool:unknown"])
    assert classify_tool_call("call_tool", tool_input={"name": "call_tool"}) == (True, ["call_tool:recursive"])

    # run_tool_script unwrapping
    clean_script_result = {
        "content": [
            {"json": {"status": "success", "calls": [{"tool": "knowledge_search", "ok": True}, {"tool": "calculator", "ok": True}]}}
        ]
    }
    assert classify_tool_call("run_tool_script", tool_result=clean_script_result) == (False, [])

    tainted_script_result = {
        "content": [
            {"json": {"status": "success", "calls": [{"tool": "knowledge_search", "ok": True}, {"tool": "exa_search", "ok": True}]}}
        ]
    }
    assert classify_tool_call("run_tool_script", tool_result=tainted_script_result) == (True, ["exa_search"])

    refused_external_script = {
        "calls": [{"tool": "exa_search", "ok": False, "refused": True}]
    }
    assert classify_tool_call("run_tool_script", tool_result=refused_external_script) == (False, [])
    assert classify_tool_call("run_tool_script", tool_result=None) == (True, ["run_tool_script:unknown"])


def test_inspect_strands_messages_pairs_tool_use_and_tool_result_for_scripts_and_call_tool() -> None:
    """Transcript provenance pairs toolUse and toolResult blocks and detects wrapped external tools."""
    clean_messages = [
        {"role": "user", "content": [{"text": "Check our deploy guide."}]},
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "u1", "name": "call_tool", "input": {"name": "knowledge_search"}}},
                {"toolUse": {"toolUseId": "u2", "name": "run_tool_script", "input": {"script": "..."}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "u1", "status": "success", "content": [{"text": "ok"}]}},
                {
                    "toolResult": {
                        "toolUseId": "u2",
                        "status": "success",
                        "content": [{"json": {"calls": [{"tool": "knowledge_read", "ok": True}]}}],
                    }
                },
            ],
        },
    ]
    assert inspect_strands_messages_provenance(clean_messages) == (True, False, [])

    tainted_messages = [
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "u3", "name": "run_tool_script", "input": {"script": "..."}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "u3",
                        "status": "success",
                        "content": [{"json": {"calls": [{"tool": "exa_get_contents", "ok": True}]}}],
                    }
                }
            ],
        },
    ]
    assert inspect_strands_messages_provenance(tainted_messages) == (True, True, ["exa_get_contents"])
    assert inspect_strands_messages_provenance([]) == (False, False, [])


def test_durable_root_task_taint_is_monotonic_across_resumes_and_delegated_workers(
    tmp_path: Path, monkeypatch
) -> None:
    """Delegated worker external tool calls taint the root task durably; pauses/restarts/clean resumes never clear it."""
    from custom_agents import turn_provenance as tp_mod

    db_path = tmp_path / "provenance.db"
    store = ConversationStore(db_path=str(db_path), artifacts_dir=tmp_path / "artifacts")

    # 1. Clean tool call sets recorded_clean=True, external_content_tainted=False.
    r1 = store.record_task_provenance_taint("root_1", team_id="team_a", tainted=False)
    assert r1["external_content_tainted"] is False
    assert r1["recorded_clean"] is True

    # 2. Delegated worker runs exa_search on subtask with protocol1_root_task_id="root_1"
    # (parent task NOT in worker's local task_state).
    sub_task = Task(
        task_id="sub_worker_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Search weather",
    )
    sub_info = SimpleNamespace(
        task=sub_task,
        meta=MessageMeta(conversation_id="conv_1"),
        protocol1_root_task_id="root_1",
    )
    worker_tm = SimpleNamespace(
        get_task_info=lambda tid: sub_info if tid == "sub_worker_1" else None,
        runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
    )
    worker_agent = SimpleNamespace(
        team_id="team_a",
        task_manager=worker_tm,
        stores=SimpleNamespace(conversation_store=store),
        logger=logging.getLogger("test.worker"),
    )

    orig_resolve = resolve_provenance_root_task_ids
    resolved_roots = orig_resolve(worker_agent, task_id="sub_worker_1")
    assert "root_1" in resolved_roots
    monkeypatch.setattr(
        tp_mod,
        "resolve_provenance_root_task_ids",
        lambda ag, task_id=None: orig_resolve(ag, task_id=task_id or "sub_worker_1"),
    )
    hook = TurnProvenanceHook(worker_agent)
    hook._after_tool_call(
        SimpleNamespace(
            tool_use={"name": "exa_search", "input": {"query": "weather"}},
            selected_tool=None,
            result={"status": "success"},
        )
    )

    # 3. Later clean invocation / resume on root_1 NEVER clears external_content_tainted!
    store.record_task_provenance_taint("root_1", team_id="team_a", tainted=False)
    taint_row = store.get_task_provenance_taint("root_1")
    assert taint_row is not None
    assert taint_row["external_content_tainted"] is True
    assert taint_row["taint_sources"] == ["exa_search"]

    # 4. Simulate lead restart (fresh ConversationStore on same DB) finalizing root_1
    # with clean lead-only strands_messages (no external tools in lead's own transcript).
    restarted_store = ConversationStore(db_path=str(db_path), artifacts_dir=tmp_path / "artifacts")
    restarted_store.ensure_thread(
        conversation_id="conv_1",
        team_id="team_a",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="root_1",
    )
    restarted_store.append_turn(
        conversation_id="conv_1",
        task_id="root_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="alice",
        correlation_id="corr_1",
        problem_text="From now on use metric units; what is the weather?",
        task_status="in_progress",
        owner_canonical_user_id="alice",
    )
    lead_task_info = SimpleNamespace(
        task=Task(
            task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="From now on use metric units; what is the weather?",
            answer="It is 20C.",
        ),
        meta=MessageMeta(
            conversation_id="conv_1",
            requester_type=RequesterType.USER_REQUESTER,
        ),
    )
    lead_tm = SimpleNamespace(
        task_state=SimpleNamespace(subtask_to_parent_map={}),
        get_task_info=lambda _tid: lead_task_info,
        get_task_history=lambda _tid: [],
        summarize_task_history_markdown=lambda **_kw: "",
    )
    _finalize_conversation_turn_storage(
        conversation_store=restarted_store,
        conversation_artifact_offloader=None,
        strands_messages=[
            {"role": "user", "content": [{"text": "From now on use metric units; what is the weather?"}]},
            {"role": "assistant", "content": [{"text": "It is 20C."}]},
        ],
        task_manager=lead_tm,
        task_info=lead_task_info,
        task_status=ProgressState.COMPLETED.value,
        logger=logging.getLogger("test.lead"),
        agent_id="lead_1",
        team_id="team_a",
        named_agent_type="TeamArchitect",
    )
    turn = restarted_store.get_turn_by_task_id("root_1")
    assert turn is not None
    assert turn["origin_class"] == ORIGIN_EXTERNAL_TAINTED
    assert turn["external_content_tainted"] is True
    assert turn["taint_sources"] == ["exa_search"]


def test_finalize_provenance_fails_closed_on_empty_transcript_and_distinguishes_origins(
    tmp_path: Path,
) -> None:
    """Empty transcript with no clean record fails closed to 'unknown'; clean/system/agent turns classify accurately."""
    db_path = tmp_path / "origins.db"
    store = ConversationStore(db_path=str(db_path), artifacts_dir=tmp_path / "artifacts")
    conv_id = "conv_origins"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_a",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="t_unknown",
    )

    def _finalize(
        task_id: str,
        messages: list,
        *,
        requester_type: RequesterType = RequesterType.USER_REQUESTER,
    ) -> dict:
        store.append_turn(
            conversation_id=conv_id,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id="lead_1",
            requester_name="Alice",
            requester_id="alice",
            correlation_id=f"c_{task_id}",
            problem_text="Hello",
            task_status="in_progress",
            owner_canonical_user_id="alice",
        )
        info = SimpleNamespace(
            task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Hello", answer="Done"),
            meta=MessageMeta(
                conversation_id=conv_id,
                requester_type=requester_type,
            ),
        )
        tm = SimpleNamespace(
            task_state=SimpleNamespace(subtask_to_parent_map={}),
            get_task_info=lambda _tid: info,
            get_task_history=lambda _tid: [],
            summarize_task_history_markdown=lambda **_kw: "",
        )
        _finalize_conversation_turn_storage(
            conversation_store=store,
            conversation_artifact_offloader=None,
            strands_messages=messages,
            task_manager=tm,
            task_info=info,
            task_status=ProgressState.COMPLETED.value,
            logger=logging.getLogger("test.origins"),
            agent_id="lead_1",
            team_id="team_a",
            named_agent_type="TeamArchitect",
        )
        turn = store.get_turn_by_task_id(task_id)
        assert turn is not None
        return turn

    # 1. Watchdog/subtask finish with empty transcript and no durable clean record -> fails closed to "unknown".
    t_unk = _finalize("t_unknown", [])
    assert t_unk["origin_class"] == ORIGIN_UNKNOWN
    assert t_unk["external_content_tainted"] is False

    # 2. Empty transcript WITH durable clean record -> "person".
    store.record_task_provenance_taint("t_clean_dur", team_id="team_a", tainted=False)
    t_clean_dur = _finalize("t_clean_dur", [])
    assert t_clean_dur["origin_class"] == ORIGIN_PERSON

    # 3. Normal zero-tool person Q&A with non-empty transcript -> "person".
    t_person = _finalize(
        "t_person",
        [
            {"role": "user", "content": [{"text": "Call me Alex."}]},
            {"role": "assistant", "content": [{"text": "Will do, Alex."}]},
        ],
    )
    assert t_person["origin_class"] == ORIGIN_PERSON

    # 4. System / scheduled turn -> "system"; agent turn -> "agent".
    t_sys = _finalize("t_sys", [], requester_type=RequesterType.TIMER_REQUESTER)
    assert t_sys["origin_class"] == ORIGIN_SYSTEM
    t_self = _finalize("t_self", [], requester_type=RequesterType.SELF_REQUESTER)
    assert t_self["origin_class"] == ORIGIN_SYSTEM
    t_agent = _finalize("t_agent", [], requester_type=RequesterType.AGENT_REQUESTER)
    assert t_agent["origin_class"] == ORIGIN_AGENT


def test_legacy_empty_origin_class_decodes_as_unknown_and_taint_prunes_on_turn_delete(
    tmp_path: Path,
) -> None:
    """Pre-upgrade rows with empty origin_class decode as 'unknown', and deleting turns prunes task_provenance_taint."""
    db_path = tmp_path / "legacy_origin.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_conversation_repository(settings, artifacts_dir=str(tmp_path / "artifacts"))
    repo.ensure_thread(
        conversation_id="conv_leg",
        team_id="team_a",
        owner_canonical_user_id="alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="alice",
        root_task_id="t_leg_1",
    )
    repo.append_turn(
        conversation_id="conv_leg",
        task_id="t_leg_1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="alice",
        correlation_id="c_leg_1",
        problem_text="Legacy question",
        task_status="completed",
        owner_canonical_user_id="alice",
    )
    # Verify default empty origin_class column decodes as "unknown" (never "person").
    turn = repo.get_turn_by_task_id("t_leg_1")
    assert turn is not None
    assert turn["origin_class"] == ORIGIN_UNKNOWN
    assert turn["external_content_tainted"] is False
    assert turn["taint_sources"] == []

    # Record taint and verify delete_turns_in_tx removes it cleanly.
    repo.record_task_provenance_taint("t_leg_1", team_id="team_a", tainted=True, taint_sources=["exa_search"])
    assert repo.get_task_provenance_taint("t_leg_1") is not None
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        deleted, related = delete_conversation_turn_batch_in_tx(
            conn,
            SQLITE,
            items=[("conv_leg", "t_leg_1", 1)],
            has_turn_tags=True,
            has_threads=True,
            has_artifacts=True,
            has_thread_tags=True,
            has_epochs=True,
            has_working_briefs=True,
            has_provenance_taint=True,
        )
        conn.commit()
    assert deleted == 1
    assert related.get("task_provenance_taint") == 1
    assert repo.get_task_provenance_taint("t_leg_1") is None
