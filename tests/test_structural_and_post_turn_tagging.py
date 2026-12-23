"""Tests for zero-LLM structural turn tagging, async System 1 post-turn tagging, and AgentTurnDecision.turn_tags fallback."""

from __future__ import annotations

import asyncio
import contextvars
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import pytest

from access_catalog.catalog import load_catalog
from access_control.person_settings import PersonSettings
from custom_agents import person_model_runtime
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState, AgentTurnExecutionState
from custom_agents.context_engine.context_profile import InteractionClass
from custom_agents.conversation_runtime import _finalize_conversation_turn_storage, finalize_conversation_turn
from custom_agents.conversation_store import ConversationStore
from custom_agents.model_keys import ModelKeys
from custom_agents.structural_turn_tagging import (
    TOOL_ID_TO_DOMAIN,
    decide_tagging_policy,
    extract_structural_turn_tags,
    map_tool_name_to_domain,
    persist_structural_tags_for_turn,
)
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
)
from custom_agents.subtask_watchdog_runtime import (
    prepare_local_task_finalization_before_dispatch,
    resume_parent_task_if_ready,
)
from custom_agents.system1_post_turn_tagger import (
    PostTurnTaggingJob,
    System1PostTurnTagger,
    build_bounded_redacted_excerpt,
    persist_inline_lead_turn_tags,
    record_pending_inline_turn_tags,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response, apply_task_processing_result
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.endpoints import EndpointKind
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from runtime_hosting.turn_context import turn_scoped
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.person_departure_repository import PersonDepartureRepository
from storage.work_ledger_sql import WorkLedgerLabelRow

TEAM = "team_tagging_cp3"
ALICE = "usr_alice"


class _BlockingFakeSystem1Model:
    def __init__(
        self,
        *,
        response_text: str = '{"tags": ["deployment", "nats-tls"], "matched_active_topic_id": "deployment", "is_ephemeral_chatter": false, "has_decision_or_change": true, "has_open_loop": false, "possible_retraction": false}',
        gate: asyncio.Event | None = None,
        entered: asyncio.Event | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.response_text = response_text
        self.gate = gate
        self.entered = entered
        self.delay_seconds = delay_seconds
        self.config: dict[str, Any] = {"model_id": "gpt-4o-mini"}
        self.calls: list[dict[str, Any]] = []
        self.seen_turn_var: list[Any] = []

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    async def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_specs: Any = None,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        self.calls.append({"messages": messages, "tool_specs": tool_specs, "system_prompt": system_prompt})
        self.seen_turn_var.append(_TEST_TURN_VAR.get())
        if self.entered is not None:
            self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        yield {"contentBlockDelta": {"delta": {"text": self.response_text}}}
        yield {"messageStop": {"stopReason": "end_turn"}}


_TEST_TURN_VAR: contextvars.ContextVar[str | None] = turn_scoped(
    contextvars.ContextVar("test_post_turn_var", default=None), None
)


def _store(tmp_path: Path, name: str = "tagging.db") -> tuple[ConversationStore, Any]:
    db_path = tmp_path / name
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    return (
        ConversationStore(
            db_path=str(db_path),
            artifacts_dir=tmp_path / "conv_artifacts",
            storage_settings=settings,
        ),
        settings,
    )


def _seed_conversation_turn(
    store: ConversationStore,
    *,
    conversation_id: str,
    task_id: str,
    owner: str = ALICE,
    problem: str = "Review PR #413",
) -> int:
    store.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="TeamArchitect",
        requester_name=owner,
        requester_id=owner,
        root_task_id=task_id,
        subject_preview=problem,
        owner_canonical_user_id=owner,
    )
    turn = store.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name=owner,
        requester_id=owner,
        correlation_id=f"corr_{task_id}",
        problem_text=problem,
        task_status="completed",
        owner_canonical_user_id=owner,
    )
    return int(turn["turn_index"])


def test_zero_llm_structural_extraction_all_8_prefixes_secret_rejection_and_interaction_scoping(
    tmp_path: Path,
) -> None:
    """Verify deterministic extraction across real catalog tools/args, WorkLedger labels, all 8 prefixes, secret rejection, and scoping."""

    # Every tool_id in TOOL_ID_TO_DOMAIN must exist in the live access catalog.
    catalog = load_catalog()
    live_tool_ids = {fn.tool_id for fn in catalog.functions.values()}
    assert set(TOOL_ID_TO_DOMAIN).issubset(live_tool_ids)

    # Real catalog function names resolve to expected domains (and wrapper tools stay None).
    assert map_tool_name_to_domain("exa_search") == "web"
    assert map_tool_name_to_domain("brave_web_search_artifact") == "web"
    assert map_tool_name_to_domain("create_scheduled_job") == "schedule"
    assert map_tool_name_to_domain("list_scheduled_jobs") == "schedule"
    assert map_tool_name_to_domain("objectives") == "objective"
    assert map_tool_name_to_domain("create_execution_job") == "execution"
    assert map_tool_name_to_domain("run_execution_ssh_command") == "execution"
    assert map_tool_name_to_domain("knowledge_read") == "knowledge"
    assert map_tool_name_to_domain("secure_cli", tool_input={"provider": "github"}) == "github"
    assert map_tool_name_to_domain("call_tool") is None
    assert map_tool_name_to_domain("wait") is None

    task = Task(
        task_id="task_struct_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Please check the deploy PR",
    )
    meta = MessageMeta(
        msg_correlation_id="corr_1",
        conversation_id="conv_struct",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ALICE,
            scheduled_job_id="sched_nightly",
        ),
    )
    task_info = SimpleNamespace(task=task, meta=meta, objective_id="obj_q4_launch")
    work_ledger_labels = [
        WorkLedgerLabelRow(
            team_id=TEAM,
            owner_agent_id="lead_1",
            task_id="task_struct_1",
            label_kind="subtask",
            label_number=1,
            record_id="sub_1",
            idempotency_key="outbox:1",
            state="completed",
            summary="Check PR",
            metadata={"target": "CodingAgent"},
            created_at="2026-12-23T00:00:00Z",
            updated_at="2026-12-23T00:00:00Z",
            last_event_seq=1,
        )
    ]
    strands_messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "tu_1",
                        "name": "call_tool",
                        "input": {
                            "name": "secure_cli",
                            "inputs": {
                                "provider": "github",
                                "owner": "Acme",
                                "repo": "Universal-Agents",
                                "pr_number": 413,
                                "issue_number": 88,
                            },
                        },
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_2",
                        "name": "knowledge_read",
                        "input": {
                            "page": "team/github-release-process",
                        },
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_3",
                        "name": "knowledge_read",
                        "input": {
                            "page": "ghp_0123456789abcdef0123456789abcdef0123",
                        },
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_4",
                        "name": "exa_search",
                        "input": {"query": "nats jetstream"},
                    }
                },
            ],
        }
    ]
    extracted = extract_structural_turn_tags(
        task_info=task_info,
        strands_messages=strands_messages,
        work_ledger_labels=work_ledger_labels,
        max_tags=10,
    )
    assert len(extracted) <= 10
    assert "obj:obj_q4_launch" in extracted
    assert "sched:sched_nightly" in extracted
    assert "repo:acme/universal-agents" in extracted
    assert "pr:413" in extracted
    assert "issue:88" in extracted
    assert "kb:team/github-release-process" in extracted
    assert "worker:codingagent" in extracted
    assert "tool:github" in extracted
    assert "tool:knowledge" in extracted
    assert "tool:web" in extracted
    assert not any("ghp_" in tag for tag in extracted)

    # Scoping policy across all four InteractionClasses.
    assert decide_tagging_policy(InteractionClass.HUMAN_LEAD).allow_structural is True
    assert decide_tagging_policy(InteractionClass.HUMAN_LEAD).allow_semantic is True
    assert decide_tagging_policy(InteractionClass.HUMAN_LEAD).scope_kind == "personal"

    assert decide_tagging_policy(InteractionClass.LEAD_WORKER, is_terminal_outcome=True).allow_structural is True
    assert decide_tagging_policy(InteractionClass.LEAD_WORKER, is_terminal_outcome=True).allow_semantic is False
    assert decide_tagging_policy(InteractionClass.LEAD_WORKER, is_terminal_outcome=True).scope_kind == "task"
    assert decide_tagging_policy(InteractionClass.LEAD_WORKER, is_terminal_outcome=False).allow_structural is False

    assert decide_tagging_policy(InteractionClass.WORKER_PEER).allow_structural is False
    assert decide_tagging_policy(InteractionClass.WORKER_PEER).allow_semantic is False
    assert decide_tagging_policy(InteractionClass.SYSTEM_AUTOMATION).allow_structural is False
    assert decide_tagging_policy(InteractionClass.SYSTEM_AUTOMATION).allow_semantic is False

    # Negative persistence tests: worker_peer and system_automation persist zero tags.
    store, _ = _store(tmp_path)
    turn_idx = _seed_conversation_turn(store, conversation_id="conv_struct", task_id="task_struct_1", owner=ALICE)
    assert (
        persist_structural_tags_for_turn(
            conversation_store=store,
            conversation_id="conv_struct",
            turn_index=turn_idx,
            expected_owner_canonical_user_id=ALICE,
            interaction_class=InteractionClass.WORKER_PEER,
            team_id=TEAM,
            agent_id="worker_1",
            from_tainted_turn=False,
            task_info=task_info,
            strands_messages=strands_messages,
        )
        == []
    )
    assert (
        persist_structural_tags_for_turn(
            conversation_store=store,
            conversation_id="conv_struct",
            turn_index=turn_idx,
            expected_owner_canonical_user_id=ALICE,
            interaction_class=InteractionClass.SYSTEM_AUTOMATION,
            team_id=TEAM,
            agent_id="lead_1",
            from_tainted_turn=False,
            task_info=task_info,
            strands_messages=strands_messages,
        )
        == []
    )
    assert store.list_turn_tags(conversation_id="conv_struct", turn_index=turn_idx) == []


@pytest.mark.asyncio
async def test_lead_worker_outcome_structural_tags_written_through_handle_task_response(
    tmp_path: Path,
) -> None:
    """Verify the real _handle_task_response path writes lead_worker structural outcome tags on the parent turn."""

    store, settings = _store(tmp_path, "subtask_outcome.db")
    parent_id = "task_parent_1"
    subtask_id = "task_sub_1"
    conv_id = "conv_parent_1"
    turn_idx = _seed_conversation_turn(store, conversation_id=conv_id, task_id=parent_id, owner=ALICE)
    # Record worker subtask as tainted in durable provenance.
    store.record_task_provenance_taint(subtask_id, team_id=TEAM, tainted=True, taint_sources=("web_search",))

    tm = TaskManager(db_path=str(tmp_path / "subtask_outcome.db"), storage_settings=settings)
    parent_meta = MessageMeta(
        msg_correlation_id="corr_p",
        conversation_id=conv_id,
        requester_type=RequesterType.USER_REQUESTER,
    )
    parent_task = Task(task_id=parent_id, task_type=MessageMetaType.REQUEST, problem_statement="Investigate repo")
    tm.add_task(
        task=parent_task,
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=parent_meta,
        owner_person_id=ALICE,
    )
    sub_meta = MessageMeta(
        msg_correlation_id="corr_s",
        conversation_id=conv_id,
        requester_type=RequesterType.AGENT_REQUESTER,
        to_agent_name="ResearchAgent",
        to_named_agent_type="ResearchAgent",
    )
    sub_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect github PR",
    )
    tm.add_subtask(
        parent_id,
        sub_task,
        MessageHeader(
            from_routing_path="/team/t/agent/lead",
            to_routing_path="/team/t/agent/worker_1",
            to_agent_id="worker_1",
        ),
        sub_meta,
    )

    async def _noop_async(*_a: Any, **_kw: Any) -> Any:
        return None

    fake_coord = SimpleNamespace(
        defer_envelope_if_blocked=lambda **_kw: False,
        replay_event_id=None,
    )
    lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        logger=logging.getLogger("test_lead_worker_outcome"),
        task_manager=tm,
        stores=SimpleNamespace(conversation_store=store, artifact_repository=None),
        strands_runtime=AgentStrandsRuntimeState(),
        runtime_housekeeping=SimpleNamespace(agent_id_by_name={"ResearchAgent": "worker_1"}),
        get_runtime_coordinator=lambda: fake_coord,
        _notify_subtask_outcome=_noop_async,
        _maybe_resume_parent_after_subtask_update=_noop_async,
        _record_work_ledger_subtask_outcome=_noop_async,
        _deliver_parent_task_if_ready=_noop_async,
        resume_parent_task_if_ready=_noop_async,
    )
    response_task = Task(
        task_id=subtask_id,
        parent_task_id=parent_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Inspect github PR",
        task_state=[(ProgressState.COMPLETED, datetime.now(timezone.utc).isoformat())],
        answer=TaskAnswer(
            answer="Checked PR #413 cleanly.",
            tools_used=["github_get_pull_request", "web_search"],
        ),
    )
    await _handle_task_response(
        lead,
        response_task,
        MessageHeader(
            from_routing_path="/team/t/agent/worker_1",
            to_routing_path="/team/t/agent/lead_1",
            from_agent_id="worker_1",
        ),
        MessageMeta(
            msg_correlation_id="corr_s",
            from_agent_name="ResearchAgent",
            from_named_agent_type="ResearchAgent",
        ),
    )

    tags = {row["tag"]: row for row in store.list_turn_tags(conversation_id=conv_id, turn_index=turn_idx)}
    assert "worker:researchagent" in tags
    assert "tool:github" in tags
    assert "tool:web" in tags
    assert tags["worker:researchagent"]["scope_kind"] == "task"
    assert tags["worker:researchagent"]["tag_kind"] == "structural"
    assert tags["worker:researchagent"]["source"] == "runtime_structural"
    assert tags["worker:researchagent"]["from_tainted_turn"] is True


@pytest.mark.asyncio
async def test_async_post_turn_tagger_nonblocking_isolation_departure_race_and_clean_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0ms enqueue, detached context, late-write drop on departure, and clean shutdown."""

    person_model_runtime.forget_cached_profiles()
    store, settings = _store(tmp_path, "async_tagger.db")
    departure = PersonDepartureRepository(settings)
    conv_id = "conv_async_1"
    t1 = _seed_conversation_turn(store, conversation_id=conv_id, task_id="task_as1", owner=ALICE, problem="Thanks!")
    t2 = _seed_conversation_turn(store, conversation_id=conv_id, task_id="task_as2", owner=ALICE, problem="TLS setup")

    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    agent = SimpleNamespace(
        id="lead_async",
        team_id=TEAM,
        model_provider="openai",
        model_id="gpt-4.1",
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        openai_codex=None,
        xai_oauth=None,
        instance_root=str(tmp_path),
        system1={"enabled": "on", "provider": "openai", "model_id": "gpt-4o-mini", "timeout_ms": 500},
        task_manager=SimpleNamespace(storage_settings=settings),
        strands_runtime=AgentStrandsRuntimeState(strands_generation=1),
        turn_execution=AgentTurnExecutionState(),
        should_exit=asyncio.Event(),
    )
    signed_ctx = {"canonical_user_id": ALICE, "task_context": {"subject_id": ALICE}}

    # 1. Enqueue returns in ~0ms (non-blocking), runs in detached_context(), persists chatter carrier row.
    chatter_model = _BlockingFakeSystem1Model(
        response_text='{"tags": [], "matched_active_topic_id": null, "is_ephemeral_chatter": true, "has_decision_or_change": false, "has_open_loop": false, "possible_retraction": false}',
        delay_seconds=0.05,
    )
    tagger = System1PostTurnTagger(max_queued=4, max_concurrency=2, model_override=chatter_model)
    token = _TEST_TURN_VAR.set("leaked-turn-value")
    try:
        started = time.monotonic()
        task = tagger.enqueue(
            agent=agent,
            conversation_store=store,
            job=PostTurnTaggingJob(
                conversation_id=conv_id,
                turn_index=t1,
                team_id=TEAM,
                agent_id=agent.id,
                owner_person_id=ALICE,
                key_context=signed_ctx,
                user_message_excerpt="Thanks, sounds good!",
                assistant_answer_summary="Glad to help!",
                tool_names=(),
                recent_person_tags=(),
                from_tainted_turn=False,
                timeout_ms=500,
            ),
        )
        enqueue_elapsed = time.monotonic() - started
    finally:
        _TEST_TURN_VAR.reset(token)

    assert task is not None
    assert enqueue_elapsed < 0.03
    await task
    # Detached context cleared turn-scoped contextvars.
    assert chatter_model.seen_turn_var == [None]
    # Chatter carrier row persisted without inventing fake active tags or touching Layer-3 text.
    assert store.list_turn_tags(conversation_id=conv_id, turn_index=t1) == []
    signals = store.get_turn_signal_flags(conversation_id=conv_id, turn_index=t1)
    assert signals is not None and signals["signal_flags"]["is_ephemeral_chatter"] is True

    # 2. Hold person's records while System 1 call is blocked -> late write drops with 0 orphaned rows.
    entered = asyncio.Event()
    gate = asyncio.Event()
    blocked_model = _BlockingFakeSystem1Model(entered=entered, gate=gate)
    tagger_race = System1PostTurnTagger(model_override=blocked_model)
    race_task = tagger_race.enqueue(
        agent=agent,
        conversation_store=store,
        job=PostTurnTaggingJob(
            conversation_id=conv_id,
            turn_index=t2,
            team_id=TEAM,
            agent_id=agent.id,
            owner_person_id=ALICE,
            key_context=signed_ctx,
            user_message_excerpt="Enable TLS on NATS",
            assistant_answer_summary="Configured tls://",
            tool_names=("file_write",),
            recent_person_tags=(),
            from_tainted_turn=False,
            timeout_ms=1000,
        ),
    )
    assert race_task is not None
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    assert departure.hold_person_records(TEAM, ALICE, at=datetime.now(timezone.utc)) > 0
    gate.set()
    await race_task
    assert store.list_turn_tags(conversation_id=conv_id, turn_index=t2) == []
    assert store.get_turn_signal_flags(conversation_id=conv_id, turn_index=t2) is None

    # Restore Alice and test saving own_model between enqueue and run blocks execution.
    assert departure.restore_person_records(TEAM, ALICE) > 0
    gate2 = asyncio.Event()
    entered2 = asyncio.Event()
    iso_model = _BlockingFakeSystem1Model()
    # Occupy the single semaphore slot so second job sits queued while Alice saves own_model.
    blocker_model = _BlockingFakeSystem1Model(entered=entered2, gate=gate2)
    tagger_iso = System1PostTurnTagger(max_queued=4, max_concurrency=1, model_override=blocker_model)
    t_first = tagger_iso.enqueue(
        agent=agent,
        conversation_store=store,
        job=PostTurnTaggingJob(
            conversation_id=conv_id,
            turn_index=t1,
            team_id=TEAM,
            agent_id=agent.id,
            owner_person_id=ALICE,
            key_context=signed_ctx,
            user_message_excerpt="first",
            assistant_answer_summary="first",
            tool_names=(),
            recent_person_tags=(),
            from_tainted_turn=False,
            timeout_ms=1000,
        ),
    )
    await asyncio.wait_for(entered2.wait(), timeout=2.0)
    # Enqueue second job before Alice sets own_model; swap model to iso_model after first finishes.
    t_second = tagger_iso.enqueue(
        agent=agent,
        conversation_store=store,
        job=PostTurnTaggingJob(
            conversation_id=conv_id,
            turn_index=t2,
            team_id=TEAM,
            agent_id=agent.id,
            owner_person_id=ALICE,
            key_context=signed_ctx,
            user_message_excerpt="private alice data",
            assistant_answer_summary="private alice answer",
            tool_names=(),
            recent_person_tags=(),
            from_tainted_turn=False,
            timeout_ms=1000,
        ),
    )
    PersonSettings(AccessRepository(settings), TEAM).set_own_model(
        ALICE,
        PersonModelProfileV1(
            kind=EndpointKind.OPENAI,
            base_url="https://api.openai.com/v1",
            model_id="gpt-4.1",
            supports_images=True,
            context_window_tokens=128_000,
            tested_at_utc=datetime.now(timezone.utc),
        ),
        by=ALICE,
    )
    tagger_iso._model_override = iso_model  # noqa: SLF001 - inspect second queued job
    gate2.set()
    assert t_first is not None and t_second is not None
    await asyncio.gather(t_first, t_second)
    assert iso_model.calls == []

    # 3. Clean shutdown cancels pending tasks, joins active DB writes, and refuses new jobs.
    gate3 = asyncio.Event()
    entered3 = asyncio.Event()
    tagger_stop = System1PostTurnTagger(model_override=_BlockingFakeSystem1Model(entered=entered3, gate=gate3))
    PersonSettings(AccessRepository(settings), TEAM).set_own_model(ALICE, None, by=ALICE)
    st_task = tagger_stop.enqueue(
        agent=agent,
        conversation_store=store,
        job=PostTurnTaggingJob(
            conversation_id=conv_id,
            turn_index=t2,
            team_id=TEAM,
            agent_id=agent.id,
            owner_person_id=ALICE,
            key_context=signed_ctx,
            user_message_excerpt="pending work",
            assistant_answer_summary="pending work",
            tool_names=(),
            recent_person_tags=(),
            from_tainted_turn=False,
            timeout_ms=5000,
        ),
    )
    assert st_task is not None
    await asyncio.wait_for(entered3.wait(), timeout=2.0)
    await tagger_stop.cancel_and_drain()
    assert tagger_stop.pending_count == 0
    assert st_task.done()
    # Refuses new jobs once closing has started.
    assert (
        tagger_stop.enqueue(
            agent=agent,
            conversation_store=store,
            job=PostTurnTaggingJob(
                conversation_id=conv_id,
                turn_index=t2,
                team_id=TEAM,
                agent_id=agent.id,
                owner_person_id=ALICE,
                key_context=signed_ctx,
                user_message_excerpt="after close",
                assistant_answer_summary="after close",
                tool_names=(),
                recent_person_tags=(),
                from_tainted_turn=False,
            ),
        )
        is None
    )


def test_agent_turn_decision_turn_tags_never_fails_validation_hidden_on_workers_and_lead_inline_fallback(
    tmp_path: Path,
) -> None:
    """Verify 11 tags/wrong types never fail turn validation, hidden on worker schemas, and stripped lead_inline fallback."""

    lead_schema = ModelAgentTurnDecision.model_json_schema()
    assert "turn_tags" in lead_schema["properties"]
    fw_schema = FireworksModelAgentTurnDecision.model_json_schema()
    assert "turn_tags" in fw_schema["properties"]
    compat_schema = CompatibleModelAgentTurnDecision.model_json_schema()
    assert "turn_tags" in compat_schema["properties"]

    # Both worker models hide turn_tags from JSON schema AND silently drop unsolicited non-empty lists.
    assert "turn_tags" not in ModelWorkerTurnDecision.model_json_schema()["properties"]
    assert "turn_tags" not in CompatibleWorkerTurnDecision.model_json_schema()["properties"]
    worker_direct = ModelWorkerTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": {"answer": "Worker finished."}},
                }
            ],
            "turn_tags": ["a", "b"],
        }
    )
    assert worker_direct.turn_tags is None
    worker_compat = CompatibleWorkerTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {"answer": "Worker finished."},
                }
            ],
            "turn_tags": ["a", "b"],
        }
    )
    assert worker_compat.turn_tags is None

    # 11 tags + wrong types + blanks are trimmed/coerced to <= 10 strings and NEVER fail turn validation!
    raw_11_tags = [f"topic-{i}" for i in range(1, 13)] + [123, None, "  "]
    action_payload = {
        "action_type": "task_response",
        "task": {
            "answer": {"answer": "All done."},
        },
    }
    direct = ModelAgentTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [action_payload],
            "turn_tags": raw_11_tags,
        }
    )
    assert direct.turn_tags is not None
    assert len(direct.turn_tags) == 10
    runtime_direct = direct.to_runtime_decision()
    assert runtime_direct.turn_tags == [f"topic-{i}" for i in range(1, 11)]
    # Stripped automatically from serialized runtime decision / delivery / Layer-3 storage.
    assert "turn_tags" not in runtime_direct.model_dump(mode="json")

    # Non-list turn_tags does not fail validation either.
    bad_type = ModelAgentTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [action_payload],
            "turn_tags": "not-a-list",
        }
    )
    assert bad_type.turn_tags is None

    # Compatible/Fireworks wrapper carries turn_tags through to_runtime_decision().
    fw = CompatibleModelAgentTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "task_response",
                    "task": {
                        "answer": "All done.",
                    },
                }
            ],
            "turn_tags": ["release", "nats", "sk-proj-secret01234567890"],
        }
    )
    runtime_fw = fw.to_runtime_decision()
    assert runtime_fw.turn_tags == ["release", "nats", "sk-proj-secret01234567890"]

    # Stripped lead_inline persistence redacts/rejects secrets, preserves monotonic taint, and keeps Layer-3 untouched.
    store, _ = _store(tmp_path, "inline_fallback.db")
    t_idx = _seed_conversation_turn(store, conversation_id="conv_inline", task_id="t_lead_1", owner=ALICE)
    persisted = persist_inline_lead_turn_tags(
        conversation_store=store,
        conversation_id="conv_inline",
        turn_index=t_idx,
        owner_person_id=ALICE,
        raw_tags=runtime_fw.turn_tags,
        team_id=TEAM,
        agent_id="lead_1",
        from_tainted_turn=True,
    )
    assert persisted == ["release", "nats"]
    stored = {row["tag"]: row for row in store.list_turn_tags(conversation_id="conv_inline", turn_index=t_idx)}
    assert set(stored.keys()) == {"release", "nats"}
    assert stored["release"]["source"] == "lead_inline"
    assert stored["release"]["tag_kind"] == "semantic"
    assert stored["release"]["scope_kind"] == "personal"
    assert stored["release"]["from_tainted_turn"] is True


def _make_lead_for_finalization(
    *,
    tmp_path: Path,
    db_name: str,
    system1_enabled: str,
    model_override: Any = None,
    access_repo: Any = None,
) -> tuple[Any, ConversationStore, TaskManager, dict[str, Any]]:
    store, settings = _store(tmp_path, db_name)
    tm = TaskManager(db_path=str(tmp_path / db_name), storage_settings=settings)
    signed_ctx = {"canonical_user_id": ALICE, "task_context": {"subject_id": ALICE}}
    strands_rt = AgentStrandsRuntimeState(strands_generation=1)
    turn_exec = AgentTurnExecutionState()
    if model_override is not None:
        turn_exec.system1_post_turn_tagger = System1PostTurnTagger(model_override=model_override)
    if access_repo is None:
        access_repo = AccessRepository(settings)

    async def _noop_async(*_a: Any, **_kw: Any) -> Any:
        return None

    lead = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        model_provider="openai",
        model_id="gpt-5.2",
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        openai_codex=None,
        xai_oauth=None,
        instance_root=str(tmp_path),
        llm_endpoint=SimpleNamespace(kind=EndpointKind.OPENAI, api_key="sk-team"),
        system1={
            "enabled": system1_enabled,
            "provider": "openai",
            "model_id": "gpt-4o-mini",
            "timeout_ms": 2000,
        },
        logger=logging.getLogger(f"test_e2e_{db_name}"),
        task_manager=tm,
        stores=SimpleNamespace(
            conversation_store=store,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
            access_repository=access_repo,
        ),
        strands_runtime=strands_rt,
        turn_execution=turn_exec,
        should_exit=None,
        _publish_turn_outbound=None,
        notify_context_after_turn=_noop_async,
        _complete_task_and_schedule_aar_review=_noop_async,
        refresh_self_agent_state=_noop_async,
    )
    return lead, store, tm, signed_ctx


@pytest.mark.asyncio
async def test_completed_turn_finalization_via_apply_task_processing_result_and_resumed_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real completed-turn paths (apply_task_processing_result and resume_parent_task_if_ready) run System 1 or lead_inline and leave nothing pending."""

    monkeypatch.setattr(person_model_runtime, "broker_key_context_from_meta", lambda meta, person_id=None, **_kw: {
        "canonical_user_id": person_id or ALICE,
        "task_context": {"subject_id": person_id or ALICE},
    })
    monkeypatch.setattr(
        "custom_agents.task_message_runtime.task_strands_messages",
        lambda _tid: [
            {"role": "user", "content": [{"text": "Let's plan the release."}]},
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu_kb",
                            "name": "knowledge_read",
                            "input": {"page": "team/release-checklist"},
                        }
                    }
                ],
            },
        ],
    )
    monkeypatch.setattr(
        "custom_agents.subtask_watchdog_runtime.task_strands_messages",
        lambda _tid: [{"role": "user", "content": [{"text": "Finish the delegated plan."}]}],
    )
    person_model_runtime.forget_cached_profiles()
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    # 1a. apply_task_processing_result with System 1 ON -> system1_semantic + signal flags + structural + pending cleared.
    fake_s1 = _BlockingFakeSystem1Model(
        response_text=(
            '{"tags": ["release-planning"], "matched_active_topic_id": "release-planning", '
            '"is_ephemeral_chatter": false, "has_decision_or_change": true, '
            '"has_open_loop": false, "possible_retraction": false}'
        )
    )
    lead_on, store_on, tm_on, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="apply_s1_on.db",
        system1_enabled="on",
        model_override=fake_s1,
    )
    t_on = _seed_conversation_turn(store_on, conversation_id="conv_on", task_id="task_on", owner=ALICE)
    meta_on = MessageMeta(
        msg_correlation_id="corr_on",
        conversation_id="conv_on",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    task_on = Task(task_id="task_on", task_type=MessageMetaType.REQUEST, problem_statement="Plan the release")
    tm_on.add_task(
        task=task_on,
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=meta_on,
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_on, "task_on", ["unused-inline"])
    await apply_task_processing_result(
        lead_on,
        "task_on",
        tm_on.get_task_info("task_on"),
        Task(
            task_id="task_on",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Plan the release",
            answer="Release checklist verified.",
        ),
    )
    assert lead_on.turn_execution.pending_inline_turn_tags == {}
    tagger_on = lead_on.turn_execution.system1_post_turn_tagger
    assert tagger_on is not None
    await asyncio.gather(*list(tagger_on._tasks))
    tags_on = {row["tag"]: row for row in store_on.list_turn_tags(conversation_id="conv_on", turn_index=t_on)}
    assert tags_on["release-planning"]["source"] == "system1_semantic"
    assert "kb:team/release-checklist" in tags_on
    assert "tool:knowledge" in tags_on
    flags_on = store_on.get_turn_signal_flags(conversation_id="conv_on", turn_index=t_on)
    assert flags_on is not None and flags_on["signal_flags"]["has_decision_or_change"] is True

    # 1b. apply_task_processing_result with System 1 OFF -> lead_inline stored and pending cleared.
    lead_off, store_off, tm_off, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="apply_s1_off.db",
        system1_enabled="off",
    )
    t_off = _seed_conversation_turn(store_off, conversation_id="conv_off", task_id="task_off", owner=ALICE)
    meta_off = MessageMeta(
        msg_correlation_id="corr_off",
        conversation_id="conv_off",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    task_off = Task(task_id="task_off", task_type=MessageMetaType.REQUEST, problem_statement="Plan the release")
    tm_off.add_task(
        task=task_off,
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=meta_off,
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_off, "task_off", ["release-planning"])
    await apply_task_processing_result(
        lead_off,
        "task_off",
        tm_off.get_task_info("task_off"),
        Task(
            task_id="task_off",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Plan the release",
            answer="Release checklist verified.",
        ),
    )
    assert lead_off.turn_execution.pending_inline_turn_tags == {}
    tags_off = {row["tag"]: row for row in store_off.list_turn_tags(conversation_id="conv_off", turn_index=t_off)}
    assert tags_off["release-planning"]["source"] == "lead_inline"

    # 2. Resumed parent via subtask_watchdog_runtime.resume_parent_task_if_ready (System 1 ON & OFF).
    for mode, db_name, expected_tag, expected_source in (
        ("on", "resume_s1_on.db", "resumed-semantic", "system1_semantic"),
        ("off", "resume_s1_off.db", "followup-plan", "lead_inline"),
    ):
        fake_res = _BlockingFakeSystem1Model(
            response_text=(
                '{"tags": ["resumed-semantic"], "matched_active_topic_id": "resumed-semantic", '
                '"is_ephemeral_chatter": false, "has_decision_or_change": false, '
                '"has_open_loop": true, "possible_retraction": false}'
            )
        )
        lead_r, store_r, tm_r, _ = _make_lead_for_finalization(
            tmp_path=tmp_path,
            db_name=db_name,
            system1_enabled=mode,
            model_override=fake_res if mode == "on" else None,
        )
        pid = f"parent_{mode}"
        cid = f"conv_res_{mode}"
        t_idx = _seed_conversation_turn(store_r, conversation_id=cid, task_id=pid, owner=ALICE)
        p_meta = MessageMeta(
            msg_correlation_id=f"corr_{pid}",
            conversation_id=cid,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        )
        tm_r.add_task(
            task=Task(task_id=pid, task_type=MessageMetaType.REQUEST, problem_statement="Coordinate subtask"),
            header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
            meta=p_meta,
            owner_person_id=ALICE,
        )

        async def _fake_llm(**_kw: Any) -> Task:
            if mode == "off":
                record_pending_inline_turn_tags(lead_r, pid, ["followup-plan"])
            return Task(
                task_id=pid,
                task_type=MessageMetaType.RESPONSE,
                problem_statement="Coordinate subtask",
                answer="All subtasks synthesized.",
            )

        lead_r.process_llm_interaction = _fake_llm
        await resume_parent_task_if_ready(lead_r, pid)
        assert lead_r.turn_execution.pending_inline_turn_tags == {}
        if mode == "on":
            tagger_r = lead_r.turn_execution.system1_post_turn_tagger
            assert tagger_r is not None
            await asyncio.gather(*list(tagger_r._tasks))
            flags_r = store_r.get_turn_signal_flags(conversation_id=cid, turn_index=t_idx)
            assert flags_r is not None and flags_r["signal_flags"]["has_open_loop"] is True
        tags_r = {row["tag"]: row for row in store_r.list_turn_tags(conversation_id=cid, turn_index=t_idx)}
        assert tags_r[expected_tag]["source"] == expected_source

    # 3. Normal outbox final answer path via prepare_local_task_finalization_before_dispatch (System 1 ON non-blocking & OFF).
    gate_norm = asyncio.Event()
    entered_norm = asyncio.Event()
    blocking_norm_model = _BlockingFakeSystem1Model(
        response_text=(
            '{"tags": ["normal-dispatch-tag"], "matched_active_topic_id": "normal-dispatch-tag", '
            '"is_ephemeral_chatter": false, "has_decision_or_change": true, '
            '"has_open_loop": false, "possible_retraction": false}'
        ),
        entered=entered_norm,
        gate=gate_norm,
    )
    lead_norm_on, store_norm_on, tm_norm_on, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="norm_dispatch_on.db",
        system1_enabled="on",
        model_override=blocking_norm_model,
    )
    t_norm_on = _seed_conversation_turn(store_norm_on, conversation_id="conv_norm_on", task_id="task_norm_on", owner=ALICE)
    incoming_norm_on = Task(task_id="task_norm_on", task_type=MessageMetaType.REQUEST, problem_statement="Deploy service")
    tm_norm_on.add_task(
        task=incoming_norm_on,
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=MessageMeta(
            msg_correlation_id="corr_norm_on",
            conversation_id="conv_norm_on",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_norm_on, "task_norm_on", ["unused-norm-inline"])
    ok_on = await prepare_local_task_finalization_before_dispatch(
        lead_norm_on,
        incoming_task=incoming_norm_on,
        outgoing_task=Task(
            task_id="task_norm_on",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Deploy service",
            answer="Deployment finished.",
        ),
    )
    assert ok_on is True
    # Returns immediately BEFORE the blocking System 1 model is released (0ms added answer latency).
    assert not gate_norm.is_set()
    assert lead_norm_on.turn_execution.pending_inline_turn_tags == {}
    await asyncio.wait_for(entered_norm.wait(), timeout=2.0)
    gate_norm.set()
    await asyncio.gather(*list(lead_norm_on.turn_execution.system1_post_turn_tagger._tasks))
    tags_norm_on = {
        row["tag"]: row for row in store_norm_on.list_turn_tags(conversation_id="conv_norm_on", turn_index=t_norm_on)
    }
    assert tags_norm_on["normal-dispatch-tag"]["source"] == "system1_semantic"
    flags_norm_on = store_norm_on.get_turn_signal_flags(conversation_id="conv_norm_on", turn_index=t_norm_on)
    assert flags_norm_on is not None and flags_norm_on["signal_flags"]["has_decision_or_change"] is True

    lead_norm_off, store_norm_off, tm_norm_off, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="norm_dispatch_off.db",
        system1_enabled="off",
    )
    t_norm_off = _seed_conversation_turn(store_norm_off, conversation_id="conv_norm_off", task_id="task_norm_off", owner=ALICE)
    incoming_norm_off = Task(task_id="task_norm_off", task_type=MessageMetaType.REQUEST, problem_statement="Deploy service")
    tm_norm_off.add_task(
        task=incoming_norm_off,
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=MessageMeta(
            msg_correlation_id="corr_norm_off",
            conversation_id="conv_norm_off",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_norm_off, "task_norm_off", ["dispatch-inline-tag"])
    ok_off = await prepare_local_task_finalization_before_dispatch(
        lead_norm_off,
        incoming_task=incoming_norm_off,
        outgoing_task=Task(
            task_id="task_norm_off",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Deploy service",
            answer="Deployment finished.",
        ),
    )
    assert ok_off is True
    assert lead_norm_off.turn_execution.pending_inline_turn_tags == {}
    tags_norm_off = {
        row["tag"]: row for row in store_norm_off.list_turn_tags(conversation_id="conv_norm_off", turn_index=t_norm_off)
    }
    assert tags_norm_off["dispatch-inline-tag"]["source"] == "lead_inline"


@pytest.mark.asyncio
async def test_unknown_origin_turns_taint_all_tags_and_post_queue_refusal_or_timeout_falls_back_to_lead_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unknown-origin turns fail closed as tainted, isolated/timed-out System 1 falls back to lead_inline, and excerpts stay bounded."""

    monkeypatch.setattr(person_model_runtime, "broker_key_context_from_meta", lambda meta, person_id=None, **_kw: {
        "canonical_user_id": person_id or ALICE,
        "task_context": {"subject_id": person_id or ALICE},
    })
    person_model_runtime.forget_cached_profiles()
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    # 1. Unknown origin from (a) failing taint read and (b) empty transcript both mark structural/System 1/inline tags tainted.
    fake_s1 = _BlockingFakeSystem1Model(
        response_text='{"tags": ["unknown-s1-tag"], "is_ephemeral_chatter": false}'
    )
    lead_u, store_u, tm_u, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="unknown_taint.db",
        system1_enabled="on",
        model_override=fake_s1,
    )
    t1 = _seed_conversation_turn(store_u, conversation_id="conv_u", task_id="task_u_err", owner=ALICE)
    meta_u1 = MessageMeta(
        msg_correlation_id="corr_u1",
        conversation_id="conv_u",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    ti_err = SimpleNamespace(
        task=Task(task_id="task_u_err", task_type=MessageMetaType.REQUEST, problem_statement="Check page", answer="Done"),
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=meta_u1,
        owner_person_id=ALICE,
    )
    def _boom_taint(_tids: Any) -> Any:
        raise RuntimeError("transient db read error")

    monkeypatch.setattr(store_u, "get_tasks_provenance_taint", _boom_taint)
    monkeypatch.setattr(store_u, "get_task_provenance_taint", _boom_taint)
    await finalize_conversation_turn(
        conversation_store=store_u,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu_1",
                            "name": "knowledge_read",
                            "input": {"page": "team/runbook"},
                        }
                    }
                ],
            }
        ],
        task_manager=tm_u,
        task_info=ti_err,
        task_status=ProgressState.COMPLETED.value,
        logger=lead_u.logger,
        agent_id=lead_u.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=lead_u,
    )
    await asyncio.gather(*list(lead_u.turn_execution.system1_post_turn_tagger._tasks))
    tags_err = {row["tag"]: row for row in store_u.list_turn_tags(conversation_id="conv_u", turn_index=t1)}
    assert tags_err["kb:team/runbook"]["from_tainted_turn"] is True
    assert tags_err["unknown-s1-tag"]["from_tainted_turn"] is True
    assert store_u.list_recent_person_turn_tags(team_id=TEAM, canonical_user_id=ALICE, include_tainted=False) == []

    # (b) Empty transcript with no durable clean record -> origin_class='unknown', lead_inline tagged tainted.
    lead_empty, store_empty, tm_empty, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="unknown_empty.db",
        system1_enabled="off",
    )
    t_empty = _seed_conversation_turn(store_empty, conversation_id="conv_empty", task_id="task_empty", owner=ALICE)
    ti_empty = SimpleNamespace(
        task=Task(task_id="task_empty", task_type=MessageMetaType.REQUEST, problem_statement="Empty transcript", answer="Done"),
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=MessageMeta(
            msg_correlation_id="corr_e",
            conversation_id="conv_empty",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_empty, "task_empty", ["inline-unknown"])
    await finalize_conversation_turn(
        conversation_store=store_empty,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[],
        task_manager=tm_empty,
        task_info=ti_empty,
        task_status=ProgressState.COMPLETED.value,
        logger=lead_empty.logger,
        agent_id=lead_empty.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=lead_empty,
    )
    tags_empty = {row["tag"]: row for row in store_empty.list_turn_tags(conversation_id="conv_empty", turn_index=t_empty)}
    assert tags_empty["inline-unknown"]["source"] == "lead_inline"
    assert tags_empty["inline-unknown"]["from_tainted_turn"] is True
    assert store_empty.list_recent_person_turn_tags(team_id=TEAM, canonical_user_id=ALICE, include_tainted=False) == []

    # 2. System 1 ON + job queued, then refused at call time (saved own_model) -> lead_inline fallback stores tags.
    lead_iso, store_iso, tm_iso, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="isolated_fallback.db",
        system1_enabled="on",
        model_override=_BlockingFakeSystem1Model(),
    )
    PersonSettings(lead_iso.stores.access_repository, TEAM).set_own_model(
        ALICE,
        PersonModelProfileV1(
            kind=EndpointKind.OPENAI,
            base_url="https://api.openai.com/v1",
            model_id="gpt-4.1",
            supports_images=True,
            context_window_tokens=128_000,
            tested_at_utc=datetime.now(timezone.utc),
        ),
        by=ALICE,
    )
    t_iso = _seed_conversation_turn(store_iso, conversation_id="conv_iso", task_id="task_iso", owner=ALICE)
    ti_iso = SimpleNamespace(
        task=Task(task_id="task_iso", task_type=MessageMetaType.REQUEST, problem_statement="Isolated turn", answer="Done"),
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=MessageMeta(
            msg_correlation_id="corr_iso",
            conversation_id="conv_iso",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_iso, "task_iso", ["isolated-fallback"])
    await finalize_conversation_turn(
        conversation_store=store_iso,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[{"role": "user", "content": [{"text": "Isolated turn"}]}],
        task_manager=tm_iso,
        task_info=ti_iso,
        task_status=ProgressState.COMPLETED.value,
        logger=lead_iso.logger,
        agent_id=lead_iso.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=lead_iso,
    )
    await asyncio.gather(*list(lead_iso.turn_execution.system1_post_turn_tagger._tasks))
    tags_iso = {row["tag"]: row for row in store_iso.list_turn_tags(conversation_id="conv_iso", turn_index=t_iso)}
    assert tags_iso["isolated-fallback"]["source"] == "lead_inline"
    assert lead_iso.turn_execution.system1_post_turn_tagger._model_override.calls == []

    # 3. System 1 ON + job queued, then times out -> lead_inline fallback stores tags.
    slow_model = _BlockingFakeSystem1Model(delay_seconds=5.0)
    lead_to, store_to, tm_to, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="timeout_fallback.db",
        system1_enabled="on",
        model_override=slow_model,
    )
    lead_to.system1["timeout_ms"] = 80
    t_to = _seed_conversation_turn(store_to, conversation_id="conv_to", task_id="task_to", owner=ALICE)
    ti_to = SimpleNamespace(
        task=Task(task_id="task_to", task_type=MessageMetaType.REQUEST, problem_statement="Slow turn", answer="Done"),
        header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
        meta=MessageMeta(
            msg_correlation_id="corr_to",
            conversation_id="conv_to",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        owner_person_id=ALICE,
    )
    record_pending_inline_turn_tags(lead_to, "task_to", ["timeout-fallback"])
    await finalize_conversation_turn(
        conversation_store=store_to,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[{"role": "user", "content": [{"text": "Slow turn"}]}],
        task_manager=tm_to,
        task_info=ti_to,
        task_status=ProgressState.COMPLETED.value,
        logger=lead_to.logger,
        agent_id=lead_to.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=lead_to,
    )
    await asyncio.gather(*list(lead_to.turn_execution.system1_post_turn_tagger._tasks))
    tags_to = {row["tag"]: row for row in store_to.list_turn_tags(conversation_id="conv_to", turn_index=t_to)}
    assert tags_to["timeout-fallback"]["source"] == "lead_inline"

    # 4. Bounded pre-redaction excerpts built during storage finalization (never retain huge raw messages or cut-boundary token fragments).
    huge_problem = "Bearer sk-proj-secret01234567890 " + ("x" * 20_000)
    excerpt = build_bounded_redacted_excerpt(huge_problem, max_chars=900)
    assert len(excerpt) <= 900
    assert "sk-proj-secret01234567890" not in excerpt

    # A JWT longer than the 4x pre-cut window must not leak raw payload fragments.
    long_jwt = "eyJhbGciOiJIUzI1NiJ9." + ("eyJlbWFpbCI6ImFsaWNlQGV4YW1wbGUuY29tIn0" * 140) + ".sig1234567890"
    jwt_excerpt = build_bounded_redacted_excerpt(f"tok {long_jwt}", max_chars=900)
    assert "eyJlbWFpbCI6ImFsaWNlQGV4YW1wbGUuY29tIn0" not in jwt_excerpt
    assert "[REDACTED]" in jwt_excerpt

    # A ghp_ token straddling the pre-cut boundary must not leak any partial prefix/suffix.
    straddle_pad = ("a " * 1795)  # 3590 chars; pre_cut_limit for max_chars=900 is 3600
    straddle_token = "ghp_0123456789abcdef0123456789abcdef0123"
    straddle_excerpt = build_bounded_redacted_excerpt(f"{straddle_pad}{straddle_token}", max_chars=900)
    assert "ghp_" not in straddle_excerpt
    assert "0123456789abcdef" not in straddle_excerpt
    t_big = _seed_conversation_turn(store_to, conversation_id="conv_to", task_id="task_big", owner=ALICE)
    stage1 = _finalize_conversation_turn_storage(
        conversation_store=store_to,
        conversation_artifact_offloader=None,
        strands_messages=[{"role": "user", "content": [{"text": "ok"}]}],
        task_manager=tm_to,
        task_info=SimpleNamespace(
            task=Task(task_id="task_big", task_type=MessageMetaType.REQUEST, problem_statement=huge_problem, answer="y" * 10_000),
            header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
            meta=MessageMeta(
                msg_correlation_id="corr_big",
                conversation_id="conv_to",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            owner_person_id=ALICE,
        ),
        task_status=ProgressState.COMPLETED.value,
        logger=lead_to.logger,
        agent_id=lead_to.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        is_team_lead=True,
    )
    assert stage1 is not None and t_big >= 1
    assert len(stage1["user_message_excerpt"]) <= 900
    assert "sk-proj-secret01234567890" not in stage1["user_message_excerpt"]
    assert len(stage1["assistant_response_summary"]) <= 900


@pytest.mark.asyncio
async def test_post_completion_db_error_never_aborts_delivery_and_post_turn_timeout_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-completion OperationalError in tagging does not fail turn finalization, and background jobs use post_turn_timeout_ms."""
    import sqlite3

    lead, store, tm, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="post_err.db",
        system1_enabled="on",
    )
    lead.system1["timeout_ms"] = 500
    lead.system1["post_turn_timeout_ms"] = 3300

    # 1. OperationalError raised by get_turn_by_task_id after update_turn_completion commits must NOT raise.
    _seed_conversation_turn(store, conversation_id="conv_err", task_id="task_err", owner=ALICE)
    monkeypatch.setattr(
        store,
        "get_turn_by_task_id",
        lambda _tid: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    stage1 = _finalize_conversation_turn_storage(
        conversation_store=store,
        conversation_artifact_offloader=None,
        strands_messages=[{"role": "user", "content": [{"text": "hello"}]}],
        task_manager=tm,
        task_info=SimpleNamespace(
            task=Task(task_id="task_err", task_type=MessageMetaType.REQUEST, problem_statement="hello", answer="done"),
            header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
            meta=MessageMeta(
                msg_correlation_id="corr_err",
                conversation_id="conv_err",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            owner_person_id=ALICE,
        ),
        task_status=ProgressState.COMPLETED.value,
        logger=lead.logger,
        agent_id=lead.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        is_team_lead=True,
    )
    assert stage1 is not None

    # 2. Enqueued PostTurnTaggingJob uses post_turn_timeout_ms (not router timeout_ms) and carries expected_task_id.
    captured_jobs: list[PostTurnTaggingJob] = []

    class _CapturingTagger:
        def enqueue(self, *, job: PostTurnTaggingJob, **_kw: Any) -> Any:
            captured_jobs.append(job)
            return SimpleNamespace()

    lead2, store2, tm2, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="post_to.db",
        system1_enabled="on",
    )
    lead2.system1["timeout_ms"] = 500
    lead2.system1["post_turn_timeout_ms"] = 3300
    lead2.turn_execution.system1_post_turn_tagger = _CapturingTagger()
    monkeypatch.setattr(
        person_model_runtime,
        "broker_key_context_from_meta",
        lambda meta, person_id=None, **_kw: {
            "canonical_user_id": person_id or ALICE,
            "task_context": {"subject_id": person_id or ALICE},
        },
    )
    _seed_conversation_turn(store2, conversation_id="conv_to2", task_id="task_to2", owner=ALICE)
    await finalize_conversation_turn(
        conversation_store=store2,
        conversation_compactor=None,
        conversation_artifact_offloader=None,
        strands_messages=[{"role": "user", "content": [{"text": "check status"}]}],
        task_manager=tm2,
        task_info=SimpleNamespace(
            task=Task(task_id="task_to2", task_type=MessageMetaType.REQUEST, problem_statement="check status", answer="ok"),
            header=MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead"),
            meta=MessageMeta(
                msg_correlation_id="corr_to2",
                conversation_id="conv_to2",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            owner_person_id=ALICE,
        ),
        task_status=ProgressState.COMPLETED.value,
        logger=lead2.logger,
        agent_id=lead2.id,
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        agent=lead2,
    )
    assert len(captured_jobs) == 1
    assert captured_jobs[0].timeout_ms == 3300
    assert captured_jobs[0].expected_task_id == "task_to2"


@pytest.mark.asyncio
async def test_outbox_inline_turn_tags_cleared_by_tagless_decision_and_agent_exit_shuts_down_tagger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct regression tests for outbox inline turn_tags buffering/clearing and agent exit tagger shutdown."""
    from unittest.mock import AsyncMock
    from custom_agents import strands_agent, turn_action_outbox_runtime
    from custom_agents.system1_post_turn_tagger import pop_pending_inline_turn_tags
    from custom_agents.structured_llm_messages import (
        StructuredAgentTurnDecision,
        StructuredTaskPayload,
        TaskResponseAction,
    )

    lead, _store, tm, _ = _make_lead_for_finalization(
        tmp_path=tmp_path,
        db_name="outbox_inline.db",
        system1_enabled="off",
    )
    task = Task(task_id="task_draft", task_type=MessageMetaType.REQUEST, problem_statement="Plan release")
    header = MessageHeader(from_routing_path="/team/t/user/u", to_routing_path="/team/t/agent/lead")
    meta = MessageMeta(
        msg_correlation_id="corr_draft",
        conversation_id="conv_draft",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ALICE),
    )
    tm.add_task(task=task, header=header, meta=meta, owner_person_id=ALICE)

    class _FakeCoord:
        def begin_batch(self, **_kw: Any) -> Any:
            return SimpleNamespace(lease_id="lease_1")

        def complete_batch(self, **_kw: Any) -> None:
            return None

        def finish_batch(self, **_kw: Any) -> None:
            return None

        def record_batch_completed(self, **_kw: Any) -> None:
            return None

    lead.get_runtime_coordinator = lambda: _FakeCoord()
    lead.name = "TeamArchitect"
    lead._history_task_id_for_content = lambda content: getattr(content, "task_id", None)
    lead._ensure_turn_action_source_task = AsyncMock()
    monkeypatch.setattr(
        tm.runtime_operations_coordinator,
        "create_turn_action_batch",
        lambda *_a, **_kw: SimpleNamespace(batch_id="batch_1"),
    )
    monkeypatch.setattr(
        tm.runtime_operations_coordinator,
        "list_turn_action_records",
        lambda _bid: [],
    )
    monkeypatch.setattr(
        tm.runtime_operations_coordinator,
        "mark_turn_action_batch_status",
        lambda *_a, **_kw: None,
    )

    # First decision buffers inline turn_tags.
    draft_decision = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="Draft"),
            )
        ],
        turn_tags=["discarded-draft-tag"],
    )
    await turn_action_outbox_runtime._execute_turn_decision_outbox(
        lead,
        decision=draft_decision,
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
    )
    assert lead.turn_execution.pending_inline_turn_tags.get("task_draft") == ["discarded-draft-tag"]

    # Subsequent tagless final decision clears the buffered draft tags!
    final_decision = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="Final"),
            )
        ],
        turn_tags=None,
    )
    await turn_action_outbox_runtime._execute_turn_decision_outbox(
        lead,
        decision=final_decision,
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
    )
    assert "task_draft" not in lead.turn_execution.pending_inline_turn_tags
    assert pop_pending_inline_turn_tags(lead, "task_draft") == []

    # Direct regression test for UniversalAgent._cleanup_nats_runtime_on_exit cancelling post-turn tagger.
    drained = False

    class _SpyTagger:
        async def cancel_and_drain(self) -> None:
            nonlocal drained
            drained = True

    monkeypatch.setattr(strands_agent, "close_pending_work", AsyncMock())
    monkeypatch.setattr(strands_agent, "cancel_agent_background_compactions", AsyncMock())
    monkeypatch.setattr(strands_agent, "unregister_local_worker", lambda _id: None)
    monkeypatch.setattr(strands_agent, "_stop_local_team_members", AsyncMock())
    fake_exit_agent = SimpleNamespace(
        id="lead_exit",
        team_id=None,
        turn_execution=SimpleNamespace(system1_post_turn_tagger=_SpyTagger()),
        _cancel_scheduler_pass=lambda: None,
        _local_schedule_task=None,
        _self_refresh_task=None,
        _scheduler_task=None,
        team_comms=None,
        _close_runtime_stores=lambda: None,
        refresh_self_agent_state=AsyncMock(),
    )
    adapter = SimpleNamespace(close=AsyncMock())
    await strands_agent.UniversalAgent._cleanup_nats_runtime_on_exit(
        fake_exit_agent,
        adapter,
        close_adapter=False,
    )
    assert drained is True


def test_excerpt_scrubs_common_credentials_and_github_reserved_routes_skipped() -> None:
    """Verify common credential patterns are scrubbed in post-turn excerpts, reserved GitHub paths emit no repo tags, and search_past_threads documents structural prefixes."""
    from custom_tools.providers.context_memory import search_past_threads

    # 1. All common credential formats (env, JSON, headers, tokens, PEM/orphan-END PEM) scrubbed while ordinary prose stays intact.
    pem_block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAsecretbodydata\n-----END RSA PRIVATE KEY-----"
    raw_secret_text = (
        "The token budget is 400 tokens. "
        "password: superSecretValue99 "
        "DB_PASSWORD=dbHunter2 "
        "OPENAI_API_KEY=openaiSecret77 "
        "AWS_SECRET_ACCESS_KEY=awsSecretAccess99 "
        '{"password": "jsonPass88"} '
        "{'api_key': 'singleKey66'} "
        '"Authorization": "Bearer quotedAuth55" '
        "token=bareTok44 "
        "aws=AKIAIOSFODNN7EXAMPLE "
        "Authorization: Bearer myTopSecretBearerToken123456 "
        "api_key=my_custom_api_key_98765 "
        f"{pem_block}"
    )
    scrubbed = build_bounded_redacted_excerpt(raw_secret_text, max_chars=900)
    for leaked in (
        "superSecretValue99",
        "dbHunter2",
        "openaiSecret77",
        "awsSecretAccess99",
        "jsonPass88",
        "singleKey66",
        "quotedAuth55",
        "bareTok44",
        "AKIAIOSFODNN7EXAMPLE",
        "myTopSecretBearerToken123456",
        "my_custom_api_key_98765",
        "MIIEowIBAAKCAQEAsecretbodydata",
        "BEGIN RSA PRIVATE KEY",
    ):
        assert leaked not in scrubbed
    assert "[REDACTED]" in scrubbed
    assert "The token budget is 400 tokens." in scrubbed

    orphan_pem_chunk = "MIIEowIBAAKCAQEAorphanKeyLine\n-----END RSA PRIVATE KEY-----\nsafe trailing note"
    scrubbed_orphan = build_bounded_redacted_excerpt(orphan_pem_chunk, max_chars=400)
    assert "MIIEowIBAAKCAQEAorphanKeyLine" not in scrubbed_orphan
    assert "safe trailing note" in scrubbed_orphan

    # Unquoted passwords containing ',', '}', ']' and JSON-escaped credentials must be fully scrubbed,
    # and a long hyphen run must run in linear time (no catastrophic backtracking).
    import time
    from custom_agents.system1_client import redact_system1_excerpt_text

    for raw_case, must_hide in (
        ("password: p@ss}word]x next", "word]x"),
        ("DB_PASSWORD=ab,cd-tail next", "cd-tail"),
        ('{\\"password\\": \\"escapedHunter2\\"}', "escapedHunter2"),
        ('{\\"Authorization\\": \\"Bearer escapedBearer99\\"}', "escapedBearer99"),
        ("--token=dashFlagSecret99 next", "dashFlagSecret99"),
        ("authorization=Basic dXNlcjpwYXNzd29yZDEyMw== next", "dXNlcjpwYXNzd29yZDEyMw=="),
        ("authorization=Bearer shorty next", "shorty"),
        ('{"Authorization": "Bearer abc,def"}', "abc,def"),
    ):
        red = redact_system1_excerpt_text(raw_case)
        assert must_hide not in red, f"Leaked {must_hide!r} in {red!r}"
        assert "[REDACTED]" in red

    # Numbered, quoted, blank-separated, single-long-line, and cut one-line literal-\n PEM keys
    # must leak zero key pieces while preserving surrounding ordinary text.
    key_chunks = [f"MIIEvQIBADANBgkqhkiG{idx:04d}ABCD" for idx in range(40)]
    pem_variants = [
        # cat -n / grep -n numbered lines
        "header\n"
        + "1: -----BEGIN RSA PRIVATE KEY-----\n"
        + "\n".join(f"{i + 2}: {chunk}" for i, chunk in enumerate(key_chunks))
        + f"\n{len(key_chunks) + 2}: -----END RSA PRIVATE KEY-----\nfooter blocker",
        # '> ' quoted lines
        "header\n> -----BEGIN PRIVATE KEY-----\n"
        + "\n".join(f"> {chunk}" for chunk in key_chunks)
        + "\n> -----END PRIVATE KEY-----\nfooter blocker",
        # blank-separated lines
        "header\n-----BEGIN PRIVATE KEY-----\n\n"
        + "\n\n".join(key_chunks)
        + "\n\n-----END PRIVATE KEY-----\nfooter blocker",
        # single very long body line (>1,000 chars)
        "header\n-----BEGIN PRIVATE KEY-----\n"
        + "".join(key_chunks)
        + "\n-----END PRIVATE KEY-----\nfooter blocker",
        # cut one-line literal-\n key without END marker
        "header\n-----BEGIN PRIVATE KEY-----\\n"
        + "\\n".join(key_chunks)
        + "\nfooter blocker",
        # grep -rn file:line: prefix
        "header\n"
        + "certs/id_rsa:1:-----BEGIN RSA PRIVATE KEY-----\n"
        + "\n".join(f"certs/id_rsa:{i + 2}:{chunk}0123456789ABCDEF" for i, chunk in enumerate(key_chunks))
        + f"\ncerts/id_rsa:{len(key_chunks) + 2}:-----END RSA PRIVATE KEY-----\nfooter blocker",
        # bare number prefix
        "header\n"
        + "1 -----BEGIN PRIVATE KEY-----\n"
        + "\n".join(f"{i + 2} {chunk}0123456789ABCDEF" for i, chunk in enumerate(key_chunks))
        + f"\n{len(key_chunks) + 2} -----END PRIVATE KEY-----\nfooter blocker",
        # '# ' comment prefix
        "header\n# -----BEGIN PRIVATE KEY-----\n"
        + "\n".join(f"# {chunk}0123456789ABCDEF" for chunk in key_chunks)
        + "\n# -----END PRIVATE KEY-----\nfooter blocker",
        # PGP PRIVATE KEY BLOCK
        "header\n-----BEGIN PGP PRIVATE KEY BLOCK-----\n"
        + "\n".join(f"{chunk}0123456789ABCDEF" for chunk in key_chunks)
        + "\n-----END PGP PRIVATE KEY BLOCK-----\nfooter blocker",
    ]
    for variant in pem_variants:
        scrubbed_var = redact_system1_excerpt_text(variant)
        for chunk in (key_chunks[0], key_chunks[15], key_chunks[-1]):
            assert chunk not in scrubbed_var, f"Leaked PEM chunk {chunk}"
        assert "footer blocker" in scrubbed_var

    t0 = time.monotonic()
    hyphen_out = redact_system1_excerpt_text("-" * 12_000)
    elapsed = time.monotonic() - t0
    assert len(hyphen_out) == 12_000
    assert elapsed < 0.5, f"Expected linear time on 12k hyphens, took {elapsed:.3f}s"

    t1 = time.monotonic()
    escaped_nl_out = redact_system1_excerpt_text("-----BEGIN PRIVATE KEY-----" + ("\\n" * 20_000))
    elapsed_nl = time.monotonic() - t1
    assert "BEGIN PRIVATE KEY" not in escaped_nl_out
    assert elapsed_nl < 0.5, f"Expected linear time on 20k literal \\n, took {elapsed_nl:.3f}s"

    # 2. Reserved GitHub first path segments emit zero repo: tags while real repos/PRs extract cleanly.
    reserved_urls = [
        "https://github.com/settings/tokens",
        "https://github.com/features/actions",
        "https://github.com/search/advanced",
        "https://github.com/orgs/acme",
        "https://github.com/topics/python",
        "https://github.com/explore/repositories",
        "https://github.com/marketplace/actions",
        "https://github.com/sponsors/octocat",
        "https://github.com/notifications/subscriptions",
        "https://github.com/pulls/assigned",
        "https://github.com/issues/mentioned",
        "https://github.com/login/oauth",
        "https://github.com/signup/free",
        "https://github.com/about/careers",
        "https://github.com/pricing/team",
        "https://github.com/enterprise/cloud",
        "https://github.com/apps/universal-agents",
    ]
    reserved_msgs = [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": f"tu_{idx}",
                        "name": "web_fetch",
                        "input": {"url": url},
                    }
                }
                for idx, url in enumerate(reserved_urls)
            ],
        }
    ]
    reserved_tags = extract_structural_turn_tags(strands_messages=reserved_msgs)
    assert not any(tag.startswith("repo:") for tag in reserved_tags), f"Unexpected repo tags: {reserved_tags}"

    real_msgs = [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "tu_real",
                        "name": "web_fetch",
                        "input": {"url": "https://github.com/enzimo/universal-agents/pull/414"},
                    }
                }
            ],
        }
    ]
    real_tags = extract_structural_turn_tags(strands_messages=real_msgs)
    assert "repo:enzimo/universal-agents" in real_tags
    assert "pr:414" in real_tags

    # 3. search_past_threads documents structural tag prefixes.
    doc = str(search_past_threads.__doc__ or "")
    for prefix in ("repo:", "pr:", "issue:", "obj:", "sched:", "kb:"):
        assert prefix in doc
