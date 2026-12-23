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

from access_control.person_settings import PersonSettings
from custom_agents import person_model_runtime
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState, AgentTurnExecutionState
from custom_agents.context_engine.context_profile import InteractionClass
from custom_agents.conversation_store import ConversationStore
from custom_agents.model_keys import ModelKeys
from custom_agents.structural_turn_tagging import (
    decide_tagging_policy,
    extract_structural_turn_tags,
    persist_structural_tags_for_turn,
)
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
)
from custom_agents.system1_post_turn_tagger import (
    PostTurnTaggingJob,
    System1PostTurnTagger,
    persist_inline_lead_turn_tags,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.endpoints import EndpointKind
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from runtime_hosting.turn_context import turn_scoped
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.person_departure_repository import PersonDepartureRepository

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
    """Verify deterministic extraction across all 8 prefixes, call_tool unwrapping, secret rejection, max-10 bound, and scoping."""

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
    strands_messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "tu_1",
                        "name": "call_tool",
                        "input": {
                            "name": "github_get_pull_request",
                            "inputs": {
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
                            "topic_path": "runbooks/deploy/nats",
                        },
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_3",
                        "name": "knowledge_read",
                        "input": {
                            "topic_path": "ghp_0123456789abcdef0123456789abcdef0123",
                        },
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_4",
                        "name": "delegate_to_agent",
                        "input": {"agent_type": "CodingAgent"},
                    }
                },
            ],
        }
    ]
    extracted = extract_structural_turn_tags(
        task_info=task_info,
        strands_messages=strands_messages,
        max_tags=10,
    )
    assert len(extracted) <= 10
    assert "obj:obj_q4_launch" in extracted
    assert "sched:sched_nightly" in extracted
    assert "repo:acme/universal-agents" in extracted
    assert "pr:413" in extracted
    assert "issue:88" in extracted
    assert "kb:runbooks/deploy/nats" in extracted
    assert "worker:codingagent" in extracted
    assert "tool:github" in extracted
    assert "tool:knowledge" in extracted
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

    # Both worker models hide turn_tags from JSON schema via SkipJsonSchema.
    assert "turn_tags" not in ModelWorkerTurnDecision.model_json_schema()["properties"]
    assert "turn_tags" not in CompatibleWorkerTurnDecision.model_json_schema()["properties"]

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
