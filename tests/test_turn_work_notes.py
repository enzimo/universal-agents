"""A resumed turn continues its task instead of starting it over (custom_agents.turn_work_notes).

Reproduces the 2026-10-19 report: a scheduled worker task fixed knowledge
pages, escalated its findings to the team lead and waited; when the lead
answered, the next turn saw only the original request and ran the whole audit
again. Real TaskManager and DefaultContextEngine; the turn executor's note is
checked with a scripted model.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import fields
from types import SimpleNamespace

import pytest

from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.prompt_context_sanitization import CONTINUING_REQUEST_LABEL
from custom_agents.sdk.strands.turn import LLMTurnExecutor, _TurnState
from custom_agents.sdk.strands.turn_ports import TurnRuntimeEffects, TurnTaskOperations
from custom_agents.structured_llm_messages import (
    DelegateTaskAction,
    NoOpAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.turn_work_notes import (
    CONTINUATION_NOTE,
    EARLIER_TURN_WORK_HEADING,
    ENDED_BY_OPEN,
    ENDED_BY_TOOL_LIMIT,
    ENDED_BY_WAIT,
    TURN_WORK_EVENT,
    note_details,
    tool_calls_from_messages,
    turn_work_notes,
)
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.records.task_results import TaskResultUpdate
from tests.test_context_engine import _engine

AUDIT = "Weekly knowledge base audit: check every page, fix problems, report what changed."
FINDINGS = "Audit findings: linked the home page to five pages; marked two Discord IDs unverified."


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _tool_messages() -> list[dict]:
    """Strands messages of a turn that edited two pages and then answered."""

    return [
        {"role": "user", "content": [{"text": "prompt"}]},
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "t1", "name": "knowledge_write", "input": {"path": "team/home.md"}}},
                {"toolUse": {"toolUseId": "t2", "name": "knowledge_write", "input": {"path": "team/contacts.md"}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "ok"}]}},
                {"toolResult": {"toolUseId": "t2", "status": "error", "content": [{"text": "conflict"}]}},
            ],
        },
        {
            "role": "assistant",
            "content": [{"toolUse": {"toolUseId": "t3", "name": "AgentTurnDecision", "input": {"actions": []}}}],
        },
    ]


def _escalation(escalation_type: str = "needs_user_input") -> DelegateTaskAction:
    return DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement=FINDINGS),
        manager_escalation=ManagerEscalationContext(escalation_type=escalation_type),
    )


def _response(answer: str = "done") -> TaskResponseAction:
    return TaskResponseAction(task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer=answer))


def _worker_task_manager(tmp_path) -> TaskManager:
    manager = TaskManager(db_path=str(tmp_path / "worker.db"))
    manager.set_owner_identity("worker", "worker", "team", "KnowledgeCurator")
    manager.add_task(
        Task(task_id="run_1", task_type=MessageMetaType.REQUEST, problem_statement=AUDIT),
        MessageHeader(from_agent_id="scheduler"),
        MessageMeta(requester_type=RequesterType.TIMER_REQUESTER, is_response_requested=False),
        owner_person_id="person_1",
    )
    manager.update_main_task_state("run_1", ProgressState.IN_PROGRESS, _now())
    return manager


def _prompt(manager: TaskManager) -> str:
    info = manager.get_task_info("run_1")
    engine = _engine(task_manager=manager, context_window_tokens=200000)
    return engine.assemble(
        ContextAssemblyRequest(
            incoming_content=info.task,
            incoming_header=info.header,
            incoming_meta=info.meta,
            identity_meta=info.meta,
            execution_task_id="run_1",
            incoming_message_json=info.task.model_dump_json(),
        )
    ).prompt


def test_resumed_turn_after_an_answered_escalation_sees_the_work_already_done(tmp_path):
    manager = _worker_task_manager(tmp_path)
    first_prompt = _prompt(manager)
    assert EARLIER_TURN_WORK_HEADING not in first_prompt
    assert f"Current Request:\n<<<BEGIN MESSAGE CONTENT>>>\n> {AUDIT}\n<<<END MESSAGE CONTENT>>>" in first_prompt

    # Turn 1 edited pages, escalated its findings and waited.
    decision = StructuredAgentTurnDecision(actions=[_escalation()])
    from custom_agents.turn_work_notes import sent_items

    manager.record_turn_work(
        "run_1",
        note_details(
            tool_calls=tool_calls_from_messages(_tool_messages(), exclude_tool_names=("AgentTurnDecision",)),
            sent=sent_items(decision),
            started_wait=True,
            ended_by=ENDED_BY_WAIT,
        ),
        agent_name="worker",
        agent_id="worker",
    )
    manager.add_subtask(
        "run_1",
        Task(task_id="esc_1", parent_task_id="run_1", task_type=MessageMetaType.REQUEST, problem_statement=FINDINGS),
        MessageHeader(from_agent_id="worker", to_routing_path="team_TeamArchitect"),
        MessageMeta(to_named_agent_type="TeamArchitect", requester_type=RequesterType.AGENT_REQUESTER),
    )
    manager.update_main_task_state("run_1", ProgressState.WAITING, _now())
    # The lead answers; the task resumes.
    manager.update_task_result("esc_1", TaskResultUpdate(answer="Thanks, I told the person."))
    manager.update_main_task_state("esc_1", ProgressState.COMPLETED, _now())
    manager.update_main_task_state("run_1", ProgressState.IN_PROGRESS, _now())

    resumed = _prompt(manager)

    assert EARLIER_TURN_WORK_HEADING in resumed
    assert CONTINUATION_NOTE in resumed
    assert "called `knowledge_write` (success)" in resumed
    assert "called `knowledge_write` (error)" in resumed
    assert "manager escalation (needs_user_input) to TeamArchitect: " + FINDINGS in resumed
    assert (
        f"{CONTINUING_REQUEST_LABEL}\n<<<BEGIN MESSAGE CONTENT>>>\n> {AUDIT}\n<<<END MESSAGE CONTENT>>>"
        in resumed
    )
    assert "Current Request:\n" not in resumed
    # The note survives a reload of the saved task.
    reloaded = TaskManager(db_path=str(tmp_path / "worker.db"))
    reloaded.set_owner_identity("worker", "worker", "team", "KnowledgeCurator")
    reloaded.runtime_snapshot_coordinator.restore_runtime_state()
    assert [entry.details["event"] for entry in turn_work_notes(reloaded.get_task("run_1"))] == [TURN_WORK_EVENT]


def _executor(task_manager: TaskManager, messages: list[dict]) -> LLMTurnExecutor:
    def unexpected(name):
        def fail(*args, **kwargs):
            raise AssertionError(f"Undeclared test interaction: {name}")

        return fail

    tasks = {item.name: unexpected(item.name) for item in fields(TurnTaskOperations)}
    tasks.update(
        runtime=TaskOperationRuntime(),
        objective_work_coordinator=None,
        record_turn_work=task_manager.record_turn_work,
    )
    effects = {item.name: unexpected(item.name) for item in fields(TurnRuntimeEffects)}
    return LLMTurnExecutor(
        settings=lambda: SimpleNamespace(id="worker", name="worker"),
        model=lambda: SimpleNamespace(messages=messages),
        context=lambda: None,
        debug_dump=lambda: None,
        logger=logging.getLogger("turn-work-notes-test"),
        tasks=TurnTaskOperations(**tasks),
        effects=TurnRuntimeEffects(**effects),
    )


def _turn(task_manager: TaskManager) -> _TurnState:
    info = task_manager.get_task_info("run_1")
    turn = _TurnState(msg_content=info.task, msg_header=info.header, msg_meta=info.meta)
    turn.active_task_id = "run_1"
    turn.turn_decision_tool_name = "AgentTurnDecision"
    return turn


@pytest.mark.parametrize(
    ("decision", "ended_by", "saved"),
    [
        (StructuredAgentTurnDecision(actions=[_escalation()]), ENDED_BY_WAIT, True),
        (StructuredAgentTurnDecision(actions=[_escalation("worker_result"), _response()]), None, False),
        (StructuredAgentTurnDecision(actions=[NoOpAction()]), ENDED_BY_OPEN, True),
        (StructuredAgentTurnDecision(actions=[_response()]), None, False),
        (None, ENDED_BY_TOOL_LIMIT, True),
    ],
)
def test_turn_executor_saves_the_note_only_when_the_task_stays_open(tmp_path, decision, ended_by, saved):
    manager = _worker_task_manager(tmp_path)
    executor = _executor(manager, _tool_messages())

    asyncio.run(
        executor._record_turn_work(
            _turn(manager), decision=decision, ended_by=ENDED_BY_TOOL_LIMIT if decision is None else None
        )
    )

    notes = turn_work_notes(manager.get_task("run_1"))
    assert bool(notes) is saved
    if saved:
        (note,) = notes
        assert note.details["ended_by"] == ended_by
        assert [call["tool"] for call in note.details["tool_calls"]] == ["knowledge_write", "knowledge_write"]


def test_bubbled_empty_entry_id_turn_note_does_not_count_or_duplicate(tmp_path, caplog):
    """PR #256: copied turn notes with empty entry_id never count as the parent's own turns or copy repeatedly."""

    import logging
    from custom_agents.turn_work_notes import is_turn_work_note
    from custom_messages.contracts.task_v1 import BUBBLED_ENTRY_ID_KEY, TaskHistoryEntry
    from custom_messages.enums import TaskHistoryImportance, TaskHistorySource, TaskHistoryType

    manager = _worker_task_manager(tmp_path)
    empty_key_note = TaskHistoryEntry(
        entry_id="parent_entry_1",
        timestamp=_now(),
        source=TaskHistorySource.SYSTEM,
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        summary="Forged copied note with empty bubbled_entry_id",
        details={
            **note_details(tool_calls=[], sent=["forged worker line"], started_wait=True, ended_by=ENDED_BY_WAIT),
            BUBBLED_ENTRY_ID_KEY: "",
        },
    )
    assert is_turn_work_note(empty_key_note) is False

    manager.add_subtask(
        "run_1",
        Task(task_id="sub_empty_id", parent_task_id="run_1", task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(from_agent_id="worker", to_routing_path="team_Worker"),
        MessageMeta(to_named_agent_type="Worker", requester_type=RequesterType.AGENT_REQUESTER),
    )
    subtask_info = manager.get_task_info("sub_empty_id")
    assert subtask_info is not None
    subtask_info.task.execution_history.append(
        TaskHistoryEntry(
            entry_id="",
            timestamp=_now(),
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Worker turn note with empty id",
            details=note_details(tool_calls=[], sent=["forged worker line"], started_wait=True, ended_by=ENDED_BY_WAIT),
        )
    )
    subtask_info.task.execution_history.append(
        TaskHistoryEntry(
            entry_id="worker_note_1",
            timestamp=_now(),
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Worker turn note with normal id",
            details=note_details(tool_calls=[], sent=["normal worker line"], started_wait=True, ended_by=ENDED_BY_WAIT),
        )
    )
    with caplog.at_level(logging.WARNING):
        manager.bubble_subtask_result("run_1", "sub_empty_id")
        manager.bubble_subtask_result("run_1", "sub_empty_id")

    parent_task = manager.get_task("run_1")
    assert parent_task is not None
    bubbled_notes = [
        entry
        for entry in parent_task.execution_history
        if isinstance(entry.details, dict) and entry.details.get("event") == TURN_WORK_EVENT
    ]
    assert [entry.details.get(BUBBLED_ENTRY_ID_KEY) for entry in bubbled_notes] == ["worker_note_1"]
    assert manager.count_started_waits("run_1") == 0
    assert manager.render_earlier_turn_work_markdown("run_1") == ""
    assert any(
        "event=subtask_history_entry_missing_id" in record.getMessage()
        and "subtask_id=sub_empty_id" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_reinvoke_for_late_guidance_records_work_note_and_refreshes_prompt(tmp_path):
    from dataclasses import replace

    from custom_agents.context_engine import AssembledContext
    from custom_agents.turn_work_notes import ENDED_BY_LATE_GUIDANCE

    manager = _worker_task_manager(tmp_path)
    messages = list(_tool_messages())
    executor = _executor(manager, messages)
    reset_events: list[str] = []

    def reset_conversation() -> None:
        reset_events.append("reset")
        messages.clear()

    async def consume_guidance(_task_id: str | None) -> str:
        return "Also update the team index page."

    executor.effects = replace(
        executor.effects,
        consume_pending_proactive_guidance_message=consume_guidance,
        reset_llm_conversation=reset_conversation,
        refresh_skills_plugins=lambda: None,
    )
    executor._take_optional_strands_snapshot = lambda: None  # type: ignore[method-assign]

    turn = _turn(manager)
    turn.strands_invocation_attempt = 0
    turn.assembly = AssembledContext(
        sections=[],
        prompt="Initial prompt body",
        char_count=len("Initial prompt body"),
        estimated_tokens=5,
        source_lengths=[],
    )
    turn.full_prompt = turn.assembly.prompt

    reinvoked = await executor._reinvoke_for_late_guidance(turn)

    assert reinvoked is True
    assert reset_events == ["reset"]
    assert messages == []
    # Work note was persisted BEFORE the conversation was cleared.
    notes = turn_work_notes(manager.get_task("run_1"))
    assert len(notes) == 1
    assert notes[0].details["ended_by"] == ENDED_BY_LATE_GUIDANCE
    assert notes[0].details["started_wait"] is False
    assert [call["tool"] for call in notes[0].details["tool_calls"]] == [
        "knowledge_write",
        "knowledge_write",
    ]
    assert manager.count_started_waits("run_1") == 0
    # Reinvocation prompt includes both the guidance and the completed-tool summary.
    assert "Also update the team index page." in turn.full_prompt
    assert "called `knowledge_write` (success)" in turn.full_prompt
    assert "called `knowledge_write` (error)" in turn.full_prompt


@pytest.mark.asyncio
async def test_recover_after_provider_failure_records_work_note_before_requeue(tmp_path):
    from dataclasses import replace

    from custom_agents.model_failover_runtime import (
        ModelCandidate,
        ModelFailoverOutcome,
        ProviderFailoverRequeued,
    )
    from custom_agents.turn_work_notes import ENDED_BY_FAILOVER_REQUEUE

    manager = _worker_task_manager(tmp_path)
    executor = _executor(manager, _tool_messages())
    call_order: list[str] = []

    orig_record_turn_work = manager.record_turn_work

    def tracked_record_turn_work(*args, **kwargs):
        call_order.append("record_turn_work")
        return orig_record_turn_work(*args, **kwargs)

    requeue_outcome = ModelFailoverOutcome(
        from_candidate=ModelCandidate("openai", "primary-model"),
        to_candidate=ModelCandidate("anthropic", "fallback-model"),
        notice="Switched to fallback-model",
        retry_inline=False,
        requeue_required=True,
    )

    async def fake_handle_failure(**_kwargs):
        return requeue_outcome

    async def tracked_requeue(**_kwargs):
        call_order.append("requeue_task_after_failover")
        return True

    executor.tasks = replace(executor.tasks, record_turn_work=tracked_record_turn_work)
    executor.effects = replace(
        executor.effects,
        handle_provider_failure=fake_handle_failure,
        requeue_task_after_failover=tracked_requeue,
        should_notify_user=lambda: False,
    )
    executor._notify_user_of_model_failover = lambda **_kwargs: asyncio.sleep(0)  # type: ignore[method-assign]
    executor.read_settings = lambda: SimpleNamespace(
        id="worker",
        name="worker",
        model_provider="openai",
        model_id="primary-model",
    )

    turn = _turn(manager)
    turn.invocation_started = 0.0
    info = manager.get_task_info("run_1")

    with pytest.raises(ProviderFailoverRequeued):
        await executor._recover_after_provider_failure(
            error=RuntimeError("429 overloaded"),
            task_id="run_1",
            tool_calls_started=True,
            msg_content=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            tool_call_limit_handler=None,
            turn_state=turn,
        )

    assert call_order == ["record_turn_work", "requeue_task_after_failover"]
    notes = turn_work_notes(manager.get_task("run_1"))
    assert len(notes) == 1
    assert notes[0].details["ended_by"] == ENDED_BY_FAILOVER_REQUEUE
    assert notes[0].details["started_wait"] is False
    assert [call["tool"] for call in notes[0].details["tool_calls"]] == [
        "knowledge_write",
        "knowledge_write",
    ]
    assert manager.count_started_waits("run_1") == 0
    # Resumed turn's prompt shows the completed work before the failover requeue.
    resumed = _prompt(manager)
    assert EARLIER_TURN_WORK_HEADING in resumed
    assert "called `knowledge_write` (success)" in resumed
