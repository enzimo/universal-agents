import asyncio
import itertools
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.task_work_support import bind_task
from custom_agents.structured_llm_messages import (
    DelegateTaskAction,
    ModelAgentTurnDecision,
    ModelDelegateTaskAction,
    ModelTaskRequestPayload,
    NoOpAction,
    SecureCredentialCollectionAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.provider_error_runtime import (
    PROVIDER_TIMEOUT_USER_MESSAGE,
    ProviderTimeoutError,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
)
from custom_messages.contracts.routing_v1 import (
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskQuery,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    TaskQueryDecision,
    TaskQueryReason,
    RecoverablePauseTrigger,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_task_manager(tmp_path, *, owner_id: str = "agent_id_manager") -> TaskManager:
    manager = TaskManager(
        db_path=str(tmp_path / f"{owner_id}.db"),
        logger=logging.getLogger(f"TaskManager.{owner_id}"),
    )
    manager.set_owner_identity(
        owner_id,
        agent_name="manager",
        team_id="test_team",
        named_agent_type="TeamArchitect",
    )
    return manager


def _add_active_parent_task(
    manager: TaskManager,
    *,
    task_id: str = "task_parent",
    requester_type: RequesterType = RequesterType.USER_REQUESTER,
) -> Task:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Do the parent work.",
    )
    header = MessageHeader(
        from_agent_id="user_agent", response_routing_key="user_reply"
    )
    meta = MessageMeta(
        from_agent_name="user",
        requester_type=requester_type,
        is_response_requested=True,
        msg_correlation_id="corr_parent",
        conversation_id="conv_parent",
    )
    assert manager.add_task(task, header, meta, owner_person_id=None)
    assert manager.get_next_task_to_process() == task_id
    assert manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, _now())
    # The outbox runs inside the task's handling (runtime_context.task_work).
    bind_task(task_id)
    return task


def _make_agent(tmp_path, *, task_manager: TaskManager | None = None, **kwargs):
    from custom_agents.strands_agent import UniversalAgent

    task_manager = task_manager or _make_task_manager(tmp_path)
    kwargs.setdefault("id", task_manager.identity.owner_agent_id)
    with (
        patch("custom_agents.strands_agent.Agent"),
        patch(
            "custom_agents.strands_agent.UniversalAgent._configure_model",
            return_value=MagicMock(),
        ),
    ):
        agent = UniversalAgent(
            role="Manager",
            tools=[],
            team_id="test_team",
            named_agent_type="TeamArchitect",
            is_team_lead=True,
            task_manager=task_manager,
            **kwargs,
        )
    agent.named_agent_type_queue_map["WebResearchAgent"] = "test_team_WebResearchAgent"
    sequences = itertools.count(1)
    # Publishing returns the stream sequence of the stored message.
    agent.team_comms = SimpleNamespace(
        send_message=AsyncMock(side_effect=lambda **_kwargs: next(sequences)),
    )
    return agent


def test_raw_messages_cannot_carry_tool_setup_requests() -> None:
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import StructuredLLMResponse

    # Setup requests and results are runtime-owned: only set_up_tools (trusted
    # code) sends a request, and only the gateway sends results.
    with pytest.raises(ValidationError):
        StructuredLLMResponse.model_validate(
            {"selected_message_type": "ToolSetupRequestV1", "tool_setup_request": {}}
        )


def test_secure_credential_collection_blocks_later_same_turn_response(tmp_path, caplog) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    task_info = manager.get_task_info(parent.task_id)
    assert task_info is not None
    agent = _make_agent(tmp_path, task_manager=manager)
    credential_request = SecureCredentialCollectionRequest(
        parent_task_id=parent.task_id,
        service_name="Example",
        credential_key="test_credential",
        purpose="Edit test credential.",
    )
    decision = StructuredAgentTurnDecision(
        actions=[
            SecureCredentialCollectionAction(
                secure_credential_collection_request=credential_request
            ),
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="I can create an edit form for you.",
                )
            ),
        ]
    )

    result = asyncio.run(
        agent._execute_turn_decision_outbox(
            decision=decision,
            incoming_content=parent,
            incoming_header=task_info.header,
            incoming_meta=task_info.meta,
        )
    )

    assert isinstance(result, SecureCredentialCollectionRequest)
    assert result.credential_key == "test_credential"
    agent.team_comms.send_message.assert_awaited_once()
    sent_message = agent.team_comms.send_message.await_args.kwargs["message"]
    assert isinstance(sent_message.msg_content, SecureCredentialCollectionRequest)
    assert sent_message.msg_header.to_routing_path == "user_reply"
    assert "requester_bound_request_route_repaired" not in caplog.text
    parent_info = manager.get_task_info(parent.task_id)
    assert parent_info is not None
    assert parent_info.state == ProgressState.WAITING
    records = sorted(
        manager.execution_state.turn_action_outbox.values(),
        key=lambda item: item.action_index,
    )
    assert [record.action_type for record in records] == [
        "secure_credential_collection_request",
        "task_response",
    ]
    assert records[0].status == "completed"
    assert records[1].status == "blocked"
    assert "Secure credential collection request dispatched" in (
        records[1].last_error or ""
    )
    batch = manager.get_turn_action_batch(records[0].batch_id)
    assert batch is not None
    assert batch.status == "waiting_external_result"


@pytest.mark.asyncio
async def test_provider_timeout_returns_one_clean_terminal_error(tmp_path, caplog) -> None:
    manager = _make_task_manager(tmp_path)
    task = Task(
        task_id="task_provider_timeout",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Finish the request.",
    )
    header = MessageHeader(
        from_agent_id="user_agent", response_routing_key="user_reply"
    )
    meta = MessageMeta(
        from_agent_name="user",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        msg_correlation_id="corr_provider_timeout",
        conversation_id="conv_provider_timeout",
    )
    assert manager.add_task(task, header, meta, owner_person_id=None)
    agent = _make_agent(tmp_path, task_manager=manager)
    object.__setattr__(
        agent,
        "process_llm_interaction",
        AsyncMock(side_effect=ProviderTimeoutError()),
    )

    started = await agent._check_and_process_next_task()

    assert started is True
    sent = agent.team_comms.send_message.await_args.kwargs["message"]
    assert isinstance(sent.msg_content, Task)
    assert sent.msg_content.task_state[-1][0] == ProgressState.FAILED
    assert sent.msg_content.errors == [PROVIDER_TIMEOUT_USER_MESSAGE]
    assert agent.is_executing is False
    assert manager.get_task_info(task.task_id) is None
    assert manager.can_start_new_task()
    timeout_logs = [record for record in caplog.records if "model_provider_timeout" in record.message]
    assert len(timeout_logs) == 1
    assert timeout_logs[0].levelno == logging.WARNING
    assert not any(record.exc_info for record in caplog.records)


def test_task_manager_marks_live_stale_dispatching_action_due_for_retry(
    tmp_path,
) -> None:
    manager = _make_task_manager(tmp_path)
    _add_active_parent_task(manager)
    batch = manager.create_turn_action_batch(
        "task_parent",
        [
            {
                "action_type": "send_message",
                "action": {
                    "action_type": "send_message",
                    "message": {
                        "selected_message_type": "NoOpMessage",
                        "no_op_message": {"info_message": "noop"},
                    },
                },
                "recoverability": "automatic_retry",
            }
        ],
    )
    assert batch is not None
    action_id = f"{batch.batch_id}_action_0"
    record = manager.mark_turn_action_record(
        action_id, status="dispatching", phase="publish"
    )
    assert record is not None
    record.updated_at = (
        datetime.now(timezone.utc) - timedelta(seconds=120)
    ).isoformat()

    marked = manager.mark_stale_dispatching_turn_actions(stale_after_seconds=30.0)

    assert [item.action_id for item in marked] == [action_id]
    restored_record = manager.get_turn_action_record(action_id)
    assert restored_record is not None
    assert restored_record.status == "retry_scheduled"
    assert restored_record.next_retry_at


def test_delegation_outbox_publishes_to_the_type_queue_and_records_it_as_waiting(
    tmp_path,
) -> None:
    """A task for a worker type is published without probing or starting a
    worker: it waits in the type's shared queue until a free worker takes it,
    and its record keeps the stream sequence so a stop can withdraw it."""
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.team_comms.send_message = AsyncMock(return_value=42)
    agent._probe_live_named_agent_type = AsyncMock()

    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Research flights.",
                ),
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            )
        ]
    )

    result = asyncio.run(
        agent._execute_turn_decision_outbox(
            decision=decision,
            incoming_content=parent,
            incoming_header=manager.get_task_info(parent.task_id).header,
            incoming_meta=manager.get_task_info(parent.task_id).meta,
        )
    )

    assert isinstance(result, Task)
    assert result.parent_task_id == parent.task_id
    agent.team_comms.send_message.assert_awaited_once()
    agent._probe_live_named_agent_type.assert_not_awaited()
    from custom_agents.delegated_work_runtime import delegated_tasks

    record = delegated_tasks(agent).get(str(agent.team_id), result.task_id)
    assert (record.status, record.publish_sequence, record.named_agent_type) == (
        "queued",
        42,
        "WebResearchAgent",
    )
    parent_info = manager.get_task_info(parent.task_id)
    assert parent_info is not None
    assert parent_info.state == ProgressState.WAITING
    records = list(manager.execution_state.turn_action_outbox.values())
    assert len(records) == 1
    assert records[0].status == "completed"
    assert records[0].phase == "complete"


def _subtasks(manager, parent):
    return [info.task.task_id for info in manager.task_state.task_to_subtask_list.get(parent.task_id, [])]


def _delegate(agent, manager, parent, *, named_type, agent_name=None):
    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Research flights.",
                ),
                target_named_agent_type=named_type,
                target_agent_name=agent_name,
                requester_type=RequesterType.AGENT_REQUESTER,
            )
        ]
    )
    return asyncio.run(
        agent._execute_turn_decision_outbox(
            decision=decision,
            incoming_content=parent,
            incoming_header=manager.get_task_info(parent.task_id).header,
            incoming_meta=manager.get_task_info(parent.task_id).meta,
        )
    )


@pytest.mark.parametrize(
    ("decision_text", "expected_action"),
    [
        ("2", "partial_after_user_guided_subtask_timeout"),
    ],
)
def test_user_guided_timeout_resolution_terminalizes_affected_child(
    tmp_path,
    decision_text,
    expected_action,
) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    child = Task(
        task_id="task_timed_out_child",
        parent_task_id=parent.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Worker request that timed out.",
    )
    child_info = manager.add_subtask(
        parent.task_id,
        child,
        MessageHeader(to_routing_path="missing_worker"),
        MessageMeta(
            to_agent_name="missing_worker",
            to_named_agent_type="WebResearchAgent",
        ),
    )
    assert child_info is not None
    manager.update_main_task_state(
        parent.task_id,
        ProgressState.PAUSED,
        _now(),
    )
    query = TaskQuery(
        query_type=MessageMetaType.REQUEST,
        parent_task_id=parent.task_id,
        message="Choose how to recover.",
        query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
        recoverable_pause_trigger=(RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT),
        allowed_decisions=[
            TaskQueryDecision.RESUME,
            TaskQueryDecision.PARTIAL,
            TaskQueryDecision.CANCEL,
        ],
    )
    manager.add_task_query(parent.task_id, query)
    manager.create_recoverable_pause(
        parent.task_id,
        trigger=RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT,
        friendly_reason="The worker timed out.",
        task_query_id=query.task_query_id,
        affected_subtask_id=child.task_id,
    )
    agent = _make_agent(tmp_path, task_manager=manager)
    object.__setattr__(
        agent,
        "process_llm_interaction",
        AsyncMock(return_value=None),
    )
    response = TaskQuery(
        task_query_id=query.task_query_id,
        query_type=MessageMetaType.RESPONSE,
        parent_task_id=parent.task_id,
        message=decision_text,
    )

    asyncio.run(
        agent._handle_task_query_message(
            task_query_msg=response,
            incoming_msg_header=MessageHeader(from_agent_id="gateway"),
            incoming_msg_meta=MessageMeta(),
        )
    )

    assert manager.get_task_info(child.task_id).state == ProgressState.FAILED
    assert manager.get_task_info(parent.task_id).state == ProgressState.IN_PROGRESS
    assert manager.get_pending_recoverable_pause(parent.task_id) is None
    actions = [
        entry.details.get("action")
        for entry in manager.get_task_history_entries(parent.task_id, limit=None)
    ]
    assert expected_action in actions


def test_delegation_outbox_defers_same_turn_terminal_response_until_child_returns(
    tmp_path,
) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    task_info = manager.get_task_info(parent.task_id)
    assert task_info is not None
    agent = _make_agent(tmp_path, task_manager=manager)

    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Find good duck recipes.",
                ),
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            ),
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Find weeknight-friendly duck recipes.",
                ),
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            ),
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="I delegated the recipe search; results are coming right up.",
                )
            ),
        ]
    )

    result = asyncio.run(
        agent._execute_turn_decision_outbox(
            decision=decision,
            incoming_content=parent,
            incoming_header=task_info.header,
            incoming_meta=task_info.meta,
        )
    )

    assert isinstance(result, Task)
    assert result.task_id == parent.task_id
    assert result.task_type == MessageMetaType.REQUEST
    assert agent.team_comms.send_message.await_count == 2
    sent_messages = [
        call.kwargs["message"] for call in agent.team_comms.send_message.await_args_list
    ]
    assert all(isinstance(message.msg_content, Task) for message in sent_messages)
    assert [message.msg_content.parent_task_id for message in sent_messages] == [
        parent.task_id,
        parent.task_id,
    ]
    parent_info = manager.get_task_info(parent.task_id)
    assert parent_info is not None
    assert parent_info.state == ProgressState.WAITING
    assert manager.current_task_id is None
    assert manager.has_pending_subtasks(parent.task_id)
    records = sorted(
        manager.execution_state.turn_action_outbox.values(),
        key=lambda item: item.action_index,
    )
    assert [record.action_type for record in records] == [
        "delegate_task",
        "delegate_task",
        "task_response",
    ]
    # The deferred answer sent nothing, so it is recorded as held back, never
    # as completed (a lease-loss wind-down once read it as sent).
    assert [(record.status, record.phase) for record in records] == [
        ("completed", "complete"),
        ("completed", "complete"),
        ("held_back", "complete"),
    ]
    history_events = [
        entry
        for entry in parent_info.task.execution_history
        if entry.details.get("event") == "terminal_task_response_deferred"
    ]
    assert len(history_events) == 1
    assert history_events[0].details["pending_subtask_ids"] == [
        message.msg_content.task_id for message in sent_messages
    ]


def test_credential_collection_that_continues_the_task_resumes_through_the_model(tmp_path) -> None:
    # A form that is one step of a larger request (collect, then link, then use)
    # resumes the task instead of ending it with the canned answer.
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    assert manager.update_main_task_state(parent.task_id, ProgressState.WAITING, _now())
    agent = _make_agent(tmp_path, task_manager=manager)
    captured: dict[str, object] = {}

    async def fake_process_llm_interaction(**kwargs):
        captured["directive"] = manager.read_runtime_resume_directive(parent.task_id) or ""
        return Task(task_id=parent.task_id, task_type=MessageMetaType.RESPONSE, answer="Linked and posted.")

    result = SecureCredentialCollectionResult(
        credential_request_id="cred_req_continue",
        status="credential_stored",
        credential_key="team_x_oauth",
        service_name="X",
        parent_task_id=parent.task_id,
        metadata={"flow": "credential_collection"},
        continue_task=True,
    )

    with patch.object(
        type(agent), "process_llm_interaction", AsyncMock(side_effect=fake_process_llm_interaction)
    ) as llm_mock:
        asyncio.run(
            agent._handle_secure_credential_collection_result(
                result,
                incoming_msg_header=MessageHeader(from_agent_id="gateway"),
                incoming_msg_meta=MessageMeta(msg_correlation_id="corr_parent", conversation_id="conv_parent"),
            )
        )

    llm_mock.assert_awaited_once()
    assert "set_up_tools for the tool" in str(captured["directive"])
    assert "team_x_oauth" not in str(captured["directive"])
    assert manager.get_task_info(parent.task_id) is None


def test_worker_direct_delegation_to_specialist_is_rejected(tmp_path) -> None:
    manager = _make_task_manager(tmp_path)
    manager.set_owner_identity(
        "agent_id_worker",
        agent_name="worker",
        team_id="test_team",
        named_agent_type="InternalImprovementAgent",
    )
    parent = _add_active_parent_task(
        manager, requester_type=RequesterType.TIMER_REQUESTER
    )
    task_info = manager.get_task_info(parent.task_id)
    assert task_info is not None
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.id = "agent_id_worker"
    agent.name = "worker"
    agent.named_agent_type = "InternalImprovementAgent"
    agent.is_team_lead = False

    model_decision = ModelAgentTurnDecision(
        actions=[
            ModelDelegateTaskAction(
                task=ModelTaskRequestPayload(
                    problem_statement="Research this directly."
                ),
                target_named_agent_type="WebResearchAgent",
            )
        ]
    )
    runtime_decision = agent._turn_decision_from_structured_output(model_decision)
    assert runtime_decision is not None

    with pytest.raises(RuntimeError, match="manager_escalation task to TeamArchitect"):
        asyncio.run(
            agent._execute_turn_decision_outbox(
                decision=runtime_decision,
                incoming_content=parent,
                incoming_header=task_info.header,
                incoming_meta=task_info.meta,
            )
        )


def test_publish_timeout_schedules_automatic_retry_without_model_reentry(
    tmp_path,
) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.team_comms.send_message = AsyncMock(
        side_effect=TimeoutError("broker publish timed out")
    )

    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Research flights.",
                ),
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            )
        ]
    )

    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            agent._execute_turn_decision_outbox(
                decision=decision,
                incoming_content=parent,
                incoming_header=manager.get_task_info(parent.task_id).header,
                incoming_meta=manager.get_task_info(parent.task_id).meta,
            )
        )

    record = next(iter(manager.execution_state.turn_action_outbox.values()))
    assert record.status == "retry_scheduled"
    assert record.phase == "publish"
    assert record.attempt_count == 1
    assert record.next_retry_at
    assert manager.get_task_info(parent.task_id).state == ProgressState.RETRYING
    agent._strands_agent.assert_not_called()


def test_partial_failure_blocks_later_actions_and_builds_inline_recovery_brief(
    tmp_path,
) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    agent = _make_agent(
        tmp_path,
        task_manager=manager,
        turn_action_outbox={
            "max_auto_attempts": 0,
            "max_inline_recovery_attempts_per_batch": 2,
        },
    )
    agent.team_comms.send_message = AsyncMock(
        side_effect=RuntimeError("route disappeared")
    )

    decision = StructuredAgentTurnDecision(
        actions=[
            NoOpAction(reason="First action already done."),
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Research flights.",
                ),
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            ),
            NoOpAction(reason="Later action must wait."),
        ]
    )

    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            agent._execute_turn_decision_outbox(
                decision=decision,
                incoming_content=parent,
                incoming_header=manager.get_task_info(parent.task_id).header,
                incoming_meta=manager.get_task_info(parent.task_id).meta,
            )
        )

    records = sorted(
        manager.execution_state.turn_action_outbox.values(),
        key=lambda item: item.action_index,
    )
    assert [record.status for record in records] == [
        "completed",
        "failed_recoverable",
        "blocked",
    ]
    assert records[1].recoverability == "model_recovery"
    assert manager.get_task_info(parent.task_id).state == ProgressState.PARTIAL
    brief = manager.build_turn_action_recovery_brief(records[1].batch_id)
    assert "Runtime Action Recovery Brief" in brief
    assert "Completed actions:" in brief
    assert "Blocked actions not attempted:" in brief
    assert records[0].action_id in brief
    assert records[2].action_id in brief


# -- what a turn read is released when its decision is recorded (review 2026-10-18) --

ACCESS_NOTE = (
    "Your access request was decided while this task was paused. Continue the task using this decision; "
    "call the tool you needed again only if it was granted: {\"status\": \"granted\"}"
)


def _delegation(problem: str) -> DelegateTaskAction:
    return DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement=problem),
        target_named_agent_type="WebResearchAgent",
        requester_type=RequesterType.AGENT_REQUESTER,
    )


def _turn_on_the_real_outbox(agent, manager, model_call):
    """The real turn owner: it reads notes from ``manager`` and records its decision in the agent's outbox."""
    import dataclasses
    from collections import deque

    from tests.test_runtime_owner_boundaries import build_turn_owner

    executor, _ = build_turn_owner(
        invoke=model_call,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": manager.read_runtime_resume_directive,
            "read_partial_tool_call_limit": manager.read_partial_tool_call_limit,
            "release_turn_start_notes": manager.release_turn_start_notes,
            "get_task_info": manager.get_task_info,
            "count_recoverable_pauses": manager.count_recoverable_pauses,
        },
    )
    executor.effects = dataclasses.replace(
        executor.effects, execute_turn_decision_outbox=agent._execute_turn_decision_outbox
    )
    return executor


def _saved_note(tmp_path, task_id: str) -> str:
    reloaded = _make_task_manager(tmp_path)
    reloaded.restore_runtime_state()
    return reloaded.read_runtime_resume_directive(task_id) or ""


def test_a_durable_wait_pause_releases_consumed_note_and_keeps_new_wait_note_until_resumed_decision(tmp_path) -> None:
    """A durable wait ends this turn cleanly: it records its turn work and releases
    the consumed start note before WAITING is saved (so a fast resolution cannot
    race and the next fresh turn won't re-read stale notes), and the new wait's
    resume note stays saved until the fresh resumed turn records its decision."""
    import dataclasses
    from custom_agents.durable_wait_runtime import DurableWaitPaused, pause_for_durable_wait
    from custom_tools.runtime_context import request_durable_wait

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    setup_note = "The tool setup this task paused for ended while the task was paused. Continue the task."
    manager.append_runtime_resume_directive(parent.task_id, setup_note)
    agent = _make_agent(tmp_path, task_manager=manager)

    async def model_call_pause(_prompt, **_kwargs):
        request_durable_wait(
            kind="access_request",
            wait_id="areq_pause",
            reason={"kind": "access_request", "access_request_id": "areq_pause"},
            tool_name="request_access",
        )
        return SimpleNamespace(stop_reason="end_turn", structured_output=None)

    executor = _turn_on_the_real_outbox(agent, manager, model_call_pause)
    executor.effects = dataclasses.replace(
        executor.effects,
        pause_for_durable_wait=lambda **kwargs: pause_for_durable_wait(agent, **kwargs),
    )
    info = manager.get_task_info(parent.task_id)
    paused = asyncio.run(executor.process_llm_interaction(parent, info.header, info.meta))
    assert isinstance(paused, DurableWaitPaused)
    assert setup_note not in _saved_note(tmp_path, parent.task_id)  # consumed start note released before WAITING

    # When the wait resolves, a new resume note is saved and stays until the resumed turn records its decision.
    manager.append_runtime_resume_directive(parent.task_id, ACCESS_NOTE)
    assert ACCESS_NOTE in _saved_note(tmp_path, parent.task_id)

    async def model_call_finish(_prompt, **_kwargs):
        return SimpleNamespace(
            stop_reason="end_turn",
            structured_output=StructuredAgentTurnDecision(
                actions=[
                    TaskResponseAction(
                        task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="Set up and done.")
                    )
                ]
            ),
        )

    executor_resumed = _turn_on_the_real_outbox(agent, manager, model_call_finish)
    asyncio.run(executor_resumed.process_llm_interaction(parent, info.header, info.meta))
    assert ACCESS_NOTE not in _saved_note(tmp_path, parent.task_id)


def test_a_recorded_batch_and_its_released_note_are_saved_together(tmp_path) -> None:
    """A crash never keeps a note for a recorded decision, nor drops one for an unrecorded decision."""
    from custom_agents.task_runtime_state import TurnStartNotes

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    manager.append_runtime_resume_directive(parent.task_id, ACCESS_NOTE)
    read = TurnStartNotes(parent.task_id, resume_directive=ACCESS_NOTE)

    assert manager.create_turn_action_batch("task_unknown", [], release_notes=read) is None
    assert ACCESS_NOTE in _saved_note(tmp_path, parent.task_id)  # no decision recorded, note kept

    batch = manager.create_turn_action_batch(parent.task_id, [], release_notes=read)
    reloaded = _make_task_manager(tmp_path)
    reloaded.restore_runtime_state()
    assert reloaded.get_turn_action_batch(batch.batch_id) is not None
    assert reloaded.read_runtime_resume_directive(parent.task_id) is None
