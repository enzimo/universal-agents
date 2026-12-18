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

from custom_agents import task_message_runtime, turn_action_outbox_runtime
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.provider_error_runtime import (
    PROVIDER_TIMEOUT_USER_MESSAGE,
    ProviderTimeoutError,
)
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
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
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
    RecoverablePauseTrigger,
    RequesterType,
    TaskQueryDecision,
    TaskQueryReason,
)
from custom_tools.tool_stop import ToolStop
from tests.task_work_support import bind_task, strands_parts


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
    # Without an instance root the agent would keep its stores in the current folder.
    kwargs.setdefault("instance_root", str(tmp_path / "instance"))
    with (
        patch("custom_agents.strands_agent.Agent"),
        patch(
            "custom_agents.strands_agent.UniversalAgent.configure_model",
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

    import custom_agents.structured_llm_messages as slm
    from custom_agents.structured_llm_messages import StructuredAgentTurnDecision

    # Setup requests and results are runtime-owned: only set_up_tools (trusted
    # code) sends a request, only the gateway sends results, and raw send_message
    # / StructuredLLMResponse are deleted (A4).
    assert not hasattr(slm, "StructuredLLMResponse")
    assert not hasattr(slm, "SendMessageAction")
    with pytest.raises(ValidationError):
        StructuredAgentTurnDecision.model_validate(
            {"actions": [{"action_type": "send_message", "message": {"selected_message_type": "ToolSetupRequestV1"}}]}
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
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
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
    batch = manager.runtime_operations_coordinator.get_turn_action_batch(records[0].batch_id)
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

    started = await agent.check_and_process_next_task()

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
    batch = manager.runtime_operations_coordinator.create_turn_action_batch(
        "task_parent",
        [
            {
                "action_type": "noop",
                "action": {
                    "action_type": "noop",
                    "reason": "noop",
                },
                "recoverability": "automatic_retry",
            }
        ],
    )
    assert batch is not None
    action_id = f"{batch.batch_id}_action_0"
    record = manager.runtime_operations_coordinator.mark_turn_action_record(
        action_id, status="dispatching", phase="publish"
    )
    assert record is not None
    record.updated_at = (
        datetime.now(timezone.utc) - timedelta(seconds=120)
    ).isoformat()

    marked = manager.runtime_operations_coordinator.mark_stale_dispatching_turn_actions(stale_after_seconds=30.0)

    assert [item.action_id for item in marked] == [action_id]
    restored_record = manager.runtime_operations_coordinator.get_turn_action_record(action_id)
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
    probe_spy = AsyncMock()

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

    from unittest.mock import patch

    with patch("custom_agents.delegation_runtime._probe_live_named_agent_type", new=probe_spy):
        result = asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
                decision=decision,
                incoming_content=parent,
                incoming_header=manager.get_task_info(parent.task_id).header,
                incoming_meta=manager.get_task_info(parent.task_id).meta,
            )
        )

    assert isinstance(result, Task)
    assert result.parent_task_id == parent.task_id
    agent.team_comms.send_message.assert_awaited_once()
    probe_spy.assert_not_awaited()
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
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
            decision=decision,
            incoming_content=parent,
            incoming_header=manager.get_task_info(parent.task_id).header,
            incoming_meta=manager.get_task_info(parent.task_id).meta,
        )
    )


@pytest.mark.parametrize(("clears", "then"), [
    (True, "Try again shortly."),
    (False, "That will not change while this process runs: delegate by type, do it another way, or tell the person."),
])
def test_the_requesters_reason_says_whether_trying_again_can_help(clears, then) -> None:
    """C11: a draining process or one without a message host stays so; a session that is opening does not."""

    from custom_agents.agent_requests import AgentUnreachable
    from custom_agents.delegation_runtime import requester_cannot_ask_detail

    detail = requester_cannot_ask_detail(AgentUnreachable("the reason", clears=clears))

    assert "(the reason); the named worker was not checked." in detail and detail.endswith(then)


def test_a_delegation_by_name_the_lead_cannot_ask_for_yet_is_refused_with_the_leads_reason(tmp_path) -> None:
    """F10: when the lead's own session is not open, the worker was not checked and is not called gone."""

    from custom_agents.agent_requests import AgentUnreachable
    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    agent = _make_agent(tmp_path, task_manager=manager)
    availability = AsyncMock(side_effect=AgentUnreachable("agent lead_1 has no session yet", clears=True))
    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Research with a named worker.",
                ),
                target_agent_name="Researcher-1",
                target_named_agent_type="WebResearchAgent",
                requester_type=RequesterType.AGENT_REQUESTER,
            )
        ]
    )

    from unittest.mock import patch

    with patch("custom_agents.delegation_runtime._probe_live_named_agent_type", new=availability):
        with pytest.raises(TurnActionRecoveryScheduled):
            asyncio.run(
                turn_action_outbox_runtime._execute_turn_decision_outbox(
                    agent,
                    decision=decision,
                    incoming_content=parent,
                    incoming_header=manager.get_task_info(parent.task_id).header,
                    incoming_meta=manager.get_task_info(parent.task_id).meta,
                )
            )

    agent.team_comms.send_message.assert_not_awaited()
    [abort] = [
        entry
        for entry in manager.get_task_history_entries(parent.task_id, limit=None)
        if entry.details.get("event") == "delegation_subtask_registration_aborted"
    ]
    assert abort.details["final_failure_phase"] == "requester_cannot_ask"
    assert abort.details["detail"] == (
        "This agent cannot send requests yet (agent lead_1 has no session yet); the named worker was not "
        "checked. Try again shortly."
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
        task_message_runtime._handle_task_query_message(
            agent,
            task_query_msg=response,
            incoming_msg_header=MessageHeader(from_agent_id="gateway"),
            incoming_msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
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
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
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


@pytest.mark.parametrize(
    ("action_payload", "payload_key", "repair_code"),
    [
        (
            {
                "action_type": "secure_credential_collection_request",
                "secure_credential_collection_request": {
                    "service_name": "Acme Cloud",
                    "credential_key": "acme_api_token",
                    "purpose": "Query Acme Cloud.",
                },
            },
            "secure_credential_collection_request",
            "secure_credential_request_parent_task_id_filled",
        ),
        (
            {
                "action_type": "signup_automation_request",
                "signup_automation_request": {
                    "service_name": "Acme Cloud",
                    "signup_url": "https://acme.example.com/signup",
                    "credential_key": "acme_signup",
                },
            },
            "signup_automation_request",
            "signup_automation_request_parent_task_id_filled",
        ),
    ],
    ids=["secure_credential_collection", "signup_automation"],
)
def test_credential_and_signup_actions_persist_parent_task_id_across_restart_without_repair(
    tmp_path,
    action_payload,
    payload_key,
    repair_code,
) -> None:
    """_supply_reply_linkage persists parent_task_id in the outbox and avoids repair anomalies."""
    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    info = manager.get_task_info(parent.task_id)
    assert info is not None
    agent = _make_agent(
        tmp_path,
        task_manager=manager,
        turn_action_outbox={
            "max_auto_attempts": 3,
            "initial_retry_delay_seconds": 0.0,
            "max_retry_delay_seconds": 0.0,
            "retry_jitter_ratio": 0.0,
        },
    )
    agent.team_comms.send_message = AsyncMock(
        side_effect=TimeoutError("broker publish timed out before restart")
    )

    model_decision = ModelAgentTurnDecision.model_validate({"actions": [action_payload]})
    decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, model_decision)
    assert decision is not None

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
                decision=decision,
                incoming_content=parent,
                incoming_header=info.header,
                incoming_meta=info.meta,
            )
        )

    batch = next(iter(manager.execution_state.turn_action_batches.values()))
    (stored,) = manager.runtime_operations_coordinator.list_turn_action_records(batch.batch_id)
    assert stored.payload_json["action"][payload_key]["parent_task_id"] == parent.task_id
    assert repair_code not in agent._runtime_repair_anomaly_counts

    # Simulate a process restart: reload the same SQLite outbox DB on a fresh TaskManager/agent.
    restarted_manager = _make_task_manager(tmp_path)
    restarted_manager.runtime_snapshot_coordinator.restore_runtime_state()
    restarted_record = restarted_manager.runtime_operations_coordinator.get_turn_action_record(stored.action_id)
    assert restarted_record is not None
    assert (
        restarted_record.payload_json["action"][payload_key]["parent_task_id"]
        == parent.task_id
    )
    restarted_manager.runtime_operations_coordinator.mark_turn_action_record(
        restarted_record.action_id,
        next_retry_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
    )
    restarted_agent = _make_agent(tmp_path, task_manager=restarted_manager)
    published_messages = []

    async def record_send_message(*, message, routing_key):
        published_messages.append((message, routing_key))

    restarted_agent.team_comms.send_message = AsyncMock(side_effect=record_send_message)

    retried = asyncio.run(restarted_agent.drain_due_turn_action_outbox())

    assert retried is True
    assert len(published_messages) == 1
    dispatched_envelope, _ = published_messages[0]
    assert dispatched_envelope.msg_content.parent_task_id == parent.task_id
    assert repair_code not in restarted_agent._runtime_repair_anomaly_counts
    completed_record = restarted_manager.runtime_operations_coordinator.get_turn_action_record(stored.action_id)
    assert completed_record is not None
    assert completed_record.status == "completed"


@pytest.mark.parametrize(
    ("action_payload", "payload_key"),
    [
        (
            {
                "action_type": "secure_credential_collection_request",
                "secure_credential_collection_request": {
                    "service_name": "Acme Cloud",
                    "credential_key": "acme_api_token",
                    "purpose": "Query Acme Cloud.",
                },
            },
            "secure_credential_collection_request",
        ),
        (
            {
                "action_type": "signup_automation_request",
                "signup_automation_request": {
                    "service_name": "Acme Cloud",
                    "signup_url": "https://acme.example.com/signup",
                    "credential_key": "acme_signup",
                },
            },
            "signup_automation_request",
        ),
    ],
    ids=["secure_credential_collection", "signup_automation"],
)
def test_credential_and_signup_from_incoming_task_query_and_non_task_link_parent(
    tmp_path,
    action_payload,
    payload_key,
) -> None:
    """Non-Task incoming messages (TaskQuery and SecureCredentialCollectionResult) fill parent_task_id from source_task_id; first attempt and replay agree."""
    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    # Part 1: incoming TaskQuery — _supply_reply_linkage fills parent_task_id from
    # _history_task_id_for_content before outbox save (even though _validate_task_turn_llm_output
    # then rejects non-TaskQuery responses on a TaskQuery turn).
    tq_dir = tmp_path / "task_query"
    tq_dir.mkdir()
    manager_tq = _make_task_manager(tq_dir)
    parent_tq = _add_active_parent_task(manager_tq)
    info_tq = manager_tq.get_task_info(parent_tq.task_id)
    assert info_tq is not None
    incoming_query = TaskQuery(
        task_query_id="query_worker_direct",
        parent_task_id=parent_tq.task_id,
        query_type=MessageMetaType.REQUEST,
        message="Need Acme credentials before continuing.",
    )
    agent_tq = _make_agent(tq_dir, task_manager=manager_tq)
    single_model_decision = ModelAgentTurnDecision.model_validate(
        {"actions": [action_payload]}
    )
    decision_tq = turn_action_outbox_runtime._turn_decision_from_structured_output(agent_tq, single_model_decision)
    assert decision_tq is not None

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent_tq,
                decision=decision_tq,
                incoming_content=incoming_query,
                incoming_header=info_tq.header,
                incoming_meta=info_tq.meta,
            )
        )
    tq_batch = next(iter(manager_tq.execution_state.turn_action_batches.values()))
    (tq_stored,) = manager_tq.runtime_operations_coordinator.list_turn_action_records(tq_batch.batch_id)
    assert tq_stored.payload_json["action"][payload_key]["parent_task_id"] == parent_tq.task_id
    assert agent_tq._runtime_repair_anomaly_counts == {}

    # Part 2: non-Task incoming message that dispatches through the outbox
    # (SecureCredentialCollectionResult): first attempt succeeds with parent_task_id
    # and activates the external wait barrier, and a failed first attempt replays with
    # the exact same parent_task_id.
    direct_dir = tmp_path / "direct_non_task"
    direct_dir.mkdir()
    manager_direct = _make_task_manager(direct_dir)
    parent_direct = _add_active_parent_task(manager_direct)
    info_direct = manager_direct.get_task_info(parent_direct.task_id)
    assert info_direct is not None
    incoming_result_direct = SecureCredentialCollectionResult(
        credential_request_id="cred_prev_1",
        parent_task_id=parent_direct.task_id,
        service_name="Prev Service",
        credential_key="prev_key",
        status="credential_stored",
    )
    agent_direct = _make_agent(direct_dir, task_manager=manager_direct)
    direct_published = []

    async def capture_direct(*, message, routing_key):
        direct_published.append((message, routing_key))

    agent_direct.team_comms.send_message = AsyncMock(side_effect=capture_direct)
    multi_model_decision = ModelAgentTurnDecision.model_validate(
        {
            "actions": [
                action_payload,
                {
                    "action_type": "noop",
                    "reason": "Trailing action blocked by external wait barrier.",
                },
            ]
        }
    )
    decision_direct = turn_action_outbox_runtime._turn_decision_from_structured_output(agent_direct, multi_model_decision)
    assert decision_direct is not None

    asyncio.run(
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent_direct,
            decision=decision_direct,
            incoming_content=incoming_result_direct,
            incoming_header=info_direct.header,
            incoming_meta=info_direct.meta,
        )
    )
    assert len(direct_published) == 1
    first_attempt_env, _ = direct_published[0]
    assert first_attempt_env.msg_content.parent_task_id == parent_direct.task_id
    assert agent_direct._runtime_repair_anomaly_counts == {}
    direct_batch = next(iter(manager_direct.execution_state.turn_action_batches.values()))
    direct_records = manager_direct.runtime_operations_coordinator.list_turn_action_records(direct_batch.batch_id)
    assert direct_records[0].payload_json["action"][payload_key]["parent_task_id"] == parent_direct.task_id
    assert direct_records[0].status == "completed"
    assert direct_records[1].status == "blocked"

    # Part 3: failed first attempt on a non-Task incoming message and restart replay
    # agree on parent_task_id.
    replay_dir = tmp_path / "replay_non_task"
    replay_dir.mkdir()
    manager_replay = _make_task_manager(replay_dir)
    parent_replay = _add_active_parent_task(manager_replay)
    info_replay = manager_replay.get_task_info(parent_replay.task_id)
    assert info_replay is not None
    incoming_result_replay = SecureCredentialCollectionResult(
        credential_request_id="cred_prev_2",
        parent_task_id=parent_replay.task_id,
        service_name="Prev Service",
        credential_key="prev_key",
        status="credential_stored",
    )
    agent_replay = _make_agent(
        replay_dir,
        task_manager=manager_replay,
        turn_action_outbox={
            "max_auto_attempts": 3,
            "initial_retry_delay_seconds": 0.0,
            "max_retry_delay_seconds": 0.0,
            "retry_jitter_ratio": 0.0,
        },
    )
    agent_replay.team_comms.send_message = AsyncMock(
        side_effect=TimeoutError("broker publish timed out on non-Task turn")
    )
    decision_replay = turn_action_outbox_runtime._turn_decision_from_structured_output(agent_replay, single_model_decision)
    assert decision_replay is not None

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent_replay,
                decision=decision_replay,
                incoming_content=incoming_result_replay,
                incoming_header=info_replay.header,
                incoming_meta=info_replay.meta,
            )
        )
    replay_batch = next(iter(manager_replay.execution_state.turn_action_batches.values()))
    (stored,) = manager_replay.runtime_operations_coordinator.list_turn_action_records(replay_batch.batch_id)
    assert stored.payload_json["action"][payload_key]["parent_task_id"] == parent_replay.task_id
    assert agent_replay._runtime_repair_anomaly_counts == {}

    restarted_manager = _make_task_manager(replay_dir)
    restarted_manager.runtime_snapshot_coordinator.restore_runtime_state()
    restarted_manager.runtime_operations_coordinator.mark_turn_action_record(
        stored.action_id,
        next_retry_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
    )
    restarted_agent = _make_agent(replay_dir, task_manager=restarted_manager)
    replayed_messages = []

    async def capture_replay(*, message, routing_key):
        replayed_messages.append((message, routing_key))

    restarted_agent.team_comms.send_message = AsyncMock(side_effect=capture_replay)
    assert asyncio.run(restarted_agent.drain_due_turn_action_outbox()) is True
    assert len(replayed_messages) == 1
    replayed_env, _ = replayed_messages[0]
    assert replayed_env.msg_content.parent_task_id == parent_replay.task_id
    assert restarted_agent._runtime_repair_anomaly_counts == {}


@pytest.mark.parametrize(
    ("action_payload", "payload_key"),
    [
        (
            {
                "action_type": "secure_credential_collection_request",
                "secure_credential_collection_request": {
                    "parent_task_id": "",
                    "service_name": "Acme Cloud",
                    "credential_key": "acme_api_token",
                    "purpose": "Query Acme Cloud.",
                },
            },
            "secure_credential_collection_request",
        ),
        (
            {
                "action_type": "signup_automation_request",
                "signup_automation_request": {
                    "parent_task_id": "   ",
                    "service_name": "Acme Cloud",
                    "signup_url": "https://acme.example.com/signup",
                    "credential_key": "acme_signup",
                },
            },
            "signup_automation_request",
        ),
    ],
    ids=["secure_credential_empty", "signup_whitespace"],
)
def test_credential_and_signup_empty_parent_task_id_filled_without_anomaly(
    tmp_path,
    action_payload,
    payload_key,
) -> None:
    """Empty or whitespace parent_task_id is treated like missing (no repair anomaly)."""
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    info = manager.get_task_info(parent.task_id)
    assert info is not None
    agent = _make_agent(tmp_path, task_manager=manager)
    published = []

    async def capture(*, message, routing_key):
        published.append((message, routing_key))

    agent.team_comms.send_message = AsyncMock(side_effect=capture)
    model_decision = ModelAgentTurnDecision.model_validate({"actions": [action_payload]})
    decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, model_decision)
    assert decision is not None

    asyncio.run(
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
            decision=decision,
            incoming_content=parent,
            incoming_header=info.header,
            incoming_meta=info.meta,
        )
    )
    assert len(published) == 1
    assert published[0][0].msg_content.parent_task_id == parent.task_id
    batch = next(iter(manager.execution_state.turn_action_batches.values()))
    (stored,) = manager.runtime_operations_coordinator.list_turn_action_records(batch.batch_id)
    assert stored.payload_json["action"][payload_key]["parent_task_id"] == parent.task_id
    assert agent._runtime_repair_anomaly_counts == {}


@pytest.mark.parametrize(
    ("action_payload", "payload_key", "expected_event", "request_id_key"),
    [
        (
            {
                "action_type": "secure_credential_collection_request",
                "secure_credential_collection_request": {
                    "credential_request_id": "cred_req_injected_1",
                    "parent_task_id": "task_other_person_or_task",
                    "service_name": "Acme Cloud",
                    "credential_key": "acme_api_token",
                    "purpose": "Query Acme Cloud.",
                },
            },
            "secure_credential_collection_request",
            "secure_credential_request_parent_task_id_corrected",
            "credential_request_id",
        ),
        (
            {
                "action_type": "signup_automation_request",
                "signup_automation_request": {
                    "signup_request_id": "signup_req_injected_1",
                    "parent_task_id": "task_other_person_or_task",
                    "service_name": "Acme Cloud",
                    "signup_url": "https://acme.example.com/signup",
                    "credential_key": "acme_signup",
                },
            },
            "signup_automation_request",
            "signup_automation_request_parent_task_id_corrected",
            "signup_request_id",
        ),
    ],
    ids=["secure_credential_mismatch", "signup_mismatch"],
)
def test_credential_and_signup_mismatched_parent_task_id_overwritten_and_recorded(
    tmp_path,
    action_payload,
    payload_key,
    expected_event,
    request_id_key,
) -> None:
    """Supplied mismatched parent_task_id is overwritten from source task, recorded once, and replay agrees."""
    from custom_agents.strands_agent import TurnActionRecoveryScheduled

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    info = manager.get_task_info(parent.task_id)
    assert info is not None
    agent = _make_agent(
        tmp_path,
        task_manager=manager,
        turn_action_outbox={
            "max_auto_attempts": 3,
            "initial_retry_delay_seconds": 0.0,
            "max_retry_delay_seconds": 0.0,
            "retry_jitter_ratio": 0.0,
        },
    )
    agent.team_comms.send_message = AsyncMock(
        side_effect=TimeoutError("broker publish timed out")
    )
    model_decision = ModelAgentTurnDecision.model_validate({"actions": [action_payload]})
    decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, model_decision)
    assert decision is not None

    with pytest.raises(TurnActionRecoveryScheduled):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
                decision=decision,
                incoming_content=parent,
                incoming_header=info.header,
                incoming_meta=info.meta,
            )
        )

    batch = next(iter(manager.execution_state.turn_action_batches.values()))
    (stored,) = manager.runtime_operations_coordinator.list_turn_action_records(batch.batch_id)
    assert stored.payload_json["action"][payload_key]["parent_task_id"] == parent.task_id
    assert agent._runtime_repair_anomaly_counts == {expected_event: 1}
    recorded = agent._runtime_repair_anomalies[-1]
    assert recorded["event"] == expected_event
    assert recorded["related_task_id"] == parent.task_id
    assert recorded["details"][request_id_key] == action_payload[payload_key][request_id_key]
    assert recorded["details"]["supplied_parent_task_id"] == "task_other_person_or_task"
    assert recorded["details"]["expected_parent_task_id"] == parent.task_id

    restarted_manager = _make_task_manager(tmp_path)
    restarted_manager.runtime_snapshot_coordinator.restore_runtime_state()
    restarted_manager.runtime_operations_coordinator.mark_turn_action_record(
        stored.action_id,
        next_retry_at=(datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
    )
    restarted_agent = _make_agent(tmp_path, task_manager=restarted_manager)
    published = []

    async def capture(*, message, routing_key):
        published.append((message, routing_key))

    restarted_agent.team_comms.send_message = AsyncMock(side_effect=capture)
    assert asyncio.run(restarted_agent.drain_due_turn_action_outbox()) is True
    assert len(published) == 1
    assert published[0][0].msg_content.parent_task_id == parent.task_id
    assert restarted_agent._runtime_repair_anomaly_counts == {}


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
            agent.handle_secure_credential_collection_result(
                result,
                incoming_msg_header=MessageHeader(from_agent_id="gateway"),
                incoming_msg_meta=MessageMeta(msg_correlation_id="corr_parent", conversation_id="conv_parent"),
            )
        )

    llm_mock.assert_awaited_once()
    assert "set_up_tools for the tool" in str(captured["directive"])
    assert "team_x_oauth" not in str(captured["directive"])
    assert manager.get_task_info(parent.task_id) is None


@pytest.mark.parametrize(
    ("flow", "expected_answer"),
    [
        ("credential_collection", "You declined the secure form for GitHub, so nothing was stored."),
        ("credential_deletion", "You declined the secure form, so your saved credentials for GitHub were not deleted."),
        ("manual_signup", "You declined the secure form for GitHub, so nothing was stored."),
    ],
)
def test_declined_credential_form_ends_the_task_completed_without_retry(tmp_path, flow, expected_answer) -> None:
    """Declining is the person's choice: the task ends completed, without errors, a model call or a retry."""

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    agent = _make_agent(tmp_path, task_manager=manager)
    llm_mock = AsyncMock(side_effect=AssertionError("LLM should not request another credential form"))
    result = SecureCredentialCollectionResult(
        credential_request_id=f"cred_req_declined_{flow}",
        status="credential_declined",
        credential_key="some_test_token",
        service_name="GitHub",
        parent_task_id=parent.task_id,
        metadata={"flow": flow},
        message="The person declined the form; nothing was stored or deleted.",
    )

    with patch.object(type(agent), "process_llm_interaction", llm_mock):
        asyncio.run(
            agent.handle_secure_credential_collection_result(
                result,
                incoming_msg_header=MessageHeader(from_agent_id="gateway"),
                incoming_msg_meta=MessageMeta(msg_correlation_id="corr_parent", conversation_id="conv_parent"),
            )
        )

    llm_mock.assert_not_awaited()
    sent = agent.team_comms.send_message.await_args.kwargs["message"].msg_content
    assert sent.answer == expected_answer
    assert not sent.errors
    assert "try again" not in sent.answer.lower()
    assert manager.get_task_info(parent.task_id) is None


def test_declined_credential_form_of_a_continuing_task_resumes_through_the_model(tmp_path) -> None:
    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    assert manager.update_main_task_state(parent.task_id, ProgressState.WAITING, _now())
    agent = _make_agent(tmp_path, task_manager=manager)
    captured: dict[str, object] = {}

    async def fake_process_llm_interaction(**kwargs):
        captured["directive"] = manager.read_runtime_resume_directive(parent.task_id) or ""
        return Task(task_id=parent.task_id, task_type=MessageMetaType.RESPONSE, answer="Without it I stopped.")

    result = SecureCredentialCollectionResult(
        credential_request_id="cred_req_declined_continue",
        status="credential_declined",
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
            agent.handle_secure_credential_collection_result(
                result,
                incoming_msg_header=MessageHeader(from_agent_id="gateway"),
                incoming_msg_meta=MessageMeta(msg_correlation_id="corr_parent", conversation_id="conv_parent"),
            )
        )

    llm_mock.assert_awaited_once()
    assert "credential_declined" in str(captured["directive"])
    assert "declined the form, do not ask for it again" in str(captured["directive"])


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
    runtime_decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, model_decision)
    assert runtime_decision is not None

    with pytest.raises(RuntimeError, match="manager_escalation task to TeamArchitect"):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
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
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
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
    agent.strands_runtime.strands_agent.assert_not_called()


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
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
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
    brief = manager.runtime_operations_coordinator.build_turn_action_recovery_brief(records[1].batch_id)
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
    from functools import partial

    executor.effects = dataclasses.replace(
        executor.effects,
        execute_turn_decision_outbox=partial(
            turn_action_outbox_runtime._execute_turn_decision_outbox, agent
        ),
    )
    return executor


def _saved_note(tmp_path, task_id: str) -> str:
    reloaded = _make_task_manager(tmp_path)
    reloaded.runtime_snapshot_coordinator.restore_runtime_state()
    return reloaded.read_runtime_resume_directive(task_id) or ""


def test_an_approval_pause_keeps_the_note_until_the_resumed_turns_decision(tmp_path) -> None:
    """A paused turn is mid-work: its note stays saved (a restart that loses
    the live session gives the fresh turn the note again), and the resumed
    turn's recorded decision releases it."""
    import dataclasses

    from custom_agents import task_steering_runtime
    from custom_messages.contracts.task_v1 import TaskSteering
    from custom_messages.enums import TaskSteeringType

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    setup_note = "The tool setup this task paused for ended while the task was paused. Continue the task."
    manager.append_runtime_resume_directive(parent.task_id, setup_note)
    agent = _make_agent(tmp_path, task_manager=manager)
    handed: dict[str, object] = {}

    async def model_call(_prompt, **_kwargs):
        return SimpleNamespace(stop_reason="interrupt", structured_output=None)

    async def pause_for_approval(**kwargs):
        handed.update(kwargs)
        return TaskSteering(steering_type=TaskSteeringType.INTERRUPT_REQUEST, target_task_id=parent.task_id)

    executor = _turn_on_the_real_outbox(agent, manager, model_call)
    executor.effects = dataclasses.replace(executor.effects, send_interrupt_request_for_result=pause_for_approval)
    info = manager.get_task_info(parent.task_id)
    asyncio.run(executor.process_llm_interaction(parent, info.header, info.meta))
    assert setup_note in _saved_note(tmp_path, parent.task_id)  # still saved while the task waits
    start_notes = handed["start_notes"]
    assert start_notes is not None and start_notes.resume_directive == setup_note

    # The decision arrives: the live session resumes and its decision is recorded.
    resumed_strands_agent = SimpleNamespace(
        invoke_async=AsyncMock(
            return_value=SimpleNamespace(
                stop_reason="end_turn",
                structured_output=StructuredAgentTurnDecision(
                    actions=[
                        TaskResponseAction(
                            task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="Set up and done.")
                        )
                    ]
                ),
            )
        )
    )
    session = task_steering_runtime.StrandsInterruptedTurnSession(
        task_id=parent.task_id,
        strands=strands_parts(resumed_strands_agent),
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="",
        msg_content=parent,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at=_now(),
        interrupts=[],
        start_notes=start_notes,
    )
    object.__setattr__(agent, "apply_task_processing_result", AsyncMock())
    steering = TaskSteering(steering_type=TaskSteeringType.INTERRUPT_RESPONSE, target_task_id=parent.task_id)
    tool_stop = ToolStop(agent_id=agent.id, task_id=parent.task_id)
    asyncio.run(
        task_steering_runtime._run_resumed_turn(
            agent, session, steering, info, [{"interruptResponse": {}}], tool_stop
        )
    )
    assert setup_note not in _saved_note(tmp_path, parent.task_id)


def test_a_resumed_approval_turn_cancelled_at_shutdown_ends_its_tool_work_and_keeps_its_note(tmp_path) -> None:
    """Both rules meet here: a cancelled turn ends its commands (task stop), and a
    turn cancelled before its decision is recorded keeps the note it read."""
    from custom_agents import task_steering_runtime
    from custom_agents.task_runtime_state import TurnStartNotes
    from custom_messages.contracts.task_v1 import (
        TaskSteering,
        TaskSteeringInterruptRecord,
    )
    from custom_messages.enums import TaskSteeringType

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    manager.append_runtime_resume_directive(parent.task_id, ACCESS_NOTE)
    info = manager.get_task_info(parent.task_id)
    stops: list[ToolStop] = []

    async def scenario() -> None:
        model_called = asyncio.Event()

        async def resumed_model_call(_prompt, **_kwargs):
            model_called.set()
            await asyncio.Event().wait()

        session = task_steering_runtime.StrandsInterruptedTurnSession(
            task_id=parent.task_id,
            strands=strands_parts(SimpleNamespace(invoke_async=resumed_model_call)),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            full_prompt="",
            msg_content=parent,
            msg_header=info.header,
            msg_meta=info.meta,
            created_at=_now(),
            interrupts=[TaskSteeringInterruptRecord(interrupt_id="interrupt_1", reason={"access_request_id": "areq_1"})],
            start_notes=TurnStartNotes(parent.task_id, resume_directive=ACCESS_NOTE),
        )
        steering = TaskSteering(
            steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
            target_task_id=parent.task_id,
            interrupt_responses=[
                {"interrupt_id": "interrupt_1", "response": {"access_request_id": "areq_1", "status": "granted"}}
            ],
        )
        from unittest.mock import patch

        agent = SimpleNamespace(
            id="agent_id_manager",
            name="manager",
            task_manager=manager,
            turn_execution=AgentTurnExecutionState(
                interrupted_turn_sessions={parent.task_id: session},
                pending_interrupt_responses={parent.task_id: steering},
            ),
            strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
            _strands_agent_replacement_required=False,
            refresh_self_agent_state=AsyncMock(),
            logger=logging.getLogger("test_turn_action_outbox"),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        with (
            patch(
                "custom_agents.turn_registry.start_turn",
                new=lambda _a, task_id: stops.append(
                    ToolStop(agent_id="agent_id_manager", task_id=task_id)
                )
                or stops[-1],
            ),
            patch("custom_agents.turn_registry.end_turn", new=lambda _a: None),
        ):
            resumed = asyncio.create_task(
                task_steering_runtime.resume_interrupted_task_turn(agent, parent.task_id)
            )
            await asyncio.wait_for(model_called.wait(), 5)
            resumed.cancel()  # shutdown cancels the resumed turn before its decision
            with pytest.raises(asyncio.CancelledError):
                await resumed

    asyncio.run(scenario())
    assert stops and stops[0].reason == "turn_cancelled"  # its tool work was ended
    assert ACCESS_NOTE in _saved_note(tmp_path, parent.task_id)  # and its note kept


def test_a_recorded_batch_and_its_released_note_are_saved_together(tmp_path) -> None:
    """A crash never keeps a note for a recorded decision, nor drops one for an unrecorded decision."""
    from custom_agents.task_runtime_state import TurnStartNotes

    manager = _make_task_manager(tmp_path)
    parent = _add_active_parent_task(manager)
    manager.append_runtime_resume_directive(parent.task_id, ACCESS_NOTE)
    read = TurnStartNotes(parent.task_id, resume_directive=ACCESS_NOTE)

    assert manager.runtime_operations_coordinator.create_turn_action_batch("task_unknown", [], release_notes=read) is None
    assert ACCESS_NOTE in _saved_note(tmp_path, parent.task_id)  # no decision recorded, note kept

    batch = manager.runtime_operations_coordinator.create_turn_action_batch(parent.task_id, [], release_notes=read)
    reloaded = _make_task_manager(tmp_path)
    reloaded.runtime_snapshot_coordinator.restore_runtime_state()
    assert reloaded.runtime_operations_coordinator.get_turn_action_batch(batch.batch_id) is not None
    assert reloaded.read_runtime_resume_directive(parent.task_id) is None


@pytest.mark.parametrize("explicit_suppress", [False, True])
@pytest.mark.parametrize(
    "requester_type",
    [RequesterType.AGENT_REQUESTER, RequesterType.TIMER_REQUESTER],
)
def test_suppressed_memory_review_outbox_closes_protocol1_custody(
    tmp_path,
    explicit_suppress: bool,
    requester_type: RequesterType,
) -> None:
    """Outbox execution of a no-reply memory review task closes Protocol 1 custody without legacy transport."""
    from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE

    manager = _make_task_manager(tmp_path, owner_id="memreview_1")
    task = Task(
        task_id="task_memory_review_outbox",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize long facts.",
    )
    header = MessageHeader(
        from_agent_id="lead_1",
        to_routing_path="memreview_1",
        response_routing_key="lead_1",
    )
    meta = MessageMeta(
        from_agent_name="lead_1",
        requester_type=requester_type,
        is_response_requested=False,
        gateway_context=GatewayContext(delivery_mode=MEMORY_REVIEW_DELIVERY_MODE),
    )
    assert manager.add_task(task, header, meta, owner_person_id=None)
    assert manager.get_next_task_to_process() == task.task_id
    assert manager.update_main_task_state(task.task_id, ProgressState.IN_PROGRESS, _now())
    bind_task(task.task_id)

    agent = _make_agent(tmp_path, task_manager=manager)
    sent_results: list[dict] = []
    closed_tasks: list[str] = []

    async def _send_result(**kwargs) -> None:
        sent_results.append(kwargs)

    agent.protocol1.work_bridge = SimpleNamespace(send_delegated_task_result=_send_result)
    agent.protocol1.custody_coordinator = SimpleNamespace(record_task_closed=closed_tasks.append)

    action: dict = {"action_type": "task_response", "task": {"answer": "Done."}}
    if explicit_suppress:
        action["suppress_outbound_dispatch"] = True
    decision = ModelAgentTurnDecision.model_validate({"actions": [action]}).to_runtime_decision()
    info = manager.get_task_info(task.task_id)
    assert info is not None

    asyncio.run(
        turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
            decision=decision,
            incoming_content=task,
            incoming_header=info.header,
            incoming_meta=info.meta,
        )
    )

    assert len(sent_results) == 1
    assert sent_results[0]["requester_agent_id"] == "lead_1"
    assert sent_results[0]["task"].task_id == task.task_id
    assert closed_tasks == [task.task_id]
    assert agent.team_comms.send_message.await_count == 0
    assert manager.get_task_info(task.task_id) is None
