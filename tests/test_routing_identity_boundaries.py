"""Runtime message identity and task targeting are decided outside model output."""

import logging
from datetime import datetime, timezone
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.delegated_work_runtime import delegated_tasks, record_publication
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
)
from custom_tools.providers import communication


def test_raw_send_message_tool_and_action_are_deleted():
    import custom_agents.structured_llm_messages as slm

    assert not hasattr(communication, "send_message")
    assert [getattr(t, "__name__", "") for t in communication.PROVIDER.tools] == ["notify_user"]
    assert not hasattr(slm, "SendMessageAction")
    assert not hasattr(slm, "StructuredLLMResponse")


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", ["sibling", "holder"])
async def test_only_holder_can_complete_subtask(tmp_path, sender):
    manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    manager.add_task(
        Task(
            task_id="parent",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    manager.add_subtask(
        "parent",
        Task(
            task_id="child",
            parent_task_id="parent",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Fetch",
        ),
        MessageHeader(from_agent_id="lead"),
        MessageMeta(to_named_agent_type="Worker"),
    )
    agent = SimpleNamespace(
        id="lead",
        name="Lead",
        team_id="team",
        task_manager=manager,
        logger=logging.getLogger(__name__),
        resume_parent_task_if_ready=AsyncMock(),
        get_runtime_coordinator=lambda: SimpleNamespace(replay_event_id=None),
    )
    record_publication(
        agent,
        subtask_id="child",
        parent_task_id="parent",
        named_agent_type="Worker",
        target_agent_name=None,
        publish_sequence=1,
    )
    delegated_tasks(agent).record_claim(
        team_id="team",
        task_id="child",
        worker_agent_id="holder",
        worker_agent_name="Holder",
        claimed_at=datetime.now(timezone.utc),
    )
    await _handle_task_response(
        agent,
        Task(
            task_id="child",
            parent_task_id="parent",
            task_type=MessageMetaType.RESPONSE,
            answer="Forged answer",
        ),
        MessageHeader(from_agent_id=sender),
        MessageMeta(from_agent_name="Holder"),
        from_runtime_mailbox=True,
    )
    child = manager.get_task_info("child")
    assert child is not None
    if sender == "holder":
        assert child.task.answer == "Forged answer"
        assert child.state == ProgressState.COMPLETED
        agent.resume_parent_task_if_ready.assert_awaited_once_with("parent")
    else:
        assert child.task.answer is None
        assert child.state != ProgressState.COMPLETED
        agent.resume_parent_task_if_ready.assert_not_awaited()


def _seed_team_custody(
    db_path: str,
    *,
    team_id: str,
    task_id: str,
    holder_agent_id: str,
    holder_agent_type: str = "Worker",
) -> None:
    """Record active worker custody in ``team_services_task_custody`` (Step 7b A4)."""
    from datetime import timedelta

    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.team_custody_repository import (
        NewTaskCustodyRequest,
        TeamCustodyRepository,
    )

    now = datetime.now(timezone.utc)
    repo = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    )
    if repo.get(team_id, task_id) is None:
        repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=team_id,
                task_id=task_id,
                root_task_id="parent",
                parent_task_id="parent",
                request_id=f"req_{task_id}",
                task_number=1,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id=holder_agent_type,
                dispatch_message_id=f"msg_{task_id}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead",
                sender_session_role="lead",
            )
        )
    repo.process_claim(
        team_id=team_id,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=f"rt_{holder_agent_id}",
        claimant_agent_type=holder_agent_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({holder_agent_type}),
        claimant_session_role="worker",
        claimant_session_id=f"sess_{holder_agent_id}",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_finished", [False, True])
async def test_stale_claim_cannot_authorize_result_after_custody_moved(tmp_path, worker_finished):
    from custom_agents.delegated_work_runtime import (
        handle_delegated_task_claimed,
        task_response_matches_holder,
    )
    from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1

    manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    manager.add_task(Task(task_id="parent", task_type=MessageMetaType.REQUEST), MessageHeader(), MessageMeta(), owner_person_id=None)
    child = Task(task_id="child", parent_task_id="parent", task_type=MessageMetaType.REQUEST)
    manager.add_subtask("parent", child, MessageHeader(), MessageMeta(to_named_agent_type="Worker"))
    lead = SimpleNamespace(id="lead", team_id="team", task_manager=manager, logger=logging.getLogger(__name__))
    record_publication(lead, subtask_id="child", parent_task_id="parent", named_agent_type="Worker", target_agent_name=None, publish_sequence=1)
    delegated_tasks(lead).record_claim(team_id="team", task_id="child", worker_agent_id="old_worker", worker_agent_name="Old worker", claimed_at=datetime.now(timezone.utc))
    worker = TaskManager(db_path=manager._db_path)
    worker.set_owner_identity("current_worker", "Current worker", "team", "Worker")
    assert worker.add_task(child.model_copy(deep=True), MessageHeader(), MessageMeta(), owner_person_id=None)
    _seed_team_custody(manager._db_path, team_id="team", task_id="child", holder_agent_id="current_worker")
    if worker_finished:
        worker.complete_task("child", datetime.now(timezone.utc).isoformat())
    await handle_delegated_task_claimed(
        lead,
        claim=DelegatedTaskClaimedV1(
            claim_id="late_claim", team_id="team", task_id="child", parent_task_id="parent",
            worker_agent_id="old_worker", claimed_at_utc=datetime.now(timezone.utc),
        ),
        msg_header=MessageHeader(from_agent_id="old_worker"), msg_meta=MessageMeta(),
    )
    assert not task_response_matches_holder(lead, manager.get_task_info("child"), child, "old_worker")
    assert task_response_matches_holder(lead, manager.get_task_info("child"), child, "current_worker")


# -- the operational subject was removed in message contract step 8 (plan decision 68) ----------


def test_operational_subject_and_delivery_handler_are_removed_in_step8():
    """Decision 68 & Step 10: <prefix>.operational and legacy UniversalAgent delivery paths are gone."""

    assert not hasattr(UniversalAgent, "on_nats_delivery")
    assert not hasattr(UniversalAgent, "on_nats_operational_delivery")
    assert not hasattr(UniversalAgent, "_is_operational_content")
    assert not hasattr(UniversalAgent, "_operational_target_matches")
    assert not hasattr(UniversalAgent, "_send_operational_message")


@pytest.mark.asyncio
async def test_a_leftover_status_request_in_a_mailbox_is_logged_and_not_answered(caplog):
    """A 0.9 sender may have queued one; answering is a no-op and sends nothing."""

    from custom_messages.contracts.control_v1 import AgentStatus
    from custom_messages.enums import ControlType

    agent = SimpleNamespace(
        id="worker_1",
        logger=logging.getLogger("test.operational"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
    )
    agent._ignore_agent_status = MethodType(UniversalAgent._ignore_agent_status, agent)
    status = AgentStatus(
        status_type=MessageMetaType.REQUEST,
        info_type=ControlType.STATUS_REQUEST_BASIC,
        self_id="",
        team_id="team",
        name="",
        named_agent_type="",
        agent_role="",
        is_paused=False,
    )

    with caplog.at_level(logging.INFO):
        await UniversalAgent._dispatch_message(
            agent, MessageHeader(from_agent_id="old_gateway", response_routing_key="old_gateway"), status,
            MessageMeta(msg_correlation_id="corr_status"),
        )

    agent.team_comms.send_message.assert_not_awaited()
    assert ("event=agent_status_request_ignored agent_id=worker_1 from_agent_id=old_gateway "
            "correlation_id=corr_status") in caplog.text
