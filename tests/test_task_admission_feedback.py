"""A rejected request must reach the requester without needing a model turn."""


import pytest

from custom_agents import task_message_runtime
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_agents.task_queue_notifications import check_queue_pressure
from custom_messages.enums import MessageMetaType, RequesterType
from test_turn_action_outbox import _make_agent


def _request(task_id):
    return (
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Do work",
        ),
        MessageHeader(
            from_agent_id="gateway", response_routing_key="test_team_gateway_response"
        ),
        MessageMeta(
            msg_correlation_id=f"corr_{task_id}",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="alice", session_key="session_alice"
            ),
        ),
    )


@pytest.mark.asyncio
async def test_full_queue_does_not_reject_duplicate_accepted_work(tmp_path):
    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=1
    )
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    request = _request("existing")
    assert manager.add_task(*request, owner_person_id=None)
    await task_message_runtime._handle_task_request(agent, *request)
    agent.team_comms.send_message.assert_not_awaited()
    assert manager.get_tracked_top_level_task_count() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["test_user", "another_user"])
async def test_internal_review_backlog_uses_only_its_owners_configured_notification_route(
    tmp_path, owner
):
    from test_notify_user_tool import _write_config
    from assistant_gateway.config import GatewayInstanceConfig

    path = _write_config(tmp_path)
    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=1
    )
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.instance_config_path = str(path)
    task, _, _ = _request("internal_review")
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id=agent.id),
        MessageMeta(
            requester_type=RequesterType.AGENT_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=owner),
        ),
        owner_person_id=owner,
    )
    await check_queue_pressure(agent)
    if owner == "another_user":
        agent.team_comms.send_message.assert_not_awaited()
        assert not agent._queue_pressure_notifications.notified_owners
        return
    sent = agent.team_comms.send_message.call_args.kwargs
    assert (
        sent["routing_key"]
        == GatewayInstanceConfig.load(path).manager.response_queue_name
    )
    notice = sent["message"]
    assert notice.msg_meta.gateway_context.canonical_user_id == owner
    assert notice.msg_meta.gateway_context.chat_id == "-100123"
    assert notice.msg_meta.gateway_context.session_key == "preferred_session"
    assert notice.msg_meta.gateway_context.scheduled_job_id is None
    assert notice.msg_meta.gateway_context.schedule_owner_agent_id is None
    assert notice.msg_meta.conversation_id is None
    assert notice.msg_content.source_task_id is None
