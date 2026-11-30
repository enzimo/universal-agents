"""Exercise controls through the real subscription while a model turn is held."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.relayed_task_controls import RELAYED_HANDLERS
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from storage.access_repository import AccessRepository
from tests.team_services_support import relayed_frame

from assistant_gateway.gateway import MANAGER_CONTROL_TIMEOUT_SECONDS
from custom_agents.conversation_runtime import ensure_task_conversation_context
from custom_agents.conversation_store import ConversationStore
from custom_agents.strands_agent import _subscribe_manager_control_route
from custom_agents.task_manager import TaskManager
from custom_agents.task_queue_notifications import check_queue_pressure
from custom_messages.contracts.control_v1 import ManagerRuntimeWorkCommand
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext, MessageHeader, MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from custom_tools.comms_tools import TeamComms
from test_live_nats_replacement_semantics import _adapter, _subscribe_queue, _team
from test_turn_action_outbox import _make_agent
from tests.pending_work_support import idle_runtime_coordinator
from tests.broker_access_support import forget_task_context_keys, signed_task_token, use_broker_authority_verifier


@pytest.fixture
def gateway_signed_commands():
    """The manager takes a command's person only from its verified protocol 1 authority token."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


RELAYED_KINDS = {"list_tasks": "tasks.list", "purge_tasks": "tasks.purge", "remove_task": "tasks.remove"}
OWNER_REF = "p-OwnerOwnerOwnerOwnerOw"


@pytest.mark.live
@pytest.mark.integration
@pytest.mark.nats
@pytest.mark.asyncio
@pytest.mark.parametrize("is_team_lead", [True, False])
@pytest.mark.parametrize("slow_cleanup", [False, True])
async def test_controls_remain_available_during_model_work_and_after_stop(
    tmp_path, is_team_lead, gateway_signed_commands, slow_cleanup, monkeypatch, caplog,
):
    from custom_agents import control_runtime
    import json
    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy
    from custom_messages.wire.queues import edge_consumer, edge_stream_name
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        start_live_agent_protocol1_work,
    )

    team = _team("ctrl")
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=50)
    manager.set_owner_identity("lead", "Lead", team, "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.team_id = team
    agent.is_team_lead = is_team_lead
    agent.task_manager.set_owner_identity(agent.id, "Lead", team, "TeamArchitect")
    adapter = _adapter(team)
    entered, release = asyncio.Event(), asyncio.Event()
    cleanup_allowed = asyncio.Event()
    if slow_cleanup:
        monkeypatch.setattr(control_runtime, "ACTIVE_STOP_GRACE_SECONDS", 0.01)

    async def held_turn(content, header, meta):
        agent._set_active_execution_context(content.task_id)
        entered.set()
        try:
            await release.wait()
            return content.model_copy(update={"task_type": MessageMetaType.RESPONSE})
        except asyncio.CancelledError:
            if slow_cleanup:
                await cleanup_allowed.wait()
            raise
        finally:
            agent._clear_active_execution_context()

    agent._llm_turn_executor = SimpleNamespace(process_llm_interaction=held_turn)
    agent._strands_agent = SimpleNamespace(cancel=lambda: None, messages=[])
    agent._conversation_store = ConversationStore(db_path=str(tmp_path / "conversations.db"), artifacts_dir=tmp_path / "conversation_artifacts")
    agent._conversation_summary_generator = SimpleNamespace(
        summarize_turn=Mock(side_effect=AssertionError("Control cleanup must not invoke a model")))
    agent._conversation_compactor = SimpleNamespace(
        compact_if_needed=Mock(side_effect=AssertionError("Control cleanup must not compact")))
    for name in ("_refresh_self_agent_state", "_notify_context_after_turn"):
        object.__setattr__(agent, name, AsyncMock())
    object.__setattr__(agent, "_drain_due_turn_action_outbox", AsyncMock(return_value=False))
    # No runtime mailbox events: every lane's drain finds none.
    object.__setattr__(agent, "_runtime_coordinator", idle_runtime_coordinator)
    agent._nats_transport_adapter = adapter
    reply = f"{team}_control_replies"
    delivery_ref = "dr_" + "C" * 43
    created_streams: list[str] = []
    agent_p1 = None
    edge_sub = None
    try:
        await adapter.connect(reconcile_topology=True)
        created_streams = await ensure_live_protocol1_streams(adapter._js, team, agent_ids=[agent.id])
        agent_p1 = await start_live_agent_protocol1_work(
            agent, js=adapter._js, tmp_path=tmp_path, subscribe_inbox=False
        )
        tr = contract_transport()
        cons = edge_consumer(tr, team, "web")
        edge_sub = await adapter._js.pull_subscribe(
            cons.config["filter_subject"],
            durable=cons.config["durable_name"],
            stream=edge_stream_name(tr, team),
            config=ConsumerConfig(
                durable_name=cons.config["durable_name"],
                filter_subject=cons.config["filter_subject"],
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        await _subscribe_manager_control_route(agent, adapter)
        responses = await _subscribe_queue(
            adapter, name="responses", routing_key=reply,
            durable_name=adapter.mapper.durable_name("responses"),
        )
        agent.team_comms = TeamComms(team_id=team, nats_adapter=adapter)
        for task_id in ["held", *(f"queued_{index}" for index in range(49))]:
            task = Task(task_id=task_id, problem_statement=task_id, task_type=MessageMetaType.REQUEST)
            header = MessageHeader(from_agent_id="gateway", response_routing_key="edge:web")
            meta = ensure_task_conversation_context(
                conversation_store=agent._conversation_store, team_id=team,
                owner_agent_id=agent.id, owner_agent_name="Lead", task_request=task,
                msg_header=header, msg_meta=MessageMeta(
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(
                        canonical_user_id="owner",
                        delivery_ref=delivery_ref,
                        task_context=signed_task_token("owner", team_id=team, roles=("member",), root_task_id=task_id),
                    ),
                ),
                owner_person_id="owner",
            )
            # Admission records the verified task person independently of the
            # message fields; user-scoped controls read that recorded owner.
            assert agent.task_manager.add_task(
                task, header, meta,
                owner_person_id="owner",
            )
            await check_queue_pressure(agent)

        async def _next_edge_frame(timeout: float = 3.0) -> dict:
            [msg] = await edge_sub.fetch(batch=1, timeout=timeout)
            await msg.ack()
            return json.loads(msg.data.decode("utf-8"))

        if is_team_lead:
            warning = await _next_edge_frame(timeout=3.0)
            assert warning["kind"] == "person.notify"
            assert warning["body"]["reason"] == {"source": "code", "code": "task_queue_near_capacity"}
            assert "45 of 50" in warning["body"]["text"]

        cancelled: list[str] = []  # the last exchange's cancellation replies
        # The person the gateway's command token names, in the gateway's copy of the people.
        AccessRepository(agent.task_manager.storage_settings).record_person(TeamPersonV1(
            team_id=team, person_id="owner", person_ref=OWNER_REF, standing=PersonStanding.ACTIVE,
            roles=("member",), changed_at_utc=datetime.now(timezone.utc)))

        async def _drain_cancelled(timeout: float = 0.5) -> None:
            from nats.errors import TimeoutError as NatsTimeoutError

            cancelled.clear()
            while True:
                try:
                    batch = await edge_sub.fetch(batch=16, timeout=timeout)
                except (asyncio.TimeoutError, NatsTimeoutError):
                    return
                for msg in batch:
                    await msg.ack()
                    frame = json.loads(msg.data.decode("utf-8"))
                    assert frame["kind"] == "task.result" and frame["body"]["outcome"]["state"] == "cancelled"
                    cancelled.append(frame["body"]["task_id"])

        async def relayed(action, **kwargs):
            """A person's task-list command as the team services relay it to this agent's host."""

            kind = RELAYED_KINDS[action]
            body = {"agent": agent.id, **kwargs}
            if kind == "tasks.list":
                body.update(offset=0, limit=20)
            reply = await RELAYED_HANDLERS[kind](agent, relayed_frame(team, kind, body, person_ref=OWNER_REF))
            # Each stopped request also gets its final reply, its cancellation, over UA1_EDGE_WORK.
            await _drain_cancelled(timeout=1.0)
            return reply

        async def exchange(action, **kwargs):
            command = ManagerRuntimeWorkCommand(
                action=action, scope="user", **kwargs,
            )
            await agent.team_comms.send_message(
                message=MessageEnvelope(
                    msg_content=command,
                    msg_header=MessageHeader(from_agent_id="gateway", to_routing_path=agent.id,
                                             response_routing_key=reply),
                    msg_meta=MessageMeta(gateway_context=GatewayContext(
                        canonical_user_id="owner",
                        delivery_ref=delivery_ref,
                        task_context=signed_task_token("owner", team_id=team, roles=("member",)),
                    )),
                ), routing_key=agent.id,
            )
            received = await asyncio.wait_for(responses.get(), MANAGER_CONTROL_TIMEOUT_SECONDS)
            await received.ack()
            content = received.envelope.msg_content
            assert not isinstance(content, Task)
            assert content.command_id == command.command_id
            if action in {"cancel", "remove_task", "purge_tasks"}:
                await _drain_cancelled(timeout=1.0)
            return content

        await relayed("list_tasks")
        # The queued work starts as it does after any delivery; the relayed list does not touch the mailbox.
        schedule_pending_work(agent)
        await asyncio.wait_for(entered.wait(), 3)
        if is_team_lead:
            # Real protocol 1 chat delivery must receive a rejection while the model
            # still owns execution, without first entering the deferred inbox.
            rejected_task = Task(
                task_id="rejected_chat", task_type=MessageMetaType.REQUEST, problem_statement="Please answer me"
            )
            rejected_header = MessageHeader(
                from_agent_id="gateway", to_routing_path=agent.id, response_routing_key="edge:web"
            )
            rejected_meta = MessageMeta(
                msg_correlation_id="corr_rejected_chat",
                requester_type=RequesterType.USER_REQUESTER,
                is_response_requested=True,
                gateway_context=GatewayContext(
                    canonical_user_id="owner",
                    delivery_ref=delivery_ref,
                    task_context=signed_task_token(
                        "owner", team_id=team, roles=("member",), root_task_id="rejected_chat",
                    ),
                ),
            )
            await asyncio.wait_for(
                agent._handle_task_request(
                    task_request=rejected_task,
                    msg_header=rejected_header,
                    msg_meta=rejected_meta,
                    message_handled_at=datetime.now(timezone.utc).isoformat(),
                    source_queue_name="protocol1:web",
                ),
                3,
            )
            rejection = await _next_edge_frame(timeout=3.0)
            assert rejection["kind"] == "task.result"
            assert rejection["body"]["task_id"] == "rejected_chat"
            assert rejection["body"]["outcome"]["state"] == "failed"
            assert "not queued" in rejection["body"]["outcome"]["failure"]["message"]
            assert not release.is_set()
            assert not agent.deferred_inbox.messages
        view = await relayed("list_tasks")
        assert view["current_count"] == 1
        purged = await relayed("purge_tasks", seen_queue_digest=view["queue_digest"])
        assert purged["outcome"] == "ok" and purged["all_confirmed"] and purged["removed"] == 49
        # Each purged request's requester is told, so a waiting chat thread is freed.
        assert sorted(cancelled) == sorted(f"queued_{index}" for index in range(49))
        assert (await relayed("list_tasks"))["total"] == 1
        assert not release.is_set()
        if is_team_lead:
            assert (await exchange("cancel")).success
        else:
            stopped = await relayed("remove_task", task_id="held", seen_queue_digest=purged["queue_digest"])
            assert stopped["outcome"] == "ok" and stopped["all_confirmed"]
        assert cancelled == ["held"], "one final reply from the stop"
        if slow_cleanup:
            assert "event=active_turn_stop_timeout" in caplog.text
        cleanup_allowed.set()
        assert agent.task_manager.is_execution_cancelled("held")
        assert agent._conversation_store.get_turn_by_task_id("held")["task_status"] == "cancelled"
        agent._conversation_summary_generator.summarize_turn.assert_not_called()
        agent._conversation_compactor.compact_if_needed.assert_not_called()
        assert (await relayed("list_tasks"))["total"] == 0
        assert cancelled == [], "no second reply after cleanup"
        if agent._pending_work_task is not None:
            await asyncio.wait_for(asyncio.shield(agent._pending_work_task), 3)
            assert not agent._pending_work_task.cancelled()
        # The handler's own cleanup must not fail. With normal cleanup it calls
        # the agent's cancel wrapper (#79 once passed it a keyword it lacked);
        # with slow cleanup the stop has already archived the task and the
        # handler skips the call. Checked in all four cases.
        assert "event=pending_work_failed" not in caplog.text
        assert "unexpected keyword argument" not in caplog.text
        # The stop owns the only reply (#79): once the handler has finished,
        # a late duplicate would still be waiting in the response queue.
        await relayed("list_tasks")
        assert cancelled == [], "no second reply after cleanup"
        assert adapter.connected
    finally:
        agent._should_exit.set()
        release.set()
        cleanup_allowed.set()
        pending = getattr(agent, "_pending_work_task", None)
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        if edge_sub is not None:
            await edge_sub.unsubscribe()
        if agent_p1 is not None:
            await agent_p1.stop()
        await delete_live_protocol1_streams(adapter._js, created_streams)
        await adapter.close()
