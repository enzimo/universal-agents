"""Late and repeated questions through real JetStream (protocol 1) and gateway persistence."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from assistant_gateway.channel_bridge import ChannelBridge
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.translation import ChannelInboundMessage
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from datetime import timedelta

from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType, TaskQueryReason
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.live import utc_now
from id_generation import new_id
from live_nats_client import LiveNatsClient, resolve_live_transport_settings
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest
from tests.broker_access_support import broker_people_store
from tests.live_protocol1_work_support import (
    delete_live_protocol1_streams,
    ensure_live_protocol1_streams,
    start_live_agent_protocol1_work,
    start_live_gateway_protocol1_work,
    start_live_team_services_custody,
)


def _seed_open_task(custody_repo, *, team_id: str, manager_id: str, task_id: str, person_id: str, conversation_id: str, delivery_ref: str) -> None:
    now = utc_now()
    person_ref = broker_people_store().register(team_id, person_id, roles=("member",)).person_ref
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=team_id,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=manager_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token={"token_id": f"tok_{task_id}"},
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            copy_expires_at=now + timedelta(hours=1),
            now=now,
        )
    )
    custody_repo.process_claim(
        team_id=team_id,
        task_id=task_id,
        claimant_agent_id=manager_id,
        claimant_runtime_id=f"rt_{manager_id}",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


class _RecordingDeferredInbox:
    def __init__(self, replies: asyncio.Queue[MessageEnvelope]) -> None:
        self._replies = replies

    async def admit_with_replay(self, envelope: MessageEnvelope, *, replay_admission) -> ReplayStatus:
        del replay_admission
        self._replies.put_nowait(envelope)
        return ReplayStatus.NEW


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.live
@pytest.mark.nats
async def test_late_and_repeated_pause_replies_over_nats(tmp_path):
    team_id = new_id("qry")
    config = GatewayInstanceConfig.create(
        instance_name=team_id,
        instance_root=str(tmp_path / "instance"),
        team_id=team_id,
        timezone="UTC",
        manager_agent_id=new_id("manager"),
    )
    ensure_delivery_ref_key(config.layout)
    config.transport = resolve_live_transport_settings()
    config.delivery.quiet_hours.enabled = False
    delivered = asyncio.Queue()

    def make_gateway():
        return UserGateway(
            config,
            output_sink=None,
            event_sink=delivered.put_nowait,
            state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        )

    gateway = make_gateway()
    session = gateway.application.start_new_session()
    delivery_ref = DeliveryRefs.load(config.layout, team_id).ref(session.session_key)
    correlation = new_id("correlation")
    parent = new_id("task")
    gateway._request_service.record(
        correlation_id=correlation,
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Run report",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        owner_canonical_user_id=config.user.canonical_user_id,
        active_task_id=parent,
        run_state="running",
    )
    meta = MessageMeta(
        msg_correlation_id=correlation,
        conversation_id=session.conversation_id,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            delivery_ref=delivery_ref,
            delivery_mode="interactive",
            canonical_user_id=config.user.canonical_user_id,
        ),
    )

    def envelope(content, *, response_meta=meta):
        return MessageEnvelope(
            msg_content=content,
            msg_meta=response_meta,
            msg_header=MessageHeader(
                from_agent_id=config.manager.manager_agent_id,
                to_routing_path=config.manager.response_queue_name,
            ),
        )

    replies: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    fake_lead = SimpleNamespace(
        id=config.manager.manager_agent_id,
        team_id=team_id,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        deferred_inbox=_RecordingDeferredInbox(replies),
        task_manager=None,
        instance_root=str(config.layout.root),
    )

    async with LiveNatsClient(team_id, transport=config.transport) as manager:
        js = manager.adapter._js
        created_streams = await ensure_live_protocol1_streams(
            js, team_id, agent_ids=[config.manager.manager_agent_id]
        )
        custody = await start_live_team_services_custody(
            js=js,
            team_id=team_id,
            storage_settings=StorageSettings(
                backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody1.db"))
            ),
        )
        _seed_open_task(
            custody.custody_repository,
            team_id=team_id,
            manager_id=config.manager.manager_agent_id,
            task_id=parent,
            person_id=config.user.canonical_user_id,
            conversation_id=session.conversation_id,
            delivery_ref=delivery_ref,
        )
        lead_p1 = await start_live_agent_protocol1_work(
            fake_lead, js=js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True
        )
        gw_p1 = None
        await gateway._manager_client.connect()
        gw_p1 = await start_live_gateway_protocol1_work(gateway, js=js, edge_id="web")
        try:
            query = TaskQuery(
                query_type=MessageMetaType.REQUEST,
                parent_task_id=parent,
                message="Budget reached. Reply 1 to continue.",
                query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
            )
            # Deliver without a waiting HTTP/channel request, then restart the gateway.
            await lead_p1.bridge.send_task_question(
                query=query,
                reply_edge="web",
                delivery_ref=delivery_ref,
                task_id=parent,
                conversation_id=session.conversation_id,
            )
            await asyncio.wait_for(delivered.get(), timeout=10)
            await gw_p1.stop()
            await gateway._manager_client.close()
            gateway = make_gateway()
            await gateway._manager_client.connect()
            gw_p1 = await start_live_gateway_protocol1_work(gateway, js=js, edge_id="web")

            for index in range(2):
                replied_message = RepliedMessage(author="assistant", text=f"Earlier scheduled report {index}")
                [pending] = gateway.state_store.list_open_pending_queries(session.session_key)
                assert pending.task_query_id == query.task_query_id
                assert pending.was_shown
                answer = asyncio.create_task(
                    ChannelBridge(gateway.application).handle_inbound(
                        ChannelInboundMessage(
                            channel_name="telegram",
                            user_id="test-user",
                            chat_id="test-chat",
                            session_key=session.session_key,
                            text="1",
                            replied_message=replied_message,
                        )
                    )
                )
                try:
                    reply = await asyncio.wait_for(replies.get(), timeout=10)
                    assert isinstance(reply.msg_content, TaskQuery)
                    assert reply.msg_content.query_type == MessageMetaType.RESPONSE
                    assert reply.msg_content.task_query_id == query.task_query_id
                    assert reply.msg_content.parent_task_id == parent
                    assert reply.msg_content.message == "1"
                    assert reply.msg_content.replied_message == replied_message
                    if index == 0:
                        query = query.model_copy(
                            update={"task_query_id": new_id("query")}
                        )
                        await lead_p1.bridge.send_task_question(
                            query=query,
                            reply_edge="web",
                            delivery_ref=delivery_ref,
                            task_id=parent,
                            conversation_id=session.conversation_id,
                        )
                    else:
                        await lead_p1.bridge.send_task_result(
                            task=Task(
                                task_id=parent,
                                task_type=MessageMetaType.RESPONSE,
                                answer=TaskAnswer(answer="Finished"),
                            ),
                            reply_edge="web",
                            delivery_ref=delivery_ref,
                            conversation_id=session.conversation_id,
                        )
                    result = await asyncio.wait_for(answer, timeout=10)
                    assert result[0].message_type == (
                        "task_query" if index == 0 else "task"
                    )
                finally:
                    if not answer.done():
                        answer.cancel()
                        await asyncio.gather(answer, return_exceptions=True)
            assert gateway.state_store.list_open_pending_queries(session.session_key) == []
        finally:
            if gw_p1 is not None:
                await gw_p1.stop()
            await lead_p1.stop()
            await custody.stop()
            await gateway._manager_client.close()
            await delete_live_protocol1_streams(js, created_streams)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.live
@pytest.mark.nats
@pytest.mark.parametrize("shared_correlation", [False, True])
async def test_two_questions_in_one_chat_are_answered_in_order_over_nats(tmp_path, shared_correlation):
    """Two requests ask in one chat; a restart keeps both; each answer reaches its own."""

    from assistant_gateway.application.pending_questions import QUESTION_WAITS_IN_LINE_TEXT

    team_id = new_id("qry")
    config = GatewayInstanceConfig.create(
        instance_name=team_id,
        instance_root=str(tmp_path / "instance"),
        team_id=team_id,
        timezone="UTC",
        manager_agent_id=new_id("manager"),
    )
    ensure_delivery_ref_key(config.layout)
    config.transport = resolve_live_transport_settings()
    config.delivery.quiet_hours.enabled = False
    delivered = asyncio.Queue()

    def make_gateway():
        return UserGateway(
            config,
            output_sink=None,
            event_sink=delivered.put_nowait,
            state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        )

    gateway = make_gateway()
    session = gateway.application.start_new_session()
    delivery_ref = DeliveryRefs.load(config.layout, team_id).ref(session.session_key)

    def envelope(content, response_meta):
        return MessageEnvelope(
            msg_content=content,
            msg_meta=response_meta,
            msg_header=MessageHeader(
                from_agent_id=config.manager.manager_agent_id,
                to_routing_path=config.manager.response_queue_name,
            ),
        )

    report = TaskQuery(
        query_type=MessageMetaType.REQUEST,
        parent_task_id=new_id("task"),
        message="Which folder holds the report?",
    )
    trip = TaskQuery(
        query_type=MessageMetaType.REQUEST,
        parent_task_id=new_id("task"),
        message="Which week should the trip be?",
    )
    first_correlation = new_id("correlation")
    asks = {
        report.task_query_id: (first_correlation, report),
        trip.task_query_id: (first_correlation if shared_correlation else new_id("correlation"), trip),
    }
    for idx, (corr_id, q) in enumerate(asks.values()):
        gateway._request_service.record(
            correlation_id=f"{corr_id}_{idx}" if shared_correlation and idx > 0 else corr_id,
            session_key=session.session_key,
            request_kind="interactive",
            request_text=q.message,
            conversation_id=session.conversation_id,
            followup_to_task_id=None,
            owner_canonical_user_id=config.user.canonical_user_id,
            active_task_id=q.parent_task_id,
            run_state=None,
        )

    replies: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
    fake_lead = SimpleNamespace(
        id=config.manager.manager_agent_id,
        team_id=team_id,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        deferred_inbox=_RecordingDeferredInbox(replies),
        task_manager=None,
        instance_root=str(config.layout.root),
    )

    async with LiveNatsClient(team_id, transport=config.transport) as manager:
        js = manager.adapter._js
        created_streams = await ensure_live_protocol1_streams(
            js, team_id, agent_ids=[config.manager.manager_agent_id]
        )
        custody = await start_live_team_services_custody(
            js=js,
            team_id=team_id,
            storage_settings=StorageSettings(
                backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody2.db"))
            ),
        )
        for _corr_id, q in asks.values():
            _seed_open_task(
                custody.custody_repository,
                team_id=team_id,
                manager_id=config.manager.manager_agent_id,
                task_id=q.parent_task_id,
                person_id=config.user.canonical_user_id,
                conversation_id=session.conversation_id,
                delivery_ref=delivery_ref,
            )
        lead_p1 = await start_live_agent_protocol1_work(
            fake_lead, js=js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True
        )
        gw_p1 = None
        await gateway._manager_client.connect()
        gw_p1 = await start_live_gateway_protocol1_work(gateway, js=js, edge_id="web")
        try:
            for _correlation_id, question in asks.values():
                await lead_p1.bridge.send_task_question(
                    query=question,
                    reply_edge="web",
                    delivery_ref=delivery_ref,
                    task_id=question.parent_task_id,
                    conversation_id=session.conversation_id,
                )
            shown = [(await asyncio.wait_for(delivered.get(), timeout=10)).text for _ in range(2)]
            assert shown == [report.message, QUESTION_WAITS_IN_LINE_TEXT]

            await gw_p1.stop()
            await gateway._manager_client.close()
            gateway = make_gateway()
            await gateway._manager_client.connect()
            gw_p1 = await start_live_gateway_protocol1_work(gateway, js=js, edge_id="web")

            waiting = []
            try:
                for text, expected in (("The shared reports folder", report), ("The second week of June", trip)):
                    answer = asyncio.create_task(
                        ChannelBridge(gateway.application).handle_inbound(
                            ChannelInboundMessage(
                                channel_name="telegram",
                                user_id="100200300",
                                chat_id="100200300",
                                session_key=session.session_key,
                                text=text,
                            )
                        )
                    )
                    waiting.append((answer, expected, text))
                    reply = await asyncio.wait_for(replies.get(), timeout=10)
                    assert reply.msg_content.query_type == MessageMetaType.RESPONSE
                    assert reply.msg_content.task_query_id == expected.task_query_id
                    assert reply.msg_content.message == text
                    if expected is report:
                        # The next question is shown once the first is answered.
                        next_shown = await asyncio.wait_for(delivered.get(), timeout=10)
                        assert next_shown.text == trip.message
                # The tasks finish in the opposite order to the questions.
                # A shared correlation must not give either answer the
                # sibling task's final reply.
                for answer, expected, text in reversed(waiting):
                    await lead_p1.bridge.send_task_result(
                        task=Task(
                            task_id=expected.parent_task_id,
                            task_type=MessageMetaType.RESPONSE,
                            answer=TaskAnswer(answer=f"Done: {text}"),
                        ),
                        reply_edge="web",
                        delivery_ref=delivery_ref,
                        conversation_id=session.conversation_id,
                    )
                    result = await asyncio.wait_for(answer, timeout=10)
                    assert result[0].text == f"Done: {text}"
                    if expected is trip:
                        assert not waiting[0][0].done()
            finally:
                for answer, _, _ in waiting:
                    answer.cancel()
                await asyncio.gather(*(answer for answer, _, _ in waiting), return_exceptions=True)
            assert gateway.state_store.list_open_pending_queries(session.session_key) == []
        finally:
            if gw_p1 is not None:
                await gw_p1.stop()
            await lead_p1.stop()
            await custody.stop()
            await gateway._manager_client.close()
            await delete_live_protocol1_streams(js, created_streams)
