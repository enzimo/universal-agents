"""A rejected request must reach the requester without needing a model turn."""

from datetime import datetime, timedelta, timezone
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from test_turn_action_outbox import _make_agent


from tests.protocol1_work_support import attach_agent_protocol1_work

ALICE_DELIVERY_REF = "dr_" + "A" * 43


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
                canonical_user_id="alice", delivery_ref=ALICE_DELIVERY_REF
            ),
        ),
    )


def _protocol1_task_request_delivery(
    agent,
    *,
    task_id: str,
    token_dict: dict,
    conversation_id: str | None = None,
    stored_at: datetime | None = None,
    message_id: str = "msg_p1_admission",
    parallel_thread: bool = False,
):
    import json

    from custom_messages.wire.frame import (
        ReplayKey,
        VerifiedAuthority,
        VerifiedFrame,
        frame_digest,
    )
    from custom_messages.wire.models import AuthorityToken, Frame
    from custom_transport.protocol1.durable_outbox import sign_durable_frame
    from custom_transport.protocol1.durable_receiver import DurableDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission
    from tests.broker_access_support import broker_gateway_identity

    _ = message_id
    now = stored_at or datetime.now(timezone.utc)
    gw_identity = broker_gateway_identity(agent.team_id)
    signed = sign_durable_frame(
        identity=gw_identity,
        kind="task.request",
        team=agent.team_id,
        body={
            "task_id": task_id,
            "instructions": "Run this.",
            "work": {
                "origin": "person_request",
                "topology": "hub_and_spoke",
                "root_task_id": task_id,
                "reply_to": {"target": "edge", "id": "web"},
                "delivery_ref": ALICE_DELIVERY_REF,
                "delivery_mode": "interactive",
                "parallel_thread": parallel_thread,
                **({"conversation_id": conversation_id} if conversation_id else {}),
            },
        },
        audience={
            "installation": gw_identity.installation,
            "team": agent.team_id,
            "target": "agent",
            "id": agent.id,
        },
        authority=token_dict,
        issued_at=now,
    )
    raw = json.loads(signed.frame_bytes.decode("utf-8"))
    frame = Frame.model_validate(raw)
    parsed_token = AuthorityToken.model_validate(token_dict)
    verified = VerifiedFrame(
        frame=frame,
        body=raw["body"],
        certificate=gw_identity.certificate,
        session=None,
        authority=VerifiedAuthority(
            token=parsed_token,
            certificate=gw_identity.certificate,
        ),
        replay_key=ReplayKey(
            installation=frame.issuer.installation,
            runtime=frame.issuer.runtime,
            membership_epoch=int(frame.issuer.membership_epoch),
            message_id=frame.message_id,
        ),
        frame_digest=frame_digest(raw),
        raw=raw,
    )
    admission = ReplayAdmission.from_verified(
        f"agent:{agent.team_id}:{agent.id}",
        verified,
        now=now,
    )
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )


def _protocol1_bridge_for_agent(agent, *, person_id: str | None = None, person_ref: str | None = None):
    from custom_agents.pending_work_runtime import schedule_pending_work
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge

    fake_host = SimpleNamespace(
        team=agent.team_id,
        profile=SimpleNamespace(runtime="host-test"),
        host=None,
    )
    bridge = build_agent_protocol1_work_bridge(
        agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: schedule_pending_work(agent),
        emit_claim_on_admit=False,
    )
    if person_id is not None and person_ref is not None:
        bridge._person_resolver = lambda ref: person_id if ref == person_ref else None
    return bridge


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True], ids=["busy", "paused"])
async def test_new_thread_is_visible_and_durable_before_the_active_turn_finishes(
    tmp_path, monkeypatch, paused,
):
    from custom_agents.manager_control_runtime import _runtime_work_roots
    from custom_agents.pending_work_runtime import close_pending_work
    from storage.protocol1_replay_ledger import ReplayStatus
    from tests.broker_access_support import signed_task_token
    from tests.change_approval_support import use_signed_contexts

    use_signed_contexts(monkeypatch)
    agent = _make_agent(tmp_path)
    agent.paused = paused
    monkeypatch.setattr(agent, "_refresh_self_agent_state", AsyncMock())
    from access_control.ownership import request_context_id

    token = signed_task_token(
        "alice",
        team_id=agent.team_id,
        roles=("member",),
        root_task_id="new-thread",
        request_id=request_context_id(
            Task(task_id="new-thread", task_type=MessageMetaType.REQUEST, problem_statement="Run this.")
        ),
    )
    token_dict = token.model_dump(mode="json", exclude_none=True)
    bridge = _protocol1_bridge_for_agent(agent, person_id="alice", person_ref=token.person)
    delivery = _protocol1_task_request_delivery(
        agent,
        task_id="new-thread",
        token_dict=token_dict,
    )
    try:
        async with agent._execution_lanes.hold():
            status = await asyncio.wait_for(bridge._handle_task_request(delivery), 5)
            assert status is ReplayStatus.NEW
            roots = await _runtime_work_roots(agent, "alice")
            assert [root.task.task_id for root in roots] == ["new-thread"]
            assert not await _runtime_work_roots(agent, "someone_else")
            assert not agent.deferred_inbox.messages
            assert agent.task_manager.current_task_id is None
            assert list(agent.task_manager.task_state.task_queue) == ["new-thread"]
            assert agent.task_manager.runtime_state_store.load_task_runtime_by_owner(agent.id)
            # Redelivery must not create another queue entry while execution waits.
            dup_status = await asyncio.wait_for(bridge._handle_task_request(delivery), 5)
            assert dup_status is ReplayStatus.DUPLICATE
            assert list(agent.task_manager.task_state.task_queue) == ["new-thread"]
    finally:
        await close_pending_work(agent)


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
async def test_waiting_tasks_warn_at_90_percent_once_and_rearm_after_recovery(tmp_path):
    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=50
    )
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)
    for index in range(44):
        assert manager.add_task(*_request(f"waiting_{index}"), owner_person_id=None)
        manager.update_main_task_state(
            f"waiting_{index}",
            ProgressState.WAITING,
            datetime.now(timezone.utc).isoformat(),
        )
    await check_queue_pressure(agent)
    assert p1.js.person_notifies() == []
    assert manager.add_task(*_request("threshold"), owner_person_id=None)
    await asyncio.gather(check_queue_pressure(agent), check_queue_pressure(agent))
    agent.team_comms.send_message.assert_not_awaited()
    [warning] = p1.js.person_notifies()
    assert "45 of 50" in warning.body["text"]
    assert "44 waiting" in warning.body["text"]
    assert warning.body["recipient"] == {"type": "person", "delivery_ref": ALICE_DELIVERY_REF}
    assert warning.body.get("task_id") is None
    assert manager.get_tracked_top_level_task_count() == 45
    manager.remove_task("threshold")
    await check_queue_pressure(agent)
    assert manager.add_task(*_request("threshold_again"), owner_person_id=None)
    await check_queue_pressure(agent)
    assert len(p1.js.person_notifies()) == 2


@pytest.mark.asyncio
async def test_admission_capacity_race_reports_rejection(tmp_path, monkeypatch):
    from custom_agents.conversation_store import ConversationStore

    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=1
    )
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)
    agent._conversation_store = ConversationStore(
        db_path=str(tmp_path / "conversations.db"), artifacts_dir=tmp_path / "conversation_artifacts"
    )
    add_task = manager.add_task

    def racing_add(*args, **kwargs):
        assert add_task(*_request("competing"), owner_person_id=None)
        return add_task(*args, **kwargs)

    monkeypatch.setattr(manager, "add_task", racing_add)
    await task_message_runtime._handle_task_request(agent, *_request("rejected"))
    agent.team_comms.send_message.assert_not_awaited()
    [response] = p1.js.task_results()
    assert response.body["task_id"] == "rejected"
    outcome = response.body["outcome"]
    result_text = (outcome.get("failure") or {}).get("message") or (outcome.get("answer") or {}).get("text") or ""
    assert "not queued" in result_text
    assert manager.get_task_info("rejected") is None
    assert (
        agent._conversation_store.get_turn_by_task_id("rejected")["task_status"]
        == "failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["test_user", "another_user"])
async def test_internal_review_backlog_uses_only_its_owners_configured_notification_route(
    tmp_path, owner
):
    from test_notify_user_tool import _write_config

    path = _write_config(tmp_path)
    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=1
    )
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)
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
    agent.team_comms.send_message.assert_not_awaited()
    if owner == "another_user":
        assert p1.js.person_notifies() == []
        assert not agent._queue_pressure_notifications.notified_owners
        return
    [notice] = p1.js.person_notifies()
    assert notice.body["recipient"]["type"] == "person"
    assert notice.body["recipient"]["delivery_ref"].startswith("dr_")
    assert notice.body.get("conversation_id") is None
    assert notice.body.get("task_id") is None


@pytest.mark.asyncio
async def test_decision_52_admission_accepts_token_valid_at_stored_at_even_when_expired_now(
    tmp_path, monkeypatch
):
    """F10 (EA-2): real on_nats_delivery -> _handle_task_request admits a queued task whose
    token was valid at JetStream stored_at even though it has already expired at arrival time."""
    from custom_agents.pending_work_runtime import close_pending_work
    from custom_transport.protocol1.authority_tokens import root_task_token
    from storage.protocol1_replay_ledger import ReplayStatus
    from tests.broker_access_support import broker_gateway_identity, broker_people_store
    from tests.change_approval_support import use_signed_contexts

    use_signed_contexts(monkeypatch)
    agent = _make_agent(tmp_path)
    agent.paused = True
    monkeypatch.setattr(agent, "_refresh_self_agent_state", AsyncMock())

    person = broker_people_store().register(agent.team_id, "alice", roles=("member",))
    # Seed a conversation owned by alice so admission also exercises ownership verification.
    agent._conversation_store.ensure_thread(
        conversation_id="conv_d52_ok",
        team_id=agent.team_id,
        owner_agent_id=agent.id,
        owner_agent_name=agent.name,
        requester_name="alice",
        requester_id="alice",
        root_task_id="task_d52_seed_ok",
        owner_canonical_user_id="alice",
    )

    now = datetime.now(timezone.utc)
    # Valid from now-4m to now-3m -> EXPIRED now (past 30s clock skew), VALID at now-3m30s.
    issued = now - timedelta(minutes=4)
    stored_at = now - timedelta(minutes=3, seconds=30)

    from access_control.ownership import request_context_id

    task_id = "task_d52_valid_at_store"
    token_dict = root_task_token(
        broker_gateway_identity(agent.team_id),
        team=agent.team_id,
        root_task_id=task_id,
        request_id=request_context_id(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run this."),
            conversation_id="conv_d52_ok",
        ),
        person_ref=person.person_ref,
        issued=issued,
        lifetime_seconds=60,
    )
    bridge = _protocol1_bridge_for_agent(agent, person_id="alice", person_ref=person.person_ref)
    delivery = _protocol1_task_request_delivery(
        agent,
        task_id=task_id,
        token_dict=token_dict,
        conversation_id="conv_d52_ok",
        stored_at=stored_at,
        message_id="msg_d52_ok",
    )
    try:
        async with agent._execution_lanes.hold():
            status = await asyncio.wait_for(bridge._handle_task_request(delivery), 5)
            assert status is ReplayStatus.NEW
            info = agent.task_manager.get_task_info(task_id)
            assert info is not None, "task whose token was valid at stored_at must be admitted"
            assert info.owner_person_id == "alice"
            assert task_id in agent.task_manager.task_state.task_queue
    finally:
        await close_pending_work(agent)


@pytest.mark.asyncio
async def test_decision_52_admission_refuses_token_already_expired_at_stored_at(
    tmp_path, monkeypatch
):
    """F10 (EA-2): real protocol 1 bridge -> _handle_task_request refuses a queued task whose
    token had already expired before JetStream stored_at."""
    from custom_agents.pending_work_runtime import close_pending_work
    from custom_transport.protocol1.authority_tokens import root_task_token
    from tests.broker_access_support import broker_gateway_identity, broker_people_store
    from tests.change_approval_support import use_signed_contexts

    use_signed_contexts(monkeypatch)
    agent = _make_agent(tmp_path)
    agent.paused = True
    monkeypatch.setattr(agent, "_refresh_self_agent_state", AsyncMock())

    person = broker_people_store().register(agent.team_id, "alice", roles=("member",))
    agent._conversation_store.ensure_thread(
        conversation_id="conv_d52_expired",
        team_id=agent.team_id,
        owner_agent_id=agent.id,
        owner_agent_name=agent.name,
        requester_name="alice",
        requester_id="alice",
        root_task_id="task_d52_seed_expired",
        owner_canonical_user_id="alice",
    )

    now = datetime.now(timezone.utc)
    # Valid from now-4m to now-3m -> ALREADY EXPIRED at stored_at = now-1m (past 30s clock skew).
    issued = now - timedelta(minutes=4)
    stored_at = now - timedelta(minutes=1)

    from access_control.ownership import request_context_id
    from custom_transport.protocol1.durable_receiver import DeliveryRefused

    task_id = "task_d52_expired_at_store"
    token_dict = root_task_token(
        broker_gateway_identity(agent.team_id),
        team=agent.team_id,
        root_task_id=task_id,
        request_id=request_context_id(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run this."),
            conversation_id="conv_d52_expired",
        ),
        person_ref=person.person_ref,
        issued=issued,
        lifetime_seconds=60,
    )
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)
    bridge = _protocol1_bridge_for_agent(agent, person_id="alice", person_ref=person.person_ref)
    delivery = _protocol1_task_request_delivery(
        agent,
        task_id=task_id,
        token_dict=token_dict,
        conversation_id="conv_d52_expired",
        stored_at=stored_at,
        message_id="msg_d52_expired",
    )
    try:
        async with agent._execution_lanes.hold():
            with pytest.raises(DeliveryRefused) as exc_info:
                await asyncio.wait_for(bridge._handle_task_request(delivery), 5)
            assert exc_info.value.reason == "edge_not_allowed"
            assert exc_info.value.task_id == task_id
            # Token was expired at stored_at -> strictly refused via DeliveryRefused
            # (never downgraded to owner_person_id=None and never emitting a non-holder task.result).
            assert agent.task_manager.get_task_info(task_id) is None
            assert task_id not in agent.task_manager.task_state.task_queue
            agent.team_comms.send_message.assert_not_awaited()
            assert p1.js.task_results() == []
    finally:
        await close_pending_work(agent)


@pytest.mark.asyncio
async def test_c56_queue_pressure_and_safety_notices_skip_missing_delivery_ref_without_starving_other_owners(
    tmp_path,
):
    """C56: a task lacking delivery_ref with missing default-delivery-ref.json must not raise over
    AgentProtocol1WorkBridge or starve queue-pressure/safety notices for other owners."""
    from unittest.mock import AsyncMock as _AsyncMock

    from assistant_gateway.config import GatewayInstanceConfig
    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
    from custom_agents.task_queue_safety import QUEUE_NOTICE_EVENT

    config = GatewayInstanceConfig.create(
        instance_name="c56-queue",
        instance_root=str(tmp_path / "inst"),
        team_id="test_team",
        timezone="UTC",
    )
    config.user.canonical_user_id = "legacy_owner"
    config.manager.response_queue_name = "test_team_gateway_response"
    config_path = config.save()
    # Deliberately do NOT write runtime/default-delivery-ref.json.

    manager = TaskManager(db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=2)
    manager.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.instance_config_path = str(config_path)
    agent._protocol1_default_edge = "web"
    bridge = _protocol1_bridge_for_agent(agent)
    sent_notifies: list[dict] = []

    async def _capture_notify(**kwargs):
        # Exercise the real build_person_notify_body guard that raises ValueError on empty delivery_ref.
        from custom_agents.protocol1_work import build_person_notify_body

        body = build_person_notify_body(
            notification=kwargs["notification"],
            delivery_ref=kwargs.get("delivery_ref"),
            for_administrators=bool(kwargs.get("for_administrators", False)),
            conversation_id=kwargs.get("conversation_id"),
        )
        sent_notifies.append(body)
        return None

    bridge.send_person_notify = _AsyncMock(side_effect=_capture_notify)  # type: ignore[method-assign]
    agent._protocol1_work_bridge = bridge

    # Task 1: legacy_owner has NO delivery_ref and no default-delivery-ref.json.
    legacy_task = Task(task_id="legacy_task", task_type=MessageMetaType.REQUEST, problem_statement="Old")
    assert manager.add_task(
        legacy_task,
        MessageHeader(from_agent_id="gateway", response_routing_key="test_team_gateway_response"),
        MessageMeta(
            msg_correlation_id="corr_legacy",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="legacy_owner", delivery_ref=None),
        ),
        owner_person_id="legacy_owner",
    )
    # Task 2: alice HAS a valid delivery_ref and triggers both safety notice and >=90% queue warning.
    alice_task, alice_header, alice_meta = _request("alice_task")
    assert manager.add_task(alice_task, alice_header, alice_meta, owner_person_id="alice")

    # Trigger safety notices on both tasks (requeued while waiting on blocker).
    now_iso = datetime.now(timezone.utc).isoformat()
    for tid in ("legacy_task", "alice_task"):
        manager.update_main_task_state(tid, ProgressState.WAITING, now_iso)
        record_human_interaction_blocker(manager, tid, {"kind": "access_request", "access_request_id": f"req_{tid}"})
        manager.task_state.task_queue.appendleft(tid)

    await check_queue_pressure(agent)

    # Alice received both her safety notice and her near-capacity warning; legacy_owner was skipped cleanly.
    reasons = [item["reason"]["code"] for item in sent_notifies]
    assert "task_queue_safety" in reasons
    assert "task_queue_near_capacity" in reasons
    assert all(item["recipient"] == {"type": "person", "delivery_ref": ALICE_DELIVERY_REF} for item in sent_notifies)
    assert "alice" in agent._queue_pressure_notifications.notified_owners
    assert "legacy_owner" not in agent._queue_pressure_notifications.notified_owners
    alice_history = manager.get_task_info("alice_task").task.execution_history
    assert any((entry.details or {}).get("event") == QUEUE_NOTICE_EVENT for entry in alice_history)
