"""A gateway command queued before an in-place upgrade gets an answer (plan 13B.10 and 13B.12).

Phase 2 moved people's memory commands from a durable ``ManagerMemoryCommand``, and the
Web Chat Knowledge page's from a ``ManagerKnowledgeCommand``, in the team lead's control
queue to protocol 1 request/reply at the team services. Before this
change a command a 0.9 gateway queued just before the upgrade could not be read by the
0.10 lead: it was redelivered, set aside as a dead letter, and the person never heard
back. Now the lead reads it as a ``RetiredGatewayCommand`` and tells the person, in the
chat the command came from, that it was not carried out.

``tests/fixtures/upgrade/0.9-manager-memory-command.json`` is the envelope exactly as the
v0.9.11 gateway serialized a ``/coremem`` create (dumped with that release's own models),
so these tests do not depend on the deleted class. Only the signed task context is added
at test time, since a signature expires.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest

from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_agents.deferred_message_runtime import requires_execution_slot
from custom_agents.strands_agent import UniversalAgent
from custom_messages.contracts.control_v1 import (
    RETIRED_GATEWAY_COMMAND_NAMES,
    RetiredGatewayCommand,
    RetiredGatewayCommandClass,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import GATEWAY_MANAGER_CONTROL_TYPES, MessageEnvelope
from custom_messages.enums import RequesterType
from custom_messages.transport_codec import decode_envelope, encode_envelope
from custom_tools.providers.communication import send_message
from storage.pinned_memory_repository import create_pinned_memory_repository
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_scheduler_token,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import set_agent_ref
from tests.test_gateway_phase1 import _build_test_config, _CaptureGatewayManagerTransport
from tests.test_nats_pull_delivery import _adapter, _decode, _JsMessage

FIXTURE = Path(__file__).parent / "fixtures" / "upgrade" / "0.9-manager-memory-command.json"
# A Web Chat Knowledge page note as the v0.9.11 gateway serialized it (dumped with that release's models).
KNOWLEDGE_FIXTURE = Path(__file__).parent / "fixtures" / "upgrade" / "0.9-manager-knowledge-command.json"
# Topic command serialized with v0.9.11's own ManagerTopicCommand model.
TOPIC_FIXTURE = Path(__file__).parent / "fixtures" / "upgrade" / "0.9-manager-topic-command.json"
# Pause command serialized with v0.9.11's ManagerScheduleCommand model.
SCHEDULE_FIXTURE = Path(__file__).parent / "fixtures" / "upgrade" / "0.9-manager-schedule-command.json"
PERSON = "Owner"
LEAD_ID = "manager_1234"
REFUSAL = "Your memory command was sent before the team was upgraded, so nothing was changed. Please send it again."


@pytest.fixture(autouse=True)
def _gateway_key(monkeypatch: pytest.MonkeyPatch):
    """The lead takes the command's person only from a gateway-signed authority token."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


class _Comms:
    """The lead's sends: (routing key, envelope), encoded and read back as the wire carries them."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, MessageEnvelope]] = []

    async def send_message(self, *, message: MessageEnvelope, routing_key: str) -> None:
        self.sent.append((routing_key, decode_envelope(encode_envelope(message))))


@pytest.fixture
def world(tmp_path: Path) -> SimpleNamespace:
    from custom_transport.protocol1.delivery_refs import (
        default_target_session_key,
        ensure_delivery_ref_key,
        write_owner_default_delivery_ref,
    )

    config = _build_test_config(tmp_path)
    config.user.canonical_user_id = PERSON
    config.delivery.quiet_hours.enabled = False
    config_path = config.save()
    ensure_delivery_ref_key(config.layout)
    proactive_key = default_target_session_key(
        proactive_base_session_key=config.heartbeat.session_key,
        interactive_default_session_key=config.user.default_session_key,
    )
    expected_default_ref = write_owner_default_delivery_ref(
        config.layout,
        team_id=config.manager.team_id,
        owner_canonical_user_id=PERSON,
        default_session_key=proactive_key,
    )
    from tests.protocol1_work_support import attach_agent_protocol1_work

    lead = SimpleNamespace(
        id=LEAD_ID,
        name="TeamLead",
        is_team_lead=True,
        team_id=config.gateway.team_id,
        instance_config_path=str(config_path),
        team_comms=_Comms(),
        _pinned_memory_repository=create_pinned_memory_repository(config.manager_storage_settings),
        _logger=logging.getLogger("test.retired_gateway_commands"),
    )
    p1 = attach_agent_protocol1_work(lead, tmp_path=tmp_path)
    return SimpleNamespace(
        config=config,
        config_path=config_path,
        proactive_key=proactive_key,
        expected_default_ref=expected_default_ref,
        lead=lead,
        p1=p1,
        tmp_path=tmp_path,
    )


def _queued_0_9_command(
    world: SimpleNamespace,
    *,
    signed: Any = "gateway",
    command_type: str = "request",
    claimed_person: str = PERSON,
    fixture: Path = FIXTURE,
) -> bytes:
    """The 0.9 gateway's bytes for this instance, as they wait in the lead's control queue."""

    document = json.loads(fixture.read_text())
    gateway_route = world.config.manager.response_queue_name
    document["msg_header"].update(
        from_agent_id=gateway_route, response_routing_key=gateway_route, to_routing_path=LEAD_ID
    )
    document["msg_content"]["command_type"] = command_type
    context = document["msg_meta"]["gateway_context"]
    context["canonical_user_id"] = claimed_person
    if signed == "gateway":
        signed = signed_task_token(PERSON, team_id=world.lead.team_id, roles=("owner",))
    context["task_context"] = (
        None
        if signed is None
        else (signed if isinstance(signed, dict) else signed.model_dump(mode="json"))
    )
    return json.dumps(document).encode()


async def _lead_handles(world: SimpleNamespace, payload: bytes) -> MessageEnvelope:
    """Decode on the lead's last allowed delivery, the way its transport does, then dispatch."""

    message = _JsMessage("queued_before_upgrade", data=payload, delivered=5, subject="team_test.agent.manager_1234.control")
    delivery = await _decode(_adapter(), message, max_deliver=5)
    assert delivery is not None, "the 0.10 lead must read a 0.9 gateway's memory command"
    assert message.nak_delays == [] and not message.terminated, "it is neither given back nor set aside"
    envelope = delivery.envelope
    await UniversalAgent._dispatch_message(
        world.lead,
        msg_header=envelope.msg_header,
        msg_content=envelope.msg_content,
        msg_meta=envelope.msg_meta,
    )
    return envelope


def _memory_unchanged(world: SimpleNamespace) -> bool:
    """No team or personal fact exists: the command (a ``/coremem`` create) was not carried out."""

    return world.lead._pinned_memory_repository.list_unexpired_facts() == []


@pytest.mark.asyncio
async def test_a_memory_command_queued_before_the_upgrade_is_answered_in_the_persons_chat(world, caplog) -> None:
    delivered: list[Any] = []
    gateway = UserGateway(
        world.config,
        output_sink=None,
        event_sink=delivered.append,
        state_store=GatewayStateStore(str(world.tmp_path / "gateway.db")),
        manager_transport=_CaptureGatewayManagerTransport(),
    )

    with caplog.at_level(logging.INFO, logger="test.retired_gateway_commands"):
        envelope = await _lead_handles(world, _queued_0_9_command(world))

    command = envelope.msg_content
    assert isinstance(command, RetiredGatewayCommand)
    assert (command.message_class, command.command_id) == ("ManagerMemoryCommand", "manager_memory_0f3c2a9b")
    # Answered at once, also while the lead is busy or paused, like other gateway controls.
    assert requires_execution_slot(envelope) is False
    assert RetiredGatewayCommand in GATEWAY_MANAGER_CONTROL_TYPES

    assert world.lead.team_comms.sent == []
    [sent] = world.p1.js.person_notifies()
    assert sent.body["text"] == f"Your memory command was not carried out\n\n{REFUSAL}"
    assert sent.body["reason"] == {"source": "agent", "note": "retired_gateway_command"}
    assert sent.body["notice_id"] == "retired_gateway_command:manager_memory_0f3c2a9b"
    assert sent.body["recipient"] == {"type": "person", "delivery_ref": world.expected_default_ref}
    assert sent.headers["Nats-Msg-Id"].startswith("person.notify:")
    assert _memory_unchanged(world)
    answered = next(r.getMessage() for r in caplog.records if "event=retired_gateway_command_answered" in r.getMessage())
    assert "command_class=ManagerMemoryCommand" in answered
    assert "command_id=manager_memory_0f3c2a9b" in answered and f"person_id={PERSON}" in answered

    # The restarted 0.10 gateway resolves the opaque delivery_ref from its own records and shows the notice.
    notice = MessageEnvelope(
        msg_content=UserNotification(text=sent.body["text"], reason="retired_gateway_command"),
        msg_header=envelope.msg_header.model_copy(
            update={"from_agent_id": LEAD_ID, "idempotency_key": "retired_gateway_command:manager_memory_0f3c2a9b"}
        ),
        msg_meta=envelope.msg_meta.model_copy(
            update={
                "requester_type": RequesterType.AGENT_REQUESTER,
                "gateway_context": envelope.msg_meta.gateway_context.model_copy(
                    update={"delivery_ref": world.expected_default_ref, "delivery_mode": "autonomous"}
                ),
            }
        ),
    )
    await gateway._manager_client.handle_response(notice)

    (event,) = delivered
    assert event.text == sent.body["text"]
    assert (event.channel_name, event.session_key) == ("cli", world.proactive_key)


@pytest.mark.asyncio
async def test_a_knowledge_page_request_queued_before_the_upgrade_is_answered_in_the_persons_web_chat(
    world, caplog
) -> None:
    with caplog.at_level(logging.INFO, logger="test.retired_gateway_commands"):
        envelope = await _lead_handles(world, _queued_0_9_command(world, fixture=KNOWLEDGE_FIXTURE))

    command = envelope.msg_content
    assert isinstance(command, RetiredGatewayCommand)
    assert (command.message_class, command.command_id) == ("ManagerKnowledgeCommand", "mgr_knowledge_5d2e7a41")
    assert world.lead.team_comms.sent == []
    [sent] = world.p1.js.person_notifies()
    assert sent.body["text"] == (
        "Your Knowledge page request was not carried out\n\nYour Knowledge page request was sent before the team "
        "was upgraded, so nothing was changed. Please send it again."
    )
    assert sent.body["recipient"] == {"type": "person", "delivery_ref": world.expected_default_ref}
    assert sent.headers["Nats-Msg-Id"].startswith("person.notify:")
    answered = next(r.getMessage() for r in caplog.records if "event=retired_gateway_command_answered" in r.getMessage())
    assert "command_class=ManagerKnowledgeCommand" in answered


@pytest.mark.asyncio
async def test_a_topic_command_queued_before_the_upgrade_is_answered(world) -> None:
    envelope = await _lead_handles(world, _queued_0_9_command(world, fixture=TOPIC_FIXTURE))
    assert isinstance(envelope.msg_content, RetiredGatewayCommand)
    assert envelope.msg_content.message_class == "ManagerTopicCommand"
    assert requires_execution_slot(envelope) is False
    assert world.lead.team_comms.sent == []
    [sent] = world.p1.js.person_notifies()
    assert sent.body["text"] == (
        "Your topic command was not carried out\n\nYour topic command was sent before the team was upgraded, "
        "so nothing was changed. Please send it again."
    )
    assert sent.headers["Nats-Msg-Id"].startswith("person.notify:")


@pytest.mark.asyncio
async def test_a_schedule_command_queued_before_the_upgrade_is_answered_without_changing_a_schedule(world) -> None:
    envelope = await _lead_handles(world, _queued_0_9_command(world, fixture=SCHEDULE_FIXTURE))
    assert isinstance(envelope.msg_content, RetiredGatewayCommand)
    assert envelope.msg_content.message_class == "ManagerScheduleCommand"
    assert requires_execution_slot(envelope) is False
    assert world.lead.team_comms.sent == []
    [sent] = world.p1.js.person_notifies()
    assert sent.body["text"] == (
        "Your schedule command was not carried out\n\nYour schedule command was sent before the team was upgraded, "
        "so nothing was changed. Please send it again."
    )
    assert sent.headers["Nats-Msg-Id"].startswith("person.notify:")


@pytest.mark.asyncio
async def test_a_redelivered_command_sends_the_same_notice(world) -> None:
    """A lead that stops before acknowledging handles it again; the notice keeps its idempotency key."""

    payload = _queued_0_9_command(world)
    await _lead_handles(world, payload)
    await _lead_handles(world, payload)

    assert world.lead.team_comms.sent == []
    notifies = world.p1.js.person_notifies()
    assert len(notifies) == 2
    keys = {frame.headers["Nats-Msg-Id"] for frame in notifies}
    assert len(keys) == 1
    assert next(iter(keys)).startswith("person.notify:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "event", "reason"),
    [
        ("response", "retired_gateway_command_response_ignored", None),
        ("unsigned", "retired_gateway_command_unanswered", "unsigned_sender"),
        ("scheduler_signed", "retired_gateway_command_unanswered", "sender_not_gateway"),
        ("names_another_person", "retired_gateway_command_unanswered", "person_mismatch"),
        ("not_team_lead", "retired_gateway_command_unanswered", "not_team_lead"),
        ("no_chat_route", "retired_gateway_command_unanswered", "no_chat_route"),
    ],
)
async def test_a_retired_command_that_cannot_be_answered_tells_nobody(
    world, monkeypatch, caplog, case: str, event: str, reason: str | None
) -> None:
    payload_fields: dict[str, Any] = {}
    if case == "response":
        payload_fields["command_type"] = "response"
    elif case == "unsigned":
        payload_fields["signed"] = None
    elif case == "scheduler_signed":
        payload_fields["signed"] = signed_scheduler_token(
            PERSON, team_id=world.lead.team_id, roles=("owner",), schedule_id="sched_retired"
        )
    elif case == "names_another_person":
        payload_fields["claimed_person"] = "Someone_else"
    elif case == "not_team_lead":
        world.lead.is_team_lead = False
    payload = _queued_0_9_command(world, **payload_fields)
    if case == "no_chat_route":
        document = json.loads(payload)
        document["msg_header"]["response_routing_key"] = None
        payload = json.dumps(document).encode()
        world.lead.instance_config_path = None

    with caplog.at_level(logging.INFO, logger="test.retired_gateway_commands"):
        await _lead_handles(world, payload)

    assert world.lead.team_comms.sent == []
    assert _memory_unchanged(world)
    line = next(r.getMessage() for r in caplog.records if f"event={event}" in r.getMessage())
    assert "command_class=ManagerMemoryCommand" in line and "command_id=manager_memory_0f3c2a9b" in line
    if reason is not None:
        assert f"reason={reason}" in line


@pytest.mark.asyncio
async def test_a_0_9_leads_late_reply_is_dropped_by_the_gateway_not_set_aside(world, caplog) -> None:
    """A reply the 0.9 lead sent before the upgrade decodes and is dropped like any reply nobody waits for."""

    delivered: list[Any] = []
    gateway = UserGateway(
        world.config,
        output_sink=None,
        event_sink=delivered.append,
        state_store=GatewayStateStore(str(world.tmp_path / "gateway.db")),
        manager_transport=_CaptureGatewayManagerTransport(),
    )
    reply = decode_envelope(_queued_0_9_command(world, command_type="response"))

    with caplog.at_level(logging.WARNING):
        await gateway._manager_client.handle_response(reply)

    assert isinstance(reply.msg_content, RetiredGatewayCommand)
    assert delivered == []
    assert "event=gateway_unmatched_manager_control_response_dropped" in caplog.text


@pytest.mark.asyncio
async def test_agents_cannot_send_a_retired_gateway_command() -> None:
    set_agent_ref(SimpleNamespace(id="worker_1", name="Worker", team_id="team_test"))
    try:
        forged = {
            "msg_content": {"message_class": "ManagerMemoryCommand", "command_id": "forged", "command_type": "request"},
            "msg_meta": {"to_agent_name": "TeamLead", "gateway_context": {"canonical_user_id": PERSON}},
        }
        result = await send_message(json.dumps(forged))
    finally:
        set_agent_ref(None)

    assert "reserved for the authenticated gateway" in result


@pytest.mark.asyncio
async def test_a_0_9_command_carrying_a_legacy_signed_context_is_set_aside_once_per_c07(world) -> None:
    """C07: an old 0.9 message carrying a legacy SignedTaskContextV1 fails decode and is set aside once."""

    now = datetime.now(timezone.utc)
    legacy = {
        "context": {
            "schema_version": 1,
            "context_id": "task_context_legacy_c07",
            "issuer": "gateway",
            "team_id": world.lead.team_id,
            "person_id": PERSON,
            "person_roles": ["owner"],
            "issued_at_utc": now.isoformat(),
            "expires_at_utc": (now + timedelta(days=7)).isoformat(),
        },
        "key_id": "gateway-legacy-c07",
        "signature": "A" * 86,
    }
    payload = _queued_0_9_command(world, signed=legacy)
    message = _JsMessage("legacy_0_9_cmd", data=payload, delivered=1, subject="team_test.agent.manager_1234.control")
    adapter = _adapter()
    set_aside: list[Any] = []

    async def _capture_set_aside(msg: Any, *args: Any, **kwargs: Any) -> bool:
        set_aside.append((msg, args, kwargs))
        return True

    adapter._set_aside = _capture_set_aside  # type: ignore[method-assign]
    delivery = await _decode(adapter, message, max_deliver=5)
    assert delivery is None
    assert message.terminated is True
    assert message.nak_delays == []
    assert len(set_aside) == 1


def test_every_retired_command_has_a_name_people_know() -> None:
    """A family that moves to the team services adds its class and its plain name together."""

    assert set(get_args(RetiredGatewayCommandClass)) == set(RETIRED_GATEWAY_COMMAND_NAMES)


@pytest.mark.asyncio
async def test_c52_0_9_retired_command_protocol1_bridge_round_trip_and_no_route_settle(
    tmp_path: Path, caplog
) -> None:
    """C52: over AgentProtocol1WorkBridge -> GatewayProtocol1WorkBridge, a 0.9 RetiredGatewayCommand
    whose GatewayContext dropped legacy chat fields routes via configured_owner_route's opaque
    delivery_ref when published, and settles cleanly with UNANSWERED_NO_CHAT_ROUTE (never raising
    ValueError in send_person_notify) when no delivery_ref is available."""

    from unittest.mock import AsyncMock

    from assistant_gateway.message_host import GatewayMessageHost
    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_messages.wire.frame import Receiver, verify_frame
    from custom_transport.protocol1.delivery_refs import (
        DeliveryRefs,
        default_target_session_key,
        ensure_delivery_ref_key,
    )
    from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
    from custom_transport.protocol1.durable_receiver import DurableDelivery
    from runtime_settings.instance_layout import InstanceLayout
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
    from tests.test_gateway_protocol1_work import (
        INSTALLATION,
        TEAM,
        _BindOnlyFakeJetStream,
        _FakeClock,
        _setup_gateway_stack,
    )

    config = _build_test_config(tmp_path / "c52_gw")
    config.gateway.team_id = TEAM
    config.manager.team_id = TEAM
    config.user.canonical_user_id = PERSON
    config.delivery.quiet_hours.enabled = False
    config.delivery.default_target.channel_name = "telegram"
    config.delivery.default_target.chat_id = "-100520"
    config_path = config.save()
    ensure_delivery_ref_key(config.layout)

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path / "c52_stack", clock, edge_ids=("web",))
    gw_host = GatewayMessageHost(
        layout=InstanceLayout.at(tmp_path / "c52_gw_host"),
        team=TEAM,
        runtime_id=env["gw_id"].runtime,
        edges={TEAM: ("web",)},
    )
    gw_host.host = SimpleNamespace(identity=env["gw_id"], clock=clock, nc=env["gw_live"].nc)
    gw_host._joined = True
    gw_host._ready.set()

    delivered: list[Any] = []
    runtime = NatsGatewayManagerRuntime.from_gateway_config(config, message_host=gw_host)
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=delivered.append,
        state_store=GatewayStateStore(str(tmp_path / "c52_gw_state.db")),
        manager_runtime=runtime,
    )
    assert gateway.protocol1_work_bridge is not None

    agent_js = _BindOnlyFakeJetStream()
    outbox_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c52_agent.db"))
    )
    agent_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(outbox_storage),
        agent_js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )
    agent_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=agent_outbox,
        replay_ledger=Protocol1ReplayLedger(outbox_storage, receiver_scope=f"agent:{TEAM}:lead"),
        identity_provider=lambda: env["lead_id"],
        on_task_request=AsyncMock(),
        on_task_answer=AsyncMock(),
        clock=clock,
    )
    lead = SimpleNamespace(
        id="lead",
        name="TeamLead",
        is_team_lead=True,
        team_id=TEAM,
        instance_config_path=str(config_path),
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=AssertionError("must use protocol 1 bridge"))),
        _protocol1_work_bridge=agent_bridge,
        _protocol1_default_edge="web",
        _pinned_memory_repository=create_pinned_memory_repository(config.manager_storage_settings),
        _logger=logging.getLogger("test.retired_gateway_commands"),
    )
    p1_world = SimpleNamespace(config=config, lead=lead, tmp_path=tmp_path)

    # 1. With runtime/default-delivery-ref.json present, the 0.9 command falls back to the owner's
    #    opaque default delivery_ref and round-trips through AgentProtocol1WorkBridge -> GatewayProtocol1WorkBridge.
    with caplog.at_level(logging.INFO, logger="test.retired_gateway_commands"):
        await _lead_handles(p1_world, _queued_0_9_command(p1_world))

    assert len(agent_js.published) == 1
    subject, raw_bytes, headers = agent_js.published[-1]
    verified = verify_frame(
        raw_bytes,
        arrived_on=subject,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", env["gw_id"].runtime),
        trust=env["trust"],
        now=clock.now,
        replay=lambda _key: None,
        headers=headers,
        stored_at=clock.now,
    )
    expected_ref = DeliveryRefs.load(config.layout, TEAM).ref(
        default_target_session_key(
            proactive_base_session_key=config.heartbeat.session_key,
            interactive_default_session_key=config.user.default_session_key,
        )
    )
    assert verified.frame.kind == "person.notify"
    assert verified.raw["body"]["recipient"] == {"type": "person", "delivery_ref": expected_ref}
    await gateway.protocol1_work_bridge.handle_edge_delivery(
        DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"gateway:{TEAM}", verified, now=clock.now),
            message=None,
            stored_at=clock.now,
            arrived_on=subject,
        )
    )
    (event,) = delivered
    assert event.text == f"Your memory command was not carried out\n\n{REFUSAL}"
    assert (event.channel_name, event.chat_id) == ("telegram", "-100520")

    # 2. Without runtime/default-delivery-ref.json, request_chat_route returns None so the retired
    #    command settles cleanly with reason=no_chat_route instead of crashing send_person_notify.
    config.layout.default_delivery_ref_path.unlink()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="test.retired_gateway_commands"):
        await _lead_handles(p1_world, _queued_0_9_command(p1_world))
    assert len(agent_js.published) == 1
    unanswered = next(
        r.getMessage() for r in caplog.records if "event=retired_gateway_command_unanswered" in r.getMessage()
    )
    assert "reason=no_chat_route" in unanswered
