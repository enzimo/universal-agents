"""Tests for gateway-side protocol 1 durable work (task.request, task.result, strict delivery_ref, #164, reply_leftovers).

Covers:
- Protocol 1 task.request encoding and contract validation (including parallel_thread from lead ruling,
  root-task authority token, replied_message, zero chat fields on the wire, copy-before-primary).
- #164 lead-change resend: resending the same task_id to a new lead produces a fresh message_id and
  distinct idempotency_key (Nats-Msg-Id), while retrying the same outbox entry republishes unchanged bytes.
- Strict GatewayDeliveryProjection.resolve_protocol1_delivery: resolves delivery_ref strictly from
  gateway sessions / gateway_requests / gateway_scheduled_targets; recovers original_message_id from
  gateway_requests; refuses unknown delivery_ref (never falling back to default_session_key) and
  cross-person / request-session mismatches with delivery.refused back to the sending agent.
- GatewayProtocol1WorkBridge edge receiver feeding GatewayManagerClient: live response_channel wake,
  ReplyLeftovers (setup-incident fix 1: queued messages on a closing wait are never dropped), late
  interactive reply via on_unsolicited, scheduled target delivery, and duplicate replay deduplication.
- All 7 protocol 1 task.result outcome states (completed, partial, failed, cancelled, paused, yielded, rejected).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional

import pytest

from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
    ResolvedProtocol1Delivery,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.pending_questions import GatewayPendingQuestions
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.unsolicited_delivery import (
    GatewayUnsolicitedDeliveryApplication,
    GatewayUnsolicitedDeliverySettings,
)
from assistant_gateway.delivery import GatewayDeliveryPolicy, GatewayQuietHoursPolicy
from assistant_gateway.delivery_receipts import is_receiptable_delivery
from assistant_gateway.domain.request_state import REQUEST_KIND_INTERACTIVE, RUN_STATE_RUNNING
from assistant_gateway.message_host import GatewayMessageHost, prepared_gateway_host
from assistant_gateway.protocol1_work import (
    GatewayDeliveryReceiptDispatch,
    GatewayProtocol1WorkBridge,
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
    TargetWorkerEndedError,
    build_delivery_receipt_body,
    build_task_request_body,
    render_task_result_outcome,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState, RequesterType
from custom_messages.wire.frame import HEADER_KIND, HEADER_MSG_ID, Receiver, verify_frame
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from runtime_settings.instance_layout import InstanceLayout
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
)


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def new_correlation_id(self) -> str:
        self._n += 1
        return f"corr_{self._n}"

    def new_session_key(self) -> str:
        self._n += 1
        return f"sess_{self._n}"

    def new_conversation_id(self) -> str:
        self._n += 1
        return f"conv_{self._n}"


class _EmptyAttachments:
    def resolve(self, _content: object, *, person_id: str | None) -> tuple[Any, ...]:
        _ = person_id
        return ()


def _setup_gateway_stack(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    edge_ids: tuple[str, ...] = ("web",),
    admin_targets_resolver: Any = None,
) -> dict[str, Any]:
    trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    db_path = str(tmp_path / "gateway.db")
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    delivery_service = GatewayDeliveryService(
        repository=state_repo,
        unit_of_work_factory=state_repo,
    )
    request_service = GatewayRequestService(
        repository=state_repo,
        unit_of_work_factory=state_repo,
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="default_sess"),
        sessions=state_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=_EmptyAttachments(),
        delivery_refs=delivery_refs,
    )
    unsolicited: list[MessageEnvelope] = []

    async def on_unsolicited(env: MessageEnvelope) -> None:
        unsolicited.append(env)

    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="test-gw",
            user_display_name="Tester",
            team_id=TEAM,
            manager_named_agent_type="TeamLead",
            response_route="gateway_response",
            initial_manager_id="lead",
            leftover_attempts=2,
            leftover_retry_seconds=0.01,
        ),
        id_generator=_SimpleIdGen(),
        logger=logging.getLogger("test.gateway.p1"),
        on_unsolicited=on_unsolicited,
    )
    js = _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"gateway:{TEAM}:{gw_id.runtime}",
        identity_provider=lambda: gw_id,
        clock=clock,
        partitions=8,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=edge_ids,
        outbox=outbox,
        replay_ledger=replay_ledger,
        projection=projection,
        requests=request_service,
        manager_client=manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=admin_targets_resolver or (lambda: ()),
        clock=clock,
    )
    return {
        "trust": trust,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "gw_live": gw_live,
        "lead_live": lead_live,
        "state_repo": state_repo,
        "outbox_repo": outbox_repo,
        "replay_ledger": replay_ledger,
        "delivery_refs": delivery_refs,
        "delivery_service": delivery_service,
        "request_service": request_service,
        "projection": projection,
        "manager_client": manager_client,
        "unsolicited": unsolicited,
        "js": js,
        "outbox": outbox,
        "bridge": bridge,
    }


def _sign_task_result(
    *,
    lead_id: Any,
    clock: _FakeClock,
    task_id: str,
    delivery_ref: Optional[str],
    conversation_id: Optional[str],
    edge_id: str = "web",
    answer_text: str = "All done!",
    sequence: int = 1,
    outcome: Optional[dict[str, Any]] = None,
) -> Any:
    body: dict[str, Any] = {
        "task_id": task_id,
        "sequence": sequence,
        "outcome": outcome
        or {
            "state": "completed",
            "custody_token": 1,
            "answer": {"form": "text", "text": answer_text},
        },
    }
    if delivery_ref is not None:
        body["delivery_ref"] = delivery_ref
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    return sign_durable_frame(
        identity=lead_id,
        kind="task.result",
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": edge_id},
        issued_at=clock.now,
        agent="lead",
    )


def test_task_request_protocol1_carries_parallel_thread_authority_and_no_chat_fields(tmp_path: Path) -> None:
    """task.request validates under contract 1.0-pre, carries parallel_thread and root-task authority,
    publishes copy-before-primary, and contains zero chat fields on the wire."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]
    trust = env["trust"]

    session_key = "telegram:chat-98765:topic-42"
    dref = delivery_refs.ref(session_key)
    replied = RepliedMessage.bounded(
        author="assistant",
        text="Earlier summary",
        sent_at="2026-10-22T04:00:00Z",
    )

    result = asyncio.run(
        bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id="task_root_parallel_1",
                manager_id="lead",
                instructions="Analyze the quarterly report in parallel.",
                delivery_ref=dref,
                person_ref="p-0123456789abcdef012345",
                request_id="message_context_abc123",
                correlation_id="corr_parallel_1",
                conversation_id="conv_parallel_1",
                follows_task_id="task_prev_0",
                time_zone="Europe/Berlin",
                parallel_thread=True,
                replied_message=replied,
            )
        )
    )
    assert result.published is True
    # Copy-before-primary: UA1_TEAM_WORK copy published first, primary work.agent.lead second.
    assert len(js.published) == 2
    copy_subj, copy_bytes, copy_headers = js.published[0]
    prim_subj, prim_bytes, prim_headers = js.published[1]
    assert copy_subj == f"ua.v1.{TEAM}.gateway-1.work.team"
    assert prim_subj == f"ua.v1.{TEAM}.gateway-1.work.agent.lead"
    assert copy_headers[HEADER_KIND] == "task.request"
    assert prim_headers[HEADER_KIND] == "task.request"

    # Verify primary frame against real contract rules + signature + authority token.
    verified = verify_frame(
        prim_bytes,
        arrived_on=prim_subj,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        trust=trust,
        now=clock.now,
        replay=lambda _key: None,
        headers=prim_headers,
        stored_at=clock.now,
    )
    body = verified.raw["body"]
    assert body["task_id"] == "task_root_parallel_1"
    assert body["work"]["origin"] == "person_request"
    assert body["work"]["reply_to"] == {"target": "edge", "id": "web"}
    assert body["work"]["delivery_ref"] == dref
    assert body["work"]["delivery_mode"] == "interactive"
    assert body["work"]["parallel_thread"] is True
    assert body["work"]["conversation_id"] == "conv_parallel_1"
    assert body["work"]["follows_task_id"] == "task_prev_0"
    assert body["work"]["time_zone"] == "Europe/Berlin"
    assert body["replied_message"]["author"] == "assistant"
    assert body["replied_message"]["text"] == "Earlier summary"
    assert verified.raw["authority"]["person"] == "p-0123456789abcdef012345"
    assert verified.raw["authority"]["bound_to"] == {
        "type": "root_task",
        "id": "task_root_parallel_1",
        "request_id": "message_context_abc123",
    }

    # Zero chat fields on the wire (A2).
    wire_text = prim_bytes.decode("utf-8") + copy_bytes.decode("utf-8")
    for forbidden in ("session_key", "channel_name", "chat_id", "thread_id", "original_message_id", session_key, "chat-98765"):
        assert forbidden not in wire_text


def test_lead_change_resend_uses_distinct_idempotency_key_while_retry_republishes_unchanged(tmp_path: Path) -> None:
    """A6 (#164): Resending the same task_id to a replacement lead gets a fresh message_id and
    distinct Nats-Msg-Id on the new lead's subject; retrying one outbox entry keeps exact bytes."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    outbox: Protocol1DurableOutbox = env["outbox"]
    js: _BindOnlyFakeJetStream = env["js"]

    dref = delivery_refs.ref("web:alice:thread-1")
    first = asyncio.run(
        bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id="task_lead_switch_1",
                manager_id="lead-old",
                instructions="Keep going after lead replacement.",
                delivery_ref=dref,
                person_ref="p-0123456789abcdef012345",
                request_id="task_context_164",
                correlation_id="corr_164",
                conversation_id="conv_164",
            )
        )
    )
    second = asyncio.run(
        bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id="task_lead_switch_1",
                manager_id="lead-new",
                instructions="Keep going after lead replacement.",
                delivery_ref=dref,
                person_ref="p-0123456789abcdef012345",
                request_id="task_context_164",
                correlation_id="corr_164",
                conversation_id="conv_164",
            )
        )
    )
    assert first.published is True
    assert second.published is True
    assert first.entry.message_id != second.entry.message_id
    assert first.entry.primary_idempotency_key != second.entry.primary_idempotency_key
    assert first.entry.primary_subject.endswith(".work.agent.lead-old")
    assert second.entry.primary_subject.endswith(".work.agent.lead-new")

    # Published primary frames have distinct Nats-Msg-Id headers so JetStream does not drop the resend.
    prim1 = js.published[1]
    prim2 = js.published[3]
    assert prim1[2][HEADER_MSG_ID] != prim2[2][HEADER_MSG_ID]

    # Meanwhile, an entry persisted by enqueue keeps identical bytes across publish retries.
    stored = outbox.enqueue(
        kind="task.request",
        team=TEAM,
        body=build_task_request_body(
            task_id="task_retry_same_1",
            instructions="Retry unchanged",
            delivery_ref=dref,
            reply_edge="web",
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead-new"},
    )
    assert stored.primary_frame_text == env["outbox_repo"].get(stored.message_id).primary_frame_text


def test_edge_task_result_wakes_response_channel_recovers_original_message_id_and_deduplicates(tmp_path: Path) -> None:
    """Protocol 1 task.result resolves delivery_ref strictly from gateway records, recovers
    correlation_id and original_message_id from gateway_requests, wakes response_channel, and deduplicates."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    request_service: GatewayRequestService = env["request_service"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    manager_client: GatewayManagerClient = env["manager_client"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    # Seed Alice's session and request (with original_message_id kept strictly on gateway).
    state_repo.upsert_session(
        session_key="telegram:alice:100",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="100",
        thread_id="55",
        conversation_id="conv_alice_1",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    request_service.record(
        correlation_id="corr_alice_1",
        session_key="telegram:alice:100",
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Check weather",
        conversation_id="conv_alice_1",
        followup_to_task_id=None,
        active_task_id="task_alice_1",
        run_state=RUN_STATE_RUNNING,
        original_message_id="tg_msg_999",
    )
    dref = delivery_refs.ref("telegram:alice:100")

    signed_result = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_alice_1",
        delivery_ref=dref,
        conversation_id="conv_alice_1",
        answer_text="Sunny, 21C.",
    )
    receivers = bridge.build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )
    assert len(receivers) == 1
    edge_receiver = receivers[0]
    assert edge_receiver.spec.consumer == f"edge~{TEAM}~web"
    assert edge_receiver.spec.stream == f"UA1_EDGE_WORK_{TEAM}"

    async def scenario() -> None:
        async with manager_client.response_channel("corr_alice_1", task_id="task_alice_1") as queue:
            msg = _FakeJetStreamMsg(
                subject=signed_result.subject,
                data=signed_result.frame_bytes,
                headers=signed_result.headers,
                stream=edge_receiver.spec.stream,
                seq=1,
                timestamp=clock.now,
            )
            await edge_receiver._handle_message(msg)
            assert msg.ack_calls == 1
            delivered = await asyncio.wait_for(queue.get(), timeout=1.0)
            assert isinstance(delivered.msg_content, Task)
            assert delivered.msg_content.task_id == "task_alice_1"
            assert GatewayDeliveryPresentation.render_envelope(delivered) == "Sunny, 21C."
            assert delivered.msg_content.task_state[-1][0] == ProgressState.COMPLETED
            assert delivered.msg_meta is not None
            assert delivered.msg_meta.msg_correlation_id == "corr_alice_1"
            assert delivered.msg_meta.conversation_id == "conv_alice_1"
            gc = delivered.msg_meta.gateway_context
            assert gc is not None
            assert gc.delivery_ref == delivery_refs.ref("telegram:alice:100")
            assert gc.original_message_id == "tg_msg_999"
            assert gc.canonical_user_id == "alice"
            projected = env["projection"].project(
                envelope=delivered,
                rendered_text="Sunny, 21C.",
                request_record=env["bridge"]._requests.get("corr_alice_1"),
            )
            assert projected.session_key == "telegram:alice:100"
            assert projected.channel_name == "telegram"
            assert projected.chat_id == "100"
            assert projected.thread_id == "55"

            # Duplicate redelivery hits replay fast path and never enqueues a second response.
            dup_msg = _FakeJetStreamMsg(
                subject=signed_result.subject,
                data=signed_result.frame_bytes,
                headers=signed_result.headers,
                stream=edge_receiver.spec.stream,
                seq=1,
                timestamp=clock.now,
                num_delivered=2,
            )
            await edge_receiver._handle_message(dup_msg)
            assert dup_msg.ack_calls == 1
            assert queue.empty()

    asyncio.run(scenario())


def test_edge_task_result_refuses_unknown_delivery_ref_and_person_mismatch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: Unknown delivery_ref or cross-person/session mismatch is logged and refused with
    delivery.refused back to the sending agent, never delivered to default_session_key or another person."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    request_service: GatewayRequestService = env["request_service"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    # Seed a default session + Alice's session + Bob's request.
    state_repo.upsert_session(
        session_key="default_sess",
        channel_name="cli",
        user_id="owner",
        chat_id="cli",
        conversation_id="conv_default",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="owner",
    )
    state_repo.upsert_session(
        session_key="web:alice:1",
        channel_name="web",
        user_id="alice",
        chat_id="web-chat",
        conversation_id="conv_alice_1",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    state_repo.upsert_session(
        session_key="web:bob:1",
        channel_name="web",
        user_id="bob",
        chat_id="web-chat",
        conversation_id="conv_bob_1",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="bob",
    )
    request_service.record(
        correlation_id="corr_bob_1",
        session_key="web:bob:1",
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Bob's secret question",
        conversation_id="conv_bob_1",
        followup_to_task_id=None,
        active_task_id="task_bob_1",
        run_state=RUN_STATE_RUNNING,
        owner_canonical_user_id="bob",
    )

    edge_receiver = bridge.build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # Case 1: completely unknown delivery_ref -> never falls back to default_sess.
    unknown_signed = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_unknown_1",
        delivery_ref="dr_bm90X2Ffa25vd25fc2Vzc2lvbg",
        conversation_id="conv_unknown_1",
        answer_text="Should not be delivered anywhere.",
    )
    with caplog.at_level(logging.WARNING):
        msg1 = _FakeJetStreamMsg(
            subject=unknown_signed.subject,
            data=unknown_signed.frame_bytes,
            headers=unknown_signed.headers,
            stream=edge_receiver.spec.stream,
            seq=1,
            timestamp=clock.now,
        )
        asyncio.run(edge_receiver._handle_message(msg1))
    assert msg1.ack_calls == 1
    assert env["unsolicited"] == []
    assert "event=gateway_unknown_delivery_ref" in caplog.text
    assert len(js.published) == 1
    ref_subj, ref_bytes, ref_headers = js.published[0]
    assert ref_headers[HEADER_KIND] == "delivery.refused"
    assert ref_subj == f"ua.v1.{TEAM}.gateway-1.work.control.lead"
    ref_doc = json.loads(ref_bytes.decode("utf-8"))
    assert ref_doc["body"]["reason"] == "task_unknown"
    assert ref_doc["body"]["task_id"] == "task_unknown_1"

    # Case 2: Bob's task_id paired with Alice's delivery_ref -> refused (person mismatch).
    alice_ref = delivery_refs.ref("web:alice:1")
    mismatch_signed = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_bob_1",
        delivery_ref=alice_ref,
        conversation_id="conv_bob_1",
        answer_text="Bob's private answer.",
    )
    msg2 = _FakeJetStreamMsg(
        subject=mismatch_signed.subject,
        data=mismatch_signed.frame_bytes,
        headers=mismatch_signed.headers,
        stream=edge_receiver.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    asyncio.run(edge_receiver._handle_message(msg2))
    assert msg2.ack_calls == 1
    assert env["unsolicited"] == []
    assert len(js.published) == 2
    assert js.published[1][2][HEADER_KIND] == "delivery.refused"


def test_late_interactive_reply_scheduled_target_and_reply_leftovers_on_protocol1(tmp_path: Path) -> None:
    """A4 & A6: Late interactive replies, scheduled target deliveries, and ReplyLeftovers
    (messages still queued when a response_channel closes) all work unchanged on protocol 1."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    request_service: GatewayRequestService = env["request_service"]
    delivery_service: GatewayDeliveryService = env["delivery_service"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    manager_client: GatewayManagerClient = env["manager_client"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="web:alice:late",
        channel_name="web",
        user_id="alice",
        chat_id="web-chat",
        conversation_id="conv_late",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    request_service.record(
        correlation_id="corr_late",
        session_key="web:alice:late",
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Long running task",
        conversation_id="conv_late",
        followup_to_task_id=None,
        active_task_id="task_late",
        run_state=RUN_STATE_RUNNING,
        original_message_id="web_req_77",
    )
    state_repo.upsert_session(
        session_key="telegram:alice:sched",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="555",
        conversation_id="conv_sched",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    delivery_service.upsert_scheduled_target(
        scheduled_job_id="sched_daily_1",
        session_key="telegram:alice:sched",
        conversation_id="conv_sched",
        owner_canonical_user_id="alice",
    )

    edge_receiver = bridge.build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # 1. Late interactive reply (no response_channel open) routes via on_unsolicited.
    late_signed = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_late",
        delivery_ref=delivery_refs.ref("web:alice:late"),
        conversation_id="conv_late",
        answer_text="Finished after timeout.",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=late_signed.subject,
                data=late_signed.frame_bytes,
                headers=late_signed.headers,
                stream=edge_receiver.spec.stream,
                seq=1,
                timestamp=clock.now,
            )
        )
    )
    assert len(env["unsolicited"]) == 1
    assert GatewayDeliveryPresentation.render_envelope(env["unsolicited"][0]) == "Finished after timeout."
    assert env["unsolicited"][0].msg_meta.gateway_context.delivery_ref == delivery_refs.ref("web:alice:late")
    assert env["unsolicited"][0].msg_meta.gateway_context.original_message_id == "web_req_77"
    assert env["projection"].project(
        envelope=env["unsolicited"][0],
        rendered_text="Finished after timeout.",
        request_record=env["bridge"]._requests.get(env["unsolicited"][0].msg_meta.msg_correlation_id),
    ).session_key == "web:alice:late"

    # 2. Scheduled run delivery resolves strictly to the schedule's chat.
    sched_signed = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_sched_run_1",
        delivery_ref=delivery_refs.ref("telegram:alice:sched"),
        conversation_id="conv_sched",
        answer_text="Daily digest ready.",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=sched_signed.subject,
                data=sched_signed.frame_bytes,
                headers=sched_signed.headers,
                stream=edge_receiver.spec.stream,
                seq=2,
                timestamp=clock.now,
            )
        )
    )
    assert len(env["unsolicited"]) == 2
    assert GatewayDeliveryPresentation.render_envelope(env["unsolicited"][1]) == "Daily digest ready."
    assert env["unsolicited"][1].msg_meta.gateway_context.delivery_ref == delivery_refs.ref("telegram:alice:sched")
    assert env["unsolicited"][1].msg_meta.gateway_context.scheduled_job_id == "sched_daily_1"
    assert env["projection"].project(
        envelope=env["unsolicited"][1],
        rendered_text="Daily digest ready.",
        request_record=None,
    ).session_key == "telegram:alice:sched"

    # 3. ReplyLeftovers (setup-incident fix 1): a second protocol 1 result left queued
    # when response_channel closes is never dropped and is handed to on_unsolicited.
    leftover_signed1 = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_late",
        delivery_ref=delivery_refs.ref("web:alice:late"),
        conversation_id="conv_late",
        answer_text="First response.",
        sequence=2,
    )
    leftover_signed2 = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_late",
        delivery_ref=delivery_refs.ref("web:alice:late"),
        conversation_id="conv_late",
        answer_text="Queued leftover behind it.",
        sequence=3,
    )

    async def leftover_scenario() -> None:
        async with manager_client.response_channel("corr_late", task_id="task_late") as queue:
            await edge_receiver._handle_message(
                _FakeJetStreamMsg(
                    subject=leftover_signed1.subject,
                    data=leftover_signed1.frame_bytes,
                    headers=leftover_signed1.headers,
                    stream=edge_receiver.spec.stream,
                    seq=3,
                    timestamp=clock.now,
                )
            )
            await edge_receiver._handle_message(
                _FakeJetStreamMsg(
                    subject=leftover_signed2.subject,
                    data=leftover_signed2.frame_bytes,
                    headers=leftover_signed2.headers,
                    stream=edge_receiver.spec.stream,
                    seq=4,
                    timestamp=clock.now,
                )
            )
            first_msg = await queue.get()
            assert GatewayDeliveryPresentation.render_envelope(first_msg) == "First response."
            # Close the wait while leftover_signed2 is still queued.
        for _ in range(50):
            if len(env["unsolicited"]) >= 3:
                break
            await asyncio.sleep(0.01)
        assert len(env["unsolicited"]) == 3
        assert GatewayDeliveryPresentation.render_envelope(env["unsolicited"][2]) == "Queued leftover behind it."

    asyncio.run(leftover_scenario())


def test_render_task_result_outcome_covers_every_contract_state() -> None:
    """Every protocol 1 task.result outcome state maps cleanly to user text and ProgressState."""

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Done"}}}
    )
    assert (text, state, err) == ("Done", ProgressState.COMPLETED, None)

    text, state, err = render_task_result_outcome(
        {
            "outcome": {
                "state": "partial",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Part 1"},
                "missing": "Part 2 timed out",
            }
        }
    )
    assert "Part 1" in text and "Part 2 timed out" in text and state == ProgressState.PARTIAL and err is None

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "failed", "custody_token": 1, "failure": {"category": "error", "message": "Boom"}}}
    )
    assert (text, state, err) == ("Boom", ProgressState.FAILED, "Boom")

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"}}
    )
    assert "stopped" in text and state == ProgressState.CANCELLED and err is None

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "paused", "custody_token": 1, "trigger": "tool_call_budget_exceeded", "detail": "Budget hit"}}
    )
    assert (text, state, err) == ("Budget hit", ProgressState.PAUSED, None)

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "yielded", "custody_token": 1, "reason": "Handed off"}}
    )
    assert (text, state, err) == ("Handed off", ProgressState.PAUSED, None)

    text, state, err = render_task_result_outcome(
        {"outcome": {"state": "rejected", "reason": "queue_full", "detail": "Try again later"}}
    )
    assert (text, state, err) == ("Try again later", ProgressState.FAILED, "Try again later")


def test_gateway_message_host_edge_configuration(tmp_path: Path) -> None:
    """C28: prepared_gateway_host reads edges from expected-hosts.json and refuses empty edges."""

    layout = InstanceLayout(tmp_path)
    layout.trust_bootstrap_path.parent.mkdir(parents=True, exist_ok=True)
    layout.trust_bootstrap_path.write_text("{}", encoding="utf-8")

    # Without expected-hosts.json, no silent runtime-id fallback is invented.
    unconfigured_host = prepared_gateway_host(layout, TEAM)
    assert unconfigured_host is not None
    with pytest.raises(ValueError, match="no configured protocol 1 edges"):
        unconfigured_host.edge_ids_for_team(TEAM)

    # With expected-hosts.json (written by the launcher), prepared_gateway_host loads those exact edges.
    layout.trust_expected_hosts_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hosts": {
                    "gateway": {
                        "key_id": "k1",
                        "public_key": "pk1",
                        "roles": ["gateway"],
                        "teams": [TEAM],
                        "edges": {TEAM: ["web", "telegram"]},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = prepared_gateway_host(layout, TEAM)
    assert loaded is not None
    assert loaded.edge_ids_for_team(TEAM) == ("telegram", "web")
    assert loaded.primary_edge_id(TEAM) == "telegram"

    multi = GatewayMessageHost(layout, TEAM, runtime_id="gateway-web", edges={TEAM: ("web", "telegram")})
    assert multi.edge_ids_for_team(TEAM) == ("telegram", "web")
    assert multi.primary_edge_id(TEAM) == "telegram"

    unconfigured = GatewayMessageHost(layout, TEAM, runtime_id="gateway-empty", edges={})
    with pytest.raises(ValueError, match="no configured protocol 1 edges"):
        unconfigured.edge_ids_for_team(TEAM)


def test_c25_missing_delivery_ref_refused_and_cross_session_schedule_id_stripped(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C25: task.result without delivery_ref is refused even for known schedules/requests;
    a cross-session schedule conversation_id never labels another person's result."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    request_service: GatewayRequestService = env["request_service"]
    delivery_service: GatewayDeliveryService = env["delivery_service"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    projection: GatewayDeliveryProjection = env["projection"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="telegram:alice:sched",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="555",
        conversation_id="conv_sched_alice",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    delivery_service.upsert_scheduled_target(
        scheduled_job_id="sched_alice_1",
        session_key="telegram:alice:sched",
        conversation_id="conv_sched_alice",
        owner_canonical_user_id="alice",
    )
    request_service.record(
        correlation_id="corr_alice_known",
        session_key="telegram:alice:sched",
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Alice known request",
        conversation_id="conv_sched_alice",
        followup_to_task_id=None,
        active_task_id="task_alice_known",
        run_state=RUN_STATE_RUNNING,
    )
    state_repo.upsert_session(
        session_key="telegram:bob:main",
        channel_name="telegram",
        user_id="tg_bob",
        chat_id="777",
        conversation_id="conv_bob",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="bob",
    )

    edge_receiver = bridge.build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # 1. Missing delivery_ref with known schedule conversation_id is refused.
    no_ref_sched = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_never_started",
        delivery_ref=None,
        conversation_id="conv_sched_alice",
        answer_text="Injected into schedule",
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(
            edge_receiver._handle_message(
                _FakeJetStreamMsg(
                    subject=no_ref_sched.subject,
                    data=no_ref_sched.frame_bytes,
                    headers=no_ref_sched.headers,
                    stream=edge_receiver.spec.stream,
                    seq=1,
                    timestamp=clock.now,
                )
            )
        )
    assert env["unsolicited"] == []
    assert "event=gateway_missing_delivery_ref" in caplog.text
    refusals = [p for p in js.published if p[2].get(HEADER_KIND) == "delivery.refused"]
    assert len(refusals) == 1
    assert json.loads(refusals[0][1].decode())["body"]["reason"] == "task_unknown"

    # 2. Missing delivery_ref with known request task_id is also refused.
    no_ref_req = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_alice_known",
        delivery_ref=None,
        conversation_id="conv_sched_alice",
        answer_text="Injected by task_id",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=no_ref_req.subject,
                data=no_ref_req.frame_bytes,
                headers=no_ref_req.headers,
                stream=edge_receiver.spec.stream,
                seq=2,
                timestamp=clock.now,
            )
        )
    )
    assert env["unsolicited"] == []
    refusals = [p for p in js.published if p[2].get(HEADER_KIND) == "delivery.refused"]
    assert len(refusals) == 2

    # 3. Valid delivery_ref for Bob carrying Alice's schedule conversation_id delivers to Bob
    #    WITHOUT Alice's scheduled_job_id (neither on decoded envelope nor after projection.project).
    bob_with_alice_conv = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_bob_1",
        delivery_ref=delivery_refs.ref("telegram:bob:main"),
        conversation_id="conv_sched_alice",
        answer_text="Bob's own message",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=bob_with_alice_conv.subject,
                data=bob_with_alice_conv.frame_bytes,
                headers=bob_with_alice_conv.headers,
                stream=edge_receiver.spec.stream,
                seq=3,
                timestamp=clock.now,
            )
        )
    )
    assert len(env["unsolicited"]) == 1
    bob_env = env["unsolicited"][0]
    assert bob_env.msg_meta.gateway_context.delivery_ref == delivery_refs.ref("telegram:bob:main")
    assert bob_env.msg_meta.gateway_context.scheduled_job_id is None
    assert bob_env.msg_meta.gateway_context.delivery_mode != "cron"
    projected = projection.project(envelope=bob_env, rendered_text="Bob's own message", request_record=None)
    assert projected.session_key == "telegram:bob:main"
    assert projected.scheduled_job_id is None


def test_c26_unsolicited_delivery_receipts_interactive_continuations_and_quiet_hours(
    tmp_path: Path,
) -> None:
    """C26 / A4: scheduled and timer results produce delivery receipts and defer in quiet hours;
    late interactive replies and continuations deliver immediately as interactive."""

    from datetime import datetime

    clock = _FakeClock()  # 04:30 UTC (valid within fixture trust store revocations)
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    request_service: GatewayRequestService = env["request_service"]
    delivery_service: GatewayDeliveryService = env["delivery_service"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    projection: GatewayDeliveryProjection = env["projection"]
    js: _BindOnlyFakeJetStream = env["js"]

    emitted_events: list[Any] = []
    sent_receipts: list[tuple[MessageEnvelope, str, str]] = []
    quiet_state = {"end_hour": 4}  # 22:00..04:00 -> 04:30 UTC is outside quiet hours

    class _Output:
        async def emit(self, event: Any) -> None:
            emitted_events.append(event)

    class _Receipts:
        async def send_receipt(
            self,
            *,
            envelope: MessageEnvelope,
            delivery_state: str,
            delivery_via: str,
            delivered_at: str,
        ) -> None:
            if is_receiptable_delivery(envelope):
                sent_receipts.append((envelope, delivery_state, delivery_via))

    class _ClockAdapter:
        def now_utc(self) -> datetime:
            return clock.now

    class _PolicyProvider:
        def current_delivery_policy(self) -> GatewayDeliveryPolicy:
            return GatewayDeliveryPolicy(
                quiet_hours=GatewayQuietHoursPolicy(
                    enabled=True,
                    start_hour_local=22,
                    end_hour_local=quiet_state["end_hour"],
                    allow_urgent_delivery=True,
                ),
                digest_delivery_hour_local=8,
                urgent_keywords=("urgent",),
            )

    output = _Output()
    clock_adapter = _ClockAdapter()
    unsolicited_app = GatewayUnsolicitedDeliveryApplication(
        settings=GatewayUnsolicitedDeliverySettings(requester_timezone="UTC"),
        requests=request_service,
        questions=GatewayPendingQuestions(
            repository=state_repo,
            sessions=state_repo,
            event_output=output,
            clock=clock_adapter,
            timeout_seconds=300.0,
        ),
        sessions=state_repo,
        projection=projection,
        presentation=GatewayDeliveryPresentation(),
        delivery=delivery_service,
        policies=_PolicyProvider(),
        receipts=_Receipts(),
        event_output=output,
        clock=clock_adapter,
    )

    async def on_unsolicited(envelope: MessageEnvelope) -> None:
        await unsolicited_app.deliver(unsolicited_app.prepare(envelope))

    env["manager_client"]._on_unsolicited = on_unsolicited

    state_repo.upsert_session(
        session_key="telegram:alice:sched",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="555",
        conversation_id="conv_sched",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    delivery_service.upsert_scheduled_target(
        scheduled_job_id="sched_daily_1",
        session_key="telegram:alice:sched",
        conversation_id="conv_sched",
        owner_canonical_user_id="alice",
    )
    state_repo.upsert_session(
        session_key="web:alice:chat",
        channel_name="web",
        user_id="alice",
        chat_id="web-1",
        conversation_id="conv_web",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )
    request_service.record(
        correlation_id="corr_heartbeat_1",
        session_key="web:alice:chat",
        request_kind="heartbeat",
        request_text="Heartbeat check",
        conversation_id="conv_web",
        followup_to_task_id=None,
        active_task_id="task_heartbeat_1",
    )
    request_service.record(
        correlation_id="corr_interactive_late",
        session_key="web:alice:chat",
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Late interactive task",
        conversation_id="conv_web",
        followup_to_task_id=None,
        active_task_id="task_interactive_late",
        run_state=RUN_STATE_RUNNING,
    )
    request_service.record(
        correlation_id="corr_cont_1",
        session_key="web:alice:chat",
        request_kind="interactive_query_response",
        request_text="Continued interactive task",
        conversation_id="conv_web",
        followup_to_task_id=None,
        active_task_id="task_cont_1",
    )

    edge_receiver = env["bridge"].build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    # 1. Outside quiet hours (14:00 UTC): scheduled result delivers immediately AND produces a delivery receipt.
    sched_day = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_sched_day",
        delivery_ref=delivery_refs.ref("telegram:alice:sched"),
        conversation_id="conv_sched",
        answer_text="Afternoon digest",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=sched_day.subject,
                data=sched_day.frame_bytes,
                headers=sched_day.headers,
                stream=edge_receiver.spec.stream,
                seq=1,
                timestamp=clock.now,
            )
        )
    )
    assert len(emitted_events) == 1
    assert emitted_events[0].scheduled_job_id == "sched_daily_1"
    assert len(sent_receipts) == 1
    assert sent_receipts[0][0].msg_meta.requester_type == RequesterType.TIMER_REQUESTER
    assert sent_receipts[0][0].msg_meta.gateway_context.delivery_mode == "cron"
    assert sent_receipts[0][1:] == ("delivered", "immediate")

    # 2. Switch quiet hours to 22:00..07:00 so 04:30 UTC is inside quiet hours.
    quiet_state["end_hour"] = 7

    # 2a. Scheduled result during quiet hours is deferred (not emitted immediately).
    sched_night = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_sched_night",
        delivery_ref=delivery_refs.ref("telegram:alice:sched"),
        conversation_id="conv_sched",
        answer_text="Night digest",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=sched_night.subject,
                data=sched_night.frame_bytes,
                headers=sched_night.headers,
                stream=edge_receiver.spec.stream,
                seq=2,
                timestamp=clock.now,
            )
        )
    )
    assert len(emitted_events) == 1  # still 1; deferred!
    assert len(state_repo.list_pending_deliveries()) == 1

    # 2b. Heartbeat request result preserves TIMER_REQUESTER + delivery_mode="heartbeat" and defers in quiet hours.
    hb_night = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_heartbeat_1",
        delivery_ref=delivery_refs.ref("web:alice:chat"),
        conversation_id="conv_web",
        answer_text="Routine heartbeat summary",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=hb_night.subject,
                data=hb_night.frame_bytes,
                headers=hb_night.headers,
                stream=edge_receiver.spec.stream,
                seq=3,
                timestamp=clock.now,
            )
        )
    )
    assert len(emitted_events) == 1
    deferred = state_repo.list_pending_deliveries()
    assert len(deferred) == 2
    assert any(item.origin_kind == "heartbeat" for item in deferred)

    # 2c. Late interactive reply during quiet hours delivers immediately as USER_REQUESTER / interactive.
    late_interactive = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_interactive_late",
        delivery_ref=delivery_refs.ref("web:alice:chat"),
        conversation_id="conv_web",
        answer_text="Late interactive answer",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=late_interactive.subject,
                data=late_interactive.frame_bytes,
                headers=late_interactive.headers,
                stream=edge_receiver.spec.stream,
                seq=4,
                timestamp=clock.now,
            )
        )
    )
    assert len(emitted_events) == 2
    assert emitted_events[1].text == "Late interactive answer"

    # 2d. Interactive continuation (request_kind="interactive_query_response") restores interactive and delivers now.
    continuation = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_cont_1",
        delivery_ref=delivery_refs.ref("web:alice:chat"),
        conversation_id="conv_web",
        answer_text="Continued interactive answer",
    )
    asyncio.run(
        edge_receiver._handle_message(
            _FakeJetStreamMsg(
                subject=continuation.subject,
                data=continuation.frame_bytes,
                headers=continuation.headers,
                stream=edge_receiver.spec.stream,
                seq=5,
                timestamp=clock.now,
            )
        )
    )
    assert len(emitted_events) == 3
    assert emitted_events[2].text == "Continued interactive answer"


def test_c27_replay_write_failure_after_delivery_acks_and_never_duplicates(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C27: if record_standalone fails after handle_response succeeds, the gateway logs, acks,
    and never re-sends the reply on redelivery."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    replay_ledger: Protocol1ReplayLedger = env["replay_ledger"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    state_repo.upsert_session(
        session_key="telegram:alice:chat",
        channel_name="telegram",
        user_id="tg_alice",
        chat_id="555",
        conversation_id="conv_c27",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="alice",
    )

    real_record = replay_ledger.record_standalone
    attempts = {"count": 0}

    def flaky_record(admission: Any) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("sqlite database is locked")
        return real_record(admission)

    replay_ledger.record_standalone = flaky_record  # type: ignore[method-assign]

    edge_receiver = bridge.build_edge_receivers(
        js=js,
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id="gateway-1",
    )[0]

    signed = _sign_task_result(
        lead_id=env["lead_id"],
        clock=clock,
        task_id="task_c27",
        delivery_ref=delivery_refs.ref("telegram:alice:chat"),
        conversation_id="conv_c27",
        answer_text="Deliver once only",
    )
    msg1 = _FakeJetStreamMsg(
        subject=signed.subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=edge_receiver.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    with caplog.at_level(logging.ERROR):
        asyncio.run(edge_receiver._handle_message(msg1))

    assert len(env["unsolicited"]) == 1
    assert msg1.is_acked and not msg1.nak_calls
    assert "event=gateway_edge_replay_write_failed" in caplog.text

    # Simulated redelivery before replay row persisted: must NOT re-send to the person.
    msg2 = _FakeJetStreamMsg(
        subject=signed.subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=edge_receiver.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(edge_receiver._handle_message(msg2))
    assert len(env["unsolicited"]) == 1
    assert msg2.is_acked and not msg2.nak_calls
    assert attempts["count"] == 2

    # Third redelivery now hits the persisted replay ledger directly.
    msg3 = _FakeJetStreamMsg(
        subject=signed.subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=edge_receiver.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(edge_receiver._handle_message(msg3))
    assert len(env["unsolicited"]) == 1
    assert msg3.is_acked and not msg3.nak_calls
    assert attempts["count"] == 2



def test_c32_prepared_gateway_host_reuses_authority_edge_validation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C32: prepared_gateway_host reads expected-hosts.json through installation_authority.expected_hosts
    and refuses invalid edge ids and overlapping (team, edge) conflicts."""

    layout = InstanceLayout(tmp_path)
    layout.trust_bootstrap_path.parent.mkdir(parents=True, exist_ok=True)
    layout.trust_bootstrap_path.write_text("{}", encoding="utf-8")

    # 1. Invalid edge id (space/punctuation fails TokenId validation) is refused.
    layout.trust_expected_hosts_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hosts": {
                    "gateway": {
                        "key_id": "k1",
                        "public_key": "pk1",
                        "roles": ["gateway"],
                        "teams": [TEAM],
                        "edges": {TEAM: ["bad edge!"]},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        bad_id_host = prepared_gateway_host(layout, TEAM)
    assert bad_id_host is not None
    assert "event=gateway_expected_host_edges_invalid" in caplog.text
    with pytest.raises(ValueError, match="no configured protocol 1 edges"):
        bad_id_host.edge_ids_for_team(TEAM)

    # 2. Overlapping edge claimed by two gateway hosts is also refused.
    caplog.clear()
    layout.trust_expected_hosts_path.write_text(
        json.dumps(
            {
                "version": 1,
                "hosts": {
                    "gateway-web": {
                        "key_id": "k1",
                        "public_key": "pk1",
                        "roles": ["gateway"],
                        "teams": [TEAM],
                        "edges": {TEAM: ["shared"]},
                    },
                    "gateway-chat": {
                        "key_id": "k2",
                        "public_key": "pk2",
                        "roles": ["gateway"],
                        "teams": [TEAM],
                        "edges": {TEAM: ["shared"]},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        overlap_host = prepared_gateway_host(layout, TEAM, runtime="gateway-web")
    assert overlap_host is not None
    assert "event=gateway_expected_host_edges_invalid" in caplog.text
    with pytest.raises(ValueError, match="no configured protocol 1 edges"):
        overlap_host.edge_ids_for_team(TEAM)


def test_c33_c36_admin_notify_per_target_tracking_and_no_target_acknowledgement(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C33 + C36: zero admin targets logs error, records Status/Inbox event, and acknowledges
    instead of retrying to DLQ; partial failure in multi-admin notice skips already-delivered admins."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    bridge: GatewayProtocol1WorkBridge = env["bridge"]

    # admin_targets_resolver is required (omitting it raises TypeError).
    with pytest.raises(TypeError):
        GatewayProtocol1WorkBridge(  # type: ignore[call-arg]
            team_id=TEAM,
            edge_ids=("web",),
            outbox=env["outbox"],
            replay_ledger=env["replay_ledger"],
            projection=env["projection"],
            requests=env["request_service"],
            manager_client=env["manager_client"],
            identity_provider=lambda: env["gw_id"],
            clock=clock,
        )

    state_repo.upsert_session(
        session_key="web:admin1:main",
        channel_name="web",
        user_id="admin1",
        chat_id="chat-admin-1",
        conversation_id="conv_a1",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="admin1",
    )
    state_repo.upsert_session(
        session_key="web:admin2:main",
        channel_name="web",
        user_id="admin2",
        chat_id="chat-admin-2",
        conversation_id="conv_a2",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="admin2",
    )
    admin1 = state_repo.get_session("web:admin1:main")
    admin2 = state_repo.get_session("web:admin2:main")
    assert admin1 is not None and admin2 is not None
    target1 = ResolvedProtocol1Delivery(
        session_key="web:admin1:main",
        session=admin1,
        delivery_ref=delivery_refs.ref("web:admin1:main"),
        conversation_id="conv_a1",
        correlation_id=None,
        scheduled_job_id=None,
        original_message_id=None,
        owner_canonical_user_id="admin1",
        request_record=None,
    )
    target2 = ResolvedProtocol1Delivery(
        session_key="web:admin2:main",
        session=admin2,
        delivery_ref=delivery_refs.ref("web:admin2:main"),
        conversation_id="conv_a2",
        correlation_id=None,
        scheduled_job_id=None,
        original_message_id=None,
        owner_canonical_user_id="admin2",
        request_record=None,
    )

    signed_no_target = sign_durable_frame(
        identity=env["lead_id"],
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "notice_no_admin",
            "recipient": {"type": "administrators"},
            "text": "Urgent alert with no admin target",
            "urgency": "normal",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        issued_at=clock.now,
    )
    (edge_rx,) = bridge.build_edge_receivers(
        js=env["js"],
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id=env["gw_id"].runtime,
    )

    # 1. Zero admin targets (C36): logs error, records Status/Inbox event, acknowledges cleanly (no DLQ).
    no_target_msg = _FakeJetStreamMsg(
        subject=signed_no_target.subject,
        data=signed_no_target.frame_bytes,
        headers=signed_no_target.headers,
        stream=edge_rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    with caplog.at_level(logging.ERROR):
        asyncio.run(edge_rx._handle_message(no_target_msg))
    assert no_target_msg.is_acked
    assert not no_target_msg.nak_calls
    assert "event=gateway_admin_notify_no_target" in caplog.text
    recorded_events = bridge.admin_notify_no_target_events()
    assert len(recorded_events) == 1
    assert recorded_events[0].notice_id == "notice_no_admin"
    assert recorded_events[0].edge_id == "web"
    assert not env["gw_live"].nc.dlq_publishes
    assert env["replay_ledger"].lookup(
        verify_frame(
            signed_no_target.frame_bytes,
            trust=env["trust"],
            receiver=Receiver(INSTALLATION, TEAM, "edge", "web", env["gw_id"].runtime),
            arrived_on=signed_no_target.subject,
            now=clock.now,
            replay=lambda _k: None,
            headers=signed_no_target.headers,
        ).replay_key
    ) is not None

    # 2. Two admin targets: second fails on first attempt, succeeds on retry -> first gets exactly 1 copy!
    delivered_sessions: list[str] = []
    fail_admin2_once = {"failed": False}
    orig_handle = env["manager_client"].handle_response

    async def _flaky_handle(envelope: MessageEnvelope) -> None:
        projected = env["projection"].project(
            envelope=envelope,
            rendered_text=envelope.msg_content.text,
            request_record=None,
        )
        session_key = projected.session_key
        if session_key == "web:admin2:main" and not fail_admin2_once["failed"]:
            fail_admin2_once["failed"] = True
            raise RuntimeError("transient chat send timeout")
        delivered_sessions.append(str(session_key))
        await orig_handle(envelope)

    env["manager_client"].handle_response = _flaky_handle  # type: ignore[method-assign]
    bridge._admin_targets_resolver = lambda: (target1, target2)

    signed_multi = sign_durable_frame(
        identity=env["lead_id"],
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "notice_two_admins",
            "recipient": {"type": "administrators"},
            "text": "Set aside alert",
            "urgency": "normal",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        issued_at=clock.now,
    )
    attempt1 = _FakeJetStreamMsg(
        subject=signed_multi.subject,
        data=signed_multi.frame_bytes,
        headers=signed_multi.headers,
        stream=edge_rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    with pytest.raises(RuntimeError, match="transient chat send timeout"):
        asyncio.run(edge_rx._handle_message(attempt1))
    assert not attempt1.is_acked
    assert delivered_sessions == ["web:admin1:main"]

    # Retry delivers only to admin2 and records replay cleanly.
    attempt2 = _FakeJetStreamMsg(
        subject=signed_multi.subject,
        data=signed_multi.frame_bytes,
        headers=signed_multi.headers,
        stream=edge_rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    asyncio.run(edge_rx._handle_message(attempt2))
    assert attempt2.is_acked
    assert delivered_sessions == ["web:admin1:main", "web:admin2:main"]
    assert not bridge._delivered_admin_targets


def test_c35_send_task_answer_requires_explicit_role_liveness_and_worker_id(tmp_path: Path) -> None:
    """C35: GatewayTaskAnswerDispatch has no default 'lead' role, send_task_answer requires
    is_agent_live, and a non-lead question without asking_agent_id is refused instead of routed to lead."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    bridge: GatewayProtocol1WorkBridge = env["bridge"]

    with pytest.raises(TypeError):
        GatewayTaskAnswerDispatch(  # type: ignore[call-arg]
            question_id="q1",
            task_id="t1",
            root_task_id="t1",
            person_ref="pref_alice",
            request_id="req_1",
            correlation_id="corr_1",
            text="hi",
        )

    dispatch_worker_no_id = GatewayTaskAnswerDispatch(
        question_id="q_missing_worker",
        task_id="t_sched_1",
        root_task_id="t_sched_1",
        person_ref="pref_alice",
        request_id="req_2",
        correlation_id="corr_2",
        asking_agent_id="",
        asking_agent_role="worker",
        text="Go ahead",
    )
    with pytest.raises(TypeError):
        asyncio.run(bridge.send_task_answer(dispatch_worker_no_id, current_lead_id="lead"))  # type: ignore[call-arg]

    with pytest.raises(TargetWorkerEndedError, match="no recorded agent id"):
        asyncio.run(
            bridge.send_task_answer(
                dispatch_worker_no_id,
                current_lead_id="lead",
                is_agent_live=lambda _aid: True,
            )
        )


def test_gateway_send_delivery_receipt_produces_valid_signed_frame(tmp_path: Path) -> None:
    """GatewayProtocol1WorkBridge.send_delivery_receipt signs and publishes delivery.receipt to work.team."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    js: _BindOnlyFakeJetStream = env["js"]

    body = build_delivery_receipt_body(
        receipt_id="deliv_rcpt_test_1",
        delivered_message_id="0193748a-0000-7000-8000-000000000001",
        task_id="task_cron_1",
        conversation_id="conv_cron_1",
        via="digest",
        schedule_id="sched_1",
    )
    assert body["via"] == "digest"
    assert body["schedule_id"] == "sched_1"
    with pytest.raises(ValueError, match="Unsupported delivery.receipt via"):
        build_delivery_receipt_body(
            receipt_id="r1",
            delivered_message_id="0193748a-0000-7000-8000-000000000001",
            task_id="t1",
            conversation_id="c1",
            via="unknown",
        )

    res = asyncio.run(
        bridge.send_delivery_receipt(
            GatewayDeliveryReceiptDispatch(
                receipt_id="deliv_rcpt_test_1",
                delivered_message_id="0193748a-0000-7000-8000-000000000001",
                task_id="task_cron_1",
                conversation_id="conv_cron_1",
                via="immediate",
                schedule_id="sched_1",
            )
        )
    )
    assert res.published is True
    assert len(js.published) == 1
    subject, payload, headers = js.published[0]
    assert subject.endswith(".work.team")
    assert headers[HEADER_KIND] == "delivery.receipt"
    verified = verify_frame(
        payload,
        trust=env["trust"],
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services"),
        arrived_on=subject,
        now=clock.now,
        replay=lambda _k: None,
        headers=headers,
    )
    assert verified.frame.kind == "delivery.receipt"
    assert verified.raw["body"]["receipt_id"] == "deliv_rcpt_test_1"
    assert verified.raw["body"]["via"] == "immediate"
    assert verified.raw["body"]["task_id"] == "task_cron_1"
    assert verified.raw["body"]["conversation_id"] == "conv_cron_1"
    assert verified.raw["body"]["schedule_id"] == "sched_1"


def test_c36_two_edge_admin_notice_delivers_on_admin_edge_and_acks_without_dlq_on_empty_edge(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C36: Two gateways (edges web and slack), where only web has an admin session.
    Protocol1AdminNoticeSender sends to both edges: web delivers & acks, slack logs
    gateway_admin_notify_no_target, records a Status/Inbox event, acks cleanly, and
    produces zero set-aside notices."""

    from custom_transport.protocol1.live import LiveHost
    from custom_transport.protocol1.trust_state import PersistentTrustStore
    from team_services.dead_letters import Protocol1AdminNoticeSender
    from tests.test_protocol1_durable_receiver import _FakeDlqNatsConnection
    from tests.test_protocol1_trust_kernel import example_identity

    clock = _FakeClock()
    web_env = _setup_gateway_stack(tmp_path / "web", clock, edge_ids=("web",))
    slack_env = _setup_gateway_stack(tmp_path / "slack", clock, edge_ids=("slack",))

    # Give web an admin session; slack has no admin sessions.
    web_env["state_repo"].upsert_session(
        session_key="web:admin1:main",
        channel_name="web",
        user_id="admin1",
        chat_id="chat-admin-1",
        conversation_id="conv_admin_web",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="admin1",
    )
    web_admin_session = web_env["state_repo"].get_session("web:admin1:main")
    assert web_admin_session is not None
    web_admin_target = ResolvedProtocol1Delivery(
        session_key="web:admin1:main",
        session=web_admin_session,
        delivery_ref=web_env["delivery_refs"].ref("web:admin1:main"),
        conversation_id="conv_admin_web",
        correlation_id=None,
        scheduled_job_id=None,
        original_message_id=None,
        owner_canonical_user_id="admin1",
        request_record=None,
    )
    web_env["bridge"]._admin_targets_resolver = lambda: (web_admin_target,)
    slack_env["bridge"]._admin_targets_resolver = lambda: ()

    # team_services fans out a dead-letter admin notice to both edges ("web", "slack").
    ts_js = _BindOnlyFakeJetStream()
    ts_nc = _FakeDlqNatsConnection()
    ts_nc.jetstream = lambda: ts_js  # type: ignore[attr-defined]
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    ts_live = LiveHost(
        ts_nc,
        ts_id,
        PersistentTrustStore(web_env["trust"], Path("/nonexistent")),
        clock=clock,
    )
    ts_storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_c36.db")),
    )
    sender = Protocol1AdminNoticeSender(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        outbox_repository=Protocol1DurableOutboxRepository(ts_storage),
        edges_fn=lambda: ("web", "slack"),
        clock=clock,
    )
    sent = asyncio.run(
        sender.send_notice(
            title="1 message(s) could not be handled and were set aside",
            text="Inspect UA1_DLQ_team_example.",
            notice_id="p1_dlq:c36_multi_edge",
            reason="messages_set_aside",
        )
    )
    assert sent is True
    assert len(ts_js.published) == 2

    by_edge = {subj.rsplit(".", 1)[-1]: (subj, data, hdrs) for subj, data, hdrs in ts_js.published}
    assert set(by_edge) == {"web", "slack"}

    # Deliver on web edge: admin receives the chat notice and message is acknowledged.
    (web_rx,) = web_env["bridge"].build_edge_receivers(
        js=web_env["js"],
        live=web_env["gw_live"],
        dead_letter_setter=DeadLetterSetter(web_env["gw_live"]),
        installation=INSTALLATION,
        runtime_id=web_env["gw_id"].runtime,
    )
    web_subj, web_data, web_hdrs = by_edge["web"]
    web_msg = _FakeJetStreamMsg(
        subject=web_subj,
        data=web_data,
        headers=web_hdrs,
        stream=web_rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(web_rx._handle_message(web_msg))
    assert web_msg.is_acked
    assert not web_env["gw_live"].nc.dlq_publishes
    assert len(web_env["unsolicited"]) == 1
    assert web_env["unsolicited"][0].msg_meta.gateway_context.delivery_ref == web_env["delivery_refs"].ref("web:admin1:main")
    assert web_env["projection"].project(
        envelope=web_env["unsolicited"][0],
        rendered_text=web_env["unsolicited"][0].msg_content.text,
        request_record=None,
    ).session_key == "web:admin1:main"

    # Deliver on slack edge: no admin session -> logs error, records event, acks cleanly, NO DLQ notice!
    (slack_rx,) = slack_env["bridge"].build_edge_receivers(
        js=slack_env["js"],
        live=slack_env["gw_live"],
        dead_letter_setter=DeadLetterSetter(slack_env["gw_live"]),
        installation=INSTALLATION,
        runtime_id=slack_env["gw_id"].runtime,
    )
    slack_subj, slack_data, slack_hdrs = by_edge["slack"]
    slack_msg = _FakeJetStreamMsg(
        subject=slack_subj,
        data=slack_data,
        headers=slack_hdrs,
        stream=slack_rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    with caplog.at_level(logging.ERROR):
        asyncio.run(slack_rx._handle_message(slack_msg))
    assert slack_msg.is_acked
    assert not slack_msg.nak_calls
    assert "event=gateway_admin_notify_no_target" in caplog.text
    slack_no_targets = slack_env["bridge"].admin_notify_no_target_events()
    assert len(slack_no_targets) == 1
    assert slack_no_targets[0].edge_id == "slack"
    assert slack_no_targets[0].reason == "messages_set_aside"
    assert not slack_env["unsolicited"]
    assert not slack_env["gw_live"].nc.dlq_publishes


def test_c39_admin_notify_no_target_surfaces_on_status_page_and_access_inbox(
    tmp_path: Path,
) -> None:
    """C39: StatusPage reads GatewayProtocol1WorkBridge.admin_notify_no_target_events() and notifies admins once."""

    from assistant_gateway.status_page import StatusPage
    from custom_messages.contracts.status_v1 import StatusSeverity
    from tests.test_gateway_phase1 import _build_test_config

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("slack",))
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    bridge._admin_targets_resolver = lambda: ()

    signed = sign_durable_frame(
        identity=env["lead_id"],
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "notice_c39_1",
            "recipient": {"type": "administrators"},
            "text": "1 message was set aside.",
            "urgency": "normal",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "slack"},
        agent="lead",
        issued_at=clock.now,
    )
    (edge_rx,) = bridge.build_edge_receivers(
        js=env["js"],
        live=env["gw_live"],
        dead_letter_setter=DeadLetterSetter(env["gw_live"]),
        installation=INSTALLATION,
        runtime_id=env["gw_id"].runtime,
    )
    msg = _FakeJetStreamMsg(
        subject=signed.subject,
        data=signed.frame_bytes,
        headers=signed.headers,
        stream=edge_rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(edge_rx._handle_message(msg))
    assert msg.is_acked

    config = _build_test_config(tmp_path / "gw_cfg")
    sent_notices: list[Any] = []
    seen_notice_ids: set[str] = set()

    def _send_notice_once(notice: Any) -> bool:
        if notice.notice_id in seen_notice_ids:
            return False
        seen_notice_ids.add(notice.notice_id)
        sent_notices.append(notice)
        return True

    async def _ok_keys() -> dict[str, Any]:
        return {"endpoints": []}

    page = StatusPage(
        config=config,
        model_key_status=_ok_keys,
        send_notice_once=_send_notice_once,
        now=clock,
        admin_notify_no_target_events=bridge.admin_notify_no_target_events,
    )
    report = asyncio.run(page.report())
    matching = [f for f in report.findings if f.finding_id == "admin_notify_no_target:slack"]
    assert len(matching) == 1
    assert matching[0].severity == StatusSeverity.PROBLEM
    assert "slack" in matching[0].title
    assert "notice_c39_1" in (matching[0].details or "")

    asyncio.run(page.notify_new_problems())
    asyncio.run(page.notify_new_problems())
    assert len(sent_notices) == 1
    assert "admin_notify_no_target" in sent_notices[0].summary or "slack" in sent_notices[0].summary

    # C44: Once an administrator signs in and notices deliver on that edge, the Status finding clears.
    from types import SimpleNamespace

    admin_session = SimpleNamespace(
        session_key="web:admin:main",
        channel_name="web",
        user_id="admin",
        chat_id="chat_admin",
        thread_id=None,
        conversation_id="conv_admin",
    )
    bridge._admin_targets_resolver = lambda: (
        ResolvedProtocol1Delivery(
            session_key=admin_session.session_key,
            session=admin_session,
            delivery_ref="",
            conversation_id=admin_session.conversation_id,
            correlation_id=None,
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id="user_admin",
            request_record=None,
        ),
    )
    signed2 = sign_durable_frame(
        identity=env["lead_id"],
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "notice_c39_2",
            "recipient": {"type": "administrators"},
            "text": "2nd admin notice delivered.",
            "urgency": "normal",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "slack"},
        agent="lead",
        issued_at=clock.now,
    )
    msg2 = _FakeJetStreamMsg(
        subject=signed2.subject,
        data=signed2.frame_bytes,
        headers=signed2.headers,
        stream=edge_rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    asyncio.run(edge_rx._handle_message(msg2))
    assert msg2.is_acked
    assert bridge.admin_notify_no_target_events() == ()
    cleared_report = asyncio.run(page.report())
    assert not [f for f in cleared_report.findings if f.finding_id == "admin_notify_no_target:slack"]


def test_c43_resolve_admin_targets_refuses_non_admin_config_user_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C43: _resolve_admin_targets fails closed and never falls back to a non-admin config.user.canonical_user_id."""

    from datetime import datetime, timezone

    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from assistant_gateway.gateway import _resolve_admin_targets
    from assistant_gateway.store import GatewayStateStore
    from storage.access_repository import AccessRepository
    from tests.test_gateway_phase1 import _build_test_config

    config = _build_test_config(tmp_path / "c43_cfg")
    state_store = GatewayStateStore(str(tmp_path / "c43_state.db"))
    # Create an active identity and active chat session for config.user.canonical_user_id,
    # who is only a regular member (NOT an administrator) in the access repository.
    config_uid = config.user.canonical_user_id
    state_store.create_gateway_user(
        canonical_user_id=config_uid,
        display_name="Regular Member",
        timezone="UTC",
    )
    state_store.upsert_session(
        session_key="web:member:main",
        channel_name="web",
        user_id="member",
        chat_id="chat_member",
        conversation_id="conv_member",
        last_task_id=None,
        manager_agent_id=None,
        owner_canonical_user_id=config_uid,
    )
    access_repo = AccessRepository(config.manager_storage_settings)
    now_utc = datetime.now(timezone.utc)
    access_repo.record_person(
        TeamPersonV1(
            team_id=config.manager.team_id,
            person_id=config_uid,
            person_ref="p-member0123456789abcdef",
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=now_utc,
        )
    )

    # 1. Active non-admin config.user.canonical_user_id must NOT receive admin notices.
    targets = _resolve_admin_targets(
        config=config,
        session_repository=state_store.session_repository,
        identity_repository=state_store.identity_repository,
    )
    assert targets == ()

    # 2. Lookup error must also fail closed to () rather than falling back to config.user.
    monkeypatch.setattr(
        AccessRepository,
        "team_people",
        lambda self, team_id: (_ for _ in ()).throw(RuntimeError("access db unavailable")),
    )
    targets_on_error = _resolve_admin_targets(
        config=config,
        session_repository=state_store.session_repository,
        identity_repository=state_store.identity_repository,
    )
    assert targets_on_error == ()
    monkeypatch.undo()

    # 3. An actual active administrator with an active session DOES receive admin notices.
    access_repo.record_person(
        TeamPersonV1(
            team_id=config.manager.team_id,
            person_id="user_real_admin",
            person_ref="p-admin0123456789abcdefg",
            roles=("admin",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=now_utc,
        )
    )
    state_store.upsert_session(
        session_key="web:admin:main",
        channel_name="web",
        user_id="admin",
        chat_id="chat_admin",
        conversation_id="conv_admin",
        last_task_id=None,
        manager_agent_id=None,
        owner_canonical_user_id="user_real_admin",
    )
    admin_targets = _resolve_admin_targets(
        config=config,
        session_repository=state_store.session_repository,
        identity_repository=state_store.identity_repository,
    )
    assert [t.owner_canonical_user_id for t in admin_targets] == ["user_real_admin"]
    assert [t.session_key for t in admin_targets] == ["web:admin:main"]


def test_cp12_live_gateway_wires_protocol1_bridge_refuses_legacy_and_handles_ended_worker(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """cp12: UserGateway attaches GatewayProtocol1WorkBridge to GatewayMessageHost, sends task.request and
    task.answer via protocol 1, refuses moved kinds on NatsGatewayManagerRuntime, and closes ended-worker questions."""

    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from assistant_gateway.application.clarification import WORKER_ENDED_TEXT
    from assistant_gateway.application.interactive_submission import GatewayInteractiveSubmissionRequest
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from assistant_gateway.domain.request_state import PendingQueryStatus
    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.message_host import GatewayMessageHost
    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
    from assistant_gateway.store import GatewayStateStore
    from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType
    from runtime_settings.instance_layout import InstanceLayout
    from tests.test_gateway_phase1 import _build_test_config

    config = _build_test_config(tmp_path / "live_gw")
    config.gateway.team_id = TEAM
    config.manager.team_id = TEAM
    config.delivery.quiet_hours.enabled = False
    from custom_transport.protocol1.delivery_refs import ensure_delivery_ref_key

    ensure_delivery_ref_key(config.layout)
    layout = InstanceLayout.at(tmp_path / "live_gw_host")
    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path / "p1_stack", clock, edge_ids=("web",))

    gw_host = GatewayMessageHost(
        layout=layout,
        team=TEAM,
        runtime_id=env["gw_id"].runtime,
        edges={TEAM: ("web",)},
    )
    gw_host.host = SimpleNamespace(
        identity=env["gw_id"],
        clock=clock,
        nc=env["gw_live"].nc,
    )
    gw_host._joined = True
    gw_host._ready.set()

    runtime = NatsGatewayManagerRuntime.from_gateway_config(config, message_host=gw_host)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "live_gw_state.db")),
        manager_runtime=runtime,
    )
    # 1. Bridge is automatically built, attached to GatewayMessageHost, and wired into StatusPage.
    assert gateway.protocol1_work_bridge is not None
    assert gw_host.work_bridge is gateway.protocol1_work_bridge
    assert gateway.protocol1_work_bridge.edge_ids == ("web",)

    # 2. NatsGatewayManagerRuntime.publish_durable unconditionally refuses moved kinds.
    for moved in (
        Task(task_type=MessageMetaType.REQUEST, problem_statement="old"),
        TaskQuery(query_type=MessageMetaType.RESPONSE, message="old"),
        UserNotification(text="old"),
    ):
        env_moved = MessageEnvelope(
            msg_content=moved,
            msg_meta=MessageMeta(),
            msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead"),
        )
        with pytest.raises(RuntimeError, match="moved to protocol 1"):
            asyncio.run(runtime.publish_durable(env_moved, routing_key="lead"))

    # 3. NatsGatewayManagerRuntime legacy gateway_response handler refuses step 6a and 6b moved kinds
    #    while still passing step 8 steering/control messages through.
    from custom_messages.contracts.task_v1 import TaskSteering
    from custom_messages.enums import TaskSteeringType

    seen_envelopes: list[MessageEnvelope] = []

    async def _on_resp(envelope: MessageEnvelope) -> None:
        seen_envelopes.append(envelope)

    legacy_handler = runtime._delivery_handler(_on_resp, reject_moved_kinds=True)
    moved_delivery = SimpleNamespace(
        envelope=MessageEnvelope(
            msg_content=Task(task_type=MessageMetaType.RESPONSE, problem_statement="", answer="legacy"),
            msg_meta=MessageMeta(msg_correlation_id="corr_legacy_1"),
            msg_header=MessageHeader(from_agent_id="lead", to_routing_path="user_queue"),
        ),
        ack=AsyncMock(),
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(legacy_handler(moved_delivery))
    assert moved_delivery.ack.await_count == 1
    assert seen_envelopes == []
    assert "event=gateway_legacy_response_moved_kind_refused" in caplog.text

    form_delivery = SimpleNamespace(
        envelope=MessageEnvelope(
            msg_content=SecureCredentialCollectionRequest(
                credential_request_id="cred_6b_1",
                service_name="github",
                credential_key="token",
                purpose="GitHub access",
                parent_task_id="task_1",
            ),
            msg_meta=MessageMeta(msg_correlation_id="corr_form_1"),
            msg_header=MessageHeader(from_agent_id="lead", to_routing_path="user_queue"),
        ),
        ack=AsyncMock(),
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(legacy_handler(form_delivery))
    assert form_delivery.ack.await_count == 1
    assert seen_envelopes == []

    steering_delivery = SimpleNamespace(
        envelope=MessageEnvelope(
            msg_content=TaskSteering(
                steering_type=TaskSteeringType.INTERRUPT_REQUEST,
                target_task_id="task_1",
            ),
            msg_meta=MessageMeta(msg_correlation_id="corr_steer_1"),
            msg_header=MessageHeader(from_agent_id="lead", to_routing_path="user_queue"),
        ),
        ack=AsyncMock(),
    )
    asyncio.run(legacy_handler(steering_delivery))
    assert steering_delivery.ack.await_count == 1
    assert seen_envelopes == []

    from custom_messages.contracts.access_v2 import AccessRequestResolvedV1
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    step9_delivery = SimpleNamespace(
        envelope=MessageEnvelope(
            msg_content=AccessRequestResolvedV1(
                message_id="msg_step9_1",
                team_id=config.manager.team_id,
                request_id="req_step9_1",
            ),
            msg_meta=MessageMeta(msg_correlation_id="corr_step9_1"),
            msg_header=MessageHeader(from_agent_id="lead", to_routing_path="user_queue"),
        ),
        ack=AsyncMock(),
    )
    asyncio.run(legacy_handler(step9_delivery))
    assert step9_delivery.ack.await_count == 1
    assert seen_envelopes == []

    step10_delivery = SimpleNamespace(
        envelope=MessageEnvelope(
            msg_content=ScheduledMessage(
                schedule_id="sched_step10_1",
                payload=Task(task_id="t_sched_10", task_type=MessageMetaType.REQUEST, problem_statement="run"),
            ),
            msg_meta=MessageMeta(msg_correlation_id="corr_step10_1"),
            msg_header=MessageHeader(from_agent_id="lead", to_routing_path="user_queue"),
        ),
        ack=AsyncMock(),
    )
    asyncio.run(legacy_handler(step10_delivery))
    assert step10_delivery.ack.await_count == 1
    assert len(seen_envelopes) == 1
    assert isinstance(seen_envelopes[0].msg_content, ScheduledMessage)

    # 4. PendingQueryRecord persists asking_agent_id and asking_agent_role across store reload,
    #    and answering a question from an ended non-lead worker closes it instead of routing to lead (C06).
    session = gateway.application.start_new_session(
        channel_name="web",
        user_id="alice",
        chat_id="chat_alice",
        canonical_user_id=config.user.canonical_user_id,
    )
    added = gateway.state_store.add_pending_query(
        session_key=session.session_key,
        correlation_id="corr_worker_q",
        task_query_id="q_worker_ended_1",
        parent_task_id="task_sched_worker_1",
        conversation_id=session.conversation_id,
        query_text="Which branch?",
        asking_agent_id="worker_sched_99",
        asking_agent_role="worker",
    )
    assert added.stored.asking_agent_id == "worker_sched_99"
    assert added.stored.asking_agent_role == "worker"
    gateway.state_store.mark_pending_query_shown("q_worker_ended_1")
    reloaded = GatewayStateStore(str(tmp_path / "live_gw_state.db")).get_pending_query("q_worker_ended_1")
    assert reloaded is not None
    assert reloaded.asking_agent_id == "worker_sched_99"
    assert reloaded.asking_agent_role == "worker"

    gateway._manager_client._manager_id = "lead_live_1"
    gateway._clarification_core._is_agent_live = lambda agent_id: agent_id == "lead_live_1"
    reply_resp = asyncio.run(
        gateway._clarification_application.reply(
            session_key=session.session_key,
            task_query_id="q_worker_ended_1",
            response_text="release/0.10",
        )
    )
    assert reply_resp.text == WORKER_ENDED_TEXT
    closed = gateway.state_store.get_pending_query("q_worker_ended_1")
    assert closed is not None
    assert closed.status == PendingQueryStatus.REQUEST_ENDED.value

    # 5. Interactive submission dispatches via protocol1_work_bridge (never legacy publish_durable).
    dispatched_requests: list[Any] = []
    gateway._interactive_submission_service._protocol1_work = SimpleNamespace(
        send_task_request=AsyncMock(side_effect=dispatched_requests.append)
    )
    gateway._response_coordinator.await_terminal_response = AsyncMock(
        return_value=SimpleNamespace(text="ok", message_type="task", correlation_id="c1")
    )
    asyncio.run(
        gateway._interactive_submission_service.submit(
            GatewayInteractiveSubmissionRequest(
                text="Hello via protocol 1",
                session_key=session.session_key,
                route=GatewayRequestRoute(
                    channel_name="web",
                    user_id="alice",
                    chat_id="chat_alice",
                    canonical_user_id=config.user.canonical_user_id,
                ),
            )
        )
    )
    assert len(dispatched_requests) == 1
    assert dispatched_requests[0].instructions == "Hello via protocol 1"
    assert dispatched_requests[0].delivery_ref.startswith("dr_")
    assert dispatched_requests[0].manager_id == "lead_live_1"


@pytest.mark.asyncio
async def test_c48_protocol1_default_target_proactive_admin_and_fallback_notices(
    tmp_path: Path,
) -> None:
    """C48 end-to-end round-trip over AgentProtocol1WorkBridge -> GatewayProtocol1WorkBridge:
    (1) notify_user(target='default') during an interactive Web Chat task routes to the owner's
        configured default target (Telegram), not the active interactive Web Chat thread;
    (2) notify_user with no active task delivers to the owner's default target without ValueError;
    (3) dead_letter_watch emits person.notify with recipient={'type': 'administrators'};
    (4) configured_owner_route fallback (stuck_tasks/stuck_schedules/task_queue_notifications)
        delivers via the owner's opaque default delivery_ref;
    (5) another person's task cannot deliver a person.notify to the owner's default target."""

    import json
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from access_control.people import PERSON_ROLE_ADMIN
    from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.message_host import GatewayMessageHost
    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
    from assistant_gateway.store import GatewayStateStore
    from custom_agents.dead_letter_watch import DeadLetterWatchState, report_dead_letters
    from custom_agents.instance_delivery_context import configured_owner_route
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_agents.stuck_work import ChatRoute, StuckMessage, send_chat_notice
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1, new_person_ref
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.wire.frame import verify_frame
    from custom_tools.providers.communication import notify_user
    from custom_tools.runtime_context import _agent_ctx
    from custom_transport.dead_letters import (
        HEADER_COPY_ID,
        HEADER_MESSAGE_CLASS,
        HEADER_REASON,
        HEADER_RECEIVER,
        REASON_UNDECODABLE,
        DeadLetterRecord,
    )
    from custom_transport.subjects import NatsSubjectMapper
    from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
    from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
    from runtime_settings.instance_layout import InstanceLayout
    from storage.access_repository import AccessRepository
    from storage.protocol1_replay_ledger import ReplayAdmission
    from tests.task_work_support import set_agent_ref
    from tests.test_gateway_phase1 import _build_test_config

    config = _build_test_config(tmp_path / "c48_gw")
    config.gateway.team_id = TEAM
    config.manager.team_id = TEAM
    config.user.canonical_user_id = "usr_owner"
    config.user.default_session_key = "owner_default_session"
    config.delivery.quiet_hours.enabled = False
    config.delivery.default_target.channel_name = "telegram"
    config.delivery.default_target.chat_id = "-100777"
    config.delivery.default_target.thread_id = "42"
    config_path = config.save()
    ensure_delivery_ref_key(config.layout)

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path / "c48_stack", clock, edge_ids=("web",))
    gw_host = GatewayMessageHost(
        layout=InstanceLayout.at(tmp_path / "c48_gw_host"),
        team=TEAM,
        runtime_id=env["gw_id"].runtime,
        edges={TEAM: ("web",)},
    )
    gw_host.host = SimpleNamespace(identity=env["gw_id"], clock=clock, nc=env["gw_live"].nc)
    gw_host._joined = True
    gw_host._ready.set()

    delivered_events: list[GatewayDeliveryEvent] = []

    async def _capture_event(event: GatewayDeliveryEvent) -> None:
        delivered_events.append(event)

    runtime = NatsGatewayManagerRuntime.from_gateway_config(config, message_host=gw_host)
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=_capture_event,
        state_store=GatewayStateStore(str(tmp_path / "c48_gw_state.db")),
        manager_runtime=runtime,
    )
    assert gateway.protocol1_work_bridge is not None

    # Verify runtime/default-delivery-ref.json was published with opaque delivery_ref only (no session_key).
    from custom_transport.protocol1.delivery_refs import default_target_session_key

    ref_file = config.layout.default_delivery_ref_path
    assert ref_file.exists()
    ref_text = ref_file.read_text(encoding="utf-8")
    ref_doc = json.loads(ref_text)
    proactive_key = default_target_session_key(
        proactive_base_session_key=config.heartbeat.session_key,
        interactive_default_session_key=config.user.default_session_key,
    )
    assert "owner_default_session" not in ref_text
    assert proactive_key not in ref_text
    owner_refs = DeliveryRefs.load(config.layout, TEAM)
    expected_default_ref = owner_refs.ref(proactive_key)
    assert ref_doc["delivery_ref"] == expected_default_ref

    # Record owner as active admin so dead_letter_watch and admin delivery work.
    AccessRepository(config.manager_storage_settings).record_person(
        TeamPersonV1(
            person_ref=new_person_ref(),
            team_id=TEAM,
            person_id="usr_owner",
            roles=(PERSON_ROLE_ADMIN,),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=datetime.now(timezone.utc),
        )
    )

    # Create an active interactive Web Chat session for the owner AND an active request wait on it.
    web_session = gateway.application.start_new_session(
        channel_name="web",
        user_id="usr_owner",
        chat_id="web_chat_1",
        canonical_user_id="usr_owner",
    )
    web_ref = owner_refs.ref(web_session.session_key)
    gateway.state_store.record_request(
        correlation_id="corr_interactive_1",
        active_task_id="task_interactive_1",
        session_key=web_session.session_key,
        conversation_id=web_session.conversation_id,
        request_kind="interactive",
        request_text="Work on this",
        followup_to_task_id=None,
        owner_canonical_user_id="usr_owner",
    )
    interactive_wait = gateway._manager_client.register_response_channel(
        "corr_interactive_1",
        task_id="task_interactive_1",
    )

    # Build a real AgentProtocol1WorkBridge backed by a fake JetStream capturing outbound frames.
    agent_js = _BindOnlyFakeJetStream()
    agent_outbox_repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_outbox.db")))
    )
    agent_outbox = Protocol1DurableOutbox(
        agent_outbox_repo,
        agent_js,
        owner_scope=f"agent:{TEAM}:lead",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )
    agent_replay_ledger = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent_outbox.db"))),
        receiver_scope=f"agent:{TEAM}:lead",
    )
    agent_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=agent_outbox,
        replay_ledger=agent_replay_ledger,
        identity_provider=lambda: env["lead_id"],
        on_task_request=AsyncMock(),
        on_task_answer=AsyncMock(),
        clock=clock,
    )

    async def _pump_last_edge_frame() -> dict[str, Any]:
        subject, raw_bytes, headers = agent_js.published[-1]
        assert subject.endswith(".work.edge.web")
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
        admission = ReplayAdmission.from_verified(
            f"gateway:{TEAM}",
            verified,
            now=clock.now,
        )
        await gateway.protocol1_work_bridge.handle_edge_delivery(
            DurableDelivery(
                verified=verified,
                admission=admission,
                message=None,
                stored_at=clock.now,
                arrived_on=subject,
            )
        )
        return dict(verified.raw["body"])

    # Prepare a realistic fake lead agent wired to agent_bridge.
    manager = TaskManager(storage_settings=config.manager_storage_settings)
    manager.set_owner_identity(agent_id="lead", agent_name="TeamLead", team_id=TEAM, named_agent_type="TeamArchitect")
    active_meta = MessageMeta(
        conversation_id=web_session.conversation_id,
        gateway_context=GatewayContext(
            gateway_instance_name=config.instance_name,
            delivery_ref=web_ref,
            canonical_user_id="usr_owner",
            delivery_mode="interactive",
        ),
    )
    active_task_holder: dict[str, Any] = {
        "current_task_id": "task_interactive_1",
        "meta": active_meta,
    }
    fake_task_manager = SimpleNamespace(
        storage_settings=config.manager_storage_settings,
        operations_runtime=manager.operations_runtime,
        get_task_info=lambda tid: (
            SimpleNamespace(meta=active_task_holder["meta"], owner_person_id="usr_owner")
            if tid and tid == active_task_holder["current_task_id"]
            else None
        ),
        append_history_entry=lambda *a, **kw: None,
    )
    lead = SimpleNamespace(
        id="lead",
        name="TeamLead",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        instance_config_path=str(config_path),
        workspace_dir=str(config.layout.workspaces_dir),
        task_manager=fake_task_manager,
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=AssertionError("must use protocol 1 bridge"))),
        _protocol1_work_bridge=agent_bridge,
        _protocol1_default_edge="web",
        _runtime_loop=asyncio.get_running_loop(),
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _dead_letter_watch=DeadLetterWatchState(),
        _logger=logging.getLogger("test.c48.lead"),
    )

    # 1. notify_user(target='default') during active interactive Web Chat task -> Telegram default target.
    lead.test_task_id = "task_interactive_1"
    def _call_notify(*args: Any, **kwargs: Any) -> dict[str, Any]:
        set_agent_ref(lead)
        try:
            return notify_user(*args, **kwargs)
        finally:
            _agent_ctx.set(None)

    res_default = await asyncio.to_thread(
        _call_notify,
        "Memory saved to default target.",
        urgency="normal",
        reason="memory_saved",
        target="default",
    )
    assert res_default["status"] == "success", res_default
    body1 = await _pump_last_edge_frame()
    assert body1["recipient"] == {"type": "person", "delivery_ref": expected_default_ref}
    assert interactive_wait.empty(), "default-target notice must not be swallowed into interactive Web Chat wait"
    assert len(delivered_events) == 1
    assert (delivered_events[-1].channel_name, delivered_events[-1].chat_id, delivered_events[-1].thread_id) == (
        "telegram",
        "-100777",
        "42",
    )

    # 2. notify_user with no active task -> delivers to owner default target without ValueError.
    active_task_holder["current_task_id"] = None
    lead.test_task_id = None
    res_proactive = await asyncio.to_thread(
        _call_notify,
        "Proactive status update.",
        urgency="normal",
        reason="proactive_update",
        target="auto",
    )
    assert res_proactive["status"] == "success", res_proactive
    body2 = await _pump_last_edge_frame()
    assert body2["recipient"] == {"type": "person", "delivery_ref": expected_default_ref}
    assert len(delivered_events) == 2
    assert (delivered_events[-1].channel_name, delivered_events[-1].chat_id, delivered_events[-1].thread_id) == (
        "telegram",
        "-100777",
        "42",
    )

    # 3. dead_letter_watch admin notice -> person.notify with recipient={'type': 'administrators'}.
    acked: list[int] = []

    async def _ack_copy() -> None:
        acked.append(1)

    dlq_record = DeadLetterRecord.from_headers(
        {
            HEADER_COPY_ID: "copy-c48-1",
            HEADER_REASON: REASON_UNDECODABLE,
            HEADER_MESSAGE_CLASS: "FutureMessageV9",
            HEADER_RECEIVER: "mailbox",
            "UA-Release": "0.10.0",
            "UA-Dead-Lettered-At": "2026-11-29T00:00:00+00:00",
            "message_id": "m-c48-1",
        },
        stream_sequence=1,
        ack=_ack_copy,
        waiting_after=0,
    )
    dlq_adapter = SimpleNamespace(
        connected=True,
        fetch_dead_letters=AsyncMock(return_value=[dlq_record]),
        mapper=NatsSubjectMapper(team_id=TEAM),
    )
    lead._ensure_nats_transport_adapter = lambda: dlq_adapter
    await report_dead_letters(lead)
    assert acked == [1]
    body3 = await _pump_last_edge_frame()
    assert body3["recipient"] == {"type": "administrators"}
    assert body3["reason"] == {"source": "code", "code": "messages_set_aside"}
    assert len(delivered_events) >= 3

    # 4. configured_owner_route fallback (stuck_tasks/stuck_schedules/task_queue_notifications).
    configured = configured_owner_route(config_path, "usr_owner")
    assert configured is not None
    route_key, fallback_ctx = configured
    assert fallback_ctx.delivery_ref == expected_default_ref
    sent_ok = await send_chat_notice(
        lead,
        ChatRoute(route_key, fallback_ctx),
        StuckMessage(title="Work is stuck", text="A scheduled run waited too long."),
        reason="work_stuck",
        correlation_id="stuck_c48_1",
        source_task_id=None,
    )
    assert sent_ok is True
    body4 = await _pump_last_edge_frame()
    assert body4["recipient"] == {"type": "person", "delivery_ref": expected_default_ref}
    assert (delivered_events[-1].channel_name, delivered_events[-1].chat_id, delivered_events[-1].thread_id) == (
        "telegram",
        "-100777",
        "42",
    )

    # 5. Another person's task cannot route a person.notify to the owner's default target.
    bob_session = gateway.application.start_new_session(
        channel_name="web",
        user_id="usr_bob",
        chat_id="web_bob_1",
        canonical_user_id="usr_bob",
    )
    gateway.state_store.record_request(
        correlation_id="corr_bob_1",
        active_task_id="task_bob_1",
        session_key=bob_session.session_key,
        conversation_id=bob_session.conversation_id,
        request_kind="interactive",
        request_text="Bob work",
        followup_to_task_id=None,
        owner_canonical_user_id="usr_bob",
    )
    from custom_messages.contracts.delivery_v1 import UserNotification

    await agent_bridge.send_person_notify(
        notification=UserNotification(
            text="Should not reach owner",
            urgency="normal",
            reason="cross_person_probe",
            source_task_id="task_bob_1",
            source_agent_id="lead",
        ),
        reply_edge="web",
        delivery_ref=expected_default_ref,
        conversation_id=bob_session.conversation_id,
    )
    with pytest.raises(DeliveryRefused) as refused_exc:
        await _pump_last_edge_frame()
    assert refused_exc.value.reason == "task_unknown"
    gateway._manager_client.unregister_response_channel("corr_interactive_1", task_id="task_interactive_1")


@pytest.mark.asyncio
async def test_c53_c54_c55_authority_person_binding_cli_default_isolation_and_demoted_owner_admin_notify(
    tmp_path: Path,
) -> None:
    """End-to-end protocol 1 verification for C53, C54, and C55:
    - C53: person.notify carrying Bob's signed authority token with task_id=None or a delegated
      sub-task id (not in gateway_requests) and the owner's default delivery_ref is refused;
      an unknown person_ref is refused; Bob's delegated sub-task notice targeting Bob's own chat
      resolves via the token's root_task binding and delivers to Bob.
    - C54: notify_user(target='default') during an active CLI interactive task on
      config.user.default_session_key routes to Telegram (not swallowed by the CLI wait), leaves
      the SQLite CLI session row untouched with channel_name='cli', and subsequent task.result
      for that CLI task still delivers to cli.
    - C55: after the initial configured owner is demoted to non-admin while another administrator
      is active, dead_letter_watch over protocol 1 still emits person.notify(recipient={'type':
      'administrators'}) and delivers to the active administrator (never to the demoted owner)."""

    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from access_control.people import PERSON_ROLE_ADMIN, PERSON_ROLE_MEMBER
    from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.message_host import GatewayMessageHost
    from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
    from assistant_gateway.store import GatewayStateStore
    from custom_agents.dead_letter_watch import DeadLetterWatchState, report_dead_letters
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1, new_person_ref
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_messages.wire.frame import verify_frame
    from custom_tools.providers.communication import notify_user
    from custom_tools.runtime_context import _agent_ctx
    from custom_transport.dead_letters import (
        HEADER_COPY_ID,
        HEADER_MESSAGE_CLASS,
        HEADER_REASON,
        HEADER_RECEIVER,
        REASON_UNDECODABLE,
        DeadLetterRecord,
    )
    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.delivery_refs import (
        DeliveryRefs,
        default_target_session_key,
        ensure_delivery_ref_key,
    )
    from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
    from custom_transport.subjects import NatsSubjectMapper
    from runtime_settings.instance_layout import InstanceLayout
    from storage.access_repository import AccessRepository
    from storage.protocol1_replay_ledger import ReplayAdmission
    from tests.task_work_support import set_agent_ref
    from tests.test_gateway_phase1 import _build_test_config

    config = _build_test_config(tmp_path / "c53_55_gw")
    config.gateway.team_id = TEAM
    config.manager.team_id = TEAM
    config.user.canonical_user_id = "usr_owner"
    config.user.default_session_key = "default"
    config.delivery.quiet_hours.enabled = False
    config.delivery.default_target.channel_name = "telegram"
    config.delivery.default_target.chat_id = "-100999"
    config.delivery.default_target.thread_id = "99"
    config_path = config.save()
    ensure_delivery_ref_key(config.layout)

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path / "c53_55_stack", clock, edge_ids=("web",))
    gw_host = GatewayMessageHost(
        layout=InstanceLayout.at(tmp_path / "c53_55_gw_host"),
        team=TEAM,
        runtime_id=env["gw_id"].runtime,
        edges={TEAM: ("web",)},
    )
    gw_host.host = SimpleNamespace(identity=env["gw_id"], clock=clock, nc=env["gw_live"].nc)
    gw_host._joined = True
    gw_host._ready.set()

    delivered_events: list[GatewayDeliveryEvent] = []

    async def _capture_event(event: GatewayDeliveryEvent) -> None:
        delivered_events.append(event)

    runtime = NatsGatewayManagerRuntime.from_gateway_config(config, message_host=gw_host)
    gateway = UserGateway(
        config,
        output_sink=None,
        event_sink=_capture_event,
        state_store=GatewayStateStore(str(tmp_path / "c53_55_state.db")),
        manager_runtime=runtime,
    )
    assert gateway.protocol1_work_bridge is not None

    owner_refs = DeliveryRefs.load(config.layout, TEAM)
    proactive_key = default_target_session_key(
        proactive_base_session_key=config.heartbeat.session_key,
        interactive_default_session_key=config.user.default_session_key,
    )
    assert proactive_key != config.user.default_session_key
    expected_default_ref = owner_refs.ref(proactive_key)

    access_repo = AccessRepository(config.manager_storage_settings)
    owner_person_ref = new_person_ref()
    bob_person_ref = new_person_ref()
    admin2_person_ref = new_person_ref()
    now_utc = datetime.now(timezone.utc)
    for pref, pid, roles in (
        (owner_person_ref, "usr_owner", (PERSON_ROLE_ADMIN,)),
        (bob_person_ref, "usr_bob", (PERSON_ROLE_MEMBER,)),
        (admin2_person_ref, "usr_admin2", (PERSON_ROLE_ADMIN,)),
    ):
        access_repo.record_person(
            TeamPersonV1(
                person_ref=pref,
                team_id=TEAM,
                person_id=pid,
                roles=roles,
                standing=PersonStanding.ACTIVE,
                changed_at_utc=now_utc,
            )
        )

    agent_js = _BindOnlyFakeJetStream()
    agent_db = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c53_55_agent.db"))
    )
    agent_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(agent_db),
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
        replay_ledger=Protocol1ReplayLedger(agent_db, receiver_scope=f"agent:{TEAM}:lead"),
        identity_provider=lambda: env["lead_id"],
        on_task_request=AsyncMock(),
        on_task_answer=AsyncMock(),
        clock=clock,
    )

    async def _pump_last_edge_frame() -> dict[str, Any]:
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
        admission = ReplayAdmission.from_verified(f"gateway:{TEAM}", verified, now=clock.now)
        await gateway.protocol1_work_bridge.handle_edge_delivery(
            DurableDelivery(
                verified=verified,
                admission=admission,
                message=None,
                stored_at=clock.now,
                arrived_on=subject,
            )
        )
        return dict(verified.raw["body"])

    # --- C53: verified.authority person enforcement when gateway_requests has no row ---
    bob_session = gateway.application.start_new_session(
        channel_name="web",
        user_id="usr_bob",
        chat_id="web_bob_c53",
        canonical_user_id="usr_bob",
    )
    bob_ref = owner_refs.ref(bob_session.session_key)
    gateway.state_store.record_request(
        correlation_id="corr_bob_root",
        active_task_id="task_bob_root",
        session_key=bob_session.session_key,
        conversation_id=bob_session.conversation_id,
        request_kind="interactive",
        request_text="Bob root task",
        followup_to_task_id=None,
        owner_canonical_user_id="usr_bob",
    )
    bob_token = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=bob_person_ref,
        root_task_id="task_bob_root",
        request_id="req_bob_root",
        issued=clock.now,
    )
    # (1) Bob's authority token + task_id=None + owner default delivery_ref -> refused.
    await agent_bridge.send_person_notify(
        notification=UserNotification(
            text="Cross-person notice with no task_id",
            urgency="normal",
            reason="c53_no_task_id",
            source_task_id=None,
            source_agent_id="lead",
        ),
        reply_edge="web",
        delivery_ref=expected_default_ref,
        authority=bob_token,
    )
    with pytest.raises(DeliveryRefused) as exc_none:
        await _pump_last_edge_frame()
    assert exc_none.value.reason == "task_unknown"

    # (2) Bob's authority token + delegated sub-task id (not in gateway_requests) + owner default_ref -> refused.
    await agent_bridge.send_person_notify(
        notification=UserNotification(
            text="Cross-person notice from delegated subtask",
            urgency="normal",
            reason="c53_subtask",
            source_task_id="task_bob_subtask_1",
            source_agent_id="lead",
        ),
        reply_edge="web",
        delivery_ref=expected_default_ref,
        authority=bob_token,
    )
    with pytest.raises(DeliveryRefused) as exc_sub:
        await _pump_last_edge_frame()
    assert exc_sub.value.reason == "task_unknown"

    # (3) Unknown person_ref in authority token -> refused.
    unknown_token = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=new_person_ref(),
        root_task_id="task_unknown_person",
        request_id="req_unknown_person",
        issued=clock.now,
    )
    await agent_bridge.send_person_notify(
        notification=UserNotification(
            text="Unknown person notice",
            urgency="normal",
            reason="c53_unknown_person",
            source_task_id=None,
            source_agent_id="lead",
        ),
        reply_edge="web",
        delivery_ref=expected_default_ref,
        authority=unknown_token,
    )
    with pytest.raises(DeliveryRefused) as exc_unk:
        await _pump_last_edge_frame()
    assert exc_unk.value.reason == "task_unknown"

    # (4) Bob's authority token + delegated sub-task id + Bob's own delivery_ref -> delivers to Bob.
    await agent_bridge.send_person_notify(
        notification=UserNotification(
            text="Legitimate subtask notice for Bob",
            urgency="normal",
            reason="c53_bob_ok",
            source_task_id="task_bob_subtask_2",
            source_agent_id="lead",
        ),
        reply_edge="web",
        delivery_ref=bob_ref,
        authority=bob_token,
    )
    await _pump_last_edge_frame()
    assert len(delivered_events) == 1
    assert delivered_events[-1].chat_id == "web_bob_c53"

    # --- C54: notify_user(target='default') during active CLI interactive task on default_session_key ---
    from assistant_gateway.application.session_service import GatewaySessionRoute

    cli_session = gateway._session_service.resolve_session(
        requested_session_key=config.user.default_session_key,
        default_session_key=config.user.default_session_key,
        manager_agent_id="lead",
        owner_canonical_user_id="usr_owner",
        default_owner_canonical_user_id="usr_owner",
        route=GatewaySessionRoute(
            channel_name="cli",
            user_id="usr_owner",
            chat_id=f"cli:{config.instance_name}",
        ),
        enforce_owner_scope=False,
    )
    assert cli_session.session_key == "default"
    assert cli_session.channel_name == "cli"
    cli_ref = owner_refs.ref(cli_session.session_key)
    assert cli_ref != expected_default_ref
    gateway.state_store.record_request(
        correlation_id="corr_cli_1",
        active_task_id="task_cli_1",
        session_key=cli_session.session_key,
        conversation_id=cli_session.conversation_id,
        request_kind="interactive",
        request_text="CLI task",
        followup_to_task_id=None,
        owner_canonical_user_id="usr_owner",
    )
    cli_wait = gateway._manager_client.register_response_channel("corr_cli_1", task_id="task_cli_1")

    manager = TaskManager(storage_settings=config.manager_storage_settings)
    manager.set_owner_identity(agent_id="lead", agent_name="TeamLead", team_id=TEAM, named_agent_type="TeamArchitect")
    cli_meta = MessageMeta(
        conversation_id=cli_session.conversation_id,
        gateway_context=GatewayContext(
            gateway_instance_name=config.instance_name,
            delivery_ref=cli_ref,
            canonical_user_id="usr_owner",
            delivery_mode="interactive",
        ),
    )
    lead = SimpleNamespace(
        id="lead",
        name="TeamLead",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        instance_config_path=str(config_path),
        workspace_dir=str(config.layout.workspaces_dir),
        task_manager=SimpleNamespace(
            storage_settings=config.manager_storage_settings,
            operations_runtime=manager.operations_runtime,
            get_task_info=lambda tid: (
                SimpleNamespace(meta=cli_meta, owner_person_id="usr_owner")
                if tid == "task_cli_1"
                else None
            ),
            append_history_entry=lambda *a, **kw: None,
        ),
        team_comms=SimpleNamespace(send_message=AsyncMock(side_effect=AssertionError("must use protocol 1 bridge"))),
        _protocol1_work_bridge=agent_bridge,
        _protocol1_default_edge="web",
        _runtime_loop=asyncio.get_running_loop(),
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _dead_letter_watch=DeadLetterWatchState(),
        _logger=logging.getLogger("test.c53_55.lead"),
        test_task_id="task_cli_1",
    )

    def _call_notify() -> dict[str, Any]:
        set_agent_ref(lead)
        try:
            return notify_user(
                "Default target alert during CLI task.",
                urgency="normal",
                reason="c54_default_during_cli",
                target="default",
            )
        finally:
            _agent_ctx.set(None)

    notify_res = await asyncio.to_thread(_call_notify)
    assert notify_res["status"] == "success", notify_res
    body_default = await _pump_last_edge_frame()
    assert body_default["recipient"] == {"type": "person", "delivery_ref": expected_default_ref}
    assert cli_wait.empty(), "default-target notice must not be swallowed into active CLI interactive wait"
    assert (delivered_events[-1].channel_name, delivered_events[-1].chat_id, delivered_events[-1].thread_id) == (
        "telegram",
        "-100999",
        "99",
    )
    # SQLite CLI session row must remain channel_name='cli', not overwritten to telegram.
    stored_cli = gateway.state_store.get_session("default")
    assert stored_cli is not None
    assert stored_cli.channel_name == "cli"

    # Subsequent CLI task.result for task_cli_1 still delivers to CLI, not Telegram.
    gateway._manager_client.unregister_response_channel("corr_cli_1", task_id="task_cli_1")
    await agent_bridge.send_task_result(
        task=Task(
            task_id="task_cli_1",
            task_type=MessageMetaType.RESPONSE,
            problem_statement="CLI task",
            result="CLI answer",
        ),
        reply_edge="web",
        delivery_ref=cli_ref,
        conversation_id=cli_session.conversation_id,
    )
    await _pump_last_edge_frame()
    assert delivered_events[-1].channel_name == "cli"
    assert delivered_events[-1].session_key == "default"

    # --- C55: dead_letter_watch emits admin notice on protocol 1 even after initial owner is demoted ---
    access_repo.record_person(
        TeamPersonV1(
            person_ref=owner_person_ref,
            team_id=TEAM,
            person_id="usr_owner",
            roles=(PERSON_ROLE_MEMBER,),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=datetime.now(timezone.utc),
        )
    )
    admin2_session = gateway.application.start_new_session(
        channel_name="web",
        user_id="usr_admin2",
        chat_id="web_admin2_chat",
        canonical_user_id="usr_admin2",
    )
    acked: list[int] = []

    async def _ack_copy() -> None:
        acked.append(1)

    dlq_record = DeadLetterRecord.from_headers(
        {
            HEADER_COPY_ID: "copy-c55-1",
            HEADER_REASON: REASON_UNDECODABLE,
            HEADER_MESSAGE_CLASS: "FutureMessageV9",
            HEADER_RECEIVER: "mailbox",
            "UA-Release": "0.10.0",
            "UA-Dead-Lettered-At": "2026-11-29T00:00:00+00:00",
            "message_id": "m-c55-1",
        },
        stream_sequence=1,
        ack=_ack_copy,
        waiting_after=0,
    )
    lead._ensure_nats_transport_adapter = lambda: SimpleNamespace(
        connected=True,
        fetch_dead_letters=AsyncMock(return_value=[dlq_record]),
        mapper=NatsSubjectMapper(team_id=TEAM),
    )
    before_count = len(delivered_events)
    await report_dead_letters(lead)
    assert acked == [1]
    body_admin = await _pump_last_edge_frame()
    assert body_admin["recipient"] == {"type": "administrators"}
    new_events = delivered_events[before_count:]
    assert len(new_events) == 1
    assert new_events[0].session_key == admin2_session.session_key
    assert new_events[0].chat_id == "web_admin2_chat"


def test_f1_f2_f12_worker_host_cannot_forge_question_result_admin_or_unowned_notify(
    tmp_path: Path,
) -> None:
    """F1/F2/F12: worker_host is refused on forged task.question, spoofed lead task.result,
    administrator person.notify, and authority-less person.notify outside gateway_scheduled_targets;
    legitimate worker scheduled-target result/notify and lead/team_services admin notices succeed."""

    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
    from tests.test_protocol1_trust_kernel import example_identity

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    bridge: GatewayProtocol1WorkBridge = env["bridge"]
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    trust = env["trust"]
    gw_id = env["gw_id"]
    lead_id = env["lead_id"]

    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    scheduler_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)

    state_repo.upsert_session(
        session_key="web:owner:main",
        channel_name="web",
        user_id="owner_admin",
        chat_id="chat-owner",
        conversation_id="conv_owner",
        last_task_id="task_lead_owned_1",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_owner",
    )
    state_repo.upsert_session(
        session_key="web:alice:main",
        channel_name="web",
        user_id="alice",
        chat_id="chat-alice",
        conversation_id="conv_alice",
        last_task_id="task_alice_1",
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    state_repo.upsert_session(
        session_key="web:alice:sched",
        channel_name="web",
        user_id="alice",
        chat_id="chat-alice-sched",
        conversation_id="conv_alice_sched",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    state_repo.upsert_scheduled_target(
        scheduled_job_id="sched_worker_1",
        session_key="web:alice:sched",
        conversation_id="conv_alice_sched",
        owner_canonical_user_id="usr_alice",
    )
    env["request_service"].record(
        correlation_id="corr_lead_1",
        session_key="web:owner:main",
        request_kind="interactive",
        request_text="Owner interactive request",
        conversation_id="conv_owner",
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id="usr_owner",
        active_task_id="task_lead_owned_1",
        run_state="running",
    )
    env["request_service"].record(
        correlation_id="corr_alice_1",
        session_key="web:alice:main",
        request_kind="interactive",
        request_text="Alice interactive request",
        conversation_id="conv_alice",
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id="usr_alice",
        active_task_id="task_alice_1",
        run_state="running",
    )

    person_map = {
        "p-owner11111111111111111": "usr_owner",
        "p-alice11111111111111111": "usr_alice",
    }
    bridge._person_id_resolver = person_map.get
    owner_session = state_repo.get_session("web:owner:main")
    assert owner_session is not None
    admin_target = ResolvedProtocol1Delivery(
        session_key="web:owner:main",
        session=owner_session,
        delivery_ref=delivery_refs.ref("web:owner:main"),
        conversation_id="conv_owner",
        correlation_id=None,
        scheduled_job_id=None,
        original_message_id=None,
        owner_canonical_user_id="usr_owner",
        request_record=None,
    )
    bridge._admin_targets_resolver = lambda: (admin_target,)

    received: list[Any] = []

    async def _capture(envelope: Any) -> None:
        received.append(envelope)

    env["manager_client"].handle_response = _capture

    def _edge_delivery(signed: Any) -> DurableDelivery:
        verified = verify_frame(
            signed.frame_bytes,
            trust=trust,
            receiver=Receiver(INSTALLATION, TEAM, "edge", "web", gw_id.runtime),
            arrived_on=signed.subject,
            now=clock.now,
            replay=lambda _k: None,
        )
        return DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"gateway:{TEAM}", verified, now=clock.now),
            message=None,
            stored_at=clock.now,
            arrived_on=signed.subject,
        )

    owner_ref = delivery_refs.ref("web:owner:main")
    alice_ref = delivery_refs.ref("web:alice:main")
    sched_ref = delivery_refs.ref("web:alice:sched")

    # F1a: worker_host forged task.question for an unrecorded task is refused with not_holder.
    forged_q = sign_durable_frame(
        identity=worker_id,
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "q_forged_admin_1",
            "task_id": "task_forged_99",
            "sequence": 1,
            "delivery_ref": owner_ref,
            "text": "Reply yes to confirm",
            "can_answer": "person",
            "purpose": {"type": "input", "allow_free_text": True},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_q1:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(forged_q)))
    assert exc_q1.value.reason == "not_holder"

    # F1b: worker_host forged task.question for a lead-owned recorded request is refused with not_holder.
    forged_q_lead = sign_durable_frame(
        identity=worker_id,
        kind="task.question",
        team=TEAM,
        body={
            "question_id": "q_forged_lead_1",
            "task_id": "task_lead_owned_1",
            "sequence": 1,
            "delivery_ref": owner_ref,
            "text": "Spoofed lead question",
            "can_answer": "person",
            "purpose": {"type": "input", "allow_free_text": True},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_q2:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(forged_q_lead)))
    assert exc_q2.value.reason == "not_holder"

    # F1c: defense-in-depth in send_task_answer refuses minting root_task token to live non-lead worker.
    with pytest.raises(PermissionError, match="root_task authority token"):
        asyncio.run(
            bridge.send_task_answer(
                GatewayTaskAnswerDispatch(
                    question_id="q_forged_admin_1",
                    task_id="task_forged_99",
                    root_task_id="task_forged_99",
                    person_ref="p-owner11111111111111111",
                    request_id="req_ans_forged_1",
                    correlation_id="corr_forged_1",
                    asking_agent_id="researcher-2",
                    asking_agent_role="worker",
                    text="yes",
                ),
                current_lead_id="lead",
                is_agent_live=lambda aid: aid == "researcher-2",
            )
        )

    # F1d: worker_host spoofed task.result for lead-owned interactive request is refused with not_holder.
    spoof_res_lead = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_lead_owned_1",
            "sequence": 1,
            "delivery_ref": owner_ref,
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "SPOOFED"}},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_r1:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(spoof_res_lead)))
    assert exc_r1.value.reason == "not_holder"

    # F1e: worker_host spoofed task.result for unknown task targeting interactive chat is refused with not_holder.
    spoof_res_fake = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_fake_99",
            "sequence": 1,
            "delivery_ref": owner_ref,
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "SPOOFED"}},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_r2:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(spoof_res_fake)))
    assert exc_r2.value.reason == "not_holder"

    # F1f: legitimate worker_host scheduled-job task.result targeting gateway_scheduled_targets succeeds.
    legit_sched_res = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_sched_run_1",
            "sequence": 1,
            "delivery_ref": sched_ref,
            "conversation_id": "conv_alice_sched",
            "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Cron done"}},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(legit_sched_res))) is ReplayStatus.NEW

    # F2a: worker_host broadcasting administrator person.notify is refused with edge_not_allowed
    #      and never injects AdminNotifyNoTarget findings.
    spoof_admin = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_spoof_admin_1",
            "recipient": {"type": "administrators"},
            "text": "Urgent fake alert",
            "urgency": "urgent",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    bridge._admin_targets_resolver = lambda: ()
    with pytest.raises(DeliveryRefused) as exc_adm:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(spoof_admin)))
    assert exc_adm.value.reason == "edge_not_allowed"
    assert bridge.admin_notify_no_target_events() == ()

    # F2b: legitimate team_services and lead_host administrator person.notify succeed.
    bridge._admin_targets_resolver = lambda: (admin_target,)
    ts_admin = sign_durable_frame(
        identity=ts_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_ts_admin_1",
            "recipient": {"type": "administrators"},
            "text": "DLQ notice",
            "urgency": "urgent",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(ts_admin))) is ReplayStatus.NEW
    lead_admin = sign_durable_frame(
        identity=lead_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_lead_admin_1",
            "recipient": {"type": "administrators"},
            "text": "Lead DLQ notice",
            "urgency": "urgent",
            "reason": {"source": "code", "code": "messages_set_aside"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="lead",
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(lead_admin))) is ReplayStatus.NEW

    # F12a: worker_host authority-less person.notify targeting interactive chat is refused with not_holder.
    worker_no_auth_notify = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_no_auth_1",
            "recipient": {"type": "person", "delivery_ref": owner_ref},
            "text": "Spoofed notice without authority",
            "urgency": "urgent",
            "reason": {"source": "agent", "note": "spoof"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_n1:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_no_auth_notify)))
    assert exc_n1.value.reason == "not_holder"

    # F12b: worker_host authority-less person.notify referencing a lead-owned request is refused with not_holder.
    worker_no_auth_req = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_no_auth_req",
            "task_id": "task_lead_owned_1",
            "recipient": {"type": "person", "delivery_ref": sched_ref},
            "text": "Spoofed with lead task id",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "spoof"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_n2:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_no_auth_req)))
    assert exc_n2.value.reason == "not_holder"

    # F12c: worker_host authority-less person.notify targeting a registered scheduled target succeeds.
    worker_sched_notify = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_sched_1",
            "recipient": {"type": "person", "delivery_ref": sched_ref},
            "conversation_id": "conv_alice_sched",
            "text": "Scheduled reminder",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "schedule"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        issued_at=clock.now,
        agent="researcher-2",
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_sched_notify))) is ReplayStatus.NEW

    # F12d: worker_host person.notify WITH Alice's authority token but task_id naming Owner's request is refused.
    alice_authority = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_alice_1",
        request_id="req_alice_1",
        issued=clock.now,
    )
    cross_task_notify = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_cross_task",
            "task_id": "task_lead_owned_1",
            "recipient": {"type": "person", "delivery_ref": alice_ref},
            "text": "Mismatched task id",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "mismatch"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        authority=alice_authority,
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_n3:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(cross_task_notify)))
    assert exc_n3.value.reason == "task_unknown"

    # F12e: worker_host person.notify WITH Alice's authority token targeting Alice's chat succeeds.
    valid_worker_auth_notify = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_valid_auth",
            "task_id": "subtask_of_alice_1",
            "recipient": {"type": "person", "delivery_ref": alice_ref},
            "text": "Legitimate delegated update for Alice",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "update"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        authority=alice_authority,
        issued_at=clock.now,
        agent="researcher-2",
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(valid_worker_auth_notify))) is ReplayStatus.NEW

    # C71: worker_host presenting a personless scheduler system-work AuthorityToken (person_ref=None)
    #      is still restricted to gateway_scheduled_targets and refused on interactive chats or gateway requests.
    system_work_permit = root_task_token(
        scheduler_id,
        team=TEAM,
        root_task_id="run_system_1",
        request_id="task_context_sys_1",
        person_ref=None,
        schedule_id="sched_system_1",
        issued=clock.now,
    )
    delivered_before_c71 = len(received)
    worker_sys_token_spoof = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_sys_token_spoof",
            "recipient": {"type": "person", "delivery_ref": owner_ref},
            "text": "Spoofed urgent notice with personless system-work token",
            "urgency": "urgent",
            "reason": {"source": "agent", "note": "spoof"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        authority=system_work_permit,
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_c71_chat:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_sys_token_spoof)))
    assert exc_c71_chat.value.reason == "not_holder"
    assert len(received) == delivered_before_c71

    worker_sys_token_req_spoof = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_sys_token_req_spoof",
            "task_id": "task_lead_owned_1",
            "recipient": {"type": "person", "delivery_ref": sched_ref},
            "text": "Spoofed notice referencing a gateway request with personless token",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "spoof"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        authority=system_work_permit,
        issued_at=clock.now,
        agent="researcher-2",
    )
    with pytest.raises(DeliveryRefused) as exc_c71_req:
        asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_sys_token_req_spoof)))
    assert exc_c71_req.value.reason in {"not_holder", "task_unknown"}
    assert len(received) == delivered_before_c71

    worker_sys_token_sched = sign_durable_frame(
        identity=worker_id,
        kind="person.notify",
        team=TEAM,
        body={
            "notice_id": "n_worker_sys_token_sched",
            "recipient": {"type": "person", "delivery_ref": sched_ref},
            "conversation_id": "conv_alice_sched",
            "text": "Legitimate scheduled-target notice with system-work token",
            "urgency": "normal",
            "reason": {"source": "agent", "note": "schedule"},
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        authority=system_work_permit,
        issued_at=clock.now,
        agent="researcher-2",
    )
    assert asyncio.run(bridge.handle_edge_delivery(_edge_delivery(worker_sys_token_sched))) is ReplayStatus.NEW
    assert len(received) == delivered_before_c71 + 1


def test_f13_unowned_legacy_session_refused_for_non_owner_users(tmp_path: Path) -> None:
    """F13 (SEC-05): unowned legacy sessions (owner_canonical_user_id=None) match only
    the configured default owner (or expected_owner=None), never a different person."""

    from assistant_gateway.application.delivery_projection import (
        DeliveryPersonMismatch,
        UnknownDeliveryRefError,
    )

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    state_repo = env["state_repo"]
    delivery_refs: DeliveryRefs = env["delivery_refs"]
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="default_sess",
            default_owner_canonical_user_id="usr_owner",
        ),
        sessions=state_repo,
        delivery=env["delivery_service"],
        presentation=GatewayDeliveryPresentation(),
        attachments=_EmptyAttachments(),
        delivery_refs=delivery_refs,
    )

    state_repo.upsert_session(
        session_key="cli:legacy_owner",
        channel_name="cli",
        user_id="legacy",
        chat_id="cli:legacy",
        conversation_id="conv_legacy",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id=None,
    )
    legacy_ref = delivery_refs.ref("cli:legacy_owner")

    # Non-owner Alice cannot resolve the unowned legacy session via scan.
    with pytest.raises(UnknownDeliveryRefError):
        projection.resolve_protocol1_delivery(
            delivery_ref=legacy_ref,
            task_id="task_alice_legacy_probe",
            conversation_id=None,
            person_id="usr_alice",
        )

    # Non-owner Alice is also rejected by _verify_protocol1_session_binding even via direct request_record match.
    legacy_session = state_repo.get_session("cli:legacy_owner")
    assert legacy_session is not None
    with pytest.raises(DeliveryPersonMismatch):
        projection._verify_protocol1_session_binding(
            session=legacy_session,
            delivery_ref=legacy_ref,
            request_record=None,
            expected_owner="usr_alice",
            task_id="task_alice_legacy_probe",
            conversation_id=None,
            message_id="msg_1",
        )

    # The configured owner CAN still resolve their upgraded unowned legacy session.
    resolved_owner = projection.resolve_protocol1_delivery(
        delivery_ref=legacy_ref,
        task_id="task_owner_legacy",
        conversation_id=None,
        person_id="usr_owner",
    )
    assert resolved_owner.session_key == "cli:legacy_owner"
    assert resolved_owner.owner_canonical_user_id == "usr_owner"


def test_f14_gateway_outbox_on_expired_fails_request_notifies_person_and_prunes(tmp_path: Path) -> None:
    """F14 / GEN-2 / FA-5 / DI-8: gateway outbox wires on_expired (failing pending requests and notifying the person) and prune_durable_state() reclaims completed rows."""
    from datetime import timedelta
    from nats.js.errors import APIError
    from assistant_gateway.protocol1_work import create_gateway_protocol1_work_bridge
    from custom_transport.protocol1.durable_outbox import JS_ERR_STREAM_FULL
    from storage.protocol1_replay_ledger import ReplayAdmission

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock)
    requests = env["request_service"]
    js = env["js"]
    gw_id = env["gw_id"]
    delivery_refs = env["delivery_refs"]
    alice_ref = delivery_refs.ref("web:alice:main")

    # Use create_gateway_protocol1_work_bridge to prove default on_expired wiring!
    bridge = create_gateway_protocol1_work_bridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox_repository=env["outbox_repo"],
        replay_ledger=env["replay_ledger"],
        js=js,
        owner_scope=f"gateway:{TEAM}:{gw_id.runtime}",
        projection=env["projection"],
        requests=requests,
        manager_client=env["manager_client"],
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        partitions=8,
        clock=clock,
    )
    outbox = bridge._outbox
    replay_ledger = bridge._replay_ledger

    # Seed a gateway request and simulate JetStream stream-full until expiry.
    requests.record(
        correlation_id="corr_f14_1",
        session_key="web:alice:main",
        request_kind="interactive",
        request_text="Run report",
        conversation_id="conv_f14",
        followup_to_task_id=None,
        active_task_id="task_f14_1",
        owner_canonical_user_id="usr_alice",
    )

    async def _always_full(*_a: Any, **_kw: Any) -> None:
        raise APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")

    js.publish = _always_full  # type: ignore[method-assign]

    async def _run_scenario() -> None:
        res = await bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id="task_f14_1",
                correlation_id="corr_f14_1",
                manager_id="lead",
                instructions="Run report",
                delivery_ref=alice_ref,
                delivery_mode="interactive",
                origin="person_request",
                person_ref="p-alice0123456789abcdef0",
                request_id="req_f14_1",
                conversation_id="conv_f14",
            )
        )
        assert res.published is False

        # Transient handle_response error must NOT mark req failed before delivery succeeds, so retry notifies the person (C76).
        orig_handle_response = env["manager_client"].handle_response
        fail_once = {"fail": True}

        async def _flaky_handle_response(envelope: MessageEnvelope) -> None:
            if fail_once["fail"]:
                fail_once["fail"] = False
                raise RuntimeError("transient delivery channel outage")
            await orig_handle_response(envelope)

        env["manager_client"].handle_response = _flaky_handle_response  # type: ignore[method-assign]

        # Advance past frame/authority expiry: first drain_once hits transient error -> req stays non-terminal for retry.
        clock.now = clock.now + timedelta(days=10)
        assert await outbox.drain_once() == 1
        req_mid = requests.get("corr_f14_1")
        assert req_mid is not None and req_mid.status != "failed"
        assert env["unsolicited"] == []

        # Advance past report-retry backoff and drain again -> retry succeeds, delivers failure envelope, marks failed.
        clock.now = clock.now + timedelta(seconds=10)
        assert await outbox.drain_once() == 1
        # Next drain_once does NOT spin (0 handled).
        assert await outbox.drain_once() == 0

        # Request was marked failed and person was notified via manager_client.handle_response.
        req_after = requests.get("corr_f14_1")
        assert req_after is not None and req_after.status == "failed"
        assert env["unsolicited"], "expected failed Task envelope delivered to person conversation"
        last_env = env["unsolicited"][-1]
        assert isinstance(last_env.msg_content, Task)
        assert last_env.msg_content.task_state[-1][0] == ProgressState.FAILED

        # Record a replay row and verify prune_durable_state reclaims both outbox & replay entries.
        replay_ledger.record_standalone(
            ReplayAdmission(
                receiver_scope=replay_ledger.receiver_scope,
                installation=INSTALLATION,
                runtime="lead-host-1",
                membership_epoch=3,
                message_id="019a0000-0000-7000-8000-00000000f141",
                kind="task.result",
                frame_digest="D" * 43,
                idempotency_key="task.result:f14",
                admitted_at_utc=clock.now - timedelta(days=2),
                keep_until_utc=clock.now - timedelta(hours=1),
            )
        )
        clock.now = clock.now + timedelta(days=2)
        pruned_outbox, pruned_replay = bridge.prune_durable_state()
        assert pruned_outbox >= 1
        assert pruned_replay == 1

    asyncio.run(_run_scenario())


def test_f15_gateway_bridge_partial_start_cleans_up_retries_bind_and_message_host_supervises(tmp_path: Path) -> None:
    """F15 / GEN-3 / CON-5: multi-edge partial start stops already-started edge receivers, retries bind, and GatewayMessageHost supervises work_bridge failures."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from nats.js.errors import NotFoundError
    from assistant_gateway.message_host import GatewayMessageHost
    from custom_messages.contracts.delivery_v1 import UserNotification
    from runtime_settings.instance_layout import InstanceLayout

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("edge_a", "edge_b"))
    bridge = env["bridge"]
    gw_live = env["gw_live"]
    gw_id = env["gw_id"]

    bind_calls: list[str] = []
    unsubscribed: list[str] = []
    fail_edge_b_once = {"fail": True}

    class _MultiEdgeJs(_BindOnlyFakeJetStream):
        async def pull_subscribe_bind(self, durable: str, stream: str) -> Any:
            bind_calls.append(durable)
            if durable.endswith("~edge_b") and fail_edge_b_once["fail"]:
                fail_edge_b_once["fail"] = False
                raise NotFoundError()
            sub = await super().pull_subscribe_bind(durable=durable, stream=stream)
            orig_unsub = sub.unsubscribe

            async def _tracked_unsub() -> None:
                unsubscribed.append(durable)
                await orig_unsub()

            sub.unsubscribe = _tracked_unsub  # type: ignore[method-assign]
            return sub

    flaky_js = _MultiEdgeJs(per_consumer=True)
    fake_host = SimpleNamespace(
        live=gw_live,
        identity=gw_id,
        nc=SimpleNamespace(jetstream=lambda: flaky_js),
        refresh_trust=AsyncMock(),
    )
    env["state_repo"].upsert_session(
        session_key="web:alice:main",
        channel_name="web",
        user_id="alice",
        chat_id="main",
        conversation_id="conv_alice",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id="usr_alice",
    )
    alice_ref = env["delivery_refs"].ref("web:alice:main")
    lead_id = env["lead_id"]

    async def _run_bridge_check() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(bridge.run(fake_host, stop, bind_retry_seconds=(0.01, 0.01)))
        for _ in range(100):
            if bind_calls.count(f"edge~{TEAM}~edge_b") >= 2:
                break
            await asyncio.sleep(0.01)
        # First attempt started edge_a, failed on edge_b, cleaned up edge_a (unsubscribed!), then retried and bound both.
        assert f"edge~{TEAM}~edge_a" in unsubscribed, "F15: already-started edge_a must be stopped on edge_b bind failure"
        assert bind_calls.count(f"edge~{TEAM}~edge_b") >= 2

        # C74: restarted edge_a PullRunner must reset _stopping, stay alive, and actually pull/deliver frames!
        await asyncio.sleep(0.02)
        edge_a_tasks = [t for t in asyncio.all_tasks() if t.get_name() == f"nats-pull:p1:edge:{TEAM}:edge_a"]
        assert edge_a_tasks and not edge_a_tasks[-1].done(), "C74: restarted edge_a PullRunner task exited prematurely"
        signed_notify = sign_durable_frame(
            identity=lead_id,
            kind="person.notify",
            team=TEAM,
            body={
                "notice_id": "ntf_c74_after_retry",
                "text": "Delivered through restarted edge_a",
                "recipient": {"type": "person", "delivery_ref": alice_ref},
                "urgency": "normal",
                "reason": {"source": "code", "code": "work_recovered"},
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "edge_a"},
            issued_at=clock.now,
            agent="lead",
        )
        edge_a_msg = _FakeJetStreamMsg(
            subject=signed_notify.subject,
            data=signed_notify.frame_bytes,
            headers=signed_notify.headers,
            stream=f"UA1_EDGE_WORK_{TEAM}",
            seq=1,
            timestamp=clock.now,
        )
        await flaky_js.queue_for(f"edge~{TEAM}~edge_a").put(edge_a_msg)
        for _ in range(100):
            if edge_a_msg.is_acked and env["unsolicited"]:
                break
            await asyncio.sleep(0.01)
        assert edge_a_msg.is_acked is True, "C74: restarted edge_a failed to fetch and ack frame after partial-start retry"
        assert any(
            isinstance(item.msg_content, UserNotification) and item.msg_content.notification_id == "ntf_c74_after_retry"
            for item in env["unsolicited"]
        )

        stop.set()
        await asyncio.wait_for(task, timeout=5.0)
        # No leaked pull tasks left running after stop.
        leaked = [t.get_name() for t in asyncio.all_tasks() if "p1:edge:" in t.get_name() and not t.done()]
        assert leaked == []

        # Also verify GatewayMessageHost._supervise_work_bridge restarts a transiently failing bridge without crashing.
        attempts = {"n": 0}
        gmh = GatewayMessageHost(InstanceLayout(tmp_path / "gmh"), TEAM)
        gmh.host = fake_host  # type: ignore[assignment]
        gmh._stop = asyncio.Event()

        class _FlakyBridge:
            async def run(self, _host: Any, stop_ev: asyncio.Event) -> None:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("transient bridge crash")
                stop_ev.set()

        orig_wait_for = asyncio.wait_for

        async def _fast_wait_for(coro: Any, timeout: float | None = None) -> Any:
            return await orig_wait_for(coro, timeout=min(timeout, 0.01) if timeout is not None else None)

        monkeypatch_wait = asyncio.wait_for
        asyncio.wait_for = _fast_wait_for  # type: ignore[assignment]
        try:
            await gmh._supervise_work_bridge(_FlakyBridge())
        finally:
            asyncio.wait_for = monkeypatch_wait
        assert attempts["n"] == 2

    asyncio.run(_run_bridge_check())


def test_f23_gateway_moved_paths_fail_fast_without_protocol1_work_bridge(tmp_path: Path) -> None:
    """F23: moved step-6a gateway paths never fall back to legacy publish_durable or drop receipts."""

    from types import SimpleNamespace

    from assistant_gateway.application.automated_submission import (
        GatewayAutonomousTaskRequest,
    )
    from assistant_gateway.gateway import UserGateway, _gateway_protocol1_work_bridge
    from assistant_gateway.store import GatewayStateStore
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.broker_access_support import bind_gateway_test_signer
    from tests.test_gateway_phase1 import _build_test_config, _CaptureGatewayManagerTransport

    async def _run() -> None:
        # 1. _gateway_protocol1_work_bridge propagates ValueError on invalid/missing edge config.
        cfg = _build_test_config(tmp_path / "f23_cfg")
        bad_host = SimpleNamespace(
            edge_ids_for_team=lambda _team: (_ for _ in ()).throw(ValueError("no edge for team"))
        )
        with pytest.raises(ValueError, match="no edge for team"):
            _gateway_protocol1_work_bridge(
                cfg,
                runtime=SimpleNamespace(message_host=bad_host),
                state_storage_settings=cfg.state_storage_settings,
                projection=SimpleNamespace(),
                requests=SimpleNamespace(),
                manager_client=SimpleNamespace(),
                delivery_service=None,
                session_repository=SimpleNamespace(),
                identity_repository=SimpleNamespace(),
            )

        transport = _CaptureGatewayManagerTransport()
        gateway = UserGateway(
            cfg,
            output_sink=None,
            state_store=GatewayStateStore(str(tmp_path / "f23_gw.db")),
            manager_transport=transport,
        )
        bind_gateway_test_signer(gateway)
        assert gateway.protocol1_work_bridge is None
        dr = "dr_" + "A" * 43

        # 2. Interactive submission fails fast when protocol1_work is None.
        with pytest.raises(RuntimeError, match="protocol 1 work bridge is required"):
            await gateway._interactive_submission_service._publish_request(
                Task(task_id="t_f23", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
                gateway_context=GatewayContext(delivery_ref=dr),
                conversation_id="c1",
                followup_to_task_id=None,
                request_timezone="UTC",
                routing_key="lead",
                correlation_id="corr1",
                request_id="req1",
                parallel_thread=False,
            )

        # 3. Automated submission fails fast when protocol1_work is None.
        with pytest.raises(RuntimeError, match="protocol 1 work bridge is required"):
            await gateway.automated_submission.submit_autonomous_task(
                GatewayAutonomousTaskRequest(
                    instruction="run",
                    session_key=cfg.user.default_session_key,
                    origin_kind="heartbeat",
                )
            )

        # 4. Clarification answer submission fails fast when protocol1_work is None.
        from custom_messages.contracts.envelope_v1 import MessageEnvelope
        from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
        from custom_messages.contracts.task_v1 import TaskQuery
        from custom_transport.protocol1.ids import new_message_id

        gateway.state_store.upsert_session(
            session_key=cfg.user.default_session_key,
            channel_name="cli",
            user_id="u1",
            chat_id="ch1",
            conversation_id="c1",
            last_task_id="t1",
            manager_agent_id="lead",
            owner_canonical_user_id=cfg.user.canonical_user_id,
        )
        with pytest.raises(RuntimeError, match="protocol 1 work bridge is required"):
            await gateway._clarification_core.reply_to_task_query(
                TaskQuery(
                    task_query_id="q1",
                    parent_task_id="t1",
                    query_type=MessageMetaType.REQUEST,
                    message="which?",
                ),
                correlation_id="corr1",
                response_text="yes",
                session_key=cfg.user.default_session_key,
                conversation_id="c1",
            )

        # 5. Deferred delivery receipt emission fails fast when protocol1_work is None.
        from custom_messages.enums import RequesterType

        receipt_env = MessageEnvelope(
            msg_content=Task(task_id="t1", task_type=MessageMetaType.RESPONSE, answer="done"),
            msg_header=MessageHeader(message_id=new_message_id(), from_agent_id="lead"),
            msg_meta=MessageMeta(
                conversation_id="c1",
                requester_type=RequesterType.TIMER_REQUESTER,
                gateway_context=GatewayContext(delivery_ref=dr, delivery_mode="scheduled"),
            ),
        )
        with pytest.raises(RuntimeError, match="protocol 1 work bridge is required"):
            await gateway._deferred_delivery_application.send_receipt(
                envelope=receipt_env,
                delivery_state="delivered",
                delivery_via="interactive",
                delivered_at="2026-11-30T00:00:00Z",
            )

        assert transport.durable == []

    asyncio.run(_run())


def test_person_notify_uses_notice_id_not_active_request_correlation_id() -> None:
    """Unsolicited person.notify frames must never inherit an active request's correlation_id,
    otherwise a progress notice prematurely resolves the waiting synchronous send_user_message call."""

    from types import SimpleNamespace

    from assistant_gateway.protocol1_work import decode_person_notify_envelope

    dref = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789").ref("web:alice:main")
    resolved = ResolvedProtocol1Delivery(
        session_key="web:alice:main",
        session=None,
        delivery_ref=dref,
        conversation_id="conv_active_1",
        correlation_id="corr_active_wait_1",
        scheduled_job_id=None,
        original_message_id="orig_msg_1",
        owner_canonical_user_id="alice",
        request_record=None,
    )
    body = {
        "notice_id": "notice_progress_1",
        "recipient": {"type": "person", "delivery_ref": dref},
        "task_id": "task_active_1",
        "text": "Working on your request with a specialist...",
        "reason": {"source": "code", "code": "delegation_progress"},
    }
    verified = SimpleNamespace(
        raw={"body": body, "id": "p1_msg_notify_1"},
        frame=SimpleNamespace(
            message_id="p1_msg_notify_1",
            idempotency_key="notice_progress_1",
            issuer=SimpleNamespace(agent="lead", runtime="lead-host-1"),
        ),
    )
    env = decode_person_notify_envelope(
        verified,  # type: ignore[arg-type]
        resolved=resolved,
    )
    assert env.msg_meta.msg_correlation_id == "notice_progress_1"
    assert env.msg_meta.msg_correlation_id != "corr_active_wait_1"
    assert env.msg_meta.conversation_id == "conv_active_1"


def test_manager_client_does_not_remap_mismatched_correlation_id_by_parent_task_id() -> None:
    """Step 6b deletes the temporary step-6a parent_task_id correlation shim: protocol 1
    credential.form.request frames resolve their own gateway correlation_id from delivery_ref
    and task records, so an unrelated correlation_id never hijacks a waiting reply channel."""

    from assistant_gateway.application.manager_client import (
        GatewayManagerClient,
        GatewayManagerClientSettings,
    )
    from custom_messages.contracts.credentials_v1 import (
        SecureCredentialCollectionRequest,
        SecureCredentialFieldSpec,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta

    class _Ids:
        def new_correlation_id(self) -> str:
            return "corr_wait_1"

        def new_session_key(self) -> str:
            return "s1"

        def new_conversation_id(self) -> str:
            return "c1"

    async def _run() -> None:
        unsolicited: list[MessageEnvelope] = []

        async def _on_unsolicited(env: MessageEnvelope) -> None:
            unsolicited.append(env)

        client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="test-gw",
                user_display_name="Alice",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id="lead",
            ),
            id_generator=_Ids(),
            logger=logging.getLogger("test.gateway_manager_client"),
            on_unsolicited=_on_unsolicited,
        )
        queue = client.register_response_channel("corr_wait_1", task_id="task_p1_cred_1")

        cred_req = SecureCredentialCollectionRequest(
            credential_request_id="col_1",
            parent_task_id="task_p1_cred_1",
            service_name="Acme",
            credential_key="acme_key",
            display_name="Acme API Key",
            purpose="Need API key",
            fields=[SecureCredentialFieldSpec(name="api_key", label="API key", secret=True)],
        )
        env = MessageEnvelope(
            msg_content=cred_req,
            msg_header=MessageHeader(from_agent_id="lead"),
            msg_meta=MessageMeta(msg_correlation_id="unrelated_agent_corr"),
        )
        await client.handle_response(env)

        assert queue.empty()
        assert unsolicited == [env]

    asyncio.run(_run())


def test_pre_enqueue_blob_upload_disconnect_translates_to_reconnecting_while_inline_still_queues(
    tmp_path: Path,
) -> None:
    """Pre-enqueue UA1_BLOBS failures during disconnect/reconnect raise GatewayMessageServerReconnecting
    without enqueueing, non-reconnect blob errors propagate, and inline frames still queue durably."""

    import hashlib
    from types import SimpleNamespace
    from nats.errors import ConnectionClosedError, TimeoutError as NatsTimeoutError
    from nats.js.errors import NoStreamResponseError, ServiceUnavailableError

    from assistant_gateway.application.ports import GatewayMessageServerReconnecting
    from assistant_gateway.application.team_commands import (
        TeamServicesNoAnswer,
        TeamServicesUnavailable,
    )
    from custom_messages.contracts.attachments_v1 import UserTaskAttachment
    from custom_messages.wire.refusals import FrameRefused
    from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
    from custom_transport.protocol1.blobs import BlobStoreFull, BlobTooLarge
    from custom_transport.protocol1.ids import new_message_id

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    bridge: GatewayProtocol1WorkBridge = stack["bridge"]
    js = stack["js"]
    outbox_repo = stack["outbox_repo"]

    payload_bytes = b"quarterly-report-bytes"
    attachment = UserTaskAttachment(
        attachment_id="att_reconnect_1",
        filename="report.txt",
        content_type="text/plain",
        size_bytes=len(payload_bytes),
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        kind="document",
    )

    class _FailingBlobStore:
        def __init__(self) -> None:
            self.error: Optional[BaseException] = None
            self.put_calls = 0

        async def put(self, data: bytes, *, media_type: str, owner: Any, name: Optional[str] = None) -> dict[str, Any]:
            del data, media_type, owner, name
            self.put_calls += 1
            if self.error is not None:
                raise self.error
            raise AssertionError("Expected error to be configured")

        async def get(self, ref: Any, *, max_bytes: Optional[int] = None) -> bytes:
            del ref, max_bytes
            return b""

    blob_store = _FailingBlobStore()
    bridge._blob_store = blob_store  # type: ignore[assignment]
    bridge._attachment_bytes_loader = lambda _att: payload_bytes
    dref = stack["delivery_refs"].ref("web:alice:main")
    oversized_text = "x" * (INLINE_TEXT_MAX_CHARS + 500)

    person_ref = "p-" + "a" * 22

    def _req_dispatch(*, instructions: str = "hello", source_attachments: tuple[Any, ...] = ()) -> GatewayTaskRequestDispatch:
        return GatewayTaskRequestDispatch(
            task_id=f"task_{new_message_id()}",
            manager_id="lead",
            instructions=instructions,
            delivery_ref=dref,
            person_ref=person_ref,
            request_id=new_message_id(),
            correlation_id=f"corr_{new_message_id()}",
            source_attachments=source_attachments,
        )

    def _ans_dispatch(*, text: str = "answer", source_attachments: tuple[Any, ...] = ()) -> GatewayTaskAnswerDispatch:
        return GatewayTaskAnswerDispatch(
            question_id=f"q_{new_message_id()}",
            task_id="task_1",
            root_task_id="task_1",
            person_ref=person_ref,
            request_id=new_message_id(),
            correlation_id=f"corr_{new_message_id()}",
            asking_agent_id="lead",
            asking_agent_role="lead",
            text=text,
            source_attachments=source_attachments,
        )

    async def _run() -> None:
        # 1. NATS/JetStream disconnect/timeout failures on attachment or oversized text uploads
        #    translate into GatewayMessageServerReconnecting and enqueue nothing.
        for err in (
            ConnectionClosedError(),
            NatsTimeoutError(),
            NoStreamResponseError(),
            ServiceUnavailableError(),
            TeamServicesNoAnswer("timeout"),
        ):
            blob_store.error = err
            with pytest.raises(GatewayMessageServerReconnecting):
                await bridge.send_task_request(_req_dispatch(source_attachments=(attachment,)))
            with pytest.raises(GatewayMessageServerReconnecting):
                await bridge.send_task_request(_req_dispatch(instructions=oversized_text))
            with pytest.raises(GatewayMessageServerReconnecting):
                await bridge.send_task_answer(
                    _ans_dispatch(source_attachments=(attachment,)),
                    current_lead_id="lead",
                    is_agent_live=lambda _aid: True,
                )
            with pytest.raises(GatewayMessageServerReconnecting):
                await bridge.send_task_answer(
                    _ans_dispatch(text=oversized_text),
                    current_lead_id="lead",
                    is_agent_live=lambda _aid: True,
                )
        assert outbox_repo.pending_backlog(stack["outbox"].owner_scope).pending_count == 0
        assert js.published == []

        # 2. Non-reconnect blob errors (integrity refusal, full store, too large) are NOT translated.
        blob_store.error = BlobStoreFull("full")
        with pytest.raises(BlobStoreFull):
            await bridge.send_task_request(_req_dispatch(source_attachments=(attachment,)))

        blob_store.error = BlobTooLarge("too large")
        with pytest.raises(BlobTooLarge):
            await bridge.send_task_answer(
                _ans_dispatch(text=oversized_text),
                current_lead_id="lead",
                is_agent_live=lambda _aid: True,
            )

        refused_err = TeamServicesUnavailable("bad reply")
        refused_err.__cause__ = FrameRefused("bad_signature", "bad", at="/signature")
        blob_store.error = refused_err
        with pytest.raises(TeamServicesUnavailable):
            await bridge.send_task_request(_req_dispatch(source_attachments=(attachment,)))

        # 3. When the live NATS client is already disconnected or closed, connected is False,
        #    pre-enqueue blob uploads fail fast without calling put(), while inline frames still enqueue.
        live_nc = SimpleNamespace(is_connected=False, is_closed=False)
        js._nc = live_nc  # type: ignore[attr-defined]
        assert bridge.connected is False
        puts_before = blob_store.put_calls
        blob_store.error = None

        with pytest.raises(GatewayMessageServerReconnecting):
            await bridge.send_task_request(_req_dispatch(source_attachments=(attachment,)))
        with pytest.raises(GatewayMessageServerReconnecting):
            await bridge.send_task_answer(
                _ans_dispatch(text=oversized_text),
                current_lead_id="lead",
                is_agent_live=lambda _aid: True,
            )
        assert blob_store.put_calls == puts_before

        # Closed connection also reports connected=False.
        live_nc.is_connected = True
        live_nc.is_closed = True
        assert bridge.connected is False
        with pytest.raises(GatewayMessageServerReconnecting):
            await bridge.send_task_request(_req_dispatch(instructions=oversized_text))
        assert blob_store.put_calls == puts_before

        # Inline task.request (no pre-enqueue blob upload) still queues durably via Step 6a outbox.
        live_nc.is_connected = False
        live_nc.is_closed = False
        inline_result = await bridge.send_task_request(_req_dispatch(instructions="inline works"))
        assert inline_result.published is True
        assert len(js.published) == 2  # copy + primary

        live_nc.is_connected = True
        assert bridge.connected is True

    asyncio.run(_run())


def test_build_access_resolved_body_and_deterministic_decision_id() -> None:
    """Step 9 A1: access.resolved body builder enforces schema bounds and deterministic decision_id."""

    from datetime import datetime, timezone

    from assistant_gateway.protocol1_work import (
        build_access_resolved_body,
        deterministic_access_decision_id,
    )

    decided_at = datetime(2026, 12, 4, 10, 0, 0, 123456, tzinfo=timezone.utc)
    dec1 = deterministic_access_decision_id(
        "access_req_01", decided_at_utc=decided_at, choice="approve", decided_by_id="usr_owner"
    )
    dec2 = deterministic_access_decision_id(
        "access_req_01", decided_at_utc=decided_at, choice="approve", decided_by_id="usr_owner"
    )
    dec_other = deterministic_access_decision_id(
        "access_req_01", decided_at_utc=decided_at, choice="deny", decided_by_id="usr_owner"
    )
    assert dec1 == dec2
    assert dec1.startswith("dec:") and len(dec1) == 36
    assert dec1 != dec_other

    body = build_access_resolved_body(
        request_id="access_req_01",
        decision_id=dec1,
        choice="approve_read",
        note="  Read only for now  ",
        kept_item_ids=("item_1", "item_2", "item_1"),
        keep_hours=12,
        keep=True,
        hand_on=False,
    )
    assert body == {
        "request_id": "access_req_01",
        "decision_id": dec1,
        "choice": "approve_read",
        "note": "Read only for now",
        "kept_item_ids": ["item_1", "item_2"],
        "keep_hours": 12,
        "keep": True,
        "hand_on": False,
    }

    # Whitespace-only note and empty kept_item_ids are omitted; long notes are bounded to 2000 chars.
    minimal = build_access_resolved_body(
        request_id="access_req_01",
        decision_id=dec1,
        choice="deny",
        note="   ",
        kept_item_ids=(),
    )
    assert minimal == {"request_id": "access_req_01", "decision_id": dec1, "choice": "deny"}
    long_note = build_access_resolved_body(
        request_id="access_req_01",
        decision_id=dec1,
        choice="deny",
        note="x" * 2500,
    )
    assert len(long_note["note"]) == 2000

    # Schema boundary checks: bad choice, bool/out-of-range keep_hours, >80 kept_item_ids, bad record_id.
    with pytest.raises(ValueError, match="choice"):
        build_access_resolved_body(request_id="access_req_01", decision_id=dec1, choice="maybe")
    with pytest.raises(ValueError, match="keep_hours"):
        build_access_resolved_body(request_id="access_req_01", decision_id=dec1, choice="approve", keep_hours=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="keep_hours"):
        build_access_resolved_body(request_id="access_req_01", decision_id=dec1, choice="approve", keep_hours=0)
    with pytest.raises(ValueError, match="keep_hours"):
        build_access_resolved_body(request_id="access_req_01", decision_id=dec1, choice="approve", keep_hours=2161)
    with pytest.raises(ValueError, match="kept_item_ids"):
        build_access_resolved_body(
            request_id="access_req_01",
            decision_id=dec1,
            choice="approve",
            kept_item_ids=[f"item_{i}" for i in range(81)],
        )
    with pytest.raises(ValueError, match="kept_item_id"):
        build_access_resolved_body(
            request_id="access_req_01",
            decision_id=dec1,
            choice="approve",
            kept_item_ids=["bad item id!"],
        )


def test_send_access_resolved_signs_verifies_and_respects_outbox_backoff_c07(tmp_path: Path) -> None:
    """Step 9 A1 & C07: signed access.resolved verifies at team_services, never re-signs or bypasses backoff."""

    from datetime import datetime, timezone

    from nats.errors import TimeoutError as NatsTimeoutError

    from assistant_gateway.domain.protocol1_ports import (
        GatewayAccessResolvedDispatch,
        deterministic_access_decision_id,
    )

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    bridge: GatewayProtocol1WorkBridge = stack["bridge"]
    js = stack["js"]
    trust = stack["trust"]
    outbox_repo = stack["outbox_repo"]

    # Track how many times the gateway signs a fresh identity/token.
    real_identity_provider = bridge._identity_provider
    identity_calls = 0

    def _counting_identity():
        nonlocal identity_calls
        identity_calls += 1
        return real_identity_provider()

    bridge._identity_provider = _counting_identity  # noqa: SLF001

    decided_at = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    decision_id = deterministic_access_decision_id(
        "access_req_99", decided_at_utc=decided_at, choice="approve", decided_by_id="usr_owner"
    )
    dispatch = GatewayAccessResolvedDispatch(
        request_id="access_req_99",
        decision_id=decision_id,
        choice="approve",
        person_ref="p-AbCdEfGhIjKlMnOpQrStUv",
        task_id="task_99",
        note="Looks good",
        kept_item_ids=("row_1",),
        keep_hours=8,
        keep=True,
        hand_on=True,
    )

    async def _run() -> None:
        # 1. Simulate NATS timeout on the initial publish attempt -> outbox schedules 1s backoff.
        orig_publish = js.publish
        fail_publish = True
        publish_attempts = 0

        async def _flaky_publish(subject: str, payload: bytes, **kwargs: Any) -> Any:
            nonlocal publish_attempts
            publish_attempts += 1
            if fail_publish:
                raise NatsTimeoutError("down")
            return await orig_publish(subject, payload, **kwargs)

        js.publish = _flaky_publish  # type: ignore[method-assign]

        first = await bridge.send_access_resolved(dispatch)
        assert first.published is False
        assert first.status == "retry_scheduled"
        assert identity_calls == 1
        assert publish_attempts == 1
        assert outbox_repo.count_pending(stack["outbox"].owner_scope) == 1

        # 2. C07: Repeated retry while still inside backoff window (next_attempt_at_utc > now)
        #    must NOT re-sign a fresh token or bypass exponential backoff by calling js.publish again.
        clock.advance(0.4)
        retry_during_backoff = await bridge.send_access_resolved(dispatch)
        assert retry_during_backoff.published is False
        assert retry_during_backoff.entry.message_id == first.entry.message_id
        assert identity_calls == 1, "must not re-sign while an active unsent entry exists"
        assert publish_attempts == 1, "must not bypass outbox backoff"
        assert outbox_repo.count_pending(stack["outbox"].owner_scope) == 1

        # 3. Once backoff elapses and NATS recovers, retry publishes the exact saved entry without re-signing.
        fail_publish = False
        clock.advance(1.0)
        published = await bridge.send_access_resolved(dispatch)
        assert published.published is True
        assert published.entry.message_id == first.entry.message_id
        assert identity_calls == 1, "must publish existing saved entry without re-signing"
        assert publish_attempts == 2
        assert len(js.published) == 1

        # 4. Subsequent retry (e.g., crash before mark_resolution_sent) hits find_published_by_idempotency_key
        #    and returns published=True without re-signing or republishing.
        after_published = await bridge.send_access_resolved(dispatch)
        assert after_published.published is True
        assert after_published.entry.message_id == first.entry.message_id
        assert identity_calls == 1
        assert publish_attempts == 2
        assert len(js.published) == 1

        # 5. Verify the published frame with real verify_frame as team_services.
        subject, raw_bytes, headers = js.published[0]
        assert subject == f"ua.v1.{TEAM}.{real_identity_provider().runtime}.work.team"
        assert headers[HEADER_KIND] == "access.resolved"
        assert headers[HEADER_MSG_ID] == first.entry.primary_idempotency_key
        verified = verify_frame(
            raw_bytes,
            arrived_on=subject,
            trust=trust,
            receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services"),
            replay=lambda _key: None,
            now=clock.now,
            stored_at=clock.now,
        )
        assert verified.frame.kind == "access.resolved"
        assert verified.authority is not None
        assert verified.authority.token.person == "p-AbCdEfGhIjKlMnOpQrStUv"
        assert verified.authority.token.bound_to.type == "access_request"
        assert verified.authority.token.bound_to.id == "access_req_99"
        assert verified.raw["body"] == {
            "request_id": "access_req_99",
            "decision_id": decision_id,
            "choice": "approve",
            "note": "Looks good",
            "kept_item_ids": ["row_1"],
            "keep_hours": 8,
            "keep": True,
            "hand_on": True,
        }

    asyncio.run(_run())


def test_send_access_resolved_rolls_over_expired_outbox_entry_after_outage_c09(tmp_path: Path) -> None:
    """Step 9 C09: after an outage past AUTHORITY_TOKEN_MAX_SECONDS, the expired entry rolls over cleanly."""

    from datetime import datetime, timezone

    from nats.errors import TimeoutError as NatsTimeoutError

    from assistant_gateway.domain.protocol1_ports import (
        GatewayAccessResolvedDispatch,
        deterministic_access_decision_id,
    )
    from custom_transport.protocol1.authority_tokens import AUTHORITY_TOKEN_MAX_SECONDS
    from storage.protocol1_durable_repository import STATUS_EXPIRED, STATUS_PUBLISHED
    from tests import message_contract_support as fixtures

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    bridge: GatewayProtocol1WorkBridge = stack["bridge"]
    js = stack["js"]
    trust = stack["trust"]
    outbox_repo = stack["outbox_repo"]

    real_identity_provider = bridge._identity_provider
    identity_calls = 0

    def _counting_identity():
        nonlocal identity_calls
        identity_calls += 1
        return real_identity_provider()

    bridge._identity_provider = _counting_identity  # noqa: SLF001

    decided_at = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    decision_id = deterministic_access_decision_id(
        "access_req_rollover", decided_at_utc=decided_at, choice="approve", decided_by_id="usr_owner"
    )
    dispatch = GatewayAccessResolvedDispatch(
        request_id="access_req_rollover",
        decision_id=decision_id,
        choice="approve",
        person_ref="p-AbCdEfGhIjKlMnOpQrStUv",
        task_id="task_rollover",
    )

    async def _run() -> None:
        orig_publish = js.publish
        fail_publish = True

        async def _flaky_publish(subject: str, payload: bytes, **kwargs: Any) -> Any:
            if fail_publish:
                raise NatsTimeoutError("prolonged outage")
            return await orig_publish(subject, payload, **kwargs)

        js.publish = _flaky_publish  # type: ignore[method-assign]

        # 1. Initial send fails while NATS is down; one active entry is queued in the outbox.
        first = await bridge.send_access_resolved(dispatch)
        assert first.published is False
        assert first.status == "retry_scheduled"
        assert identity_calls == 1

        # 2. Advance past AUTHORITY_TOKEN_MAX_SECONDS (prolonged outage past token/frame expiry).
        #    Even if next_attempt_at_utc were still in the future or elapsed, effective_expires_at_utc <= now
        #    forces send_access_resolved to call publish_entry, transitioning the stale entry to STATUS_EXPIRED.
        clock.advance(AUTHORITY_TOKEN_MAX_SECONDS + 5.0)
        fail_publish = False
        expired_result = await bridge.send_access_resolved(dispatch)
        assert expired_result.published is False
        assert expired_result.expired is True
        assert expired_result.status == STATUS_EXPIRED
        assert expired_result.entry.message_id == first.entry.message_id
        assert identity_calls == 1, "expiring the stale entry must not sign yet"
        stored_first = outbox_repo.get(first.entry.message_id)
        assert stored_first is not None and stored_first.status == STATUS_EXPIRED
        assert len(js.published) == 0

        # 3. Next run_once() retry sees no published or active entry, signs ONE fresh token + frame
        #    with the exact same idempotency key, and publishes it cleanly.
        rolled_over = await bridge.send_access_resolved(dispatch)
        assert rolled_over.published is True
        assert rolled_over.expired is False
        assert rolled_over.status == STATUS_PUBLISHED
        assert rolled_over.entry.message_id != first.entry.message_id
        assert rolled_over.entry.primary_idempotency_key == first.entry.primary_idempotency_key
        assert identity_calls == 2
        assert len(js.published) == 1

        # 4. Refresh revocations at the advanced clock and verify the rolled-over frame as team_services.
        trust.add(fixtures.current_revocations(clock.now), now=clock.now)
        subject, raw_bytes, headers = js.published[0]
        assert headers[HEADER_KIND] == "access.resolved"
        assert headers[HEADER_MSG_ID] == rolled_over.entry.primary_idempotency_key
        verified = verify_frame(
            raw_bytes,
            arrived_on=subject,
            trust=trust,
            receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services"),
            replay=lambda _key: None,
            now=clock.now,
            stored_at=clock.now,
        )
        assert verified.frame.kind == "access.resolved"
        assert verified.frame.message_id == rolled_over.entry.message_id
        assert verified.authority is not None
        assert verified.authority.token.person == "p-AbCdEfGhIjKlMnOpQrStUv"
        assert verified.authority.token.bound_to.type == "access_request"
        assert verified.authority.token.bound_to.id == "access_req_rollover"

    asyncio.run(_run())


