"""Protocol 1 UA1_BLOBS work attachments, oversized text, digest verification, retention, and departure tests (A5)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from access_control.ownership import answer_context_id, request_context_id
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.attachments import (
    gateway_staged_attachment_reader,
    read_outgoing_attachment_bytes,
    stage_verified_blob_attachment,
)
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.config_delivery_attachments import ConfigGatewayDeliveryAttachmentResolver
from assistant_gateway.domain.protocol1_ports import (
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
)
from assistant_gateway.inbound_attachments import store_inbound_attachment_bytes
from assistant_gateway.protocol1_work import create_gateway_protocol1_work_bridge
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.delivery_v1 import UserNotification, UserNotificationAttachment
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.frame import Receiver, verify_frame
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import (
    HEADER_PERSON,
    HEADER_REQUEST,
    HEADER_SHA256,
    HEADER_TEAM,
    sha256_unpadded,
    stat_blob,
)
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.knowledge_blobs import TeamServicesBlobStore
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from team_services.blobs import BlobService
from team_services.work_inbox import TeamWorkInbox
from tests.test_protocol1_blobs import FakeJetStream
from tests.test_protocol1_durable_receiver import (
    BASE_NOW,
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
)

EDGE_ID = "web"
LEAD_ID = "lead"
ALICE_ID = "alice"
ALICE_REF = "p-AliceBlob0000000000001"
START = BASE_NOW


class _Clock:
    def __init__(self, initial: datetime = START) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: Any) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now


@dataclass
class _CapturedPublish:
    subject: str
    payload: bytes
    headers: dict[str, str]


class _FakeOutboxJS:
    def __init__(self) -> None:
        self.published: list[_CapturedPublish] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        _ = timeout
        self.published.append(_CapturedPublish(subject=subject, payload=payload, headers=dict(headers or {})))
        return SimpleNamespace(stream="TEST", seq=len(self.published))


class _TamperedBlobStore:
    """Returns corrupted bytes for any get() call to verify digest refusal."""

    def __init__(self, inner: TeamServicesBlobStore) -> None:
        self._inner = inner

    async def put(self, data: bytes, *, media_type: str, owner: Any, name: Optional[str] = None) -> dict[str, Any]:
        return await self._inner.put(data, media_type=media_type, owner=owner, name=name)

    async def get(self, ref: Any, *, max_bytes: Optional[int] = None) -> bytes:
        real = await self._inner.get(ref, max_bytes=max_bytes)
        if not real:
            return b"X"
        flipped = bytes([real[0] ^ 0xFF]) + real[1:]
        return flipped


def _make_harness(tmp_path: Path, *, retention_days: int = 7) -> dict[str, Any]:
    clock = _Clock()
    trust_store, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock)  # type: ignore[arg-type]

    inst_root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="blob-test",
        instance_root=str(inst_root),
        team_id=TEAM,
        timezone="UTC",
    )
    config.user.canonical_user_id = ALICE_ID
    config.save()

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "shared.db")}})
    access_repo = AccessRepository(storage)
    access_repo.record_person(
        TeamPersonV1(
            person_ref=ALICE_REF,
            team_id=TEAM,
            person_id=ALICE_ID,
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=clock(),
        )
    )
    people = PeopleDirectory(access_repo, TEAM)
    blob_js = FakeJetStream()
    blob_repo = BlobIndexRepository(storage)
    blob_service = BlobService(
        repository=blob_repo,
        people=people,
        js=blob_js,
        team_id=TEAM,
        retention_days=retention_days,
        clock=clock,
    )
    blob_store = TeamServicesBlobStore(blob_service)

    from storage.gateway_state_repository import create_gateway_state_repository

    gw_store = create_gateway_state_repository(storage)
    gw_delivery = GatewayDeliveryService(repository=gw_store, unit_of_work_factory=gw_store)
    gw_requests = GatewayRequestService(repository=gw_store, unit_of_work_factory=gw_store)
    session_key = "web_chat:alice:conv_blob"
    gw_store.upsert_session(
        session_key=session_key,
        channel_name="web_chat",
        user_id="web_alice",
        chat_id="chat_alice",
        conversation_id="conv_blob",
        last_task_id=None,
        manager_agent_id=LEAD_ID,
        owner_canonical_user_id=ALICE_ID,
    )
    delivery_refs = DeliveryRefs(TEAM, b"k" * 32)
    alice_delivery_ref = delivery_refs.ref(session_key)

    received_gateway_envelopes: list[Any] = []
    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name=config.instance_name,
            user_display_name="Alice",
            team_id=TEAM,
            manager_named_agent_type="TeamArchitect",
            response_route=f"{TEAM}_gateway_response",
            initial_manager_id=LEAD_ID,
        ),
        id_generator=SimpleNamespace(),
        logger=logging.getLogger("test.protocol1_work_blobs"),
        runtime=SimpleNamespace(),
        outbound_transport=SimpleNamespace(),
    )

    async def _capture_response(envelope: Any) -> None:
        received_gateway_envelopes.append(envelope)

    manager_client.handle_response = _capture_response  # type: ignore[method-assign]

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="cli:default"),
        sessions=gw_store,
        delivery=gw_delivery,
        presentation=GatewayDeliveryPresentation(),
        attachments=ConfigGatewayDeliveryAttachmentResolver(config=config),
        delivery_refs=delivery_refs,
    )

    staged_reader = gateway_staged_attachment_reader(config)

    def _load_gw_attachment(att: UserTaskAttachment) -> bytes:
        local = att.local_path()
        assert local is not None
        return staged_reader.read_bytes(local, att.sha256)

    def _stage_outbound(
        data: bytes,
        *,
        filename: Optional[str],
        content_type: Optional[str],
        kind: str,
        caption: Optional[str],
        person_id: Optional[str],
    ) -> UserNotificationAttachment:
        return stage_verified_blob_attachment(
            data,
            filename=filename,
            content_type=content_type,
            kind=kind,
            caption=caption,
            config=config,
            person_id=person_id,
        )

    gw_outbox_js = _FakeOutboxJS()
    gw_bridge = create_gateway_protocol1_work_bridge(
        team_id=TEAM,
        edge_ids=(EDGE_ID,),
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"gw:{TEAM}"),
        js=gw_outbox_js,
        owner_scope=f"gw:{TEAM}",
        projection=projection,
        requests=gw_requests,
        manager_client=manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        person_id_resolver=lambda ref: ALICE_ID if ref == ALICE_REF else None,
        blob_store=blob_store,
        attachment_bytes_loader=_load_gw_attachment,
        outbound_attachment_stager=_stage_outbound,
        clock=clock,
    )

    admitted_requests: list[DecodedProtocol1TaskRequest] = []
    admitted_answers: list[DecodedProtocol1TaskAnswer] = []
    agent_outbox_js = _FakeOutboxJS()

    async def _on_req(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        admitted_requests.append(decoded)
        return ReplayStatus.NEW

    async def _on_ans(decoded: DecodedProtocol1TaskAnswer, admission: ReplayAdmission) -> ReplayStatus:
        admitted_answers.append(decoded)
        return ReplayStatus.NEW

    def _load_agent_outgoing(item: UserNotificationAttachment, person_id: Optional[str]) -> tuple[bytes, str, str, str]:
        return read_outgoing_attachment_bytes(item, config=config, person_id=person_id)

    agent_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=LEAD_ID,
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"agent:{TEAM}:{LEAD_ID}"),
        js=agent_outbox_js,
        owner_scope=f"agent:{TEAM}:{LEAD_ID}",
        identity_provider=lambda: lead_id,
        on_task_request=_on_req,
        on_task_answer=_on_ans,
        person_resolver=lambda ref: ALICE_ID if ref == ALICE_REF else None,
        blob_store=blob_store,
        outgoing_attachment_loader=_load_agent_outgoing,
        clock=clock,
    )

    team_inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: None,
        conversations=ConversationStore(
            db_path=str(tmp_path / "conv.db"),
            artifacts_dir=tmp_path / "conv_artifacts",
        ),
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}"),
        blobs=blob_service,
        clock=clock,
    )

    return {
        "clock": clock,
        "installation": INSTALLATION,
        "trust_store": trust_store,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "config": config,
        "storage": storage,
        "access_repo": access_repo,
        "blob_js": blob_js,
        "blob_repo": blob_repo,
        "blob_service": blob_service,
        "blob_store": blob_store,
        "gw_requests": gw_requests,
        "gw_bridge": gw_bridge,
        "gw_outbox_js": gw_outbox_js,
        "agent_bridge": agent_bridge,
        "agent_outbox_js": agent_outbox_js,
        "team_inbox": team_inbox,
        "session_key": session_key,
        "alice_delivery_ref": alice_delivery_ref,
        "admitted_requests": admitted_requests,
        "admitted_answers": admitted_answers,
        "received_gateway_envelopes": received_gateway_envelopes,
    }


def _verify_published(
    pub: _CapturedPublish,
    *,
    trust: Any,
    receiver: Receiver,
    scope: str,
    now: datetime,
) -> DurableDelivery:
    verified = verify_frame(
        pub.payload,
        trust=trust,
        receiver=receiver,
        replay=lambda _key: None,
        arrived_on=pub.subject,
        now=now,
        stored_at=now,
    )
    admission = ReplayAdmission.from_verified(scope, verified, now=now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=None,
        stored_at=now,
        arrived_on=pub.subject,
    )


@pytest.mark.asyncio
async def test_request_with_attachments_uploads_to_ua1_blobs_with_owner_headers_and_matching_vouch(
    tmp_path: Path,
) -> None:
    """A5: inbound attachment goes to UA1_BLOBS with owner headers & index row; lead decodes with matching request_context_id."""
    h = _make_harness(tmp_path)
    payload_bytes = b"\x89PNG\r\n\x1a\nfake-png-content-for-a5-test"
    stored = store_inbound_attachment_bytes(
        data=payload_bytes,
        filename="diagram.png",
        content_type="image/png",
        config=h["config"],
        session_key=h["session_key"],
        conversation_id="conv_blob",
        origin="web_chat",
        caption="Architecture sketch",
    )
    source_att = stored.attachment
    blob_att = source_att.to_blob_attachment()
    task_for_id = Task(task_id="task_att_1", task_type=MessageMetaType.REQUEST, problem_statement="Check diagram", attachments=[blob_att])
    req_id = request_context_id(task_for_id)

    await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_att_1",
            manager_id=LEAD_ID,
            instructions="Check diagram",
            delivery_ref=h["alice_delivery_ref"],
            person_ref=ALICE_REF,
            request_id=req_id,
            correlation_id="corr_att_1",
            conversation_id="conv_blob",
            source_attachments=(source_att,),
        )
    )

    # Verify blob metadata headers and index row in UA1_BLOBS.
    expected_sha = sha256_unpadded(payload_bytes)
    meta = await stat_blob(h["blob_js"], TEAM, expected_sha)
    assert meta is not None and not meta.deleted
    assert meta.size == len(payload_bytes)
    assert meta.headers[HEADER_TEAM] == [TEAM]
    assert meta.headers[HEADER_SHA256] == [expected_sha]
    assert meta.headers[HEADER_REQUEST] == [req_id]
    assert meta.headers[HEADER_PERSON] == [ALICE_REF]
    owners = h["blob_repo"].list_owners(TEAM, expected_sha)
    assert len(owners) == 1
    assert owners[0].owner_kind == "request"
    assert owners[0].owner_id == req_id
    assert owners[0].person_ref == ALICE_REF

    # Wire frame carries blob ref only (zero local path).
    primary_pub = h["gw_outbox_js"].published[-1]
    wire_raw = json.loads(primary_pub.payload.decode("utf-8"))
    assert str(stored.local_path) not in primary_pub.payload.decode("utf-8")
    assert wire_raw["body"]["attachments"] == [
        {
            "attachment_id": source_att.attachment_id,
            "blob": {
                "sha256": expected_sha,
                "size": len(payload_bytes),
                "media_type": "image/png",
                "name": "diagram.png",
            },
            "kind": "image",
            "caption": "Architecture sketch",
        }
    ]

    # Lead verifies and decodes task.request -> request_context_id matches vouched authority request_id!
    delivery = _verify_published(
        primary_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"agent:{TEAM}:{LEAD_ID}",
        now=h["clock"](),
    )
    status = await h["agent_bridge"].handle_inbox_delivery(delivery)
    assert status is ReplayStatus.NEW
    decoded = h["admitted_requests"][0]
    admitted_task = decoded.envelope.msg_content
    assert isinstance(admitted_task, Task)
    assert len(admitted_task.attachments) == 1
    assert admitted_task.attachments[0].blob_ref() == {
        "sha256": expected_sha,
        "size": len(payload_bytes),
        "media_type": "image/png",
        "name": "diagram.png",
    }
    assert admitted_task.attachments[0].local_path() is None
    assert request_context_id(admitted_task) == req_id
    assert delivery.verified.authority is not None
    assert delivery.verified.authority.token.bound_to.request_id == req_id


@pytest.mark.asyncio
async def test_oversized_root_request_and_answer_round_trip_and_refuse_corrupted_digest(tmp_path: Path) -> None:
    """Oversized task.request (> 32,768 chars) and task.answer (> 32,768 chars + attachments) round-trip via UA1_BLOBS and refuse bad digests."""
    h = _make_harness(tmp_path)
    long_instructions = "A" * (INLINE_TEXT_MAX_CHARS + 500) + "-END-MARKER"
    long_replied = RepliedMessage(author="requester", text="R" * 1000 + "-REPLIED")

    await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_big_1",
            manager_id=LEAD_ID,
            instructions=long_instructions,
            delivery_ref=h["alice_delivery_ref"],
            person_ref=ALICE_REF,
            request_id="req_big_1",
            correlation_id="corr_big_1",
            conversation_id="conv_blob",
            replied_message=long_replied,
        )
    )
    req_pub = h["gw_outbox_js"].published[-1]
    req_wire = json.loads(req_pub.payload.decode("utf-8"))
    assert len(req_wire["body"]["instructions"]) <= INLINE_TEXT_MAX_CHARS
    assert "root_request" in req_wire["body"]["work"]

    req_delivery = _verify_published(
        req_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"agent:{TEAM}:{LEAD_ID}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(req_delivery) is ReplayStatus.NEW
    decoded_req = h["admitted_requests"][0].envelope.msg_content
    assert isinstance(decoded_req, Task)
    assert decoded_req.problem_statement == long_instructions
    assert decoded_req.replied_message is not None
    assert decoded_req.replied_message.text == long_replied.text

    # Tampered root_request blob must be refused with DeliveryRefused.
    h["agent_bridge"]._blob_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(DeliveryRefused):
        await h["agent_bridge"].handle_inbox_delivery(req_delivery)
    h["agent_bridge"]._blob_store = h["blob_store"]

    # Oversized task.answer (> 32,768 chars) + answer attachment.
    ans_bytes = b"PDF-or-doc-bytes-for-answer"
    stored_ans = store_inbound_attachment_bytes(
        data=ans_bytes,
        filename="notes.txt",
        content_type="text/plain",
        config=h["config"],
        session_key=h["session_key"],
        conversation_id="conv_blob",
        origin="web_chat",
    )
    long_answer = "B" * (INLINE_TEXT_MAX_CHARS + 750) + "-ANSWER-END"
    ans_for_id = TaskQuery(
        task_query_id="q_big_1",
        query_type=MessageMetaType.RESPONSE,
        message=long_answer,
        parent_task_id="task_big_1",
        attachments=[stored_ans.attachment.to_blob_attachment()],
    )
    ans_req_id = answer_context_id(ans_for_id)

    await h["gw_bridge"].send_task_answer(
        GatewayTaskAnswerDispatch(
            question_id="q_big_1",
            task_id="task_big_1",
            root_task_id="task_big_1",
            person_ref=ALICE_REF,
            request_id=ans_req_id,
            correlation_id="corr_ans_1",
            asking_agent_id=LEAD_ID,
            asking_agent_role="lead",
            text=long_answer,
            source_attachments=(stored_ans.attachment,),
        ),
        current_lead_id=LEAD_ID,
        is_agent_live=lambda aid: aid == LEAD_ID,
    )
    ans_pub = h["gw_outbox_js"].published[-1]
    ans_wire = json.loads(ans_pub.payload.decode("utf-8"))
    assert "text" not in ans_wire["body"]
    assert ans_wire["body"]["text_file"]["media_type"] == "text/plain"
    assert len(ans_wire["body"]["attachments"]) == 1

    ans_delivery = _verify_published(
        ans_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"agent:{TEAM}:{LEAD_ID}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(ans_delivery) is ReplayStatus.NEW
    decoded_ans = h["admitted_answers"][0].envelope.msg_content
    assert isinstance(decoded_ans, TaskQuery)
    assert decoded_ans.message == long_answer
    assert len(decoded_ans.attachments) == 1
    assert answer_context_id(decoded_ans) == ans_req_id

    # Tampered task.answer text_file blob must be refused with DeliveryRefused.
    h["agent_bridge"]._blob_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(DeliveryRefused):
        await h["agent_bridge"].handle_inbox_delivery(ans_delivery)


@pytest.mark.asyncio
async def test_oversized_result_artifacts_and_notify_attachments_round_trip_and_refuse_tampering(
    tmp_path: Path,
) -> None:
    """Oversized task.result, result artifacts, and person.notify attachments upload to UA1_BLOBS and verify/stage at gateway."""
    h = _make_harness(tmp_path)
    h["gw_requests"].record(
        correlation_id="corr_res_1",
        session_key=h["session_key"],
        request_kind="interactive",
        request_text="Generate report",
        conversation_id="conv_blob",
        followup_to_task_id=None,
        active_task_id="task_res_1",
    )

    # Create a workspace file belonging to Alice so agent can attach it safely.
    alice_dir = h["config"].workspace_path / "users" / ALICE_ID
    alice_dir.mkdir(parents=True, exist_ok=True)
    chart_file = alice_dir / "report.png"
    chart_bytes = b"\x89PNG\r\n\x1a\nresult-chart-bytes"
    chart_file.write_bytes(chart_bytes)

    authority = root_task_token(
        h["gw_id"],
        team=TEAM,
        person_ref=ALICE_REF,
        root_task_id="task_res_1",
        request_id="req_res_1",
        issued=h["clock"](),
    )

    long_result = "Z" * (INLINE_TEXT_MAX_CHARS + 1200) + "-RESULT-END"
    result_task = Task(
        task_id="task_res_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, h["clock"]().isoformat())],
        answer=TaskAnswer(
            answer=long_result,
            attachments=[
                UserNotificationAttachment(
                    path=str(chart_file),
                    filename="report.png",
                    content_type="image/png",
                    kind="image",
                    caption="Monthly chart",
                )
            ],
        ),
    )

    await h["agent_bridge"].send_task_result(
        task=result_task,
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
        conversation_id="conv_blob",
        authority=authority,
        person_id=ALICE_ID,
    )
    res_pub = h["agent_outbox_js"].published[-1]
    res_wire = json.loads(res_pub.payload.decode("utf-8"))
    assert str(chart_file) not in res_pub.payload.decode("utf-8")
    assert res_wire["body"]["outcome"]["answer"]["form"] == "file"
    assert len(res_wire["body"]["outcome"]["artifacts"]) == 1

    res_delivery = _verify_published(
        res_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "edge", EDGE_ID, h["gw_id"].runtime),
        scope=f"gw:{TEAM}",
        now=h["clock"](),
    )
    assert await h["gw_bridge"].handle_edge_delivery(res_delivery) is ReplayStatus.NEW
    delivered_res = h["received_gateway_envelopes"][-1].msg_content
    assert isinstance(delivered_res, Task)
    assert delivered_res.answer is not None
    assert delivered_res.answer.answer == long_result
    assert len(delivered_res.answer.attachments) == 1
    staged_chart = delivered_res.answer.attachments[0]
    reader = gateway_staged_attachment_reader(h["config"])
    assert reader.read(staged_chart) == chart_bytes

    # Tampered result answer blob must be refused with DeliveryRefused.
    h["gw_bridge"]._blob_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(DeliveryRefused):
        await h["gw_bridge"].handle_edge_delivery(res_delivery)
    h["gw_bridge"]._blob_store = h["blob_store"]

    # person.notify with attachment -> uploaded to UA1_BLOBS, no local path on wire, staged at gateway.
    notice = UserNotification(
        notification_id="notice_blob_1",
        text="Here is your chart.",
        urgency="normal",
        reason="share_chart",
        source_task_id="task_res_1",
        attachments=[
            UserNotificationAttachment(
                path=str(chart_file),
                filename="report.png",
                content_type="image/png",
                kind="image",
                caption="Notice chart",
            )
        ],
    )
    await h["agent_bridge"].send_person_notify(
        notification=notice,
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
        conversation_id="conv_blob",
        authority=authority,
        person_id=ALICE_ID,
    )
    notify_pub = h["agent_outbox_js"].published[-1]
    assert str(chart_file) not in notify_pub.payload.decode("utf-8")
    notify_wire = json.loads(notify_pub.payload.decode("utf-8"))
    assert len(notify_wire["body"]["attachments"]) == 1
    assert notify_wire["body"]["attachments"][0]["blob"]["sha256"] == sha256_unpadded(chart_bytes)

    notify_delivery = _verify_published(
        notify_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "edge", EDGE_ID, h["gw_id"].runtime),
        scope=f"gw:{TEAM}",
        now=h["clock"](),
    )
    assert await h["gw_bridge"].handle_edge_delivery(notify_delivery) is ReplayStatus.NEW
    delivered_notice = h["received_gateway_envelopes"][-1].msg_content
    assert isinstance(delivered_notice, UserNotification)
    assert len(delivered_notice.attachments) == 1
    assert reader.read(delivered_notice.attachments[0]) == chart_bytes

    # Tampered person.notify blob must be refused with DeliveryRefused.
    h["gw_bridge"]._blob_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(DeliveryRefused):
        await h["gw_bridge"].handle_edge_delivery(notify_delivery)


@pytest.mark.asyncio
async def test_blob_retention_after_request_ends_and_immediate_deletion_on_person_departure(
    tmp_path: Path,
) -> None:
    """A5: blobs expire after request ends + retention_days (via TeamWorkInbox), and delete immediately on departure."""
    h = _make_harness(tmp_path, retention_days=7)

    # 1. Retention after request ends via work.team task.request + task.result copies.
    data1 = b"retention-test-attachment-bytes"
    att1 = store_inbound_attachment_bytes(
        data=data1,
        filename="ret.txt",
        content_type="text/plain",
        config=h["config"],
        session_key=h["session_key"],
        conversation_id="conv_blob",
        origin="web_chat",
    ).attachment
    req1_id = request_context_id(
        Task(task_id="task_ret_1", task_type=MessageMetaType.REQUEST, problem_statement="Ret", attachments=[att1.to_blob_attachment()])
    )
    await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_ret_1",
            manager_id=LEAD_ID,
            instructions="Ret",
            delivery_ref=h["alice_delivery_ref"],
            person_ref=ALICE_REF,
            request_id=req1_id,
            correlation_id="corr_ret_1",
            source_attachments=(att1,),
        )
    )
    sha1 = sha256_unpadded(data1)
    # Copy-first: published[0] is the work.team copy of task.request.
    team_req_pub = h["gw_outbox_js"].published[0]
    team_req_delivery = _verify_published(
        team_req_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "team_services", TEAM, "team-services-1"),
        scope=f"team_services:{TEAM}",
        now=h["clock"](),
    )
    assert await h["team_inbox"].handle_delivery(team_req_delivery) is ReplayStatus.NEW

    # Advance 1 hour, then lead finishes task_ret_1 (shifting expiry from t0+7d to t0+1h+7d).
    h["clock"].advance(hours=1)
    res_task = Task(
        task_id="task_ret_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, h["clock"]().isoformat())],
        answer=TaskAnswer(answer="Done"),
    )
    await h["agent_bridge"].send_task_result(
        task=res_task,
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
    )
    team_res_pub = h["agent_outbox_js"].published[0]
    team_res_delivery = _verify_published(
        team_res_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "team_services", TEAM, "team-services-1"),
        scope=f"team_services:{TEAM}",
        now=h["clock"](),
    )
    assert await h["team_inbox"].handle_delivery(team_res_delivery) is ReplayStatus.NEW

    # At t0 + 7d + 30m (past initial upload expiry t0 + 7d, but before ended_at + 7d): STILL present!
    h["clock"].advance(days=6, hours=23, minutes=30)
    removed, deleted = await h["blob_service"].expire_blobs()
    assert (removed, deleted) == (0, 0)
    meta_still = await stat_blob(h["blob_js"], TEAM, sha1)
    assert meta_still is not None and not meta_still.deleted

    # At t0 + 7d + 2h (past ended_at + 7d): blob is deleted!
    h["clock"].advance(hours=1, minutes=30)
    removed, deleted = await h["blob_service"].expire_blobs()
    assert (removed, deleted) == (1, 1)
    meta_gone = await stat_blob(h["blob_js"], TEAM, sha1)
    assert meta_gone is not None and meta_gone.deleted

    # 2. Immediate deletion when person departs (even before retention expires).
    # Reset clock within test cert window for fresh signing.
    h["clock"].now = START
    data2 = b"departure-immediate-delete-bytes"
    att2 = store_inbound_attachment_bytes(
        data=data2,
        filename="dep.txt",
        content_type="text/plain",
        config=h["config"],
        session_key=h["session_key"],
        conversation_id="conv_blob",
        origin="web_chat",
    ).attachment
    req2_id = request_context_id(
        Task(task_id="task_dep_2", task_type=MessageMetaType.REQUEST, problem_statement="Dep", attachments=[att2.to_blob_attachment()])
    )
    await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_dep_2",
            manager_id=LEAD_ID,
            instructions="Dep",
            delivery_ref=h["alice_delivery_ref"],
            person_ref=ALICE_REF,
            request_id=req2_id,
            correlation_id="corr_dep_2",
            source_attachments=(att2,),
        )
    )
    sha2 = sha256_unpadded(data2)
    meta_before = await stat_blob(h["blob_js"], TEAM, sha2)
    assert meta_before is not None and not meta_before.deleted

    # Mark Alice disabled and run BlobService.delete_person -> deleted immediately!
    h["access_repo"].record_person(
        TeamPersonV1(
            person_ref=ALICE_REF,
            team_id=TEAM,
            person_id=ALICE_ID,
            roles=(),
            standing=PersonStanding.DISABLED,
            changed_at_utc=h["clock"](),
        )
    )
    dep_result = await h["blob_service"].delete_person(ALICE_REF)
    assert dep_result.outcome == "ok"
    assert dep_result.blobs_deleted == 1
    meta_after = await stat_blob(h["blob_js"], TEAM, sha2)
    assert meta_after is not None and meta_after.deleted
