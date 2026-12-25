"""Protocol 1 UA1_BLOBS work attachments, oversized text, digest verification, retention, and departure tests (A5)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import logging
import threading
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import pytest

from access_control.ownership import answer_context_id, request_context_id
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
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
from assistant_gateway.config_delivery_attachments import (
    ConfigGatewayDeliveryAttachmentResolver,
)
from assistant_gateway.inbound_attachments import store_inbound_attachment_bytes
from assistant_gateway.protocol1_work import create_gateway_protocol1_work_bridge
from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.delivery_v1 import (
    UserNotification,
    UserNotificationAttachment,
)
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
from custom_transport.protocol1.knowledge_blobs import TeamServicesBlobStore
from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from team_services.blobs import BlobService
from team_services.work_inbox import TeamWorkInbox
from tests.test_protocol1_blobs import FakeJetStream
from tests.test_protocol1_durable_receiver import (
    BASE_NOW,
    INSTALLATION,
    TEAM,
    _build_trust_and_hosts,
)
from ua_kernel.gateway_domain.protocol1_ports import (
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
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

    def _register_upload(stored: Any) -> UserTaskAttachment:
        att = stored.attachment
        gw_store.upsert_attachment(
            attachment_id=att.attachment_id,
            session_key=session_key,
            conversation_id="conv_blob",
            correlation_id=None,
            filename=att.filename,
            content_type=att.content_type,
            kind=att.kind,
            size_bytes=att.size_bytes,
            sha256=att.sha256,
            local_path=str(stored.local_path),
            owner_canonical_user_id=ALICE_ID,
        )
        return att

    def _load_gw_attachment(att: UserTaskAttachment) -> bytes:
        record = gw_delivery.get_attachment(att.attachment_id)
        assert record is not None and record.local_path
        return staged_reader.read_bytes(record.local_path, record.sha256)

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
        agent_role="lead",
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
        "register_upload": _register_upload,
        "gw_delivery": gw_delivery,
        "projection": projection,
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


def _verify_to_agent(
    h: dict[str, Any], pub: _CapturedPublish, *, scope: str | None = None
) -> DurableDelivery:
    return _verify_published(
        pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=scope or f"agent:{TEAM}:{LEAD_ID}",
        now=h["clock"](),
    )


def _verify_to_edge(h: dict[str, Any], pub: _CapturedPublish) -> DurableDelivery:
    return _verify_published(
        pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "edge", EDGE_ID, h["gw_id"].runtime),
        scope=f"gw:{TEAM}",
        now=h["clock"](),
    )


def _verify_to_team_services(h: dict[str, Any], pub: _CapturedPublish) -> DurableDelivery:
    return _verify_published(
        pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "team_services", TEAM, "team-services-1"),
        scope=f"team_services:{TEAM}",
        now=h["clock"](),
    )


def _store_and_register_upload(
    h: dict[str, Any],
    data: bytes,
    filename: str,
    content_type: str = "text/plain",
    *,
    conversation_id: str = "conv_blob",
    caption: str | None = None,
) -> tuple[Any, UserTaskAttachment]:
    stored = store_inbound_attachment_bytes(
        data=data,
        filename=filename,
        content_type=content_type,
        config=h["config"],
        session_key=h["session_key"],
        conversation_id=conversation_id,
        origin="web_chat",
        caption=caption,
    )
    return stored, h["register_upload"](stored)


def _alice_workspace_file(h: dict[str, Any], filename: str, data: bytes) -> Path:
    alice_dir = h["config"].workspace_path / "users" / ALICE_ID
    alice_dir.mkdir(parents=True, exist_ok=True)
    path = alice_dir / filename
    path.write_bytes(data)
    return path


def _alice_root_token(h: dict[str, Any], root_task_id: str, request_id: str) -> dict[str, Any]:
    return root_task_token(
        h["gw_id"],
        team=TEAM,
        person_ref=ALICE_REF,
        root_task_id=root_task_id,
        request_id=request_id,
        issued=h["clock"](),
    )


async def _send_alice_request(
    h: dict[str, Any],
    task_id: str,
    instructions: str,
    *,
    request_id: str,
    correlation_id: str,
    conversation_id: str | None = "conv_blob",
    source_attachments: tuple[UserTaskAttachment, ...] = (),
    replied_message: RepliedMessage | None = None,
    delivery_mode: str = "interactive",
    origin: str = "person_request",
) -> Any:
    return await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id=task_id,
            manager_id=LEAD_ID,
            instructions=instructions,
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode=delivery_mode,
            origin=origin,
            person_ref=ALICE_REF,
            request_id=request_id,
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            source_attachments=source_attachments,
            replied_message=replied_message,
        )
    )


async def _depart_alice(h: dict[str, Any]) -> Any:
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
    return await h["blob_service"].delete_person(ALICE_REF)


@contextmanager
def _process_verifier(h: dict[str, Any]) -> Iterator[None]:
    from access_control.authority_verifier import (
        AuthorityTokenVerifier,
        get_process_verifier,
        set_process_verifier,
    )

    prev = get_process_verifier()
    set_process_verifier(
        AuthorityTokenVerifier(
            lambda: h["trust_store"],
            people=lambda: h["access_repo"],
            installation=h["installation"],
            clock=h["clock"],
        )
    )
    try:
        yield
    finally:
        set_process_verifier(prev)


@pytest.mark.asyncio
async def test_request_with_attachments_uploads_to_ua1_blobs_with_owner_headers_and_matching_vouch(
    tmp_path: Path,
) -> None:
    """A5: inbound attachment goes to UA1_BLOBS with owner headers & index row; lead decodes with matching request_context_id."""
    h = _make_harness(tmp_path)
    payload_bytes = b"\x89PNG\r\n\x1a\nfake-png-content-for-a5-test"
    stored, source_att = _store_and_register_upload(
        h, payload_bytes, "diagram.png", "image/png", caption="Architecture sketch"
    )
    blob_att = source_att.to_blob_attachment()
    task_for_id = Task(
        task_id="task_att_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Check diagram",
        attachments=[blob_att],
    )
    req_id = request_context_id(task_for_id)

    await _send_alice_request(
        h,
        "task_att_1",
        "Check diagram",
        request_id=req_id,
        correlation_id="corr_att_1",
        source_attachments=(source_att,),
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
    delivery = _verify_to_agent(h, primary_pub)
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
    assert not hasattr(admitted_task.attachments[0], "local_path")
    assert request_context_id(admitted_task) == req_id
    assert delivery.verified.authority is not None
    assert delivery.verified.authority.token.bound_to.request_id == req_id


@pytest.mark.asyncio
async def test_oversized_root_request_and_answer_round_trip_and_refuse_corrupted_digest(tmp_path: Path) -> None:
    """Oversized task.request (> 32,768 chars) and task.answer (> 32,768 chars + attachments) round-trip via UA1_BLOBS and refuse bad digests."""
    h = _make_harness(tmp_path)
    long_instructions = "A" * (INLINE_TEXT_MAX_CHARS + 500) + "-END-MARKER"
    long_replied = RepliedMessage(author="requester", text="R" * 1000 + "-REPLIED")

    await _send_alice_request(
        h,
        "task_big_1",
        long_instructions,
        request_id="req_big_1",
        correlation_id="corr_big_1",
        replied_message=long_replied,
    )
    req_pub = h["gw_outbox_js"].published[-1]
    req_wire = json.loads(req_pub.payload.decode("utf-8"))
    assert len(req_wire["body"]["instructions"]) <= INLINE_TEXT_MAX_CHARS
    assert "root_request" in req_wire["body"]["work"]

    req_delivery = _verify_to_agent(h, req_pub)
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
    stored_ans, _ = _store_and_register_upload(h, ans_bytes, "notes.txt")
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

    ans_delivery = _verify_to_agent(h, ans_pub)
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
    chart_bytes = b"\x89PNG\r\n\x1a\nresult-chart-bytes"
    chart_file = _alice_workspace_file(h, "report.png", chart_bytes)
    authority = _alice_root_token(h, "task_res_1", "req_res_1")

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

    res_delivery = _verify_to_edge(h, res_pub)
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

    notify_delivery = _verify_to_edge(h, notify_pub)
    assert await h["gw_bridge"].handle_edge_delivery(notify_delivery) is ReplayStatus.NEW
    delivered_notice = h["received_gateway_envelopes"][-1].msg_content
    assert isinstance(delivered_notice, UserNotification)
    assert len(delivered_notice.attachments) == 1
    assert reader.read(delivered_notice.attachments[0]) == chart_bytes

    # Tampered person.notify blob must be refused with DeliveryRefused (use a fresh
    # notice_id so C38 notice_id dedupe does not short-circuit before blob verification).
    tampered_notice = UserNotification(
        notification_id="notif_blob_tampered_1",
        task_id="task_res_1",
        text="Here is a tampered chart",
        attachments=notice.attachments,
    )
    await h["agent_bridge"].send_person_notify(
        notification=tampered_notice,
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
        conversation_id="conv_blob",
        authority=authority,
        person_id=ALICE_ID,
    )
    tampered_pub = h["agent_outbox_js"].published[-1]
    tampered_delivery = _verify_to_edge(h, tampered_pub)
    h["gw_bridge"]._blob_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(DeliveryRefused):
        await h["gw_bridge"].handle_edge_delivery(tampered_delivery)


@pytest.mark.asyncio
async def test_blob_retention_after_request_ends_and_immediate_deletion_on_person_departure(
    tmp_path: Path,
) -> None:
    """A5: blobs expire after request ends + retention_days (via TeamWorkInbox), and delete immediately on departure."""
    h = _make_harness(tmp_path, retention_days=7)

    # 1. Retention after request ends via work.team task.request + task.result copies.
    data1 = b"retention-test-attachment-bytes"
    _, att1 = _store_and_register_upload(h, data1, "ret.txt")
    req1_id = request_context_id(
        Task(task_id="task_ret_1", task_type=MessageMetaType.REQUEST, problem_statement="Ret", attachments=[att1.to_blob_attachment()])
    )
    await _send_alice_request(
        h,
        "task_ret_1",
        "Ret",
        request_id=req1_id,
        correlation_id="corr_ret_1",
        conversation_id=None,
        source_attachments=(att1,),
    )
    sha1 = sha256_unpadded(data1)
    # Copy-first: published[0] is the work.team copy of task.request.
    team_req_delivery = _verify_to_team_services(h, h["gw_outbox_js"].published[0])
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
    team_res_delivery = _verify_to_team_services(h, h["agent_outbox_js"].published[0])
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
    _, att2 = _store_and_register_upload(h, data2, "dep.txt")
    req2_id = request_context_id(
        Task(task_id="task_dep_2", task_type=MessageMetaType.REQUEST, problem_statement="Dep", attachments=[att2.to_blob_attachment()])
    )
    await _send_alice_request(
        h,
        "task_dep_2",
        "Dep",
        request_id=req2_id,
        correlation_id="corr_dep_2",
        conversation_id=None,
        source_attachments=(att2,),
    )
    sha2 = sha256_unpadded(data2)
    meta_before = await stat_blob(h["blob_js"], TEAM, sha2)
    assert meta_before is not None and not meta_before.deleted

    # Mark Alice disabled and run BlobService.delete_person -> deleted immediately!
    dep_result = await _depart_alice(h)
    assert dep_result.outcome == "ok"
    assert dep_result.blobs_deleted == 1
    meta_after = await stat_blob(h["blob_js"], TEAM, sha2)
    assert meta_after is not None and meta_after.deleted


@pytest.mark.asyncio
async def test_c57_scheduled_run_blobs_carry_person_and_request_headers_and_delete_on_departure(
    tmp_path: Path,
) -> None:
    """C57: scheduled runs without task_context tag outbound blobs with schedule_run person+request and delete on departure."""
    from custom_agents.protocol1_work import dispatch_gateway_protocol1_outbound
    from custom_messages.contracts.access_v2 import (
        AuthorityTokenRecord,
        ScheduleRunIdentityV1,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_transport.protocol1.authority_tokens import schedule_permit_token
    from tests.test_protocol1_durable_receiver import example_identity

    h = _make_harness(tmp_path)
    result_bytes = b"\x89PNG\r\n\x1a\nscheduled-result-artifact"
    result_file = _alice_workspace_file(h, "sched_report.png", result_bytes)
    notify_bytes = b"\x89PNG\r\n\x1a\nscheduled-notify-attachment"
    notify_file = _alice_workspace_file(h, "sched_alert.png", notify_bytes)

    scheduler_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
    permit_dict = schedule_permit_token(
        scheduler_id,
        team=TEAM,
        schedule_id="sched_daily_1",
        person_ref=ALICE_REF,
        issued=h["clock"](),
    )
    run_id = "schedule_run_c57_1"
    schedule_run = ScheduleRunIdentityV1(
        permit=AuthorityTokenRecord.model_validate(permit_dict),
        context_id=run_id,
        conversation_id="conv_sched",
        started_at_utc=h["clock"](),
    )
    gw_ctx = GatewayContext(
        delivery_ref=h["alice_delivery_ref"],
        canonical_user_id=ALICE_ID,
        task_context=None,
        schedule_run=schedule_run,
    )
    agent_stub = SimpleNamespace(
        id=LEAD_ID,
        team_id=TEAM,
        protocol1=AgentProtocol1Collaborators(work_bridge=h["agent_bridge"], default_edge=EDGE_ID),
        task_manager=None,
    )

    # 1. Scheduled task.result with oversized answer text + result artifact.
    long_text = "S" * (INLINE_TEXT_MAX_CHARS + 400) + "-SCHED-END"
    result_task = Task(
        task_id="task_sched_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, h["clock"]().isoformat())],
        answer=TaskAnswer(
            answer=long_text,
            attachments=[
                UserNotificationAttachment(
                    path=str(result_file),
                    filename="sched_report.png",
                    content_type="image/png",
                    kind="image",
                )
            ],
        ),
    )
    result_env = MessageEnvelope(
        msg_header=MessageHeader(from_id=LEAD_ID, to_id=f"{TEAM}_gateway_response"),
        msg_meta=MessageMeta(conversation_id="conv_sched", gateway_context=gw_ctx),
        msg_content=result_task,
    )
    assert await dispatch_gateway_protocol1_outbound(
        agent_stub, envelope=result_env, routing_key=f"{TEAM}_gateway_response"
    )

    # 2. Scheduled person.notify with attachment.
    notice = UserNotification(
        notification_id="notice_sched_1",
        text="Scheduled update",
        urgency="normal",
        reason="scheduled_update",
        source_task_id="task_sched_1",
        attachments=[
            UserNotificationAttachment(
                path=str(notify_file),
                filename="sched_alert.png",
                content_type="image/png",
                kind="image",
            )
        ],
    )
    notify_env = MessageEnvelope(
        msg_header=MessageHeader(from_id=LEAD_ID, to_id=f"{TEAM}_gateway_response"),
        msg_meta=MessageMeta(conversation_id="conv_sched", gateway_context=gw_ctx),
        msg_content=notice,
    )
    assert await dispatch_gateway_protocol1_outbound(
        agent_stub, envelope=notify_env, routing_key=f"{TEAM}_gateway_response"
    )

    expected_shas = [
        sha256_unpadded(long_text.encode("utf-8")),
        sha256_unpadded(result_bytes),
        sha256_unpadded(notify_bytes),
    ]
    for digest in expected_shas:
        meta = await stat_blob(h["blob_js"], TEAM, digest)
        assert meta is not None and not meta.deleted
        assert meta.headers[HEADER_PERSON] == [ALICE_REF]
        assert meta.headers[HEADER_REQUEST] == [run_id]
        owners = h["blob_repo"].list_owners(TEAM, digest)
        assert len(owners) == 1
        assert owners[0].person_ref == ALICE_REF
        assert owners[0].owner_id == run_id

    # Mark Alice departed and verify all 3 scheduled-run blobs are deleted immediately.
    dep = await _depart_alice(h)
    assert dep.outcome == "ok"
    assert dep.blobs_deleted == 3
    for digest in expected_shas:
        meta_after = await stat_blob(h["blob_js"], TEAM, digest)
        assert meta_after is not None and meta_after.deleted


@pytest.mark.asyncio
async def test_c58_build_agent_bridge_uses_host_blob_store_and_marshals_across_two_loops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C58: build_agent_protocol1_work_bridge wires blob_store from host and marshals JS/blob calls onto host.loop."""
    from custom_agents import agent_requests
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_transport.protocol1.blobs import BlobOwner

    h = _make_harness(tmp_path)
    # Deliberately clear global _PROCESS_HOST so bridge MUST wire from passed host.
    monkeypatch.setattr(agent_requests, "_PROCESS_HOST", None)

    agent_loop = asyncio.get_running_loop()
    host_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_host_loop() -> None:
        asyncio.set_event_loop(host_loop)
        loop_ready.set()
        host_loop.run_forever()

    thread = threading.Thread(target=_run_host_loop, daemon=True)
    thread.start()
    assert loop_ready.wait(timeout=5.0)

    call_loops: list[tuple[str, asyncio.AbstractEventLoop]] = []

    class _LoopCheckingBlobJS:
        def __init__(self, inner: FakeJetStream) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            attr = getattr(self._inner, name)
            if not callable(attr):
                return attr

            async def _checked(*args: Any, **kwargs: Any) -> Any:
                call_loops.append((f"blob:{name}", asyncio.get_running_loop()))
                assert asyncio.get_running_loop() is host_loop
                return await attr(*args, **kwargs)

            return _checked

    class _LoopCheckingOutboxJS:
        def __init__(self, inner: _FakeOutboxJS) -> None:
            self._inner = inner

        async def publish(self, subject: str, payload: bytes, **kwargs: Any) -> Any:
            call_loops.append(("publish", asyncio.get_running_loop()))
            assert asyncio.get_running_loop() is host_loop
            return await self._inner.publish(subject, payload, **kwargs)

    host_outbox_js = _FakeOutboxJS()
    checked_blob_js = _LoopCheckingBlobJS(h["blob_js"])
    checked_outbox_js = _LoopCheckingOutboxJS(host_outbox_js)

    class _TwoLoopHost:
        loop = host_loop
        profile = SimpleNamespace(runtime="agent-1")
        host = SimpleNamespace(
            identity=h["lead_id"],
            nc=SimpleNamespace(jetstream=lambda: checked_outbox_js),
        )

        async def run_on_host_loop(self, coro: Any) -> Any:
            if asyncio.get_running_loop() is host_loop:
                return await coro
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, host_loop))

        def protocol1_identity(self) -> Any:
            return h["lead_id"]

        def protocol1_jetstream(self) -> Any:
            return checked_outbox_js

        async def blob_store_handle(self) -> Any:
            return checked_blob_js

        async def register_blob(self, body: dict[str, Any], *, timeout: float = 30.0) -> Any:
            _ = timeout

            async def _do() -> Any:
                call_loops.append(("register_blob", asyncio.get_running_loop()))
                assert asyncio.get_running_loop() is host_loop
                raw_owner = body["owner"]
                owner = (
                    BlobOwner(request_id=raw_owner["request_id"], person_ref=body.get("person"))
                    if raw_owner.get("type") == "request"
                    else BlobOwner(agent_id=raw_owner["agent_id"], person_ref=body.get("person"))
                )
                res = await h["blob_service"].register(
                    sha256=body["sha256"],
                    size=int(body["size"]),
                    owner=owner,
                )
                return {"outcome": res.outcome, "present": res.present, "message": res.message}

            return await self.run_on_host_loop(_do())

    try:
        chart_file = _alice_workspace_file(h, "two_loop.png", b"\x89PNG\r\n\x1a\ntwo-loop-bytes")

        from custom_agents.agent_runtime_state import AgentProtocol1Collaborators

        agent_stub = SimpleNamespace(
            id=LEAD_ID,
            team_id=TEAM,
            is_team_lead=True,
            logger=logging.getLogger("test.work_blobs.c58"),
            instance_root=str(h["config"].instance_root),
            instance_config_path=str(Path(h["config"].instance_root) / "instance_config.yaml"),
            protocol1=AgentProtocol1Collaborators(),
            task_manager=SimpleNamespace(
                db_path=str(tmp_path / "shared.db"),
                storage_settings=h["storage"],
                get_task_info=lambda _tid: None,
            ),
            _runtime_storage_settings=h["storage"],
        )
        host_stub = _TwoLoopHost()

        admitted_two_loop: list[DecodedProtocol1TaskRequest] = []

        async def _on_req_two_loop(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
            admitted_two_loop.append(decoded)
            return ReplayStatus.NEW

        bridge = build_agent_protocol1_work_bridge(
            agent_stub,
            host_stub,
            inbox_ready=lambda: None,
            on_admitted=lambda: None,
            clock=h["clock"],
        )
        bridge._on_task_request = _on_req_two_loop
        bridge._clock = h["clock"]
        assert bridge._blob_store is not None

        # Outbound task.result (oversized + artifact) called from agent_loop != host_loop.
        assert asyncio.get_running_loop() is agent_loop
        assert agent_loop is not host_loop
        authority = _alice_root_token(h, "task_2loop_1", "req_2loop_1")
        long_ans = "L" * (INLINE_TEXT_MAX_CHARS + 300) + "-2LOOP"
        await bridge.send_task_result(
            task=Task(
                task_id="task_2loop_1",
                task_type=MessageMetaType.RESPONSE,
                problem_statement="",
                task_state=[(ProgressState.COMPLETED, h["clock"]().isoformat())],
                answer=TaskAnswer(
                    answer=long_ans,
                    attachments=[
                        UserNotificationAttachment(
                            path=str(chart_file),
                            filename="two_loop.png",
                            content_type="image/png",
                            kind="image",
                        )
                    ],
                ),
            ),
            reply_edge=EDGE_ID,
            delivery_ref=h["alice_delivery_ref"],
            conversation_id="conv_2loop",
            authority=authority,
            person_id=ALICE_ID,
        )
        assert len(host_outbox_js.published) >= 2

        # Outbound person.notify with attachment from agent_loop != host_loop.
        await bridge.send_person_notify(
            notification=UserNotification(
                notification_id="notify_2loop_1",
                text="Two-loop chart",
                urgency="normal",
                reason="test",
                source_task_id="task_2loop_1",
                attachments=[
                    UserNotificationAttachment(
                        path=str(chart_file),
                        filename="two_loop.png",
                        content_type="image/png",
                        kind="image",
                    )
                ],
            ),
            reply_edge=EDGE_ID,
            delivery_ref=h["alice_delivery_ref"],
            conversation_id="conv_2loop",
            authority=authority,
            person_id=ALICE_ID,
        )

        # Inbound oversized task.request decoded on agent_loop -> blob get marshaled onto host_loop.
        long_prompt = "P" * (INLINE_TEXT_MAX_CHARS + 250) + "-PROMPT-2LOOP"
        await _send_alice_request(
            h,
            "task_2loop_in",
            long_prompt,
            request_id="req_2loop_in",
            correlation_id="corr_2loop_in",
            conversation_id="conv_2loop",
        )
        req_delivery = _verify_to_agent(h, h["gw_outbox_js"].published[-1])
        assert await bridge.handle_inbox_delivery(req_delivery) is ReplayStatus.NEW
        assert len(admitted_two_loop) == 1
        assert admitted_two_loop[0].envelope.msg_content.problem_statement == long_prompt

        # Every single JetStream / register_blob / publish operation ran on host_loop.
        ops = {op for op, _lp in call_loops}
        assert {"register_blob", "publish"}.issubset(ops)
        assert any(op.startswith("blob:") for op in ops)
        assert all(lp is host_loop for _op, lp in call_loops)
    finally:
        host_loop.call_soon_threadsafe(host_loop.stop)
        thread.join(timeout=5.0)
        host_loop.close()


@pytest.mark.asyncio
async def test_c59_missing_stager_raises_and_sensitive_blob_filenames_stage_safely(tmp_path: Path) -> None:
    """C59: missing outbound_attachment_stager fails explicitly instead of dropping files; sensitive names stage safely."""
    from access_control.sensitive_paths import sensitive_reason

    h = _make_harness(tmp_path)
    chart_file = _alice_workspace_file(h, "chart.png", b"\x89PNG\r\n\x1a\nc59-chart")
    authority = _alice_root_token(h, "task_c59_1", "req_c59_1")
    await h["agent_bridge"].send_person_notify(
        notification=UserNotification(
            notification_id="notice_c59_1",
            text="File attached",
            urgency="normal",
            reason="share",
            source_task_id="task_c59_1",
            attachments=[
                UserNotificationAttachment(
                    path=str(chart_file),
                    filename="chart.png",
                    content_type="image/png",
                    kind="image",
                )
            ],
        ),
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
        conversation_id="conv_blob",
        authority=authority,
        person_id=ALICE_ID,
    )
    notify_delivery = _verify_to_edge(h, h["agent_outbox_js"].published[-1])

    # 1. Missing stager must raise RuntimeError rather than silently delivering without files.
    h["gw_bridge"]._outbound_attachment_stager = None
    with pytest.raises(RuntimeError, match="outbound_attachment_stager"):
        await h["gw_bridge"].handle_edge_delivery(notify_delivery)

    # 2. Sensitive filenames (.env, cert.pem, priv.key, id_rsa) stage safely and pass the resolver.
    resolver = ConfigGatewayDeliveryAttachmentResolver(config=h["config"])
    for bad_name in (".env", "cert.pem", "priv.key", "id_rsa", ".env.production"):
        staged = stage_verified_blob_attachment(
            b"safe-blob-payload",
            filename=bad_name,
            content_type="text/plain",
            kind="document",
            caption=None,
            config=h["config"],
            person_id=ALICE_ID,
        )
        assert staged.filename == "attachment"
        assert sensitive_reason(Path(staged.path)) is None
        resolved = resolver.resolve(
            UserNotification(
                notification_id=f"n_{bad_name}",
                text="Test",
                urgency="normal",
                reason="test",
                attachments=[staged],
            ),
            person_id=ALICE_ID,
        )
        assert len(resolved) == 1
        assert Path(resolved[0].path).read_bytes() == b"safe-blob-payload"


@pytest.mark.asyncio
async def test_c60_partial_file_result_preserves_missing_note_and_needs_root_request_blob_limits(
    tmp_path: Path,
) -> None:
    """C60: partial task.result with form='file' keeps the '(Incomplete: ...)' note; replied_message uses 16,000 limit."""
    from custom_transport.protocol1.work_blobs import needs_root_request_blob

    h = _make_harness(tmp_path)
    h["gw_requests"].record(
        correlation_id="corr_c60_1",
        session_key=h["session_key"],
        request_kind="interactive",
        request_text="Do multi-step work",
        conversation_id="conv_blob",
        followup_to_task_id=None,
        active_task_id="task_c60_1",
    )
    authority = _alice_root_token(h, "task_c60_1", "req_c60_1")
    long_partial = "P" * (INLINE_TEXT_MAX_CHARS + 500) + "-PARTIAL-BODY"
    partial_task = Task(
        task_id="task_c60_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.PARTIAL, h["clock"]().isoformat())],
        answer=TaskAnswer(answer=long_partial),
        errors=["Waiting on vendor approval"],
    )
    await h["agent_bridge"].send_task_result(
        task=partial_task,
        reply_edge=EDGE_ID,
        delivery_ref=h["alice_delivery_ref"],
        conversation_id="conv_blob",
        authority=authority,
        person_id=ALICE_ID,
    )
    res_pub = h["agent_outbox_js"].published[-1]
    res_wire = json.loads(res_pub.payload.decode("utf-8"))
    assert res_wire["body"]["outcome"]["state"] == "partial"
    assert res_wire["body"]["outcome"]["answer"]["form"] == "file"

    res_delivery = _verify_to_edge(h, res_pub)
    assert await h["gw_bridge"].handle_edge_delivery(res_delivery) is ReplayStatus.NEW
    delivered = h["received_gateway_envelopes"][-1].msg_content
    assert isinstance(delivered, Task)
    assert delivered.answer is not None
    assert delivered.answer.answer.startswith(long_partial)
    assert "\n\n(Incomplete: Waiting on vendor approval)" in delivered.answer.answer

    # needs_root_request_blob only trips when instructions exceed INLINE_TEXT_MAX_CHARS.
    max_replied = RepliedMessage(author="requester", text="r" * 16_000, quoted_text="q" * 16_000)
    assert needs_root_request_blob(instructions="x" * INLINE_TEXT_MAX_CHARS, replied_message=max_replied) is False
    assert needs_root_request_blob(instructions="x" * (INLINE_TEXT_MAX_CHARS + 1), replied_message=None) is True


@pytest.mark.asyncio
async def test_unit9_part2_local_path_and_ua_attachments_gone_and_agent_tools_read_ua1_blobs(
    tmp_path: Path,
) -> None:
    """Unit 9 Part 2: ua_attachments & local_path are gone; agent tools read UA1_BLOBS and refuse corrupted digests."""
    from pydantic import ValidationError

    from custom_messages.contracts.attachments_v1 import AttachmentStorageRef
    from custom_tools.user_attachment_tools import inspect_user_attachment
    from runtime_settings.interactive_apps import WebChatAttachmentSettings
    from tests.conversation_attachment_support import _lead, set_test_blob_store
    from tests.task_work_support import use_agent

    # 1. Retired contracts and modules are gone.
    assert not hasattr(UserTaskAttachment, "local_path")
    with pytest.raises(ValidationError):
        AttachmentStorageRef(storage_type="local", path="/tmp/legacy.png")  # type: ignore[arg-type,call-arg]
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("assistant_gateway.application.attachment_replication")
    for retired in (
        "nats_object_bucket",
        "nats_object_ttl_seconds",
        "nats_object_max_bytes",
        "remote_copy_enabled",
    ):
        assert retired not in WebChatAttachmentSettings.model_fields

    # 2. Agent attachment tools read a protocol 1 UA1_BLOBS upload and refuse a corrupted digest.
    h = _make_harness(tmp_path)
    text_bytes = b"Protocol 1 blob line 1\nProtocol 1 blob line 2\n"
    _, source_att = _store_and_register_upload(h, text_bytes, "notes.txt")
    blob_att = source_att.to_blob_attachment()
    req_id = request_context_id(
        Task(task_id="task_u9_1", task_type=MessageMetaType.REQUEST, problem_statement="Read notes", attachments=[blob_att])
    )
    await _send_alice_request(
        h,
        "task_u9_1",
        "Read notes",
        request_id=req_id,
        correlation_id="corr_u9_1",
        source_attachments=(source_att,),
    )
    req_delivery = _verify_to_agent(h, h["gw_outbox_js"].published[-1])
    assert await h["agent_bridge"].handle_inbox_delivery(req_delivery) is ReplayStatus.NEW
    admitted_task = h["admitted_requests"][-1].envelope.msg_content
    assert isinstance(admitted_task, Task)

    # Wire a lead agent holding that task with h["blob_store"] (real UA1_BLOBS FakeJetStream).
    with _process_verifier(h):
        lead = _lead(tmp_path / "lead_u9", h["config"].layout)
        lead.team_id = TEAM
        lead.task_manager.set_owner_identity(LEAD_ID, "Lead", TEAM, "TeamArchitect")
        set_test_blob_store(lead, h["blob_store"])
        lead.task_manager.add_task(
            admitted_task,
            h["admitted_requests"][-1].envelope.msg_header,
            h["admitted_requests"][-1].envelope.msg_meta,
            owner_person_id=ALICE_ID,
        )
        use_agent(lead, "task_u9_1")

        res = inspect_user_attachment._tool_func(attachment_id=blob_att.attachment_id)
        assert res["status"] == "success"
        payload = json.loads(res["content"][0]["text"])
        assert "Protocol 1 blob line 1" in json.dumps(payload["inspection"])
        assert "storage_refs" not in json.dumps(payload)

        # Corrupt the blob bytes behind UA1_BLOBS -> inspect_user_attachment refuses with reason=corrupted!
        set_test_blob_store(lead, _TamperedBlobStore(h["blob_store"]))
        bad_res = inspect_user_attachment._tool_func(attachment_id=blob_att.attachment_id)
        assert bad_res["status"] == "error"
        bad_payload = json.loads(bad_res["content"][0]["text"])
        assert bad_payload["result"] == "refused"
        assert bad_payload["reason"] == "corrupted"


@pytest.mark.asyncio
async def test_c61_guidance_attachments_upload_to_ua1_blobs_and_hold_on_failure(tmp_path: Path) -> None:
    """C61: GatewayThreadGuidance uploads steering attachments to UA1_BLOBS (holding on failure) so agents read from UA1_BLOBS."""
    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.request_context import (
        GatewayRequestContextService,
        GatewayRequestContextSettings,
    )
    from assistant_gateway.application.team_commands import GatewayTeamCommandService
    from assistant_gateway.application.thread_guidance import (
        UNCONFIRMED_TEXT,
        GatewayThreadGuidance,
        GatewayThreadGuidanceSettings,
    )
    from assistant_gateway.runtime_ports import SystemGatewayClock
    from custom_agents.protocol1_control_work import (
        DecodedTaskSteer,
        apply_protocol1_task_steer,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        PERSON_GUIDANCE_SOURCE,
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from custom_tools.user_attachment_tools import inspect_user_attachment
    from tests.conversation_attachment_support import _lead, set_test_blob_store
    from tests.task_work_support import use_agent
    from ua_kernel.gateway_domain.request_state import RUN_STATE_RUNNING

    h = _make_harness(tmp_path)
    gw_requests = h["gw_requests"]
    gw_requests.record(
        correlation_id="corr_root_c61",
        session_key=h["session_key"],
        request_kind="interactive",
        request_text="Start working",
        conversation_id="conv_c61",
        followup_to_task_id=None,
        status="running",
        active_task_id="task_root_c61",
        run_state=RUN_STATE_RUNNING,
    )
    running = gw_requests.get("corr_root_c61")
    assert running is not None

    guidance_bytes = b"Follow-up guidance specification line 1\nLine 2\n"
    stored, guidance_att = _store_and_register_upload(
        h, guidance_bytes, "followup.txt", conversation_id="conv_c61"
    )
    expected_digest = sha256_unpadded(guidance_bytes)

    class _TokenSigner:
        def sign_root_task_token(
            self, *, person_ref: str, root_task_id: str, request_id: str, team: str
        ) -> AuthorityTokenRecord:
            return AuthorityTokenRecord.model_validate(
                root_task_token(
                    h["gw_id"],
                    team=team,
                    person_ref=person_ref,
                    root_task_id=root_task_id,
                    request_id=request_id,
                    issued=h["clock"](),
                )
            )

    class _IdentityStub:
        def resolve_canonical_user(self, **_kwargs: Any) -> Any:
            return None

        def resolve_user_by_id(self, _user_id: str) -> Any:
            return None

        def lookup_bound_user(self, **_kwargs: Any) -> tuple[Any, Any]:
            return None, None

    request_ctx = GatewayRequestContextService(
        settings=GatewayRequestContextSettings(
            instance_name="inst_c61",
            team_id=TEAM,
            users_enabled=False,
            default_canonical_user_id=ALICE_ID,
            default_display_name="Alice",
            default_timezone="UTC",
            heartbeat_source_id="hb_c61",
        ),
        identity=_IdentityStub(),
        delivery_refs=h["projection"]._delivery_refs,
        token_signer=_TokenSigner(),
        person_ref_resolver=lambda _uid: ALICE_REF,
    )

    reply_queues: dict[str, asyncio.Queue[MessageEnvelope]] = {}

    class _ManagerStub:
        manager_id = LEAD_ID

        @asynccontextmanager
        async def response_channel(self, correlation_id: str):
            q: asyncio.Queue[MessageEnvelope] = asyncio.Queue()
            reply_queues[correlation_id] = q
            try:
                yield q
            finally:
                reply_queues.pop(correlation_id, None)

    sent_commands: list[tuple[str, dict[str, Any], str, str]] = []

    class _TeamServicesStub:
        async def command(
            self, kind: str, body: dict[str, Any], *, person_ref: str, request_id: str
        ) -> dict[str, Any]:
            sent_commands.append((kind, dict(body), person_ref, request_id))
            return {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False}

    class _RefsStub:
        def person_ref(self, person_id: str) -> str | None:
            return ALICE_REF if person_id == ALICE_ID else None

    class _EventOutputStub:
        async def emit(self, _event: Any) -> None:
            return None

    class _IdGen:
        def next_id(self, prefix: str = "id") -> str:
            return f"{prefix}_c61"

    guidance = GatewayThreadGuidance(
        settings=GatewayThreadGuidanceSettings(),
        requests=gw_requests,
        sessions=h["projection"]._sessions,
        manager=_ManagerStub(),
        team_commands=GatewayTeamCommandService(
            team_services=_TeamServicesStub(),
            references=_RefsStub(),
            request_ids=lambda: "steer_c61",
        ),
        request_context=request_ctx,
        local_responses=GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(instance_name="inst_c61", response_route="gw_resp"),
            id_generator=_IdGen(),
        ),
        event_output=_EventOutputStub(),
        clock=SystemGatewayClock(),
        protocol1_work=h["gw_bridge"],
    )

    held = guidance.held_record(
        correlation_id="corr_guide_c61",
        running=running,
        text="Please also use followup.txt",
        attachments=(guidance_att,),
        replied_message=None,
    )
    gw_requests.record_guidance(
        correlation_id="corr_guide_c61",
        session_key=h["session_key"],
        request_text="Please also use followup.txt",
        conversation_id="conv_c61",
        target=running,
        held=held,
    )

    # 1. If UA1_BLOBS upload fails, guidance stays held and tasks.steer is NOT called.
    real_blob_store = h["gw_bridge"]._blob_store

    class _FailingBlobStore:
        def __init__(self) -> None:
            self.attempts = 0

        async def put(self, *_args: Any, **_kwargs: Any) -> Any:
            self.attempts += 1
            raise RuntimeError("NATS disconnected")

    failing_store = _FailingBlobStore()
    h["gw_bridge"]._blob_store = failing_store
    fail_reply = await guidance.deliver("corr_guide_c61")
    assert failing_store.attempts == 1
    assert fail_reply.text == UNCONFIRMED_TEXT
    assert sent_commands == []
    assert gw_requests.get_held_guidance("corr_guide_c61") is not None
    assert await stat_blob(h["blob_js"], TEAM, expected_digest) is None

    # 2. Restore real FakeJetStream UA1_BLOBS store and retry_held(): blob uploads with owner headers and agent reads it!
    h["gw_bridge"]._blob_store = real_blob_store
    await guidance.retry_held()
    assert gw_requests.get_held_guidance("corr_guide_c61") is None
    assert len(sent_commands) == 1
    sent_kind, sent_body, sent_person_ref, sent_req_id = sent_commands[0]
    assert sent_kind == "tasks.steer"
    assert sent_person_ref == ALICE_REF
    assert sent_req_id == "corr_guide_c61"
    assert sent_body["steer_id"] == "corr_guide_c61"
    assert sent_body["task_id"] == "task_root_c61"
    wire_attachments = sent_body.get("attachments") or []
    assert len(wire_attachments) == 1
    expected_req_id = "corr_guide_c61"

    meta = await stat_blob(h["blob_js"], TEAM, expected_digest)
    assert meta is not None and not meta.deleted
    assert meta.headers[HEADER_PERSON] == [ALICE_REF]
    assert meta.headers[HEADER_REQUEST] == [expected_req_id]
    owners = h["blob_repo"].list_owners(TEAM, expected_digest)
    assert len(owners) == 1
    assert owners[0].person_ref == ALICE_REF
    assert owners[0].owner_id == expected_req_id

    # Agent receives protocol 1 task.steer and reads the attachment purely from FakeJetStream UA1_BLOBS (no disk scanning).
    with _process_verifier(h):
        lead = _lead(tmp_path / "lead_c61", h["config"].layout)
        lead.team_id = TEAM
        lead.task_manager.set_owner_identity(LEAD_ID, "Lead", TEAM, "TeamArchitect")
        # Strictly FakeJetStream UA1_BLOBS store — never _TestUploadDirBlobStore!
        set_test_blob_store(lead, h["blob_store"])
        root_token = AuthorityTokenRecord.model_validate(
            _alice_root_token(h, "task_root_c61", "req_root_c61")
        )
        lead.task_manager.add_task(
            Task(task_id="task_root_c61", task_type=MessageMetaType.REQUEST, problem_statement="Start working"),
            MessageHeader(from_agent_id="gw_resp", to_routing_path=LEAD_ID),
            MessageMeta(
                conversation_id="conv_c61",
                gateway_context=GatewayContext(
                    delivery_ref=h["alice_delivery_ref"],
                    canonical_user_id=ALICE_ID,
                    task_context=root_token,
                ),
            ),
            owner_person_id=ALICE_ID,
        )
        decoded_steer = DecodedTaskSteer(
            task_id="task_root_c61",
            steer_id="corr_guide_c61",
            person_steering_id="corr_guide_c61",
            action_type="guidance",
            guidance_source=PERSON_GUIDANCE_SOURCE,
            guidance_text=str(sent_body["text"]),
            attachments=tuple(wire_attachments),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team_services",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        await apply_protocol1_task_steer(
            lead,
            task_info=lead.task_manager.get_task_info("task_root_c61"),
            decoded=decoded_steer,
            blob_store=h["blob_store"],
        )
        # Remove the gateway's local upload file to prove the agent reads strictly from UA1_BLOBS.
        stored.local_path.unlink()
        use_agent(lead, "task_root_c61")
        res = inspect_user_attachment._tool_func(attachment_id=guidance_att.attachment_id)
        assert res["status"] == "success"
        payload = json.loads(res["content"][0]["text"])
        assert "Follow-up guidance specification line 1" in json.dumps(payload["inspection"])


@pytest.mark.asyncio
async def test_c63_transient_blob_read_errors_wrap_as_blob_error_without_crashing(tmp_path: Path) -> None:
    """C63: Transient NATS/JetStream/host/timeout errors wrap in BlobError so tools and direct image input fail gracefully."""
    import nats.errors
    import nats.js.errors

    from ua_kernel.agent_request_errors import AgentUnreachable
    from custom_agents.conversation_attachments import (
        UPLOAD_UNREADABLE,
        LocatedUpload,
        _run_blob_coro_sync,
    )
    from custom_agents.sdk.strands.turn import _direct_image_input
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_tools.local_media_context_tool import load_local_media_for_model_context
    from custom_tools.task_uploads import RESULT_UPLOAD_UNAVAILABLE
    from custom_tools.user_attachment_tools import inspect_user_attachment
    from custom_transport.protocol1.blobs import (
        BlobCorrupted,
        BlobDeleted,
        BlobError,
        BlobNotFound,
        BlobTooLarge,
    )
    from tests.conversation_attachment_support import _lead, set_test_blob_store
    from tests.task_work_support import use_agent

    h = _make_harness(tmp_path)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"0" * 64
    digest_hex = hashlib.sha256(png_bytes).hexdigest()
    digest_b64 = sha256_unpadded(png_bytes)
    att = UserTaskAttachment(
        attachment_id="att_c63_1",
        filename="diagram.png",
        content_type="image/png",
        kind="image",
        size_bytes=len(png_bytes),
        sha256=digest_hex,
    ).to_blob_attachment()
    txt_bytes = b"Transient read check\n"
    txt_att = UserTaskAttachment(
        attachment_id="att_c63_txt",
        filename="notes.txt",
        content_type="text/plain",
        kind="document",
        size_bytes=len(txt_bytes),
        sha256=hashlib.sha256(txt_bytes).hexdigest(),
    ).to_blob_attachment()

    class _RaisingStore:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def get(self, _ref: Any, *, max_bytes: int = 0) -> bytes:
            del max_bytes
            raise self._exc

    # 1. Specific BlobError subclasses are preserved verbatim.
    for blob_exc in (
        BlobNotFound("missing"),
        BlobDeleted("deleted"),
        BlobCorrupted("bad"),
        BlobTooLarge("huge"),
    ):
        located = LocatedUpload(
            path=Path("diagram.png"),
            size_bytes=len(png_bytes),
            blob_ref={"sha256": digest_b64, "size": len(png_bytes), "media_type": "image/png"},
            expected_sha256_b64=digest_b64,
            blob_store=_RaisingStore(blob_exc),
        )
        with pytest.raises(type(blob_exc)):
            await located.read_bytes_async(max_bytes=1024 * 1024)

    # 2. Transient NATS, JetStream, host-unreachable, and TimeoutError wrap into BlobError.
    transient_errors: list[BaseException] = [
        AgentUnreachable("team-services down"),
        nats.errors.ConnectionClosedError(),
        nats.errors.NoRespondersError(),
        nats.js.errors.APIError(code=503, err_code=10008, description="unavailable"),
        TimeoutError(),
    ]
    lead = _lead(tmp_path / "lead_c63", h["config"].layout)
    lead.team_id = TEAM
    lead.task_manager.set_owner_identity(LEAD_ID, "Lead", TEAM, "TeamArchitect")
    lead.task_manager.add_task(
        Task(
            task_id="task_c63_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Look at diagram.png",
            attachments=[att, txt_att],
        ),
        MessageHeader(from_agent_id="gw_resp", to_routing_path=LEAD_ID),
        MessageMeta(conversation_id="conv_c63"),
        owner_person_id=ALICE_ID,
    )
    use_agent(lead, "task_c63_1")

    for exc in transient_errors:
        store = _RaisingStore(exc)
        set_test_blob_store(lead, store)

        # _direct_image_input skips the image gracefully instead of crashing the turn.
        blocks, audit = await _direct_image_input(
            att,
            upload_folder=None,
            task_id="task_c63_1",
            conversation_id="conv_c63",
            blob_store=store,
        )
        assert blocks == []
        assert audit["status"] == "skipped"
        assert audit["reason"] == "read_refused"

        # inspect_user_attachment returns upload_unavailable / unreadable cleanly.
        inspect_res = inspect_user_attachment._tool_func(attachment_id="att_c63_txt")
        assert inspect_res["status"] == "error"
        inspect_payload = json.loads(inspect_res["content"][0]["text"])
        assert inspect_payload["result"] == RESULT_UPLOAD_UNAVAILABLE
        assert inspect_payload["reason"] == UPLOAD_UNREADABLE

        # load_local_media_for_model_context returns upload_unavailable / unreadable cleanly.
        media_res = load_local_media_for_model_context._tool_func(attachment_id="att_c63_1")
        assert media_res["status"] == "error"
        media_payload = json.loads(media_res["content"][0]["text"])
        assert media_payload["result"] == RESULT_UPLOAD_UNAVAILABLE
        assert media_payload["reason"] == UPLOAD_UNREADABLE

    # 3. _run_blob_coro_sync timeout wraps concurrent.futures.TimeoutError in BlobError.
    async def _hang() -> bytes:
        await asyncio.sleep(5.0)
        return b""

    with pytest.raises(BlobError, match="Timed out reading attachment"):
        _run_blob_coro_sync(_hang(), timeout=0.05)


@pytest.mark.asyncio
async def test_f27_multibyte_utf8_request_and_answer_offload_within_max_frame_bytes(tmp_path: Path) -> None:
    """F27 / DI-7: 4-byte UTF-8 task.request + replied_message + attachments offloads to work.root_request with bounded inline preview and stays under MAX_FRAME_BYTES."""
    from custom_messages.wire.kinds import MAX_FRAME_BYTES
    from custom_transport.protocol1.work_blobs import (
        OFFLOADED_PREVIEW_MAX_UTF8_BYTES,
        needs_answer_text_blob,
        needs_root_request_blob,
    )

    h = _make_harness(tmp_path)
    emoji_instructions = "😀" * INLINE_TEXT_MAX_CHARS  # 32,768 chars, 131,072 UTF-8 bytes!
    emoji_replied = RepliedMessage(
        author="requester",
        text="🎉" * 16_000,
        quoted_text="🔥" * 16_000,
    )
    assert needs_root_request_blob(emoji_instructions, emoji_replied) is True

    req_result = await _send_alice_request(
        h,
        "task_f27_utf8",
        emoji_instructions,
        request_id="req_f27_utf8",
        correlation_id="corr_f27_utf8",
        conversation_id="conv_f27",
        replied_message=emoji_replied,
    )
    assert req_result.published is True
    published = h["gw_outbox_js"].published[-1]
    assert len(published.payload) <= MAX_FRAME_BYTES
    wire_frame = json.loads(published.payload.decode("utf-8"))
    assert "root_request" in wire_frame["body"]["work"]
    assert "replied_message" not in wire_frame["body"]
    assert len(wire_frame["body"]["instructions"].encode("utf-8")) <= OFFLOADED_PREVIEW_MAX_UTF8_BYTES + 128

    # Agent decodes the offloaded request back to exact full instructions and full replied_message.
    delivery = _verify_to_agent(h, published, scope=f"lead:{TEAM}")
    assert await h["agent_bridge"].handle_inbox_delivery(delivery) is ReplayStatus.NEW
    admitted = h["admitted_requests"][-1].envelope
    assert isinstance(admitted.msg_content, Task)
    assert admitted.msg_content.problem_statement == emoji_instructions
    assert admitted.msg_content.replied_message is not None
    assert admitted.msg_content.replied_message.text == emoji_replied.text
    assert admitted.msg_content.replied_message.quoted_text == emoji_replied.quoted_text

    # Multi-byte UTF-8 task.answer also offloads to text_file when serialized JSON exceeds budget.
    assert needs_answer_text_blob(emoji_instructions, replied_message=emoji_replied) is True
    ans_result = await h["gw_bridge"].send_task_answer(
        GatewayTaskAnswerDispatch(
            question_id="q_f27",
            task_id="task_f27_utf8",
            root_task_id="task_f27_utf8",
            correlation_id="corr_f27_ans",
            request_id="req_f27_ans",
            person_ref=ALICE_REF,
            asking_agent_role="lead",
            asking_agent_id=LEAD_ID,
            text=emoji_instructions,
            replied_message=emoji_replied,
        ),
        current_lead_id=LEAD_ID,
        is_agent_live=lambda _aid: True,
    )
    assert ans_result.published is True
    ans_pub = h["gw_outbox_js"].published[-1]
    assert len(ans_pub.payload) <= MAX_FRAME_BYTES
    ans_wire = json.loads(ans_pub.payload.decode("utf-8"))
    assert "text_file" in ans_wire["body"]
    assert "text" not in ans_wire["body"]


@pytest.mark.asyncio
async def test_template_variant_blob_round_trip_owner_headers_departure_and_refusals(
    tmp_path: Path,
) -> None:
    """template_variant JSON uploads to UA1_BLOBS with canonical JSON, SHA-256 verification, and departure deletion."""
    from custom_transport.protocol1.blobs import BlobCorrupted, BlobOwner, BlobTooLarge
    from custom_transport.protocol1.work_blobs import (
        APPLICATION_JSON_MEDIA_TYPE,
        MAX_TEMPLATE_VARIANT_BLOB_BYTES,
        decode_template_variant_blob,
        encode_template_variant_blob,
    )

    h = _make_harness(tmp_path)
    template_payload = {
        "service_name": "Example Analytics",
        "fields": [{"name": "api_key", "kind": "api_key", "visibility": "secret"}],
        "version": 2,
    }
    owner = BlobOwner(request_id="req_tpl_1", person_ref=ALICE_REF)
    blob_ref = await encode_template_variant_blob(
        h["blob_store"],
        template_payload,
        owner=owner,
    )

    assert set(blob_ref) == {"sha256", "size", "media_type", "name"}
    assert blob_ref["media_type"] == APPLICATION_JSON_MEDIA_TYPE
    assert blob_ref["name"] == "template_variant.json"

    canonical_bytes = json.dumps(
        template_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    assert blob_ref["sha256"] == sha256_unpadded(canonical_bytes)
    assert blob_ref["size"] == len(canonical_bytes)

    # Owner headers and index rows are recorded for retention and person departure.
    meta = await stat_blob(h["blob_js"], TEAM, blob_ref["sha256"])
    assert meta is not None and not meta.deleted
    assert meta.headers[HEADER_REQUEST] == ["req_tpl_1"]
    assert meta.headers[HEADER_PERSON] == [ALICE_REF]
    owners = h["blob_repo"].list_owners(TEAM, blob_ref["sha256"])
    assert len(owners) == 1
    assert (owners[0].owner_kind, owners[0].owner_id, owners[0].person_ref) == ("request", "req_tpl_1", ALICE_REF)

    # Verified decode restores exact dict.
    decoded = await decode_template_variant_blob(h["blob_store"], blob_ref)
    assert decoded == template_payload

    # Tampered bytes are refused with BlobCorrupted.
    tampered_store = _TamperedBlobStore(h["blob_store"])
    with pytest.raises(BlobCorrupted):
        await decode_template_variant_blob(tampered_store, blob_ref)  # type: ignore[arg-type]

    # Wrong media_type is refused with BlobCorrupted.
    with pytest.raises(BlobCorrupted):
        await decode_template_variant_blob(h["blob_store"], {**blob_ref, "media_type": "text/plain"})

    # Non-JSON and non-object JSON blobs are refused with BlobCorrupted.
    bad_json_ref = await h["blob_store"].put(
        b"{not json", media_type=APPLICATION_JSON_MEDIA_TYPE, owner=owner, name="bad.json"
    )
    with pytest.raises(BlobCorrupted):
        await decode_template_variant_blob(h["blob_store"], bad_json_ref)

    list_json_ref = await h["blob_store"].put(
        b"[1,2,3]", media_type=APPLICATION_JSON_MEDIA_TYPE, owner=owner, name="list.json"
    )
    with pytest.raises(BlobCorrupted):
        await decode_template_variant_blob(h["blob_store"], list_json_ref)

    # Oversized payload is refused with BlobTooLarge.
    oversized = {"padding": "x" * (MAX_TEMPLATE_VARIANT_BLOB_BYTES + 1)}
    with pytest.raises(BlobTooLarge):
        await encode_template_variant_blob(h["blob_store"], oversized, owner=owner)

    # Missing blob store or non-mapping input fails closed.
    with pytest.raises(RuntimeError):
        await encode_template_variant_blob(None, template_payload, owner=owner)
    with pytest.raises(ValueError):
        await encode_template_variant_blob(h["blob_store"], ["not", "a", "dict"], owner=owner)  # type: ignore[arg-type]

    # Person departure deletes the template_variant blob immediately.
    dep_result = await _depart_alice(h)
    assert dep_result.outcome == "ok"
    assert dep_result.blobs_deleted == 3  # template_variant + bad_json + list_json
    meta_after = await stat_blob(h["blob_js"], TEAM, blob_ref["sha256"])
    assert meta_after is not None and meta_after.deleted
    assert h["blob_repo"].list_owners(TEAM, blob_ref["sha256"]) == ()


@pytest.mark.asyncio
async def test_template_variant_blob_rejects_secrets_nan_and_deep_nesting(tmp_path: Path) -> None:
    """F11 / SEC-4: template_variant codec rejects secret field values, NaN/Infinity, and deeply nested JSON."""

    from custom_transport.protocol1.blobs import BlobCorrupted, BlobOwner
    from custom_transport.protocol1.work_blobs import (
        APPLICATION_JSON_MEDIA_TYPE,
        MAX_TEMPLATE_VARIANT_JSON_DEPTH,
        decode_template_variant_blob,
        encode_template_variant_blob,
    )

    h = _make_harness(tmp_path)
    owner = BlobOwner(request_id="req_tpl_sec", person_ref=ALICE_REF)

    # 1. Secret or unclassified field values are rejected on encode (ValueError) and decode (BlobCorrupted).
    secret_templates = [
        {"fields": [{"name": "api_key", "kind": "api_key", "visibility": "secret", "value": "sk-leaked-1"}]},
        {"fields": [{"name": "api_key", "kind": "api_key", "visibility": "metadata_visible", "value": "sk-leaked-2"}]},
        {"fields": [{"name": "unclassified", "kind": "custom", "value": "sk-leaked-3"}]},
        {"fields": {"token": {"kind": "token", "visibility": "secret", "value": "sk-leaked-4"}}},
        {"nested": {"fields": [{"name": "pwd", "kind": "password", "visibility": "secret", "value": "hunter2"}]}},
        {"extra": [[{"fields": [{"name": "k", "kind": "api_key", "visibility": "secret", "value": "sk-nested-list"}]}]]},
    ]
    for idx, bad_tpl in enumerate(secret_templates):
        with pytest.raises(ValueError, match="must not include a value"):
            await encode_template_variant_blob(h["blob_store"], bad_tpl, owner=owner)
        raw = json.dumps(bad_tpl).encode("utf-8")
        ref = await h["blob_store"].put(
            raw, media_type=APPLICATION_JSON_MEDIA_TYPE, owner=owner, name=f"secret_{idx}.json"
        )
        with pytest.raises(BlobCorrupted, match="must not include a value"):
            await decode_template_variant_blob(h["blob_store"], ref)

    # Explicitly metadata_visible non-secret values (including public_key) still round-trip cleanly.
    visible_tpl = {
        "fields": [
            {"name": "username", "kind": "username", "visibility": "metadata_visible", "value": "alice"},
            {"name": "ssh_public_key", "kind": "public_key", "visibility": "metadata_visible", "value": "ssh-ed25519 AAAA"},
            {"name": "api_key", "kind": "api_key", "visibility": "secret"},
        ]
    }
    ok_ref = await encode_template_variant_blob(h["blob_store"], visible_tpl, owner=owner)
    assert await decode_template_variant_blob(h["blob_store"], ok_ref) == visible_tpl

    # 2. NaN / Infinity / -Infinity rejected on both encode (ValueError) and decode (BlobCorrupted).
    with pytest.raises(ValueError):
        await encode_template_variant_blob(h["blob_store"], {"x": float("nan")}, owner=owner)
    for raw_const in (b'{"x": NaN}', b'{"x": Infinity}', b'{"x": -Infinity}'):
        const_ref = await h["blob_store"].put(
            raw_const, media_type=APPLICATION_JSON_MEDIA_TYPE, owner=owner, name="nan.json"
        )
        with pytest.raises(BlobCorrupted, match="Non-standard JSON constant"):
            await decode_template_variant_blob(h["blob_store"], const_ref)

    # 3. Deeply nested JSON (> MAX_TEMPLATE_VARIANT_JSON_DEPTH, including 40,000-deep) rejected without RecursionError.
    deep_raw = (b'{"a":' * 40_000) + b"1" + (b"}" * 40_000)
    deep_ref = await h["blob_store"].put(
        deep_raw, media_type=APPLICATION_JSON_MEDIA_TYPE, owner=owner, name="deep.json"
    )
    with pytest.raises(BlobCorrupted, match="nesting depth"):
        await decode_template_variant_blob(h["blob_store"], deep_ref)

    too_deep: dict[str, Any] = {}
    cur = too_deep
    for _ in range(MAX_TEMPLATE_VARIANT_JSON_DEPTH + 1):
        nxt: dict[str, Any] = {}
        cur["k"] = nxt
        cur = nxt
    with pytest.raises(ValueError, match="nesting depth"):
        await encode_template_variant_blob(h["blob_store"], too_deep, owner=owner)


@pytest.mark.asyncio
async def test_a4_knowledge_view_root_request_blob_answer_takeover_and_corruption_refusal(
    tmp_path: Path,
) -> None:
    """A4: knowledge_view survives inline, work.root_request blob, task.answer, and lead takeover, and rejects tampered blobs."""
    from access_control.ownership import answer_context_id, request_context_id
    from custom_messages.contracts.knowledge_view_v1 import (
        KnowledgeView,
        KnowledgeViewBlock,
        KnowledgeViewSelection,
    )
    from custom_messages.wire.kinds import MAX_FRAME_BYTES
    from custom_transport.protocol1.blobs import BlobCorrupted, BlobOwner
    from custom_transport.protocol1.work_blobs import (
        APPLICATION_JSON_MEDIA_TYPE,
        decode_root_request_blob,
        needs_answer_text_blob,
        needs_root_request_blob,
        store_root_request_blob,
    )

    h = _make_harness(tmp_path)
    view = KnowledgeView(
        page="team/release-process",
        revision=7,
        title="Release Process",
        section_heading="Canary rollout",
        section_slug="canary-rollout",
        section_pinned=True,
        blocks_in_view=[
            KnowledgeViewBlock(id="b-1", label="Start at 5% traffic."),
            KnowledgeViewBlock(id="b-2", label="Roll back if error rate exceeds 1%."),
        ],
        selection=KnowledgeViewSelection(
            text="error rate exceeds 1%",
            block_id="b-2",
            char_count=21,
            shortened=False,
        ),
    )

    # 1. Inline task.request preserves knowledge_view and matches gateway request_context_id.
    inline_task = Task(
        task_id="task_kv_inline_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Explain this canary threshold.",
        knowledge_view=view,
    )
    inline_ctx = request_context_id(inline_task, conversation_id="conv_kv_1")
    req_inline = await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id=inline_task.task_id,
            correlation_id="corr_kv_inline_1",
            manager_id=LEAD_ID,
            instructions=str(inline_task.problem_statement),
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode="interactive",
            origin="person_request",
            person_ref=ALICE_REF,
            request_id=inline_ctx,
            conversation_id="conv_kv_1",
            knowledge_view=view,
        )
    )
    assert req_inline.published is True
    inline_pub = h["gw_outbox_js"].published[-1]
    inline_wire = json.loads(inline_pub.payload.decode("utf-8"))
    assert "knowledge_view" in inline_wire["body"]
    assert "root_request" not in inline_wire["body"]["work"]
    inline_delivery = _verify_published(
        inline_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(inline_delivery) is ReplayStatus.NEW
    admitted_inline = h["admitted_requests"][-1].envelope.msg_content
    assert isinstance(admitted_inline, Task)
    assert admitted_inline.knowledge_view == view
    assert request_context_id(admitted_inline, conversation_id="conv_kv_1") == inline_ctx

    # 2. Offloaded work.root_request blob triggered by multi-byte UTF-8 + knowledge_view restores exact view & digest.
    heavy_view = KnowledgeView(
        page="team/release-process",
        revision=7,
        title="Release Process",
        section_heading="Canary rollout",
        section_slug="canary-rollout",
        blocks_in_view=[KnowledgeViewBlock(id=f"b-{i}", label="😀" * 20) for i in range(20)],
        selection=KnowledgeViewSelection(text="😀" * 4_000, block_id="b-1", char_count=4_000, shortened=False),
    )
    near_budget_instructions = "😀" * 29_000 + "a" * 3_000  # 32,000 chars <= 32,768; ~119KB + ~16KB view
    heavy_replied = RepliedMessage(author="requester", text="🎉" * 12_000)
    assert needs_root_request_blob(near_budget_instructions, heavy_replied, knowledge_view=None) is False
    assert needs_root_request_blob(near_budget_instructions, heavy_replied, knowledge_view=heavy_view) is True

    offload_task = Task(
        task_id="task_kv_blob_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement=near_budget_instructions,
        replied_message=heavy_replied,
        knowledge_view=heavy_view,
    )
    offload_ctx = request_context_id(offload_task, conversation_id="conv_kv_2")
    req_blob = await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id=offload_task.task_id,
            correlation_id="corr_kv_blob_1",
            manager_id=LEAD_ID,
            instructions=near_budget_instructions,
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode="interactive",
            origin="person_request",
            person_ref=ALICE_REF,
            request_id=offload_ctx,
            conversation_id="conv_kv_2",
            replied_message=heavy_replied,
            knowledge_view=heavy_view,
        )
    )
    assert req_blob.published is True
    blob_pub = h["gw_outbox_js"].published[-1]
    assert len(blob_pub.payload) <= MAX_FRAME_BYTES
    blob_wire = json.loads(blob_pub.payload.decode("utf-8"))
    assert "root_request" in blob_wire["body"]["work"]
    assert "knowledge_view" not in blob_wire["body"]
    assert "replied_message" not in blob_wire["body"]

    blob_delivery = _verify_published(
        blob_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(blob_delivery) is ReplayStatus.NEW
    admitted_blob = h["admitted_requests"][-1].envelope.msg_content
    assert isinstance(admitted_blob, Task)
    assert admitted_blob.problem_statement == near_budget_instructions
    assert admitted_blob.knowledge_view == heavy_view
    assert request_context_id(admitted_blob, conversation_id="conv_kv_2") == offload_ctx

    # 3. Lead restart / takeover re-delivery of the same offloaded frame restores identical knowledge_view and digest.
    takeover_admitted: list[DecodedProtocol1TaskRequest] = []

    async def _on_takeover_req(decoded: DecodedProtocol1TaskRequest, _admission: ReplayAdmission) -> ReplayStatus:
        takeover_admitted.append(decoded)
        return ReplayStatus.NEW

    takeover_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id="lead_takeover",
        agent_role="lead",
        outbox_repository=Protocol1DurableOutboxRepository(h["storage"]),
        replay_ledger=Protocol1ReplayLedger(h["storage"], receiver_scope=f"lead_takeover:{TEAM}"),
        js=h["agent_outbox_js"],
        owner_scope=f"agent:{TEAM}:lead_takeover",
        identity_provider=lambda: h["lead_id"],
        on_task_request=_on_takeover_req,
        person_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else None,
        blob_store=h["blob_store"],
        clock=h["clock"],
    )
    assert (
        await takeover_bridge.handle_inbox_delivery(blob_delivery, taken_over_from_agent_id=LEAD_ID)
        is ReplayStatus.NEW
    )
    recovered_task = takeover_admitted[-1].envelope.msg_content
    assert isinstance(recovered_task, Task)
    assert recovered_task.knowledge_view == heavy_view
    assert request_context_id(recovered_task, conversation_id="conv_kv_2") == offload_ctx

    # 4. Pre-1.4 root_request.json without knowledge_view key decodes cleanly; storing with knowledge_view=None omits key.
    owner = BlobOwner(request_id="req_kv_legacy", person_ref=ALICE_REF)
    no_kv_ref = await store_root_request_blob(
        h["blob_store"],
        owner=owner,
        instructions="Legacy request without knowledge_view",
        replied_message=None,
    )
    raw_no_kv = json.loads((await h["blob_store"].get(no_kv_ref, max_bytes=1024 * 1024)).decode("utf-8"))
    assert "knowledge_view" not in raw_no_kv
    decoded_no_kv = await decode_root_request_blob(h["blob_store"], no_kv_ref)
    assert decoded_no_kv.instructions == "Legacy request without knowledge_view"
    assert decoded_no_kv.knowledge_view is None

    # 5. Tampered / malformed knowledge_view inside root_request.json raises BlobCorrupted and refuses inbox delivery.
    for bad_kv in (
        "not-an-object",
        {"page": "team/ops", "revision": 1, "selection": {"text": "too long", "char_count": 2, "shortened": False}},
        {"page": "team/ops", "revision": 1, "title": "bad\x00title"},
    ):
        bad_bytes = json.dumps(
            {"instructions": "Hello", "replied_message": None, "knowledge_view": bad_kv},
            separators=(",", ":"),
        ).encode("utf-8")
        bad_ref = await h["blob_store"].put(
            bad_bytes,
            media_type=APPLICATION_JSON_MEDIA_TYPE,
            owner=owner,
            name="root_request.json",
        )
        with pytest.raises(BlobCorrupted, match="knowledge_view"):
            await decode_root_request_blob(h["blob_store"], bad_ref)

    bad_ref_delivery = await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_kv_bad_blob",
            correlation_id="corr_kv_bad_blob",
            manager_id=LEAD_ID,
            instructions="Preview",
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode="interactive",
            origin="person_request",
            person_ref=ALICE_REF,
            request_id="req_kv_bad_blob",
            conversation_id="conv_kv_bad",
            root_request_blob=bad_ref,
        )
    )
    assert bad_ref_delivery.published is True
    bad_delivery = _verify_published(
        h["gw_outbox_js"].published[-1],
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    with pytest.raises(DeliveryRefused):
        await h["agent_bridge"].handle_inbox_delivery(bad_delivery)

    # 6. task.answer carries knowledge_view (inline and offloaded text_file) and matches answer_context_id.
    assert needs_answer_text_blob(near_budget_instructions, replied_message=heavy_replied, knowledge_view=None) is False
    assert (
        needs_answer_text_blob(near_budget_instructions, replied_message=heavy_replied, knowledge_view=heavy_view)
        is True
    )
    ans_result = await h["gw_bridge"].send_task_answer(
        GatewayTaskAnswerDispatch(
            question_id="q_kv_ans_1",
            task_id="task_kv_inline_1",
            root_task_id="task_kv_inline_1",
            correlation_id="corr_kv_ans_1",
            request_id="req_kv_ans_1",
            person_ref=ALICE_REF,
            asking_agent_role="lead",
            asking_agent_id=LEAD_ID,
            text=near_budget_instructions,
            replied_message=heavy_replied,
            knowledge_view=heavy_view,
        ),
        current_lead_id=LEAD_ID,
        is_agent_live=lambda _aid: True,
    )
    assert ans_result.published is True
    ans_pub = h["gw_outbox_js"].published[-1]
    assert len(ans_pub.payload) <= MAX_FRAME_BYTES
    ans_wire = json.loads(ans_pub.payload.decode("utf-8"))
    assert "text_file" in ans_wire["body"]
    assert "text" not in ans_wire["body"]
    assert "knowledge_view" in ans_wire["body"]

    ans_delivery = _verify_published(
        ans_pub,
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(ans_delivery) is ReplayStatus.NEW
    admitted_answer = h["admitted_answers"][-1].envelope.msg_content
    assert isinstance(admitted_answer, TaskQuery)
    assert admitted_answer.message == near_budget_instructions
    assert admitted_answer.knowledge_view == heavy_view
    expected_query = TaskQuery(
        task_query_id="q_kv_ans_1",
        query_type=MessageMetaType.RESPONSE,
        message=near_budget_instructions,
        replied_message=heavy_replied,
        knowledge_view=heavy_view,
        parent_task_id="task_kv_inline_1",
    )
    assert answer_context_id(admitted_answer) == answer_context_id(expected_query)


@pytest.mark.asyncio
async def test_protocol1_referenced_conversations_round_trip_inline_blob_answer_and_steer(tmp_path: Path) -> None:
    """Protocol 1.7: referenced_conversations round-trips across task.request (inline/blob), task.answer, and task.steer."""
    from custom_agents.protocol1_control_work import build_task_steer_body, decode_task_steer
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
    from custom_transport.protocol1.blobs import BlobCorrupted, BlobOwner
    from custom_transport.protocol1.work_blobs import (
        APPLICATION_JSON_MEDIA_TYPE,
        decode_root_request_blob,
        store_root_request_blob,
    )

    h = _make_harness(tmp_path)
    refs = [
        ConversationReferenceV1(conversation_id="conv_ref_alpha"),
        ConversationReferenceV1(conversation_id="conv_ref_beta"),
    ]

    # 1. Inline task.request with referenced_conversations.
    inline_res = await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_rc_inline",
            correlation_id="corr_rc_inline",
            manager_id=LEAD_ID,
            instructions="Compare the earlier rollout threads.",
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode="interactive",
            origin="person_request",
            person_ref=ALICE_REF,
            request_id="req_rc_inline",
            conversation_id="conv_rc_cur",
            referenced_conversations=refs,
        )
    )
    assert inline_res.published is True
    inline_delivery = _verify_published(
        h["gw_outbox_js"].published[-1],
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(inline_delivery) is ReplayStatus.NEW
    admitted_inline = h["admitted_requests"][-1].envelope.msg_content
    assert isinstance(admitted_inline, Task)
    assert admitted_inline.referenced_conversations == refs

    # 2. Oversized task.request offloads referenced_conversations into root_request.json and restores on decode.
    long_instructions = "L" * 40_000
    blob_res = await h["gw_bridge"].send_task_request(
        GatewayTaskRequestDispatch(
            task_id="task_rc_blob",
            correlation_id="corr_rc_blob",
            manager_id=LEAD_ID,
            instructions=long_instructions,
            delivery_ref=h["alice_delivery_ref"],
            delivery_mode="interactive",
            origin="person_request",
            person_ref=ALICE_REF,
            request_id="req_rc_blob",
            conversation_id="conv_rc_cur",
            referenced_conversations=refs,
        )
    )
    assert blob_res.published is True
    blob_wire = json.loads(h["gw_outbox_js"].published[-1].payload.decode("utf-8"))
    assert "referenced_conversations" not in blob_wire["body"]
    assert "root_request" in blob_wire["body"]["work"]
    blob_delivery = _verify_published(
        h["gw_outbox_js"].published[-1],
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(blob_delivery) is ReplayStatus.NEW
    admitted_blob = h["admitted_requests"][-1].envelope.msg_content
    assert isinstance(admitted_blob, Task)
    assert admitted_blob.problem_statement == long_instructions
    assert admitted_blob.referenced_conversations == refs

    # 3. Tampered referenced_conversations inside root_request.json raises BlobCorrupted.
    owner = BlobOwner(request_id="req_rc_bad", person_ref=ALICE_REF)
    for bad_refs in ("not-a-list", [{"conversation_id": "dup"}, {"conversation_id": "dup"}]):
        bad_bytes = json.dumps(
            {"instructions": "Hello", "replied_message": None, "referenced_conversations": bad_refs},
            separators=(",", ":"),
        ).encode("utf-8")
        bad_ref = await h["blob_store"].put(
            bad_bytes,
            media_type=APPLICATION_JSON_MEDIA_TYPE,
            owner=owner,
            name="root_request.json",
        )
        with pytest.raises(BlobCorrupted, match="referenced_conversations"):
            await decode_root_request_blob(h["blob_store"], bad_ref)

    # Empty referenced_conversations omits the key from root_request.json.
    empty_ref = await store_root_request_blob(
        h["blob_store"],
        owner=owner,
        instructions="Plain request",
    )
    raw_empty = json.loads((await h["blob_store"].get(empty_ref, max_bytes=1024 * 1024)).decode("utf-8"))
    assert "referenced_conversations" not in raw_empty

    # 4. task.answer carries referenced_conversations.
    ans_res = await h["gw_bridge"].send_task_answer(
        GatewayTaskAnswerDispatch(
            question_id="q_rc_1",
            task_id="task_rc_inline",
            root_task_id="task_rc_inline",
            correlation_id="corr_rc_ans",
            request_id="req_rc_ans",
            person_ref=ALICE_REF,
            asking_agent_role="lead",
            asking_agent_id=LEAD_ID,
            text="Use the beta thread approach.",
            referenced_conversations=refs,
        ),
        current_lead_id=LEAD_ID,
        is_agent_live=lambda _aid: True,
    )
    assert ans_res.published is True
    ans_delivery = _verify_published(
        h["gw_outbox_js"].published[-1],
        trust=h["trust_store"],
        receiver=Receiver(h["installation"], TEAM, "agent", LEAD_ID, h["lead_id"].runtime),
        scope=f"lead:{TEAM}",
        now=h["clock"](),
    )
    assert await h["agent_bridge"].handle_inbox_delivery(ans_delivery) is ReplayStatus.NEW
    admitted_answer = h["admitted_answers"][-1].envelope.msg_content
    assert isinstance(admitted_answer, TaskQuery)
    assert admitted_answer.referenced_conversations == refs

    # 5. task.steer allows referenced_conversations only for person_as_is/person_after_timeout, rejects lead source.
    body_ok = build_task_steer_body(
        task_id="task_rc_inline",
        steer_id="steer_rc_1",
        action_type="guidance",
        guidance_source="person_as_is",
        guidance_text="Also look at these threads.",
        referenced_conversations=refs,
    )
    assert body_ok["action"]["referenced_conversations"] == [
        {"conversation_id": "conv_ref_alpha"},
        {"conversation_id": "conv_ref_beta"},
    ]
    with pytest.raises(ValueError, match="referenced_conversations"):
        build_task_steer_body(
            task_id="task_rc_inline",
            steer_id="steer_rc_bad",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Lead guidance",
            referenced_conversations=refs,
        )

    # Decode check: team_services + person_as_is preserves referenced_conversations.
    from custom_messages.wire.frame import body_model
    from custom_messages.wire.models import TaskSteerBody

    steer_model, _ = body_model("task.steer")
    typed_steer = steer_model.validate_python(body_ok)
    assert isinstance(typed_steer, TaskSteerBody)
    fake_ts_frame = SimpleNamespace(
        require_body=lambda cls: typed_steer,
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        frame=SimpleNamespace(
            issuer=SimpleNamespace(agent=None, runtime="team-services-1"),
            expires_at="2026-10-23T04:30:00.000Z",
            issued_at="2026-10-22T04:30:00.000Z",
        ),
    )
    decoded_steer = decode_task_steer(fake_ts_frame)  # type: ignore[arg-type]
    assert decoded_steer.referenced_conversations == tuple(refs)

    # Non-team_services sender drops referenced_conversations safely.
    fake_lead_frame = SimpleNamespace(
        require_body=lambda cls: typed_steer,
        certificate=SimpleNamespace(roles=("lead_host",)),
        session=SimpleNamespace(agent_role="lead"),
        frame=SimpleNamespace(
            issuer=SimpleNamespace(agent=LEAD_ID, runtime="lead-host-1"),
            expires_at="2026-10-23T04:30:00.000Z",
            issued_at="2026-10-22T04:30:00.000Z",
        ),
    )
    decoded_dropped = decode_task_steer(fake_lead_frame)  # type: ignore[arg-type]
    assert decoded_dropped.referenced_conversations == ()
