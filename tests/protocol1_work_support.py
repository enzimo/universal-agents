"""Shared in-process protocol 1 work harnesses for fast gateway and agent tests.

Replaces the removed 0.9 ``publish_durable`` / ``team_comms.send_message`` fallback
paths in unit and integration tests with real ``GatewayProtocol1WorkBridge`` and
``AgentProtocol1WorkBridge`` instances backed by signed test identities, SQLite
outbox/replay storage, an in-memory ``BlobStore``, and a capturing JetStream stub.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

from assistant_gateway.attachments import (
    gateway_staged_attachment_reader,
    read_outgoing_attachment_bytes,
)
from assistant_gateway.protocol1_work import (
    GatewayProtocol1WorkBridge,
    create_gateway_protocol1_work_bridge,
)
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from custom_messages.wire.kinds import PROTOCOL
from custom_transport.protocol1.blobs import (
    BUCKET_NAME,
    BlobCorrupted,
    BlobNotFound,
    BlobOwner,
    sha256_unpadded,
)
from custom_transport.protocol1.delivery_refs import (
    DeliveryRefs,
    ensure_delivery_ref_key,
)
from custom_transport.protocol1.identity import HostIdentity
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from tests.broker_access_support import (
    _protocol1_test_authority,
    bind_gateway_test_signer,
    broker_gateway_identity,
    broker_people_store,
)


@dataclass(frozen=True)
class CapturedProtocol1Frame:
    """One signed protocol 1 frame captured at the JetStream publish boundary."""

    subject: str
    headers: dict[str, str]
    raw: bytes
    frame: dict[str, Any]

    @property
    def kind(self) -> str:
        return str(self.frame.get("kind") or "")

    @property
    def body(self) -> dict[str, Any]:
        body = self.frame.get("body")
        return body if isinstance(body, dict) else {}

    @property
    def authority(self) -> Optional[dict[str, Any]]:
        auth = self.frame.get("authority")
        return auth if isinstance(auth, dict) else None

    @property
    def message_id(self) -> str:
        return str(self.frame.get("message_id") or "")

    @property
    def idempotency_key(self) -> Optional[str]:
        return self.headers.get("Nats-Msg-Id")

    @property
    def is_team_copy(self) -> bool:
        return self.subject.endswith(".work.team") and self.kind != "delivery.receipt"


class FakeProtocol1JetStream:
    """Minimal JetStream stub capturing signed protocol 1 frames published by an outbox."""

    def __init__(
        self,
        *,
        on_publish: Optional[Callable[[CapturedProtocol1Frame], Any]] = None,
        fail_publish: Optional[Exception | Callable[[CapturedProtocol1Frame], Optional[Exception]]] = None,
    ) -> None:
        self.published: list[CapturedProtocol1Frame] = []
        self.on_publish = on_publish
        self.fail_publish = fail_publish
        self._seq = 0

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        headers: Optional[Mapping[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        del timeout
        raw = bytes(payload)
        parsed = json.loads(raw.decode("utf-8"))
        hdrs = {str(k): str(v) for k, v in (headers or {}).items()}
        captured = CapturedProtocol1Frame(subject=subject, headers=hdrs, raw=raw, frame=parsed)
        if self.fail_publish is not None:
            err = self.fail_publish(captured) if callable(self.fail_publish) else self.fail_publish
            if err is not None:
                raise err
        self._seq += 1
        self.published.append(captured)
        if self.on_publish is not None and not captured.is_team_copy:
            result = self.on_publish(captured)
            if inspect.isawaitable(result):
                await result
        return SimpleNamespace(stream="FAKE_UA1_WORK", seq=self._seq)

    def frames(
        self,
        kind: Optional[str] = None,
        *,
        include_copies: bool = False,
    ) -> list[CapturedProtocol1Frame]:
        out = [
            item
            for item in self.published
            if (include_copies or not item.is_team_copy)
            and (kind is None or item.kind == kind)
        ]
        return out

    def task_requests(self) -> list[CapturedProtocol1Frame]:
        return self.frames("task.request")

    def task_answers(self) -> list[CapturedProtocol1Frame]:
        return self.frames("task.answer")

    def delivery_receipts(self) -> list[CapturedProtocol1Frame]:
        return self.frames("delivery.receipt")

    def task_results(self) -> list[CapturedProtocol1Frame]:
        return self.frames("task.result")

    def task_questions(self) -> list[CapturedProtocol1Frame]:
        return self.frames("task.question")

    def person_notifies(self) -> list[CapturedProtocol1Frame]:
        return self.frames("person.notify")

    def credential_form_requests(self) -> list[CapturedProtocol1Frame]:
        return self.frames("credential.form.request")

    def credential_form_results(self) -> list[CapturedProtocol1Frame]:
        return self.frames("credential.form.result")

    def tool_setup_requests(self) -> list[CapturedProtocol1Frame]:
        return self.frames("tool.setup.request")

    def tool_setup_results(self) -> list[CapturedProtocol1Frame]:
        return self.frames("tool.setup.result")


class InMemoryProtocol1BlobStore:
    """In-memory ``BlobStore`` matching protocol 1 ``UA1_BLOBS`` digest checks."""

    def __init__(self, team_id: str) -> None:
        self.team_id = team_id
        self.stored: dict[str, bytes] = {}
        self.owners: dict[str, list[BlobOwner]] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        payload = bytes(data)
        digest = sha256_unpadded(payload)
        self.stored[digest] = payload
        self.owners.setdefault(digest, []).append(owner)
        ref: dict[str, Any] = {
            "bucket": BUCKET_NAME,
            "key": f"{self.team_id}~{digest}",
            "sha256": digest,
            "size": len(payload),
            "media_type": media_type,
        }
        if name is not None:
            ref["name"] = name
        return ref

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        digest = str(ref.get("sha256") or "")
        if digest not in self.stored:
            raise BlobNotFound(f"Blob {digest!r} not found in InMemoryProtocol1BlobStore")
        payload = self.stored[digest]
        if max_bytes is not None and len(payload) > max_bytes:
            raise ValueError(f"Blob exceeds max_bytes={max_bytes}")
        actual = sha256_unpadded(payload)
        if actual != digest:
            raise BlobCorrupted(f"Blob digest mismatch: expected {digest}, got {actual}")
        return payload


def test_agent_identity(
    team_id: str,
    agent_id: str,
    *,
    is_lead: bool = True,
) -> HostIdentity:
    """Return a signed protocol 1 test ``HostIdentity`` with a live session for ``agent_id``."""

    from datetime import timedelta

    from custom_messages.wire.encoding import format_timestamp
    from custom_messages.wire.trust import sign_state

    auth = _protocol1_test_authority()
    role = "lead_host" if is_lead else "worker_host"
    cache_key = ("agent_host", role, team_id)
    extra = auth["extra_hosts"]
    base = extra.get(cache_key)
    if base is None:
        runtime = f"{role.replace('_', '-')}-extra-{len(extra) + 1}"
        base = auth["make_host"](
            runtime,
            [role],
            teams=[team_id],
            agent_types=["team_lead"] if is_lead else ["worker"],
            session_limit=16,
        )
        extra[cache_key] = base
    session_id = f"sess-{agent_id}"
    store = auth["store"]
    if store.agent_session(base.installation, team_id, session_id) is None:
        now = datetime.now(timezone.utc)
        services = auth["scheduler"]
        if team_id not in services.certificate.teams:
            services_key = ("team_services", team_id)
            services = extra.get(services_key)
            if services is None:
                services = auth["make_host"](
                    f"team-services-extra-{len(extra) + 1}",
                    ["team_services", "scheduler"],
                    teams=[team_id],
                )
                extra[services_key] = services
        session_doc = {
            "protocol": PROTOCOL,
            "record": "agent_session",
            "key": f"session.{base.installation}.{team_id}.{session_id}",
            "sequence": 1,
            "issued_at": format_timestamp(now - timedelta(minutes=1)),
            "writer": {
                "type": "host",
                "installation": base.installation,
                "runtime": services.runtime,
                "membership_epoch": services.certificate.membership_epoch,
                "key_id": services.keys.key_id,
            },
            "body": {
                "session": session_id,
                "installation": base.installation,
                "team": team_id,
                "agent": agent_id,
                "agent_type": "team_lead" if is_lead else "worker",
                "agent_role": "lead" if is_lead else "worker",
                "runtime": base.runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(now - timedelta(minutes=1)),
                "ends_at": format_timestamp(now + timedelta(hours=12)),
            },
        }
        signed = sign_state(session_doc, services.keys.application_key)
        store.add(json.dumps(signed, separators=(",", ":")).encode("utf-8"), now=now)
    return base.with_session(agent_id, session_id)


@dataclass
class GatewayProtocol1TestHarness:
    """Live in-process ``GatewayProtocol1WorkBridge`` attached to a test ``UserGateway``."""

    bridge: GatewayProtocol1WorkBridge
    js: FakeProtocol1JetStream
    blob_store: InMemoryProtocol1BlobStore
    identity: HostIdentity
    delivery_refs: DeliveryRefs
    captured: list[CapturedProtocol1Frame] = field(init=False)

    def __post_init__(self) -> None:
        self.captured = self.js.published


@dataclass
class AgentProtocol1TestHarness:
    """Live in-process ``AgentProtocol1WorkBridge`` attached to a test agent."""

    bridge: Any
    js: FakeProtocol1JetStream
    blob_store: InMemoryProtocol1BlobStore
    identity: HostIdentity
    captured: list[CapturedProtocol1Frame] = field(init=False)

    def __post_init__(self) -> None:
        self.captured = self.js.published


def attach_gateway_protocol1_work(
    gateway: Any,
    *,
    on_publish: Optional[Callable[[CapturedProtocol1Frame], Any]] = None,
    fail_publish: Optional[Exception | Callable[[CapturedProtocol1Frame], Optional[Exception]]] = None,
    edge_ids: Sequence[str] = ("web",),
    identity: Optional[HostIdentity] = None,
    clock: Optional[Callable[[], datetime]] = None,
    partitions: int = 16,
    attachment_bytes_loader: Optional[Callable[[Any], bytes]] = None,
) -> GatewayProtocol1TestHarness:
    """Wire a real ``GatewayProtocol1WorkBridge`` into a test ``UserGateway``."""

    config = gateway.config
    team_id = str(config.manager.team_id)
    ensure_delivery_ref_key(config.layout)
    delivery_refs = DeliveryRefs.load(config.layout, team_id)
    if getattr(gateway._request_context_service, "_delivery_refs", None) is None:
        gateway._request_context_service._delivery_refs = delivery_refs
    if getattr(gateway._delivery_projection, "_delivery_refs", None) is None:
        gateway._delivery_projection._delivery_refs = delivery_refs

    if getattr(gateway._request_context_service, "_token_signer", None) is None:
        bind_gateway_test_signer(gateway)

    resolved_identity = identity or broker_gateway_identity(team_id)
    resolved_clock = clock or (lambda: datetime.now(timezone.utc))
    js = FakeProtocol1JetStream(on_publish=on_publish, fail_publish=fail_publish)
    blob_store = InMemoryProtocol1BlobStore(team_id)
    storage_settings = gateway._state_storage_settings
    outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=f"gateway:{team_id}")
    staged_reader = gateway_staged_attachment_reader(config)

    def _load_attachment_bytes(att: Any) -> bytes:
        if attachment_bytes_loader is not None:
            return attachment_bytes_loader(att)
        att_id = getattr(att, "attachment_id", None)
        if att_id and getattr(gateway, "state_store", None) is not None:
            record = gateway.state_store.get_attachment(str(att_id))
            if record is not None and record.local_path:
                path = Path(str(record.local_path))
                if path.is_file():
                    return path.read_bytes()
        try:
            return staged_reader(att)
        except Exception:
            local_path = getattr(att, "local_path", None)
            if local_path:
                path = Path(str(local_path))
                if path.is_file():
                    return path.read_bytes()
            return b"test-attachment-bytes"

    def _person_id_resolver(person_ref: str) -> Optional[str]:
        row = broker_people_store().team_person_by_ref(team_id, person_ref)
        if row is not None:
            return row.person_id
        return None

    bridge = create_gateway_protocol1_work_bridge(
        team_id=team_id,
        edge_ids=tuple(edge_ids),
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"gateway:{team_id}:{resolved_identity.runtime}",
        projection=gateway._delivery_projection,
        requests=gateway._request_service,
        manager_client=gateway._manager_client,
        identity_provider=lambda: resolved_identity,
        admin_targets_resolver=lambda: (),
        person_id_resolver=_person_id_resolver,
        tool_setup_repository=gateway.state_store.tool_setup_repository,
        blob_store=blob_store,
        attachment_bytes_loader=_load_attachment_bytes,
        partitions=partitions,
        clock=resolved_clock,
    )
    gateway.protocol1_work_bridge = bridge
    gateway._interactive_submission_service._protocol1_work = bridge
    gateway.automated_submission._protocol1_work = bridge
    gateway._clarification_core._protocol1_work = bridge
    gateway._deferred_delivery_application._protocol1_work = bridge
    gateway._thread_guidance._protocol1_work = bridge
    gateway._thread_guidance._blobs = blob_store
    gateway._operational_controls._blobs = blob_store
    gateway._credential_workflow._publisher._protocol1_work = bridge
    if getattr(gateway._credential_handoffs, "_delivery_refs", None) is None:
        gateway._credential_handoffs._delivery_refs = delivery_refs
    harness = GatewayProtocol1TestHarness(
        bridge=bridge,
        js=js,
        blob_store=blob_store,
        identity=resolved_identity,
        delivery_refs=delivery_refs,
    )
    gateway._p1_test_harness = harness
    return harness


def gateway_protocol1_harness(gateway: Any) -> GatewayProtocol1TestHarness:
    """Return the ``GatewayProtocol1TestHarness`` attached to ``gateway``."""

    harness = getattr(gateway, "_p1_test_harness", None)
    if not isinstance(harness, GatewayProtocol1TestHarness):
        raise RuntimeError("attach_gateway_protocol1_work(gateway) has not been called.")
    return harness


async def deliver_gateway_protocol1_edge_frame(
    harness: GatewayProtocol1TestHarness,
    *,
    kind: str,
    body: Mapping[str, Any],
    sender_identity: HostIdentity,
    agent_id: str,
    authority: Optional[Mapping[str, Any]] = None,
    edge_id: str = "web",
    issued_at: Optional[datetime] = None,
) -> tuple[str, ReplayStatus]:
    """Sign, verify, and deliver one protocol 1 frame into ``harness.bridge`` as a real edge message."""

    from custom_messages.wire.frame import Receiver, verify_frame
    from protocol1_durable.durable_outbox import sign_durable_frame
    from protocol1_durable.durable_receiver import DurableDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission

    now = issued_at or datetime.now(timezone.utc)
    team_id = harness.bridge.team_id
    signed = sign_durable_frame(
        identity=sender_identity,
        kind=kind,
        team=team_id,
        body=body,
        audience={
            "installation": harness.identity.installation,
            "team": team_id,
            "target": "edge",
            "id": edge_id,
        },
        agent=agent_id,
        authority=authority,
        issued_at=now,
    )
    trust = _protocol1_test_authority()["store"]
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        headers=signed.headers,
        receiver=Receiver(
            harness.identity.installation,
            team_id,
            "edge",
            edge_id,
            harness.identity.runtime,
        ),
        trust=trust,
        now=now,
        replay=lambda _k: None,
    )
    delivery = DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(harness.bridge._replay_ledger.receiver_scope, verified, now=now),
        message=None,
        stored_at=now,
        arrived_on=signed.subject,
    )
    status = await harness.bridge.handle_edge_delivery(delivery)
    return signed.message_id, status


def decode_captured_tool_setup_result(
    captured: CapturedProtocol1Frame,
    *,
    receiver_identity: Optional[HostIdentity] = None,
    now: Optional[datetime] = None,
) -> Any:
    """Verify and decode a captured protocol 1 ``tool.setup.result`` frame into ``ToolSetupResultV1``."""

    from custom_agents.protocol1_work import decode_tool_setup_result_envelope
    from custom_messages.wire.frame import Receiver, verify_frame

    audience = captured.frame["audience"]
    lead_id = str(audience["id"])
    team_id = str(audience["team"])
    installation = str(audience["installation"])
    agent_identity = receiver_identity or test_agent_identity(team_id, lead_id, is_lead=True)
    verified = verify_frame(
        captured.raw,
        arrived_on=captured.subject,
        headers=captured.headers,
        receiver=Receiver(installation, team_id, "agent", lead_id, agent_identity.runtime),
        trust=_protocol1_test_authority()["store"],
        now=now or datetime.now(timezone.utc),
        replay=lambda _k: None,
    )
    return decode_tool_setup_result_envelope(verified, receiver_agent_id=lead_id).envelope.msg_content


def decode_captured_credential_form_result(
    captured: CapturedProtocol1Frame,
    *,
    receiver_identity: Optional[HostIdentity] = None,
    now: Optional[datetime] = None,
) -> Any:
    """Verify and decode a captured protocol 1 ``credential.form.result`` frame into ``SecureCredentialCollectionResult``."""

    from custom_agents.protocol1_work import decode_credential_form_result_envelope
    from custom_messages.wire.frame import Receiver, verify_frame

    audience = captured.frame["audience"]
    lead_id = str(audience["id"])
    team_id = str(audience["team"])
    installation = str(audience["installation"])
    agent_identity = receiver_identity or test_agent_identity(team_id, lead_id, is_lead=True)
    verified = verify_frame(
        captured.raw,
        arrived_on=captured.subject,
        headers=captured.headers,
        receiver=Receiver(installation, team_id, "agent", lead_id, agent_identity.runtime),
        trust=_protocol1_test_authority()["store"],
        now=now or datetime.now(timezone.utc),
        replay=lambda _k: None,
    )
    return decode_credential_form_result_envelope(verified, receiver_agent_id=lead_id).envelope.msg_content


def attach_agent_protocol1_work(
    agent: Any,
    *,
    tmp_path: Optional[Path] = None,
    on_publish: Optional[Callable[[CapturedProtocol1Frame], Any]] = None,
    fail_publish: Optional[Exception | Callable[[CapturedProtocol1Frame], Optional[Exception]]] = None,
    default_edge: str = "web",
    identity: Optional[HostIdentity] = None,
    clock: Optional[Callable[[], datetime]] = None,
    partitions: int = 16,
) -> AgentProtocol1TestHarness:
    """Wire a real ``AgentProtocol1WorkBridge`` into a test agent."""

    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge

    team_id = str(getattr(agent, "team_id", "") or "test_team")
    agent_id = str(getattr(agent, "id", "") or "agent_1")
    is_lead = bool(getattr(agent, "is_team_lead", True))
    task_manager = getattr(agent, "task_manager", None)
    storage_settings = getattr(task_manager, "storage_settings", None)
    if storage_settings is None:
        base_dir = tmp_path
        if base_dir is None:
            raw_root = getattr(agent, "instance_root", None)
            base_dir = Path(str(raw_root)) if raw_root else Path("/tmp")
        db_path = base_dir / f"p1_agent_{agent_id}.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        storage_settings = StorageSettings(
            backend="sqlite",
            sqlite=SqliteStorageSettings(path=str(db_path)),
        )

    resolved_identity = identity or test_agent_identity(team_id, agent_id, is_lead=is_lead)
    resolved_clock = clock or (lambda: datetime.now(timezone.utc))
    js = FakeProtocol1JetStream(on_publish=on_publish, fail_publish=fail_publish)
    blob_store = InMemoryProtocol1BlobStore(team_id)
    outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    replay_scope = f"lead:{team_id}" if is_lead else f"agent:{team_id}:{agent_id}"
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=replay_scope)

    def _load_outgoing_attachment(
        item: UserNotificationAttachment,
        person_id: Optional[str],
    ) -> tuple[bytes, str, str, str]:
        config_path = getattr(agent, "instance_config_path", None)
        if config_path and Path(str(config_path)).is_file():
            cfg = GatewayInstanceConfig.load_for_process(str(config_path))
            return read_outgoing_attachment_bytes(item, config=cfg, person_id=person_id)
        file_path = Path(str(item.path))
        if file_path.is_file():
            return (
                file_path.read_bytes(),
                item.filename or file_path.name,
                item.content_type or "application/octet-stream",
                str(item.kind or "document"),
            )
        return (
            b"test-outgoing-attachment",
            item.filename or "attachment.bin",
            item.content_type or "application/octet-stream",
            str(item.kind or "document"),
        )

    async def _noop_admit(_decoded: Any, _admission: Any) -> ReplayStatus:
        return ReplayStatus.NEW

    bridge = create_agent_protocol1_work_bridge(
        team_id=team_id,
        agent_id=agent_id,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"host:{team_id}:{resolved_identity.runtime}",
        identity_provider=lambda: resolved_identity,
        on_task_request=_noop_admit,
        agent_role="lead" if is_lead else "worker",
        on_task_answer=_noop_admit,
        on_credential_form_result=_noop_admit,
        on_tool_setup_result=_noop_admit,
        blob_store=blob_store,
        outgoing_attachment_loader=_load_outgoing_attachment,
        runtime_state_store=getattr(task_manager, "runtime_state_store", None),
        task_info_lookup=getattr(task_manager, "get_task_info", None),
        partitions=partitions,
        clock=resolved_clock,
    )
    from custom_agents.agent_runtime_state import (
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentWorkerPoolState,
    )

    if not hasattr(agent, "protocol1"):
        agent.protocol1 = AgentProtocol1Collaborators()
    if not hasattr(agent, "worker_pool_state"):
        agent.worker_pool_state = AgentWorkerPoolState()
    if not hasattr(agent, "runtime_housekeeping"):
        agent.runtime_housekeeping = AgentRuntimeHousekeepingState()
    agent.protocol1.work_bridge = bridge
    agent._protocol1_default_edge = default_edge
    return AgentProtocol1TestHarness(
        bridge=bridge,
        js=js,
        blob_store=blob_store,
        identity=resolved_identity,
    )
