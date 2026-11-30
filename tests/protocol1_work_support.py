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
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.protocol1_work import (
    GatewayProtocol1WorkBridge,
    create_gateway_protocol1_work_bridge,
)
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from custom_transport.protocol1.blobs import (
    BUCKET_NAME,
    BlobCorrupted,
    BlobNotFound,
    BlobOwner,
    sha256_unpadded,
)
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.identity import HostIdentity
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

    auth = _protocol1_test_authority()
    role = "lead_host" if is_lead else "worker_host"
    cache_key = ("agent_host", role, team_id)
    extra = auth["extra_hosts"]
    base = extra.get(cache_key)
    if base is None:
        runtime = f"{role.replace('_', '-')}-extra-{len(extra) + 1}"
        base = auth["make_host"](runtime, [role], teams=[team_id])
        extra[cache_key] = base
    return base.with_session(agent_id, f"sess-{agent_id}")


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
    return GatewayProtocol1TestHarness(
        bridge=bridge,
        js=js,
        blob_store=blob_store,
        identity=resolved_identity,
        delivery_refs=delivery_refs,
    )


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
        on_task_answer=_noop_admit,
        blob_store=blob_store,
        outgoing_attachment_loader=_load_outgoing_attachment,
        partitions=partitions,
        clock=resolved_clock,
    )
    agent._protocol1_work_bridge = bridge
    agent._protocol1_default_edge = default_edge
    return AgentProtocol1TestHarness(
        bridge=bridge,
        js=js,
        blob_store=blob_store,
        identity=resolved_identity,
    )
