"""Shared test fixtures, builders, and helpers for gateway and Protocol 1 work/forms tests."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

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
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1CredentialFormResult,
    DecodedProtocol1ToolSetupResult,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.durable_receiver import DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from tests.protocol1_receiver_support import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
)


class SimpleIdGen:
    """Deterministic sequential ID generator for gateway client tests."""

    def __init__(self, tag: str = "") -> None:
        self._n = 0
        self._tag = f"_{tag}" if tag else ""

    def next_id(self, prefix: str = "id") -> str:
        self._n += 1
        return f"{prefix}{self._tag}_{self._n}"

    def new_correlation_id(self) -> str:
        return self.next_id("corr")

    def new_session_key(self) -> str:
        return self.next_id("sess")

    def new_conversation_id(self) -> str:
        return self.next_id("conv")


class EmptyAttachments:
    """Attachment resolver stub that returns no attachments."""

    def resolve(self, _content: object, *, person_id: str | None) -> tuple[Any, ...]:
        _ = person_id
        return ()


class InMemoryBlobStore:
    """In-memory UA1 blob store for Protocol 1 form/setup tests."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[bytes, dict[str, str]]] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: str | None = None,
    ) -> dict[str, Any]:
        digest = sha256_unpadded(data)
        headers: dict[str, str] = {}
        if owner.request_id:
            headers["UA-Blob-Request"] = owner.request_id
        if owner.person_ref:
            headers["UA-Blob-Person"] = owner.person_ref
        self._entries[digest] = (bytes(data), headers)
        ref: dict[str, Any] = {"sha256": digest, "size": len(data), "media_type": media_type}
        if name:
            ref["name"] = name
        return ref

    async def get(self, ref: Any, *, max_bytes: int | None = None) -> bytes:
        _ = max_bytes
        digest = str(ref["sha256"]) if isinstance(ref, dict) else str(ref.sha256)
        return self._entries[digest][0]


def setup_gateway_stack(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    edge_ids: tuple[str, ...] = ("web",),
    admin_targets_resolver: Any = None,
    person_id_resolver: Any = None,
    team_view_tasks: Any = None,
    js: Any = None,
    db_name: str = "gateway.db",
    logger_name: str = "test.gateway.p1",
    trust_bundle: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Build a complete in-process gateway Protocol 1 work stack backed by SQLite."""
    if trust_bundle is None:
        trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    else:
        trust, gw_id, lead_id, _nc, gw_live, lead_live = trust_bundle
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / db_name)))
    state_repo = create_gateway_state_repository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    delivery_refs = DeliveryRefs(TEAM, b"test-delivery-ref-key-0123456789")
    delivery_service = GatewayDeliveryService(repository=state_repo, unit_of_work_factory=state_repo)
    request_service = GatewayRequestService(repository=state_repo, unit_of_work_factory=state_repo)
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key="default_sess"),
        sessions=state_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=EmptyAttachments(),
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
        id_generator=SimpleIdGen(),
        logger=logging.getLogger(logger_name),
        on_unsolicited=on_unsolicited,
    )
    js_backend = js if js is not None else _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js_backend,
        owner_scope=f"gateway:{TEAM}:{gw_id.runtime}",
        identity_provider=lambda: gw_id,
        clock=clock,
        partitions=8,
    )
    bridge_kwargs: dict[str, Any] = {
        "team_id": TEAM,
        "edge_ids": edge_ids,
        "outbox": outbox,
        "replay_ledger": replay_ledger,
        "projection": projection,
        "requests": request_service,
        "manager_client": manager_client,
        "identity_provider": lambda: gw_id,
        "admin_targets_resolver": admin_targets_resolver or (lambda: ()),
        "clock": clock,
    }
    if person_id_resolver is not None:
        bridge_kwargs["person_id_resolver"] = person_id_resolver
    if team_view_tasks is not None:
        bridge_kwargs["team_view_tasks"] = team_view_tasks
    bridge = GatewayProtocol1WorkBridge(**bridge_kwargs)
    return {
        "trust": trust,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "gw_live": gw_live,
        "lead_live": lead_live,
        "settings": settings,
        "state_repo": state_repo,
        "outbox_repo": outbox_repo,
        "replay_ledger": replay_ledger,
        "delivery_refs": delivery_refs,
        "delivery_service": delivery_service,
        "request_service": request_service,
        "projection": projection,
        "manager_client": manager_client,
        "unsolicited": unsolicited,
        "js": js_backend,
        "outbox": outbox,
        "bridge": bridge,
    }


def make_edge_receiver(stack: dict[str, Any], *, edge_index: int = 0) -> Any:
    """Build the gateway edge receiver from a gateway test stack."""
    return stack["bridge"].build_edge_receivers(
        js=stack["js"],
        live=stack["gw_live"],
        dead_letter_setter=DeadLetterSetter(stack["gw_live"]),
        installation=INSTALLATION,
        runtime_id=stack["gw_id"].runtime,
    )[edge_index]


def sign_edge_frame(
    identity: Any,
    kind: str,
    body: dict[str, Any],
    issued_at: Any,
    *,
    edge_id: str = "web",
    **kwargs: Any,
) -> Any:
    """Sign a durable Protocol 1 frame addressed to a gateway edge."""
    return sign_durable_frame(
        identity=identity,
        kind=kind,
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": edge_id},
        issued_at=issued_at,
        **kwargs,
    )


def sign_task_result(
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
    agent: str = "lead",
) -> Any:
    """Sign a Protocol 1 task.result frame targeting a gateway edge."""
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
    return sign_edge_frame(
        lead_id,
        "task.result",
        body,
        clock.now,
        edge_id=edge_id,
        agent=agent,
    )


def make_js_msg(signed: Any, *, subject: str | None = None, headers: dict[str, str] | None = None) -> _FakeJetStreamMsg:
    """Wrap a signed durable frame in a fake JetStream message."""
    return _FakeJetStreamMsg(
        subject=subject or signed.subject,
        data=signed.frame_bytes,
        headers=signed.headers if headers is None else headers,
    )


async def deliver_edge_frame(
    receiver: Any,
    identity: Any,
    kind: str,
    body: dict[str, Any],
    clock: _FakeClock,
    *,
    edge_id: str = "web",
    **sign_kwargs: Any,
) -> tuple[Any, _FakeJetStreamMsg]:
    """Sign a frame for a gateway edge and deliver it through the edge receiver."""
    signed = sign_edge_frame(identity, kind, body, clock.now, edge_id=edge_id, **sign_kwargs)
    msg = make_js_msg(signed)
    await receiver._handle_message(msg)
    return signed, msg


def verify_edge_delivery(
    env: dict[str, Any], signed: Any, clock: _FakeClock, *, edge_id: str = "web"
) -> DurableDelivery:
    """Verify a signed edge frame and build a DurableDelivery for handle_edge_delivery."""
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=Receiver(INSTALLATION, TEAM, "edge", edge_id, env["gw_id"].runtime),
        trust=env["trust"],
        now=clock.now,
        replay=lambda _k: None,
        headers=signed.headers,
        stored_at=clock.now,
    )
    admission = ReplayAdmission.from_verified(f"gateway:{TEAM}", verified, now=clock.now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=None,
        stored_at=clock.now,
        arrived_on=signed.subject,
    )


def seed_gateway_session(
    stack: dict[str, Any],
    *,
    session_key: str = "website:web-chat:alice",
    channel_name: str = "website",
    user_id: str = "alice",
    chat_id: str = "web-chat",
    conversation_id: str | None = "conv_alice",
    last_task_id: str | None = None,
    manager_agent_id: str = "lead",
    owner_canonical_user_id: str | None = None,
    **extra: Any,
) -> str:
    """Upsert a gateway session and return its Protocol 1 delivery_ref."""
    stack["state_repo"].upsert_session(
        session_key=session_key,
        channel_name=channel_name,
        user_id=user_id,
        chat_id=chat_id,
        conversation_id=conversation_id,
        last_task_id=last_task_id,
        manager_agent_id=manager_agent_id,
        owner_canonical_user_id=owner_canonical_user_id,
        **extra,
    )
    return stack["delivery_refs"].ref(session_key)


def seed_gateway_session_and_request(
    stack: dict[str, Any],
    *,
    session_key: str = "website:web-chat:alice",
    channel_name: str = "website",
    user_id: str | None = None,
    chat_id: str = "web-chat",
    owner: str = "user_alice",
    conversation_id: str | None = "conv_alice",
    task_id: str = "task_root_1",
    correlation_id: str = "corr_root_1",
    request_kind: str = "interactive",
    request_text: str = "Help me connect a service",
    request_status: str = "running",
    request_conversation_id: str | None = "conv_alice",
    run_state: str = "running",
    status: str = "pending",
    manager_agent_id: str = "lead",
) -> str:
    """Seed both a gateway session and request row and return its delivery_ref."""
    delivery_ref = seed_gateway_session(
        stack,
        session_key=session_key,
        channel_name=channel_name,
        user_id=owner if user_id is None else user_id,
        chat_id=chat_id,
        conversation_id=conversation_id,
        last_task_id=task_id,
        manager_agent_id=manager_agent_id,
        owner_canonical_user_id=owner,
    )
    stack["request_service"].record(
        correlation_id=correlation_id,
        session_key=session_key,
        request_kind=request_kind,
        request_text=request_text,
        conversation_id=request_conversation_id,
        followup_to_task_id=None,
        status=status,
        owner_canonical_user_id=owner,
        active_task_id=task_id,
        run_state=run_state,
    )
    if request_status != "running":
        stack["request_service"].update_status(correlation_id, request_status)
    return delivery_ref


def build_agent_forms_bridge(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    blob_store: Any = None,
    on_task_request: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Build an AgentProtocol1WorkBridge stack for agent forms/setup tests."""
    trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:{lead_id.runtime}",
        identity_provider=lambda: lead_id,
        clock=lambda: clock.now,
    )
    admitted_forms: list[DecodedProtocol1CredentialFormResult] = []
    admitted_setups: list[DecodedProtocol1ToolSetupResult] = []

    async def _default_on_task_request(_decoded: Any, _adm: ReplayAdmission) -> ReplayStatus:
        return ReplayStatus.NEW

    async def _on_form_result(
        decoded: DecodedProtocol1CredentialFormResult,
        adm: ReplayAdmission,
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(adm)
        if status is ReplayStatus.NEW:
            admitted_forms.append(decoded)
        return status

    async def _on_setup_result(
        decoded: DecodedProtocol1ToolSetupResult,
        adm: ReplayAdmission,
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(adm)
        if status is ReplayStatus.NEW:
            admitted_setups.append(decoded)
        return status

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=on_task_request or _default_on_task_request,
        on_credential_form_result=_on_form_result,
        on_tool_setup_result=_on_setup_result,
        blob_store=blob_store,
        clock=lambda: clock.now,
    )
    return {
        "trust": trust,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "gw_live": gw_live,
        "lead_live": lead_live,
        "settings": settings,
        "outbox_repo": outbox_repo,
        "outbox": outbox,
        "replay_ledger": replay_ledger,
        "js": js,
        "bridge": bridge,
        "admitted_forms": admitted_forms,
        "admitted_setups": admitted_setups,
    }
