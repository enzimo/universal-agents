from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from unittest.mock import AsyncMock

from assistant_gateway.application.request_context import GatewayRequestRoute
from assistant_gateway.application.private_resources import (
    PRIVATE_ACTION_UPDATE,
    RESOURCE_OBJECTIVE,
)
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="modular_gateway_test",
        instance_root=str(tmp_path),
        team_id="team_modular",
        timezone="UTC",
        manager_agent_id="manager_1",
        response_queue_name="gateway_queue",
        heartbeat_enabled=False,
        quiet_hours_enabled=False,
    )


class _BlockingSecureBroker:
    available = True
    collection_ttl_seconds = 900

    def user_form_url(self, internal_url: str) -> str:
        return internal_url.replace("internal", "public")

    async def create_collection_session(
        self,
        *,
        request: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        assert request["credential_key"] == "test_token"
        assert context["canonical_user_id"] == "user_1"
        return {
            "session_id": "broker_session_1",
            "form_url": "http://internal/form/broker_session_1",
            "status_url": "http://internal/status/broker_session_1",
            "expires_at": "2099-08-29T04:06:47+00:00",
        }

    async def get_collection_status(
        self,
        *,
        status_url: str,
        session_id: str,
    ) -> dict[str, Any]:
        del status_url, session_id
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.asyncio
@pytest.mark.parametrize("first_attempt", ["sent", "unavailable", "transport_error", "closing_error", "broker_missing", "save_failure"])
async def test_credential_form_completion_is_recovered_after_gateway_restart(tmp_path, monkeypatch, first_attempt):
    from tests.protocol1_work_support import (
        attach_gateway_protocol1_work,
        decode_captured_credential_form_result,
    )

    config = _config(tmp_path)
    broker = _BlockingSecureBroker()
    store_path = str(tmp_path / "credential_recovery.db")
    gateway = UserGateway(config, state_store=GatewayStateStore(store_path), secure_broker=broker)
    p1_initial = attach_gateway_protocol1_work(gateway)
    gateway.state_store.create_session(
        session_key="session_1", conversation_id="conversation_1", manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )
    gateway.state_store.record_request(
        correlation_id="correlation_1", session_key="session_1", request_kind="interactive",
        request_text="store credential", conversation_id="conversation_1", followup_to_task_id=None,
    )
    request = SecureCredentialCollectionRequest(
        credential_request_id="form_before_restart", parent_task_id="task_1", service_name="Example",
        credential_key="test_token", purpose="Store the service token.", continue_task=True,
    )
    if first_attempt == "save_failure":
        def fail_to_save(_record):
            raise RuntimeError("Write failed.")

        monkeypatch.setattr(gateway._credential_workflow._collections, "record_credential_collection", fail_to_save)
    response = await gateway._credential_workflow.start_collection(
        request_content=request, request_envelope=MessageEnvelope(msg_content=request),
        correlation_id="correlation_1", conversation_id="conversation_1", session_key="session_1",
    )
    if first_attempt == "save_failure":
        assert response.transient_action is None
        assert gateway._credential_workflow.pending_poll_count == 0
        assert gateway.state_store.credential_collection_repository.list_credential_collections() == []
        assert len(p1_initial.js.credential_form_results()) == 1
        assert decode_captured_credential_form_result(p1_initial.js.credential_form_results()[0]).status == "credential_unavailable"
        await gateway.close()
        return
    await gateway.close()

    broker.get_collection_status = AsyncMock(return_value={
        "session_id": "broker_session_1", "status": "credential_stored",
        "result": {"content": {"status": "credential_stored", "message": "Stored."}},
    })
    if first_attempt == "broker_missing":
        from assistant_gateway.application.ports import GatewaySecureBrokerRefusal

        broker.get_collection_status.side_effect = GatewaySecureBrokerRefusal("The form session is gone.", status=404)
    restarted = UserGateway(config, state_store=GatewayStateStore(store_path), secure_broker=broker)
    p1_restarted = attach_gateway_protocol1_work(restarted)
    restarted._credential_workflow._settings = replace(
        restarted._credential_workflow._settings, poll_interval_seconds=0.001,
    )
    if first_attempt in {"unavailable", "transport_error"}:
        original_publish = restarted._credential_workflow._publisher.publish
        calls = 0

        async def refuse_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                if first_attempt == "transport_error":
                    raise RuntimeError("The transport disconnected.")
                return False
            return await original_publish(*args, **kwargs)

        restarted._credential_workflow._publisher.publish = refuse_once
    if first_attempt == "closing_error":
        monkeypatch.setattr(restarted._credential_workflow, "_post_closing", AsyncMock(side_effect=RuntimeError("Chat output unavailable.")))
    monkeypatch.setattr(restarted._manager_client, "connect", AsyncMock())
    monkeypatch.setattr(restarted._maintenance_schedules, "ensure_all", AsyncMock())
    try:
        await restarted.connect()
        for _ in range(250):
            if p1_restarted.js.credential_form_results():
                break
            await asyncio.sleep(0.01)
        frames = p1_restarted.js.credential_form_results()
        results = [decode_captured_credential_form_result(frame) for frame in frames]
        assert len(results) == 1
        assert results[0].credential_request_id == request.credential_request_id
        assert results[0].status == ("credential_unavailable" if first_attempt == "broker_missing" else "credential_stored")
        assert results[0].continue_task is True
        if first_attempt in {"unavailable", "transport_error"}:
            assert calls == 2
        broker.get_collection_status.assert_awaited_once_with(status_url="", session_id="broker_session_1")
        assert restarted.state_store.credential_collection_repository.list_credential_collections() == []
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_gateway_shutdown_cancels_owned_credential_poll_tasks(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    gateway = UserGateway(
        config,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        secure_broker=_BlockingSecureBroker(),
    )
    gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conversation_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )
    gateway.state_store.record_request(
        correlation_id="correlation_1",
        session_key="session_1",
        request_kind="interactive",
        request_text="store credential",
        conversation_id="conversation_1",
        followup_to_task_id=None,
    )
    request = SecureCredentialCollectionRequest(
        service_name="Test",
        credential_key="test_token",
        purpose="Test lifecycle ownership.",
        parent_task_id="task_1",
    )

    response = await gateway._credential_workflow.start_collection(
        request_content=request,
        request_envelope=MessageEnvelope(
            msg_content=request,
            msg_header=MessageHeader(
                from_agent_id="manager_1",
                to_routing_path="gateway_queue",
                agent_signature="",
            ),
            msg_meta=MessageMeta(
                msg_correlation_id="correlation_1",
                conversation_id="conversation_1",
            ),
        ),
        correlation_id="correlation_1",
        conversation_id="conversation_1",
        session_key="session_1",
    )

    assert "http://public/form/broker_session_1" in response.text
    assert gateway._credential_workflow.pending_poll_count == 1
    await gateway._credential_workflow.close()
    assert gateway._credential_workflow.pending_poll_count == 0


class _DenyAuthorizer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def can_access(self, **kwargs: Any) -> bool:
        if kwargs.get("resource_type") != RESOURCE_OBJECTIVE:
            return True
        self.requests.append(kwargs)
        return False


class _CaptureTransport:
    def __init__(self) -> None:
        self.durable: list[tuple[MessageEnvelope, str]] = []

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.durable.append((envelope, routing_key))


@pytest.mark.asyncio
async def test_manager_command_authorization_denies_before_publication(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    authorizer = _DenyAuthorizer()
    transport = _CaptureTransport()
    gateway = UserGateway(
        config,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        manager_transport=transport,
        private_authorizer=authorizer,
    )
    called: list[tuple[str, dict[str, Any]]] = []

    class _SpyTeamCommands:
        async def request(self, kind: str, body: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
            called.append((kind, dict(body)))
            return {"outcome": "ok"}

    gateway._operational_controls._team_commands = _SpyTeamCommands()  # type: ignore[assignment]
    with gateway.state_store.identity_unit_of_work() as uow:
        uow.identity.create_gateway_user(canonical_user_id="user_1", display_name="User One", timezone="UTC")
        uow.identity.create_team_membership(canonical_user_id="user_1", team_id="team_modular", role="member")
        uow.commit()
    session = gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conversation_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )

    with pytest.raises(PermissionError, match="Private resource"):
        await gateway._operational_controls.control_objective(
            action="stop",
            objective_id="objective_1",
            expected_digest="a" * 64,
            session_key=session.session_key,
            conversation_id=session.conversation_id,
            route=GatewayRequestRoute(
                channel_name="telegram",
                user_id="external_1",
                chat_id="chat_1",
                canonical_user_id="user_1",
            ),
        )

    assert called == []
    assert transport.durable == []
    assert authorizer.requests == [
        {
            "actor_canonical_user_id": "user_1",
            "owner_canonical_user_id": "user_1",
            "resource_type": RESOURCE_OBJECTIVE,
            "resource_id": "objective_1",
            "action": PRIVATE_ACTION_UPDATE,
            "team_id": "team_modular",
            "roles": ("member",),
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm_mode", ["confirm_lead", "set_lead"])
async def test_recovered_credential_form_waits_for_route_confirmation_and_wakes_promptly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, confirm_mode: str
) -> None:
    """C04 & A4: recovered credential forms honor route_not_confirmed without spinning and wake on confirm_lead/set_lead."""

    import logging

    from custom_messages.wire.frame import idempotency_key as wire_idempotency_key
    from tests.protocol1_work_support import (
        attach_gateway_protocol1_work,
        decode_captured_credential_form_result,
    )

    caplog.set_level(logging.INFO)
    config = _config(tmp_path)
    broker = _BlockingSecureBroker()
    store_path = str(tmp_path / "credential_route_gate.db")
    gateway = UserGateway(config, state_store=GatewayStateStore(store_path), secure_broker=broker)
    attach_gateway_protocol1_work(gateway)
    gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conversation_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )
    gateway.state_store.record_request(
        correlation_id="correlation_1",
        session_key="session_1",
        request_kind="interactive",
        request_text="store credential",
        conversation_id="conversation_1",
        followup_to_task_id=None,
    )
    request = SecureCredentialCollectionRequest(
        credential_request_id="form_route_gate_1",
        parent_task_id="task_1",
        service_name="Example",
        credential_key="test_token",
        purpose="Store the service token.",
        continue_task=True,
    )
    await gateway._credential_workflow.start_collection(
        request_content=request,
        request_envelope=MessageEnvelope(msg_content=request),
        correlation_id="correlation_1",
        conversation_id="conversation_1",
        session_key="session_1",
    )
    await gateway.close()

    broker.get_collection_status = AsyncMock(
        return_value={
            "session_id": "broker_session_1",
            "status": "credential_stored",
            "result": {"content": {"status": "credential_stored", "message": "Stored."}},
        }
    )
    restarted = UserGateway(config, state_store=GatewayStateStore(store_path), secure_broker=broker)
    p1 = attach_gateway_protocol1_work(restarted)
    # Simulate team-view mode where the saved route is not yet confirmed by team records.
    restarted._credential_workflow._kept_results_wait_for_records = True
    # Use a long poll interval so passing quickly proves event-driven wake rather than polling.
    restarted._credential_workflow._settings = replace(
        restarted._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    restarted.manager_transitions.start()
    restarted._maintenance_schedules.ensure_all = AsyncMock()  # type: ignore[method-assign]
    assert restarted._manager_client.manager_id == "manager_1"
    assert restarted._manager_client.lead_from_records is False

    try:
        recovered = await restarted._credential_workflow.recover_collections()
        assert recovered == 1
        for _ in range(100):
            if "reason=route_not_confirmed" in caplog.text:
                break
            await asyncio.sleep(0.01)
        assert "event=gateway_secure_result_not_sent reason=route_not_confirmed" in caplog.text
        await asyncio.sleep(0.05)
        # Parked on event without spamming warnings or publishing to unconfirmed lead.
        assert p1.js.credential_form_results() == []
        assert caplog.text.count("reason=route_not_confirmed") == 1
        assert len(restarted.state_store.credential_collection_repository.list_credential_collections()) == 1

        target_lead = "manager_1" if confirm_mode == "confirm_lead" else "manager_2"
        if confirm_mode == "confirm_lead":
            await restarted._manager_client.confirm_lead("manager_1", source="agent_records")
        else:
            await restarted._manager_client.set_lead("manager_2", source="agent_records")

        for _ in range(100):
            if p1.js.credential_form_results():
                break
            await asyncio.sleep(0.01)

        [frame] = p1.js.credential_form_results()
        decoded = decode_captured_credential_form_result(frame)
        assert decoded.credential_request_id == "form_route_gate_1"
        assert decoded.status == "credential_stored"
        assert frame.frame["audience"]["id"] == target_lead
        assert frame.idempotency_key == wire_idempotency_key(
            "credential.form.result", "form_route_gate_1", target_lead
        )
        assert restarted.state_store.credential_collection_repository.list_credential_collections() == []
    finally:
        await restarted.close()


@pytest.mark.asyncio
async def test_credential_form_start_failure_is_not_blocked_by_route_not_confirmed(
    tmp_path: Path,
) -> None:
    """C04: one-shot start failures publish immediately even while kept_results_wait_for_records is True."""

    from tests.protocol1_work_support import (
        attach_gateway_protocol1_work,
        decode_captured_credential_form_result,
    )

    config = _config(tmp_path)
    broker = _BlockingSecureBroker()
    broker.available = False
    gateway = UserGateway(
        config,
        state_store=GatewayStateStore(str(tmp_path / "start_fail.db")),
        secure_broker=broker,
    )
    p1 = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._kept_results_wait_for_records = True
    assert gateway._manager_client.manager_id == "manager_1"
    assert gateway._manager_client.lead_from_records is False
    gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conversation_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )
    request = SecureCredentialCollectionRequest(
        credential_request_id="form_start_fail_1",
        parent_task_id="task_1",
        service_name="Example",
        credential_key="test_token",
        purpose="Store the service token.",
    )

    try:
        await gateway._credential_workflow.start_collection(
            request_content=request,
            request_envelope=MessageEnvelope(msg_content=request),
            correlation_id="correlation_1",
            conversation_id="conversation_1",
            session_key="session_1",
        )
        [frame] = p1.js.credential_form_results()
        decoded = decode_captured_credential_form_result(frame)
        assert decoded.credential_request_id == "form_start_fail_1"
        assert decoded.status == "credential_unavailable"
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_f8_poll_session_retires_permanently_unencodable_and_missing_session_credential_results(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F8 / FA-3 / DI-3: poll_session retires unsendable wire-error or missing-session collection rows instead of looping."""

    from assistant_gateway.domain.request_state import CredentialCollectionRecord
    from tests.protocol1_work_support import attach_gateway_protocol1_work

    config = _config(tmp_path)
    broker = _BlockingSecureBroker()
    broker.get_collection_status = AsyncMock(
        return_value={
            "session_id": "broker_sess_bad_1",
            "status": "credential_stored",
            "result": {
                "status": "ok",
                "content": {
                    "status": "credential_stored",
                    "metadata": {
                        # Invalid >20 fields triggers ValueError in build_credential_form_result_body.
                        "fields": [
                            {"name": f"f{i}", "kind": "username", "visibility": "metadata_visible", "value": "x"}
                            for i in range(25)
                        ],
                    },
                    "message": "Stored.",
                },
            },
        }
    )
    gateway = UserGateway(
        config,
        state_store=GatewayStateStore(str(tmp_path / "unsendable_cred.db")),
        secure_broker=broker,
    )
    attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")
    gateway.state_store.create_session(
        session_key="session_1",
        conversation_id="conversation_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="user_1",
    )

    try:
        # Case 1: Permanent wire-encoding ValueError retires the collection record in one pass (no infinite retry).
        req1 = SecureCredentialCollectionRequest(
            credential_request_id="form_unsendable_1",
            parent_task_id="task_1",
            service_name="Example",
            credential_key="example_key",
            purpose="Store token.",
        )
        gateway.state_store.credential_collection_repository.record_credential_collection(
            CredentialCollectionRecord(
                credential_request_id=req1.credential_request_id,
                broker_session_id="broker_sess_bad_1",
                person_id="user_1",
                session_key="session_1",
                correlation_id="corr_1",
                conversation_id="conversation_1",
                parent_task_id=req1.parent_task_id,
                service_name=req1.service_name,
                credential_key=req1.credential_key,
                display_name=req1.display_name,
                flow=req1.flow,
                source=req1.source,
                source_item_id=req1.source_item_id,
                source_item_name=req1.source_item_name,
                continue_task=req1.continue_task,
                expires_at_utc="2026-12-01T00:00:00+00:00",
            )
        )
        with caplog.at_level("ERROR"):
            await asyncio.wait_for(
                gateway._credential_workflow.poll_session(
                    status_url="",
                    session_id="broker_sess_bad_1",
                    request_content=req1,
                    correlation_id="corr_1",
                    conversation_id="conversation_1",
                    session_key="session_1",
                    expires_at_utc="2026-12-01T00:00:00+00:00",
                ),
                timeout=2.0,
            )
        assert gateway.state_store.credential_collection_repository.list_credential_collections() == []
        assert "event=gateway_credential_collection_result_unsendable" in caplog.text

        # Case 2: Missing gateway session (e.g., person departed) also retires the collection record cleanly.
        caplog.clear()
        broker.get_collection_status = AsyncMock(
            return_value={
                "session_id": "broker_sess_missing_sess",
                "status": "credential_stored",
                "result": {
                    "status": "ok",
                    "content": {"status": "credential_stored", "metadata": {}, "message": "Stored."},
                },
            }
        )
        req2 = SecureCredentialCollectionRequest(
            credential_request_id="form_missing_sess_2",
            parent_task_id="task_2",
            service_name="Example",
            credential_key="example_key_2",
            purpose="Store token.",
        )
        gateway.state_store.credential_collection_repository.record_credential_collection(
            CredentialCollectionRecord(
                credential_request_id=req2.credential_request_id,
                broker_session_id="broker_sess_missing_sess",
                person_id="user_1",
                session_key="session_deleted",
                correlation_id="corr_2",
                conversation_id="conversation_2",
                parent_task_id=req2.parent_task_id,
                service_name=req2.service_name,
                credential_key=req2.credential_key,
                display_name=req2.display_name,
                flow=req2.flow,
                source=req2.source,
                source_item_id=req2.source_item_id,
                source_item_name=req2.source_item_name,
                continue_task=req2.continue_task,
                expires_at_utc="2026-12-01T00:00:00+00:00",
            )
        )
        with caplog.at_level("ERROR"):
            await asyncio.wait_for(
                gateway._credential_workflow.poll_session(
                    status_url="",
                    session_id="broker_sess_missing_sess",
                    request_content=req2,
                    correlation_id="corr_2",
                    conversation_id="conversation_2",
                    session_key="session_deleted",
                    expires_at_utc="2026-12-01T00:00:00+00:00",
                ),
                timeout=2.0,
            )
        assert gateway.state_store.credential_collection_repository.list_credential_collections() == []
        assert "event=gateway_credential_collection_result_unsendable" in caplog.text
    finally:
        await gateway.close()
