"""Channel binding and reserved local-channel enforcement for hosted adapters."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import ClientSession, UnixConnector

from assistant_gateway.adapter_host.client_state import AdapterHostClientStateStore
from assistant_gateway.adapter_host.composition import build_adapter_host_policy
from ua_kernel.adapter_host.domain import AdapterInboxRecord
from assistant_gateway.adapter_host.gateway_application import (
    GatewayAdapterRequestHandler,
)
from assistant_gateway.adapter_host.remote_host import build_python_adapter_host_runtime
from assistant_gateway.application.access_reviews import (
    AccessReviewDecisionRequestV1,
    AccessReviewDecisionResultV1,
    AccessReviewOutcome,
)
from assistant_gateway.application.gateway_application import (
    GatewayApplicationResponse,
    GatewayCommandResult,
    GatewaySession,
)
from assistant_gateway.adapter_host.runtime import (
    AdapterDeliveryResult,
    AdapterHostRuntime,
    HostedAdapterSpec,
)
from assistant_gateway.adapter_host.service import (
    AdapterHostApplicationService,
    AdapterHostAuthenticatedPeer,
    AdapterHostPolicy,
    AdapterHostServiceError,
    AdapterPluginPolicy,
    canonical_configuration_digest,
)
from assistant_gateway.adapter_host.transport import (
    AUTHORIZATION_HEADER,
    HOST_ID_HEADER,
    AdapterHostClient,
    AdapterHostServer,
    AdapterHostTransportError,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.contracts.adapter_host_v1 import (
    ACCESS_REVIEW_DECISION_COMMAND,
    ADAPTER_HOST_PROTOCOL_VERSION,
    AdapterCapabilityV1,
    AdapterHealthStateV1,
    AdapterHeartbeatV1,
    AdapterProtocolLimitsV1,
    AdapterRegistrationV1,
    AdapterResumePositionV1,
    ChannelCommandV1,
    ChannelInboundMessageV1,
    DeliveryOutcomeV1,
    GatewayDeliveryEventV1,
    encode_adapter_host_message_v1,
)
from assistant_gateway.interactive_apps.base import BaseInteractiveApp
from assistant_gateway.interactive_apps.contracts import (
    INTERACTIVE_APP_PLUGIN_API_VERSION,
    InteractiveAppCapability,
    InteractiveAppDependencyReport,
    InteractiveAppDescriptor,
    InteractiveAppOnboardingMetadata,
    InteractiveAppPackageProvenance,
    InteractiveAppPluginOrigin,
)
from runtime_settings.interactive_app_identifiers import INTERACTIVE_APP_ENTRY_POINT_GROUP
from assistant_gateway.interactive_apps.registry import InteractiveAppRegistry
from id_generation import new_id_suffix
from runtime_settings.interactive_apps import (
    AdapterHostSettings,
    ExternalInteractiveAppSettings,
)
from storage.adapter_host_repository import SqliteAdapterHostRepository


NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
PLUGIN_ID = "builtin.telegram"
ADAPTER_ID = "instance-test:builtin.telegram"
HOST_ID = "example-adapter-host"
CONFIGURATION = {"enabled": True}
RESERVED_VARIANTS = (
    "cli",
    "CLI",
    " cli ",
    "local",
    "LOCAL",
    "website",
    "WEBSITE",
    "web_chat",
    "WEB_CHAT",
)


class _Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


class _RecordingHandler:
    def __init__(self) -> None:
        self.inbound: list[ChannelInboundMessageV1] = []
        self.commands: list[ChannelCommandV1] = []

    async def handle_inbound(
        self, message: ChannelInboundMessageV1
    ) -> tuple[GatewayDeliveryEventV1, ...]:
        self.inbound.append(message)
        return ()

    async def handle_command(
        self, message: ChannelCommandV1
    ) -> tuple[GatewayDeliveryEventV1, ...]:
        self.commands.append(message)
        return ()


def _limits() -> AdapterProtocolLimitsV1:
    return AdapterProtocolLimitsV1(
        max_in_flight_events=4,
        max_payload_bytes=100_000,
        max_attachment_bytes=10_000,
        max_pending_events=16,
        heartbeat_interval_seconds=5,
        acknowledgement_timeout_seconds=30,
        retention_seconds=600,
    )


def _peer(host_id: str = HOST_ID) -> AdapterHostAuthenticatedPeer:
    return AdapterHostAuthenticatedPeer(
        host_id=host_id,
        authentication_mechanism="test",
        credential_fingerprint="a" * 64,
    )


def _telegram_policy(
    tmp_path: Path,
    *,
    channel_names: frozenset[str] = frozenset({"telegram"}),
    plugin_id: str = PLUGIN_ID,
    adapter_instance_id: str = ADAPTER_ID,
) -> AdapterHostPolicy:
    return AdapterHostPolicy(
        gateway_instance_id="instance-test",
        plugins={
            plugin_id: AdapterPluginPolicy(
                plugin_id=plugin_id,
                adapter_instance_id=adapter_instance_id,
                allowed_host_ids=frozenset({HOST_ID}),
                configuration_digest=canonical_configuration_digest(CONFIGURATION),
                plugin_api_version="1",
                channel_names=channel_names,
                capabilities=frozenset(
                    {
                        AdapterCapabilityV1.INBOUND_TEXT,
                        AdapterCapabilityV1.OUTBOUND_TEXT,
                        AdapterCapabilityV1.NATIVE_COMMANDS,
                    }
                ),
            )
        },
        limits=_limits(),
        lease_seconds=30,
        upload_ticket_ttl_seconds=60,
        upload_dir=tmp_path / "uploads",
    )


def _service(
    tmp_path: Path,
    *,
    handler: Any = None,
    policy: AdapterHostPolicy | None = None,
    repository: SqliteAdapterHostRepository | None = None,
) -> tuple[AdapterHostApplicationService, SqliteAdapterHostRepository, _Clock]:
    repo = repository or SqliteAdapterHostRepository(str(tmp_path / "adapter_host.db"))
    clock = _Clock()
    service = AdapterHostApplicationService(
        repo,
        policy or _telegram_policy(tmp_path),
        request_handler=handler,
        clock=clock,
    )
    return service, repo, clock


def _registration(
    *,
    registration_id: str = "reg-telegram-1",
    channel_names: tuple[str, ...] = ("telegram",),
) -> AdapterRegistrationV1:
    return AdapterRegistrationV1(
        protocol_version=ADAPTER_HOST_PROTOCOL_VERSION,
        message_type="adapter.registration.v1",
        registration_id=registration_id,
        idempotency_key=f"idem-{registration_id}",
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        plugin_api_version="1",
        implementation_version="1",
        configuration_digest=canonical_configuration_digest(CONFIGURATION),
        channel_names=channel_names,
        capabilities=(
            AdapterCapabilityV1.INBOUND_TEXT,
            AdapterCapabilityV1.OUTBOUND_TEXT,
            AdapterCapabilityV1.NATIVE_COMMANDS,
        ),
        supported_limits=_limits(),
        resume=AdapterResumePositionV1(),
        registered_at_utc=NOW,
    )


def _inbound(
    epoch: str,
    *,
    channel_name: str,
    position: int = 1,
    idem: str = "inbound-idem-1",
    bypass_pydantic: bool = False,
) -> ChannelInboundMessageV1:
    fields: dict[str, Any] = {
        "protocol_version": ADAPTER_HOST_PROTOCOL_VERSION,
        "message_type": "channel.inbound.v1",
        "request_id": f"req-in-{position}-{idem}",
        "idempotency_key": idem,
        "plugin_id": PLUGIN_ID,
        "adapter_instance_id": ADAPTER_ID,
        "session_epoch": epoch,
        "stream_position": position,
        "channel_name": channel_name,
        "external_user_id": "100200300",
        "chat_id": "chat-1",
        "text": "hello from hosted adapter",
        "received_at_utc": NOW,
    }
    if bypass_pydantic:
        return ChannelInboundMessageV1.model_construct(**fields)
    return ChannelInboundMessageV1(**fields)


def _command(
    epoch: str,
    *,
    channel_name: str,
    command_name: str = "interactive.raw",
    arguments: dict[str, Any] | None = None,
    position: int = 1,
    idem: str = "cmd-idem-1",
    bypass_pydantic: bool = False,
) -> ChannelCommandV1:
    fields: dict[str, Any] = {
        "protocol_version": ADAPTER_HOST_PROTOCOL_VERSION,
        "message_type": "channel.command.v1",
        "request_id": f"req-cmd-{position}-{idem}",
        "idempotency_key": idem,
        "plugin_id": PLUGIN_ID,
        "adapter_instance_id": ADAPTER_ID,
        "session_epoch": epoch,
        "stream_position": position,
        "channel_name": channel_name,
        "external_user_id": "100200300",
        "chat_id": "chat-1",
        "command_name": command_name,
        "arguments": arguments if arguments is not None else {"raw_text": "/help"},
        "received_at_utc": NOW,
    }
    if bypass_pydantic:
        return ChannelCommandV1.model_construct(**fields)
    return ChannelCommandV1(**fields)


class _DummyInteractiveApp(BaseInteractiveApp):
    def __init__(self, channel_name: str) -> None:
        self.channel_name = channel_name

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def deliver_event(self, event: Any) -> None:
        del event
        return None


def _optional_plugin_config_and_registry(
    tmp_path: Path, *, channel_name: str
) -> tuple[GatewayInstanceConfig, InteractiveAppRegistry]:
    plugin_id = "example.reserved"
    distribution = "acme-ua-reserved"
    config = GatewayInstanceConfig.create(
        instance_name="instance-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
    )
    raw = config.model_dump(mode="python")
    raw["interactive_apps"]["adapter_host"]["enabled"] = True
    raw["interactive_apps"]["plugins"]["builtin.internal_website"]["settings"]["enabled"] = False
    raw["interactive_apps"]["plugins"][plugin_id] = {
        "distribution": distribution,
        "execution": "adapter_host",
        "settings": {"enabled": True},
    }
    validated = GatewayInstanceConfig.model_validate(raw)

    registry = InteractiveAppRegistry(allowed_optional_plugins={plugin_id: distribution})
    descriptor = InteractiveAppDescriptor(
        plugin_id=plugin_id,
        channel_name=channel_name,
        display_name="Reserved Claim Plugin",
        plugin_api_version=INTERACTIVE_APP_PLUGIN_API_VERSION,
        implementation_version="1",
        capabilities=frozenset({InteractiveAppCapability.INBOUND_TEXT}),
        configuration_model=ExternalInteractiveAppSettings,
        dependency_probe=lambda _cfg: InteractiveAppDependencyReport(available=True),
        factory=lambda _ctx: _DummyInteractiveApp(channel_name),
        onboarding=InteractiveAppOnboardingMetadata(summary="Test plugin", setup_order=99),
    )
    registry.register_optional(
        descriptor,
        provenance=InteractiveAppPackageProvenance(
            origin=InteractiveAppPluginOrigin.PYTHON_ENTRY_POINT,
            distribution_name=distribution,
            entry_point_group=INTERACTIVE_APP_ENTRY_POINT_GROUP,
            entry_point_name=plugin_id,
        ),
    )
    return validated, registry


# --- A1: accept_request rejects forged / cross-channel inbound messages and commands ---


@pytest.mark.parametrize(
    ("channel_name", "bypass_pydantic"),
    [
        ("cli", False),
        ("CLI", False),
        (" cli ", False),
        (" cli ", True),
        ("local", False),
        ("website", False),
        ("web_chat", False),
        ("discord", False),
        ("TELEGRAM", False),
        (" telegram ", True),
    ],
)
def test_accept_request_refuses_reserved_and_cross_channel_messages_before_inbox(
    tmp_path: Path, channel_name: str, bypass_pydantic: bool
) -> None:
    handler = _RecordingHandler()
    service, repository, _clock = _service(tmp_path, handler=handler)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    inbound = _inbound(
        accepted.session_epoch,
        channel_name=channel_name,
        idem="idem-in-spoof",
        bypass_pydantic=bypass_pydantic,
    )
    with pytest.raises(AdapterHostServiceError) as inbound_exc:
        service.accept_request(_peer(), inbound)
    assert inbound_exc.value.http_status == 403
    assert inbound_exc.value.error_code == "channel_not_allowed"

    command = _command(
        accepted.session_epoch,
        channel_name=channel_name,
        idem="idem-cmd-spoof",
        bypass_pydantic=bypass_pydantic,
    )
    with pytest.raises(AdapterHostServiceError) as cmd_exc:
        service.accept_request(_peer(), command)
    assert cmd_exc.value.http_status == 403
    assert cmd_exc.value.error_code == "channel_not_allowed"

    review_command = _command(
        accepted.session_epoch,
        channel_name=channel_name,
        command_name=ACCESS_REVIEW_DECISION_COMMAND,
        arguments={"request_id": "access_req_1", "choice": "approve"},
        idem="idem-review-spoof",
        bypass_pydantic=bypass_pydantic,
    )
    with pytest.raises(AdapterHostServiceError) as review_exc:
        service.accept_request(_peer(), review_command)
    assert review_exc.value.http_status == 403
    assert review_exc.value.error_code == "channel_not_allowed"

    # Nothing was admitted to the inbox and the handler was never called.
    assert repository.list_inbox_for_recovery(limit=10) == []
    reg = repository.get_registration(PLUGIN_ID, ADAPTER_ID)
    assert reg is not None and reg.last_inbound_position == 0
    assert handler.inbound == []
    assert handler.commands == []


@pytest.mark.asyncio
async def test_http_transport_returns_403_for_cli_and_cross_channel_spoofing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_env = "TEST_CHANNEL_BINDING_TOKEN"
    token = "t" * 48
    monkeypatch.setenv(token_env, token)
    socket_path = f"/tmp/ua-adapter-cb-{new_id_suffix()}.sock"
    settings = AdapterHostSettings(
        enabled=True,
        host_id=HOST_ID,
        allowed_host_ids=[HOST_ID],
        token_env_var=token_env,
        unix_socket_path=socket_path,
        upload_dir="uploads",
        client_state_path="client.db",
        limits=_limits().model_dump(mode="json"),
    )
    handler = _RecordingHandler()
    service, repository, _clock = _service(tmp_path, handler=handler)
    server = AdapterHostServer(service, settings, instance_root=tmp_path)
    client = AdapterHostClient(settings, instance_root=tmp_path)
    await server.start()
    await client.start()
    headers = {
        HOST_ID_HEADER: HOST_ID,
        AUTHORIZATION_HEADER: f"Bearer {token}",
    }
    try:
        registration = await client.register(_registration())
        assert registration.session_epoch

        # Send raw wire JSON over the Unix socket so literal unstripped whitespace
        # (" cli ") reaches the server and we assert the exact HTTP 403 status code.
        async with ClientSession(connector=UnixConnector(path=socket_path)) as raw_http:
            for index, bad_channel in enumerate(("cli", "CLI", " cli ", "discord"), start=1):
                inbound_payload = {
                    "protocol_version": ADAPTER_HOST_PROTOCOL_VERSION,
                    "message_type": "channel.inbound.v1",
                    "request_id": f"req-raw-in-{index}",
                    "idempotency_key": f"raw-in-{index}",
                    "plugin_id": PLUGIN_ID,
                    "adapter_instance_id": ADAPTER_ID,
                    "session_epoch": registration.session_epoch,
                    "stream_position": index,
                    "channel_name": bad_channel,
                    "external_user_id": "100200300",
                    "chat_id": "chat-1",
                    "text": "hello from spoofed wire payload",
                    "received_at_utc": NOW.isoformat(),
                }
                async with raw_http.post(
                    "http://localhost/v1/adapter-host/requests",
                    headers=headers,
                    json=inbound_payload,
                ) as response:
                    assert response.status == 403
                    body = await response.json()
                    assert body["error_code"] == "channel_not_allowed"

                command_payload = {
                    "protocol_version": ADAPTER_HOST_PROTOCOL_VERSION,
                    "message_type": "channel.command.v1",
                    "request_id": f"req-raw-cmd-{index}",
                    "idempotency_key": f"raw-cmd-{index}",
                    "plugin_id": PLUGIN_ID,
                    "adapter_instance_id": ADAPTER_ID,
                    "session_epoch": registration.session_epoch,
                    "stream_position": index,
                    "channel_name": bad_channel,
                    "external_user_id": "100200300",
                    "chat_id": "chat-1",
                    "command_name": "interactive.raw",
                    "arguments": {"raw_text": "/help"},
                    "received_at_utc": NOW.isoformat(),
                }
                async with raw_http.post(
                    "http://localhost/v1/adapter-host/requests",
                    headers=headers,
                    json=command_payload,
                ) as response:
                    assert response.status == 403
                    body = await response.json()
                    assert body["error_code"] == "channel_not_allowed"

            # Reserved-prefix current_session_key on an allowed channel is also refused with HTTP 403.
            for index, bad_key in enumerate(("cli:instance-test", " cli:instance-test "), start=1):
                smuggled_payload = {
                    "protocol_version": ADAPTER_HOST_PROTOCOL_VERSION,
                    "message_type": "channel.command.v1",
                    "request_id": f"req-raw-smuggle-{index}",
                    "idempotency_key": f"raw-smuggle-{index}",
                    "plugin_id": PLUGIN_ID,
                    "adapter_instance_id": ADAPTER_ID,
                    "session_epoch": registration.session_epoch,
                    "stream_position": index,
                    "channel_name": "telegram",
                    "external_user_id": "100200300",
                    "chat_id": "chat-1",
                    "command_name": "interactive.raw",
                    "arguments": {
                        "raw_text": "/stop session",
                        "current_session_key": bad_key,
                    },
                    "received_at_utc": NOW.isoformat(),
                }
                async with raw_http.post(
                    "http://localhost/v1/adapter-host/requests",
                    headers=headers,
                    json=smuggled_payload,
                ) as response:
                    assert response.status == 403
                    body = await response.json()
                    assert body["error_code"] == "session_key_not_allowed"

        assert repository.list_inbox_for_recovery(limit=10) == []
        assert handler.inbound == []
        assert handler.commands == []

        # Legitimate registered-channel request still succeeds immediately after rejections.
        ok_in = await client.submit(
            _inbound(registration.session_epoch, channel_name="telegram", position=1, idem="ok-1")
        )
        assert ok_in.status == "accepted"
        ok_cmd = await client.submit(
            _command(registration.session_epoch, channel_name="telegram", position=2, idem="ok-2")
        )
        assert ok_cmd.status == "accepted"
        for _ in range(50):
            if len(handler.inbound) == 1 and len(handler.commands) == 1:
                break
            await asyncio.sleep(0.02)
        assert len(handler.inbound) == 1
        assert len(handler.commands) == 1
    finally:
        await client.close()
        await server.stop()


def test_accept_request_rejects_channel_before_duplicate_lookup(tmp_path: Path) -> None:
    service, repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    # Seed an existing inbox record with the same idempotency key (e.g. from a legitimate request).
    ok = service.accept_request(
        _peer(),
        _inbound(accepted.session_epoch, channel_name="telegram", position=1, idem="shared-idem"),
    )
    assert ok.status == "accepted"

    # Re-sending with the same idempotency key but a forged channel_name must fail with 403,
    # NOT return DUPLICATE from the prior admission.
    with pytest.raises(AdapterHostServiceError) as exc:
        service.accept_request(
            _peer(),
            _inbound(accepted.session_epoch, channel_name="cli", position=2, idem="shared-idem"),
        )
    assert exc.value.http_status == 403
    assert exc.value.error_code == "channel_not_allowed"


def test_accept_request_fails_closed_on_corrupt_or_reserved_stored_channel_names_json(
    tmp_path: Path,
) -> None:
    service, repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    reg = repository.get_registration(PLUGIN_ID, ADAPTER_ID)
    assert reg is not None

    for bad_json in ("not-json", "{}", "[]", '["cli"]', '["CLI"]', "[123]"):
        repository.save_registration(
            type(reg)(**{**reg.__dict__, "channel_names_json": bad_json})
        )
        with pytest.raises(AdapterHostServiceError) as exc:
            service.accept_request(
                _peer(),
                _inbound(accepted.session_epoch, channel_name="telegram", position=1, idem="c-1"),
            )
        assert exc.value.http_status == 403
        assert exc.value.error_code == "channel_not_allowed"


def test_accept_request_enforces_current_policy_after_restart_even_with_live_lease(
    tmp_path: Path,
) -> None:
    # C01: if policy narrows channels or removes plugin across restart, accept_request refuses.
    repo = SqliteAdapterHostRepository(str(tmp_path / "adapter_host.db"))
    first_service, _repo, _clock = _service(
        tmp_path,
        policy=_telegram_policy(tmp_path, channel_names=frozenset({"telegram", "signal"})),
        repository=repo,
    )
    accepted = first_service.register(
        _peer(), _registration(channel_names=("telegram", "signal"))
    )
    assert accepted.session_epoch

    narrowed_service, _repo, _clock = _service(
        tmp_path,
        policy=_telegram_policy(tmp_path, channel_names=frozenset({"telegram"})),
        repository=repo,
    )
    with pytest.raises(AdapterHostServiceError) as narrowed_exc:
        narrowed_service.accept_request(
            _peer(),
            _inbound(accepted.session_epoch, channel_name="signal", position=1, idem="sig-1"),
        )
    assert narrowed_exc.value.http_status == 403
    assert narrowed_exc.value.error_code == "channel_not_allowed"

    removed_policy = AdapterHostPolicy(
        gateway_instance_id="instance-test",
        plugins={},
        limits=_limits(),
        lease_seconds=30,
        upload_ticket_ttl_seconds=60,
        upload_dir=tmp_path / "uploads",
    )
    removed_service, _repo, _clock = _service(
        tmp_path, policy=removed_policy, repository=repo
    )
    with pytest.raises(AdapterHostServiceError) as removed_exc:
        removed_service.accept_request(
            _peer(),
            _inbound(accepted.session_epoch, channel_name="telegram", position=1, idem="tg-1"),
        )
    assert removed_exc.value.http_status == 403
    assert removed_exc.value.error_code == "plugin_not_allowlisted"


# --- A2: configuring or registering a hosted adapter claiming reserved local channels fails closed ---


@pytest.mark.parametrize("reserved", RESERVED_VARIANTS)
def test_adapter_plugin_policy_rejects_reserved_channels(reserved: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        AdapterPluginPolicy(
            plugin_id="example.reserved",
            adapter_instance_id="instance-test:example.reserved",
            allowed_host_ids=frozenset({HOST_ID}),
            configuration_digest=canonical_configuration_digest(CONFIGURATION),
            plugin_api_version="1",
            channel_names=frozenset({reserved}),
            capabilities=frozenset({AdapterCapabilityV1.INBOUND_TEXT}),
        )


@pytest.mark.parametrize("reserved", ("cli", "CLI", "local", "website", "web_chat"))
def test_composition_and_remote_host_reject_optional_plugin_claiming_reserved_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reserved: str
) -> None:
    monkeypatch.setenv("ADAPTER_HOST_AUTH_TOKEN", "k" * 48)
    config, registry = _optional_plugin_config_and_registry(tmp_path, channel_name=reserved)

    with pytest.raises(ValueError, match="reserved"):
        build_adapter_host_policy(config, registry)

    with pytest.raises(ValueError, match="reserved"):
        build_python_adapter_host_runtime(config, registry=registry)


@pytest.mark.parametrize("reserved", RESERVED_VARIANTS)
def test_hosted_adapter_spec_rejects_reserved_channels(reserved: str) -> None:
    async def _deliver(_event: GatewayDeliveryEventV1) -> AdapterDeliveryResult:
        return AdapterDeliveryResult(outcome=DeliveryOutcomeV1.DELIVERED)

    with pytest.raises(ValueError, match="reserved"):
        HostedAdapterSpec(
            plugin_id="example.reserved",
            adapter_instance_id="instance-test:example.reserved",
            plugin_api_version="1",
            implementation_version="1",
            channel_names=(reserved,),
            capabilities=(AdapterCapabilityV1.INBOUND_TEXT,),
            configuration=CONFIGURATION,
            deliver_event=_deliver,
        )


@pytest.mark.parametrize("reserved", ("cli", "CLI", " cli ", "local", "website", "web_chat"))
def test_register_refuses_reserved_local_channel_fail_closed(
    tmp_path: Path, reserved: str
) -> None:
    service, repository, _clock = _service(tmp_path)
    request = _registration(registration_id=f"reg-{reserved.strip()}", channel_names=(reserved,))
    with pytest.raises(AdapterHostServiceError) as exc:
        service.register(_peer(), request)
    assert exc.value.http_status == 403
    assert exc.value.error_code == "reserved_channel_not_allowed"
    assert repository.get_registration(PLUGIN_ID, ADAPTER_ID) is None


# --- Recovery (_process_record), outbound (enqueue_event), and client runtime.submit ---


@pytest.mark.asyncio
async def test_recovery_process_record_fails_closed_for_pre_existing_cli_inbox_row(
    tmp_path: Path,
) -> None:
    handler = _RecordingHandler()
    service, repository, _clock = _service(tmp_path, handler=handler)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    forged = _inbound(accepted.session_epoch, channel_name="cli", position=1, idem="recovered-cli")
    record = AdapterInboxRecord(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=forged.idempotency_key,
        request_id=forged.request_id,
        stream_position=1,
        message_type=forged.message_type,
        payload_json=json.dumps(encode_adapter_host_message_v1(forged), sort_keys=True),
        correlation_id="corr-recovered-cli",
        admission_json="{}",
        status="accepted",
        result_json=None,
        error_code=None,
        detail=None,
        created_at_utc=NOW.isoformat(),
        updated_at_utc=NOW.isoformat(),
    )
    repository.admit_inbox(record, expected_previous_position=0)

    await service._process_record(record)

    assert handler.inbound == []
    stored = repository.get_inbox_by_idempotency(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=forged.idempotency_key,
    )
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error_code == "channel_not_allowed"


@pytest.mark.asyncio
async def test_recovery_process_record_fails_closed_on_missing_policy_or_payload_mismatch(
    tmp_path: Path,
) -> None:
    # C01: missing plugin policy, missing registration, or payload plugin/instance mismatch.
    handler = _RecordingHandler()
    repo = SqliteAdapterHostRepository(str(tmp_path / "adapter_host.db"))
    service, _repo, _clock = _service(tmp_path, handler=handler, repository=repo)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    mismatched_payload = _inbound(
        accepted.session_epoch, channel_name="telegram", position=1, idem="mismatch-1"
    ).model_copy(update={"plugin_id": "builtin.discord"})
    mismatch_record = AdapterInboxRecord(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=mismatched_payload.idempotency_key,
        request_id=mismatched_payload.request_id,
        stream_position=1,
        message_type=mismatched_payload.message_type,
        payload_json=json.dumps(encode_adapter_host_message_v1(mismatched_payload), sort_keys=True),
        correlation_id="corr-mismatch",
        admission_json="{}",
        status="accepted",
        result_json=None,
        error_code=None,
        detail=None,
        created_at_utc=NOW.isoformat(),
        updated_at_utc=NOW.isoformat(),
    )
    repo.admit_inbox(mismatch_record, expected_previous_position=0)
    await service._process_record(mismatch_record)
    stored_mismatch = repo.get_inbox_by_idempotency(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=mismatched_payload.idempotency_key,
    )
    assert stored_mismatch is not None
    assert stored_mismatch.status == "failed"
    assert stored_mismatch.error_code == "adapter_instance_not_allowed"

    # Removed plugin policy across restart fails closed with plugin_not_allowlisted.
    valid_payload = _inbound(
        accepted.session_epoch, channel_name="telegram", position=2, idem="removed-policy-1"
    )
    removed_record = AdapterInboxRecord(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=valid_payload.idempotency_key,
        request_id=valid_payload.request_id,
        stream_position=2,
        message_type=valid_payload.message_type,
        payload_json=json.dumps(encode_adapter_host_message_v1(valid_payload), sort_keys=True),
        correlation_id="corr-removed",
        admission_json="{}",
        status="accepted",
        result_json=None,
        error_code=None,
        detail=None,
        created_at_utc=NOW.isoformat(),
        updated_at_utc=NOW.isoformat(),
    )
    repo.admit_inbox(removed_record, expected_previous_position=1)
    empty_policy = AdapterHostPolicy(
        gateway_instance_id="instance-test",
        plugins={},
        limits=_limits(),
        lease_seconds=30,
        upload_ticket_ttl_seconds=60,
        upload_dir=tmp_path / "uploads",
    )
    removed_service, _repo, _clock = _service(
        tmp_path, handler=handler, policy=empty_policy, repository=repo
    )
    await removed_service._process_record(removed_record)
    stored_removed = repo.get_inbox_by_idempotency(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=valid_payload.idempotency_key,
    )
    assert stored_removed is not None
    assert stored_removed.status == "failed"
    assert stored_removed.error_code == "plugin_not_allowlisted"
    assert handler.inbound == []


@pytest.mark.asyncio
async def test_enqueue_event_refuses_reserved_and_cross_channel_deliveries(
    tmp_path: Path,
) -> None:
    service, _repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    for bad_channel in ("cli", "CLI", "website", "discord"):
        event = GatewayDeliveryEventV1(
            protocol_version=ADAPTER_HOST_PROTOCOL_VERSION,
            message_type="gateway.delivery.v1",
            event_id=f"evt-{bad_channel}",
            idempotency_key=f"evt-idem-{bad_channel}",
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=accepted.session_epoch,
            stream_position=1,
            channel_name=bad_channel,
            chat_id="chat-1",
            session_key="session-1",
            text="should not enqueue",
            emitted_at_utc=NOW,
        )
        with pytest.raises(AdapterHostServiceError) as exc:
            await service.enqueue_event(event)
        assert exc.value.http_status == 403
        assert exc.value.error_code == "channel_not_allowed"


@pytest.mark.asyncio
async def test_client_runtime_submit_rejects_mismatched_channel_before_local_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # C03: a buggy plugin submitting an unregistered/reserved channel fails before local queue.
    monkeypatch.setenv("ADAPTER_HOST_AUTH_TOKEN", "c" * 48)
    settings = AdapterHostSettings(
        enabled=True,
        host_id=HOST_ID,
        allowed_host_ids=[HOST_ID],
        upload_dir="uploads",
        client_state_path="client.db",
        limits=_limits().model_dump(mode="json"),
    )
    state = AdapterHostClientStateStore(tmp_path / "client.db")

    async def _deliver(_event: GatewayDeliveryEventV1) -> AdapterDeliveryResult:
        return AdapterDeliveryResult(outcome=DeliveryOutcomeV1.DELIVERED)

    runtime = AdapterHostRuntime(
        SimpleNamespace(),  # type: ignore[arg-type]
        state,
        settings,
        (
            HostedAdapterSpec(
                plugin_id=PLUGIN_ID,
                adapter_instance_id=ADAPTER_ID,
                plugin_api_version="1",
                implementation_version="1",
                channel_names=("telegram",),
                capabilities=(AdapterCapabilityV1.INBOUND_TEXT,),
                configuration=CONFIGURATION,
                deliver_event=_deliver,
            ),
        ),
    )

    for bad_channel in ("cli", "discord"):
        with pytest.raises(AdapterHostTransportError) as exc:
            await runtime.submit(
                _inbound("pending", channel_name=bad_channel, idem=f"client-{bad_channel}")
            )
        assert exc.value.error_code == "channel_not_allowed"
        assert exc.value.retryable is False

    assert state.pending_inbound(plugin_id=PLUGIN_ID, adapter_instance_id=ADAPTER_ID) == []


# --- A3: GatewayAdapterRequestHandler defense in depth & current_session_key smuggling ---


class _StubGatewayApplication:
    """Minimal GatewayApplication test double recording every application call."""

    def __init__(
        self,
        *,
        active_sessions: dict[tuple[str, str, str, str | None], GatewaySession] | None = None,
    ) -> None:
        self.active_sessions = active_sessions or {}
        self.resolve_calls: list[dict[str, Any]] = []
        self.send_calls: list[dict[str, Any]] = []
        self.command_calls: list[dict[str, Any]] = []
        self.review_calls: list[AccessReviewDecisionRequestV1] = []

    def resolve_session(
        self,
        *,
        session_key: str | None = None,
        channel_name: str | None = None,
        user_id: str | None = None,
        chat_id: str | None = None,
        thread_id: str | None = None,
        canonical_user_id: str | None = None,
    ) -> GatewaySession:
        self.resolve_calls.append(
            {
                "session_key": session_key,
                "channel_name": channel_name,
                "user_id": user_id,
                "chat_id": chat_id,
                "thread_id": thread_id,
            }
        )
        route = (channel_name or "", user_id or "", chat_id or "", thread_id)
        if route in self.active_sessions:
            return self.active_sessions[route]
        return GatewaySession(
            session_key=session_key or "session_tg_resolved",
            conversation_id="conv_tg_1",
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
        )

    def get_active_session(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: str | None = None,
    ) -> GatewaySession | None:
        return self.active_sessions.get((channel_name, user_id, chat_id, thread_id))

    def is_task_progress_status_request(
        self, _text: str, _attachments: Any = None
    ) -> bool:
        return False

    async def waiting_question_id(self, _session_key: str) -> str | None:
        return None

    async def send_user_message(
        self,
        text: str,
        *,
        session_key: str | None = None,
        channel_name: str | None = None,
        user_id: str | None = None,
        chat_id: str | None = None,
        thread_id: str | None = None,
        original_message_id: str | None = None,
        attachments: Any = None,
        replied_message: Any = None,
        private_chat: bool = False,
    ) -> GatewayApplicationResponse:
        self.send_calls.append(
            {
                "private_chat": private_chat,
                "text": text,
                "session_key": session_key,
                "channel_name": channel_name,
                "user_id": user_id,
                "chat_id": chat_id,
                "thread_id": thread_id,
                "original_message_id": original_message_id,
                "attachments": attachments,
                "replied_message": replied_message,
            }
        )
        return GatewayApplicationResponse(
            text=f"reply:{text}",
            conversation_id="conv_tg_1",
            correlation_id="corr_tg_1",
        )

    async def execute_interactive_command(self, **kwargs: Any) -> GatewayCommandResult:
        self.command_calls.append(kwargs)
        return GatewayCommandResult(
            handled=True,
            session_key=kwargs.get("current_session_key") or "session_tg_active",
            text=f"cmd:{kwargs['raw_text']}",
        )

    async def decide_access_review(
        self, request: AccessReviewDecisionRequestV1
    ) -> AccessReviewDecisionResultV1:
        self.review_calls.append(request)
        return AccessReviewDecisionResultV1(
            outcome=AccessReviewOutcome.DECIDED,
            text="Allowed by Example User.",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("channel_name", "bypass_pydantic"),
    [
        ("cli", False),
        ("CLI", False),
        (" cli ", False),
        (" cli ", True),
        ("local", False),
        ("website", False),
        ("web_chat", False),
        (" telegram ", True),
    ],
)
async def test_handler_refuses_reserved_channels_even_without_service(
    channel_name: str, bypass_pydantic: bool
) -> None:
    app = _StubGatewayApplication()
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: None,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )

    with pytest.raises(AdapterHostServiceError) as in_exc:
        await handler.handle_inbound(
            _inbound("epoch-1", channel_name=channel_name, bypass_pydantic=bypass_pydantic)
        )
    assert in_exc.value.http_status == 403
    assert in_exc.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as cmd_exc:
        await handler.handle_command(
            _command("epoch-1", channel_name=channel_name, bypass_pydantic=bypass_pydantic)
        )
    assert cmd_exc.value.http_status == 403
    assert cmd_exc.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as review_exc:
        await handler.handle_command(
            _command(
                "epoch-1",
                channel_name=channel_name,
                command_name=ACCESS_REVIEW_DECISION_COMMAND,
                arguments={"request_id": "access_req_1", "choice": "approve"},
                bypass_pydantic=bypass_pydantic,
            )
        )
    assert review_exc.value.http_status == 403
    assert review_exc.value.error_code == "channel_not_allowed"

    assert app.resolve_calls == []
    assert app.send_calls == []
    assert app.command_calls == []
    assert app.review_calls == []


@pytest.mark.asyncio
async def test_handler_enforces_registered_channel_when_service_is_bound(
    tmp_path: Path,
) -> None:
    service, _repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch
    app = _StubGatewayApplication()
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: service,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )

    with pytest.raises(AdapterHostServiceError) as in_exc:
        await handler.handle_inbound(
            _inbound(accepted.session_epoch, channel_name="discord")
        )
    assert in_exc.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as cmd_exc:
        await handler.handle_command(
            _command(accepted.session_epoch, channel_name="discord")
        )
    assert cmd_exc.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as review_exc:
        await handler.handle_command(
            _command(
                accepted.session_epoch,
                channel_name="discord",
                command_name=ACCESS_REVIEW_DECISION_COMMAND,
                arguments={"request_id": "access_req_1", "choice": "approve"},
            )
        )
    assert review_exc.value.error_code == "channel_not_allowed"

    assert app.resolve_calls == []
    assert app.send_calls == []
    assert app.command_calls == []
    assert app.review_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("smuggled_key", "bypass_pydantic"),
    [
        ("cli", False),
        ("cli:instance-test", False),
        ("CLI:instance-test", False),
        (" cli:instance-test ", False),
        (" cli:instance-test ", True),
        ("local:default", False),
        ("website:web-chat:browser-1", False),
        ("web_chat:session-1", False),
        ("default", False),
        ("session_discord_other", False),
        ("session_tg_other_chat", False),
        (" session_tg_active ", True),
        (123, False),
        (["session_tg_active"], False),
    ],
)
async def test_handler_rejects_cli_and_cross_channel_current_session_key_smuggling(
    tmp_path: Path, smuggled_key: Any, bypass_pydantic: bool
) -> None:
    service, _repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    tg_session = GatewaySession(
        session_key="session_tg_active",
        conversation_id="conv_tg_active",
        channel_name="telegram",
        user_id="100200300",
        chat_id="chat-1",
    )
    app = _StubGatewayApplication(
        active_sessions={("telegram", "100200300", "chat-1", None): tg_session}
    )
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: service,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )

    with pytest.raises(AdapterHostServiceError) as exc:
        await handler.handle_command(
            _command(
                accepted.session_epoch,
                channel_name="telegram",
                arguments={
                    "raw_text": "/stop session",
                    "current_session_key": smuggled_key,
                },
                bypass_pydantic=bypass_pydantic,
            )
        )
    assert exc.value.http_status == 403
    assert exc.value.error_code == "session_key_not_allowed"

    assert app.command_calls == []


@pytest.mark.asyncio
async def test_handler_requires_exact_channel_match_on_active_session_and_fails_closed_without_lookup() -> None:
    # C02: active.channel_name must match message.channel_name exactly (not case-insensitively).
    mismatched_case_session = GatewaySession(
        session_key="session_tg_active",
        conversation_id="conv_tg_active",
        channel_name="TELEGRAM",
        user_id="100200300",
        chat_id="chat-1",
    )
    app = _StubGatewayApplication(
        active_sessions={("telegram", "100200300", "chat-1", None): mismatched_case_session}
    )
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: None,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )
    with pytest.raises(AdapterHostServiceError) as case_exc:
        await handler.handle_command(
            _command(
                "epoch-1",
                channel_name="telegram",
                arguments={
                    "raw_text": "/stop session",
                    "current_session_key": "session_tg_active",
                },
            )
        )
    assert case_exc.value.http_status == 403
    assert case_exc.value.error_code == "session_key_not_allowed"
    assert app.command_calls == []

    # Minimal stub without get_active_session fails closed when non-empty key is given.
    minimal_calls: list[dict[str, Any]] = []

    class _MinimalApp:
        async def execute_interactive_command(self, **kwargs: Any) -> GatewayCommandResult:
            minimal_calls.append(kwargs)
            return GatewayCommandResult(handled=False, session_key=None, text=None)

    minimal_handler = GatewayAdapterRequestHandler(
        _MinimalApp(),  # type: ignore[arg-type]
        lambda: None,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )
    with pytest.raises(AdapterHostServiceError) as minimal_exc:
        await minimal_handler.handle_command(
            _command(
                "epoch-1",
                channel_name="telegram",
                arguments={
                    "raw_text": "/stop session",
                    "current_session_key": "session_tg_active",
                },
            )
        )
    assert minimal_exc.value.http_status == 403
    assert minimal_exc.value.error_code == "session_key_not_allowed"
    assert minimal_calls == []


@pytest.mark.asyncio
async def test_handler_rejects_invalid_access_review_argument_values() -> None:
    app = _StubGatewayApplication()
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: None,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )
    for bad_args in (
        {"request_id": "", "choice": "approve"},
        {"request_id": "access_req_1", "choice": "   "},
        {"request_id": 42, "choice": "approve"},
        {"request_id": "access_req_1", "choice": None},
    ):
        with pytest.raises(ValueError):
            await handler.handle_command(
                _command(
                    "epoch-1",
                    channel_name="telegram",
                    command_name=ACCESS_REVIEW_DECISION_COMMAND,
                    arguments=bad_args,
                )
            )
    assert app.review_calls == []


@pytest.mark.asyncio
async def test_handler_allows_legitimate_registered_channel_inbound_commands_and_reviews(
    tmp_path: Path,
) -> None:
    service, _repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    tg_session = GatewaySession(
        session_key="session_tg_active",
        conversation_id="conv_tg_active",
        channel_name="telegram",
        user_id="100200300",
        chat_id="chat-1",
    )
    app = _StubGatewayApplication(
        active_sessions={("telegram", "100200300", "chat-1", None): tg_session}
    )
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: service,
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )

    # 1. Legitimate inbound message
    in_deliveries = await handler.handle_inbound(
        _inbound(accepted.session_epoch, channel_name="telegram", idem="legit-in")
    )
    assert len(in_deliveries) == 1
    assert in_deliveries[0].channel_name == "telegram"
    assert in_deliveries[0].text == "reply:hello from hosted adapter"

    # 2. Legitimate interactive.raw with empty current_session_key (built-in adapter behavior)
    cmd_empty = await handler.handle_command(
        _command(
            accepted.session_epoch,
            channel_name="telegram",
            arguments={"raw_text": "/help", "current_session_key": ""},
            idem="legit-cmd-empty",
        )
    )
    assert len(cmd_empty) == 1
    assert cmd_empty[0].channel_name == "telegram"
    assert app.command_calls[-1]["current_session_key"] is None

    # 3. Legitimate interactive.raw with matching active session key for this route
    cmd_active = await handler.handle_command(
        _command(
            accepted.session_epoch,
            channel_name="telegram",
            arguments={"raw_text": "/stop", "current_session_key": "session_tg_active"},
            idem="legit-cmd-active",
        )
    )
    assert len(cmd_active) == 1
    assert app.command_calls[-1]["current_session_key"] == "session_tg_active"

    # 4. Legitimate access.review_decision on registered channel
    review_deliveries = await handler.handle_command(
        _command(
            accepted.session_epoch,
            channel_name="telegram",
            command_name=ACCESS_REVIEW_DECISION_COMMAND,
            arguments={"request_id": "access_req_1", "choice": "approve"},
            idem="legit-review",
        )
    )
    assert len(review_deliveries) == 1
    assert review_deliveries[0].channel_name == "telegram"
    assert review_deliveries[0].text == "Allowed by Example User."
    assert len(app.review_calls) == 1
    assert app.review_calls[0].channel_name == "telegram"


# --- F1: outbox delivery channel/policy validation, active policy checks on session/heartbeat, outbox_corruption ---


def _heartbeat(epoch: str, *, idem: str = "hb-1") -> AdapterHeartbeatV1:
    return AdapterHeartbeatV1(
        protocol_version=ADAPTER_HOST_PROTOCOL_VERSION,
        message_type="adapter.heartbeat.v1",
        heartbeat_id=f"hb-{idem}",
        idempotency_key=idem,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        session_epoch=epoch,
        state=AdapterHealthStateV1.READY,
        observed_at_utc=NOW,
    )


def _delivery_event(
    epoch: str,
    *,
    channel_name: str,
    plugin_id: str = PLUGIN_ID,
    adapter_instance_id: str = ADAPTER_ID,
    event_id: str = "evt-1",
    idem: str = "evt-idem-1",
) -> GatewayDeliveryEventV1:
    return GatewayDeliveryEventV1(
        protocol_version=ADAPTER_HOST_PROTOCOL_VERSION,
        message_type="gateway.delivery.v1",
        event_id=event_id,
        idempotency_key=idem,
        plugin_id=plugin_id,
        adapter_instance_id=adapter_instance_id,
        session_epoch=epoch,
        stream_position=1,
        channel_name=channel_name,
        session_key="session-1",
        chat_id="chat-1",
        text="response text",
        emitted_at_utc=NOW,
    )


@pytest.mark.parametrize("bad_channel", ("cli", "CLI", "local", "website", "web_chat", "discord"))
def test_list_events_refuses_pre_upgrade_reserved_and_cross_channel_outbox_rows(
    tmp_path: Path, bad_channel: str
) -> None:
    service, repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    forged_event = _delivery_event(
        accepted.session_epoch,
        channel_name=bad_channel,
        event_id=f"evt-{bad_channel}",
        idem=f"idem-{bad_channel}",
    )
    repository.enqueue_outbox(
        event_id=forged_event.event_id,
        idempotency_key=forged_event.idempotency_key,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        payload_json=json.dumps(encode_adapter_host_message_v1(forged_event), sort_keys=True),
        max_pending_events=10,
    )

    with pytest.raises(AdapterHostServiceError) as exc:
        service.list_events(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=accepted.session_epoch,
            after_position=0,
            limit=10,
        )
    assert exc.value.http_status == 403
    assert exc.value.error_code == "channel_not_allowed"


def test_list_events_refuses_mismatched_plugin_or_corrupt_outbox_rows(
    tmp_path: Path,
) -> None:
    # Mismatched plugin_id / adapter_instance_id in persisted payload -> 403 adapter_instance_not_allowed
    service_a, repo_a, _ = _service(tmp_path / "mismatch")
    accepted_a = service_a.register(_peer(), _registration())
    assert accepted_a.session_epoch
    mismatched_event = _delivery_event(
        accepted_a.session_epoch,
        channel_name="telegram",
        plugin_id="builtin.other",
        adapter_instance_id="instance-test:builtin.other",
    )
    repo_a.enqueue_outbox(
        event_id=mismatched_event.event_id,
        idempotency_key=mismatched_event.idempotency_key,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        payload_json=json.dumps(encode_adapter_host_message_v1(mismatched_event), sort_keys=True),
        max_pending_events=10,
    )
    with pytest.raises(AdapterHostServiceError) as mismatch_exc:
        service_a.list_events(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=accepted_a.session_epoch,
            after_position=0,
            limit=10,
        )
    assert mismatch_exc.value.http_status == 403
    assert mismatch_exc.value.error_code == "adapter_instance_not_allowed"

    # Corrupt JSON, invalid contract JSON, and non-delivery contract message -> 500 outbox_corruption
    bad_payloads = (
        ("not-json", "corrupt_json"),
        ("[]", "non_object_json"),
        (json.dumps({"message_type": "gateway.delivery.v1"}), "invalid_contract"),
        (
            json.dumps(
                encode_adapter_host_message_v1(
                    _inbound(accepted_a.session_epoch, channel_name="telegram")
                ),
                sort_keys=True,
            ),
            "non_delivery_message",
        ),
    )
    for payload_json, label in bad_payloads:
        sub_dir = tmp_path / label
        service_b, repo_b, _ = _service(sub_dir)
        accepted_b = service_b.register(_peer(), _registration())
        assert accepted_b.session_epoch
        repo_b.enqueue_outbox(
            event_id=f"evt-{label}",
            idempotency_key=f"idem-{label}",
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            payload_json=payload_json,
            max_pending_events=10,
        )
        with pytest.raises(AdapterHostServiceError) as corrupt_exc:
            service_b.list_events(
                _peer(),
                plugin_id=PLUGIN_ID,
                adapter_instance_id=ADAPTER_ID,
                session_epoch=accepted_b.session_epoch,
                after_position=0,
                limit=10,
            )
        assert corrupt_exc.value.http_status == 500
        assert corrupt_exc.value.error_code == "outbox_corruption"


@pytest.mark.asyncio
async def test_heartbeat_list_events_and_downloads_fail_closed_when_policy_removed_or_narrowed(
    tmp_path: Path,
) -> None:
    repo = SqliteAdapterHostRepository(str(tmp_path / "adapter_host.db"))
    first_service, _repo, _clock = _service(
        tmp_path,
        policy=_telegram_policy(tmp_path, channel_names=frozenset({"telegram", "signal"})),
        repository=repo,
    )
    accepted = first_service.register(
        _peer(), _registration(channel_names=("telegram", "signal"))
    )
    assert accepted.session_epoch

    staged = first_service.stage_outbound_attachment(
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        payload=b"attachment-bytes",
        filename="note.txt",
        content_type="text/plain",
        kind="document",
    )
    signal_event = _delivery_event(
        accepted.session_epoch,
        channel_name="signal",
        event_id="evt-signal-1",
        idem="idem-signal-1",
    )
    await first_service.enqueue_event(signal_event)

    # 1. Policy narrows channels from {"telegram", "signal"} to {"telegram"} across restart:
    # existing registration cannot renew lease, poll events, or read outbound attachments.
    narrowed_service, _repo, _clock = _service(
        tmp_path,
        policy=_telegram_policy(tmp_path, channel_names=frozenset({"telegram"})),
        repository=repo,
    )
    with pytest.raises(AdapterHostServiceError) as hb_narrowed:
        narrowed_service.heartbeat(_peer(), _heartbeat(accepted.session_epoch, idem="hb-narrowed"))
    assert hb_narrowed.value.http_status == 403
    assert hb_narrowed.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as ev_narrowed:
        narrowed_service.list_events(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=accepted.session_epoch,
            after_position=0,
            limit=10,
        )
    assert ev_narrowed.value.http_status == 403
    assert ev_narrowed.value.error_code == "channel_not_allowed"

    with pytest.raises(AdapterHostServiceError) as dl_narrowed:
        narrowed_service.read_outbound_attachment(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=accepted.session_epoch,
            object_id=staged.attachment_id,
        )
    assert dl_narrowed.value.http_status == 403
    assert dl_narrowed.value.error_code == "channel_not_allowed"

    # Even after re-registering under narrowed ("telegram",) policy, the previously queued
    # "signal" outbox event is still refused on list_events().
    reregistered = narrowed_service.register(
        _peer(), _registration(registration_id="reg-narrowed-2", channel_names=("telegram",))
    )
    assert reregistered.session_epoch
    with pytest.raises(AdapterHostServiceError) as ev_post_rereg:
        narrowed_service.list_events(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=reregistered.session_epoch,
            after_position=0,
            limit=10,
        )
    assert ev_post_rereg.value.http_status == 403
    assert ev_post_rereg.value.error_code == "channel_not_allowed"

    # 2. Policy removes plugin completely across restart:
    # heartbeat(), list_events(), and read_outbound_attachment() all fail closed with 403.
    removed_policy = AdapterHostPolicy(
        gateway_instance_id="instance-test",
        plugins={},
        limits=_limits(),
        lease_seconds=30,
        upload_ticket_ttl_seconds=60,
        upload_dir=tmp_path / "uploads",
    )
    removed_service, _repo, _clock = _service(tmp_path, policy=removed_policy, repository=repo)
    with pytest.raises(AdapterHostServiceError) as hb_removed:
        removed_service.heartbeat(_peer(), _heartbeat(reregistered.session_epoch, idem="hb-removed"))
    assert hb_removed.value.http_status == 403
    assert hb_removed.value.error_code == "plugin_not_allowlisted"

    with pytest.raises(AdapterHostServiceError) as ev_removed:
        removed_service.list_events(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=reregistered.session_epoch,
            after_position=0,
            limit=10,
        )
    assert ev_removed.value.http_status == 403
    assert ev_removed.value.error_code == "plugin_not_allowlisted"

    with pytest.raises(AdapterHostServiceError) as dl_removed:
        removed_service.read_outbound_attachment(
            _peer(),
            plugin_id=PLUGIN_ID,
            adapter_instance_id=ADAPTER_ID,
            session_epoch=reregistered.session_epoch,
            object_id=staged.attachment_id,
        )
    assert dl_removed.value.http_status == 403
    assert dl_removed.value.error_code == "plugin_not_allowlisted"

    # 3. Policy changes adapter_instance_id for the plugin: heartbeat fails closed with 403.
    changed_instance_policy = AdapterHostPolicy(
        gateway_instance_id="instance-test",
        plugins={
            PLUGIN_ID: AdapterPluginPolicy(
                plugin_id=PLUGIN_ID,
                adapter_instance_id="instance-test:builtin.telegram:v2",
                allowed_host_ids=frozenset({HOST_ID}),
                configuration_digest=canonical_configuration_digest(CONFIGURATION),
                plugin_api_version="1",
                channel_names=frozenset({"telegram"}),
                capabilities=frozenset({AdapterCapabilityV1.INBOUND_TEXT}),
            )
        },
        limits=_limits(),
        lease_seconds=30,
        upload_ticket_ttl_seconds=60,
        upload_dir=tmp_path / "uploads",
    )
    changed_service, _repo, _clock = _service(
        tmp_path, policy=changed_instance_policy, repository=repo
    )
    with pytest.raises(AdapterHostServiceError) as hb_changed:
        changed_service.heartbeat(_peer(), _heartbeat(reregistered.session_epoch, idem="hb-changed"))
    assert hb_changed.value.http_status == 403
    assert hb_changed.value.error_code == "adapter_instance_not_allowed"


# --- F2: idempotent register() retry validates persisted channel_names_json and configuration_digest ---


def test_idempotent_register_retry_fails_closed_on_corrupt_stale_or_mismatched_registration(
    tmp_path: Path,
) -> None:
    service, repository, _clock = _service(tmp_path)
    request = _registration(registration_id="reg-idempotent-1")
    accepted = service.register(_peer(), request)
    assert accepted.session_epoch

    # Matching persisted row still retries idempotently and returns the same epoch.
    retried = service.register(_peer(), request)
    assert retried.accepted is True
    assert retried.session_epoch == accepted.session_epoch

    reg = repository.get_registration(PLUGIN_ID, ADAPTER_ID)
    assert reg is not None

    for bad_channels_json in ("not-json", '["cli"]', '["telegram", "signal"]'):
        repository.save_registration(
            type(reg)(**{**reg.__dict__, "channel_names_json": bad_channels_json})
        )
        with pytest.raises(AdapterHostServiceError) as exc:
            service.register(_peer(), request)
        assert exc.value.http_status == 403
        assert exc.value.error_code == "channel_not_allowed"

    # Valid channels but mismatched stored configuration_digest also fails closed.
    repository.save_registration(
        type(reg)(
            **{
                **reg.__dict__,
                "channel_names_json": '["telegram"]',
                "configuration_digest": "0" * 64,
            }
        )
    )
    with pytest.raises(AdapterHostServiceError) as digest_exc:
        service.register(_peer(), request)
    assert digest_exc.value.http_status == 403
    assert digest_exc.value.error_code == "configuration_digest_mismatch"


# --- F3: early session_key validation at accept_request and structured refusal in _process_record ---


@pytest.mark.parametrize(
    ("bad_key", "bypass_pydantic"),
    [
        ("cli", False),
        ("cli:instance-test", False),
        ("CLI:instance-test", False),
        ("local:default", False),
        ("website:web-chat:1", False),
        ("web_chat:session-1", False),
        (" session_tg_active ", True),
        (123, False),
    ],
)
def test_accept_request_refuses_reserved_and_malformed_current_session_key_before_admission(
    tmp_path: Path, bad_key: Any, bypass_pydantic: bool
) -> None:
    service, repository, _clock = _service(tmp_path)
    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    with pytest.raises(AdapterHostServiceError) as exc:
        service.accept_request(
            _peer(),
            _command(
                accepted.session_epoch,
                channel_name="telegram",
                arguments={"raw_text": "/stop", "current_session_key": bad_key},
                bypass_pydantic=bypass_pydantic,
            ),
        )
    assert exc.value.http_status == 403
    assert exc.value.error_code == "session_key_not_allowed"
    assert repository.list_inbox_for_recovery(limit=10) == []


@pytest.mark.asyncio
async def test_process_record_persists_session_key_not_allowed_from_gateway_handler(
    tmp_path: Path,
) -> None:
    tg_session = GatewaySession(
        session_key="session_tg_active",
        conversation_id="conv_tg_active",
        channel_name="telegram",
        user_id="100200300",
        chat_id="chat-1",
    )
    app = _StubGatewayApplication(
        active_sessions={("telegram", "100200300", "chat-1", None): tg_session}
    )
    service_ref: list[AdapterHostApplicationService | None] = [None]
    handler = GatewayAdapterRequestHandler(
        app,  # type: ignore[arg-type]
        lambda: service_ref[0],
        attachments=SimpleNamespace(),  # type: ignore[arg-type]
    )
    service, repository, _clock = _service(tmp_path, handler=handler)
    service_ref[0] = service

    accepted = service.register(_peer(), _registration())
    assert accepted.session_epoch

    # Cross-channel non-reserved session key passes syntax check at accept_request()
    # and is refused by GatewayAdapterRequestHandler against the route's active session.
    cmd = _command(
        accepted.session_epoch,
        channel_name="telegram",
        arguments={
            "raw_text": "/stop session",
            "current_session_key": "session_discord_other",
        },
        position=1,
        idem="cross-channel-session-1",
    )
    admitted = service.accept_request(_peer(), cmd)
    assert admitted.status == "accepted"

    record = repository.get_inbox_by_idempotency(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=cmd.idempotency_key,
    )
    assert record is not None

    await service._process_record(record)

    assert app.command_calls == []
    updated = repository.get_inbox_by_idempotency(
        authenticated_host_id=HOST_ID,
        plugin_id=PLUGIN_ID,
        adapter_instance_id=ADAPTER_ID,
        registration_epoch=accepted.session_epoch,
        idempotency_key=cmd.idempotency_key,
    )
    assert updated is not None
    assert updated.status == "failed"
    assert updated.error_code == "session_key_not_allowed"
