"""Channel binding and reserved local-channel enforcement for hosted adapters."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_gateway.adapter_host.client_state import AdapterHostClientStateStore
from assistant_gateway.adapter_host.composition import build_adapter_host_policy
from assistant_gateway.adapter_host.domain import AdapterInboxRecord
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
    AdapterHostClient,
    AdapterHostServer,
    AdapterHostTransportError,
)
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.contracts.adapter_host_v1 import (
    ACCESS_REVIEW_DECISION_COMMAND,
    ADAPTER_HOST_PROTOCOL_VERSION,
    AdapterCapabilityV1,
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
from assistant_gateway.interactive_apps.identifiers import INTERACTIVE_APP_ENTRY_POINT_GROUP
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
    monkeypatch.setenv(token_env, "t" * 48)
    settings = AdapterHostSettings(
        enabled=True,
        host_id=HOST_ID,
        allowed_host_ids=[HOST_ID],
        token_env_var=token_env,
        unix_socket_path=f"/tmp/ua-adapter-cb-{new_id_suffix()}.sock",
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
    try:
        registration = await client.register(_registration())
        assert registration.session_epoch

        for bad_channel in ("cli", "CLI", " cli ", "discord"):
            with pytest.raises(AdapterHostTransportError) as in_err:
                await client.submit(
                    _inbound(
                        registration.session_epoch,
                        channel_name=bad_channel,
                        idem=f"in-{bad_channel.strip()}",
                    )
                )
            assert in_err.value.error_code == "channel_not_allowed"

            with pytest.raises(AdapterHostTransportError) as cmd_err:
                await client.submit(
                    _command(
                        registration.session_epoch,
                        channel_name=bad_channel,
                        idem=f"cmd-{bad_channel.strip()}",
                    )
                )
            assert cmd_err.value.error_code == "channel_not_allowed"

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
    ) -> GatewayApplicationResponse:
        self.send_calls.append(
            {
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

    with pytest.raises(ValueError):
        await handler.handle_inbound(
            _inbound("epoch-1", channel_name=channel_name, bypass_pydantic=bypass_pydantic)
        )
    with pytest.raises(ValueError):
        await handler.handle_command(
            _command("epoch-1", channel_name=channel_name, bypass_pydantic=bypass_pydantic)
        )
    with pytest.raises(ValueError):
        await handler.handle_command(
            _command(
                "epoch-1",
                channel_name=channel_name,
                command_name=ACCESS_REVIEW_DECISION_COMMAND,
                arguments={"request_id": "access_req_1", "choice": "approve"},
                bypass_pydantic=bypass_pydantic,
            )
        )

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

    with pytest.raises(ValueError):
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
    with pytest.raises(ValueError):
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
    with pytest.raises(ValueError):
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
