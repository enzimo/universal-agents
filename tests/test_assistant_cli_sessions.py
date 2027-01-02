from __future__ import annotations

import asyncio
import io
import os
import re
from types import SimpleNamespace
from unittest.mock import sentinel
from urllib.request import urlopen

from aiohttp.test_utils import TestServer
import pytest
import yaml

from assistant_cli import (
    GatewayOnboardingSeed,
    _handle_local_session_command as _handle_application_session_command,
    _onboard,
    _run_gateway_services,
    _run_secure_tool_broker_service,
    build_parser,
)
from assistant_gateway.onboarding_engine import (
    OnboardingTemplate,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.application.interactive_commands import (
    GatewayCommandRequest,
    GatewayCommandService,
    GatewayCommandSettings,
)
from assistant_gateway.application.account_links import GatewayAccountLinks
from assistant_gateway.application.broker_sign_in import GatewayBrokerSignIns
from assistant_gateway.application.commands import (
    AccessCommandHandler,
    AccountSharingCommandHandler,
    AccountLinkCommandHandler,
    AuthenticationCommandHandler,
    IdentityCommandHandler,
    MemoryTopicCommandHandler,
    TeamExportCommandHandler,
)
from assistant_gateway.application.manager_control_command_service import (
    GatewayManagerControlCommandService,
)
from assistant_gateway.application.message_submission_command_service import (
    GatewayMessageSubmissionCommandService,
)
from assistant_gateway.command_composition import build_gateway_command_application
from assistant_gateway.http_secure_broker import HttpGatewaySecureBroker
from assistant_gateway.application.session_command_service import (
    GatewaySessionCommandService,
)
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.runtime_ports import SystemGatewayClock
from secure_tool_broker.service import SecureToolBrokerService
from access_control.caller_tokens import CALLER_GATEWAY
from tests.broker_access_support import BROKER_ROOT, caller_token, open_gate
from tests.application_test_doubles import RecordingLinkResults, application_from


class FakeGateway:
    def __init__(self, state_store: GatewayStateStore):
        self.state_store = state_store
        self.session_repository = state_store.session_repository
        self.request_repository = state_store.request_repository
        self.started_sessions: list[str] = []
        self.sent_user_messages: list[dict] = []
        self.config = SimpleNamespace(
            internal_website_base_url="http://127.0.0.1:18500",
            network=SimpleNamespace(public_origin="http://127.0.0.1"),
            interactive_apps=SimpleNamespace(
                internal_website=SimpleNamespace(enabled=True, public_port=18500),
            ),
        )

    @property
    def command_application(self) -> GatewayCommandService:
        if isinstance(self.config, GatewayInstanceConfig):
            return build_gateway_command_application(
                config=self.config,
                operations=self,
                session_repository=self.session_repository,
                request_repository=self.request_repository,
                private_authorizer=_AllowPrivateAccess(),
                operational_controls=self,
                link_results=RecordingLinkResults(),
            )
        secure_broker = HttpGatewaySecureBroker(
            internal_base_url=None,
            public_base_url=None,
            token=None,
        )
        return GatewayCommandService(
            settings=GatewayCommandSettings(
                docs_base_url=(
                    os.getenv("INTERNAL_WEBSITE_BASE_URL", "").strip()
                    or self.config.internal_website_base_url
                ).rstrip("/"),
            ),
            authentication_commands=AuthenticationCommandHandler(
                identity=self,
                secure_broker=secure_broker,
                team_id="",
            ),
            account_link_commands=AccountLinkCommandHandler(
                identity=self,
                account_links=GatewayAccountLinks(
                    broker=secure_broker,
                    team_id="",
                    clock=SystemGatewayClock(),
                ),
                sign_ins=GatewayBrokerSignIns(secure_broker=secure_broker, team_id=""),
                link_results=RecordingLinkResults(),
            ),
            account_sharing_commands=AccountSharingCommandHandler(identity=self, sharing=_NoAccountSharing()),
            access_commands=AccessCommandHandler(identity=self, access=_AccessControlOff()),
            identity_commands=IdentityCommandHandler(self),
            memory_topic_commands=MemoryTopicCommandHandler(self),
            message_submission_commands=GatewayMessageSubmissionCommandService(self),
            manager_control_commands=GatewayManagerControlCommandService(self),
            team_export_commands=TeamExportCommandHandler(identity=self, secure_broker=secure_broker, team_id=""),
            session_commands=GatewaySessionCommandService(
                sessions=self.session_repository,
                requests=self.request_repository,
                actors=self,
                lifecycle=self,
                authorizer=_AllowPrivateAccess(),
                team_id="",
            ),
        )

    def canonical_user_id_for_context(self, **_context) -> str | None:
        user_config = getattr(self.config, "user", None)
        return str(getattr(user_config, "canonical_user_id", "") or "") or None

    def gateway_users_enabled(self) -> bool:
        users = getattr(getattr(self.config, "gateway", None), "users", None)
        return bool(getattr(users, "enabled", False))

    def resolve_session(self, *, session_key=None, **context):
        if session_key:
            session = self.session_repository.get_session(session_key)
            return session or SimpleNamespace(session_key=session_key)
        return self.start_new_session(**context)

    def requester_timezone_for_context(self, **_context) -> str:
        return "UTC"

    def start_new_session(
        self,
        *,
        channel_name=None,
        user_id=None,
        chat_id=None,
        thread_id=None,
        canonical_user_id=None,
    ):
        session = self.state_store.create_session(
            session_key="session_new",
            conversation_id="conversation_id_new",
            manager_agent_id="manager_1",
            channel_name=channel_name,
            user_id=user_id,
            chat_id=chat_id,
            thread_id=thread_id,
            owner_canonical_user_id=canonical_user_id,
        )
        self.started_sessions.append(session.session_key)
        return session

    async def send_user_message(self, text: str, **kwargs):
        self.sent_user_messages.append({"text": text, **kwargs})
        return SimpleNamespace(
            text="Tour started.",
            conversation_id=kwargs.get("conversation_id") or "conversation_id_tour",
            correlation_id="corr_tour",
            task_id="task_tour",
            attachments=(),
        )

    def switch_session_conversation(
        self,
        *,
        session_key: str,
        conversation_id: str,
        last_task_id: str | None,
    ):
        self.session_repository.upsert_session(
            session_key=session_key,
            conversation_id=conversation_id,
            last_task_id=last_task_id,
            manager_agent_id=None,
        )
        return self.session_repository.get_session(session_key)


class _AllowPrivateAccess:
    def can_access(self, **_request: object) -> bool:
        return True


class _AccessControlOff:
    """The /access port with authorization off: only the help answers."""

    def authorization_enabled(self) -> bool:
        return False


class _NoAccountSharing:
    """The /accounts port; these session tests never run /accounts."""

    def overview(self, *, person_id: str, roles: tuple[str, ...]) -> str:
        raise AssertionError("/accounts is not part of these tests")

    def change(self, *, subject: str, shared: bool, person_id: str, roles: tuple[str, ...]) -> str:
        raise AssertionError("/accounts is not part of these tests")

    def setup(self, *, person_id: str, roles: tuple[str, ...]) -> str:
        raise AssertionError("/setup is not part of these tests")


def _assert_owned_broker_payload(
    payload: dict, gateway: FakeGateway, **expected: object
) -> None:
    assert payload.get("context") == {
        "canonical_user_id": gateway.config.user.canonical_user_id,
        "team_id": gateway.config.manager.team_id,
        "principal_type": "user",
    }
    assert {
        key: value for key, value in payload.items() if key != "context"
    } == expected


async def handle_interactive_session_command(*, gateway, **request):
    result = await gateway.command_application.execute(GatewayCommandRequest(**request))
    return result.handled, result.session_key, result.text


async def _handle_local_session_command(*, gateway=None, application=None, **request):
    """Keep legacy-shaped CLI fixtures behind the typed application boundary."""

    resolved_application = application
    if resolved_application is None:
        resolved_application = application_from(
            gateway,
            command_application=gateway.command_application,
        )
    return await _handle_application_session_command(
        application=resolved_application,
        **request,
    )


class _FakeTtyStream(io.StringIO):
    def isatty(self) -> bool:
        return True


def _clear_onboarding_runtime_env(monkeypatch):
    for key in (
        "POSTGRES_DSN",
        "POSTGRES_DSN_FILE",
        "NATS_URL",
        "NATS_SERVERS",
        "NATS_USER",
        "NATS_USER_FILE",
        "NATS_PASSWORD",
        "NATS_PASSWORD_FILE",
        "NATS_CREDENTIALS_FILE",
        "LIVE_TEST_POSTGRES_DSN",
        "TASK_HISTORY_DB_PATH",
        "PYTHON_ENVS_DIR",
        "SQLITE_DB_PATH",
        "STORAGE_BACKEND",
        "SECURITY_LAYER_MODE",
        "SECURE_CLI_ENABLED",
        "LLM_STREAM",
        "LLM_REQUEST_TIMEOUT_SECONDS",
        "NETWORK_PUBLIC_ORIGIN",
        "SECURE_TOOL_BROKER_INTERNAL_BASE_URL",
        "SECURE_TOOL_BROKER_PUBLIC_BASE_URL",
        "SECURE_TOOL_BROKER_PUBLIC_PORT",
        "SECURE_TOOL_BROKER_HOST",
        "SECURE_TOOL_BROKER_PORT",
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
        "SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH",
        "USER_DOCS_BIND_HOST",
        "USER_DOCS_BIND_PORT",
        "USER_DOCS_BASE_URL",
        "USER_DOCS_ROOT",
        "USER_DOCS_SKILLS_DIR",
        "WEBSITE_APP_ENABLED",
        "WEBSITE_APP_BIND_HOST",
        "WEBSITE_APP_BIND_PORT",
        "WEBSITE_APP_BASE_URL",
        "WEBSITE_APP_SITES_DIR",
        "INTERNAL_WEBSITE_ENABLED",
        "INTERNAL_WEBSITE_BIND_HOST",
        "INTERNAL_WEBSITE_BIND_PORT",
        "INTERNAL_WEBSITE_PUBLIC_PORT",
        "INTERNAL_WEBSITE_DOCS_ROOT",
        "INTERNAL_WEBSITE_SKILLS_DIR",
        "INTERNAL_WEBSITE_SITES_DIR",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.asyncio
async def test_handle_local_session_command_lists_previews_searches_and_switches(
    tmp_path,
):
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    for idx in range(1, 10):
        session_key = f"session_{idx}"
        conversation_id = f"conv_{idx}"
        store.create_session(
            session_key=session_key,
            session_alias="general" if idx == 1 else None,
            conversation_id=conversation_id,
            manager_agent_id="manager_1",
            channel_name="telegram",
            user_id="user_1",
            chat_id="chat_1",
        )
        store.record_request(
            correlation_id=f"corr_{idx}",
            session_key=session_key,
            request_kind="interactive",
            request_text=f"Request text {idx}",
            conversation_id=conversation_id,
            followup_to_task_id=None,
        )
    gateway = FakeGateway(store)

    handled, current, message = await _handle_local_session_command(
        raw_text="/list_sessions",
        gateway=gateway,
        current_session_key="session_9",
    )
    assert handled is True
    assert current == "session_9"
    assert "Sessions 1-7 of 9:" in message
    assert "1. session_9 *" in message
    assert "7. session_3" in message
    assert "preview=Request text 9" in message
    assert "Use /list_sessions 8-9 for the next page." in message

    handled, current, message = await _handle_local_session_command(
        raw_text="/list_sessions 4-8",
        gateway=gateway,
        current_session_key="session_9",
    )
    assert handled is True
    assert current == "session_9"
    assert "Sessions 4-8 of 9:" in message
    assert "4. session_6" in message
    assert "8. session_2" in message

    handled, current, message = await _handle_local_session_command(
        raw_text="/preview_session general",
        gateway=gateway,
        current_session_key="session_9",
    )
    assert handled is True
    assert current == "session_9"
    assert "Session: session_1" in message
    assert "Alias: general" in message
    assert "Request text 1" in message

    handled, current, message = await _handle_local_session_command(
        raw_text="/search_session general",
        gateway=gateway,
        current_session_key="session_9",
    )
    assert handled is True
    assert current == "session_9"
    assert "session_1" in message
    assert "general" in message

    handled, current, message = await _handle_local_session_command(
        raw_text="/switch_session general",
        gateway=gateway,
        current_session_key="session_9",
        channel_name="telegram",
        user_id="user_1",
        chat_id="chat_1",
    )
    assert handled is True
    assert current == "session_1"
    assert message == "Switched to session: session_1\nActive conversation: conv_1"
    active = store.get_active_session_for_channel(
        channel_name="telegram",
        user_id="user_1",
        chat_id="chat_1",
    )
    assert active is not None
    assert active.session_key == "session_1"

    store.register_conversation_session(
        session_key="session_1",
        conversation_id="conv_extra",
        last_task_id="task_extra",
    )
    store.record_request(
        correlation_id="corr_extra",
        session_key="session_1",
        request_kind="interactive",
        request_text="Extra conversation request",
        conversation_id="conv_extra",
        followup_to_task_id="task_extra",
    )

    handled, current, message = await _handle_local_session_command(
        raw_text="/list_conversations",
        gateway=gateway,
        current_session_key="session_1",
    )
    assert handled is True
    assert current == "session_1"
    assert "Conversations for session_1:" in message
    assert "conv_1 *" in message
    assert "conv_extra" in message

    handled, current, message = await _handle_local_session_command(
        raw_text="/switch_conversation conv_extra",
        gateway=gateway,
        current_session_key="session_1",
    )
    assert handled is True
    assert current == "session_1"
    assert message == "Active conversation: conv_extra"
    assert store.get_session("session_1").conversation_id == "conv_extra"
    assert store.get_session("session_1").last_task_id == "task_extra"

    handled, current, message = await _handle_local_session_command(
        raw_text="/rename_session dev",
        gateway=gateway,
        current_session_key="session_1",
    )
    assert handled is True
    assert current == "session_1"
    assert message == "Session session_1 aliased as: dev"
    assert store.get_session_by_alias("dev") is not None

    handled, current, message = await _handle_local_session_command(
        raw_text="/rename_session session_2 ops",
        gateway=gateway,
        current_session_key="session_1",
    )
    assert handled is True
    assert current == "session_1"
    assert message == "Session session_2 aliased as: ops"
    assert store.get_session_by_alias("ops") is not None

    handled, current, message = await _handle_local_session_command(
        raw_text="/rename_session session_3 dev",
        gateway=gateway,
        current_session_key="session_1",
    )
    assert handled is True
    assert current == "session_1"
    assert message == "Alias already in use: dev"


@pytest.mark.asyncio
async def test_handle_local_session_auth_command_rejects_legacy_broker_auth_url(
    tmp_path, monkeypatch
):
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = FakeGateway(store)
    gateway.config = GatewayInstanceConfig(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        security_layer={
            "mode": "broker",
            "broker_internal_base_url": "http://127.0.0.1:8766",
            "broker_public_port": 8766,
        },
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-token")

    async def fake_call_broker_json(*, base_url, token, method, path, payload=None):
        return {
            "method": "web",
            "flow_kind": "external_browser",
            "login_url": "http://127.0.0.1:8766/auth/github/raw_legacy_session",
        }

    monkeypatch.setattr(
        "assistant_gateway.http_secure_broker._call_broker_json",
        fake_call_broker_json,
    )

    handled, current, message = await _handle_local_session_command(
        raw_text="/link cli:github web",
        gateway=gateway,
        current_session_key="session_1",
    )

    assert handled is True
    assert current == "session_1"
    assert "older in-memory sign-in address" in message
    assert "Restart the secure tool broker and gateway" in message


@pytest.mark.asyncio
async def test_handle_local_session_auth_command_uses_live_broker_signed_github_web_url(
    tmp_path,
    monkeypatch,
) -> None:
    starts = []

    def fake_start(self, session, payload, logger):
        starts.append(dict(payload))
        session.state.update(
            {
                "status": "pending",
                "external_url": "https://github.com/login/device",
                "user_code": "LIVE-1234",
                "message": "Waiting for GitHub authorization.",
            }
        )

    monkeypatch.setattr(
        "secure_tool_broker.auth_flows.GitHubWebAuthFlow.start", fake_start
    )
    # The gateway process holds its own caller token, derived from the root.
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", caller_token(CALLER_GATEWAY))
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    server = TestServer(service.build_app(), host="127.0.0.1")
    await server.start_server()
    try:
        broker_internal_base_url = str(server.make_url("")).rstrip("/")
        store = GatewayStateStore(str(tmp_path / "gateway.db"))
        gateway = FakeGateway(store)
        gateway.config = GatewayInstanceConfig(
            instance_name="test_instance",
            instance_root=str(tmp_path / "instance"),
            network={"public_origin": broker_internal_base_url},
            security_layer={
                "mode": "broker",
                "broker_internal_base_url": broker_internal_base_url,
                "broker_public_port": None,
            },
        )
        # The gateway and the broker serve the same team (one instance config).
        service._access_gate.team_id = gateway.config.manager.team_id

        handled, current, message = await _handle_local_session_command(
            raw_text="/link cli:github web",
            gateway=gateway,
            current_session_key="session_1",
        )

        assert handled is True
        assert current == "session_1"
        match = re.search(r"https?://\S+/auth/github/\S+", message)
        assert match is not None
        login_url = match.group(0)
        assert "/auth/github/v1." in login_url
        service._auth_sessions.clear()

        def fetch_auth_page() -> str:
            with urlopen(login_url, timeout=10) as response:
                assert response.status == 200
                return response.read().decode("utf-8", errors="replace")

        page_text = await asyncio.to_thread(fetch_auth_page)
    finally:
        await server.close()

    assert "GitHub Browser Auth" in page_text
    assert "LIVE-1234" in page_text
    assert starts == [{"method": "web"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("switched_off", ["enabled", "web_chat_enabled"])
async def test_broker_gets_no_web_chat_origin_when_web_chat_is_off(tmp_path, monkeypatch, switched_off):
    """Without Web Chat nothing legitimate frames a card, so the broker allows no framing."""

    config = GatewayInstanceConfig.create(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
    )
    setattr(config.interactive_apps.internal_website, switched_off, False)
    config_path = config.save()
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-token")
    observed: dict[str, object] = {}

    async def fake_run_secure_tool_broker(*, host, port, token, **authorization):
        observed["web_chat_origin"] = authorization["web_chat_origin"]

    monkeypatch.setattr("assistant_cli.run_secure_tool_broker", fake_run_secure_tool_broker)
    await _run_secure_tool_broker_service(str(config_path))
    assert observed == {"web_chat_origin": None}


@pytest.mark.asyncio
async def test_run_secure_tool_broker_service_cli_overrides_env_and_config_bind_settings(
    tmp_path, monkeypatch
):
    config = GatewayInstanceConfig.create(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
    )
    config.security_layer.mode = "broker"
    config.security_layer.broker_bind_host = "0.0.0.0"
    config.security_layer.broker_bind_port = 8767
    config_path = config.save()
    observed: dict[str, object] = {}
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-token")
    monkeypatch.setenv("SECURE_TOOL_BROKER_HOST", "127.0.0.2")
    monkeypatch.setenv("SECURE_TOOL_BROKER_PORT", "8768")

    async def fake_run_secure_tool_broker(*, host, port, token, **_authorization):
        observed.update({"host": host, "port": port, "token": token})

    monkeypatch.setattr(
        "assistant_cli.run_secure_tool_broker", fake_run_secure_tool_broker
    )

    await _run_secure_tool_broker_service(str(config_path), host="127.0.0.3", port=8769)

    assert observed == {"host": "127.0.0.3", "port": 8769, "token": "test-token"}


def test_onboard_generated_instance_config_omits_transport_credentials_and_postgres_dsn(
    monkeypatch, tmp_path
):
    parser = build_parser()
    args = parser.parse_args(
        [
            "onboard",
            "--instance-name",
            "mybot",
            "--instance-root",
            str(tmp_path / "instance"),
            "--non-interactive",
        ]
    )
    template = OnboardingTemplate(
        team_id="team_default",
        manager_storage_backend="postgres",
        manager_storage_sqlite_path=None,
        manager_storage_postgres_dsn="postgresql://team:topsecret@db.internal:5432/team_runtime",
        timezone="America/Chicago",
        model_provider="litellm",
        model_id="gemini-3.1-flash-lite-preview",
        reasoning_effort="",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "assistant_cli._resolve_onboarding_seed",
        lambda _args: GatewayOnboardingSeed(
            template=template, source_env_file_path=None
        ),
    )

    _onboard(args)

    config_path = tmp_path / "instance" / "instance_config.yaml"
    saved_text = config_path.read_text(encoding="utf-8")
    assert "nats_password:" not in saved_text
    assert "user_token:" not in saved_text
    assert "admin_token:" not in saved_text
    assert "ingest_token:" not in saved_text
    assert "postgresql://team:topsecret@db.internal:5432/team_runtime" not in saved_text
    assert "dsn:" not in saved_text
    env_text = (tmp_path / "instance" / "team.env").read_text(encoding="utf-8")
    assert "NATS_USER=" not in env_text
    assert "NATS_PASSWORD=" not in env_text
    assert (
        "POSTGRES_DSN=postgresql://team:topsecret@db.internal:5432/team_runtime"
        in env_text
    )


def test_onboard_rotates_only_managed_sealbox_root_token_before_user_provisioning(
    monkeypatch, tmp_path
):
    _clear_onboarding_runtime_env(monkeypatch)
    parser = build_parser()
    argv = [
        "onboard",
        "--instance-name",
        "mybot",
        "--instance-root",
        str(tmp_path / "instance"),
        "--security-layer-mode",
        "broker",
        "--non-interactive",
    ]
    monkeypatch.chdir(tmp_path)

    _onboard(parser.parse_args(argv))
    sealbox_dir = tmp_path / "instance" / "broker_credentials" / "sealbox"
    root_token_path = sealbox_dir / "root_token"
    first_token = root_token_path.read_text(encoding="utf-8")

    _onboard(parser.parse_args([*argv, "--rotate-internal-credentials"]))

    assert root_token_path.read_text(encoding="utf-8") != first_token
    assert not (sealbox_dir / "tenants").exists()


def test_instance_config_refuses_removed_single_tenant_sealbox_key_files(tmp_path):
    config = GatewayInstanceConfig.create(
        instance_name="mybot",
        instance_root=str(tmp_path / "instance"),
        team_id="team_303",
        timezone="America/Chicago",
    )
    payload = config.to_yaml_dict()
    payload.setdefault("security_layer", {})["sealbox"] = {
        "root_token_file": "mounted/sealbox-token",
        "legacy_public_key_file": "mounted/sealbox-public.pem",
        "legacy_private_key_file": "mounted/sealbox-private.pem",
    }
    config.config_path.parent.mkdir(parents=True, exist_ok=True)
    config.config_path.write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )

    with pytest.raises(ValueError) as refused:
        GatewayInstanceConfig.load(config.config_path)

    message = str(refused.value)
    assert "security_layer.sealbox.legacy_private_key_file" in message
    assert "security_layer.sealbox.legacy_public_key_file" in message
    assert "has been removed" in message


def test_onboard_preserves_existing_internal_credentials_by_default(
    monkeypatch, tmp_path
):
    parser = build_parser()
    argv = [
        "onboard",
        "--instance-name",
        "mybot",
        "--instance-root",
        str(tmp_path / "instance"),
        "--non-interactive",
    ]
    template = OnboardingTemplate(
        team_id="team_default",
        manager_storage_backend="postgres",
        manager_storage_sqlite_path=None,
        manager_storage_postgres_dsn="postgresql://team:topsecret@db.internal:5432/team_runtime",
        timezone="America/Chicago",
        model_provider="litellm",
        model_id="gemini-3.1-flash-lite-preview",
        reasoning_effort="",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "assistant_cli._resolve_onboarding_seed",
        lambda _args: GatewayOnboardingSeed(
            template=template, source_env_file_path=None
        ),
    )

    _onboard(parser.parse_args(argv))
    env_path = tmp_path / "instance" / "team.env"
    first_env = env_path.read_text(encoding="utf-8")

    _onboard(parser.parse_args(argv))
    second_env = env_path.read_text(encoding="utf-8")

    assert second_env == first_env


@pytest.mark.parametrize("environment_secrets", [False, True])
def test_onboard_rerun_refuses_a_configuration_changed_after_reconciliation_read(
    monkeypatch, tmp_path, environment_secrets
):
    import assistant_cli
    from config_file_updates import ConfigFileConflict

    _clear_onboarding_runtime_env(monkeypatch)
    parser = build_parser()
    instance_root = tmp_path / "instance"
    argv = ["onboard", "--instance-name", "mybot", "--instance-root", str(instance_root), "--non-interactive"]
    if environment_secrets:
        argv.append("--secrets-from-environment")
    template = OnboardingTemplate(
        team_id="team_default", manager_storage_backend="sqlite",
        manager_storage_sqlite_path="data/task_history.db", manager_storage_postgres_dsn=None,
        timezone="UTC", model_provider="litellm", model_id="gemini-3.1-flash-lite-preview", reasoning_effort="",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        assistant_cli, "_resolve_onboarding_seed",
        lambda _args: GatewayOnboardingSeed(template=template, source_env_file_path=None),
    )
    _onboard(parser.parse_args(argv))
    config_path = instance_root / "instance_config.yaml"
    reconcile = assistant_cli._reconcile_existing_onboarding_config

    def reconcile_after_another_writer_saves(existing, proposed, args):
        other = GatewayInstanceConfig.load(config_path)
        other.gateway.request_timeout_seconds = 1234.0
        other.save()
        return reconcile(existing, proposed, args)

    monkeypatch.setattr(assistant_cli, "_reconcile_existing_onboarding_config", reconcile_after_another_writer_saves)
    with pytest.raises(ConfigFileConflict, match="settings file changed"):
        _onboard(parser.parse_args(argv))
    assert GatewayInstanceConfig.load(config_path).gateway.request_timeout_seconds == 1234.0


def test_onboard_base_config_refuses_custom_removed_locations(monkeypatch, tmp_path):
    """Custom control-file locations must be moved by hand before onboarding."""
    from config_loader import CONFIG_SCHEMA_VERSION

    _clear_onboarding_runtime_env(monkeypatch)
    base_config = tmp_path / "config.yaml"
    base_config.write_text(
        f"schema_version: {CONFIG_SCHEMA_VERSION}\n"
        "workspace:\n"
        "  skills_dir: custom-skills\n"
        "  llm_override_path: CUSTOM_OVERRIDES.yaml\n",
        encoding="utf-8",
    )
    args = build_parser().parse_args(
        [
            "onboard",
            "--instance-name",
            "mybot",
            "--base-config",
            str(base_config),
            "--non-interactive",
        ]
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="has been removed") as raised:
        _onboard(args)

    assert "workspace.skills_dir" in str(raised.value)
    assert "workspace.llm_override_path" in str(raised.value)
    assert not (tmp_path / "instances" / "mybot" / "instance_config.yaml").exists()


@pytest.mark.asyncio
async def test_run_gateway_services_exits_with_code_1_after_cleanup_when_nats_closes_for_good(
    monkeypatch, caplog
):
    """A gateway whose NATS connection closes for good stops and exits 1 so the supervisor restarts it."""

    events: list[str] = []
    handlers: list = []
    waiting_for_stop = asyncio.Event()
    config_fixture = SimpleNamespace(
        assistant=SimpleNamespace(manager_transition_notices_enabled=False),
        manager=SimpleNamespace(manager_agent_id="manager_1"),
        interactive_apps=SimpleNamespace(adapter_host=SimpleNamespace(enabled=False)),
    )

    real_event_cls = asyncio.Event

    class _ObservedStopEvent(real_event_cls):
        async def wait(self) -> bool:
            events.append("stop_event.wait")
            waiting_for_stop.set()
            return await super().wait()

    def for_gateway_service(config, *, on_unexpected_close):
        handlers.append(on_unexpected_close)
        return sentinel.gateway_service_runtime

    class FakeGateway:
        def __init__(self, config, output_sink, manager_runtime):
            assert manager_runtime is sentinel.gateway_service_runtime
            self.application = sentinel.application

        async def connect(self):
            events.append("gateway.connect")

        async def close(self):
            events.append("gateway.close")

    class FakeAppManager:
        def __init__(self, loaded_config, application, output_sink, include_apps):
            self.registry = sentinel.registry
            self.has_enabled_apps = False

        async def stop(self):
            events.append("app.stop")

    monkeypatch.setattr("assistant_cli._load_gateway_instance_config", lambda *args, **kwargs: config_fixture)
    monkeypatch.setattr("assistant_cli._use_gateway_broker_token", lambda: None)
    monkeypatch.setattr("assistant_cli._consume_headless_startup_notices", lambda: [])
    monkeypatch.setattr("assistant_cli.NatsGatewayManagerRuntime.for_gateway_service", for_gateway_service)
    monkeypatch.setattr("assistant_cli.UserGateway", FakeGateway)
    monkeypatch.setattr("assistant_cli.InteractiveAppManager", FakeAppManager)
    monkeypatch.setattr("assistant_cli.asyncio.Event", _ObservedStopEvent)
    # The forced-exit watchdog would call os._exit in the test process after the grace.
    monkeypatch.setattr("assistant_cli.DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS", 0.0)

    async def _fire_close_after_wait() -> None:
        await asyncio.wait_for(waiting_for_stop.wait(), timeout=5.0)
        handlers[0](RuntimeError("nats: 'Authorization Violation'"))

    trigger = asyncio.create_task(_fire_close_after_wait())
    try:
        with pytest.raises(SystemExit) as exited:
            await _run_gateway_services("instance_config.yaml", env_path=None, include_apps=None, disable_apps=True)
    finally:
        await trigger

    assert exited.value.code == 1
    assert events == ["gateway.connect", "stop_event.wait", "app.stop", "gateway.close"]
    assert "event=gateway_nats_close" in caplog.text
    assert "Authorization Violation" in caplog.text
