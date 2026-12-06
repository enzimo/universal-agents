from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant_gateway.application.commands import (
    AuthenticationCommandHandler,
    AuthenticationCommandRequest,
    GatewayActorContext,
    IdentityCommandHandler,
    IdentityCommandRequest,
    ManagerControlCommandRequest,
    SessionCommandResult,
)
from assistant_gateway.application.manager_control_command_service import (
    GatewayManagerControlCommandService,
)
from assistant_gateway.application.website_application import (
    WebHostedMCPServerListV1,
    WebMCPConnectionListV1,
    WebMCPLifecycleResultV1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMAND_ROOT = REPO_ROOT / "assistant_gateway" / "application" / "commands"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(str(node.module or ""))
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    return imported


def test_gateway_application_layer_does_not_import_the_transport() -> None:
    """Application code reaches the NATS adapter only through its ports; the gateway's runtime
    passes the transport's reconnecting refusal on as ports.GatewayMessageServerReconnecting.
    (knowledge_pages' protocol 1 blob helpers are a separate, existing dependency.)"""

    adapter_layer = ("custom_transport.base", "custom_transport.nats", "custom_transport.unexpected_close")
    violations = [
        (path.name, imported)
        for path in sorted((REPO_ROOT / "assistant_gateway/application").rglob("*.py"))
        for imported in _imported_modules(path)
        if imported.startswith(adapter_layer)
    ]
    assert violations == []


class _SessionCommands:
    def __init__(self) -> None:
        self.requests = []

    async def execute(self, request):
        self.requests.append(request)
        return SessionCommandResult("session_selected", "sessions-rendered")


class _AccountLinkCommands:
    def __init__(self) -> None:
        self.requests = []

    async def execute(self, request):
        self.requests.append(request)
        return "account-link-rendered"


class _MessageSubmissionOperations:
    def __init__(self) -> None:
        self.resolved = []
        self.submitted = []

    def canonical_user_id_for_context(self, **_context):
        return "usr_resolved"

    def resolve_session(self, **request):
        self.resolved.append(request)
        return SimpleNamespace(session_key="session_tour")

    async def send_user_message(self, text, **request):
        self.submitted.append({"text": text, **request})
        return SimpleNamespace(text="Tour started.")


class _ManagerControlOperations:
    def __init__(self) -> None:
        self.stop_requests = []

    async def list_objectives(self, **_kwargs):
        return [
            SimpleNamespace(
                objective_id="objective_1",
                record_digest="a" * 64,
                title="Test Objective",
                desired_outcome="Verify exact command routing.",
                status="active",
                horizon="finite",
                priority="normal",
                updated_at="2026-08-24T12:00:00Z",
            )
        ]

    async def stop(self, request):
        self.stop_requests.append(request)
        if request.action == "list_objectives":
            return SimpleNamespace(
                text="Objectives listed.",
                raw_envelope=SimpleNamespace(
                    msg_content=SimpleNamespace(
                        action="list_objectives",
                        scope="objective",
                        objectives=[
                            SimpleNamespace(
                                objective_id="objective_1",
                                record_digest="a" * 64,
                                title="Test Objective",
                                desired_outcome="Verify exact command routing.",
                                status="active",
                                horizon="finite",
                                priority="normal",
                                updated_at="2026-08-24T12:00:00Z",
                            )
                        ],
                    )
                ),
            )
        return SimpleNamespace(text="Stopped active task.")


@pytest.mark.asyncio
async def test_manager_control_command_parses_exact_stop_and_objective_scopes() -> None:
    operations = _ManagerControlOperations()
    service = GatewayManagerControlCommandService(operations)  # type: ignore[arg-type]
    actor = GatewayActorContext(canonical_user_id="usr_alice")

    for command in (
        "/stop task task_1",
        "/stop conversation",
        "/stop session",
        "/stop all",
        "/pause objective objective_1",
        "/resume objective objective_1",
    ):
        await service.execute(
            ManagerControlCommandRequest(
                command=command,
                current_session_key="session_active",
                actor=actor,
            )
        )

    parsed = [
        request
        for request in operations.stop_requests
        if request.action != "list_objectives"
    ]
    assert [request.action for request in parsed] == [
        "cancel",
        "cancel",
        "cancel",
        "cancel",
        "pause_objective",
        "resume_objective",
    ]
    assert [request.scope for request in parsed] == [
        "task",
        "conversation",
        "session",
        "user",
        "objective",
        "objective",
    ]
    assert parsed[0].target_task_id == "task_1"
    assert parsed[-1].target_objective_id == "objective_1"
    assert parsed[-1].expected_objective_digest == "a" * 64


@pytest.mark.asyncio
async def test_mcp_command_uses_current_exact_digest_and_authenticated_context() -> None:
    class _MCPControls:
        def __init__(self) -> None:
            self.requests = []

        def list_web_chat_mcp_connections(self, _request):
            return WebMCPConnectionListV1.model_validate(
                {
                    "connections": [
                        {
                            "connection_id": "connection_exact",
                            "record_digest": "c" * 64,
                            "lifecycle": "active",
                            "connection_name": "reviewed-api",
                            "transport": "streamable_http",
                            "source": "agent_proposal",
                            "source_locator": "agent:proposal",
                            "tool_name_prefix": "reviewed",
                            "target_agent_types": ["TeamArchitect"],
                            "tool_id": "mcp:reviewed-api",
                            "operation_count": 1,
                            "operations": ["search"],
                            "credential_mode": "none",
                            "legacy_sse": False,
                            "from_operator_configuration": False,
                            "created_at_utc": "2026-08-24T12:00:00Z",
                            "updated_at_utc": "2026-08-24T12:00:00Z",
                            "can_decide": False,
                            "available_actions": ["disable"],
                        }
                    ]
                }
            )

        def list_web_chat_hosted_mcp_servers(self, _request):
            return WebHostedMCPServerListV1(servers=())

        async def control_web_chat_mcp_lifecycle(self, request):
            self.requests.append(request)
            return WebMCPLifecycleResultV1(
                resource_kind=request.resource_kind,
                resource_id=request.resource_id,
                action=request.action,
                status="disabled",
                request_digest=request.expected_digest,
                result_digest="d" * 64,
            )

    mcp = _MCPControls()
    service = GatewayManagerControlCommandService(
        _ManagerControlOperations(),  # type: ignore[arg-type]
        mcp_controls=mcp,
    )
    result = await service.execute(
        ManagerControlCommandRequest(
            command="/mcp connection disable connection_exact",
            current_session_key="session_active",
            actor=GatewayActorContext(
                channel_name="website",
                user_id="usr_alice",
                chat_id="web-chat",
                canonical_user_id="usr_alice",
            ),
        )
    )

    assert result.text == "MCP connection connection_exact is now disabled."
    assert len(mcp.requests) == 1
    request = mcp.requests[0]
    assert request.expected_digest == "c" * 64
    assert request.expected_lifecycle == "active"
    assert request.context.canonical_user_id == "usr_alice"
    assert request.context.session_key == "session_active"


class _AuthenticationIdentity:
    def __init__(self, roles: tuple[str, ...] = ("member",)) -> None:
        self.contexts: list[dict[str, str | None]] = []
        self.roles = roles

    def canonical_user_id_for_context(self, **context: str | None) -> str:
        self.contexts.append(context)
        return "usr_alice"

    def team_roles_for_person(self, canonical_user_id: str) -> tuple[str, ...]:
        return self.roles


class _SecureBroker:
    auth_unavailable_message = None

    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def user_form_url(self, internal_url: str) -> str:
        return internal_url.replace("broker.internal", "agents.example.test")

    async def create_auth_session(self, **request: object) -> dict[str, object]:
        self.requests.append(request)
        return {
            "method": "web",
            "login_url": "https://broker.internal/auth/github/v1.signed",
        }


class _LinkResults:
    """Records the pages /link asks the gateway to watch."""

    def __init__(self) -> None:
        self.sign_ins: list[dict[str, object]] = []

    def watch_account_link(self, **request: object) -> None:
        raise AssertionError("a sign-in never opens a link form")

    def watch_sign_in(self, **request: object) -> None:
        self.sign_ins.append(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "x"])
async def test_auth_team_client_vouches_for_the_persons_roles(provider: str) -> None:
    identity = _AuthenticationIdentity(roles=("admin",))
    broker = _SecureBroker()
    handler = AuthenticationCommandHandler(
        identity=identity,
        secure_broker=broker,  # type: ignore[arg-type]
        team_id="team_ua",
    )

    await handler.execute(
        AuthenticationCommandRequest(
            command=f"/auth {provider} team_client",
            actor=GatewayActorContext(channel_name="website", user_id="usr_alice", chat_id="web"),
        )
    )

    assert broker.requests == [
        {
            "provider": provider,
            "method": "team_client",
            "context": {
                "canonical_user_id": "usr_alice",
                "team_id": "team_ua",
                "principal_type": "user",
                "person_roles": ["admin"],
            },
            "options": None,
        }
    ]


class _IdentityOperations:
    def __init__(self) -> None:
        self.invites: list[dict[str, object]] = []

        self.registrations: list[dict[str, object]] = []
        self.team_keys: list[dict[str, object]] = []

    async def create_new_user_web_invite(self, **request: object) -> str:
        self.invites.append(request)
        return "invite-created"

    async def register_new_user_for_channel(self, **request: object) -> str:
        self.registrations.append(request)
        return "registered"

    def set_gateway_user_team_keys(self, **request: object) -> str:
        self.team_keys.append(request)
        return "team-keys-set"


def _actor() -> GatewayActorContext:
    return GatewayActorContext(channel_name="telegram", user_id="42", chat_id="chat_1", canonical_user_id="usr_admin")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ('/user 123 "Alice" --team-keys --own-keys', "not both"),
        ('/user 123 "Alice" --shared "../etc"', "folder name"),
        ("/user status --team-keys", "apply only when adding"),
        ("/user team-keys usr_alice maybe", "Usage: /user team-keys"),
    ],
)
async def test_unusable_setup_options_say_what_to_type(command: str, expected: str) -> None:
    operations = _IdentityOperations()

    result = await IdentityCommandHandler(operations).execute(  # type: ignore[arg-type]
        IdentityCommandRequest(command=command, actor=_actor())
    )

    assert expected in result
    assert operations.registrations == [] and operations.team_keys == []


class _MemoryTopicOperations:
    def __init__(self) -> None:
        self.topic_requests: list[dict[str, object]] = []

    async def execute_topic_command(self, **request: object) -> tuple[str, str]:
        self.topic_requests.append(request)
        return "session_topic", "topic-switched"


class _RoleAwareIdentity(_AuthenticationIdentity):
    def __init__(self, roles: tuple[str, ...]) -> None:
        super().__init__()
        self.roles = roles

    def team_roles_for_person(self, canonical_user_id: str) -> tuple[str, ...]:
        assert canonical_user_id == "usr_alice"
        return self.roles


class _RefusingBroker(_SecureBroker):
    async def create_auth_session(self, **request: object) -> dict[str, object]:
        from assistant_gateway.application.ports import GatewaySecureBrokerRefusal

        self.requests.append(request)
        raise GatewaySecureBrokerRefusal(
            "Only a team administrator or owner can set the team's Google sign-in app.",
            status=403,
            reason_code="google_team_client_admin_required",
        )
