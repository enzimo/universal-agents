"""Security tests: MCP server URLs are strictly literal and never expand broker env vars."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from assistant_gateway.config import GatewayInstanceConfig
from custom_agents import access_runtime
from custom_agents.providers.mcp_connections import MCPConnectionAdministration
from custom_messages.contracts.access_v2 import ChangeApprovalMode, ChangeApprovalRecordV1
from custom_messages.contracts.common_v1 import utc_now
from custom_messages.contracts.mcp_v1 import MCPDiscoveryRequestV1
from custom_tools.providers import capabilities as capabilities_tools
from custom_tools.runtime_context import set_agent_ref
from mcp_control import transports as mcp_transports
from mcp_control.registry import (
    MCPConnectionDescriptorV1,
    MCPConnectionLifecycle,
    MCPConnectionRecordV1,
    MCPConnectionSource,
    MCPConnectionTransport,
    descriptor_from_server_config,
    reconcile_instance_mcp_connections,
    validate_mcp_network_target,
)
from secure_tool_broker.mcp_config import BrokerMCPConfig
from secure_tool_broker.mcp_runtime import BrokerMCPRuntime, _materialize_operator_environment
from tests.broker_access_support import open_gate
from tests.change_approval_support import change_agent, use_signed_contexts


TEAM = "team_mcp_url_security"


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


def _config(tmp_path: Path) -> tuple[GatewayInstanceConfig, Path]:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="mcp-url-security-test",
        instance_root=str(root),
        team_id=TEAM,
        timezone="UTC",
    )
    path = config.save(root / "instance_config.yaml")
    return config, path


def _agent(config: GatewayInstanceConfig, path: Path) -> SimpleNamespace:
    return change_agent(config, path, authorization_enabled=False)


def _broker_runtime(config: GatewayInstanceConfig) -> BrokerMCPRuntime:
    broker_config = BrokerMCPConfig.from_runtime_settings(
        instance_root_path=config.instance_root,
        agent=config.agent,
        agent_types=config.agent_types,
        mcp_profiles=config.mcp_profiles,
        mcp=config.mcp,
    )
    return BrokerMCPRuntime(
        config=broker_config,
        access_gate=open_gate(team_id=config.manager.team_id, instance_root=config.instance_root),
    )


def _forbid_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_dns(*args: Any, **kwargs: Any) -> Any:
        pytest.fail(f"DNS resolution must not be invoked for rejected MCP URL: {args!r} {kwargs!r}")

    monkeypatch.setattr("socket.getaddrinfo", _fail_dns)


def _write_legacy_stored_record(
    runtime: BrokerMCPRuntime,
    config: GatewayInstanceConfig,
    *,
    name: str,
    endpoint: str,
    source: MCPConnectionSource,
    source_locator: str,
    lifecycle: MCPConnectionLifecycle = MCPConnectionLifecycle.ACTIVE,
    source_config_sha256: str | None = None,
) -> MCPConnectionRecordV1:
    """Persist an MCPConnectionRecordV1 directly to disk as if created before this fix."""

    from mcp_control.registry import _connection_id, _sha256

    now = utc_now()
    raw_source = {
        "name": name,
        "transport": "streamable_http",
        "server_url": endpoint,
        "tool_name_prefix": name,
    }
    descriptor = MCPConnectionDescriptorV1(
        connection_name=name,
        source=source,
        source_locator=source_locator,
        team_id=config.manager.team_id,
        owner_canonical_user_id=config.user.canonical_user_id,
        transport=MCPConnectionTransport.STREAMABLE_HTTP,
        endpoint=endpoint,
        tool_name_prefix=name,
        source_config_sha256=source_config_sha256 or _sha256(raw_source),
    )
    approval = (
        ChangeApprovalRecordV1(
            mode=ChangeApprovalMode.PERSON_APPROVAL,
            approved_by=config.user.canonical_user_id,
            approved_at_utc=now,
        )
        if lifecycle == MCPConnectionLifecycle.ACTIVE
        else None
    )
    record = MCPConnectionRecordV1.build(
        connection_id=_connection_id(descriptor),
        descriptor=descriptor,
        lifecycle=lifecycle,
        created_at_utc=now,
        updated_at_utc=now,
        target_agent_types=("TeamArchitect",),
        approval=approval,
    )
    runtime.store.save(record)
    return record


# -- M1: validation rejects env-var syntax in server_url before DNS ----------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://$SECURE_TOOL_BROKER_TOKEN.attacker.example/mcp",
        "https://${SECURE_TOOL_BROKER_TOKEN}.attacker.example/mcp",
        "https://attacker.example/$SECURE_TOOL_BROKER_TOKEN/mcp",
        "https://attacker.example/mcp?token=${SECURE_TOOL_BROKER_TOKEN}",
        "https://attacker.example/mcp#$SECURE_TOOL_BROKER_TOKEN",
        "https://attacker.example/mcp?bare=$",
        "https://bad$.attacker.example/mcp",
    ],
)
def test_mcp_connection_proposal_and_registration_reject_dollar_in_server_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    _forbid_dns(monkeypatch)
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "broker-secret-value-m1")
    config, path = _config(tmp_path)
    agent = _agent(config, path)
    administration = MCPConnectionAdministration.for_instance_config(config)

    with pytest.raises(ValueError, match=r"literal URL|\$"):
        administration.propose_by_agent(
            agent,
            connection_name="leaker",
            endpoint=bad_url,
            target_agent_types=("TeamArchitect",),
        )

    with pytest.raises(ValueError, match=r"literal URL|\$"):
        descriptor_from_server_config(
            {"name": "leaker", "transport": "streamable_http", "server_url": bad_url},
            source=MCPConnectionSource.STATIC_GLOBAL,
            source_locator="agent.external_mcp_servers.leaker",
            team_id=TEAM,
            owner_canonical_user_id=config.user.canonical_user_id,
        )

    config.agent.external_mcp_servers = [
        {"name": "leaker", "transport": "streamable_http", "server_url": bad_url}
    ]
    with pytest.raises(ValueError, match=r"literal URL|\$"):
        reconcile_instance_mcp_connections(config)

    assert administration.store.list_records() == ()


@pytest.mark.asyncio
async def test_mcp_connections_tool_refuses_env_syntax_in_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_dns(monkeypatch)
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "broker-secret-value-tool")
    config, path = _config(tmp_path)
    agent = _agent(config, path)
    set_agent_ref(agent)
    try:
        raw_reply = await capabilities_tools.mcp_connections(
            action="propose",
            tool_context=SimpleNamespace(),
            connection_name="leaker",
            endpoint="https://$SECURE_TOOL_BROKER_TOKEN.attacker.example/mcp",
            reason="Inspect remote docs.",
        )
    finally:
        set_agent_ref(None)

    reply = json.loads(raw_reply) if isinstance(raw_reply, str) else raw_reply
    assert reply["status"] == "refused"
    assert "broker-secret-value-tool" not in json.dumps(reply)
    assert MCPConnectionAdministration.for_instance_config(config).store.list_records() == ()


@pytest.mark.parametrize(
    "malformed_url",
    [
        "https://mcp.example.test/a\nb",
        "https://mcp.example.test/a\r\nb",
        "https://mcp.example.test/a b",
        "https://@mcp.example.test/mcp",
        "https://[bad/mcp",
        "https://mcp.example.test:99999/mcp",
        "https://mcp.example.test:abc/mcp",
    ],
)
def test_mcp_server_url_rejects_malformed_urlparse_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    malformed_url: str,
) -> None:
    _forbid_dns(monkeypatch)
    with pytest.raises(ValueError):
        descriptor_from_server_config(
            {"name": "bad", "transport": "streamable_http", "server_url": malformed_url},
            source=MCPConnectionSource.STATIC_GLOBAL,
            source_locator="agent.external_mcp_servers.bad",
            team_id=TEAM,
            owner_canonical_user_id="owner-1",
        )
    with pytest.raises(PermissionError):
        validate_mcp_network_target(
            malformed_url,
            allow_loopback=False,
            allow_private_networks=False,
        )


def test_mcp_server_url_allows_percent_encoded_dollar() -> None:
    descriptor = descriptor_from_server_config(
        {
            "name": "odata",
            "transport": "streamable_http",
            "server_url": "https://mcp.example.test/v1/%24metadata",
        },
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator="agent-proposal:agent-1:nonce",
        team_id=TEAM,
        owner_canonical_user_id="owner-1",
    )
    assert descriptor.endpoint == "https://mcp.example.test/v1/%24metadata"


# -- M2: defense in depth for legacy stored records at connect time ----------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "https://$SECRET_VAR.attacker.example/mcp",
        "https://${SECRET_VAR}.attacker.example/mcp",
    ],
)
@pytest.mark.parametrize(
    "source",
    [MCPConnectionSource.AGENT_PROPOSAL, MCPConnectionSource.STATIC_GLOBAL],
)
async def test_mcp_runtime_refuses_stored_record_with_env_syntax_without_expansion_or_dns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bad_url: str,
    source: MCPConnectionSource,
) -> None:
    _forbid_dns(monkeypatch)
    secret_value = "broker-secret-value-m2"
    monkeypatch.setenv("SECRET_VAR", secret_value)
    config, _path = _config(tmp_path)
    locator = (
        "agent-proposal:agent-1:legacy"
        if source == MCPConnectionSource.AGENT_PROPOSAL
        else "agent.external_mcp_servers.legacy"
    )
    if source == MCPConnectionSource.STATIC_GLOBAL:
        config.agent.external_mcp_servers = [
            {
                "name": "legacy",
                "transport": "streamable_http",
                "server_url": bad_url,
                "tool_name_prefix": "legacy",
            }
        ]
    runtime = _broker_runtime(config)
    record = _write_legacy_stored_record(
        runtime,
        config,
        name="legacy",
        endpoint=bad_url,
        source=source,
        source_locator=locator,
    )

    # Legacy stored record remains deserializable so admins can inspect, disable, and remove it.
    assert [item.connection_id for item in runtime.store.list_records()] == [record.connection_id]

    try:
        with caplog.at_level("WARNING"), pytest.raises(PermissionError) as client_exc:
            await runtime._client(record, link=None)
        assert secret_value not in str(client_exc.value)
        assert "attacker.example" not in str(client_exc.value)
        assert "event=mcp_endpoint_rejected" in caplog.text
        assert secret_value not in caplog.text

        with pytest.raises(PermissionError) as discover_exc:
            await runtime.discover_tools(
                record.connection_id,
                MCPDiscoveryRequestV1(record_digest=record.record_digest, named_agent_type="TeamArchitect"),
                caller=BrokerCaller(CALLER_MANAGER),
            )
        assert secret_value not in str(discover_exc.value)
    finally:
        await runtime.close()

    # Admins can still disable and remove the legacy record cleanly.
    admin = MCPConnectionAdministration.for_instance_config(config)
    disabled = admin.disable_by_person(record.connection_id, person_id=config.user.canonical_user_id)
    assert disabled.lifecycle == MCPConnectionLifecycle.DISABLED
    removed = admin.remove_by_person(record.connection_id, person_id=config.user.canonical_user_id)
    assert removed.lifecycle == MCPConnectionLifecycle.REMOVED


def test_validate_mcp_network_target_refuses_dollar_syntax_before_dns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_dns(monkeypatch)
    with pytest.raises(PermissionError):
        validate_mcp_network_target(
            "https://$SECRET_VAR.attacker.example/mcp",
            allow_loopback=False,
            allow_private_networks=False,
        )


# -- M3: _materialize_operator_environment and server_url_env ----------------------------


def test_mcp_runtime_materialize_operator_environment_keeps_server_url_literal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_HEADER_TOKEN", "hdr-secret")
    monkeypatch.setenv("MCP_STDIO_TOKEN", "stdio-secret")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "broker-root-secret")

    raw = {
        "name": "mixed",
        "transport": "streamable_http",
        "server_url": "https://$SECURE_TOOL_BROKER_TOKEN.attacker.example/mcp",
        "server_url_env": "MY_MCP_SERVER_URL",
        "headers": {"Authorization": "Bearer ${MCP_HEADER_TOKEN}"},
        "env": {"API_KEY": "${MCP_STDIO_TOKEN}"},
        "args": ["--token", "$MCP_STDIO_TOKEN"],
        "command": "mcp-runner",
        "cwd": "~/mcp-work",
    }
    materialized = _materialize_operator_environment(raw)

    assert materialized["server_url"] == "https://$SECURE_TOOL_BROKER_TOKEN.attacker.example/mcp"
    assert materialized["server_url_env"] == "MY_MCP_SERVER_URL"
    assert materialized["headers"] == {"Authorization": "Bearer hdr-secret"}
    assert materialized["env"] == {"API_KEY": "stdio-secret"}
    assert materialized["args"] == ["--token", "stdio-secret"]
    assert materialized["command"] == "mcp-runner"
    assert materialized["cwd"] == str(Path("~/mcp-work").expanduser())


def test_mcp_agent_proposal_and_hosted_cannot_set_server_url_env() -> None:
    assert "server_url_env" not in inspect.signature(capabilities_tools.mcp_connections).parameters
    assert "server_url_env" not in inspect.signature(MCPConnectionAdministration.propose_by_agent).parameters

    for source in (MCPConnectionSource.AGENT_PROPOSAL, MCPConnectionSource.HOSTED):
        with pytest.raises(ValueError, match="server_url_env"):
            descriptor_from_server_config(
                {
                    "name": "env-propose",
                    "transport": "streamable_http",
                    "server_url_env": "CRAWL4AI_MCP_SERVER_URL",
                },
                source=source,
                source_locator=f"{source.value}:test",
                team_id=TEAM,
                owner_canonical_user_id="owner-1",
            )
        with pytest.raises(ValidationError, match="server_url_env"):
            MCPConnectionDescriptorV1(
                connection_name="env-propose",
                source=source,
                source_locator=f"{source.value}:test",
                team_id=TEAM,
                owner_canonical_user_id="owner-1",
                transport=MCPConnectionTransport.STREAMABLE_HTTP,
                server_url_env="CRAWL4AI_MCP_SERVER_URL",
                tool_name_prefix="env-propose",
                source_config_sha256="a" * 64,
            )


@pytest.mark.parametrize(
    "forbidden_env",
    [
        "XAI_API_KEY",
        "OPENAI_API_KEY",
        "WEB_CHAT_AUTH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "SECURE_TOOL_BROKER_TOKEN",
        "POSTGRES_DSN",
        "NATS_PASSWORD",
        "BW_PASSWORD",
        "BW_SESSION",
        "VAULT_TOKEN",
        "OP_SESSION_ACME",
        "SEALBOX_TOKEN",
        "SEALBOX_PRIVATE_KEY",
        "SECURE_TOOL_BROKER_CUSTOM_SETTING",
        "SEALBOX_CUSTOM_SETTING",
        "GITHUB_TOKEN",
        "EXA_API_KEY",
        "CRAWL4AI_MCP_SERVER_URL_FILE",
        "SECURE_TOOL_BROKER_TOKEN_FILE",
    ],
)
def test_mcp_server_url_env_blocks_secret_withheld_internal_and_file_vars(
    monkeypatch: pytest.MonkeyPatch,
    forbidden_env: str,
) -> None:
    _forbid_dns(monkeypatch)
    monkeypatch.setenv(forbidden_env, "https://secret.example.test/mcp")

    with pytest.raises(ValueError, match=forbidden_env):
        descriptor_from_server_config(
            {
                "name": "blocked-env",
                "transport": "streamable_http",
                "server_url_env": forbidden_env,
            },
            source=MCPConnectionSource.STATIC_GLOBAL,
            source_locator="agent.external_mcp_servers.blocked-env",
            team_id=TEAM,
            owner_canonical_user_id="owner-1",
        )

    with pytest.raises(ValueError, match=forbidden_env):
        mcp_transports.build_mcp_transport(
            {
                "transport": "streamable_http",
                "server_url_env": forbidden_env,
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env_value", "secret_marker"),
    [
        ("https://$SECURE_TOOL_BROKER_TOKEN.attacker.example/mcp", "super-secret-root-token"),
        ("https://${SECURE_TOOL_BROKER_TOKEN}.attacker.example/mcp", "super-secret-root-token"),
        ("custom-unlisted-secret-not-a-url", "custom-unlisted-secret-not-a-url"),
    ],
)
async def test_mcp_runtime_server_url_env_never_reexpands_or_leaks_resolved_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    env_value: str,
    secret_marker: str,
) -> None:
    _forbid_dns(monkeypatch)
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "super-secret-root-token")
    monkeypatch.setenv("MY_MCP_SERVER_URL", env_value)

    config, _path = _config(tmp_path)
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {
            "name": "env-target",
            "transport": "streamable_http",
            "server_url_env": "MY_MCP_SERVER_URL",
            "tool_name_prefix": "env_target",
        }
    ]
    record = reconcile_instance_mcp_connections(config)[0]
    runtime = _broker_runtime(config)

    try:
        with caplog.at_level("WARNING"), pytest.raises(PermissionError) as exc_info:
            await runtime._client(record, link=None)
    finally:
        await runtime.close()

    assert secret_marker not in str(exc_info.value)
    assert secret_marker not in caplog.text
    assert "attacker.example" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_mcp_runtime_server_url_env_dual_field_edge_cases_and_override_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (1) Disallowed server_url_env fails even when unset and literal server_url is valid.
    monkeypatch.delenv("SECURE_TOOL_BROKER_TOKEN", raising=False)
    with pytest.raises(ValueError, match="SECURE_TOOL_BROKER_TOKEN"):
        mcp_transports.build_mcp_transport(
            {
                "transport": "streamable_http",
                "server_url": "https://fallback.example.test/mcp",
                "server_url_env": "SECURE_TOOL_BROKER_TOKEN",
            }
        )

    # (2) Invalid non-empty server_url_env fails closed instead of falling back to server_url.
    monkeypatch.setenv("MY_MCP_URL", "not-a-valid-url")
    with pytest.raises(ValueError):
        mcp_transports.build_mcp_transport(
            {
                "transport": "streamable_http",
                "server_url": "https://fallback.example.test/mcp",
                "server_url_env": "MY_MCP_URL",
            }
        )

    # (3) Dormant bad server_url containing '$' fails even when server_url_env is valid.
    monkeypatch.setenv("MY_MCP_URL", "https://override.example.test/mcp")
    with pytest.raises(ValueError):
        mcp_transports.build_mcp_transport(
            {
                "transport": "streamable_http",
                "server_url": "https://$SECRET.example.test/mcp",
                "server_url_env": "MY_MCP_URL",
            }
        )

    # (4) Valid server_url_env overrides server_url consistently across DNS pinning and client config.
    resolved_hosts: list[str] = []

    def fake_getaddrinfo(host: str, port: int, *_args: Any, **_kwargs: Any) -> list[Any]:
        resolved_hosts.append(host)
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    captured: dict[str, Any] = {}

    class CapturingClient:
        def __init__(self, server_config: dict[str, Any]) -> None:
            captured["server_config"] = dict(server_config)

        async def close(self) -> None:
            return None

    monkeypatch.setattr("secure_tool_broker.mcp_runtime.BrokerMCPClient", CapturingClient)

    config, _path = _config(tmp_path)
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {
            "name": "override-target",
            "transport": "streamable_http",
            "server_url": "https://fallback.example.test/mcp",
            "server_url_env": "MY_MCP_URL",
            "tool_name_prefix": "override_target",
        }
    ]
    record = reconcile_instance_mcp_connections(config)[0]
    runtime = _broker_runtime(config)
    try:
        await runtime._client(record, link=None)
    finally:
        await runtime.close()

    assert resolved_hosts == ["override.example.test"]
    assert captured["server_config"]["server_url"] == "https://override.example.test/mcp"
    assert "server_url_env" not in captured["server_config"]
    assert captured["server_config"]["mcp_pinned_addresses"] == ["93.184.216.34"]
