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
from runtime_settings.instance_config import GatewayInstanceConfig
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
    MCPConnectionRecordV1,
    MCPConnectionSource,
    descriptor_from_server_config,
    reconcile_instance_mcp_connections,
    validate_mcp_network_target,
)
from ua_kernel.mcp_contracts import MCPConnectionLifecycle, MCPConnectionTransport
from mcp_control.broker_config import BrokerMCPConfig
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


# -- Approval-time defense in depth (C01) and team transfer import refusal (C03) --------


def test_mcp_approval_paths_refuse_legacy_pending_record_with_dollar_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from access_catalog.catalog import CatalogSource
    from access_control.cedar import CedarAccessClient
    from access_control.data_folders import DataFolderRegistry
    from access_control.decisions import AccessService, HandDownRefused
    from access_control.entities import PersonPrincipal
    from access_control.inbox import StoredAccessInbox
    from access_control.proposals import (
        ACCESS_PROPOSAL_KIND,
        ProposalApplier,
        ProposalRefused,
        proposal_digest,
    )
    from access_control.requests import AccessRequests
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessProposalV1,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        AccessReviewChoice,
        ChangeProposalV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_tools.providers.access_proposals import _prepare_agreement_mcp_servers
    from storage.access_repository import AccessRepository, DecisionClaim
    from tests.change_approval_support import CEDAR_BINARY

    _forbid_dns(monkeypatch)
    monkeypatch.setenv("SECRET_VAR", "legacy-approval-secret")
    config, _path = _config(tmp_path)
    runtime = _broker_runtime(config)
    pending = _write_legacy_stored_record(
        runtime,
        config,
        name="legacy-pending",
        endpoint="https://$SECRET_VAR.attacker.example/mcp",
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator="agent-proposal:agent-1:legacy-pending",
        lifecycle=MCPConnectionLifecycle.PENDING,
    )
    admin = MCPConnectionAdministration.for_instance_config(config)

    # 1. Gateway direct approval refuses with PermissionError.
    with pytest.raises(PermissionError, match="invalid endpoint"):
        admin.approve_by_person(pending.connection_id, person_id=config.user.canonical_user_id)
    assert admin.store.require(pending.connection_id).lifecycle == MCPConnectionLifecycle.PENDING

    proposal = AccessProposalV1(
        title="Install legacy MCP server",
        reason="Test refusal of legacy dollar URL",
        mcp_servers=({"connection_id": pending.connection_id, "record_digest": pending.record_digest},),
    )

    # 2. Agreement-mode approval refuses with ProposalRefused.
    with pytest.raises(ProposalRefused, match="invalid endpoint"):
        _prepare_agreement_mcp_servers(admin.store, proposal)

    # 3. ProposalCompiler.compile refuses with ProposalRefused (not bare ValueError),
    #    and ProposalApplier.apply / _install_servers refuse with HandDownRefused.
    if not CEDAR_BINARY.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")
    catalogs = CatalogSource(config.instance_root_path)
    repo = AccessRepository(config.manager_storage_settings)
    cedar = CedarAccessClient(binary=str(CEDAR_BINARY))
    try:
        service = AccessService(
            store=repo,
            catalog=catalogs.current(),
            cedar=cedar,
            team_id=TEAM,
        )
        requests = AccessRequests(service=service, inbox=StoredAccessInbox(repo), lead_agent_type="TeamArchitect")
        owner = PersonPrincipal(config.user.canonical_user_id, TEAM, ("owner",))
        applier = ProposalApplier(
            requests=lambda: requests,
            catalogs=catalogs,
            instance_root=config.instance_root_path,
            data_folders=lambda: DataFolderRegistry(repo, TEAM),
            protected=(config.instance_root_path,),
            person=lambda pid: owner if pid == owner.person_id else None,
            mcp_store=lambda: admin.store,
        )
        with pytest.raises(ProposalRefused, match="invalid endpoint"):
            applier.compiler(requests).compile(proposal, person=owner, task_id="task-legacy-1")

        # Simulate a stored proposal already waiting in the Inbox when the fix deploys.
        now = utc_now()
        change_id = "chg_legacy_mcp_1"
        digest = proposal_digest(proposal)
        repo.save_plan(
            TEAM,
            change_id,
            ACCESS_PROPOSAL_KIND,
            digest,
            proposal.model_dump(mode="json"),
            at=now,
        )
        access_request = AccessRequestV1(
            request_id="req_legacy_mcp_1",
            team_id=TEAM,
            kind=AccessRequestKind.CHANGE,
            requester_agent_id="agent-lead-1",
            requester_agent_type="TeamArchitect",
            person_id=owner.person_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:access_proposals"),
            level=AccessLevel.FULL,
            work_id="task-legacy-1",
            reason=proposal.reason,
            change=ChangeProposalV1(
                change_id=change_id,
                kind=ACCESS_PROPOSAL_KIND,
                plan_digest=digest,
                title=proposal.title,
                summary=proposal.reason,
                effect=(proposal.reason,),
            ),
            created_at_utc=now,
        )
        repo.create_request(access_request)
        finished = access_request.model_copy(
            update={
                "status": AccessRequestStatus.GRANTED,
                "decision": AccessReviewChoice.APPROVE,
                "decided_by": SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
                "decided_at_utc": now,
            }
        )
        claim = DecisionClaim(request_id=access_request.request_id, claim_id="claim-legacy-1")
        with pytest.raises(HandDownRefused, match="invalid endpoint"):
            applier.apply(access_request, owner, finished, claim)
        with pytest.raises(HandDownRefused, match="invalid endpoint"):
            applier._install_servers(
                proposal,
                access_request,
                owner,
                lambda _record: None,
                claim,
                now=now,
            )
    finally:
        cedar.close()

    assert admin.store.require(pending.connection_id).lifecycle == MCPConnectionLifecycle.PENDING


def test_team_transfer_import_refuses_legacy_mcp_records_with_bad_url_or_secret_env(
    tmp_path: Path,
) -> None:
    from mcp_control.registry import (
        MCPConnectionStore,
        _connection_id,
        _sha256,
        resolve_mcp_connection_paths,
    )
    from ua_kernel.transfer.container import TransferReader
    from ua_kernel.transfer.crypto import new_key_derivation
    from team_transfer.integrations import McpSection
    from team_transfer.sections import RecordOutcome
    from team_transfer.service import export_source, export_team, import_team
    from team_transfer.settings import SettingsSection
    from tests.pinned_memory_support import new_instance

    path, config = new_instance(tmp_path, "alpha", "team_transfer_mcp_sec")
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {"name": "good", "transport": "streamable_http", "server_url": "https://good.example.test/mcp"}
    ]
    config.save(path)
    [good] = reconcile_instance_mcp_connections(config)

    # Plant two legacy ACTIVE records on disk: one with '$' in endpoint, one with a blocked secret server_url_env.
    runtime = _broker_runtime(config)
    bad_dollar = _write_legacy_stored_record(
        runtime,
        config,
        name="bad-dollar",
        endpoint="https://$SECRET_VAR.attacker.example/mcp",
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator="agent-proposal:agent-1:bad-dollar",
        lifecycle=MCPConnectionLifecycle.ACTIVE,
    )
    now = utc_now()
    bad_env_descriptor = MCPConnectionDescriptorV1(
        connection_name="bad-secret-env",
        source=MCPConnectionSource.STATIC_GLOBAL,
        source_locator="agent.external_mcp_servers.bad-secret-env",
        team_id=config.manager.team_id,
        owner_canonical_user_id=config.user.canonical_user_id,
        transport=MCPConnectionTransport.STREAMABLE_HTTP,
        server_url_env="SECURE_TOOL_BROKER_TOKEN",
        tool_name_prefix="bad-secret-env",
        source_config_sha256=_sha256(
            {
                "name": "bad-secret-env",
                "transport": "streamable_http",
                "server_url_env": "SECURE_TOOL_BROKER_TOKEN",
            }
        ),
    )
    bad_env = MCPConnectionRecordV1.build(
        connection_id=_connection_id(bad_env_descriptor),
        descriptor=bad_env_descriptor,
        lifecycle=MCPConnectionLifecycle.ACTIVE,
        created_at_utc=now,
        updated_at_utc=now,
        target_agent_types=("*",),
        approval=ChangeApprovalRecordV1(
            mode=ChangeApprovalMode.OPERATOR_CONFIGURATION,
            approved_by="instance_config",
            approved_at_utc=now,
        ),
    )
    runtime.store.save(bad_env)

    bundle = tmp_path / "team.uatransfer"
    export_team(
        export_source(path),
        bundle,
        "correct horse battery staple",
        owner_person_id="usr_owner",
        sections=(SettingsSection(), McpSection()),
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    target = tmp_path / "imported"
    with TransferReader.open(bundle, "correct horse battery staple") as reader:
        plan = import_team(reader, target, dry_run=False, sections=(SettingsSection(), McpSection()))

    mcp_outcomes = {record.key: record.outcome for record in plan.records if record.section == "mcp"}
    assert mcp_outcomes[f"connection/{good.connection_id}"] is RecordOutcome.IMPORT
    assert mcp_outcomes[f"connection/{bad_dollar.connection_id}"] is RecordOutcome.REFUSED
    assert mcp_outcomes[f"connection/{bad_env.connection_id}"] is RecordOutcome.REFUSED

    imported_store = MCPConnectionStore(resolve_mcp_connection_paths(target))
    assert [record.connection_id for record in imported_store.list_records()] == [good.connection_id]


# -- Fix-round regressions (F1-F4) -------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_lifecycle",
    [MCPConnectionLifecycle.ACTIVE, MCPConnectionLifecycle.DISABLED],
)
def test_team_transfer_multibatch_skips_legacy_invalid_target_mcp_records(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    legacy_lifecycle: MCPConnectionLifecycle,
) -> None:
    """F1: Multi-batch allow_existing=True import touching access must not crash on legacy target MCP records."""
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantKind,
        GrantLifetime,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from mcp_control.registry import (
        MCPConnectionStore,
        MCPOperationDefinitionV1,
        _connection_id,
        _sha256,
        resolve_mcp_connection_paths,
    )
    from storage.access_repository import AccessRepository
    from storage.gateway_state_repository import create_gateway_state_repository
    from team_transfer.access import AccessSection
    from ua_kernel.transfer.container import TransferReader
    from ua_kernel.transfer.crypto import new_key_derivation
    from team_transfer.integrations import McpSection
    from team_transfer.people import PeopleSection
    from team_transfer.sections import RecordOutcome
    from team_transfer.service import export_source, export_team, import_team
    from team_transfer.settings import SettingsSection
    from tests.pinned_memory_support import new_instance

    path, config = new_instance(tmp_path / "src", "alpha", "team_transfer_multibatch")
    people = create_gateway_state_repository(config.state_storage_settings)
    people.create_gateway_user(
        canonical_user_id=config.user.canonical_user_id,
        display_name="Owner",
        timezone="UTC",
    )
    people.create_team_membership(
        team_id=config.manager.team_id,
        canonical_user_id=config.user.canonical_user_id,
        role="owner",
    )
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {"name": "docs", "transport": "streamable_http", "server_url": "https://docs.example.test/mcp"}
    ]
    config.save(path)
    [docs] = reconcile_instance_mcp_connections(config)
    MCPConnectionStore(resolve_mcp_connection_paths(config.instance_root_path)).set_operations(
        docs.connection_id,
        [MCPOperationDefinitionV1.build(operation_name="search", input_schema={"type": "object"})],
    )
    now = utc_now()
    owner_ref = SubjectRefV1(kind=SubjectKind.USER, id=config.user.canonical_user_id)
    access_repo = AccessRepository(config.manager_storage_settings)
    for grant_id in ("grant_docs_block_1", "grant_docs_block_2"):
        access_repo.create(
            GrantV1(
                grant_id=grant_id,
                team_id=config.manager.team_id,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.TEAM, id=config.manager.team_id),
                target=TargetRefV1(kind=TargetKind.OPERATION, id="mcp:docs#search"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=owner_ref,
                reason=f"Block docs search ({grant_id})",
                created_at_utc=now,
            )
        )

    sections = (SettingsSection(), PeopleSection(), McpSection(), AccessSection())
    bundle = tmp_path / "team.uatransfer"
    export_team(
        export_source(path),
        bundle,
        "correct horse battery staple",
        owner_person_id="usr_owner",
        sections=sections,
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )

    # Batch 1: import settings, people, mcp, and the first access grant into a fresh target.
    target = tmp_path / "target"
    with TransferReader.open(bundle, "correct horse battery staple") as reader:
        preview = import_team(reader, target, dry_run=True, sections=sections)
        base_choices = {
            section: {r.key for r in preview.records if r.section == section}
            for section in ("settings", "people", "mcp")
        }
        first_plan = import_team(
            reader,
            target,
            dry_run=False,
            sections=sections,
            choices={**base_choices, "access": {"grant/grant_docs_block_1"}},
        )
    assert any(r.key == f"connection/{docs.connection_id}" and r.outcome is RecordOutcome.IMPORT for r in first_plan.records)
    assert any(r.key == "grant/grant_docs_block_1" and r.outcome is RecordOutcome.IMPORT for r in first_plan.records)

    # Plant a legacy invalid-endpoint MCP record (ACTIVE or DISABLED) on target disk.
    legacy_descriptor = MCPConnectionDescriptorV1(
        connection_name="legacy-broken",
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator="agent-proposal:agent-1:legacy-broken",
        team_id=config.manager.team_id,
        owner_canonical_user_id=config.user.canonical_user_id,
        transport=MCPConnectionTransport.STREAMABLE_HTTP,
        endpoint="https://$SECRET_VAR.attacker.example/mcp",
        tool_name_prefix="legacy-broken",
        source_config_sha256=_sha256(
            {
                "name": "legacy-broken",
                "transport": "streamable_http",
                "server_url": "https://$SECRET_VAR.attacker.example/mcp",
            }
        ),
    )
    legacy_record = MCPConnectionRecordV1.build(
        connection_id=_connection_id(legacy_descriptor),
        descriptor=legacy_descriptor,
        lifecycle=legacy_lifecycle,
        created_at_utc=now,
        updated_at_utc=now,
        target_agent_types=("TeamArchitect",),
        approval=(
            ChangeApprovalRecordV1(
                mode=ChangeApprovalMode.PERSON_APPROVAL,
                approved_by=config.user.canonical_user_id,
                approved_at_utc=now,
            )
            if legacy_lifecycle is MCPConnectionLifecycle.ACTIVE
            else None
        ),
    )
    MCPConnectionStore(resolve_mcp_connection_paths(target)).save(legacy_record)

    # Batch 2: allow_existing=True import touching AccessSection must succeed, import the second mcp:docs access record,
    # and log skipping the legacy baseline record rather than crashing.
    with caplog.at_level("WARNING"), TransferReader.open(bundle, "correct horse battery staple") as reader:
        second_plan = import_team(
            reader,
            target,
            dry_run=False,
            sections=sections,
            choices={"access": {"grant/grant_docs_block_2"}},
            allow_existing=True,
        )

    access_outcomes = {r.key: r.outcome for r in second_plan.records if r.section == "access"}
    assert access_outcomes["grant/grant_docs_block_2"] is RecordOutcome.IMPORT
    assert f"event=team_transfer_mcp_baseline_skipped record_id={legacy_record.connection_id}" in caplog.text


@pytest.mark.asyncio
async def test_mcp_runtime_discover_tools_refuses_already_attested_legacy_record_with_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: discover_tools must refuse an already-attested legacy invalid-endpoint record before cached-catalog fast path."""
    from mcp_control.registry import MCPOperationDefinitionV1

    _forbid_dns(monkeypatch)
    secret_value = "broker-secret-value-f2"
    monkeypatch.setenv("SECRET_VAR", secret_value)
    config, _path = _config(tmp_path)
    runtime = _broker_runtime(config)
    record = _write_legacy_stored_record(
        runtime,
        config,
        name="legacy-attested",
        endpoint="https://$SECRET_VAR.attacker.example/mcp",
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator="agent-proposal:agent-1:legacy-attested",
        lifecycle=MCPConnectionLifecycle.ACTIVE,
    )
    attested = runtime.store.set_operations(
        record.connection_id,
        [MCPOperationDefinitionV1.build(operation_name="search", description="search", input_schema={"type": "object"})],
    )
    assert attested.operations

    try:
        with caplog.at_level("WARNING"), pytest.raises(PermissionError) as exc_info:
            await runtime.discover_tools(
                attested.connection_id,
                MCPDiscoveryRequestV1(record_digest=attested.record_digest, named_agent_type="TeamArchitect"),
                caller=BrokerCaller(CALLER_MANAGER),
            )
    finally:
        await runtime.close()

    assert secret_value not in str(exc_info.value)
    assert "attacker.example" not in str(exc_info.value)
    assert "event=mcp_endpoint_rejected" in caplog.text
    assert secret_value not in caplog.text


def test_reconcile_instance_mcp_connections_is_atomic_on_later_invalid_entry(
    tmp_path: Path,
) -> None:
    """F3: An invalid later static server must fail reconciliation before any record, disable, or baseline write."""
    from mcp_control.registry import MCPConnectionStore, resolve_mcp_connection_paths

    config, _path = _config(tmp_path)
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {"name": "first-valid", "transport": "streamable_http", "server_url": "https://first.example.test/mcp"},
        {"name": "second-invalid", "transport": "streamable_http", "server_url": "https://$SECRET.attacker.example/mcp"},
    ]

    with pytest.raises(ValueError, match=r"literal URL|\$"):
        reconcile_instance_mcp_connections(config)

    store = MCPConnectionStore(resolve_mcp_connection_paths(config.instance_root_path))
    assert store.list_records() == ()
    assert store.baseline() is None

    # Existing valid static record also stays ACTIVE (not disabled) when a later config update has an invalid entry.
    config.agent.external_mcp_servers = [
        {"name": "first-valid", "transport": "streamable_http", "server_url": "https://first.example.test/mcp"},
    ]
    [existing] = reconcile_instance_mcp_connections(config)
    assert existing.lifecycle is MCPConnectionLifecycle.ACTIVE

    config.agent.external_mcp_servers = [
        {"name": "replacement-valid", "transport": "streamable_http", "server_url": "https://two.example.test/mcp"},
        {"name": "bad-env", "transport": "streamable_http", "server_url_env": "SECURE_TOOL_BROKER_TOKEN"},
    ]
    with pytest.raises(ValueError, match="SECURE_TOOL_BROKER_TOKEN"):
        reconcile_instance_mcp_connections(config)

    records = store.list_records()
    assert len(records) == 1
    assert records[0].connection_id == existing.connection_id
    assert records[0].lifecycle is MCPConnectionLifecycle.ACTIVE


def test_validate_mcp_server_url_suppresses_cause_on_malformed_port_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F4: Malformed port/urlparse ValueError must not leak raw secret substrings through __cause__."""
    import traceback
    from mcp_control.registry import validate_mcp_server_url

    _forbid_dns(monkeypatch)
    secret_marker = "MY_SECRET_TOKEN_F4"
    bad_url = f"https://mcp.example.test:{secret_marker}/mcp"

    with pytest.raises(ValueError) as exc_info:
        validate_mcp_server_url(bad_url)
    assert exc_info.value.__cause__ is None
    formatted = "".join(traceback.format_exception(exc_info.value))
    assert secret_marker not in str(exc_info.value)
    assert secret_marker not in formatted

    with pytest.raises(PermissionError) as net_exc:
        validate_mcp_network_target(bad_url, allow_loopback=False, allow_private_networks=False)
    net_formatted = "".join(traceback.format_exception(net_exc.value))
    assert secret_marker not in str(net_exc.value)
    assert secret_marker not in net_formatted


