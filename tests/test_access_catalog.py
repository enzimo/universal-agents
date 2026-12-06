"""The tool catalog classifies every callable operation.

These tests fail when a function tool or broker action has no level, when a
definition names something that does not exist, or when a classifier would give
a lower level than the operation needs. Unclassified operations need full.
"""

from __future__ import annotations

import pytest

from access_catalog.catalog import (
    UNREGISTERED_FUNCTION_TOOL,
    load_catalog,
)
from access_catalog.cli_tables import load_cli_policy
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    HttpRouteV1,
    OwnerScope,
    ToolDefinitionV1,
    ToolKind,
)
from custom_tools.provider_contract import tool_name
from custom_tools.registry import TOOL_PROVIDERS
from secure_tools.registry import get_provider, list_providers

READ, WRITE, FULL = AccessLevel.READ, AccessLevel.WRITE, AccessLevel.FULL


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def test_every_registered_function_has_a_level(catalog):
    registered = {tool_name(tool) for provider in TOOL_PROVIDERS for tool in provider.tools}
    classified = set(catalog.functions) | set(catalog.function_dispatchers)

    assert registered - classified == set(), "functions without a level"
    # The skills plugin registers 'skills' outside the providers.
    assert classified - registered == {"skills"}, "catalog names functions that do not exist"


def test_every_staged_change_kind_has_a_catalog_level(catalog):
    """A kind of change applied with apply_change (or decided in the gateway) needs its catalog entry."""

    from custom_agents.change_approvals import CHANGE_ADAPTERS
    from custom_agents.installed_permissions import INSTALLED_PROCEDURE_CHANGE_KIND
    from custom_agents.model_choice import MODEL_CHOICE_CHANGE_KIND, MODEL_CHOICE_TOOL_ID

    kinds = {adapter.kind for adapter in CHANGE_ADAPTERS} | {INSTALLED_PROCEDURE_CHANGE_KIND, MODEL_CHOICE_CHANGE_KIND}

    assert kinds - set(catalog.changes) == set(), "change kinds without a catalog level"
    for kind in ("hosted_mcp_server", INSTALLED_PROCEDURE_CHANGE_KIND):
        assert catalog.changes[kind] == ("fn:capabilities", FULL), kind
    # Installing an MCP server is an access proposal an administrator reviews (plan 7d).
    assert "mcp_connection_activation" not in catalog.changes
    assert catalog.changes["access_proposal"] == ("fn:access_proposals", FULL)
    # Model choice is its own administrator-only tool, never a platform one (owner's decision 2026-09-27).
    assert catalog.changes[MODEL_CHOICE_CHANGE_KIND] == (MODEL_CHOICE_TOOL_ID, WRITE)
    assert catalog.tools[MODEL_CHOICE_TOOL_ID].owner_scope.value == "administrators"


def test_unknown_functions_and_values_need_full(catalog):
    unknown = catalog.resolve_function("brand_new_tool")
    odd_value = catalog.resolve_function("python_env", {"action": "exfiltrate"})

    assert (unknown.tool_id, unknown.level, unknown.source) == (
        UNREGISTERED_FUNCTION_TOOL,
        FULL,
        ClassificationSource.UNREVIEWED,
    )
    assert (odd_value.level, odd_value.source) == (FULL, ClassificationSource.UNREVIEWED)


def test_every_broker_action_has_a_level(catalog):
    missing = []
    for provider_name in list_providers():
        provider = get_provider(provider_name)
        for action in provider.actions:
            if catalog.broker_dispatch_providers.get(provider_name):
                continue
            if (provider_name, action) not in catalog.broker_actions:
                missing.append(f"{provider_name}.{action}")
    stale = [
        f"{provider}.{action}"
        for provider, action in catalog.broker_actions
        if get_provider(provider) is None or action not in get_provider(provider).actions
    ]

    assert missing == [], "broker actions without a level"
    assert stale == [], "catalog names broker actions that do not exist"


def test_code_and_platform_tools_are_never_standard(catalog):
    for tool in catalog.tools_in_set("standard"):
        assert tool.kind is not ToolKind.CODE
        assert tool.owner_scope is not OwnerScope.PLATFORM


@pytest.mark.parametrize("cli", ["gh", "gog"])
def test_command_tables_load_and_blocked_commands_have_no_level(cli):
    policy = load_cli_policy(cli)

    assert policy.table.commands
    for path in policy.table.commands:
        assert policy.blocked_reason(path) is None


# Web API routes -------------------------------------------------------------

PORTAINER = ToolDefinitionV1(
    tool_id="http:portainer",
    kind=ToolKind.HTTP,
    display_name="Portainer",
    hosts=("portainer.example.test",),
    routes=(
        HttpRouteV1(name="stacks.restart", method="POST", path="/api/stacks/{id}/restart", level=WRITE),
        HttpRouteV1(name="admin", method="GET", path="/api/admin/settings", level=FULL),
    ),
)


def test_instance_definitions_may_only_add_web_api_tools(tmp_path):
    tools_dir = tmp_path / "control" / "access" / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "portainer.yaml").write_text(
        "tools:\n"
        "  - tool_id: http:portainer\n"
        "    display_name: Portainer\n"
        "    hosts: [portainer.example.test]\n"
        "    routes:\n"
        "      - {name: stacks.restart, method: POST, path: '/api/stacks/{id}/restart', level: write}\n",
        encoding="utf-8",
    )
    catalog = load_catalog(tmp_path)

    restart = catalog.resolve_http("POST", "https://portainer.example.test/api/stacks/3/restart")
    assert (restart.tool_id, restart.operation, restart.level) == ("http:portainer", "route:stacks.restart", WRITE)

    (tools_dir / "sneaky.yaml").write_text(
        "tools:\n  - tool_id: fn:files\n    display_name: Files\n    functions: {file_read: read}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only add web API tools"):
        load_catalog(tmp_path)


def test_unreviewed_operations_must_require_full():
    from custom_messages.contracts.access_v2 import OperationDefinitionV1

    with pytest.raises(ValueError, match="must require full"):
        OperationDefinitionV1(name="x", level=READ, source=ClassificationSource.UNREVIEWED)


def test_instance_files_may_not_take_an_address_from_a_setting(tmp_path):
    from access_catalog.catalog import CatalogError, load_catalog

    tools = tmp_path / "control" / "access" / "tools"
    tools.mkdir(parents=True)
    (tools / "own.yaml").write_text(
        "tools:\n  - tool_id: http:own\n    service_url_setting: web_services.crawl4ai.base_url\n",
        encoding="utf-8",
    )

    with pytest.raises(CatalogError, match="only built-in web API tools"):
        load_catalog(tmp_path)


def _function_tool_catalog(tmp_path, functions_yaml: str):
    """A catalog of one fn:notes tool whose functions are the given YAML lines."""

    from access_catalog.catalog import ToolCatalog

    path = tmp_path / "notes.yaml"
    path.write_text(
        "tools:\n  - tool_id: fn:notes\n    provider: notes\n    display_name: Notes\n    functions:\n" + functions_yaml,
        encoding="utf-8",
    )
    catalog = ToolCatalog()
    catalog.load_file(path)
    return catalog


# Gate injections, link purpose, canonical injection matching, and tool changes ----


def test_gate_injections_and_link_purpose_contract_rules():
    from datetime import datetime, timezone

    from custom_messages.contracts.access_v2 import (
        AccessProposalV1,
        AccountLinkRequestV1,
        AccountLinkV1,
        AccountMode,
        CredentialInjectionV1,
        InjectionPlacement,
        LinkOwnerKind,
        LinkPurpose,
        ProposedAccountLinkV1,
        ProposedHttpToolChangeV1,
        ProposedHttpToolV1,
        SubjectKind,
        SubjectRefV1,
    )
    from custom_messages.contracts.tool_setup_spec_v1 import ExternalSetupStepV1, ToolSetupSpecV1

    gate_hdr = CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-Secret", field="secret")
    acct_hdr = CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="Authorization", field="token", template="Bearer {value}")
    setup_spec = ToolSetupSpecV1(
        external_steps=(
            ExternalSetupStepV1(step_id="create_secret", title="Create secret", instructions="Copy the Cloudflare gate header."),
        )
    )

    # Allowed on HTTP tool with or without an account, and allows external setup steps without an account.
    no_acct = ToolDefinitionV1(
        tool_id="http:gated-public",
        kind=ToolKind.HTTP,
        display_name="Gated Public",
        hosts=("public.example.com",),
        account=AccountMode.NONE,
        gate_injections=(gate_hdr,),
        setup=setup_spec,
    )
    assert no_acct.gate_injections == (gate_hdr,)

    with_acct = ProposedHttpToolV1(
        tool_id="http:gitea",
        display_name="Gitea",
        hosts=("gitea.example.com",),
        uses_credential=True,
        credential_injections=(acct_hdr,),
        gate_injections=(gate_hdr,),
    )
    assert with_acct.gate_injections == (gate_hdr,)

    # Refused on non-HTTP tools, non-header/query placements, duplicates, and account overlaps.
    with pytest.raises(ValueError, match="Only web API tools"):
        ToolDefinitionV1(tool_id="cli:demo", kind=ToolKind.CLI, display_name="Demo", gate_injections=(gate_hdr,))
    with pytest.raises(ValueError, match="header or query"):
        ToolDefinitionV1(
            tool_id="http:bad",
            kind=ToolKind.HTTP,
            display_name="Bad",
            hosts=("bad.example.com",),
            gate_injections=(CredentialInjectionV1(placement=InjectionPlacement.ENV, name="GATE", field="s"),),
        )
    with pytest.raises(ValueError, match="duplicate gate injection"):
        ToolDefinitionV1(
            tool_id="http:dup",
            kind=ToolKind.HTTP,
            display_name="Dup",
            hosts=("dup.example.com",),
            gate_injections=(
                gate_hdr,
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="x-gate-secret", field="s2"),
            ),
        )
    with pytest.raises(ValueError, match="both account and gate"):
        ProposedHttpToolV1(
            tool_id="http:overlap",
            display_name="Overlap",
            hosts=("overlap.example.com",),
            uses_credential=True,
            credential_injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-Secret", field="a"),),
            gate_injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="x-gate-secret", field="b"),),
        )
    with pytest.raises(ValueError, match="uses a credential"):
        ProposedHttpToolV1(
            tool_id="http:no-cred",
            display_name="No Cred",
            hosts=("nocred.example.com",),
            uses_credential=False,
            credential_injections=(acct_hdr,),
        )

    # Gate link contracts enforce team ownership, http:* tool_id, and non-empty header/query injections.
    now = datetime(2026, 11, 21, tzinfo=timezone.utc)
    actor = SubjectRefV1(kind=SubjectKind.USER, id="usr_admin")
    gate_link = AccountLinkV1(
        link_id="lnk_gate_1",
        team_id="team_a",
        tool_id="http:gitea",
        owner_kind=LinkOwnerKind.TEAM,
        owner_id="team_a",
        purpose=LinkPurpose.GATE,
        credential_key="http-gitea-gate",
        injections=(gate_hdr,),
        created_by=actor,
        created_at_utc=now,
    )
    assert gate_link.purpose is LinkPurpose.GATE
    with pytest.raises(ValueError, match="belongs to the team"):
        AccountLinkV1(
            link_id="lnk_bad_1",
            team_id="team_a",
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id="usr_alice",
            purpose=LinkPurpose.GATE,
            credential_key="k",
            injections=(gate_hdr,),
            created_by=actor,
            created_at_utc=now,
        )
    with pytest.raises(ValueError, match="Only web API tools"):
        AccountLinkV1(
            link_id="lnk_bad_2",
            team_id="team_a",
            tool_id="mcp:demo",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id="team_a",
            purpose=LinkPurpose.GATE,
            credential_key="k",
            injections=(gate_hdr,),
            created_by=actor,
            created_at_utc=now,
        )
    with pytest.raises(ValueError, match="at least one gate injection"):
        AccountLinkV1(
            link_id="lnk_bad_3",
            team_id="team_a",
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id="team_a",
            purpose=LinkPurpose.GATE,
            credential_key="k",
            injections=(),
            created_by=actor,
            created_at_utc=now,
        )
    with pytest.raises(ValueError, match="belongs to the team"):
        AccountLinkRequestV1(
            request_id="req_1",
            team_id="team_a",
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.PERSON,
            purpose=LinkPurpose.GATE,
            person_id="usr_alice",
        )
    with pytest.raises(ValueError, match="belongs to the team"):
        ProposedAccountLinkV1(tool_id="http:gitea", owner="person", purpose="Gate", link_purpose=LinkPurpose.GATE)

    # ProposedHttpToolChangeV1 and AccessProposalV1.tool_changes.
    change = ProposedHttpToolChangeV1(
        tool_id="http:gitea",
        display_name="Gitea",
        hosts=("gitea.example.com",),
        uses_credential=True,
        credential_injections=(acct_hdr,),
        gate_injections=(gate_hdr,),
        previous_definition_digest="a" * 64,
    )
    proposal = AccessProposalV1(title="Add Cloudflare gate", reason="Reach gated Gitea.", tool_changes=(change,))
    assert proposal.installs is True
    with pytest.raises(ValueError):
        ProposedHttpToolChangeV1(
            tool_id="http:gitea",
            display_name="Gitea",
            hosts=("gitea.example.com",),
            previous_definition_digest="not-a-sha256",
        )


@pytest.mark.parametrize(
    "bad_host",
    [
        "127.1",
        "127.0.1",
        "0x7f000001",
        "0xa9fea9fe",
        "2130706433",
        "0177.0.0.1",
        "127.0.0.01",
        "127.1.",
    ],
)
def test_validate_host_name_rejects_non_canonical_ipv4_literals(bad_host: str) -> None:
    """F6: non-canonical IPv4 inet_aton forms cannot bypass private_host_names checks."""

    from custom_messages.contracts.access_v2 import validate_host_name

    with pytest.raises(ValueError, match="canonical dotted-quad"):
        validate_host_name(bad_host)
