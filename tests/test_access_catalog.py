"""The tool catalog classifies every callable operation.

These tests fail when a function tool or broker action has no level, when a
definition names something that does not exist, or when a classifier would give
a lower level than the operation needs. Unclassified operations need full.
"""

from __future__ import annotations

import pytest

from access_catalog.catalog import (
    UNPARSED_COMMAND_OPERATION,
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
from ua_kernel.provider_contract import tool_name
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


def test_memory_read_tool_has_expected_catalog_classification(catalog):
    tool = catalog.tools["fn:memory_read"]
    assert tool.tool_sets == ("agent_runtime",)
    resolved = catalog.resolve_function("read_memory_facts", {"bank": "usermem", "memory_ids": [1]})
    assert resolved.tool_id == "fn:memory_read"
    assert resolved.level is READ
    assert "fn:memory_read" not in catalog.on_request
    assert "fn:memory_read" not in catalog.always_shown
    assert "read_memory_facts" not in catalog.always_shown_functions


def test_always_shown_and_key_inputs_metadata_match_real_tool_schemas(catalog):
    by_name = {tool_name(tool): tool for provider in TOOL_PROVIDERS for tool in provider.tools}
    assert catalog.always_shown_functions == {"memory", "get_known_agents", "get_available_agent_types"}
    assert not (catalog.always_shown_functions & catalog.not_offered)
    with_key_inputs = {name: binding for name, binding in catalog.functions.items() if binding.key_inputs}
    assert "memory" not in with_key_inputs, "memory is always_shown so key_inputs would be unused"
    assert "topic_tags" in with_key_inputs and "knowledge_search" in with_key_inputs
    for name, binding in with_key_inputs.items():
        assert name in by_name, f"key_inputs on non-provider function {name}"
        schema = by_name[name].tool_spec["inputSchema"]["json"]
        properties = schema.get("properties") or {}
        required = set(schema.get("required") or ())
        for field_name in binding.key_inputs:
            assert field_name in properties, f"{name}.key_inputs names unknown property {field_name!r}"
            assert field_name not in required, f"{name}.key_inputs names required property {field_name!r}"


@pytest.mark.parametrize(
    ("functions_yaml", "message"),
    [
        ("      note_read: {level: read, always_shown: 'yes'}\n", "always_shown must be a boolean"),
        ("      note_read: {level: read, always_shown: 1}\n", "always_shown must be a boolean"),
        ("      note_read: {level: read, pauses_task: 'true'}\n", "pauses_task must be a boolean"),
        ("      note_read: {level: read, key_inputs: fact_text}\n", "key_inputs must be a non-empty list"),
        ("      note_read: {level: read, key_inputs: []}\n", "key_inputs must be a non-empty list"),
        ("      note_read: {level: read, key_inputs: [a, a]}\n", "duplicate key_inputs entry"),
        ("      note_read: {level: read, key_inputs: ['  ']}\n", "non-empty strings without padding"),
    ],
)
def test_the_loader_refuses_invalid_function_presentation_metadata(tmp_path, functions_yaml, message):
    from access_catalog.catalog import CatalogError

    with pytest.raises(CatalogError, match=message):
        _function_tool_catalog(tmp_path, functions_yaml)


def test_validate_refuses_function_marked_both_not_offered_and_always_shown(tmp_path):
    from access_catalog.catalog import CatalogError, ToolCatalog

    path = tmp_path / "conflict.yaml"
    path.write_text(
        "tools:\n"
        "  - tool_id: fn:notes\n"
        "    provider: notes\n"
        "    display_name: Notes\n"
        "    functions:\n"
        "      note_read: {level: read, always_shown: true}\n"
        "not_offered:\n"
        "  - note_read\n",
        encoding="utf-8",
    )
    catalog = ToolCatalog()
    catalog.load_file(path)
    with pytest.raises(CatalogError, match="both not_offered and always_shown"):
        catalog.validate()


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


def test_execution_ssh_tools_and_change_kinds_have_expected_catalog_levels(catalog):
    expected_functions = {
        "probe_execution_ssh_host_key": READ,
        "plan_execution_ssh_target": WRITE,
        "list_execution_ssh_targets": READ,
        "create_execution_ssh_session": WRITE,
        "open_execution_ssh_session": WRITE,
        "read_execution_ssh_session": READ,
        "plan_execution_ssh_interaction": WRITE,
        "write_execution_ssh_session": WRITE,
        "resize_execution_ssh_session": WRITE,
        "close_execution_ssh_session": WRITE,
        "list_execution_ssh_sessions": READ,
        "run_execution_ssh_command": WRITE,
        "get_execution_ssh_command": READ,
        "enroll_execution_ssh_key": WRITE,
        "run_execution_ssh_sudo": WRITE,
        "upload_execution_ssh_bundle": WRITE,
    }
    for fn_name, expected_level in expected_functions.items():
        resolved = catalog.resolve_function(fn_name)
        assert resolved.tool_id == "fn:execution_control", fn_name
        assert resolved.level is expected_level, (fn_name, resolved.level, expected_level)
    expected_broker_actions = {
        "probe_execution_ssh_host_key": READ,
        "open_execution_ssh_session": WRITE,
        "read_execution_ssh_session": READ,
        "write_execution_ssh_session": WRITE,
        "resize_execution_ssh_session": WRITE,
        "close_execution_ssh_session": WRITE,
        "run_execution_ssh_command": WRITE,
        "get_execution_ssh_command": READ,
        "enroll_execution_ssh_key": WRITE,
        "run_execution_ssh_sudo": WRITE,
        "upload_execution_ssh_bundle": WRITE,
    }
    for action_name, expected_level in expected_broker_actions.items():
        resolved_broker = catalog.resolve_broker_action("execution_ssh", action_name, {})
        assert resolved_broker.tool_id == "fn:execution_control", action_name
        assert resolved_broker.operation == action_name
        assert resolved_broker.level is expected_level, (action_name, resolved_broker.level, expected_level)
    assert catalog.changes["execution_ssh_target_enroll"] == ("fn:execution_control", FULL)
    assert catalog.changes["execution_ssh_interaction"] == ("fn:execution_control", FULL)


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


def test_credential_capture_file_action_is_classified_at_write_and_aliases_normalize(catalog) -> None:
    provider = get_provider("credential_catalog")
    spec = provider.actions["credential.capture_file"]
    assert spec.returns_secret is False

    for alias in ("credential.capture_file", "credential_capture_file", "capture_file"):
        validated = provider.validate(alias, {"path": "scratch/token.txt"})
        assert validated.action == "credential.capture_file"

    resolution = catalog.resolve_broker_action("credential_catalog", "credential.capture_file", {})
    assert (resolution.tool_id, resolution.operation, resolution.level) == (
        "procedure:credentials",
        "credential.capture_file",
        WRITE,
    )


# gh api method parsing and classification ----------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["api", "repos/o/r", "-X", "GET", "-X", "DELETE"],
        ["api", "repos/o/r", "--method=GET", "--method=DELETE"],
        ["api", "graphql", "-X", "GET", "-X", "POST", "-f", "query=mutation{x}"],
        ["api", "repos/o/r", "-X", "GET", "--method=GET"],
        ["api", "repos/o/r", "--method=", "-f", "title=x"],
        ["api", "graphql", "--method=", "-f", "query=mutation{x}"],
    ],
)
def test_gh_api_rejects_repeated_or_empty_method_flags(catalog, argv) -> None:
    from access_catalog.cli_tables import CommandLineRejected, parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    with pytest.raises(CommandLineRejected):
        parse_gh_api(parsed)

    resolution = catalog.resolve_broker_action("github", "gh.exec", {"argv": argv})
    assert resolution.tool_id == "cli:github"
    assert resolution.operation == UNPARSED_COMMAND_OPERATION == "command:unparsed"
    assert resolution.command_line_rejected
    assert resolution.level is FULL
    assert resolution.source is ClassificationSource.UNREVIEWED
    assert resolution.detail


@pytest.mark.parametrize(
    ("argv", "expected_method"),
    [
        (["api", "repos/o/r/issues", "--template", "--method=GET", "-f", "title=x"], "POST"),
        (["api", "repos/o/r/issues", "--jq", "--method=GET", "-f", "title=x"], "POST"),
        (["api", "repos/o/r/issues", "-H", "--method=GET", "-f", "title=x"], "POST"),
        (["api", "repos/o/r/issues", "-f", "--method=GET"], "POST"),
        (["api", "repos/o/r/issues", "-F", "a=1"], "POST"),
        (["api", "repos/o/r/issues", "--input", "-"], "POST"),
    ],
)
def test_gh_api_hidden_method_in_value_flags_and_implicit_post_classify_full(
    catalog, argv, expected_method
) -> None:
    from access_catalog.cli_tables import parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    assert parse_gh_api(parsed).method == expected_method

    resolution = catalog.resolve_broker_action("github", "gh.exec", {"argv": argv})
    assert resolution.tool_id == "cli:github"
    assert resolution.operation == "command:api"
    assert resolution.level is FULL


@pytest.mark.parametrize(
    ("argv", "expected_method"),
    [
        (["api", "repos/o/r"], "GET"),
        (["api", "repos/o/r", "--jq", ".name"], "GET"),
        (["api", "repos/o/r", "-q", ".name"], "GET"),
        (["api", "repos/o/r", "-H", "Accept: application/vnd.github+json"], "GET"),
        (["api", "repos/o/r", "--paginate"], "GET"),
        (["api", "repos/o/r/issues", "--paginate", "--slurp"], "GET"),
        (["api", "repos/o/r", "--allow-escape-sequences"], "GET"),
        (["api", "repos/o/r", "--paginate=true", "--silent=false", "-i"], "GET"),
        (["api", "repos/o/r", "--cache", "1h", "-p", "nebula", "--template", "{{.name}}"], "GET"),
        (["api", "-X", "GET", "repos/o/r"], "GET"),
        (["api", "--method=get", "repos/o/r"], "GET"),
        (["api", "-X", "HEAD", "repos/o/r"], "HEAD"),
        # Explicit GET with -f/-F sends query parameters without a request body.
        (["api", "repos/o/r", "-X", "GET", "-f", "a=b"], "GET"),
        (["api", "repos/o/r", "-X", "GET", "-F", "a=1"], "GET"),
        (["api", "-X", "GET", "search/issues", "-f", "q=repo:o/r is:open"], "GET"),
        (["api", "--method=GET", "search/issues", "--raw-field", "q=x", "-F", "per_page=5", "--paginate"], "GET"),
        # A repo named "graphql" under repos/ is not the GraphQL endpoint.
        (["api", "repos/o/graphql"], "GET"),
    ],
)
def test_gh_api_ordinary_reads_classify_read(catalog, argv, expected_method) -> None:
    from access_catalog.cli_tables import parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    assert parse_gh_api(parsed).method == expected_method

    resolution = catalog.resolve_broker_action("github", "gh.exec", {"argv": argv})
    assert resolution.tool_id == "cli:github"
    assert resolution.operation == "command:api"
    assert resolution.level is READ


@pytest.mark.parametrize(
    ("argv", "expected_method"),
    [
        (["api", "repos/o/r/issues", "-X", "POST"], "POST"),
        (["api", "repos/o/r/issues/1", "-X", "PATCH"], "PATCH"),
        (["api", "repos/o/r/issues/1", "-X", "PUT"], "PUT"),
        (["api", "repos/o/r/issues/1", "-X", "DELETE"], "DELETE"),
        (["api", "repos/o/r", "--method= GET "], " GET "),
        # Requests that send a body on GET (--input) or HEAD (--input or -f/-F) never classify as read.
        (["api", "repos/o/r", "-X", "GET", "--input", "-"], "GET"),
        (["api", "repos/o/r", "-X", "HEAD", "--input", "-"], "HEAD"),
        (["api", "repos/o/r", "-X", "HEAD", "-f", "a=b"], "HEAD"),
        (["api", "repos/o/r", "-X", "HEAD", "-F", "a=1"], "HEAD"),
        # GraphQL endpoint always classifies as full regardless of HTTP method.
        (["api", "graphql"], "GET"),
        (["api", "graphql", "-X", "GET"], "GET"),
        (["api", "graphql", "--method=GET"], "GET"),
        (["api", "graphql", "-X", "HEAD"], "HEAD"),
        (["api", "graphql", "-X", "GET", "-f", "query=mutation{x}"], "GET"),
        (["api", "graphql", "-X", "GET", "--input", "-"], "GET"),
        (["api", "/graphql", "-X", "GET"], "GET"),
        (["api", "//graphql", "-X", "GET"], "GET"),
        (["api", "//graphql?query=x", "-X", "GET"], "GET"),
        (["api", "//api/graphql", "-X", "GET"], "GET"),
        (["api", "///GraphQL", "-X", "GET"], "GET"),
        (["api", "https://api.github.com/graphql", "-X", "GET"], "GET"),
        (["api", "https://api.github.com/GRAPHQL?query=x", "-X", "GET"], "GET"),
        (["api", "repos/../graphql", "-X", "GET"], "GET"),
        (["api", "/%67raphql", "-X", "GET"], "GET"),
        (["api", "/api/graphql", "-X", "GET"], "GET"),
        (["api", "https://github.enterprise.example/api/graphql", "-X", "GET"], "GET"),
    ],
)
def test_gh_api_writes_read_bodies_and_graphql_classify_full(catalog, argv, expected_method) -> None:
    from access_catalog.cli_tables import parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    assert parse_gh_api(parsed).method == expected_method

    resolution = catalog.resolve_broker_action("github", "gh.exec", {"argv": argv})
    assert resolution.tool_id == "cli:github"
    assert resolution.operation == "command:api"
    assert resolution.level is FULL


@pytest.mark.parametrize(
    "argv",
    [
        ["api", "repos/o/r", "--unknown-flag"],
        ["api", "repos/o/r", "-z"],
        ["api", "repos/o/r", "-5"],
        ["api", "repos/o/r", "-X"],
        ["api", "repos/o/r", "--template"],
        ["api", "repos/o/r", "--jq"],
        ["api", "repos/o/r", "-H"],
        ["api", "repos/o/r", "-f"],
        ["api", "repos/o/r", "--input"],
        ["api", "repos/o/r", "--paginate=maybe"],
        # Endpoint addresses urlsplit cannot read are refused, not raised as ValueError.
        ["api", "https://[::1/graphql", "-X", "GET"],
        ["api", "http://[x]/repos/o/r"],
        ["api", "x://["],
        ["api", "https://a\u2100b/repos/o/r"],
    ],
)
def test_gh_api_rejects_unknown_or_malformed_flags(catalog, argv) -> None:
    from access_catalog.cli_tables import CommandLineRejected, parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    with pytest.raises(CommandLineRejected):
        parse_gh_api(parsed)

    resolution = catalog.resolve_broker_action("github", "gh.exec", {"argv": argv})
    assert resolution.tool_id == "cli:github"
    assert resolution.operation == UNPARSED_COMMAND_OPERATION == "command:unparsed"
    assert resolution.command_line_rejected
    assert resolution.level is FULL
    assert resolution.source is ClassificationSource.UNREVIEWED
    assert resolution.detail


def test_gh_api_body_flags_match_gh_yaml_and_position_blind_helpers_are_removed() -> None:
    from access_catalog.cli_commands import ParsedCommandLine
    from access_catalog.cli_tables import _GH_API_BODY_FLAGS

    rules = load_cli_policy("gh").rules_for("api")
    assert _GH_API_BODY_FLAGS == rules.field_flags | rules.stdin_only_flags
    assert not hasattr(ParsedCommandLine, "flag_values")
    assert not hasattr(ParsedCommandLine, "has_flag")


def _closed_loopback_proxy_url() -> str:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _run_offline_gh_api(argv: list[str], tmp_path, *, stdin_text: str = "") -> str:
    import os
    import subprocess

    proxy = _closed_loopback_proxy_url()
    config_dir = tmp_path / "gh-config"
    config_dir.mkdir(exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "GH_TOKEN": "dummy-token-for-offline-test",
        "GH_HOST": "nonexistent.invalid",
        "GH_CONFIG_DIR": str(config_dir),
        "GH_DEBUG": "api",
        "HTTP_PROXY": proxy,
        "HTTPS_PROXY": proxy,
        "NO_PROXY": "",
    }
    proc = subprocess.run(
        ["gh", *argv],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=10,
        check=False,
    )
    return f"{proc.stdout}\n{proc.stderr}"


def _extract_gh_debug_method(output: str) -> str | None:
    import re

    match = re.search(r"^> ([A-Z]+) \S+ HTTP/1\.1$", output, flags=re.MULTILINE)
    return match.group(1) if match else None


def _gh_debug_request_has_body(output: str) -> bool:
    """Whether GH_DEBUG=api logged a Content-Length header or request body bytes."""

    lines = output.splitlines()
    start = next((idx for idx, line in enumerate(lines) if line.startswith("> ") and line.endswith(" HTTP/1.1")), None)
    if start is None:
        return False
    idx = start + 1
    while idx < len(lines) and lines[idx].startswith("> "):
        if lines[idx].lower().startswith("> content-length:"):
            return True
        idx += 1
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    while idx < len(lines) and not lines[idx].startswith("* "):
        if lines[idx].strip():
            return True
        idx += 1
    return False


@pytest.mark.parametrize(
    ("argv", "stdin_text"),
    [
        (["api", "repos/o/r"], ""),
        (["api", "repos/o/r", "-X", "GET"], ""),
        (["api", "-X", "GET", "search/issues", "-f", "q=repo:o/r", "-F", "per_page=5"], ""),
        (["api", "repos/o/r", "--method=HEAD"], ""),
        (["api", "repos/o/r", "-X", "HEAD", "-f", "a=b"], ""),
        (["api", "repos/o/r", "-X", "GET", "--input", "-"], '{"x":1}'),
        (["api", "repos/o/r", "-X", "DELETE"], ""),
        (["api", "repos/o/r", "--method=PATCH"], ""),
        (["api", "repos/o/r", "--method=PUT"], ""),
        (["api", "repos/o/r/issues", "--template", "--method=GET", "-f", "title=x"], ""),
        (["api", "repos/o/r/issues", "--jq", "--method=GET", "-f", "title=x"], ""),
        (["api", "repos/o/r/issues", "-H", "X-Test: --method=GET", "-f", "title=x"], ""),
        (["api", "repos/o/r/issues", "-f", "--method=GET"], ""),
        (["api", "repos/o/r/issues", "-F", "a=1"], ""),
        (["api", "repos/o/r/issues", "--input", "-"], "{}"),
        (["api", "repos/o/r", "--paginate=true"], ""),
        (["api", "repos/o/r", "--paginate=false"], ""),
        (["api", "repos/o/r", "--jq=.name", "--include=true"], ""),
        (["api", "repos/o/r", "--silent=true"], ""),
        (["api", "graphql", "-f", "query={viewer{login}}"], ""),
        (["api", "graphql", "-X", "GET", "-f", "query=x"], ""),
    ],
)
def test_gh_api_method_matches_real_gh_wire_request(tmp_path, argv, stdin_text) -> None:
    import shutil

    if shutil.which("gh") is None:
        pytest.skip("gh binary not on PATH")

    from access_catalog.cli_tables import gh_api_level, parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    call = parse_gh_api(parsed)
    output = _run_offline_gh_api(argv, tmp_path, stdin_text=stdin_text)
    wire_method = _extract_gh_debug_method(output)
    assert wire_method is not None, f"expected gh to emit an HTTP request line, got:\n{output}"
    assert call.method == wire_method
    if gh_api_level(call) is READ:
        assert not _gh_debug_request_has_body(output), (
            f"read-classified gh api call emitted a Content-Length or request body:\n{output}"
        )


def test_gh_api_body_presence_matches_real_gh_for_get_and_head(tmp_path) -> None:
    import shutil

    if shutil.which("gh") is None:
        pytest.skip("gh binary not on PATH")

    from access_catalog.cli_tables import gh_api_level, parse_command_line, parse_gh_api

    policy = load_cli_policy("gh")

    get_fields = ["api", "-X", "GET", "search/issues", "-f", "q=repo:o/r", "-F", "per_page=5"]
    get_fields_out = _run_offline_gh_api(get_fields, tmp_path)
    assert gh_api_level(parse_gh_api(parse_command_line(get_fields, policy.table))) is READ
    assert not _gh_debug_request_has_body(get_fields_out)

    head_fields = ["api", "-X", "HEAD", "repos/o/r", "-f", "a=b"]
    head_fields_out = _run_offline_gh_api(head_fields, tmp_path)
    assert gh_api_level(parse_gh_api(parse_command_line(head_fields, policy.table))) is FULL
    assert _gh_debug_request_has_body(head_fields_out)

    get_input = ["api", "-X", "GET", "repos/o/r", "--input", "-"]
    get_input_out = _run_offline_gh_api(get_input, tmp_path, stdin_text='{"x":1}')
    assert gh_api_level(parse_gh_api(parse_command_line(get_input, policy.table))) is FULL
    assert _gh_debug_request_has_body(get_input_out)


@pytest.mark.parametrize(
    ("argv", "expected_wire_method"),
    [
        (["api", "repos/o/r", "-X", "GET", "-X", "DELETE"], "DELETE"),
        (["api", "repos/o/r", "--method=GET", "--method=DELETE"], "DELETE"),
        (["api", "graphql", "-X", "GET", "-X", "POST", "-f", "query=x"], "POST"),
        (["api", "repos/o/r", "--method=", "-f", "title=x"], "GET"),
    ],
)
def test_gh_api_refuses_audit_probes_that_real_gh_would_send(tmp_path, argv, expected_wire_method) -> None:
    import shutil

    if shutil.which("gh") is None:
        pytest.skip("gh binary not on PATH")

    from access_catalog.cli_tables import CommandLineRejected, parse_command_line, parse_gh_api

    output = _run_offline_gh_api(argv, tmp_path)
    assert _extract_gh_debug_method(output) == expected_wire_method

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    with pytest.raises(CommandLineRejected):
        parse_gh_api(parsed)


@pytest.mark.parametrize(
    "argv",
    [
        ["api", "repos/o/r", "--unknown-flag"],
        ["api", "repos/o/r", "-5"],
        ["api", "repos/o/r", "-X"],
        ["api", "repos/o/r", "--template"],
        ["api", "repos/o/r", "--paginate=maybe"],
    ],
)
def test_gh_api_errors_send_no_request_in_real_gh(tmp_path, argv) -> None:
    import shutil

    if shutil.which("gh") is None:
        pytest.skip("gh binary not on PATH")

    from access_catalog.cli_tables import CommandLineRejected, parse_command_line, parse_gh_api

    output = _run_offline_gh_api(argv, tmp_path)
    assert _extract_gh_debug_method(output) is None

    policy = load_cli_policy("gh")
    parsed = parse_command_line(argv, policy.table)
    with pytest.raises(CommandLineRejected):
        parse_gh_api(parsed)


def test_gh_api_flag_tables_cover_installed_gh_help() -> None:
    import re
    import shutil
    import subprocess

    if shutil.which("gh") is None:
        pytest.skip("gh binary not on PATH")

    from access_catalog.cli_tables import _GH_API_BOOL_FLAGS, _GH_API_VALUE_FLAGS

    proc = subprocess.run(["gh", "api", "--help"], text=True, capture_output=True, timeout=10, check=True)
    in_flags = False
    seen_flags: set[str] = set()
    for line in proc.stdout.splitlines():
        if line in {"FLAGS", "INHERITED FLAGS"}:
            in_flags = True
            continue
        if in_flags and line and not line.startswith(" "):
            in_flags = False
            continue
        if not in_flags or not line.strip():
            continue
        match = re.match(r"^\s+(?:(-[A-Za-z]),\s+)?(--[a-z0-9-]+)(?:\s+(\S+))?\s{2,}", line)
        assert match is not None, f"could not parse gh api --help flag line: {line!r}"
        short_flag, long_flag, value_type = match.groups()
        target = _GH_API_VALUE_FLAGS if value_type else _GH_API_BOOL_FLAGS
        assert long_flag in target, f"{long_flag} missing from expected gh api flag table"
        seen_flags.add(long_flag)
        if short_flag:
            assert short_flag in target, f"{short_flag} missing from expected gh api flag table"
            seen_flags.add(short_flag)
    assert "--method" in seen_flags and "--paginate" in seen_flags


def test_classify_http_request_strips_fragments_and_fails_closed_on_malformed_urls() -> None:
    from access_catalog.http_routes import classify_http_request

    tool = ToolDefinitionV1(
        tool_id="http:example",
        kind=ToolKind.HTTP,
        display_name="Example",
        hosts=("api.example.test",),
        routes=(
            HttpRouteV1(name="admin.reset", method="POST", path="/v1/admin/reset", level=FULL),
        ),
    )

    for target in (
        "/v1/admin/reset#frag",
        "/v1/admin/reset#frag?ignored=1",
        "/v1/admin/reset?x=1#frag",
        "https://api.example.test/v1/admin/reset#frag",
    ):
        resolved = classify_http_request(tool, "POST", target)
        assert (resolved.operation, resolved.level) == ("route:admin.reset", FULL), target

    malformed = classify_http_request(tool, "GET", "https://[::1/v1/admin/reset")
    assert malformed.tool_id == "http:example"
    assert malformed.operation == "get:unrecognized_path"
    assert malformed.level is FULL
    assert malformed.source is ClassificationSource.UNREVIEWED


def test_web_origin_and_resolve_http_handle_malformed_urls_ipv6_and_port_zero(catalog) -> None:
    from urllib.parse import urlsplit

    from access_catalog.catalog import UNLISTED_WEB_TOOL, web_origin

    assert web_origin("http://[bad/path") is None
    assert web_origin("http://example.test:0/path") is None
    assert web_origin("http://example.test:notaport/path") is None
    ipv6_origin = web_origin("http://[::1]:11235/crawl")
    assert ipv6_origin == "http://[::1]:11235"
    assert urlsplit(ipv6_origin).hostname == "::1"

    resolved = catalog.resolve_http("GET", "https://[::1/v1/items")
    assert resolved.tool_id == UNLISTED_WEB_TOOL
    assert resolved.operation == "get:unrecognized_url"
    assert resolved.level is FULL
    assert resolved.source is ClassificationSource.UNREVIEWED


def test_tool_setup_provider_is_not_secure_cli_callable() -> None:
    from custom_tools.secure_cli_tool import _secure_cli_impl

    assert "tool_setup" in list_providers()
    assert "tool_setup" not in list_providers(secure_cli_only=True)
    result = _secure_cli_impl("tool_setup", "status", {"tool_ids": ["cli:github"]}, "test")
    assert result["status"] == "error"
    assert "dedicated function tools" in result["content"][0]["text"]


def test_cli_unknown_command_with_flags_needs_full_and_dangling_global_value_flag_rejected() -> None:
    from access_catalog.cli_commands import (
        CliCommandTable,
        CommandLineRejected,
        classify_command_line,
        parse_command_line,
    )

    table = CliCommandTable(
        cli="gog",
        commands={"gmail.list": READ},
        global_flags=frozenset({"--help", "--version"}),
        global_flags_with_value=frozenset({"--account"}),
    )
    # Unknown subcommand with trailing or global flags must classify as FULL, never READ.
    assert classify_command_line(parse_command_line(["unknown_danger", "--force"], table), table) is FULL
    assert (
        classify_command_line(
            parse_command_line(["--account", "alice@example.com", "unknown_danger"], table), table
        )
        is FULL
    )
    # Pure global flags with no remaining command words remain READ.
    assert classify_command_line(parse_command_line(["--version"], table), table) is READ
    # Global value flag missing its value must be rejected.
    with pytest.raises(CommandLineRejected, match="requires a value"):
        parse_command_line(["--account"], table)


def test_http_routes_prevent_percent_encoding_control_char_and_empty_path_downgrades() -> None:
    from access_catalog.http_routes import classify_http_request

    tool = ToolDefinitionV1(
        tool_id="http:example",
        kind=ToolKind.HTTP,
        display_name="Example",
        hosts=("api.example.test",),
        routes=(
            HttpRouteV1(name="admin.panel", method="GET", path="/api/admin", level=FULL),
            HttpRouteV1(name="items.read", method="GET", path="/api/items/{id}", level=READ),
        ),
    )

    # Percent-encoded ASCII letters must still match the restricted route (FULL).
    encoded = classify_http_request(tool, "GET", "https://api.example.test/api/%61dmin")
    assert (encoded.operation, encoded.level) == ("route:admin.panel", FULL)

    # Double-encoding, malformed escapes, literal control chars, and empty paths fail closed to FULL.
    for target in (
        "https://api.example.test/api/%252e%252e/admin",
        "https://api.example.test/api/%2",
        "https://api.example.test/api/admin%00",
        "/api/admin\x00",
        "/api/admin\r\n",
        "",
        "?only=query",
    ):
        resolved = classify_http_request(tool, "GET", target)
        assert resolved.level is FULL, f"{target!r} downgraded to {resolved}"
        assert resolved.source is ClassificationSource.UNREVIEWED

    # Legitimate percent-encoded placeholder values and root-less origin URLs continue to work.
    assert classify_http_request(tool, "GET", "https://api.example.test/api/items/hello%20world").level is READ
    assert classify_http_request(tool, "GET", "https://api.example.test").level is READ


def test_resolve_http_rejects_non_http_schemes_and_invalid_ports(catalog) -> None:
    from access_catalog.catalog import UNLISTED_WEB_TOOL

    for bad_url in (
        "ftp://api.github.com/repos",
        "file://api.github.com/etc/passwd",
        "https://api.github.com:99999/repos",
        "https://api.github.com:0/repos",
    ):
        resolved = catalog.resolve_http("GET", bad_url)
        assert resolved.tool_id == UNLISTED_WEB_TOOL, bad_url
        assert resolved.level is FULL
        assert resolved.source is ClassificationSource.UNREVIEWED


def test_mcp_prefix_matching_prefers_longest_prefix_and_rejects_duplicates() -> None:
    from types import SimpleNamespace

    from access_catalog.catalog import CatalogError, ToolCatalog

    def _record(name: str, prefix: str, op_name: str):
        return SimpleNamespace(
            descriptor=SimpleNamespace(
                connection_name=name,
                tool_name_prefix=prefix,
                credential_injections=(),
            ),
            operations=(
                SimpleNamespace(
                    operation_name=op_name,
                    operation_digest="d" * 64,
                    description="",
                ),
            ),
        )

    cat = ToolCatalog()
    cat.add_mcp_tool(_record("git", "git", "status"))
    cat.add_mcp_tool(_record("github", "git_hub", "delete_repo"))

    resolved = cat.resolve_function("git_hub_delete_repo")
    assert resolved.tool_id == "mcp:github"
    assert resolved.operation == "delete_repo"

    with pytest.raises(CatalogError, match="MCP tool prefix"):
        cat.add_mcp_tool(_record("git_dup", "git", "other"))


def test_instance_tools_private_hosts_and_proposed_filename_validation() -> None:
    from access_catalog.catalog import CatalogError
    from access_catalog.instance_tools import private_host_names, proposed_tool_filename

    flagged = private_host_names(
        [
            "localhost.",
            "printer.local.",
            "metadata.google.internal.",
            "[::1]",
            "fe80::1%eth0",
            "::ffff:127.0.0.1",
            "0.0.0.0",
            "100.64.0.1",
            "api.github.com",
        ]
    )
    assert "api.github.com" not in flagged
    assert len(flagged) == 8

    assert proposed_tool_filename("http:demo") == "proposed-http-demo.yaml"
    for bad_id in ("http:../../etc/evil", "http:a/b", "http:a..b", "bad"):
        with pytest.raises(CatalogError, match="Invalid tool id"):
            proposed_tool_filename(bad_id)
