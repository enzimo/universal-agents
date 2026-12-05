"""Static ratchets for runtime boundaries and composition hosts."""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

# Services whose staged plans are applied through apply_change
# (access_control.changes): they describe a plan and apply it with the
# approval they are given, and never decide authority themselves.
CHANGE_SERVICES = (
    ("custom_agents/runtime_restart_service.py", "RuntimeRestartService"),
    ("custom_agents/runtime_settings_service.py", "RuntimeSettingsService"),
    ("custom_agents/generated_agent_provisioning.py", "GeneratedAgentProvisioningService"),
    ("custom_agents/skill_installation.py", "SkillInstallationService"),
    ("custom_agents/skill_uninstallation.py", "SkillUninstallationService"),
    ("custom_agents/mcp_hosting_changes.py", "HostedMCPServerChangeService"),
    ("custom_agents/execution_changes.py", "ManagedServiceChangeService"),
    ("custom_agents/execution_changes.py", "SSHTargetEnrollChangeService"),
    ("custom_agents/execution_changes.py", "SSHInteractionChangeService"),
    ("custom_agents/system_schedule_changes.py", "SystemScheduleChangeService"),
)
OLD_AUTHORITY_MODULE_PREFIXES = (
    "custom_agents.authorization",
    "custom_agents.permission_",
    "custom_agents.persistent_permission_policy",
    "custom_agents.admin_elevation",
    "storage.permission_repository",
)

CATALOG_DEPENDENT_CANARY_MARKERS = (
    "GeneratedAgentProvisioningService(",
    "SkillInstallationService(",
)
# The old permission system, removed in access Phase 4d. Its replacement is
# access_control plus custom_agents.access_runtime.
OLD_PERMISSION_SYSTEM_PATHS = (
    "custom_agents/admin_elevation.py",
    "custom_agents/authorization.py",
    "custom_agents/authorization_access_request.py",
    "custom_agents/authorization_administration.py",
    "custom_agents/authorization_administration_outcomes.py",
    "custom_agents/authorization_compatibility.py",
    "custom_agents/authorization_lifecycle_compatibility.py",
    "custom_agents/authorization_message_compatibility.py",
    "custom_agents/authorization_protocol.py",
    "custom_agents/authorization_provider.py",
    "custom_agents/authorization_rollout.py",
    "custom_agents/authorization_snapshot_distribution.py",
    "custom_agents/cedar_authorization.py",
    "custom_agents/delegated_interrupt_runtime.py",
    "custom_agents/delegated_tool_policy.py",
    "custom_agents/emergency_deny.py",
    "custom_agents/framework_invocation_target.py",
    "custom_agents/human_interactions.py",
    "custom_agents/permission_control_plane.py",
    "custom_agents/permission_delegation.py",
    "custom_agents/permission_message_runtime.py",
    "custom_agents/permission_resume_authority.py",
    "custom_agents/permission_user_approval.py",
    "custom_agents/permission_workflow.py",
    "custom_agents/persistent_permission_policy.py",
    "custom_agents/task_steering_dispatch.py",
    "custom_messages/contracts/authorization_user_copy.py",
    "custom_messages/contracts/authorization_v1.py",
    "custom_messages/contracts/human_interaction_v1.py",
    "custom_messages/permission_workflow.py",
    "custom_tools/providers/permissions.py",
    "scripts/reset_permission_storage.py",
    "storage/human_interaction_repository.py",
    "storage/permission_ports.py",
    "storage/permission_repository.py",
    "storage/permission_schema.py",
    # The last part of 4d-5: the old schemas, definitions, tools and the
    # Rust evaluator's version 1 protocol.
    "data/schemas/authorization",
    "ua_definitions/authorization",
    "scripts/emergency_deny_sign.py",
    "scripts/export_authorization_schemas.py",
    "scripts/verify_authorization_compatibility.py",
    "scripts/verify_authorization_lifecycle_compatibility.py",
    "scripts/verify_authorization_message_compatibility.py",
    "rust/ua-cedar-authorizer/src/message_compatibility.rs",
)


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
    return imported


def _runtime_imports(
    path: Path, *, package: str | None = None, deferred: bool = True
) -> list[str]:
    """Collect imports that execute at runtime, excluding TYPE_CHECKING blocks.

    With ``package`` (the importing module's package), relative imports are
    resolved against it. Without ``deferred``, imports inside functions (a
    package's lazy ``__getattr__``) are left out.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []

    def visit(node: ast.AST) -> None:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for child in node.orelse:
                visit(child)
            return
        if not deferred and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.ImportFrom) and node.level and package is not None:
            base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
            if node.module:
                imported.append(f"{base}.{node.module}")
            else:
                imported.extend(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return imported


def _loads_agent_catalog_composition(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name == "custom_agents.agent_catalog" for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and (
            node.module == "custom_agents.agent_catalog"
            or (
                node.module == "custom_agents"
                and any(alias.name == "agent_catalog" for alias in node.names)
            )
        ):
            return True
    return False


@cache
def _runtime_module_graph() -> dict[str, set[str]]:
    paths = [
        path
        for path in REPO_ROOT.rglob("*.py")
        if not any(
            part in {".venv", "tests", "target", "node_modules", "deleteme"}
            for part in path.relative_to(REPO_ROOT).parts
        )
    ]
    modules = {
        (
            ".".join(path.relative_to(REPO_ROOT).parts[:-1])
            if path.name == "__init__.py"
            else ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        ): path
        for path in paths
    }
    graph = {module: set() for module in modules}
    for module, path in modules.items():
        is_package = path.name == "__init__.py"
        # A package's __init__ runs when any of its submodules is imported,
        # and then only what is outside its functions.
        for imported in _runtime_imports(
            path,
            package=module if is_package else module.rpartition(".")[0],
            deferred=not is_package,
        ):
            target = max(
                (
                    candidate
                    for candidate in modules
                    if imported == candidate or imported.startswith(candidate + ".")
                ),
                key=len,
                default=None,
            )
            if target and target != module:
                graph[module].add(target)
                # Importing a.b.c first runs a/__init__ and a/b/__init__, unless
                # they already ran because the importer is inside them. A
                # storage module importing a gateway package's domain module
                # ran that package's __init__, which loaded a service that
                # imported the storage module back.
                graph[module].update(
                    _parent_packages(target, modules) - _parent_packages(module, modules) - {module}
                )
    return graph


def _parent_packages(module: str, modules: dict[str, Path]) -> set[str]:
    parts = module.split(".")
    return {".".join(parts[:end]) for end in range(1, len(parts))} & modules.keys()


def _strongly_connected_components(
    graph: dict[str, set[str]],
) -> list[frozenset[str]]:
    next_index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    low_links: dict[str, int] = {}
    components: list[frozenset[str]] = []

    def visit(module: str) -> None:
        nonlocal next_index
        indices[module] = next_index
        low_links[module] = next_index
        next_index += 1
        stack.append(module)
        on_stack.add(module)
        for dependency in graph[module]:
            if dependency not in indices:
                visit(dependency)
                low_links[module] = min(low_links[module], low_links[dependency])
            elif dependency in on_stack:
                low_links[module] = min(low_links[module], indices[dependency])
        if low_links[module] != indices[module]:
            return
        component: set[str] = set()
        while stack:
            dependency = stack.pop()
            on_stack.remove(dependency)
            component.add(dependency)
            if dependency == module:
                break
        if len(component) > 1:
            components.append(frozenset(component))

    for module in graph:
        if module not in indices:
            visit(module)
    return components


def _has_dependency_path(graph: dict[str, set[str]], source: str, target: str) -> bool:
    pending = [source]
    visited = {source}
    while pending:
        current = pending.pop()
        for dependency in graph[current]:
            if dependency == target:
                return True
            if dependency not in visited:
                visited.add(dependency)
                pending.append(dependency)
    return False


@pytest.mark.parametrize(
    ("downstream", "upstream"),
    (
        (
            "secure_tool_broker.credential_automations",
            "secure_tool_broker.executors",
        ),
        ("secure_tool_broker.xurl_executor", "secure_tool_broker.hub_cli_executor"),
        ("custom_agents.runtime_setting_registry", "custom_agents.runtime_settings_service"),
        ("assistant_gateway.adapter_host.service", "storage.adapter_host_repository"),
        # Every transfer section imports the team id mapping, and the gateway's /upgrade command
        # reaches the sections; choosing the id (onboarding's rule, the receipt) lives apart.
        ("team_transfer.team_ids", "assistant_gateway.onboarding_engine"),
        ("team_transfer.sections", "team_transfer.team_id_choice"),
    ),
)
def test_resolved_runtime_import_cycles_cannot_return(
    downstream: str, upstream: str
) -> None:
    graph = _runtime_module_graph()

    assert not _has_dependency_path(graph, downstream, upstream)


def test_production_runtime_import_graph_is_acyclic() -> None:
    assert _strongly_connected_components(_runtime_module_graph()) == []


def test_the_adapter_host_store_imports_before_the_gateway_package() -> None:
    """It failed with a circular import when nothing had loaded ``assistant_gateway.adapter_host`` yet."""

    completed = subprocess.run(
        [sys.executable, "-c", "import storage.adapter_host_repository"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("downstream", "forbidden_upstream"),
    (
        ("custom_agents.strands_agent", "custom_agents.strands_team"),
        ("custom_agents.sdk.strands.mcp", "custom_tools.registry"),
        ("custom_tools.non_interactive_shell", "custom_tools.registry"),
        ("custom_tools.python_env_tool", "custom_tools.registry"),
    ),
)
def test_removed_runtime_back_imports_cannot_return(
    downstream: str,
    forbidden_upstream: str,
) -> None:
    assert forbidden_upstream not in _runtime_module_graph()[downstream]


def test_obsolete_aggregate_tool_paths_stay_deleted() -> None:
    assert not (REPO_ROOT / "custom_tools/strands_tools.py").exists()
    assert not (REPO_ROOT / "custom_agents/tool_runtime_context.py").exists()


def test_obsolete_phase_4b_module_paths_stay_deleted() -> None:
    obsolete = (
        "assistant_gateway/http_hosting.py",
        "custom_agents/identifiers.py",
        "custom_agents/managed_mcp_server.py",
        "custom_agents/mcp_connections.py",
        "custom_agents/mcp_hosting.py",
        "custom_agents/permission_models.py",
        "assistant_gateway/facade.py",
        "assistant_gateway/facade_context.py",
        "assistant_gateway/website_facade.py",
        "assistant_gateway/interactive_apps/session_commands.py",
    )

    assert [path for path in obsolete if (REPO_ROOT / path).exists()] == []


def test_old_permission_system_paths_stay_deleted() -> None:
    assert [path for path in OLD_PERMISSION_SYSTEM_PATHS if (REPO_ROOT / path).exists()] == []


def test_secure_broker_import_does_not_load_runtime_host_packages() -> None:
    probe = """
import sys
import secure_tool_broker.service

forbidden_prefixes = (
    "assistant_gateway",
    "custom_agents",
    "custom_tools",
    "strands",
)
loaded = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
if loaded:
    raise SystemExit("broker import loaded runtime hosts: " + ", ".join(loaded))
"""

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_tool_providers_do_not_import_catalog_composition() -> None:
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "custom_tools/providers").glob("*.py"):
        for imported in _runtime_imports(path):
            if imported == "custom_agents.agent_catalog":
                violations.append((path.name, imported))

    assert violations == []


def test_tool_provider_modules_remain_bounded() -> None:
    violations: list[tuple[str, int]] = []
    for path in (REPO_ROOT / "custom_tools/providers").glob("[!_]*.py"):
        statement_count = sum(
            isinstance(node, ast.stmt)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
        if statement_count > 650:
            violations.append((path.name, statement_count))

    assert violations == []


def test_cross_process_message_kernel_does_not_import_runtime_hosts() -> None:
    forbidden_prefixes = (
        "assistant_gateway",
        "custom_agents",
        "custom_tools",
        "custom_transport",
        "secure_tool_broker",
        "storage",
    )
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "custom_messages").rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden_prefixes):
                violations.append((path.name, imported))

    assert violations == []


def test_agent_runtime_does_not_import_concrete_remote_runtime_hosts() -> None:
    forbidden_prefixes = (
        "assistant_gateway.gateway",
        "secure_tool_broker.executors",
        "secure_tool_broker.service",
    )
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "custom_agents").rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), imported))

    assert violations == []


def test_standalone_capability_canaries_load_catalog_composition_root() -> None:
    violations: list[str] = []
    for path in (REPO_ROOT / "tests").glob("live*.py"):
        source = path.read_text(encoding="utf-8")
        if not any(marker in source for marker in CATALOG_DEPENDENT_CANARY_MARKERS):
            continue
        if not _loads_agent_catalog_composition(path):
            violations.append(path.name)

    assert violations == []


def test_broker_does_not_import_agent_gateway_or_strands_runtimes() -> None:
    forbidden_prefixes = ("assistant_gateway", "custom_agents", "strands")
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "secure_tool_broker").rglob("*.py"):
        for imported in _imports(path):
            relative_path = str(path.relative_to(REPO_ROOT))
            if imported.startswith(forbidden_prefixes):
                violations.append((relative_path, imported))

    assert violations == []


def test_mcp_control_plane_is_runtime_neutral() -> None:
    forbidden_prefixes = (
        "assistant_gateway",
        "custom_agents",
        "custom_tools",
        "secure_tool_broker",
        "storage",
        "strands",
    )
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "mcp_control").rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), imported))

    assert violations == []


def test_authorized_operation_kernel_remains_transport_and_domain_neutral() -> None:
    kernel = REPO_ROOT / "custom_agents/governance/authorized_operations.py"
    forbidden_prefixes = (
        "assistant_gateway",
        "custom_agents",
        "custom_messages",
        "custom_tools",
        "custom_transport",
        "secure_tool_broker",
        "storage",
    )

    violations = [
        imported
        for imported in _runtime_imports(kernel)
        if imported.startswith(forbidden_prefixes)
    ]

    assert violations == []


@pytest.mark.parametrize(("relative_path", "class_name"), CHANGE_SERVICES)
def test_change_services_describe_and_apply_without_deciding_authority(
    relative_path: str,
    class_name: str,
) -> None:
    path = REPO_ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    class_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = {node.name: node for node in class_node.body if isinstance(node, ast.FunctionDef)}
    assert {"describe", "apply"} <= set(methods)
    assert [argument.arg for argument in methods["apply"].args.args] == ["self", "change_id", "approval"]
    assert not [name for name in _imports(path) if name.startswith(OLD_AUTHORITY_MODULE_PREFIXES)]


@pytest.mark.parametrize(
    "relative_path",
    [relative_path for relative_path, _ in CHANGE_SERVICES],
)
def test_change_services_do_not_reintroduce_kernel_helpers(
    relative_path: str,
) -> None:
    tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    forbidden_helpers = {
        "_actor",
        "_atomic_write",
        "_atomic_write_json",
        "_bytes_hash",
        "_canonical_json",
        "_current_task_id",
        "_json_hash",
        "_load_plan",
        "_plan_digest",
    }
    module_functions = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert module_functions.isdisjoint(forbidden_helpers)


def test_website_capabilities_cannot_flatten_into_the_core_application() -> None:
    website_tree = ast.parse(
        (REPO_ROOT / "assistant_gateway/application/website_application.py").read_text(
            encoding="utf-8"
        )
    )
    facet_class_names = {
        "WebIdentityApplication",
        "WebSessionApplication",
        "WebOperationsApplication",
    }
    facet_methods = {
        node.name
        for class_node in website_tree.body
        if isinstance(class_node, ast.ClassDef) and class_node.name in facet_class_names
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    core_tree = ast.parse(
        (REPO_ROOT / "assistant_gateway/application/gateway_application.py").read_text(
            encoding="utf-8"
        )
    )
    core_class = next(
        node
        for node in core_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GatewayApplication"
    )
    core_methods = {
        node.name
        for node in core_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert facet_methods
    assert core_methods.isdisjoint(facet_methods)

    adapter_tree = ast.parse(
        (REPO_ROOT / "assistant_gateway/interactive_apps/website.py").read_text(
            encoding="utf-8"
        )
    )
    flat_calls = {
        node.attr
        for node in ast.walk(adapter_tree)
        if isinstance(node, ast.Attribute)
        and node.attr in facet_methods
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "application"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "self"
    }
    assert flat_calls == set()


def test_gateway_application_layer_is_runtime_neutral() -> None:
    forbidden_prefixes = (
        "assistant_gateway.config",
        "assistant_gateway.gateway",
        "assistant_gateway.store",
        "custom_agents",
        "secure_tool_broker",
        "storage",
        "nats",
        "aiohttp",
        "httpx",
    )
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "assistant_gateway/application").rglob("*.py"):
        for imported in _runtime_imports(path):
            if imported.startswith(forbidden_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), imported))

    assert violations == []


def test_public_application_contracts_remain_typed_and_persistence_neutral() -> None:
    contract_paths = (
        REPO_ROOT / "assistant_gateway/application/gateway_application.py",
        REPO_ROOT / "assistant_gateway/application/route_context.py",
        REPO_ROOT / "assistant_gateway/application/procedures.py",
        REPO_ROOT / "assistant_gateway/application/access_reviews.py",
        REPO_ROOT / "assistant_gateway/application/website_application.py",
        REPO_ROOT / "custom_messages/contracts/installed_permissions_v1.py",
    )
    forbidden_import_prefixes = (
        "assistant_gateway.domain",
        "assistant_gateway.ports.repositories",
        "assistant_gateway.store",
        "storage",
    )
    violations: list[str] = []

    def annotation_uses(annotation: ast.expr | None, name: str) -> bool:
        return annotation is not None and any(
            isinstance(node, ast.Name) and node.id == name
            for node in ast.walk(annotation)
        )

    for path in contract_paths:
        relative_path = str(path.relative_to(REPO_ROOT))
        for imported in _runtime_imports(path):
            if imported.startswith(forbidden_import_prefixes):
                violations.append(f"{relative_path}: imports {imported}")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for class_node in (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
        ):
            for node in class_node.body:
                if isinstance(node, ast.AnnAssign):
                    for forbidden_name in ("Any", "dict"):
                        if annotation_uses(node.annotation, forbidden_name):
                            violations.append(
                                f"{relative_path}:{class_node.name} field uses "
                                f"{forbidden_name}"
                            )
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("_") and not node.name.startswith("__"):
                    continue
                if node.args.kwarg is not None:
                    violations.append(
                        f"{relative_path}:{class_node.name}.{node.name} uses **kwargs"
                    )
                annotations = [
                    argument.annotation
                    for argument in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    )
                ] + [node.returns]
                for forbidden_name in ("Any", "dict"):
                    if any(
                        annotation_uses(annotation, forbidden_name)
                        for annotation in annotations
                    ):
                        violations.append(
                            f"{relative_path}:{class_node.name}.{node.name} uses "
                            f"{forbidden_name}"
                        )

    assert violations == []


def test_user_gateway_remains_a_lifecycle_and_composition_host() -> None:
    tree = ast.parse(
        (REPO_ROOT / "assistant_gateway/gateway.py").read_text(encoding="utf-8")
    )
    gateway_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UserGateway"
    )
    method_names = {
        node.name
        for node in gateway_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert method_names == {
        "__init__",
        "bind_event_sink",
        "connect",
        "close",
        "__aenter__",
        "__aexit__",
    }


def test_user_gateway_does_not_reintroduce_web_identity_forwarders() -> None:
    tree = ast.parse(
        (REPO_ROOT / "assistant_gateway/gateway.py").read_text(encoding="utf-8")
    )
    gateway_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UserGateway"
    )
    method_names = {
        node.name
        for node in gateway_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert method_names.isdisjoint(
        {
            "activate_web_user_enrollment_token",
            "consume_web_user_invite",
            "is_web_chat_user_active",
            "issue_web_user_enrollment_token",
            "resolve_web_user_token",
            "revoke_pending_web_user_enrollment_token",
        }
    )


def test_generated_agent_provisioning_does_not_reabsorb_runtime_hydration() -> None:
    generated_tree = ast.parse(
        (REPO_ROOT / "custom_agents/generated_agent_provisioning.py").read_text(
            encoding="utf-8"
        )
    )
    generated_functions = {
        node.name
        for node in generated_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert "apply_generated_agent_provisioning" not in generated_functions
    assert "custom_agents.generated_agent_provisioning" not in _runtime_imports(
        REPO_ROOT / "custom_agents/generated_agent_runtime.py"
    )


def test_capability_attachments_and_tool_groups_are_gone() -> None:
    """Tools follow grants (access plan Phase 7); nothing attaches tool groups any more."""

    for relative in (
        "custom_agents/capability_attachments.py",
        "custom_agents/capability_runtime.py",
        "custom_agents/capability_registry.py",
        "custom_agents/delegation_registry.py",
        "custom_tools/tool_registry_port.py",
        "custom_messages/contracts/capability_v1.py",
        "ua_definitions/capability_registry",
    ):
        assert not (REPO_ROOT / relative).exists(), relative


@pytest.mark.parametrize(
    ("relative_path", "class_name", "method_budget", "statement_budget"),
    (
        # Compose held-guidance retries and file retention in the host, and stop
        # passing reply leftovers on before the page watches stop at shutdown
        # (reply_leftovers); their services own the behavior. The host's method
        # limit stays six.
        ("assistant_gateway/gateway.py", "UserGateway", 6, 128),
        (
            "assistant_gateway/application/runtime_application.py",
            "GatewayRuntimeApplication",
            23,
            85,
        ),
        (
            "assistant_gateway/application/website_runtime_application.py",
            "WebsiteRuntimeApplication",
            7,
            25,
        ),
        ("custom_agents/strands_agent.py", "UniversalAgent", 230, 1_815),
        ("custom_agents/task_manager.py", "TaskManager", 207, 1_355),
        (
            "secure_tool_broker/service.py",
            "SecureToolBrokerService",
            64,
            830,
        ),
    ),
)
def test_large_facades_cannot_grow(
    relative_path: str,
    class_name: str,
    method_budget: int,
    statement_budget: int,
) -> None:
    tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        node
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    statements = sum(isinstance(node, ast.stmt) for node in ast.walk(class_node))

    # Host/application budgets are Phase 2 limits; legacy runtimes remain ratchets.
    assert len(methods) <= method_budget
    assert statements <= statement_budget


# ADR-019: durable work is pulled, never pushed. Only the transport adapter
# subscribes to NATS, and nothing creates a deliver group (the push consumer
# shape that handed work to busy agents). Protocol 1's live module subscribes only
# to request/reply and event addresses (custom_transport.protocol1.live.serve), which
# hold no queued work; its queued kinds are pulled like today's. Bucket reads subscribe
# with ordered consumers to key-value buckets (listings and watches of state records),
# which hold state, never work. The partition mapping check holds one subscription to its
# own probe addresses while it waits for them, and no stream stores those
# (custom_transport.protocol1.mapping_check).
NATS_SUBSCRIBERS = {"custom_transport/nats_pull.py",
                    "custom_transport/protocol1/live.py", "custom_transport/protocol1/bucket_reads.py",
                    "custom_transport/protocol1/mapping_check.py",
                    "custom_transport/protocol1/dead_letters.py"}
# The names a raw NATS connection or JetStream context goes by; ``nats_connection`` is the
# adapter's property that hands the connection to the protocol 1 kernel.
NATS_CLIENT_NAMES = ("_js", "js", "jetstream", "_nc", "nc", "nats_client", "nats_connection")
# What a raw handle can do: send, subscribe, and reach buckets, streams and consumers.
NATS_CLIENT_CALLS = frozenset({
    "publish", "request", "subscribe", "pull_subscribe", "pull_subscribe_bind", "jetstream",
    "key_value", "create_key_value", "delete_key_value", "object_store", "create_object_store",
    "delete_object_store", "add_stream", "update_stream", "delete_stream", "purge_stream", "stream_info",
    "add_consumer", "delete_consumer",
})
# The only modules that use a raw NATS handle at all (plan 13B.6). Everything else goes
# through them, so the flush before sending (custom_transport.send_barrier), the
# requester's-inbox rule for answers and the pull-only rule each live in one place. A
# key-value watch or listing is an ordered push subscription on state, never work; the
# product reads buckets that way only through bucket_reads, which decides itself where a
# read's first values end (README_ARCHITECTURE.md "Bucket reads"). A module that needs a
# raw handle is added here in the same change, with its reason.
NATS_CLIENT_MODULES = {
    "custom_transport/nats_adapter.py": "the transport adapter: connection lifecycle and JetStream inspection",
    "custom_transport/jetstream_account.py": "the raw account information request, for what the streams set aside",
    "custom_transport/nats_pull.py": "pull consumers for queued work",
    "custom_transport/protocol1/live.py": "protocol 1 requests, replies and served addresses",
    "custom_transport/protocol1/blobs.py": "protocol 1 UA1_BLOBS object store reads, writes, deletes and orphan sweeps via JetStream APIs without rollups or consumers",
    "custom_transport/protocol1/dead_letters.py": "protocol 1 UA1_DLQ set-aside writes, pull-consumer binding for dlq~<team>, CRIT-1 sweeps, and direct JetStream reads/deletes",
    "custom_transport/protocol1/durable_outbox.py": "protocol 1 durable work publishing from the persistent outbox (copy-before-primary, unchanged retries, send_barrier before publish; no subscriptions or bucket reads)",
    "custom_transport/protocol1/state_records.py": "protocol 1 signed records in key-value buckets",
    "custom_transport/protocol1/bucket_reads.py": "key-value listings and watches that cannot end early",
    "custom_transport/protocol1/joining.py": "a host's join request, signed before it has a certificate",
    "custom_transport/protocol1/mapping_check.py": "the partition mapping check: unsigned probes on its own probe addresses",
    "installation_authority/service.py": "the topology owner's buckets, and the certificates it keeps in UA1_CERTS",
    "installation_authority/queues.py": "the topology owner's work and dead-letter streams and team consumers",
    "installation_authority/revocation.py": "operator-mode account claims updates on $SYS.REQ.CLAIMS.UPDATE over a system-account connection",
    "instance_upgrades/gateway_work.py": "one-shot upgrade draining and deleting legacy <prefix>_WORK and <prefix>_DEAD_LETTER streams",
    "team_services/lock.py": "the team services' single-instance lock in UA1_LOCKS, an unsigned lease",
}


def _production_python_files() -> list[Path]:
    return [
        path
        for path in REPO_ROOT.rglob("*.py")
        if not any(
            part in {".venv", "tests", "target", "node_modules", "deleteme"}
            for part in path.relative_to(REPO_ROOT).parts
        )
    ]


def _handle_name(node: ast.expr) -> str | None:
    """The name a call's receiver goes by: ``self.nc`` is ``nc``, ``self.nc.jetstream()`` is ``jetstream``."""

    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return _handle_name(node.func)
    return None


def test_work_is_pulled_and_only_the_transport_adapter_subscribes() -> None:
    offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if any(keyword.arg == "deliver_group" for keyword in node.keywords):
                offenders.append(f"{relative}:{node.lineno} deliver_group")
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in {"subscribe", "pull_subscribe", "pull_subscribe_bind"}
                and _handle_name(func.value) in NATS_CLIENT_NAMES
                and relative not in NATS_SUBSCRIBERS
            ):
                offenders.append(f"{relative}:{node.lineno} {func.attr}")
    assert offenders == []


def test_only_the_listed_modules_use_a_raw_nats_handle() -> None:
    offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in NATS_CLIENT_MODULES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in NATS_CLIENT_CALLS
                and _handle_name(node.func.value) in NATS_CLIENT_NAMES
            ):
                offenders.append(f"{relative}:{node.lineno} {node.func.attr}")
    assert offenders == []


@pytest.mark.parametrize("source", [
    "adapter.nats_connection.subscribe('ua.v1.>', cb=handle)",
    "await self.nc.publish('ua.v1.x', b'')",
    "bucket = await self.nc.jetstream().key_value('UA1_AGENTS')",
    "await js.object_store('UA1_FILES')",
])
def test_the_raw_nats_handle_check_sees_each_way_in(source: str) -> None:
    (call,) = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr in NATS_CLIENT_CALLS
               and node.func.attr != "jetstream"]
    assert _handle_name(call.func.value) in NATS_CLIENT_NAMES


# nats-py's bucket reads that end their first values on the consumer's pending count, which
# can end them early while other processes write (README_ARCHITECTURE.md "Bucket reads").
# The product lists and watches buckets only through custom_transport.protocol1.bucket_reads.
# Only NATS_CLIENT_MODULES can bind a bucket (the raw handle check above), so only they are
# searched, and there any call named keys, watch, watchall or history is refused: awaited,
# wrapped (asyncio.wait_for, gather, create_task) or kept to await later. None of them needs
# a dictionary's keys(); iterating the dictionary gives the same. Elsewhere
# ``await records.keys(...)`` is StateRecords', which reads through bucket_reads.
NATS_PY_BUCKET_READS = frozenset({"keys", "watch", "watchall", "history"})


def _nats_py_bucket_reads(tree: ast.AST) -> list[tuple[int, str]]:
    return [(node.lineno, node.func.attr) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in NATS_PY_BUCKET_READS]


def _no_keys_error_uses(tree: ast.AST) -> list[int]:
    """Lines that name nats-py's NoKeysError: imported, imported under another name, or read as an attribute."""

    return [node.lineno for node in ast.walk(tree)
            if (isinstance(node, ast.Name) and node.id == "NoKeysError")
            or (isinstance(node, ast.Attribute) and node.attr == "NoKeysError")
            or (isinstance(node, (ast.Import, ast.ImportFrom))
                and any(alias.name.rsplit(".", 1)[-1] == "NoKeysError" for alias in node.names))]


def test_buckets_are_listed_and_watched_only_through_bucket_reads() -> None:
    offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if relative in NATS_CLIENT_MODULES:
            offenders += [f"{relative}:{line} {name}" for line, name in _nats_py_bucket_reads(tree)]
        # nats-py raises NoKeysError when its listing ends at the marker with no key; reading
        # it as an empty bucket was how a listing that ended early became "no keys". No
        # production code names it at all.
        offenders += [f"{relative}:{line} NoKeysError" for line in _no_keys_error_uses(tree)]
    assert offenders == []


@pytest.mark.parametrize(("source", "found"), [
    ("keys = await bucket.keys()", ["keys"]),
    ("watcher = await (await js.key_value('UA1_AGENTS')).watch('team_one.>')", ["watch"]),
    ("entries = await self._records().history('host.install_one.lead-host-1.1')", ["history"]),
    ("everything = await kv.watchall(include_history=True)", ["watchall"]),
    ("keys = await asyncio.wait_for(bucket.keys(), 5)", ["keys"]),
    ("following = asyncio.create_task(bucket.watch(prefix))", ["watch"]),
    ("await asyncio.gather(certs.keys(), hosts.keys())", ["keys", "keys"]),
    ("reading = bucket.keys(); await reading", ["keys"]),
    ("names = sorted(handlers.keys())", ["keys"]),  # a dictionary's too: iterate it instead
    ("keys = await list_keys(js, 'UA1_AGENTS', 'team_one.')", []),
    ("async for change in bucket_reads.watch_keys(js, 'UA1_HOSTS'): pass", []),
])
def test_the_bucket_read_check_sees_each_way_in(source: str, found: list[str]) -> None:
    tree = ast.parse(f"async def read():\n    {source}\n")
    assert [name for _line, name in _nats_py_bucket_reads(tree)] == found


@pytest.mark.parametrize(("source", "found"), [
    ("from nats.js.errors import NoKeysError", 1),
    ("from nats.js.errors import NoKeysError as Empty", 1),
    ("import nats.js.errors\ntry:\n    pass\nexcept nats.js.errors.NoKeysError:\n    keys = []", 1),
    ("from nats.js import errors\ntry:\n    pass\nexcept (errors.NoKeysError, errors.NotFoundError):\n    keys = []", 1),
    ("from nats.js.errors import NotFoundError", 0),
])
def test_the_no_keys_error_check_sees_each_way_in(source: str, found: int) -> None:
    assert len(_no_keys_error_uses(ast.parse(source))) == found


# Who may write Objective records. A new record is inserted (creation and the
# team import into a fresh instance); every change to a stored record goes
# through ``ObjectiveCoordinator.change_objective``, which has the store apply
# it to the stored row in one write transaction, so no copy read earlier is
# ever written back over a newer change.
OBJECTIVE_RECORD_WRITERS = {
    "storage/objective_repository.py",
    "custom_agents/task_manager_objectives.py",
    "team_transfer/objectives.py",
}
_OBJECTIVE_WRITES = {"insert_objective", "_insert_objective", "_commit_change"}


def test_only_the_objective_coordinator_writes_objective_records() -> None:
    offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in OBJECTIVE_RECORD_WRITERS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            through_store = node.attr == "change_objective" and ast.unparse(node.value).endswith("objective_repository")
            if node.attr in _OBJECTIVE_WRITES or through_store:
                offenders.append(f"{relative}:{node.lineno} {node.attr}")
    assert offenders == []


# Strands invocations that may skip invoke_with_tool_stop: the helper itself,
# the model-switch check, whose agent has no tools, and the skill review, whose
# agent has no tools either and which runs inside its staging tool call as a
# counted call of the turn's ToolStop (turn_registry.run_on_turn_loop).
_INVOCATIONS_WITHOUT_TOOL_STOP = {
    "custom_agents/sdk/strands/turn_tool_stop.py",
    "custom_agents/runtime_model_switch.py",
    "custom_agents/skill_semantic_review.py",
}


def test_turns_call_strands_only_through_invoke_with_tool_stop() -> None:
    """A turn's commands stop with it only when its invocation carries its ToolStop
    (custom_agents.sdk.strands.turn_tool_stop)."""

    callers = set()
    for path in sorted((REPO_ROOT / "custom_agents").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"invoke_async", "stream_async"}
            ):
                callers.add(path.relative_to(REPO_ROOT).as_posix())
    assert callers - _INVOCATIONS_WITHOUT_TOOL_STOP == set()
    assert callers == _INVOCATIONS_WITHOUT_TOOL_STOP


# Phase 3 Step 10: deleted legacy 0.9 message-wrapper modules and wire-only models must have
# zero references in production code (only instance_upgrades/gateway_work.py may keep literal
# legacy message-class names for Stage-7 upgrade drain/pruning).
_DELETED_LEGACY_WRAPPER_MODULES = (
    "custom_transport.nats_topology",
    "custom_transport.subjects",
    "custom_transport.nats_consumer_reconciler",
    "custom_transport.nats_consumer_state",
    "custom_messages.transport_codec",
    "custom_agents.dead_letter_watch",
    "custom_agents.worker_consumer_cleanup",
    "custom_agents.retired_gateway_commands",
)
_DELETED_LEGACY_WIRE_SYMBOLS = (
    "AccessRequestResolvedV1",
    "ManagerRuntimeWorkCommand",
    "PersonStandingCommandV1",
    "RetiredGatewayCommand",
    "RETIRED_GATEWAY_COMMAND_NAMES",
    "TaskProgressStatus",
    "GATEWAY_MANAGER_CONTROL_TYPES",
)
_UPGRADE_LEGACY_CLASS_NAME_FILES = {
    "instance_upgrades/gateway_work.py",
}


def test_deleted_legacy_wrapper_modules_and_wire_models_have_zero_production_references() -> None:
    module_offenders: list[tuple[str, str]] = []
    symbol_offenders: list[tuple[str, str]] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for mod in _DELETED_LEGACY_WRAPPER_MODULES:
                    if node.module == mod or node.module.startswith(f"{mod}."):
                        module_offenders.append((relative, node.module))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for mod in _DELETED_LEGACY_WRAPPER_MODULES:
                        if alias.name == mod or alias.name.startswith(f"{mod}."):
                            module_offenders.append((relative, alias.name))
        if relative not in _UPGRADE_LEGACY_CLASS_NAME_FILES:
            for sym in _DELETED_LEGACY_WIRE_SYMBOLS:
                if sym in text:
                    symbol_offenders.append((relative, sym))
    assert module_offenders == []
    assert symbol_offenders == []


# Credential catalog ownership (C43 & C51): only modules inside secure_tool_broker/
# may construct or import CredentialCatalogStore or load_scope_readonly (which
# returns raw catalog rows including secret source locations). Trusted manager
# code that needs sanitized non-secret SSH credential metadata calls
# secure_tool_broker.credential_catalog.read_credential_metadata_readonly, and
# only custom_agents/execution_changes.py is allowed to call it outside the broker.
_CREDENTIAL_CATALOG_STORE_PREFIX = "secure_tool_broker/"
_BROKER_ONLY_CATALOG_SYMBOLS = frozenset({"CredentialCatalogStore", "load_scope_readonly"})
_READONLY_METADATA_CALLERS = frozenset({"custom_agents/execution_changes.py"})


def test_only_broker_modules_use_credential_catalog_store() -> None:
    store_offenders: list[str] = []
    metadata_offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative.startswith(_CREDENTIAL_CATALOG_STORE_PREFIX):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, ast.ImportFrom):
                names.extend(alias.name for alias in node.names)
            for name in names:
                if name in _BROKER_ONLY_CATALOG_SYMBOLS:
                    store_offenders.append(f"{relative}:{node.lineno} {name}")
                elif (
                    name == "read_credential_metadata_readonly"
                    and relative not in _READONLY_METADATA_CALLERS
                ):
                    metadata_offenders.append(f"{relative}:{node.lineno} {name}")
    assert store_offenders == []
    assert metadata_offenders == []


# Phase 3 Step 11 (ARCH-08): retired shared NATS login / static credentials_file fields and
# PartitionService's old in-process is_nats_key_revoked test hook must not return to production code.
_RETIRED_NATS_AUTH_ATTRS = frozenset({"nats_user", "nats_password", "credentials_file", "nats_credentials_file"})


def test_retired_shared_nats_login_and_team_services_revocation_hook_do_not_return() -> None:
    attr_offenders: list[str] = []
    hook_offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _RETIRED_NATS_AUTH_ATTRS:
                attr_offenders.append(f"{relative}:{node.lineno} .{node.attr}")
            elif isinstance(node, ast.arg) and node.arg in _RETIRED_NATS_AUTH_ATTRS:
                attr_offenders.append(f"{relative}:{node.lineno} arg {node.arg}")
            elif (
                relative.startswith("team_services/")
                and (
                    (isinstance(node, ast.Name) and node.id == "is_nats_key_revoked")
                    or (isinstance(node, ast.Attribute) and node.attr == "is_nats_key_revoked")
                    or (isinstance(node, ast.arg) and node.arg == "is_nats_key_revoked")
                )
            ):
                hook_offenders.append(f"{relative}:{node.lineno} is_nats_key_revoked")
    assert attr_offenders == []
    assert hook_offenders == []


def test_task_manager_layer_does_not_import_task_terminalization_runtime() -> None:
    """Task-manager modules must not depend on the agent-side task_terminalization_runtime."""
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "custom_agents").glob("task_manager*.py")):
        relative = path.relative_to(REPO_ROOT).as_posix()
        for imported in _imports(path):
            if imported == "custom_agents.task_terminalization_runtime" or imported.startswith(
                "custom_agents.task_terminalization_runtime."
            ):
                offenders.append(f"{relative} imports {imported}")
    assert offenders == []
