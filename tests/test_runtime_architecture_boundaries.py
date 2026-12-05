"""Static ratchets for runtime boundaries and composition hosts."""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

# Folders that never hold project runtime code, even when they are tracked.
NON_RUNTIME_PARTS = frozenset({".venv", "tests", "target", "node_modules", "deleteme"})


@cache
def _project_python_files() -> tuple[Path, ...]:
    """Return the project's own Python files: tracked, or new and not ignored.

    Asking git instead of walking the folder keeps virtualenvs and caches that
    tools create inside the checkout (CI builds ``.ci-skillspector`` here) out of
    every whole-repository check, while a new module a contributor has not
    committed yet is still checked.
    """

    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    paths = (REPO_ROOT / relative for relative in sorted(set(filter(None, listed.split("\0")))))
    # A tracked file deleted in the working tree is still listed until staged.
    return tuple(path for path in paths if path.is_file())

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


def _runtime_imports(path: Path) -> list[str]:
    """Collect imports that execute at runtime, excluding TYPE_CHECKING blocks."""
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
        if isinstance(node, ast.ImportFrom) and node.module:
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
    paths = _production_python_files()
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
        for imported in _runtime_imports(path):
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
    return graph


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
    ),
)
def test_resolved_runtime_import_cycles_cannot_return(
    downstream: str, upstream: str
) -> None:
    graph = _runtime_module_graph()

    assert not _has_dependency_path(graph, downstream, upstream)


def test_production_runtime_import_graph_is_acyclic() -> None:
    assert _strongly_connected_components(_runtime_module_graph()) == []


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
    "team_transfer",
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
        "model_providers",
        "secure_tool_broker",
        "storage",
        "team_transfer",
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
    forbidden_prefixes = ("assistant_gateway", "custom_agents", "strands", "team_transfer")
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "secure_tool_broker").rglob("*.py"):
        for imported in _imports(path):
            relative_path = str(path.relative_to(REPO_ROOT))
            if imported.startswith(forbidden_prefixes):
                violations.append((relative_path, imported))

    assert violations == []


def test_assistant_gateway_does_not_import_team_transfer() -> None:
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "assistant_gateway").rglob("*.py"):
        for imported in _imports(path):
            if imported == "team_transfer" or imported.startswith("team_transfer."):
                violations.append((str(path.relative_to(REPO_ROOT)), imported))

    assert violations == []


def test_transfer_codec_is_a_zero_runtime_host_leaf_package() -> None:
    forbidden_prefixes = (
        "access_catalog",
        "access_control",
        "assistant_gateway",
        "custom_agents",
        "custom_messages",
        "custom_tools",
        "custom_transport",
        "mcp_control",
        "model_providers",
        "runtime_hosting",
        "runtime_settings",
        "secure_tool_broker",
        "storage",
        "strands",
        "team_transfer",
    )
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "transfer_codec").rglob("*.py"):
        for imported in _imports(path):
            if imported.startswith(forbidden_prefixes):
                violations.append((str(path.relative_to(REPO_ROOT)), imported))

    assert violations == []


def test_transfer_section_catalog_matches_registry() -> None:
    from team_transfer.registry import TRANSFER_SECTIONS
    from transfer_codec.section_catalog import TRANSFER_SECTION_CATALOG

    assert [(entry.name, entry.encrypted) for entry in TRANSFER_SECTION_CATALOG] == [
        (section.name, section.encrypted) for section in TRANSFER_SECTIONS
    ]


def test_phase1_moved_transfer_modules_stay_deleted() -> None:
    moved = (
        "team_transfer/container.py",
        "team_transfer/crypto.py",
        "team_transfer/errors.py",
        "team_transfer/export_requests.py",
        "team_transfer/format.py",
        "team_transfer/private_files.py",
        "team_transfer/runtime_guard.py",
        "assistant_gateway/onboarding_web/team_import.py",
    )
    assert [path for path in moved if (REPO_ROOT / path).exists()] == []


def test_team_transfer_does_not_reexport_transfer_codec_symbols() -> None:
    """No team_transfer module's __all__ may re-export names imported from transfer_codec."""

    violations: list[tuple[str, str]] = []
    for path in sorted((REPO_ROOT / "team_transfer").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_from_codec: set[str] = set()
        exported: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "transfer_codec" or node.module.startswith("transfer_codec."))
            ):
                for alias in node.names:
                    imported_from_codec.add(alias.asname or alias.name)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
                continue
            if isinstance(node.value, (ast.List, ast.Tuple)):
                for element in node.value.elts:
                    if isinstance(element, ast.Constant) and isinstance(element.value, str):
                        exported.add(element.value)
        for name in sorted(exported & imported_from_codec):
            violations.append((path.relative_to(REPO_ROOT).as_posix(), name))

    assert violations == []


def test_custom_messages_runtime_import_does_not_load_model_providers_or_team_transfer() -> None:
    probe = """
import importlib
import pkgutil
import sys
import custom_messages

for info in pkgutil.walk_packages(custom_messages.__path__, custom_messages.__name__ + "."):
    importlib.import_module(info.name)

forbidden_prefixes = (
    "assistant_gateway",
    "custom_agents",
    "custom_tools",
    "model_providers",
    "strands",
    "team_transfer",
)
loaded = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
if loaded:
    raise SystemExit("custom_messages import loaded forbidden packages: " + ", ".join(loaded))
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_moved_endpoint_primitives_are_not_imported_from_model_providers() -> None:
    moved = {
        "EndpointKind",
        "InvalidEndpointAddress",
        "checked_endpoint_url",
        "endpoint_address",
    }
    violations: list[tuple[str, str]] = []
    for path in _project_python_files():
        if any(part in NON_RUNTIME_PARTS - {"tests"} for part in path.relative_to(REPO_ROOT).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "model_providers.endpoints":
                for alias in node.names:
                    if alias.name in moved:
                        violations.append((path.relative_to(REPO_ROOT).as_posix(), alias.name))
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
            65,
            876,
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
# shape that handed work to busy agents).
NATS_SUBSCRIBERS = {"custom_transport/nats_adapter.py", "custom_transport/nats_pull.py"}
NATS_CLIENT_NAMES = ("_js", "js", "jetstream", "_nc", "nc", "nats_client")


def _production_python_files() -> list[Path]:
    return [
        path
        for path in _project_python_files()
        if not any(part in NON_RUNTIME_PARTS for part in path.relative_to(REPO_ROOT).parts)
    ]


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
                and ast.unparse(func.value).split(".")[-1] in NATS_CLIENT_NAMES
                and relative not in NATS_SUBSCRIBERS
            ):
                offenders.append(f"{relative}:{node.lineno} {func.attr}")
    assert offenders == []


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


# Phase 2 durable-wait boundary: waiting tools persist durable waits and end
# their turns normally into ProgressState.WAITING; in-process Strands SDK
# interrupts and their sticky session / re-entry deduplication machinery are
# permanently deleted.
_REMOVED_STRANDS_INTERRUPT_SYMBOLS = frozenset(
    {
        "InterruptException",
        "PausedToolCalls",
        "StrandsInterruptedTurnSession",
        "_interrupted_turn_sessions",
        "_pending_interrupt_responses",
        "mark_paused",
        "hand_answer_to_paused_turn",
        "drop_paused_turn",
        "paused_turn_waits",
        "interrupt_responses_in_lane",
        "send_interrupt_request_for_result",
        "INTERRUPT_REQUEST",
        "INTERRUPT_RESPONSE",
        "TaskSteeringInterruptRecord",
        "call_operation_id",
        "step_tool_call_id",
        "request_for_tool_use",
        "tool_use_key",
        "use_held",
    }
)
_REMOVED_STRANDS_INTERRUPT_MODULES = frozenset({"paused_tool_calls"})
_REMOVED_STRANDS_INTERRUPT_STRINGS = _REMOVED_STRANDS_INTERRUPT_SYMBOLS | frozenset(
    {"interrupt_request", "interrupt_response"}
)
# storage/old_access_tables.py intentionally names the retired table so
# ``assistant_cli access drop-old-tables`` can drop it from upgraded databases.
_OLD_ACCESS_GRANT_USES_ALLOWED = frozenset({"storage/old_access_tables.py"})
# custom_agents/sdk/strands/turn.py inspects ``getattr(exc, "interrupt", None)``
# inside ``_is_unexpected_strands_interrupt`` to detect and replace a corrupted
# Strands agent if an unexpected interrupt is raised directly.
_GETATTR_INTERRUPT_ALLOWED = frozenset({"custom_agents/sdk/strands/turn.py"})


def _find_removed_strands_interrupt_violations(source: str, relative: str) -> list[str]:
    """Return any AST violations of the durable-wait (no Strands interrupt) boundary."""

    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "interrupt"
            and relative not in _GETATTR_INTERRUPT_ALLOWED
        ):
            violations.append(f"{relative}:{node.lineno} call getattr(..., 'interrupt')")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _REMOVED_STRANDS_INTERRUPT_SYMBOLS:
                violations.append(f"{relative}:{node.lineno} def {node.name}")
        elif isinstance(node, ast.arg):
            if node.arg in _REMOVED_STRANDS_INTERRUPT_SYMBOLS:
                violations.append(f"{relative}:{node.lineno} arg {node.arg}")
        elif isinstance(node, ast.keyword):
            if node.arg in _REMOVED_STRANDS_INTERRUPT_SYMBOLS:
                violations.append(f"{relative}:{node.lineno} kw {node.arg}")
        elif isinstance(node, ast.Name):
            if node.id in _REMOVED_STRANDS_INTERRUPT_SYMBOLS:
                violations.append(f"{relative}:{node.lineno} name {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr == "interrupt":
                violations.append(f"{relative}:{node.lineno} attr .interrupt")
            elif node.attr in _REMOVED_STRANDS_INTERRUPT_SYMBOLS:
                violations.append(f"{relative}:{node.lineno} attr .{node.attr}")
        elif isinstance(node, ast.ImportFrom):
            module_parts = set((node.module or "").split("."))
            if module_parts & _REMOVED_STRANDS_INTERRUPT_MODULES:
                violations.append(f"{relative}:{node.lineno} import {node.module}")
            for alias in node.names:
                if (
                    alias.name in _REMOVED_STRANDS_INTERRUPT_SYMBOLS
                    or alias.name in _REMOVED_STRANDS_INTERRUPT_MODULES
                ):
                    violations.append(f"{relative}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if set(alias.name.split(".")) & _REMOVED_STRANDS_INTERRUPT_MODULES:
                    violations.append(f"{relative}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in _REMOVED_STRANDS_INTERRUPT_STRINGS:
                violations.append(f"{relative}:{node.lineno} string {node.value!r}")
            elif (
                "access_grant_uses" in node.value
                and relative not in _OLD_ACCESS_GRANT_USES_ALLOWED
            ):
                violations.append(f"{relative}:{node.lineno} string access_grant_uses")
            elif "tool_use_key" in node.value:
                violations.append(f"{relative}:{node.lineno} string tool_use_key")
    return violations


def test_production_code_uses_durable_waits_with_no_strands_interrupts() -> None:
    """Enforce permanently that waiting tools use durable waits and removed Strands interrupt machinery stays deleted."""

    assert not (REPO_ROOT / "custom_agents/sdk/strands/paused_tool_calls.py").exists()
    violations: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            _find_removed_strands_interrupt_violations(
                path.read_text(encoding="utf-8"), relative
            )
        )
    assert violations == []


def test_strands_interrupt_boundary_checker_catches_planted_violations() -> None:
    """Self-test: prove the AST boundary checker catches every class of planted Strands-interrupt violation."""

    planted = [
        ("custom_tools/providers/sample.py", "def f(tool_context):\n    tool_context.interrupt('id', reason={})\n"),
        ("custom_tools/providers/sample.py", "async def f(tool_context):\n    await asyncio.to_thread(tool_context.interrupt, 'id')\n"),
        ("custom_tools/providers/sample.py", "def f(tool_context):\n    getattr(tool_context, 'interrupt')('id', reason={})\n"),
        ("custom_agents/sample.py", "from strands.types.exceptions import InterruptException\n"),
        ("custom_agents/sample.py", "from custom_agents.sdk.strands.paused_tool_calls import PausedToolCalls\n"),
        ("custom_agents/sample.py", "from custom_agents.sdk.strands import paused_tool_calls\n"),
        ("custom_agents/sample.py", "x = agent._interrupted_turn_sessions\n"),
        ("custom_agents/sample.py", "x = getattr(agent, '_pending_interrupt_responses', None)\n"),
        ("custom_agents/sample.py", "x = getattr(agent, '_interrupted_turn_sessions', {})\n"),
        ("custom_agents/sample.py", "strands_parts.mark_paused(agent)\n"),
        ("custom_agents/sample.py", "k = TaskSteeringType.INTERRUPT_REQUEST\n"),
        ("custom_agents/sample.py", "payload = {'type': 'interrupt_request'}\n"),
        ("custom_agents/sample.py", "op = call_operation_id(agent, strands_agent, 'tu_1')\n"),
        ("custom_agents/sample.py", "def f(call_operation_id=None):\n    return None\n"),
        ("custom_agents/sample.py", "decide(call_operation_id='x')\n"),
        ("storage/access_repository.py", "SQL = 'CREATE TABLE access_grant_uses (grant_id TEXT)'\n"),
        ("storage/access_repository.py", "SQL = 'SELECT tool_use_key FROM access_requests'\n"),
    ]
    for relative, snippet in planted:
        found = _find_removed_strands_interrupt_violations(snippet, relative)
        assert found, f"Planted violation was not caught in {relative}: {snippet!r}"

    # Verify the retired-table cleanup allowlist works as intended.
    assert (
        _find_removed_strands_interrupt_violations(
            "OLD = ('access_grant_uses',)\n", "storage/old_access_tables.py"
        )
        == []
    )


_REUSABLE_GRANT_IDS_ALLOWED = frozenset(
    {
        "access_control/decisions.py",
        "custom_agents/access_runtime.py",
        "custom_agents/code_access.py",
        "custom_agents/folder_access.py",
    }
)


def test_reusable_grant_ids_is_confined_to_trusted_enforcement_points() -> None:
    """Only trusted per-call enforcement points pass reusable_grant_ids into AccessService."""

    offenders: list[str] = []
    for path in _production_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in _REUSABLE_GRANT_IDS_ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "reusable_grant_ids":
                offenders.append(f"{relative}:{node.lineno} kw reusable_grant_ids")
            elif isinstance(node, ast.arg) and node.arg == "reusable_grant_ids":
                offenders.append(f"{relative}:{node.lineno} arg reusable_grant_ids")
            elif isinstance(node, ast.Name) and node.id == "reusable_grant_ids":
                offenders.append(f"{relative}:{node.lineno} name reusable_grant_ids")
            elif isinstance(node, ast.Attribute) and node.attr == "reusable_grant_ids":
                offenders.append(f"{relative}:{node.lineno} attr .reusable_grant_ids")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value == "reusable_grant_ids"
            ):
                offenders.append(f"{relative}:{node.lineno} string 'reusable_grant_ids'")
    assert offenders == []


def test_task_manager_layer_does_not_import_task_terminalization_runtime() -> None:
    """C14: task-manager modules must not depend on the agent-side task_terminalization_runtime."""
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "custom_agents").glob("task_manager*.py")):
        relative = path.relative_to(REPO_ROOT).as_posix()
        for imported in _imports(path):
            if imported == "custom_agents.task_terminalization_runtime" or imported.startswith(
                "custom_agents.task_terminalization_runtime."
            ):
                offenders.append(f"{relative} imports {imported}")
    assert offenders == []
