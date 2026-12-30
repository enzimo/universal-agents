"""Static ratchets for runtime boundaries and composition hosts."""

from __future__ import annotations

import ast
import collections
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Folders that never hold project runtime code anywhere in the path.
NON_RUNTIME_PARTS = frozenset({".venv", "tests", "target", "node_modules", "deleteme", "__pycache__"})
# Top-level non-runtime directories (top-level only so nested */contracts/ runtime packages are ALWAYS scanned).
TOP_LEVEL_NON_RUNTIME_DIRS = frozenset({
    "contracts",
    "data",
    "docs",
    "rust",
    "scripts",
    "tests",
    "user_docs_source",
    ".github",
})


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


def _parsed_ast(path: Path) -> ast.Module:
    """Parse ``path`` on demand without pinning full AST trees across the pytest process."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _dotted_name(expr: ast.expr) -> str | None:
    """Return dotted identifier chain for pure Name/Attribute expressions, or None."""
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return ".".join(parts)
    return None


def _terminal_name(expr: ast.expr) -> str:
    """Fast equivalent of ``ast.unparse(expr).split('.')[-1]``."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ast.unparse(expr).split(".")[-1]


def _is_empty_container_expr(node: ast.AST | None) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) == 0:
        return True
    if isinstance(node, ast.Dict) and len(node.keys) == 0:
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"set", "list", "dict", "tuple"}
        and not node.args
        and not node.keywords
    ):
        return True
    return False


def _is_silent_broad_except_handler(node: ast.ExceptHandler) -> bool:
    ty = node.type
    is_broad = (
        ty is None
        or (isinstance(ty, ast.Name) and ty.id in {"Exception", "BaseException"})
        or (
            isinstance(ty, ast.Tuple)
            and any(isinstance(elt, ast.Name) and elt.id in {"Exception", "BaseException"} for elt in ty.elts)
        )
    )
    if not is_broad or len(node.body) != 1:
        return False
    stmt = node.body[0]
    return isinstance(stmt, (ast.Pass, ast.Continue)) or (
        isinstance(stmt, ast.Return)
        and (stmt.value is None or isinstance(stmt.value, ast.Constant) or _is_empty_container_expr(stmt.value))
    )


_R1_OWNERS: dict[str, tuple[str, frozenset[str]]] = {
    "UniversalAgent": (
        "custom_agents.strands_agent",
        frozenset({
            "agent", "self.agent", "self._agent", "owner_agent", "self.owner_agent",
            "runtime_agent", "self._owner_agent", "manager.agent", "self._manager.agent", "host.agent",
        }),
    ),
    "AgentProcessHost": (
        "custom_agents.agent_host",
        frozenset({
            "host", "self.host", "self._host", "agent_host",
            "self.protocol1.agent_host", "agent.protocol1.agent_host",
            "self.agent.protocol1.agent_host", "self._agent.protocol1.agent_host",
        }),
    ),
    "TaskManager": (
        "custom_agents.task_manager",
        frozenset({
            "manager", "self.manager", "self._manager", "task_manager", "self.task_manager",
            "self._task_manager", "agent.task_manager", "self.agent.task_manager", "self._agent.task_manager",
        }),
    ),
}
_R1_ALL_RECEIVERS: frozenset[str] = frozenset().union(*(receivers for _, receivers in _R1_OWNERS.values()))

# Sound syntax-level prefilter matching level-0 ``from <mod> import ...`` statements
# (single-line, backslash-continued, or parenthesized including ``#`` comments).
_FROM_IMPORT_PREFILTER_RE = re.compile(
    r"\bfrom(?:\s|\\\n)+([A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)*)"
    r"(?:\s|\\\n)+import(?:\s|\\\n)+"
    r"(?:\(((?:#[^\n]*|[^)#])*)\)|([^\n#;\\]*(?:\\\n[^\n#;\\]*)*))"
)
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _is_private_attr_name(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _iter_from_import_prefilter_pairs(text: str):
    """Yield candidate ``(module, ident)`` pairs from level-0 ``from ... import ...`` blocks."""
    for match in _FROM_IMPORT_PREFILTER_RE.finditer(text):
        mod = re.sub(r"\s+", "", match.group(1))
        body = match.group(2) if match.group(2) is not None else match.group(3)
        if not body:
            continue
        for tok in _IDENT_TOKEN_RE.findall(body):
            if tok != "as":
                yield mod, tok


@dataclass(frozen=True)
class _ModuleFacts:
    """Compact, AST-free metadata extracted from one Python file in a single parse pass."""

    all_imports: tuple[str, ...]
    runtime_imports: tuple[str, ...]
    top_level_imports: tuple[str, ...]
    type_checking_imports: tuple[str, ...]
    import_from_entries: tuple[tuple[int, str, str, str | None], ...]
    top_level_import_froms: tuple[tuple[str, str], ...]
    top_level_all_exports: tuple[tuple[int, str], ...]
    top_level_defined_names: frozenset[str]
    string_constants: tuple[tuple[str, str], ...]
    has_main_block: bool
    silent_broad_except_count: int
    top_level_classes: tuple[str, ...]
    r1_strict_sites: tuple[tuple[int, str, str], ...]
    r1_dynamic_sites: tuple[tuple[int, str, str], ...]


def _extract_module_facts(tree: ast.Module, *, pkg: str) -> _ModuleFacts:
    top_level_import_froms: list[tuple[str, str]] = []
    top_level_all_exports: list[tuple[int, str]] = []
    top_level_defined_names: set[str] = set()
    string_constants: list[tuple[str, str]] = []
    consts_map: dict[str, str] = {}
    top_level_classes: list[str] = []
    has_main_block = False

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            top_level_defined_names.add(stmt.name)
            top_level_classes.append(stmt.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_level_defined_names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            is_str_const = isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                    for elt in stmt.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            top_level_all_exports.append((stmt.lineno, elt.value))
                else:
                    top_level_defined_names.add(target.id)
                if is_str_const:
                    val = stmt.value.value  # type: ignore[union-attr]
                    string_constants.append((target.id, val))
                    consts_map[target.id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                for elt in stmt.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        top_level_all_exports.append((stmt.lineno, elt.value))
            else:
                top_level_defined_names.add(stmt.target.id)
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                string_constants.append((stmt.target.id, stmt.value.value))
                consts_map[stmt.target.id] = stmt.value.value
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            for alias in stmt.names:
                top_level_import_froms.append((stmt.module, alias.asname or alias.name))
        elif isinstance(stmt, ast.If) and not has_main_block:
            rendered = ast.unparse(stmt.test)
            if "__name__" in rendered and "__main__" in rendered:
                has_main_block = True

    all_imports: list[str] = []
    runtime_imports: list[str] = []
    top_level_imports: list[str] = []
    type_checking_imports: list[str] = []
    import_from_entries: list[tuple[int, str, str, str | None]] = []
    r1_strict_sites: list[tuple[int, str, str]] = []
    r1_dynamic_sites: list[tuple[int, str, str]] = []
    silent_broad_except_count = 0

    def visit(node: ast.AST, *, in_fn: bool = False, in_tc: bool = False) -> None:
        nonlocal silent_broad_except_count
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
        ):
            for child in node.body:
                visit(child, in_fn=in_fn, in_tc=True)
            for child in node.orelse:
                visit(child, in_fn=in_fn, in_tc=in_tc)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                visit(child, in_fn=True, in_tc=in_tc)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                all_imports.append(name)
                if in_tc:
                    type_checking_imports.append(name)
                else:
                    runtime_imports.append(name)
                    if not in_fn:
                        top_level_imports.append(name)
            return
        if isinstance(node, ast.ImportFrom):
            if node.module:
                all_imports.append(node.module)
                if node.level == 0:
                    for alias in node.names:
                        import_from_entries.append((node.lineno, node.module, alias.name, alias.asname))
            base = node.module or ""
            if node.level:
                parts = pkg.split(".") if pkg else []
                up = node.level - 1
                if up:
                    parts = parts[:-up] if up <= len(parts) else []
                base = ".".join([*parts, *([base] if base else [])])
            if base:
                target_list = type_checking_imports if in_tc else runtime_imports
                target_list.append(base)
                if not in_tc and not in_fn:
                    top_level_imports.append(base)
                for alias in node.names:
                    if alias.name != "*":
                        qualified = f"{base}.{alias.name}"
                        target_list.append(qualified)
                        if not in_tc and not in_fn:
                            top_level_imports.append(qualified)
            return
        if isinstance(node, ast.ExceptHandler) and _is_silent_broad_except_handler(node):
            silent_broad_except_count += 1
        elif isinstance(node, ast.Attribute) and _is_private_attr_name(node.attr):
            recv = _dotted_name(node.value)
            if recv in _R1_ALL_RECEIVERS:
                r1_strict_sites.append((node.lineno, recv, node.attr))
                r1_dynamic_sites.append((node.lineno, recv, node.attr))
        elif isinstance(node, ast.Call) and len(node.args) > 1:
            recv = _dotted_name(node.args[0])
            if recv in _R1_ALL_RECEIVERS:
                is_strict_builtin = isinstance(node.func, ast.Name) and node.func.id in {"getattr", "setattr", "hasattr"}
                is_attr_builtin = (
                    (isinstance(node.func, ast.Name) and node.func.id in {"getattr", "setattr", "hasattr", "delattr"})
                    or (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "object"
                        and node.func.attr in {"__setattr__", "__getattribute__"}
                    )
                )
                if is_strict_builtin:
                    arg1 = node.args[1]
                    if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str) and _is_private_attr_name(arg1.value):
                        r1_strict_sites.append((node.lineno, recv, arg1.value))
                if is_attr_builtin:
                    arg1 = node.args[1]
                    if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                        if _is_private_attr_name(arg1.value):
                            r1_dynamic_sites.append((node.lineno, recv, arg1.value))
                    elif isinstance(arg1, ast.Name) and arg1.id in consts_map:
                        resolved = consts_map[arg1.id]
                        if _is_private_attr_name(resolved):
                            r1_dynamic_sites.append((node.lineno, recv, resolved))
                    else:
                        r1_dynamic_sites.append((node.lineno, recv, "<dynamic-name>"))
                else:
                    for extra in node.args[1:]:
                        if (
                            isinstance(extra, ast.Constant)
                            and isinstance(extra.value, str)
                            and _is_private_attr_name(extra.value)
                            and extra.value.isidentifier()
                        ):
                            r1_dynamic_sites.append((node.lineno, recv, extra.value))
        for child in ast.iter_child_nodes(node):
            visit(child, in_fn=in_fn, in_tc=in_tc)

    visit(tree)

    return _ModuleFacts(
        all_imports=tuple(all_imports),
        runtime_imports=tuple(runtime_imports),
        top_level_imports=tuple(top_level_imports),
        type_checking_imports=tuple(type_checking_imports),
        import_from_entries=tuple(import_from_entries),
        top_level_import_froms=tuple(top_level_import_froms),
        top_level_all_exports=tuple(top_level_all_exports),
        top_level_defined_names=frozenset(top_level_defined_names),
        string_constants=tuple(string_constants),
        has_main_block=has_main_block,
        silent_broad_except_count=silent_broad_except_count,
        top_level_classes=tuple(top_level_classes),
        r1_strict_sites=tuple(r1_strict_sites),
        r1_dynamic_sites=tuple(r1_dynamic_sites),
    )


@cache
def _module_facts(path: Path) -> _ModuleFacts:
    """Parse ``path`` once, cache only compact string/tuple metadata, and discard the AST."""
    pkg = ""
    if path.is_relative_to(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT)
        mod = _module_name(path)
        pkg = mod if rel.name == "__init__.py" else (mod.rsplit(".", 1)[0] if "." in mod else "")
    tree = _parsed_ast(path)
    return _extract_module_facts(tree, pkg=pkg)


def _imports(path: Path) -> tuple[str, ...]:
    return _module_facts(path).all_imports


def _collect_imports_from_tree(
    tree: ast.AST,
    *,
    pkg: str = "",
    include_lazy: bool = True,
) -> list[str]:
    """Collect runtime imports from an AST, excluding TYPE_CHECKING blocks and optionally lazy in-function imports."""
    imported: list[str] = []

    def visit(node: ast.AST, *, in_fn: bool = False) -> None:
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
        ):
            for child in node.orelse:
                visit(child, in_fn=in_fn)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not include_lazy:
                return
            for child in ast.iter_child_nodes(node):
                visit(child, in_fn=True)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".") if pkg else []
                up = node.level - 1
                if up:
                    parts = parts[:-up] if up <= len(parts) else []
                base = ".".join([*parts, *([base] if base else [])])
            if base:
                imported.append(base)
                for alias in node.names:
                    if alias.name != "*":
                        imported.append(f"{base}.{alias.name}")
        for child in ast.iter_child_nodes(node):
            visit(child, in_fn=in_fn)

    visit(tree)
    return imported


def _runtime_imports(path: Path) -> tuple[str, ...]:
    """Collect imports that execute at runtime, excluding TYPE_CHECKING blocks."""
    return _module_facts(path).runtime_imports


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT)
    if rel.name == "__init__.py":
        return ".".join(rel.parts[:-1])
    return ".".join(rel.with_suffix("").parts)


def _resolve_known_module(imported: str, known: dict[str, Path] | set[str]) -> str | None:
    cur = imported
    while cur:
        if cur in known:
            return cur
        if "." not in cur:
            return None
        cur = cur.rsplit(".", 1)[0]
    return None


def _loads_agent_catalog_composition(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    if "agent_catalog" not in source:
        return False
    tree = ast.parse(source, filename=str(path))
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
def _production_module_map() -> dict[str, Path]:
    return {
        _module_name(path): path
        for path in _production_python_files()
        if _module_name(path)
    }


def _build_module_graph(*, include_lazy: bool) -> dict[str, set[str]]:
    modules = _production_module_map()
    graph: dict[str, set[str]] = {module: set() for module in modules}
    for module, path in modules.items():
        facts = _module_facts(path)
        imports = facts.runtime_imports if include_lazy else facts.top_level_imports
        for imported in imports:
            target = _resolve_known_module(imported, modules)
            if target and target != module:
                graph[module].add(target)
    return graph


@cache
def _runtime_module_graph() -> dict[str, set[str]]:
    return _build_module_graph(include_lazy=True)


@cache
def _top_level_module_graph() -> dict[str, set[str]]:
    return _build_module_graph(include_lazy=False)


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


# Ratchet 1: top-level module graph must stay strictly acyclic (0 SCCs), and
# lazy-import module cycles (including nested */contracts/ packages) cannot grow.
MAX_ALL_IMPORT_MODULE_SCCS = 0
MAX_ALL_IMPORT_MODULE_SCC_TOTAL = 0
MAX_ALL_IMPORT_MODULE_SCC_LARGEST = 0


def _assert_shrink_only_counts(
    actual: dict[str, int],
    recorded: dict[str, int],
    *,
    label: str,
) -> None:
    """Enforce exact shrink-only per-file/module counts: name new offenders above, require lowering below."""
    grew = {k: (recorded.get(k, 0), v) for k, v in sorted(actual.items()) if v > recorded.get(k, 0)}
    assert not grew, f"{label} increased in: {grew}"
    shrank = {k: (recorded[k], actual.get(k, 0)) for k in sorted(recorded) if actual.get(k, 0) < recorded[k]}
    assert not shrank, f"{label} decreased — lower the recorded baseline for: {shrank}"


def _assert_shrink_only_set(
    actual: set[str] | frozenset[str],
    recorded: frozenset[str],
    *,
    label: str,
) -> None:
    extra = sorted(actual - recorded)
    assert not extra, f"New {label} offender(s): {extra}"
    stale = sorted(recorded - actual)
    assert not stale, f"Stale {label} entry/entries no longer present — remove from recorded baseline: {stale}"


def test_production_runtime_import_graph_is_acyclic() -> None:
    """Top-level imports form a strict DAG; lazy-import cycles are frozen shrink-only."""
    modules = _production_module_map()
    nested_contracts = [m for m in modules if ".contracts" in m]
    assert len(nested_contracts) >= 30, (
        f"Expected nested */contracts/ packages to be scanned, found only {len(nested_contracts)}"
    )

    top_sccs = _strongly_connected_components(_top_level_module_graph())
    assert top_sccs == [], f"Top-level module import cycle(s) introduced: {top_sccs}"

    all_sccs = _strongly_connected_components(_runtime_module_graph())
    total_in_sccs = sum(len(comp) for comp in all_sccs)
    largest = max((len(comp) for comp in all_sccs), default=0)
    assert len(all_sccs) <= MAX_ALL_IMPORT_MODULE_SCCS, (
        f"Module import SCC count grew to {len(all_sccs)} (max {MAX_ALL_IMPORT_MODULE_SCCS}): "
        f"{[sorted(c)[:6] for c in all_sccs]}"
    )
    assert total_in_sccs <= MAX_ALL_IMPORT_MODULE_SCC_TOTAL, (
        f"Modules in import cycles grew to {total_in_sccs} (max {MAX_ALL_IMPORT_MODULE_SCC_TOTAL})"
    )
    assert largest <= MAX_ALL_IMPORT_MODULE_SCC_LARGEST, (
        f"Largest module cycle grew to {largest} (max {MAX_ALL_IMPORT_MODULE_SCC_LARGEST})"
    )
    assert (len(all_sccs), total_in_sccs, largest) == (
        MAX_ALL_IMPORT_MODULE_SCCS,
        MAX_ALL_IMPORT_MODULE_SCC_TOTAL,
        MAX_ALL_IMPORT_MODULE_SCC_LARGEST,
    ), (
        "Module import cycles shrank — lower MAX_ALL_IMPORT_MODULE_SCC* to "
        f"({len(all_sccs)}, {total_in_sccs}, {largest})"
    )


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


# All broker -> team_transfer imports are now eliminated via TeamTransferBrokerPort (CP1c).
_FROZEN_BROKER_TEAM_TRANSFER_MODULES: frozenset[str] = frozenset()


def test_secure_broker_import_does_not_load_runtime_host_packages() -> None:
    strict_forbidden = (
        "assistant_gateway",
        "custom_agents",
        "custom_tools",
        "team_services",
        "installation_authority",
        "strands",
    )
    for label, startup_code in (
        ("direct_import", "import secure_tool_broker.service"),
        (
            "cli_prepare_broker_process",
            "import assistant_cli\nassistant_cli._prepare_broker_process()\nimport secure_tool_broker.service",
        ),
    ):
        probe = f"""
import sys
{startup_code}

strict_forbidden = {strict_forbidden!r}
allowed_transfer = {sorted(_FROZEN_BROKER_TEAM_TRANSFER_MODULES)!r}
loaded_strict = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in strict_forbidden)
)
loaded_extra_transfer = sorted(
    name
    for name in sys.modules
    if (name == "team_transfer" or name.startswith("team_transfer."))
    and name not in allowed_transfer
)
if loaded_strict or loaded_extra_transfer:
    raise SystemExit(
        "{label} loaded forbidden modules: "
        + ", ".join(loaded_strict + loaded_extra_transfer)
    )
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


# All broker -> team_transfer imports are now eliminated via TeamTransferBrokerPort (CP1c).
_FROZEN_BROKER_TEAM_TRANSFER_IMPORTS: frozenset[tuple[str, str]] = frozenset()
_FROZEN_GATEWAY_TEAM_TRANSFER_IMPORTS: frozenset[tuple[str, str]] = frozenset()


def test_broker_does_not_import_agent_gateway_or_strands_runtimes() -> None:
    strict_forbidden = ("assistant_gateway", "custom_agents", "strands")
    violations: list[tuple[str, str]] = []
    seen_transfer: set[tuple[str, str]] = set()
    for path in (REPO_ROOT / "secure_tool_broker").rglob("*.py"):
        relative_path = path.relative_to(REPO_ROOT).as_posix()
        for imported in _imports(path):
            if imported.startswith(strict_forbidden):
                violations.append((relative_path, imported))
            elif imported == "team_transfer" or imported.startswith("team_transfer."):
                seen_transfer.add((relative_path, imported))
                if (relative_path, imported) not in _FROZEN_BROKER_TEAM_TRANSFER_IMPORTS:
                    violations.append((relative_path, imported))

    assert violations == []
    stale = sorted(_FROZEN_BROKER_TEAM_TRANSFER_IMPORTS - seen_transfer)
    assert not stale, f"Stale _FROZEN_BROKER_TEAM_TRANSFER_IMPORTS entries — remove: {stale}"


def test_assistant_gateway_does_not_import_team_transfer() -> None:
    violations: list[tuple[str, str]] = []
    seen_transfer: set[tuple[str, str]] = set()
    for path in (REPO_ROOT / "assistant_gateway").rglob("*.py"):
        relative_path = path.relative_to(REPO_ROOT).as_posix()
        for imported in _imports(path):
            if imported == "team_transfer" or imported.startswith("team_transfer."):
                seen_transfer.add((relative_path, imported))
                if (relative_path, imported) not in _FROZEN_GATEWAY_TEAM_TRANSFER_IMPORTS:
                    violations.append((relative_path, imported))

    assert violations == []
    stale = sorted(_FROZEN_GATEWAY_TEAM_TRANSFER_IMPORTS - seen_transfer)
    assert not stale, f"Stale _FROZEN_GATEWAY_TEAM_TRANSFER_IMPORTS entries — remove: {stale}"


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
        source = path.read_text(encoding="utf-8")
        if "model_providers.endpoints" not in source:
            continue
        tree = ast.parse(source)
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
        "runtime_settings.instance_config",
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
        "ua_kernel.gateway_domain",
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
        # limit stays six. Statement budget recalibrated from 128 to 139 after
        # Protocol 1.0 / Web Chat progress updates (#262, #281, #296, #298, #317, #320).
        ("assistant_gateway/gateway.py", "UserGateway", 6, 139),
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
        # Recalibrated from (134, 1_615) after PR #344 added 5 telemetry methods on UniversalAgent.
        ("custom_agents/strands_agent.py", "UniversalAgent", 139, 1_640),
        ("custom_agents/task_manager.py", "TaskManager", 96, 1_156),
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


# ADR-019: durable work is pulled, never pushed. Only the transport adapter and
# the Protocol 1 kernel subscribe to NATS, nothing creates a deliver group (the
# push consumer shape that handed work to busy agents), and only NATS_CLIENT_MODULES
# may touch a raw NATS/JetStream handle (cited by AGENTS.md, README_ARCHITECTURE.md,
# custom_transport/protocol1/state_records.py, and team_services/lock.py).
NATS_SUBSCRIBERS = frozenset(
    {
        "custom_transport/nats_pull.py",
        "custom_transport/protocol1/bucket_reads.py",
        "custom_transport/protocol1/dead_letters.py",
        "custom_transport/protocol1/live.py",
        "custom_transport/protocol1/mapping_check.py",
    }
)
NATS_CLIENT_MODULES = frozenset(
    {
        "custom_transport/jetstream_account.py",
        "custom_transport/nats_adapter.py",
        "custom_transport/nats_pull.py",
        "custom_transport/protocol1/blobs.py",
        "custom_transport/protocol1/bucket_reads.py",
        "custom_transport/protocol1/dead_letters.py",
        "custom_transport/protocol1/joining.py",
        "custom_transport/protocol1/live.py",
        "custom_transport/protocol1/mapping_check.py",
        "custom_transport/protocol1/state_records.py",
        "installation_authority/queues.py",
        "installation_authority/revocation.py",
        "installation_authority/service.py",
        "protocol1_durable/durable_outbox.py",
        "protocol1_durable/durable_receiver.py",
        "team_services/lock.py",
    }
)
NATS_CLIENT_NAMES = ("_js", "js", "jetstream", "_nc", "nc", "nats_client")
_RAW_NATS_HANDLE_METHODS = frozenset(
    {
        "subscribe",
        "pull_subscribe",
        "pull_subscribe_bind",
        "jetstream",
        "publish",
        "request",
        "key_value",
        "create_key_value",
        "object_store",
        "create_object_store",
        "add_stream",
        "update_stream",
        "delete_stream",
        "stream_info",
        "add_consumer",
        "delete_consumer",
        "consumer_info",
    }
)


@cache
def _production_python_files() -> tuple[Path, ...]:
    result: list[Path] = []
    for path in _project_python_files():
        parts = path.relative_to(REPO_ROOT).parts
        if not parts:
            continue
        if parts[0] in TOP_LEVEL_NON_RUNTIME_DIRS:
            continue
        if any(part in NON_RUNTIME_PARTS for part in parts):
            continue
        result.append(path)
    return tuple(result)


@cache
def _security_scoped_python_files() -> tuple[Path, ...]:
    """Broader scope matching 979702e3^ (includes scripts/ and .github/, excludes tests/ and top-level contracts/)."""
    result: list[Path] = []
    for path in _project_python_files():
        parts = path.relative_to(REPO_ROOT).parts
        if not parts:
            continue
        if parts[0] == "contracts":
            continue
        if any(part in NON_RUNTIME_PARTS for part in parts):
            continue
        result.append(path)
    return tuple(result)


_NATS_SUBSCRIPTION_PREFILTER = re.compile(
    r"\b(?:deliver_group|subscribe|pull_subscribe|pull_subscribe_bind)\b"
)
_NATS_IMPORT_PREFILTER = re.compile(r"\bnats\b")
_NATS_CLIENT_NAME_PREFILTER = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in NATS_CLIENT_NAMES) + r")\b"
)
_RAW_NATS_METHOD_PREFILTER = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in sorted(_RAW_NATS_HANDLE_METHODS)) + r")\b"
)


def _find_nats_subscription_violations(tree: ast.AST, relative: str) -> list[str]:
    offenders: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if any(keyword.arg == "deliver_group" for keyword in node.keywords):
            offenders.append(f"{relative}:{node.lineno} deliver_group")
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in {"subscribe", "pull_subscribe", "pull_subscribe_bind"}
            and _terminal_name(func.value) in NATS_CLIENT_NAMES
            and relative not in NATS_SUBSCRIBERS
        ):
            offenders.append(f"{relative}:{node.lineno} {func.attr}")
    return offenders


def _find_raw_nats_handle_violations(tree: ast.AST, relative: str) -> list[str]:
    if relative in NATS_CLIENT_MODULES:
        return []
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in _RAW_NATS_HANDLE_METHODS
                and _terminal_name(node.func.value) in NATS_CLIENT_NAMES
            ):
                offenders.append(f"{relative}:{node.lineno} {node.func.attr}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "nats" or alias.name.startswith("nats.aio"):
                    offenders.append(f"{relative}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nats.aio"):
            offenders.append(f"{relative}:{node.lineno} from {node.module}")
    return offenders


def test_work_is_pulled_and_only_the_transport_adapter_subscribes() -> None:
    offenders: list[str] = []
    active_subscribers: set[str] = set()
    for path in _security_scoped_python_files():
        text = path.read_text(encoding="utf-8")
        if not _NATS_SUBSCRIPTION_PREFILTER.search(text):
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=str(path))
        probe_hits = _find_nats_subscription_violations(tree, "__probe__")
        if probe_hits:
            active_subscribers.add(relative)
            if relative not in NATS_SUBSCRIBERS:
                offenders.extend(hit.replace("__probe__:", f"{relative}:", 1) for hit in probe_hits)
            else:
                # deliver_group is forbidden even in NATS_SUBSCRIBERS.
                offenders.extend(
                    hit.replace("__probe__:", f"{relative}:", 1)
                    for hit in probe_hits
                    if hit.endswith(" deliver_group")
                )
    assert offenders == []
    _assert_shrink_only_set(active_subscribers, NATS_SUBSCRIBERS, label="NATS_SUBSCRIBERS")


def test_only_listed_modules_use_raw_nats_handles() -> None:
    """Enforce NATS_CLIENT_MODULES cited in AGENTS.md, README_ARCHITECTURE.md, state_records.py, and lock.py."""
    assert "custom_transport/protocol1/state_records.py" in NATS_CLIENT_MODULES
    assert "team_services/lock.py" in NATS_CLIENT_MODULES
    offenders: list[str] = []
    active_clients: set[str] = set()
    for path in _security_scoped_python_files():
        text = path.read_text(encoding="utf-8")
        if not (
            _NATS_IMPORT_PREFILTER.search(text)
            or (_RAW_NATS_METHOD_PREFILTER.search(text) and _NATS_CLIENT_NAME_PREFILTER.search(text))
        ):
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=str(path))
        probe_hits = _find_raw_nats_handle_violations(tree, "__probe__")
        if probe_hits:
            active_clients.add(relative)
            if relative not in NATS_CLIENT_MODULES:
                offenders.extend(hit.replace("__probe__:", f"{relative}:", 1) for hit in probe_hits)
    assert offenders == []
    _assert_shrink_only_set(active_clients, NATS_CLIENT_MODULES, label="NATS_CLIENT_MODULES")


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
_OBJECTIVE_WRITE_PREFILTER = re.compile(
    r"\b(?:insert_objective|_insert_objective|_commit_change|change_objective)\b"
)


def test_only_the_objective_coordinator_writes_objective_records() -> None:
    offenders: list[str] = []
    for path in _security_scoped_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in OBJECTIVE_RECORD_WRITERS:
            continue
        text = path.read_text(encoding="utf-8")
        if not _OBJECTIVE_WRITE_PREFILTER.search(text):
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            through_store = node.attr == "change_objective" and ast.unparse(node.value).endswith("objective_repository")
            if node.attr in _OBJECTIVE_WRITES or through_store:
                offenders.append(f"{relative}:{node.lineno} {node.attr}")
    assert offenders == []


# Strands invocations that may skip invoke_with_tool_stop: the helper itself,
# the model-switch check, whose agent has no tools, the skill review, whose
# agent has no tools either and which runs inside its staging tool call as a
# counted call of the turn's ToolStop (turn_registry.run_on_turn_loop), and
# the LLM conversation compactor's summary agent (tools=[]), which uses
# invoke_async solely for structured-output compaction with timeout cancellation.
_INVOCATIONS_WITHOUT_TOOL_STOP = {
    "custom_agents/sdk/strands/turn_tool_stop.py",
    "custom_agents/runtime_model_switch.py",
    "custom_agents/skill_semantic_review.py",
    "custom_agents/conversation_compaction/llm_compactor.py",
}


def test_turns_call_strands_only_through_invoke_with_tool_stop() -> None:
    """A turn's commands stop with it only when its invocation carries its ToolStop
    (custom_agents.sdk.strands.turn_tool_stop)."""

    callers = set()
    for path in sorted((REPO_ROOT / "custom_agents").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "invoke_async" not in text and "stream_async" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"invoke_async", "stream_async"}
            ):
                callers.add(path.relative_to(REPO_ROOT).as_posix())
    assert callers - _INVOCATIONS_WITHOUT_TOOL_STOP == set()
    assert callers == _INVOCATIONS_WITHOUT_TOOL_STOP


# NOTE: test_production_code_uses_durable_waits_with_no_strands_interrupts from
# 979702e3^ was intentionally retired: PR #305 (5a8b8dec / f8f2bcae) restored
# custom_agents/sdk/strands/paused_tool_calls.py and local Strands interrupts for
# access-request waits, as documented in AGENTS.md.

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
    for path in _security_scoped_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in _REUSABLE_GRANT_IDS_ALLOWED:
            continue
        text = path.read_text(encoding="utf-8")
        if "reusable_grant_ids" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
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


# ---------------------------------------------------------------------------
# Phase 0.1 / 0.2 Hardened Shrink-Only Ratchets (Axiomatic Design Audit)
# ---------------------------------------------------------------------------

PHASE02_DELETED_ORPHAN_MODULES = (
    "custom_tools/raw_html_tool.py",
    "custom_agents/task_memory_snapshot_runtime.py",
    "custom_agents/memory_graph_context_builder.py",
    "custom_agents/custom_agent_utils.py",
    "custom_agents/context_engine/factory.py",
)


def test_phase02_deleted_orphan_modules_stay_deleted() -> None:
    assert [p for p in PHASE02_DELETED_ORPHAN_MODULES if (REPO_ROOT / p).exists()] == []


# Ratchet 2: Package-level SCC and 2-cycle caps (shrink-only, including nested */contracts/).
MAX_TOP_LEVEL_PKG_SCC = 0
MAX_TOP_LEVEL_PKG_TWO_CYCLES = 0
MAX_ALL_IMPORT_PKG_SCC = 0
MAX_ALL_IMPORT_PKG_TWO_CYCLES = 0


def _package_cycle_metrics(module_graph: dict[str, set[str]]) -> tuple[int, int]:
    pkg_edges: set[tuple[str, str]] = set()
    pkgs: set[str] = set()
    for src, targets in module_graph.items():
        sp = src.split(".")[0]
        pkgs.add(sp)
        for dst in targets:
            dp = dst.split(".")[0]
            pkgs.add(dp)
            if sp != dp:
                pkg_edges.add((sp, dp))
    pkg_graph: dict[str, set[str]] = {p: set() for p in pkgs}
    for sp, dp in pkg_edges:
        pkg_graph[sp].add(dp)
    sccs = _strongly_connected_components(pkg_graph)
    largest = max((len(c) for c in sccs), default=0)
    two_cycles = sum(1 for a, b in pkg_edges if (b, a) in pkg_edges) // 2
    return largest, two_cycles


def test_package_coupling_cycles_cannot_grow() -> None:
    top_scc, top_two = _package_cycle_metrics(_top_level_module_graph())
    all_scc, all_two = _package_cycle_metrics(_runtime_module_graph())
    assert top_scc <= MAX_TOP_LEVEL_PKG_SCC, f"Top-level package SCC grew to {top_scc} (max {MAX_TOP_LEVEL_PKG_SCC})"
    assert top_two <= MAX_TOP_LEVEL_PKG_TWO_CYCLES, f"Top-level package 2-cycles grew to {top_two} (max {MAX_TOP_LEVEL_PKG_TWO_CYCLES})"
    assert all_scc <= MAX_ALL_IMPORT_PKG_SCC, f"All-imports package SCC grew to {all_scc} (max {MAX_ALL_IMPORT_PKG_SCC})"
    assert all_two <= MAX_ALL_IMPORT_PKG_TWO_CYCLES, f"All-imports package 2-cycles grew to {all_two} (max {MAX_ALL_IMPORT_PKG_TWO_CYCLES})"
    assert (top_scc, top_two, all_scc, all_two) == (
        MAX_TOP_LEVEL_PKG_SCC,
        MAX_TOP_LEVEL_PKG_TWO_CYCLES,
        MAX_ALL_IMPORT_PKG_SCC,
        MAX_ALL_IMPORT_PKG_TWO_CYCLES,
    ), (
        "Package cycles shrank — lower MAX_*_PKG_* constants to "
        f"({top_scc}, {top_two}, {all_scc}, {all_two})"
    )


# Ratchet 4: Single-writer SQL table registry (shrink-only; instance_upgrades allowlisted until 0.11).
_SQL_WRITE_RE = re.compile(
    r"\b(?:INSERT\s+(?:OR\s+\w+\s+)?INTO|UPDATE|DELETE\s+FROM|REPLACE\s+INTO)\s+[\"`]?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_SQL_DYN_WRITE_RE = re.compile(
    r"\b(INSERT(?:\s+OR\s+\w+)?\s+INTO|DELETE\s+FROM|REPLACE\s+INTO)\s+[\"`]?\{DYNAMIC\}"
    r"|\b(UPDATE)\s+[\"`]?\{DYNAMIC\}\s+SET\b",
    re.IGNORECASE,
)
_SQL_DYN_PREFIX_RE = re.compile(
    r"\b(INSERT(?:\s+OR\s+\w+)?\s+INTO|DELETE\s+FROM|REPLACE\s+INTO|UPDATE)\s+[\"`]?(?:\{\}|%s)?\s*$",
    re.IGNORECASE,
)
_SQL_CREATE_RE = re.compile(
    r"\bCREATE\s+(?:VIRTUAL\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`]?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_SQL_NOT_TABLES = frozenset({"SET", "OR", "INTO", "FROM", "TABLE", "WHERE", "VALUES", "ON", "EXCLUDED"})
_ALLOWED_UPGRADE_SQL_WRITERS: frozenset[str] = frozenset()
FROZEN_MULTI_WRITER_SQL_TABLES: dict[str, frozenset[str]] = {}
# Pre-existing multi-writer tables written via imported table-name constants outside the 15-table scope.
# Shrink-only: no new table or writer may be added here.
FROZEN_IMPORTED_CONST_MULTI_WRITER_TABLES: dict[str, frozenset[str]] = {}
# Narrow DELETE-only dynamic bulk-deleter exception, pinned by (module, "DELETE", exact call-site count).
_ALLOWED_DYNAMIC_BULK_DELETERS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("storage.history_cleanup_repository", "DELETE", 2),
        ("storage.manager_retention", "DELETE", 1),
        ("storage.person_departure_repository", "DELETE", 2),
        ("storage.retention_runner", "DELETE", 2),
    }
)
# Exact shrink-only target table sets for each allowed dynamic bulk deleter.
_ALLOWED_DYNAMIC_BULK_DELETER_TABLES: dict[str, frozenset[str]] = {
    "storage.history_cleanup_repository": frozenset(
        {
            "case_memories",
            "memory_episodes",
            "task_handoff_events",
            "task_state_snapshots",
            "task_turn_deltas",
        }
    ),
    "storage.manager_retention": frozenset(
        {
            "access_change_plans",
            "access_events",
            "access_grant_uses",
            "access_grants",
            "access_notice_reads",
            "access_notices",
            "access_request_claims",
            "access_requests",
            "access_workflow_events_v2",
            "conversation_context_epochs",
            "task_state_snapshots",
            "task_turn_deltas",
        }
    ),
    "storage.person_departure_repository": frozenset(
        {
            "after_action_report_review_batches",
            "after_action_report_reviews",
            "change_cases",
            "change_ledger",
            "change_requests",
            "change_reviews",
            "completed_tasks",
            "conversation_artifacts",
            "conversation_context_epochs",
            "conversation_task_links",
            "conversation_thread_tags",
            "conversation_threads",
            "conversation_turn_tags",
            "knowledge_contributions",
            "knowledge_links",
            "knowledge_notes",
            "knowledge_pages",
            "knowledge_redirects",
            "knowledge_revisions",
            "knowledge_write_events",
            "knowledge_write_receipts",
            "objective_control_operations",
            "objective_work_checkpoints",
            "objective_work_installed_profiles",
            "objective_work_policies",
            "objective_work_profile_proposals",
            "objective_work_sessions",
            "objectives",
            "pinned_memory_fact_events",
            "pinned_memory_facts_active",
            "plans",
            "protocol1_operation_outcomes",
        }
    ),
    "storage.retention_runner": frozenset(
        {
            "access_events",
            "access_grants",
            "access_notices",
            "access_requests",
            "access_workflows_v2",
            "activity_events",
            "adapter_host_client_deliveries",
            "adapter_host_client_inbox",
            "after_action_report_review_batches",
            "after_action_report_reviews",
            "conversation_context_epochs",
            "conversation_task_links",
            "delegated_tasks",
            "execution_run_attempts",
            "gateway_credential_collections",
            "gateway_deliveries",
            "gateway_held_guidance",
            "gateway_questions",
            "gateway_tool_setups",
            "gateway_user_events",
            "gateway_user_link_codes",
            "gateway_user_web_invites",
            "gateway_user_web_tokens",
            "knowledge_contributions",
            "knowledge_notes",
            "knowledge_write_events",
            "memory_review_cleanup_events",
            "memory_review_jobs",
            "runtime_task_cancellations",
            "state/execution_artifacts",
            "task_state_snapshots",
            "telemetry_actions",
            "telemetry_spans",
            "telemetry_turns",
            "tool_setup_runs",
            "work_claims",
            "worker_task_handbacks",
        }
    ),
}
# Narrow single-site hold-restore exception for returning previously held departure rows.
_ALLOWED_DYNAMIC_HOLD_RESTORERS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("storage.person_departure_repository", "INSERT", 1),
    }
)
_ALLOWED_DYNAMIC_HOLD_RESTORER_TABLES: frozenset[str] = frozenset(
    {
        "conversation_artifacts",
        "conversation_context_epochs",
        "conversation_task_links",
        "conversation_thread_tags",
        "conversation_threads",
        "conversation_turn_tags",
        "knowledge_contributions",
        "knowledge_links",
        "knowledge_notes",
        "knowledge_pages",
        "knowledge_redirects",
        "knowledge_revisions",
        "knowledge_write_events",
        "pinned_memory_fact_events",
        "pinned_memory_facts_active",
    }
)
# Modules whose unresolved dynamic SQL writes iterate strictly over tables created by that same module
# (or companion schema module for change_ledger, or dynamic lease tables for db_locks).
# Pinned by (module, verb, exact call-site count) so no module can silently grow dynamic SQL writes.
_ALLOWED_OWN_TABLE_DYNAMIC_SQL_WRITERS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("storage.change_ledger", "DELETE", 2),
        ("storage.db_locks", "DELETE", 2),
        ("storage.db_locks", "INSERT", 1),
        ("storage.db_locks", "UPDATE", 1),
        ("storage.execution_control_repository", "INSERT", 1),
        ("storage.gateway_state_repository", "DELETE", 3),
        ("storage.gateway_state_repository", "UPDATE", 1),
        ("storage.knowledge_repository", "INSERT", 1),
        ("storage.thread_record_sql", "DELETE", 1),
        ("storage.work_ledger_sql", "DELETE", 1),
    }
)
# Exact schema-owner companions for own-table dynamic writers whose CREATE TABLE statements live in a schema module.
_OWN_TABLE_SCHEMA_COMPANIONS: dict[str, frozenset[str]] = {
    "storage.change_ledger": frozenset({"storage.change_ledger_schema"}),
}


def _module_string_constants(tree: ast.AST) -> dict[str, str]:
    constants: dict[str, str] = {}
    if not isinstance(tree, ast.Module):
        return constants
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            constants[stmt.target.id] = stmt.value.value
    return constants


def _resolve_import_from_module(
    current_module: str,
    node: ast.ImportFrom,
    package_modules: set[str],
) -> str:
    if node.level == 0:
        return node.module or ""
    parts = current_module.split(".")
    base = parts if current_module in package_modules else parts[:-1]
    up = node.level - 1
    if up > len(base):
        return ""
    prefix = base[: len(base) - up]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix)


def _resolve_sql_expr_str(
    expr: ast.AST | None,
    lc: dict[str, str],
    ic: dict[str, str],
    used_imported_tbls: set[str],
) -> str:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        if expr.id in lc:
            return lc[expr.id]
        if expr.id in ic:
            used_imported_tbls.add(ic[expr.id])
            return ic[expr.id]
    return "{DYNAMIC}"


def _render_format_call_sql(
    template: str,
    call: ast.Call,
    lc: dict[str, str],
    ic: dict[str, str],
    used_imported_tbls: set[str],
) -> str:
    kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    auto_idx = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal auto_idx
        token = match.group(0)
        if token in {"{{", "}}"}:
            return token
        field = match.group(1) or ""
        field_key = field.split("!", 1)[0].split(":", 1)[0]
        expr: ast.AST | None = None
        if field_key == "":
            if auto_idx < len(call.args):
                expr = call.args[auto_idx]
            auto_idx += 1
        elif field_key.isdigit():
            idx = int(field_key)
            if idx < len(call.args):
                expr = call.args[idx]
        else:
            expr = kw_map.get(field_key)
        return _resolve_sql_expr_str(expr, lc, ic, used_imported_tbls)

    return re.sub(r"\{\{|\}\}|\{([^{}]*)\}", _repl, template)


def _render_percent_sql(
    template: str,
    rhs: ast.AST,
    lc: dict[str, str],
    ic: dict[str, str],
    used_imported_tbls: set[str],
) -> str:
    pos_args: list[ast.AST] = list(rhs.elts) if isinstance(rhs, ast.Tuple) else [rhs]
    kw_args: dict[str, ast.AST] = {}
    if isinstance(rhs, ast.Dict):
        for k, v in zip(rhs.keys, rhs.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                kw_args[k.value] = v
    pos_idx = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal pos_idx
        token = match.group(0)
        if token == "%%":
            return "%"
        key = match.group(1)
        expr: ast.AST | None = None
        if key is not None:
            expr = kw_args.get(key)
        elif pos_idx < len(pos_args):
            expr = pos_args[pos_idx]
            pos_idx += 1
        return _resolve_sql_expr_str(expr, lc, ic, used_imported_tbls)

    return re.sub(r"%%|%(?:\(([^)]+)\))?[sdifr]", _repl, template)


_SQL_KEYWORD_PREFILTER = re.compile(
    r"(?i:\b(?:INSERT\s+(?:OR\s+\w+\s+)?INTO|DELETE\s+FROM|REPLACE\s+INTO"
    r"|CREATE\s+(?:VIRTUAL\s+)?TABLE"
    r"|UPDATE\s*(?:[\"`'{]|%s)"
    r"|UPDATE\s+[\"`]?[A-Za-z_][A-Za-z0-9_]*\s+SET\b))"
    r"|\bUPDATE\s+[\"`]?[A-Za-z_]"
)


def _find_sql_multi_writer_violations(
    trees_by_module: Mapping[str, ast.AST],
    *,
    package_modules: set[str] | None = None,
    local_consts_by_module: Mapping[str, Mapping[str, str]] | None = None,
    creators_by_module_out: dict[str, set[str]] | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], dict[tuple[str, str], int]]:
    pkg_mods = package_modules or set()
    if local_consts_by_module is not None:
        local_consts = local_consts_by_module
    else:
        local_consts = {mod: _module_string_constants(tree) for mod, tree in trees_by_module.items()}

    creators: dict[str, set[str]] = collections.defaultdict(set)
    literal_writers: dict[str, set[str]] = collections.defaultdict(set)
    imported_writers: dict[str, set[str]] = collections.defaultdict(set)
    dynamic_writes: collections.Counter[tuple[str, str]] = collections.Counter()

    def _record_creator(module: str, tbl: str) -> None:
        creators[tbl].add(module)
        if creators_by_module_out is not None:
            creators_by_module_out[module].add(tbl)

    def _record_rendered_sql(module: str, text: str, used_imported_tbls: set[str]) -> None:
        for tbl in _SQL_CREATE_RE.findall(text):
            _record_creator(module, tbl)
        if re.search(r"\b(INSERT|UPDATE|DELETE|REPLACE)\b", text, re.IGNORECASE):
            for tbl in _SQL_WRITE_RE.findall(text):
                if tbl.upper() in _SQL_NOT_TABLES:
                    continue
                if tbl in used_imported_tbls:
                    imported_writers[tbl].add(module)
                else:
                    literal_writers[tbl].add(module)
            if not module.startswith("instance_upgrades."):
                for match in _SQL_DYN_WRITE_RE.finditer(text):
                    verb = (match.group(1) or match.group(2)).split()[0].upper()
                    dynamic_writes[(module, verb)] += 1

    for module, tree in trees_by_module.items():
        lc = dict(local_consts.get(module, ()))
        ic: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                src_mod = _resolve_import_from_module(module, node, pkg_mods)
                src_consts = local_consts.get(src_mod)
                if not src_consts:
                    continue
                for alias in node.names:
                    if alias.name in src_consts:
                        ic[alias.asname or alias.name] = src_consts[alias.name]
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                for tbl in _SQL_CREATE_RE.findall(text):
                    _record_creator(module, tbl)
                if re.search(r"\b(INSERT|UPDATE|DELETE|REPLACE)\b", text):
                    for tbl in _SQL_WRITE_RE.findall(text):
                        if tbl.upper() not in _SQL_NOT_TABLES:
                            literal_writers[tbl].add(module)
            elif isinstance(node, ast.JoinedStr):
                parts: list[str] = []
                used_imported_tbls: set[str] = set()
                for part in node.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        parts.append(part.value)
                    elif isinstance(part, ast.FormattedValue):
                        parts.append(_resolve_sql_expr_str(part.value, lc, ic, used_imported_tbls))
                    else:
                        parts.append("{DYNAMIC}")
                _record_rendered_sql(module, "".join(parts), used_imported_tbls)
            elif (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Mod)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
            ):
                used_imported_tbls = set()
                rendered = _render_percent_sql(node.left.value, node.right, lc, ic, used_imported_tbls)
                _record_rendered_sql(module, rendered, used_imported_tbls)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "format"
                and isinstance(node.func.value, ast.Constant)
                and isinstance(node.func.value.value, str)
            ):
                used_imported_tbls = set()
                rendered = _render_format_call_sql(node.func.value.value, node, lc, ic, used_imported_tbls)
                _record_rendered_sql(module, rendered, used_imported_tbls)
            elif (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Add)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
            ):
                prefix_match = _SQL_DYN_PREFIX_RE.search(node.left.value)
                if prefix_match is not None:
                    used_imported_tbls = set()
                    rhs_val = _resolve_sql_expr_str(node.right, lc, ic, used_imported_tbls)
                    if rhs_val != "{DYNAMIC}":
                        _record_rendered_sql(module, node.left.value + rhs_val, used_imported_tbls)
                    elif not module.startswith("instance_upgrades."):
                        verb = prefix_match.group(1).split()[0].upper()
                        dynamic_writes[(module, verb)] += 1

    prod_multi: dict[str, set[str]] = {}
    imported_multi: dict[str, set[str]] = {}
    upgrade_writers: set[str] = set()
    all_tables = set(literal_writers) | set(imported_writers)
    for tbl in all_tables:
        if tbl not in creators:
            continue
        all_mods = literal_writers[tbl] | imported_writers[tbl]
        for mod in all_mods:
            if mod.startswith("instance_upgrades.") and mod not in creators[tbl]:
                upgrade_writers.add(mod)
        prod_lit = {mod for mod in literal_writers[tbl] if not mod.startswith("instance_upgrades.")}
        prod_imp = {mod for mod in imported_writers[tbl] if not mod.startswith("instance_upgrades.")}
        prod_all = prod_lit | prod_imp
        if len(prod_all) > 1:
            if len(prod_lit) > 1 or not (prod_imp - creators[tbl]):
                prod_multi[tbl] = prod_all
            else:
                imported_multi[tbl] = prod_all
    return prod_multi, imported_multi, upgrade_writers, dict(dynamic_writes)


def _assert_table_writer_registry_exact(
    actual: dict[str, set[str]],
    baseline: dict[str, frozenset[str]],
    *,
    label: str,
) -> None:
    new_tables = set(actual) - set(baseline)
    assert not new_tables, f"New {label} table(s): { {t: sorted(actual[t]) for t in sorted(new_tables)} }"
    extra_writers = {
        tbl: sorted(mods - baseline[tbl])
        for tbl, mods in actual.items()
        if mods - baseline[tbl]
    }
    assert not extra_writers, f"New writer(s) added to {label}: {extra_writers}"
    stale_tables = sorted(set(baseline) - set(actual))
    assert not stale_tables, f"Resolved {label} table(s) — remove from baseline: {stale_tables}"
    stale_writers = {
        tbl: sorted(baseline[tbl] - actual[tbl])
        for tbl in sorted(baseline)
        if baseline[tbl] - actual[tbl]
    }
    assert not stale_writers, f"Stale writer(s) in {label} — remove: {stale_writers}"


class _StreamingAstMapping(Mapping[str, ast.AST]):
    """Iterate ``(module, ast.Module)`` one file at a time without holding all ASTs in RAM."""

    def __init__(self, paths_by_module: dict[str, Path]) -> None:
        self._paths = paths_by_module

    def __getitem__(self, key: str) -> ast.AST:
        return _parsed_ast(self._paths[key])

    def __iter__(self):
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def items(self):  # type: ignore[override]
        for mod, path in self._paths.items():
            yield mod, _parsed_ast(path)


def test_single_writer_sql_table_ratchet() -> None:
    mod_map = _production_module_map()
    local_consts = {mod: dict(_module_facts(path).string_constants) for mod, path in mod_map.items()}
    sql_mod_paths = {
        mod: path
        for mod, path in mod_map.items()
        if _SQL_KEYWORD_PREFILTER.search(path.read_text(encoding="utf-8"))
    }
    package_modules = {mod for mod, path in mod_map.items() if path.name == "__init__.py"}
    creators_by_mod: dict[str, set[str]] = collections.defaultdict(set)
    prod_multi, imported_multi, upgrade_writers, dynamic_writes = _find_sql_multi_writer_violations(
        _StreamingAstMapping(sql_mod_paths),
        package_modules=package_modules,
        local_consts_by_module=local_consts,
        creators_by_module_out=creators_by_mod,
    )
    _assert_shrink_only_set(upgrade_writers, _ALLOWED_UPGRADE_SQL_WRITERS, label="instance_upgrades SQL writer")
    _assert_table_writer_registry_exact(
        prod_multi,
        FROZEN_MULTI_WRITER_SQL_TABLES,
        label="FROZEN_MULTI_WRITER_SQL_TABLES",
    )
    _assert_table_writer_registry_exact(
        imported_multi,
        FROZEN_IMPORTED_CONST_MULTI_WRITER_TABLES,
        label="FROZEN_IMPORTED_CONST_MULTI_WRITER_TABLES",
    )
    # Enforce DELETE-only invariant on _ALLOWED_DYNAMIC_BULK_DELETERS.
    non_delete_bulk = [entry for entry in _ALLOWED_DYNAMIC_BULK_DELETERS if entry[1] != "DELETE"]
    assert not non_delete_bulk, f"_ALLOWED_DYNAMIC_BULK_DELETERS must be DELETE-only: {non_delete_bulk}"

    allowed_dynamic_entries = (
        _ALLOWED_DYNAMIC_BULK_DELETERS
        | _ALLOWED_DYNAMIC_HOLD_RESTORERS
        | _ALLOWED_OWN_TABLE_DYNAMIC_SQL_WRITERS
    )
    expected_dynamic = {(mod, verb): count for mod, verb, count in allowed_dynamic_entries}
    assert len(expected_dynamic) == len(allowed_dynamic_entries), "Overlapping dynamic SQL writer pin entries"

    unexpected_dynamic = {
        key: count for key, count in dynamic_writes.items() if key not in expected_dynamic
    }
    assert not unexpected_dynamic, f"Unexpected dynamic-target SQL write(s): {sorted(unexpected_dynamic.items())}"
    grew_dynamic = {
        key: (count, expected_dynamic[key])
        for key, count in dynamic_writes.items()
        if key in expected_dynamic and count > expected_dynamic[key]
    }
    assert not grew_dynamic, f"Dynamic-target SQL write count grew: {sorted(grew_dynamic.items())}"
    stale_dynamic = {
        key: (dynamic_writes.get(key, 0), expected_count)
        for key, expected_count in expected_dynamic.items()
        if dynamic_writes.get(key, 0) < expected_count
    }
    assert not stale_dynamic, f"Dynamic-target SQL write count shrank — tighten pin: {sorted(stale_dynamic.items())}"

    # Verify target table sets for allowed dynamic bulk deleters and hold-restorer (shrink-only).
    _assert_dynamic_writer_target_tables(
        mod_map,
        package_modules=package_modules,
        local_str=local_consts,
        creators_by_mod=creators_by_mod,
    )


def _extract_string_collection(
    val: ast.AST,
    resolved_strings: dict[str, str],
    resolved_collections: dict[str, tuple[str, ...]],
) -> tuple[str, ...] | None:
    if isinstance(val, ast.Dict):
        keys: list[str] = []
        for key in val.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.append(key.value)
            elif isinstance(key, ast.Name) and key.id in resolved_strings:
                keys.append(resolved_strings[key.id])
            else:
                return None
        return tuple(keys) if keys else None
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id in {"frozenset", "set", "tuple"}
        and len(val.args) == 1
    ):
        arg = val.args[0]
        if isinstance(arg, ast.Name) and arg.id in resolved_collections:
            return resolved_collections[arg.id]
        val = arg
    if not isinstance(val, (ast.Tuple, ast.List, ast.Set)):
        return None
    collected: list[str] = []
    for elt in val.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            collected.append(elt.value)
        elif isinstance(elt, ast.Name) and elt.id in resolved_strings:
            collected.append(resolved_strings[elt.id])
        elif (
            isinstance(elt, ast.Starred)
            and isinstance(elt.value, ast.Name)
            and elt.value.id in resolved_collections
        ):
            collected.extend(resolved_collections[elt.value.id])
        elif (
            isinstance(elt, (ast.Tuple, ast.List))
            and elt.elts
            and isinstance(elt.elts[0], ast.Constant)
            and isinstance(elt.elts[0].value, str)
        ):
            collected.append(elt.elts[0].value)
        else:
            return None
    return tuple(collected) if collected else None


def _module_string_collection_constants(
    tree: ast.AST,
    resolved_strings: dict[str, str],
    resolved_collections: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    if not isinstance(tree, ast.Module):
        return out
    bodies: list[list[ast.stmt]] = [tree.body]
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            bodies.append(stmt.body)
    for body in bodies:
        for stmt in body:
            name: str | None = None
            val: ast.AST | None = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name, val = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                name, val = stmt.target.id, stmt.value
            if not name or val is None:
                continue
            extracted = _extract_string_collection(val, resolved_strings, resolved_collections)
            if extracted is not None:
                out[name] = extracted
    return out


def _resolve_table_arg(
    expr: ast.AST | None,
    resolved_strings: dict[str, str],
) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name) and expr.id in resolved_strings:
        return resolved_strings[expr.id]
    return None


def _collect_manager_retention_dynamic_tables(
    tree: ast.AST,
    resolved_strings: dict[str, str],
) -> set[str]:
    tables: set[str] = set()
    unresolved: list[str] = []
    # Track `_run_per_group_cap` body so its internal `_delete_by_single_key(..., table, ...)`
    # forwarding call is covered by every caller of `_run_per_group_cap(table=...)`.
    per_group_internal_calls: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_per_group_cap":
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Name)
                    and inner.func.id == "_delete_by_single_key"
                ):
                    per_group_internal_calls.add(id(inner))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "_delete_by_single_key":
            if id(node) in per_group_internal_calls:
                continue
            arg: ast.AST | None = node.args[2] if len(node.args) >= 3 else None
            if arg is None:
                for kw in node.keywords:
                    if kw.arg == "table":
                        arg = kw.value
                        break
            val = _resolve_table_arg(arg, resolved_strings)
            if val is None:
                unresolved.append(f"storage.manager_retention:{node.lineno} _delete_by_single_key")
            else:
                tables.add(val)
        elif node.func.id == "_run_per_group_cap":
            arg = None
            for kw in node.keywords:
                if kw.arg == "table":
                    arg = kw.value
                    break
            if arg is None and len(node.args) >= 3:
                arg = node.args[2]
            val = _resolve_table_arg(arg, resolved_strings)
            if val is None:
                unresolved.append(f"storage.manager_retention:{node.lineno} _run_per_group_cap")
            else:
                tables.add(val)
    assert not unresolved, f"Unresolved dynamic table target(s) in storage.manager_retention: {unresolved}"
    return tables


def _collect_own_table_dynamic_targets(
    mod: str,
    tree: ast.AST,
    *,
    resolved_strings: dict[str, str],
    resolved_collections: dict[str, tuple[str, ...]],
) -> set[str]:
    """Fail-closed backward resolver from every dynamic SQL write site in an own-table module.

    Starting at each f-string dynamic SQL write, inspects the interpolated table
    expression regardless of variable name and traces its binding backwards
    through enclosing loops/comprehensions, module/class constants, dict-key
    guards (e.g. ``_require_transfer_table``), and in-module callers for
    function-parameter table names. Any unresolvable target fails closed.
    """

    targets: set[str] = set()
    unresolved: list[str] = []

    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def _resolve_iterable(iter_node: ast.AST) -> tuple[str, ...] | None:
        if isinstance(iter_node, ast.Name) and iter_node.id in resolved_collections:
            return resolved_collections[iter_node.id]
        if (
            isinstance(iter_node, ast.Attribute)
            and isinstance(iter_node.value, ast.Name)
            and iter_node.value.id in {"self", "cls"}
            and iter_node.attr in resolved_collections
        ):
            return resolved_collections[iter_node.attr]
        return _extract_string_collection(iter_node, resolved_strings, resolved_collections)

    def _if_guard_tables(if_node: ast.If, param_name: str) -> tuple[str, ...] | None:
        test = if_node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == param_name
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.NotIn)
            and len(test.comparators) == 1
            and any(isinstance(stmt, ast.Raise) for stmt in ast.walk(ast.Module(body=if_node.body, type_ignores=[])))
        ):
            return _resolve_iterable(test.comparators[0])
        return None

    # Index helper guard functions in this module: `def guard(param): if param not in CONST: raise ...`
    guard_fn_tables: dict[str, tuple[str, ...]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1:
            param_name = node.args.args[0].arg
            for sub in ast.walk(node):
                if isinstance(sub, ast.If):
                    allowed = _if_guard_tables(sub, param_name)
                    if allowed is not None:
                        guard_fn_tables[node.name] = allowed
                        break

    def _dynamic_table_exprs(fstr: ast.JoinedStr) -> list[ast.expr]:
        """Return every FormattedValue expression positioned as a dynamic SQL write target."""

        # Build a placeholder string with indexed tokens so we locate exact expressions.
        parts: list[str] = []
        expr_by_idx: dict[int, ast.expr] = {}
        for idx, part in enumerate(fstr.values):
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                if isinstance(part.value, ast.Name) and part.value.id in resolved_strings:
                    parts.append(resolved_strings[part.value.id])
                else:
                    parts.append(f"{{DYN_{idx}}}")
                    expr_by_idx[idx] = part.value
        rendered = "".join(parts)
        dyn_re = re.compile(
            r"\b(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|DELETE\s+FROM|REPLACE\s+INTO)\s+[\"`]?\{DYN_(\d+)\}"
            r"|\bUPDATE\s+[\"`]?\{DYN_(\d+)\}\s+SET\b",
            re.IGNORECASE,
        )
        found: list[ast.expr] = []
        for match in dyn_re.finditer(rendered):
            idx_str = match.group(1) or match.group(2)
            found.append(expr_by_idx[int(idx_str)])
        return found

    def _target_binds_name(target: ast.AST, var_name: str) -> bool:
        if isinstance(target, ast.Name):
            return target.id == var_name
        if isinstance(target, ast.Tuple) and target.elts and isinstance(target.elts[0], ast.Name):
            return target.elts[0].id == var_name
        return False

    def _param_is_reassigned(fn_node: ast.FunctionDef, param_name: str) -> bool:
        # Name-based check covering every Python binding/re-binding form inside the function:
        # Store/Del Name contexts (Assign, AugAssign, AnnAssign, For, AsyncFor, With, AsyncWith,
        # NamedExpr, Delete), except-as, import-as, match captures, global/nonlocal, and nested defs.
        for sub in ast.walk(fn_node):
            if sub is fn_node:
                continue
            if (
                isinstance(sub, ast.Name)
                and sub.id == param_name
                and isinstance(sub.ctx, (ast.Store, ast.Del))
            ):
                return True
            if isinstance(sub, ast.ExceptHandler) and sub.name == param_name:
                return True
            if isinstance(sub, ast.alias):
                bound = sub.asname or sub.name.split(".", 1)[0]
                if bound == param_name:
                    return True
            if isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name == param_name:
                return True
            if isinstance(sub, ast.MatchMapping) and sub.rest == param_name:
                return True
            if isinstance(sub, (ast.Global, ast.Nonlocal)) and param_name in sub.names:
                return True
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == param_name:
                return True
        return False

    def _resolve_param_from_fn(fn_node: ast.FunctionDef, param_name: str, lineno: int) -> tuple[str, ...] | None:
        # Require an explicit top-level runtime membership guard (`if param not in CONST: raise ...`
        # or `guard_fn(param)` against a pinned module/class constant) placed before the dynamic SQL
        # write, and forbid reassigning the parameter anywhere in the function. In-module call-site
        # scans are intentionally NOT accepted, because another module could still pass a foreign table.
        if _param_is_reassigned(fn_node, param_name):
            unresolved.append(
                f"{mod}:{lineno} parameter {param_name!r} of {fn_node.name} is reassigned in the function body"
            )
            return None
        for stmt in fn_node.body:
            if getattr(stmt, "lineno", lineno) >= lineno:
                break
            if isinstance(stmt, ast.If):
                allowed = _if_guard_tables(stmt, param_name)
                if allowed is not None:
                    return allowed
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id in guard_fn_tables
                and len(stmt.value.args) == 1
                and isinstance(stmt.value.args[0], ast.Name)
                and stmt.value.args[0].id == param_name
            ):
                return guard_fn_tables[stmt.value.func.id]

        unresolved.append(
            f"{mod}:{lineno} parameter {param_name!r} of {fn_node.name} lacks a top-level runtime membership guard before SQL execution"
        )
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        for expr in _dynamic_table_exprs(node):
            if not isinstance(expr, ast.Name):
                unresolved.append(f"{mod}:{node.lineno} non-name dynamic table expression {ast.unparse(expr)}")
                continue
            var_name = expr.id
            cur: ast.AST | None = node
            resolved: tuple[str, ...] | None = None
            found_binding = False
            while cur is not None:
                parent = parent_map.get(id(cur))
                if isinstance(parent, ast.For) and _target_binds_name(parent.target, var_name):
                    found_binding = True
                    resolved = _resolve_iterable(parent.iter)
                    if resolved is None:
                        unresolved.append(f"{mod}:{node.lineno} loop {var_name!r} over {ast.unparse(parent.iter)}")
                    break
                if isinstance(parent, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
                    for gen in parent.generators:
                        if _target_binds_name(gen.target, var_name):
                            found_binding = True
                            resolved = _resolve_iterable(gen.iter)
                            if resolved is None:
                                unresolved.append(
                                    f"{mod}:{node.lineno} comprehension {var_name!r} over {ast.unparse(gen.iter)}"
                                )
                            break
                    if found_binding:
                        break
                if isinstance(parent, ast.FunctionDef):
                    all_params = {
                        *(a.arg for a in parent.args.args),
                        *(a.arg for a in parent.args.kwonlyargs),
                    }
                    if var_name in all_params:
                        found_binding = True
                        resolved = _resolve_param_from_fn(parent, var_name, node.lineno)
                    break
                cur = parent
            if not found_binding:
                unresolved.append(f"{mod}:{node.lineno} unbound dynamic table variable {var_name!r}")
            elif resolved is not None:
                targets.update(resolved)

    assert not unresolved, f"Unresolved dynamic SQL write target(s) in own-table writer {mod}: {unresolved}"
    return targets


def _assert_dynamic_writer_target_tables(
    mod_map: dict[str, Path],
    *,
    package_modules: set[str],
    local_str: dict[str, dict[str, str]],
    creators_by_mod: dict[str, set[str]],
) -> None:
    tree_cache: dict[str, ast.AST] = {}
    base_col_cache: dict[str, dict[str, tuple[str, ...]]] = {}

    def _get_tree(mod: str) -> ast.AST:
        tree = tree_cache.get(mod)
        if tree is None:
            tree = _parsed_ast(mod_map[mod])
            tree_cache[mod] = tree
        return tree

    def _get_base_col(mod: str) -> dict[str, tuple[str, ...]]:
        col = base_col_cache.get(mod)
        if col is None:
            if mod in mod_map:
                col = _module_string_collection_constants(_get_tree(mod), local_str.get(mod, {}), {})
            else:
                col = {}
            base_col_cache[mod] = col
        return col

    def _resolved_for(mod: str) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
        tree = _get_tree(mod)
        s = dict(local_str.get(mod, {}))
        c = dict(_get_base_col(mod))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                src = _resolve_import_from_module(mod, node, package_modules)
                src_str = local_str.get(src, {})
                src_col = _get_base_col(src) if src in mod_map else {}
                for alias in node.names:
                    asname = alias.asname or alias.name
                    if alias.name in src_str:
                        s[asname] = src_str[alias.name]
                    if alias.name in src_col:
                        c[asname] = src_col[alias.name]
        c.update(_module_string_collection_constants(tree, s, c))
        return s, c

    # 1. Cross-table dynamic bulk deleters: fail closed on missing constants or unresolved call targets.
    actual_bulk: dict[str, set[str]] = {}
    _, hc_col = _resolved_for("storage.history_cleanup_repository")
    hc_tables = hc_col.get("_MEMORY_GRAPH_TASK_TABLES")
    assert hc_tables, "storage.history_cleanup_repository._MEMORY_GRAPH_TASK_TABLES missing or unresolvable"
    actual_bulk["storage.history_cleanup_repository"] = set(hc_tables)

    mr_str, _ = _resolved_for("storage.manager_retention")
    actual_bulk["storage.manager_retention"] = _collect_manager_retention_dynamic_tables(
        _get_tree("storage.manager_retention"), mr_str
    )

    pd_str, pd_col = _resolved_for("storage.person_departure_repository")
    pd_personal = pd_col.get("KNOWLEDGE_PERSONAL_TABLES")
    assert pd_personal, "KNOWLEDGE_PERSONAL_TABLES missing or unresolvable in storage.person_departure_repository"
    pd_tables: set[str] = set(pd_personal)
    pd_unresolved: list[str] = []
    # Track the single known list-comp `[_RecordSet(table, ...) for table in KNOWLEDGE_PERSONAL_TABLES]`.
    known_personal_comp_calls: set[int] = set()
    pd_tree = _get_tree("storage.person_departure_repository")
    for node in ast.walk(pd_tree):
        if (
            isinstance(node, ast.ListComp)
            and len(node.generators) == 1
            and isinstance(node.generators[0].iter, ast.Name)
            and node.generators[0].iter.id == "KNOWLEDGE_PERSONAL_TABLES"
            and isinstance(node.elt, ast.Call)
            and isinstance(node.elt.func, ast.Name)
            and node.elt.func.id == "_RecordSet"
        ):
            known_personal_comp_calls.add(id(node.elt))
    for node in ast.walk(pd_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_RecordSet":
            if id(node) in known_personal_comp_calls:
                continue
            arg0: ast.AST | None = node.args[0] if node.args else None
            if arg0 is None:
                for kw in node.keywords:
                    if kw.arg == "table":
                        arg0 = kw.value
                        break
            val = _resolve_table_arg(arg0, pd_str)
            if val is None:
                pd_unresolved.append(f"storage.person_departure_repository:{node.lineno} _RecordSet")
            else:
                pd_tables.add(val)
    assert not pd_unresolved, f"Unresolved _RecordSet table target(s): {pd_unresolved}"
    actual_bulk["storage.person_departure_repository"] = pd_tables

    rr_str, _ = _resolved_for("storage.retention_rules")
    rr_tables: set[str] = set()
    rr_unresolved: list[str] = []
    for node in ast.walk(_get_tree("storage.retention_rules")):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "RetentionRule":
            tbl_expr: ast.AST | None = None
            for kw in node.keywords:
                if kw.arg == "table":
                    tbl_expr = kw.value
                    break
            val = _resolve_table_arg(tbl_expr, rr_str)
            if val is None:
                rr_unresolved.append(f"storage.retention_rules:{node.lineno} RetentionRule")
            else:
                rr_tables.add(val)
    assert not rr_unresolved, f"Unresolved RetentionRule table target(s): {rr_unresolved}"
    actual_bulk["storage.retention_runner"] = rr_tables

    for mod, expected_tables in sorted(_ALLOWED_DYNAMIC_BULK_DELETER_TABLES.items()):
        _assert_shrink_only_set(
            actual_bulk[mod],
            expected_tables,
            label=f"dynamic bulk-deleter target table for {mod}",
        )

    # 2. Hold-restorer target tables must exist and match _HOLDABLE_TABLES exactly (shrink-only).
    holdable = pd_col.get("_HOLDABLE_TABLES")
    assert holdable, "storage.person_departure_repository._HOLDABLE_TABLES missing or unresolvable"
    _assert_shrink_only_set(
        set(holdable),
        _ALLOWED_DYNAMIC_HOLD_RESTORER_TABLES,
        label="dynamic hold-restorer target table",
    )

    # 3. Verify own-table dynamic SQL writers only iterate tables they (or their schema companion) create.
    all_created_tables = set().union(*creators_by_mod.values()) if creators_by_mod else set()
    own_dynamic_mods = {mod for mod, _, _ in _ALLOWED_OWN_TABLE_DYNAMIC_SQL_WRITERS} - {"storage.db_locks"}
    for mod in sorted(own_dynamic_mods):
        owned = set(creators_by_mod.get(mod, ()))
        for comp in _OWN_TABLE_SCHEMA_COMPANIONS.get(mod, ()):
            owned.update(creators_by_mod.get(comp, ()))
        mod_str, mod_col = _resolved_for(mod)
        dynamic_targets = _collect_own_table_dynamic_targets(
            mod,
            _get_tree(mod),
            resolved_strings=mod_str,
            resolved_collections=mod_col,
        )
        foreign_targets = {tbl for tbl in dynamic_targets if tbl in all_created_tables and tbl not in owned}
        assert not foreign_targets, (
            f"Own-table dynamic SQL writer {mod} targets foreign table(s): {sorted(foreign_targets)}"
        )


# Ratchet 5: Every production Strands @tool must be an exact key in
# ua_definitions/access/tools/functions.yaml (a tool's functions mapping or dispatchers).
# MCP server endpoint tools exposed via FastMCP (mcp/noop_mcp.py, mcp/skills_mcp.py) are
# governed by mcp:* server entries rather than Strands fn:* Python tool entries.
_ALLOWED_NON_STRANDS_MCP_TOOLS = frozenset(
    {
        ("mcp/noop_mcp.py", "noop_echo"),
        ("mcp/skills_mcp.py", "load_skill"),
    }
)


def _load_catalog_function_names(functions_yaml_path: Path) -> frozenset[str]:
    data = yaml.safe_load(functions_yaml_path.read_text(encoding="utf-8")) or {}
    names: set[str] = set()
    for entry in data.get("tools") or ():
        if isinstance(entry, dict):
            names.update((entry.get("functions") or {}).keys())
    names.update((data.get("dispatchers") or {}).keys())
    return frozenset(names)


def _strands_tool_aliases(tree: ast.AST) -> set[str]:
    """Return local names imported as strands.tool (e.g. 'from strands import tool as strands_tool')."""
    aliases: set[str] = {"tool"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "strands" or node.module.startswith("strands.")
        ):
            for alias in node.names:
                if alias.name == "tool":
                    aliases.add(alias.asname or alias.name)
    return aliases


def _find_tool_decorators(tree: ast.AST, relative: str) -> list[tuple[str, int, str]]:
    aliases = _strands_tool_aliases(tree)
    found: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                matches = (
                    dec_src in aliases
                    or any(dec_src.startswith(f"{alias}(") for alias in aliases)
                    or dec_src.endswith(".tool")
                    or ".tool(" in dec_src
                )
                if matches:
                    tool_name = node.name
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                tool_name = kw.value.value
                    found.append((relative, node.lineno, tool_name))
    return found


def _find_uncatalogued_strands_tools(
    trees_by_rel: dict[str, ast.AST],
    catalog_names: frozenset[str],
) -> list[tuple[str, int, str]]:
    uncatalogued: list[tuple[str, int, str]] = []
    for relative, tree in trees_by_rel.items():
        for rel, lineno, name in _find_tool_decorators(tree, relative):
            if (rel, name) in _ALLOWED_NON_STRANDS_MCP_TOOLS:
                continue
            if name not in catalog_names:
                uncatalogued.append((rel, lineno, name))
    return uncatalogued


_STRANDS_TOOL_DECORATOR_PREFILTER = re.compile(r"@[^\n]*tool|\bfrom\s+strands\b|@\s*\(")


def test_every_production_strands_tool_is_catalogued() -> None:
    catalog_names = _load_catalog_function_names(REPO_ROOT / "ua_definitions" / "access" / "tools" / "functions.yaml")
    uncatalogued: list[tuple[str, int, str]] = []
    for path in _production_python_files():
        text = path.read_text(encoding="utf-8")
        if "@" not in text or not _STRANDS_TOOL_DECORATOR_PREFILTER.search(text):
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=str(path))
        for rel, lineno, name in _find_tool_decorators(tree, relative):
            if (rel, name) in _ALLOWED_NON_STRANDS_MCP_TOOLS:
                continue
            if name not in catalog_names:
                uncatalogued.append((rel, lineno, name))
    assert uncatalogued == [], f"Uncatalogued Strands @tool function(s): {uncatalogued}"


# Ratchet 7: R1 external private-field access channels on UniversalAgent, AgentProcessHost, TaskManager.
# _R1_OWNERS is defined near _ModuleFacts so single-pass extraction records R1 candidate sites directly.
FROZEN_R1_PRIVATE_FIELD_SITES_BY_MODULE: dict[str, int] = {}
MAX_R1_PRIVATE_FIELD_CHANNELS = 0
MAX_R1_PRIVATE_FIELD_SITES = 0

# Sibling shrink-only ratchet (C20, C22): measures undeclared private attributes on R1 owner
# receivers (UniversalAgent, TaskManager, AgentProcessHost) outside their owner module across:
# (a) direct private attribute access (`owner._x`),
# (b) `getattr`/`setattr`/`hasattr`/`delattr`/`object.__setattr__`/`object.__getattribute__`
#     with a private string literal or module-level string constant,
# (c) any unresolved dynamic attribute name on an owner receiver (counted as `<dynamic-name>`
#     so helpers like `_observer_memory` or attribute-name loops cannot grow unseen), and
# (d) private identifier string literals passed alongside an owner receiver.
# Tracked as a counted, strictly shrink-only follow-up; includes 14 read-only (never-written
# in prod) literal names, two of which (`_remote_access_decider`, `_custody_window_guard` in
# custom_agents.access_runtime) are inactive Protocol 1.1/1.2 enforcers left untouched.
FROZEN_DYNAMIC_OWNER_PRIVATE_ATTR_SITES_BY_MODULE: dict[str, int] = {
    "custom_agents.access_request_runtime": 3,
    "custom_agents.access_runtime": 14,
    "custom_agents.access_workflows": 2,
    "custom_agents.agent_host": 14,
    "custom_agents.agent_instantiation_service": 1,
    "custom_agents.agent_liveness": 2,
    "custom_agents.change_review_runtime": 5,
    "custom_agents.change_writers": 2,
    "custom_agents.context_debug_dump": 2,
    "custom_agents.contract_drain": 3,
    "custom_agents.contract_drain_state": 1,
    "custom_agents.delegated_work_runtime": 4,
    "custom_agents.internal_improvement_runtime": 16,
    "custom_agents.lease_loss_wind_down": 2,
    "custom_agents.model_runtime_profile": 1,
    "custom_agents.orphaned_subtasks": 4,
    "custom_agents.orphaned_work_takeover": 2,
    "custom_agents.pending_report_runtime": 6,
    "custom_agents.person_model_runtime": 1,
    "custom_agents.record_busy_enrichment": 1,
    "custom_agents.relayed_task_controls": 2,
    "custom_agents.runtime_configuration_context": 1,
    "custom_agents.runtime_recovery": 11,
    "custom_agents.runtime_restart_service": 1,
    "custom_agents.runtime_settings_service": 1,
    "custom_agents.schedule_worker_controller": 6,
    "custom_agents.shared_work_context": 3,
    "custom_agents.shared_work_runtime": 12,
    "custom_agents.stable_agent_identity": 3,
    "custom_agents.strands_team": 1,
    "custom_agents.subtask_watchdog_runtime": 4,
    "custom_agents.task_queue_safety": 1,
    "custom_agents.task_steering_runtime": 2,
    "custom_agents.task_terminalization_runtime": 3,
    "custom_agents.timed_wait_runtime": 5,
    "custom_agents.tool_loading": 2,
    "custom_agents.tool_setup_run_runtime": 6,
    "custom_agents.tool_sync": 1,
    "custom_agents.verified_sender": 3,
    "custom_agents.work_ledger": 1,
    "custom_agents.worker_handback_runtime": 4,
    "custom_agents.worker_pool_limits": 2,
    "custom_agents.worker_steering_hold": 5,
    "custom_tools.local_media_context_tool": 1,
    "custom_tools.providers.access_workflows": 2,
    "custom_tools.providers.change_review": 2,
    "custom_tools.providers.runtime_control": 2,
    "custom_tools.providers.telemetry": 2,
    "storage.tool_setup_run_repository": 2,
}
MAX_DYNAMIC_OWNER_PRIVATE_ATTR_NAMES = 68
MAX_DYNAMIC_OWNER_PRIVATE_ATTR_SITES = 177


def _collect_owner_private_fields(trees_by_module: dict[str, ast.AST]) -> dict[str, set[str]]:
    class_idx: dict[str, ast.ClassDef] = {}
    for tree in trees_by_module.values():
        for node in getattr(tree, "body", ()):
            if isinstance(node, ast.ClassDef):
                class_idx.setdefault(node.name, node)

    def _fields_of(cls_name: str, seen: set[str]) -> set[str]:
        if cls_name in seen or cls_name not in class_idx:
            return set()
        seen.add(cls_name)
        node = class_idx[cls_name]
        out: set[str] = set()
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "self"
                and isinstance(sub.ctx, ast.Store)
                and sub.attr.startswith("_")
                and not sub.attr.startswith("__")
            ):
                out.add(sub.attr)
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.target.id.startswith("_"):
                out.add(sub.target.id)
            elif (
                isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                and sub.name.startswith("_")
                and not sub.name.startswith("__")
            ):
                out.add(sub.name)
        for base in node.bases:
            bname = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            if bname:
                out |= _fields_of(bname, seen)
        return out

    return {cls: _fields_of(cls, set()) for cls in _R1_OWNERS}


@cache
def _production_r1_owner_private_fields() -> dict[str, frozenset[str]]:
    """Collect private fields for _R1_OWNERS by parsing only the owner classes and their base classes."""
    mod_map = _production_module_map()
    class_to_mod: dict[str, str] = {}
    for mod, path in mod_map.items():
        for cls_name in _module_facts(path).top_level_classes:
            class_to_mod.setdefault(cls_name, mod)
    needed_trees: dict[str, ast.AST] = {}
    pending_classes = list(_R1_OWNERS)
    seen_classes: set[str] = set()
    while pending_classes:
        cls_name = pending_classes.pop()
        if cls_name in seen_classes:
            continue
        seen_classes.add(cls_name)
        mod = class_to_mod.get(cls_name)
        if mod is None:
            continue
        if mod not in needed_trees:
            needed_trees[mod] = _parsed_ast(mod_map[mod])
        for stmt in getattr(needed_trees[mod], "body", ()):
            if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                for base in stmt.bases:
                    bname = (
                        base.id
                        if isinstance(base, ast.Name)
                        else (base.attr if isinstance(base, ast.Attribute) else None)
                    )
                    if bname and bname not in seen_classes:
                        pending_classes.append(bname)
                break
    return {cls: frozenset(fields) for cls, fields in _collect_owner_private_fields(needed_trees).items()}


def _count_r1_private_field_accesses(
    trees_by_module: Mapping[str, ast.AST],
    *,
    owner_fields: Mapping[str, set[str] | frozenset[str]] | None = None,
) -> tuple[int, int, dict[str, int]]:
    resolved_owner_fields = owner_fields if owner_fields is not None else _collect_owner_private_fields(trees_by_module)
    channel_count = 0
    site_count = 0
    by_module: dict[str, int] = {}
    for mod, tree in trees_by_module.items():
        hits: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
        for node in ast.walk(tree):
            recv: str | None = None
            attr: str | None = None
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                recv = _dotted_name(node.value)
                attr = node.attr
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "setattr", "hasattr"}
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value.startswith("_")
                and not node.args[1].value.startswith("__")
            ):
                recv = _dotted_name(node.args[0])
                attr = node.args[1].value
            if recv is None or attr is None or recv not in _R1_ALL_RECEIVERS:
                continue
            for cls, (owner_mod, receivers) in _R1_OWNERS.items():
                if mod == owner_mod:
                    continue
                if recv in receivers and attr in resolved_owner_fields[cls]:
                    hits[cls].add((attr, node.lineno))
        if hits:
            mod_sites = sum(len(sites) for sites in hits.values())
            channel_count += len(hits)
            site_count += mod_sites
            by_module[mod] = mod_sites
    return channel_count, site_count, by_module


def test_r1_external_private_field_access_ratchet() -> None:
    owner_fields = _production_r1_owner_private_fields()
    channels = 0
    sites = 0
    by_module: dict[str, int] = {}
    for mod, path in _production_module_map().items():
        strict_sites = _module_facts(path).r1_strict_sites
        if not strict_sites:
            continue
        hits: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
        for lineno, recv, attr in strict_sites:
            for cls, (owner_mod, receivers) in _R1_OWNERS.items():
                if mod == owner_mod:
                    continue
                if recv in receivers and attr in owner_fields[cls]:
                    hits[cls].add((attr, lineno))
        if hits:
            mod_sites = sum(len(entries) for entries in hits.values())
            channels += len(hits)
            sites += mod_sites
            by_module[mod] = mod_sites
    _assert_shrink_only_counts(by_module, FROZEN_R1_PRIVATE_FIELD_SITES_BY_MODULE, label="R1 private-field access")
    assert channels == MAX_R1_PRIVATE_FIELD_CHANNELS, (
        f"R1 private-field channel count changed to {channels} (recorded {MAX_R1_PRIVATE_FIELD_CHANNELS})"
    )
    assert sites == MAX_R1_PRIVATE_FIELD_SITES, (
        f"R1 private-field site count changed to {sites} (recorded {MAX_R1_PRIVATE_FIELD_SITES})"
    )


def _count_dynamic_owner_private_attr_accesses(
    trees_by_module: Mapping[str, ast.AST],
    *,
    owner_fields: Mapping[str, set[str] | frozenset[str]] | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Count undeclared and dynamic-name private attributes on R1 owner receivers (C20, C22)."""
    resolved_owner_fields = owner_fields if owner_fields is not None else _collect_owner_private_fields(trees_by_module)
    distinct_names: set[str] = set()
    site_count = 0
    by_module: dict[str, int] = {}
    for mod, tree in trees_by_module.items():
        consts = _module_string_constants(tree)
        hits: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
        for node in ast.walk(tree):
            pairs: list[tuple[str, str]] = []
            if isinstance(node, ast.Attribute) and _is_private_attr_name(node.attr):
                recv = _dotted_name(node.value)
                if recv in _R1_ALL_RECEIVERS:
                    pairs.append((recv, node.attr))
            elif isinstance(node, ast.Call) and len(node.args) > 1:
                recv = _dotted_name(node.args[0])
                if recv in _R1_ALL_RECEIVERS:
                    is_attr_builtin = (
                        (isinstance(node.func, ast.Name) and node.func.id in {"getattr", "setattr", "hasattr", "delattr"})
                        or (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "object"
                            and node.func.attr in {"__setattr__", "__getattribute__"}
                        )
                    )
                    if is_attr_builtin:
                        arg1 = node.args[1]
                        if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                            if _is_private_attr_name(arg1.value):
                                pairs.append((recv, arg1.value))
                        elif isinstance(arg1, ast.Name) and arg1.id in consts:
                            resolved = consts[arg1.id]
                            if _is_private_attr_name(resolved):
                                pairs.append((recv, resolved))
                        else:
                            pairs.append((recv, "<dynamic-name>"))
                    else:
                        for extra in node.args[1:]:
                            if (
                                isinstance(extra, ast.Constant)
                                and isinstance(extra.value, str)
                                and _is_private_attr_name(extra.value)
                                and extra.value.isidentifier()
                            ):
                                pairs.append((recv, extra.value))
            for recv, attr in pairs:
                for cls, (owner_mod, receivers) in _R1_OWNERS.items():
                    if mod == owner_mod:
                        continue
                    if recv in receivers and attr not in resolved_owner_fields[cls]:
                        hits[cls].add((attr, node.lineno))
                        distinct_names.add(attr)
        if hits:
            mod_sites = sum(len(sites) for sites in hits.values())
            site_count += mod_sites
            by_module[mod] = mod_sites
    return len(distinct_names), site_count, by_module


def test_dynamic_owner_private_attr_ratchet() -> None:
    """Ensure undeclared and dynamic-name private attributes on R1 owner receivers never grow (C20, C22)."""
    owner_fields = _production_r1_owner_private_fields()
    distinct_names: set[str] = set()
    sites = 0
    by_module: dict[str, int] = {}
    for mod, path in _production_module_map().items():
        dyn_sites = _module_facts(path).r1_dynamic_sites
        if not dyn_sites:
            continue
        hits: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
        for lineno, recv, attr in dyn_sites:
            for cls, (owner_mod, receivers) in _R1_OWNERS.items():
                if mod == owner_mod:
                    continue
                if recv in receivers and attr not in owner_fields[cls]:
                    hits[cls].add((attr, lineno))
                    distinct_names.add(attr)
        if hits:
            mod_sites = sum(len(entries) for entries in hits.values())
            sites += mod_sites
            by_module[mod] = mod_sites
    names = len(distinct_names)
    _assert_shrink_only_counts(
        by_module,
        FROZEN_DYNAMIC_OWNER_PRIVATE_ATTR_SITES_BY_MODULE,
        label="Dynamic undeclared owner private-attribute access",
    )
    assert names == MAX_DYNAMIC_OWNER_PRIVATE_ATTR_NAMES, (
        f"Dynamic undeclared owner private-attribute name count changed to {names} "
        f"(recorded {MAX_DYNAMIC_OWNER_PRIVATE_ATTR_NAMES})"
    )
    assert sites == MAX_DYNAMIC_OWNER_PRIVATE_ATTR_SITES, (
        f"Dynamic undeclared owner private-attribute site count changed to {sites} "
        f"(recorded {MAX_DYNAMIC_OWNER_PRIVATE_ATTR_SITES})"
    )


# Ratchet 8: instance_upgrades import boundary (permanent modules have zero imports).
ALLOWED_INSTANCE_UPGRADES_IMPORTERS = frozenset(
    {
        "docker.launch_headless",
        "docker.run_bundle",
    }
)


def _find_instance_upgrades_importers(module_graph: dict[str, set[str]]) -> set[str]:
    return {
        src
        for src, targets in module_graph.items()
        if not src.startswith("instance_upgrades")
        and any(dst == "instance_upgrades" or dst.startswith("instance_upgrades.") for dst in targets)
    }


def test_instance_upgrades_import_boundary_ratchet() -> None:
    importers = _find_instance_upgrades_importers(_runtime_module_graph())
    _assert_shrink_only_set(importers, ALLOWED_INSTANCE_UPGRADES_IMPORTERS, label="instance_upgrades importer")


# Ratchet 9: Silent broad except ratchet (including empty containers []/{}/()/set()).
FROZEN_SILENT_BROAD_EXCEPTS_BY_FILE: dict[str, int] = {}


def _find_silent_broad_excepts(tree: ast.AST, relative: str) -> list[str]:
    return [
        f"{relative}:{node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and _is_silent_broad_except_handler(node)
    ]


def test_silent_broad_except_ratchet() -> None:
    by_file: dict[str, int] = {}
    for path in _production_python_files():
        count = _module_facts(path).silent_broad_except_count
        if count:
            by_file[path.relative_to(REPO_ROOT).as_posix()] = count
    _assert_shrink_only_counts(by_file, FROZEN_SILENT_BROAD_EXCEPTS_BY_FILE, label="silent broad except")


# Ratchet 10: OS process execution module boundary (exact 37 frozen modules, shrink-only).
FROZEN_OS_PROCESS_EXEC_MODULES = frozenset(
    {
        "access_control.cedar",
        "assistant_gateway.interactive_apps.photon",
        "assistant_gateway.onboarding_web.provider_process",
        "assistant_gateway.onboarding_web.server",
        "custom_agents.skill_repository",
        "custom_agents.tool_script_runtime",
        "custom_tools.code_sandbox",
        "custom_tools.code_sandbox_exec",
        "custom_tools.non_interactive_shell",
        "custom_tools.openshell_sandboxes",
        "custom_tools.shell_execution",
        "docker.distrust_compromised_roots",
        "docker.launch_headless",
        "docker.message_hosts",
        "docker.nats_service",
        "docker.run_bundle",
        "runtime_hosting.builds",
        "runtime_hosting.execution_adapters",
        "runtime_hosting.kubernetes",
        "runtime_hosting.ssh",
        "runtime_hosting.ssh_credentials",
        "runtime_hosting.ssh_operations",
        "secure_tool_broker.auth_flows",
        "secure_tool_broker.bitwarden_cli",
        "secure_tool_broker.cli_process",
        "secure_tool_broker.credential_catalog",
        "secure_tool_broker.credential_sources.bitwarden",
        "secure_tool_broker.credential_sources.keepass",
        "secure_tool_broker.credential_sources.onepassword",
        "secure_tool_broker.credential_sources.vault",
        "secure_tool_broker.credential_state_store",
        "secure_tool_broker.executors",
        "secure_tool_broker.google_workspace",
        "secure_tool_broker.installed_clis",
        "secure_tool_broker.mcp_hosting_runtime",
        "secure_tool_broker.sealbox_cli",
    }
)


def _uses_os_process_execution(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "subprocess" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.value.id == "os" and node.func.attr in {
                "system", "popen", "execv", "execve", "execvp", "execvpe", "spawnl", "spawnv"
            }:
                return True
            if node.func.value.id == "asyncio" and node.func.attr in {
                "create_subprocess_exec", "create_subprocess_shell"
            }:
                return True
    return False


_OS_EXEC_PREFILTER = re.compile(
    r"\b(?:subprocess|system|popen|execv|execve|execvp|execvpe|spawnl|spawnv"
    r"|create_subprocess_exec|create_subprocess_shell)\b"
)


def test_os_process_execution_module_ratchet() -> None:
    exec_mods = {
        mod
        for mod, path in _production_module_map().items()
        if _OS_EXEC_PREFILTER.search(path.read_text(encoding="utf-8"))
        and _uses_os_process_execution(_parsed_ast(path))
    }
    _assert_shrink_only_set(exec_mods, FROZEN_OS_PROCESS_EXEC_MODULES, label="OS process execution module")


def _find_package_edge_violations(
    graph: dict[str, set[str]],
    src_prefix: str,
    *,
    forbidden_prefix: str | None = None,
    allowed_prefix: str | None = None,
) -> list[tuple[str, str]]:
    """Find edges out of ``src_prefix`` matching ``forbidden_prefix`` or outside ``allowed_prefix``.

    Fails closed (raises AssertionError) if ``src_prefix`` or ``forbidden_prefix`` matches zero
    modules in ``graph``, preventing silent green tests after a rename.
    """
    src_mods = [
        mod
        for mod in sorted(graph)
        if mod == src_prefix or mod.startswith(src_prefix + ".")
    ]
    assert src_mods, f"No modules in graph match src_prefix={src_prefix!r}"
    if forbidden_prefix is not None:
        all_mods = set(graph) | {dst for targets in graph.values() for dst in targets}
        assert any(
            mod == forbidden_prefix or mod.startswith(forbidden_prefix + ".")
            for mod in all_mods
        ), f"No modules in graph match forbidden_prefix={forbidden_prefix!r}"
    violations: list[tuple[str, str]] = []
    for mod in src_mods:
        for dst in sorted(graph[mod]):
            if forbidden_prefix is not None and (
                dst == forbidden_prefix or dst.startswith(forbidden_prefix + ".")
            ):
                violations.append((mod, dst))
            elif allowed_prefix is not None and (
                dst != allowed_prefix and not dst.startswith(allowed_prefix + ".")
            ):
                violations.append((mod, dst))
    return violations


def _find_non_root_importers(
    graph: dict[str, set[str]],
    target_module: str,
    allowed_roots: frozenset[str],
) -> list[str]:
    """Find non-root production modules importing ``target_module`` (fails closed if missing)."""
    all_mods = set(graph) | {dst for targets in graph.values() for dst in targets}
    assert target_module in all_mods, f"Target module {target_module!r} not found in graph"
    return sorted(
        mod
        for mod, targets in graph.items()
        if mod != target_module and mod not in allowed_roots and target_module in targets
    )


# Canonical owner for every symbol extracted out of a higher layer into a lower-layer
# module. No other project module may be used as a re-export shim for these symbols.
_CANONICAL_MOVED_SYMBOL_OWNERS: dict[str, str] = {
    "ACCOUNTS_COMMAND": "ua_kernel.chat_commands",
    "ACCOUNTS_MODEL_SUBJECT": "ua_kernel.chat_commands",
    "ACCOUNTS_PRIVATE": "ua_kernel.chat_commands",
    "ACCOUNTS_SHARE": "ua_kernel.chat_commands",
    "accounts_command": "ua_kernel.chat_commands",
    "LINK_COMMAND": "custom_messages.contracts.chat_commands",
    "SETUP_COMMAND": "custom_messages.contracts.chat_commands",
    "MODEL_KEY_COMMAND": "custom_messages.contracts.chat_commands",
    "OWN_MODEL_COMMAND": "custom_messages.contracts.chat_commands",
    "UPGRADE_COMMAND": "custom_messages.contracts.chat_commands",
    "link_command": "custom_messages.contracts.chat_commands",
    "MCPConnectionLifecycle": "ua_kernel.mcp_contracts",
    "MCPConnectionTransport": "ua_kernel.mcp_contracts",
    "CodeSandboxUnavailable": "runtime_settings.code_sandbox_contract",
    "REASON_CODE_SANDBOX_UNAVAILABLE": "runtime_settings.code_sandbox_contract",
    "wait_readable": "ua_kernel.fd_wait",
    "BrokerMCPConfig": "mcp_control.broker_config",
    "display_host": "custom_messages.endpoints",
    "normalize_model_provider": "ua_kernel.model_request_options",
    "normalize_openai_codex_provider": "ua_kernel.model_request_options",
    "is_openai_codex_provider": "ua_kernel.model_request_options",
    "ModelKeyError": "ua_kernel.provider_errors",
    "classify_provider_error": "ua_kernel.provider_errors",
    "RunningRoom": "custom_transport.bundled_nats_monitor",
    "bundled_running_room": "custom_transport.bundled_nats_monitor",
    "TaskWork": "ua_kernel.ports.turn_context",
    "ActiveToolCall": "ua_kernel.ports.turn_context",
    "TOOL_STOP_STATE_KEY": "ua_kernel.ports.tool_stop",
    "TOOL_STOP_GRACE_SECONDS": "ua_kernel.ports.tool_stop",
    "BACKGROUND_TERM_GRACE_SECONDS": "ua_kernel.ports.tool_stop",
    "BACKGROUND_KILL_GRACE_SECONDS": "ua_kernel.ports.tool_stop",
    "EndedGroup": "ua_kernel.ports.tool_stop",
    "RunningToolCall": "ua_kernel.ports.tool_stop",
    "PathPolicyError": "ua_kernel.ports.folder_sandbox",
    "PlannedFolderChecks": "access_control.decisions",
    "OpenShellSandboxError": "runtime_settings.openshell_naming",
    "MCP_LOADS_ON_ITS_OWN": "ua_kernel.ports.tool_catalog",
    "AgentTypeCatalogSummary": "ua_kernel.ports.agent_catalog",
    "AgentCatalogLookup": "ua_kernel.ports.agent_catalog",
    "bundled_nats_store_dir": "ua_kernel.nats_service_config",
    "local_nats_enabled_from_env": "ua_kernel.nats_service_config",
    "resolve_nats_service_root": "ua_kernel.nats_service_config",
    "BUNDLED_NATS_STORE_DIR_ENV": "ua_kernel.nats_service_config",
    "LOCAL_NATS_ENABLED_ENV": "ua_kernel.nats_service_config",
    "atomic_write_bytes": "ua_kernel.atomic_io",
    "sha256_bytes": "ua_kernel.atomic_io",
    "TEAM_SERVICES_RUNTIME": "custom_transport.protocol1.host_runtime",
    "REMOVED_SIGNING_KEY_ENV_VARS": "ua_kernel.removed_env_vars",
    "REMOVED_NATS_AUTH_ENV_VARS": "ua_kernel.removed_env_vars",
    "SECRETS_SOURCE_ENV_FILE": "ua_kernel.secrets_source",
    "FACT_SUMMARY_MIN_CHARS_KEY": "ua_kernel.memory_defaults",
    "FACT_SUMMARY_MAX_CHARS_KEY": "ua_kernel.memory_defaults",
    "DEFAULT_FACT_SUMMARY_MIN_CHARS": "ua_kernel.memory_defaults",
    "DEFAULT_FACT_SUMMARY_MAX_CHARS": "ua_kernel.memory_defaults",
    "nats_endpoint_host": "ua_kernel.nats_endpoints",
    "is_local_nats_endpoint": "ua_kernel.nats_endpoints",
    "validate_nats_endpoints_tls_policy": "ua_kernel.nats_endpoints",
    "argv_from_params": "ua_kernel.cli_argv",
    "KnowledgeWriteLimits": "ua_kernel.knowledge.limits",
    "ARTIFACT_SWEEP_LOCK_FILENAME": "ua_kernel.artifact_locks",
    "ArtifactIntegrityError": "ua_kernel.artifact_locks",
    "artifact_store_lock": "ua_kernel.artifact_locks",
    "PERSON_ROLE_OWNER": "ua_kernel.person_roles",
    "PERSON_ROLE_ADMIN": "ua_kernel.person_roles",
    "PERSON_ROLE_MEMBER": "ua_kernel.person_roles",
    "PERSON_ROLES": "ua_kernel.person_roles",
    "ADMINISTRATOR_ROLES": "ua_kernel.person_roles",
    "ROLES_THAT_KEEP_A_HOLDER": "ua_kernel.person_roles",
    "normalized_roles": "ua_kernel.person_roles",
    "effective_roles": "ua_kernel.person_roles",
    "is_owner": "ua_kernel.person_roles",
    "is_administrator": "ua_kernel.person_roles",
    "parse_person_role": "ua_kernel.person_roles",
    "DEFAULT_CONTEXT_LIFETIME": "ua_kernel.identity_defaults",
    "ISSUER_GATEWAY": "ua_kernel.identity_defaults",
    "ISSUER_SCHEDULER": "ua_kernel.identity_defaults",
    "ScheduleMutationOperation": "storage.schedule_permits",
    "ScheduleMutationAuthorityMode": "storage.schedule_permits",
    "authority_mode_for_approval": "storage.schedule_permits",
    "SystemScheduleMutationDenied": "storage.schedule_permits",
    "is_system_managed_schedule": "storage.schedule_permits",
    "effective_system_schedule_kind": "storage.schedule_permits",
    "schedule_control_state_payload": "storage.schedule_permits",
    "schedule_control_state_digest": "storage.schedule_permits",
    "schedule_reviewed_state_digest": "storage.schedule_permits",
    "schedule_reviewed_change_digest": "storage.schedule_permits",
    "schedule_mutation_digest": "storage.schedule_permits",
    "ScheduleMutationPermit": "storage.schedule_permits",
    "build_schedule_mutation_permit": "storage.schedule_permits",
    "require_schedule_mutation_permit": "storage.schedule_permits",
    "encrypted_member": "ua_kernel.transfer.format",
    "default_adapter_registry": "external_adapters",
    "CHANGE_LEDGER_TABLE": "storage.change_ledger_schema",
    "CHANGE_REQUESTS_TABLE": "storage.change_ledger_schema",
    "CHANGE_REVIEWS_TABLE": "storage.change_ledger_schema",
    "CHANGE_CASES_TABLE": "storage.change_ledger_schema",
    "CHANGE_PERSON_COLUMN": "storage.change_ledger_schema",
    "ALL_FIELDS": "storage.change_ledger_schema",
    "CHANGED_FIELDS_COLUMN": "storage.change_ledger_schema",
    "OLDER_ENTRY_FIELDS": "storage.change_ledger_schema",
    "RECORD_LABEL_COLUMN": "storage.change_ledger_schema",
    "TOKEN_DIGEST_COLUMN": "storage.change_ledger_schema",
    "ROOT_TASK_ID_COLUMN": "storage.change_ledger_schema",
    "NOTICED_POSITION_COLUMN": "storage.change_ledger_schema",
    "RequestState": "storage.change_ledger_schema",
    "ledger_table_statements": "storage.change_ledger_schema",
    "ensure_ledger_tables": "storage.change_ledger_schema",
    "is_result_folder_name": "custom_messages.research_names",
    "result_folder_name": "custom_messages.research_names",
    "task_folder_name": "custom_messages.research_names",
    "safe_slug": "custom_messages.research_names",
    "ACCESS_TOOL_NAMES": "ua_kernel.access_tool_names",
    "security_layer_mode": "runtime_settings.security",
    "website_base_url": "runtime_settings.network",
    "coerce_attachment_items": "custom_messages.contracts.attachment_paths",
    "extract_attachment_paths": "custom_messages.contracts.attachment_paths",
    "run_agent_coroutine": "custom_agents.agent_coroutine_runtime",
    "QUESTION_ANSWER_MESSAGE_TYPE": "custom_agents.answer_files_helpers",
    "TASK_FILES_EVENT": "custom_agents.answer_files_helpers",
    "TASK_FILES_KEY": "custom_agents.answer_files_helpers",
    "answer_files": "custom_agents.answer_files_helpers",
    "recorded_files": "custom_agents.answer_files_helpers",
    "result_with_answer_files": "custom_agents.answer_files_helpers",
    "written_by_this_task": "custom_agents.answer_files_helpers",
    "MODEL_CAPABILITY_FIELDS": "ua_kernel.model_request_options",
    "MODEL_TOOL_LIMIT_FIELD": "ua_kernel.model_request_options",
    "MODEL_TUNING_FIELDS": "ua_kernel.model_request_options",
    "DEFAULT_MAX_TOOLS_PER_REQUEST": "ua_kernel.model_request_options",
    "is_xai_oauth_provider": "ua_kernel.model_request_options",
    "normalize_xai_oauth_provider": "ua_kernel.model_request_options",
    "resolve_xai_oauth_model_id": "ua_kernel.model_request_options",
    "normalize_ssh_hostname": "ua_kernel.ssh_network",
    "normalize_mcp_private_hosts": "ua_kernel.mcp_contracts",
    "validate_github_repository_url": "ua_kernel.skill_urls",
    "normalize_external_skill_repository_urls": "ua_kernel.skill_urls",
    "normalize_memory_config": "runtime_settings.memory_config",
    "build_runtime_config_from_instance_config": "config_loader",
    "load_runtime_config_file": "config_loader",
    "lead_memory_config": "config_loader",
    "TEAM_VIEW_RECORD": "custom_messages.team_view_keys",
    "TOPOLOGIES_KEY_ID": "custom_messages.team_view_keys",
    "UNREACHABLE_ROSTER_AVAILABILITIES": "custom_messages.team_view_keys",
    "team_view_roster_key": "custom_messages.team_view_keys",
    "team_view_task_key": "custom_messages.team_view_keys",
    "team_view_request_key": "custom_messages.team_view_keys",
    "team_view_objective_key": "custom_messages.team_view_keys",
    "team_view_topologies_key": "custom_messages.team_view_keys",
    "DECISION_FORWARD_RESULT": "custom_messages.decisions_ahead",
    "DECISION_FORWARD_PROGRESS": "custom_messages.decisions_ahead",
    "DECISION_FORWARD_STEERING": "custom_messages.decisions_ahead",
    "VALID_DECISION_AHEAD_KINDS": "custom_messages.decisions_ahead",
    "MAX_DECISIONS_AHEAD": "custom_messages.decisions_ahead",
    "DecisionAheadValidationError": "custom_messages.decisions_ahead",
    "DecisionAheadEntry": "custom_messages.decisions_ahead",
    "validate_decisions_ahead": "custom_messages.decisions_ahead",
    "normalize_model_decisions_ahead": "custom_messages.decisions_ahead",
    "DEFAULT_COORDINATION_TITLE": "storage.coordination_check_queries",
    "DEFAULT_COORDINATION_REASON": "storage.coordination_check_queries",
    "coordination_seen_claim_wire": "storage.coordination_check_queries",
    "coordination_seen_note_wire": "storage.coordination_check_queries",
    "request_titles_tx": "storage.coordination_check_queries",
    "collect_check_resources_tx": "storage.coordination_check_queries",
    "TeamServicesUnavailable": "ua_kernel.team_services_errors",
    "AGENT_ID_RE": "custom_messages.wire_text",
    "DEFAULT_MESSAGE_MAX_CHARS": "custom_messages.wire_text",
    "short_text": "custom_messages.wire_text",
    "utc": "custom_messages.wire_text",
    "ExternalSkillsSyncError": "ua_kernel.ports.skills",
    "ExternalSkillRepositoryResult": "ua_kernel.ports.skills",
    "ExternalSkillsSyncResult": "ua_kernel.ports.skills",
    "TurnActionRefused": "ua_kernel.turn_errors",
    "TurnEnded": "ua_kernel.turn_errors",
    "CredentialOwnerScope": "ua_kernel.credential_scopes",
    "PROCESS_RUN_ID_ENV": "ua_kernel.execution_constants",
    "MAX_PTY_WRITE_BYTES": "ua_kernel.ssh_network",
    "SSH_DISABLED_MESSAGE": "ua_kernel.ssh_network",
    "SSHDisabledError": "ua_kernel.ssh_network",
    "SSH_SINGLE_REQUEST_ENDED_MESSAGE": "ua_kernel.ssh_network",
    "AUTHORIZATION_ONLY_WORKFLOW_TOOL_NAMES": "ua_kernel.access_tool_names",
    "WORKFLOW_BATCH_TOOL_NAME": "ua_kernel.access_tool_names",
    "RELEASE_DEFINITION_ROOT": "ua_kernel.agent_constants",
    "MESSAGE_FILL_NAME": "ua_kernel.agent_constants",
    "CompactionResult": "ua_kernel.ports.conversation",
    "CONVERSATION_ATTACHMENTS_SECTION": "ua_kernel.ports.conversation",
    "CONTEXT_DEBUG_DUMP_INVOCATION_KEY": "ua_kernel.ports.observation",
    "AGENT_TYPE_RE": "custom_messages.wire_helpers",
    "DEFAULT_EMPTY_MESSAGE_FALLBACK": "custom_messages.wire_helpers",
    "RECORD_ID_RE": "custom_messages.wire_helpers",
    "message_reply": "custom_messages.wire_helpers",
    "record_busy_reply": "custom_messages.wire_helpers",
    "valid_agent_id": "custom_messages.wire_helpers",
    "valid_agent_type": "custom_messages.wire_helpers",
    "valid_record_id": "custom_messages.wire_helpers",
    "OperationFamily": "storage.protocol1_durable_types",
    "DeliveryRefusalReason": "storage.protocol1_durable_types",
    "DeliveryRefused": "storage.protocol1_durable_types",
    "DeferDelivery": "storage.protocol1_durable_types",
    "DurableDelivery": "storage.protocol1_durable_types",
    "DurableHandler": "storage.protocol1_durable_types",
    "IdempotentOutboxEntry": "storage.protocol1_durable_types",
    "AnswerUnknown": "storage.command_outcomes",
    "CommandOnce": "storage.command_outcomes",
    "TeamLedgerFactPublisher": "storage.ledger_facts",
    "LEDGER_FACT_KIND": "storage.ledger_facts",
    "normalize_fact_id": "storage.ledger_facts",
    "build_ledger_fact_body": "storage.ledger_facts",
    "RootActivity": "storage.task_activity_types",
    "RootTree": "storage.task_activity_types",
    "VALID_PROGRESS_STATES": "storage.task_activity_types",
    "custody_progress_state": "storage.task_activity_types",
    "SHARED_WORK_WAIT_KIND": "ua_kernel.shared_work_text",
    "SHARED_WORK_WAIT_RESPONSE_KIND": "ua_kernel.shared_work_text",
    "quote_external_text": "ua_kernel.shared_work_text",
    "TIMED_WAIT_KIND": "runtime_settings.timed_wait_rules",
    "wait_status_summary": "runtime_settings.timed_wait_rules",
    "ACCESS_REQUEST_BLOCKER": "runtime_settings.task_blocker_rules",
    "CHANGE_REVIEW_BLOCKER": "runtime_settings.task_blocker_rules",
    "SETUP_RUN_BLOCKER": "runtime_settings.task_blocker_rules",
    "TIMED_WAIT_BLOCKER": "runtime_settings.task_blocker_rules",
    "SHARED_WORK_WAIT_BLOCKER": "runtime_settings.task_blocker_rules",
    "ANSWER_HELD_AT_KEY": "runtime_settings.task_blocker_rules",
    "ANSWER_HELD_BY_KEY": "runtime_settings.task_blocker_rules",
    "PAUSE_BLOCKER_FALLBACK": "runtime_settings.task_blocker_rules",
    "ACCESS_REQUESTS_BLOCKER": "runtime_settings.task_blocker_rules",
    "REQUIRED_INPUT_BLOCKER": "runtime_settings.task_blocker_rules",
    "WAITING_BLOCKER": "runtime_settings.task_blocker_rules",
    "blocker_request_ids": "runtime_settings.task_blocker_rules",
    "is_timed_wait_blocker": "runtime_settings.task_blocker_rules",
    "answer_held": "runtime_settings.task_blocker_rules",
    "owner_canonical_user_id_for_schedule": "access_control.schedule_ownership",
    "schedule_owned_by": "access_control.schedule_ownership",
    "is_heartbeat_launcher": "access_control.schedule_ownership",
    "CALL_TOOL_NAME": "ua_kernel.tool_presentation_names",
    "DESCRIBE_TOOLS_NAME": "ua_kernel.tool_presentation_names",
    "NOTIFY_USER_NAME": "ua_kernel.tool_presentation_names",
    "INDEX_MECHANISM_TOOLS": "ua_kernel.tool_presentation_names",
    "SKILL_TOOLS_METADATA_KEY": "ua_kernel.skill_metadata",
    "declared_skill_tool_ids": "ua_kernel.skill_metadata",
    "LoadFailure": "ua_kernel.mcp_contracts",
    "EXECUTION_TOOL_ID": "ua_kernel.execution_constants",
    "DEFAULT_TOOLS_WITH_AUTHORIZATION": "ua_kernel.agent_constants",
    "DEFAULT_TOOLS_WITHOUT_AUTHORIZATION": "ua_kernel.agent_constants",
    "DEFAULT_SAFE_MAX_SCORE": "access_catalog.skill_manifest",
    "MAX_REPOSITORY_BYTES": "access_catalog.skill_manifest",
    "SCANNER_TIMEOUT_SECONDS": "access_catalog.skill_manifest",
    "SkillRepositoryError": "access_catalog.skill_manifest",
    "SkillSelectionRequired": "access_catalog.skill_manifest",
    "SkillScanRejected": "access_catalog.skill_manifest",
    "SkillCandidate": "access_catalog.skill_manifest",
    "SkillTreeEntry": "access_catalog.skill_manifest",
    "SkillTreeManifest": "access_catalog.skill_manifest",
    "SkillScanResult": "access_catalog.skill_manifest",
    "StreamingToolUseUnwrapper": "access_catalog.tool_use_unwrap",
    "unwrap_tool_use": "access_catalog.tool_use_unwrap",
    "ToolCallLimitExceeded": "access_catalog.tool_call_limits",
    "ToolCallLimitCallbackHandler": "access_catalog.tool_call_limits",
    "compact_debug_preview": "access_catalog.tool_call_limits",
    "lane_for_task": "runtime_hosting.execution_lanes",
    "is_parallel_lane": "runtime_hosting.execution_lanes",
    "root_of_lane": "runtime_hosting.execution_lanes",
    "builtin_tool_catalog": "access_catalog.default_tools",
    "default_tool_ids": "access_catalog.default_tools",
    "default_tool_labels": "access_catalog.default_tools",
    "UnavailableUpload": "ua_kernel.ports.conversation",
    "SSHNetworkPolicy": "access_control.ssh_network",
    "LocalAddressChecker": "access_control.ssh_network",
    "SSHHostResolver": "access_control.ssh_network",
    "validate_ssh_host": "access_control.ssh_network",
    "ExecutionAccessGuard": "access_control.execution_authorization",
    "ExecutionAuthorizationDenied": "access_control.execution_authorization",
    "SSHCallerContext": "access_control.execution_authorization",
    "SSHCapability": "access_control.execution_authorization",
    "FORBIDDEN_EXTRA_SECRET_FIELDS": "ua_kernel.ssh_network",
    "SUDO_RECIPE_REQUIRED_FIELD": "access_control.call_arg_rules.ssh_sudo",
    "ValidatedSudoCallArgs": "access_control.call_arg_rules.ssh_sudo",
    "validate_tailscale_up_params": "access_control.call_arg_rules.ssh_sudo",
    "validate_sudo_secret_recipe_params": "access_control.call_arg_rules.ssh_sudo",
    "validate_sudo_call_args": "access_control.call_arg_rules.ssh_sudo",
    "HostedMCPBehavior": "custom_messages.contracts.mcp_hosting_v1",
    "HostedMCPLifecycle": "custom_messages.contracts.mcp_hosting_v1",
    "HostedMCPToolDefinitionV1": "custom_messages.contracts.mcp_hosting_v1",
    "MCPHostedServerDefinitionV1": "custom_messages.contracts.mcp_hosting_v1",
    "HostedMCPStartFailureV1": "custom_messages.contracts.mcp_hosting_v1",
    "HostedMCPStartError": "custom_messages.contracts.mcp_hosting_v1",
    "hosted_source_locator": "custom_messages.contracts.mcp_hosting_v1",
    "hosted_server_id_of": "custom_messages.contracts.mcp_hosting_v1",
    "start_failure_sentence": "custom_messages.contracts.mcp_hosting_v1",
    "shared_agent_base_prompt": "ua_kernel.agent_instructions",
    "team_backstory_hubnspoke": "ua_kernel.agent_instructions",
    "strip_access_prompt": "ua_kernel.agent_instructions",
    "GENERATED_AGENT_RECORD_SCHEMA_VERSION": "custom_agents.team_composition",
    "MAX_GENERATED_DEFAULT_TOOLS": "custom_agents.team_composition",
    "GENERATED_AGENT_TEMPLATE_NAME": "custom_agents.team_composition",
    "GeneratedAgentProvisioningRecordV1": "custom_agents.team_composition",
    "validate_stored_agent_type_name": "custom_agents.team_composition",
    "BrokerNotConfigured": "custom_messages.contracts.model_key_errors",
    "BrokerUnreachable": "custom_messages.contracts.model_key_errors",
    "ModelKeyRejectedError": "custom_messages.contracts.model_key_errors",
    "rejection_message": "custom_messages.contracts.model_key_errors",
    "TurnActionRecoveryScheduled": "ua_kernel.turn_errors",
    "AGENT_ROLE_SYSTEM": "ua_kernel.agent_constants",
    "AGENT_ROLE_TEAM_LEAD": "ua_kernel.agent_constants",
    "AGENT_ROLE_WORKER": "ua_kernel.agent_constants",
    "INTERNET_SET": "ua_kernel.agent_constants",
    "STANDARD_TOOL_SETS_BY_ROLE": "ua_kernel.agent_constants",
    "HOLD_ENDED_WITHOUT_WORD_NOTE": "ua_kernel.agent_constants",
    "ARCHIVE_CLEANUP_NONE": "storage.team_custody_rules",
    "ARCHIVE_CLEANUP_TASK_ENDED": "storage.team_custody_rules",
    "ARCHIVE_CLEANUP_TASK_MOVED": "storage.team_custody_rules",
    "archived_task_request_cleanup_mode": "storage.team_custody_rules",
    "tool_call_action_key": "ua_kernel.tool_action_keys",
    "MCP_SERVERS_TOOL_SET": "ua_kernel.agent_constants",
    "LONG_TEXT_MAX": "ua_kernel.agent_constants",
    "AgentUnreachable": "ua_kernel.agent_request_errors",
    "AskBlocked": "ua_kernel.agent_request_errors",
    "SessionlessAgent": "ua_kernel.agent_request_errors",
    "TelemetryContext": "ua_kernel.telemetry_context",
    "SUBTASK_COORDINATION_SUMMARY_EVENT": "ua_kernel.shared_work_text",
    "extract_coordination_events_from_task": "ua_kernel.shared_work_text",
    "render_coordination_events_line": "ua_kernel.shared_work_text",
    "is_top_level_scheduled_or_system_work": "ua_kernel.shared_work_text",
    "ParsedLabelRef": "storage.work_ledger_types",
    "parse_label_ref": "storage.work_ledger_types",
    "LedgerVisibilityScope": "storage.work_ledger_types",
    "LabelResolutionError": "storage.work_ledger_types",
    "ResolvedLabelRef": "storage.work_ledger_types",
    "INTERRUPT_RESPONSE_RECOVERY_EVENT": "runtime_settings.requester_waits",
    "waits_on_requester": "runtime_settings.requester_waits",
    "saved_task_waits_on_requester": "runtime_settings.requester_waits",
    "DEFAULT_THREAD_TOPOLOGY": "storage.thread_records",
    "TaskThreadRecordRow": "storage.thread_record_sql",
    "TaskThreadDelegationRow": "storage.thread_record_sql",
    "TaskThreadQuestionRow": "storage.thread_record_sql",
    "build_outgoing_meta": "runtime_settings.message_routing",
    "resolve_outgoing_routing": "runtime_settings.message_routing",
    "resolve_requester_routing_key": "runtime_settings.message_routing",
    "AgentStopping": "ua_kernel.task_errors",
    "RuntimeBatchInterrupted": "ua_kernel.task_errors",
    "TaskRemovalNotAllowed": "ua_kernel.task_errors",
    "ScheduleWriteConflict": "ua_kernel.task_errors",
    "ScheduleNotFound": "ua_kernel.task_errors",
    "NoScheduleChange": "ua_kernel.task_errors",
    "ObjectiveWorkCompletionError": "custom_messages.contracts.objective_errors",
    "FinishedTaskSummary": "custom_messages.contracts.task_control_v1",
    "TaskControlCommand": "custom_messages.contracts.task_control_v1",
    "LeftOutDelegation": "storage.task_records",
    "WaitLogSpec": "storage.task_records",
    "TerminalizationOutcome": "storage.task_records",
    "ReworkMarker": "storage.task_records",
    "HopelessTimedWaitFailure": "storage.task_records",
    "TimedWaitDecision": "storage.task_records",
    "CUSTODY_WINDOW_EXPIRED_HOLD_NOTE": "storage.team_custody_rules",
    "valid_custody_token": "storage.team_custody_rules",
    "derive_protocol1_custody_confirmation_from_row": "storage.team_custody_rules",
    "task_response_root_task_id": "custom_messages.wire_helpers",
    "task_query_response_root_task_id": "custom_messages.wire_helpers",
    "PreparedScheduleChange": "storage.schedule_change_types",
    "ScheduleChangeRequestV1": "storage.schedule_change_types",
    "WorkerConfigurationRequestV1": "storage.schedule_change_types",
    "turn_action_install_request_id": "storage.schedule_change_types",
    "ChatRoute": "storage.stuck_work_types",
    "Recovery": "storage.stuck_work_types",
    "StuckFinding": "storage.stuck_work_types",
    "StuckMessage": "storage.stuck_work_types",
    "StaleFinding": "storage.stuck_work_types",
    "expected_scheduled_run_task_id": "storage.schedule_ids",
    "local_system_timer_spec": "storage.schedule_ids",
    "is_memory_review_timer": "storage.schedule_ids",
    "supports_local_worker": "storage.schedule_ids",
    "definition_is_current": "runtime_settings.schedule_definition_rules",
    "definition_source_of": "runtime_settings.schedule_definition_rules",
    "launch_definition_digest": "runtime_settings.schedule_definition_rules",
    "BUILD_LOCK_FILENAME": "ua_kernel.instance_layout",
    "AGENT_RUNTIME_SET": "ua_kernel.agent_constants",
    "TEAM_LEAD_RUNTIME_SET": "ua_kernel.agent_constants",
    "SYSTEM_DUTIES_SET": "ua_kernel.agent_constants",
    "STANDARD_SET": "ua_kernel.agent_constants",
    "SANDBOXED_CODE_SET": "ua_kernel.agent_constants",
    "MCP_SERVERS_SET": "ua_kernel.agent_constants",
    "KNOWLEDGE_REVIEW_SET": "ua_kernel.agent_constants",
    "KNOWLEDGE_PUBLISHING_SET": "ua_kernel.agent_constants",
    "resolve_cutoff_waiting_settings": "runtime_settings.cutoff_waiting_rules",
    "resolve_checkpoint_interval_seconds": "runtime_settings.cutoff_waiting_rules",
    "resolve_cutoff_deadline_action": "runtime_settings.cutoff_waiting_rules",
    "KnowledgeLesson": "access_control.call_arg_rules.knowledge_aar",
    "lesson_problem": "access_control.call_arg_rules.knowledge_aar",
    "CHANGE_REVIEW_DECISION_RESPONSE_KIND": "runtime_settings.task_blocker_rules",
    "MAX_EXTERNAL_SKILL_REPOSITORIES": "ua_kernel.skill_urls",
    "STEERING_HOLD_APPLIED_EVENT": "runtime_settings.requester_waits",
    "STEERING_RELEASE_APPLIED_EVENT": "runtime_settings.requester_waits",
    "CUSTODY_MOVED_REASSIGNED": "storage.task_manager_ports",
    "CONFIGURE_WORKER_ACTION": "storage.schedule_change_types",
    "RECORD_DIGEST_KEY": "storage.schedule_change_types",
    "REPORT_KEY": "storage.schedule_change_types",
    "RESULT_FLAGS": "storage.schedule_change_types",
    "SCHEDULE_NOT_FOUND": "storage.schedule_change_types",
    "ScheduleAction": "storage.schedule_change_types",
    "ScheduleRequest": "storage.schedule_change_types",
    "ScheduleUpdateV1": "storage.schedule_change_types",
    "request_binding": "storage.schedule_change_types",
    "SHARED_WORK_WAIT_ENDED_EVENT": "ua_kernel.shared_work_text",
    "SHARED_WORK_WAIT_STARTED_EVENT": "ua_kernel.shared_work_text",
    "StaleAction": "storage.stuck_work_types",
    "RUNNING_STATES": "runtime_settings.requester_waits",
    "last_started_at": "runtime_settings.requester_waits",
    "TaskWaitLimitReached": "ua_kernel.task_wait_limit",
    "STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT": "runtime_settings.requester_waits",
    "SYNTHETIC_REFUSAL_CLEAR_REASON": "runtime_settings.requester_waits",
    "MCP_CONNECTION_RECORD_SCHEMA_VERSION": "ua_kernel.mcp_contracts",
    "OPERATOR_CONFIGURATION_APPROVER": "ua_kernel.mcp_contracts",
    "SECONDS_PER_DAY": "old_file_cleanup",
    "LINK_STATUS_CLOSED": "storage.thread_record_sql",
    "LINK_STATUS_OPEN": "storage.thread_record_sql",
    "THREAD_STATUS_CLOSED": "storage.thread_record_sql",
    "THREAD_STATUS_OPEN": "storage.thread_record_sql",
    "ThreadAuthorityUpdate": "storage.thread_record_sql",
    "ThreadDelegationHolderUpdate": "storage.thread_record_sql",
    "ThreadRecordChanges": "storage.thread_record_sql",
    "ThreadRoutingContext": "storage.thread_record_sql",
}


def _module_name_from_relative(relative: str) -> str:
    dotted = relative[:-3].replace("/", ".")
    return dotted[:-9] if dotted.endswith(".__init__") else dotted


def _find_moved_symbol_reimport_violations(
    trees_by_rel: dict[str, ast.AST],
    canonical_owners: dict[str, str],
    *,
    check_all_reexports: bool = True,
) -> list[str]:
    """Fail if any file imports a moved symbol from a non-owner module or re-exports it in ``__all__`` (no shims, C66)."""
    offenders: list[str] = []
    for relative, tree in sorted(trees_by_rel.items()):
        mod_name = _module_name_from_relative(relative)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module or node.level:
                continue
            for alias in node.names:
                owner = canonical_owners.get(alias.name)
                if owner is not None and node.module != owner:
                    offenders.append(
                        f"{relative}:{node.lineno} imports {alias.name} from {node.module} (owner: {owner})"
                    )
        if check_all_reexports and isinstance(tree, ast.Module):
            for stmt in tree.body:
                val: ast.expr | None = None
                if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
                ):
                    val = stmt.value
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "__all__"
                ):
                    val = stmt.value
                if isinstance(val, (ast.List, ast.Tuple)):
                    for elt in val.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            owner = canonical_owners.get(elt.value)
                            if owner is not None and mod_name != owner:
                                offenders.append(
                                    f"{relative}:{stmt.lineno} re-exports {elt.value} in __all__ (owner: {owner})"
                                )
    return offenders


def test_moved_symbols_are_imported_only_from_canonical_owners() -> None:
    offenders: list[str] = []
    for path in _security_scoped_python_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        mod_name = _module_name_from_relative(relative)
        facts = _module_facts(path)
        for lineno, module, sym_name, _asname in facts.import_from_entries:
            owner = _CANONICAL_MOVED_SYMBOL_OWNERS.get(sym_name)
            if owner is not None and module != owner:
                offenders.append(
                    f"{relative}:{lineno} imports {sym_name} from {module} (owner: {owner})"
                )
        for lineno, exported in facts.top_level_all_exports:
            owner = _CANONICAL_MOVED_SYMBOL_OWNERS.get(exported)
            if owner is not None and mod_name != owner:
                offenders.append(
                    f"{relative}:{lineno} re-exports {exported} in __all__ (owner: {owner})"
                )

    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "from" not in text:
            continue
        has_candidate = any(
            (owner := _CANONICAL_MOVED_SYMBOL_OWNERS.get(sym)) is not None and mod != owner
            for mod, sym in _iter_from_import_prefilter_pairs(text)
        )
        if not has_candidate:
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=str(path))
        offenders.extend(
            _find_moved_symbol_reimport_violations(
                {relative: tree}, _CANONICAL_MOVED_SYMBOL_OWNERS, check_all_reexports=False
            )
        )
    assert offenders == [], f"Moved symbol(s) imported or re-exported via non-owner shim: {offenders}"

    # C62: Verify critical moved classes/functions keep their docstrings intact.
    min_docstring_chars: dict[tuple[str, str], int] = {
        ("custom_messages.contracts.mcp_hosting_v1", "HostedMCPStartError"): 400,
        ("custom_messages.contracts.mcp_hosting_v1", "HostedMCPStartFailureV1"): 200,
        ("custom_messages.contracts.mcp_hosting_v1", "start_failure_sentence"): 150,
        ("ua_kernel.agent_request_errors", "SessionlessAgent"): 200,
        ("ua_kernel.agent_request_errors", "AskBlocked"): 50,
        ("storage.team_custody_rules", "archived_task_request_cleanup_mode"): 400,
        ("storage.schedule_ids", "expected_scheduled_run_task_id"): 250,
        ("runtime_settings.cutoff_waiting_rules", "resolve_cutoff_waiting_settings"): 150,
        ("storage.schedule_ids", "local_system_timer_spec"): 200,
        ("storage.task_records", "LeftOutDelegation"): 150,
        ("ua_kernel.task_errors", "ScheduleWriteConflict"): 50,
        ("custom_messages.contracts.objective_errors", "ObjectiveWorkCompletionError"): 50,
    }
    for (mod_name, sym_name), min_len in sorted(min_docstring_chars.items()):
        mod_path = REPO_ROOT / (mod_name.replace(".", "/") + ".py")
        tree = _parsed_ast(mod_path)
        found = None
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == sym_name:
                found = ast.get_docstring(node) or ""
                break
        assert found is not None and len(found) >= min_len, (
            f"Moved symbol {mod_name}.{sym_name} lost its docstring rationale "
            f"(got {len(found or '')} chars, expected >= {min_len})"
        )


# Pre-existing first-party imported names re-exported in non-__init__ production modules'
# __all__ lists (frozen shrink-only for F5 so no relocated symbol leaves a dead __all__
# re-export behind, even if omitted from _CANONICAL_MOVED_SYMBOL_OWNERS).
_PREEXISTING_IMPORTED_ALL_REEXPORTS: dict[str, frozenset[str]] = {
    "access_catalog/catalog.py": frozenset(["CRAWL4AI_URL_SETTING"]),
    "access_catalog/cli_tables.py": frozenset(["CommandLineRejected", "parse_command_line", "split_flag"]),
    "access_control/authority_verifier.py": frozenset(
        [
            "GATEWAY_ISSUER_ROLE",
            "ROOT_TASK_BINDING",
            "SCHEDULER_ISSUER_ROLE",
            "SCHEDULE_OWNER_PERMIT_PREFIX",
            "SCHEDULE_PERMIT_PREFIX",
            "SCHEDULE_RUN_CONTEXT_PREFIX",
            "is_schedule_permit_binding",
            "schedule_permit_binding_id",
        ]
    ),
    "access_control/identity.py": frozenset(["IdentityRejected"]),
    "access_control/people.py": frozenset(["PersonStanding"]),
    "access_control/proposals.py": frozenset(
        [
            "ProposalFolderTargetRefused",
            "ProposalRefused",
            "check_tool_removal_conflicts",
            "load_removable_tool_file",
            "with_tool_removal_baselines",
        ]
    ),
    "assistant_gateway/access_inbox.py": frozenset(["ACCESS_REVIEW_MESSAGE_TYPE"]),
    "assistant_gateway/application/credential_workflow.py": frozenset(
        [
            "GatewayCredentialWorkflowSettings",
            "REQUEST_STATUS_WAITING_FOR_CREDENTIAL",
            "REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT",
        ]
    ),
    "assistant_gateway/application/file_retention_page.py": frozenset(
        ["MAX_RETENTION_DAYS", "MAX_STORAGE_WARNING_STEP_GB"]
    ),
    "assistant_gateway/application/secure_results.py": frozenset(["REQUEST_STATUS_WAITING_FOR_CREDENTIAL"]),
    "assistant_gateway/gateway.py": frozenset(
        [
            "GatewayResponse",
            "REQUEST_STATUS_WAITING_FOR_CREDENTIAL",
            "REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT",
        ]
    ),
    "assistant_gateway/interactive_apps/plugin_api.py": frozenset(
        [
            "ActivityContext",
            "BaseInteractiveApp",
            "INTERACTIVE_APP_PLUGIN_API_VERSION",
            "InteractiveAppApplication",
            "InteractiveAppBridge",
            "InteractiveAppBuildContext",
            "InteractiveAppCapability",
            "InteractiveAppDependencyReport",
            "InteractiveAppDescriptor",
            "InteractiveAppOnboardingMetadata",
        ]
    ),
    "assistant_gateway/protocol1_work.py": frozenset(
        [
            "AdminNotifyNoTarget",
            "GatewayAccessResolvedDispatch",
            "GatewayCredentialFormResultDispatch",
            "GatewayDeliveryReceiptDispatch",
            "GatewayDirectPublishResult",
            "GatewayTaskAnswerDispatch",
            "GatewayTaskRequestDispatch",
            "GatewayToolSetupResultDispatch",
            "TargetWorkerEndedError",
            "deterministic_access_decision_id",
        ]
    ),
    "assistant_gateway/storage_capacity.py": frozenset(["GROWTH_FINDING_PREFIX"]),
    "custom_agents/conversation_attachments.py": frozenset(["INVENTORY_LIMIT"]),
    "custom_agents/history_cleanup.py": frozenset(["MEMORIES_KEPT"]),
    "custom_agents/installed_permissions.py": frozenset(
        [
            "INSTALLED_PERMISSION_SCHEMA_VERSION",
            "InstalledPermissionDefinitionV1",
            "PermissionCapabilityProposalStatus",
            "PermissionCapabilityProposalV1",
        ]
    ),
    "custom_agents/person_schedule_controls.py": frozenset(["PRIVATE_READ"]),
    "custom_agents/pinned_memory_transfer.py": frozenset(["IMPORTED_FROM_KEY"]),
    "custom_agents/protocol1_control_work.py": frozenset(["VALID_GUIDANCE_SOURCES"]),
    "custom_agents/protocol1_routing.py": frozenset(["KINDS", "REQUESTER_KINDS", "TOPOLOGIES"]),
    "custom_agents/schedule_readiness.py": frozenset(["NOT_IN_TOOL_CATALOG"]),
    "custom_agents/skill_catalog_runtime.py": frozenset(["ManagedSkillCatalogChangedV1"]),
    "custom_agents/task_terminalization_runtime.py": frozenset(["saved_as_terminal"]),
    "custom_agents/tool_index.py": frozenset(["COMPACT_SIGNATURE_MAX_ENUM", "signature"]),
    "custom_agents/tool_setup_run_runtime.py": frozenset(["run_repository"]),
    "custom_agents/work_ledger.py": frozenset(
        [
            "LABEL_KIND_ATTACHMENT",
            "LABEL_KIND_BY_PREFIX",
            "LABEL_KIND_QUESTION",
            "LABEL_KIND_REPORT",
            "LABEL_KIND_SUBTASK",
            "LABEL_PREFIX_BY_KIND",
            "WorkLedgerApplyResult",
            "WorkLedgerChanges",
            "WorkLedgerDigestCursorUpdate",
            "WorkLedgerEventAppend",
            "WorkLedgerEventRow",
            "WorkLedgerLabelAllocation",
            "WorkLedgerLabelStateUpdate",
            "WorkLedgerSnapshotRestore",
            "WorkLedgerTaskClosure",
            "WorkLedgerTaskRow",
            "WorkLedgerTaskUpsert",
            "WorkLedgerWaitClose",
            "WorkLedgerWaitRow",
            "WorkLedgerWaitUpsert",
            "format_short_label",
            "format_task_label",
        ]
    ),
    "custom_agents/worker_pool_controller.py": frozenset(
        [
            "INCIDENT_CAPACITY",
            "INCIDENT_PROVIDER_LIMITED",
            "INCIDENT_START_FAILED",
            "TEAM_SCOPE",
            "protocol1_pool_queue_state",
        ]
    ),
    "custom_agents/worker_pool_limits.py": frozenset(["TEAM_SCOPE"]),
    "custom_messages/contracts/worker_handback_v1.py": frozenset(["DispatchedActionNoteV1"]),
    "custom_messages/wire/frame.py": frozenset(
        ["FrameRefused", "b64url", "b64url_decode", "body_digest", "format_timestamp"]
    ),
    "custom_tools/broker_web_requests.py": frozenset(
        [
            "REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED",
            "REASON_ACCOUNT_LINK_MISSING",
            "REASON_ACCOUNT_LINK_OUTDATED",
            "REASON_GATE_LINK_MISSING",
        ]
    ),
    "custom_tools/code_sandbox.py": frozenset(
        [
            "CODE_SANDBOX_MODES",
            "CODE_SANDBOX_OFF",
            "CODE_SANDBOX_REQUIRED",
            "ENV_CODE_SANDBOX_EXTRA_READ_PATHS",
            "ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS",
            "ENV_CODE_SANDBOX_MODE",
        ]
    ),
    "custom_tools/file_access.py": frozenset(["PATH_SPELLING_MISMATCH", "PATH_SPELLING_UNVERIFIABLE"]),
    "custom_tools/openshell_sandboxes.py": frozenset(["ENV_SANDBOX_NAME", "sandbox_name"]),
    "custom_tools/path_policy.py": frozenset(
        [
            "DATA_FOLDER_READ_ONLY",
            "PERSON_WORKSPACE_DENIED",
            "PROTECTED_RUNTIME_CONTROL_DENIED",
            "SENSITIVE_PATH_DENIED",
            "TEAM_SKILL_READ_ONLY",
            "WORKSPACE_PATH_DENIED",
            "in_other_persons_folder",
        ]
    ),
    "custom_tools/path_rules.py": frozenset(["SENSITIVE_PATH_DENIED"]),
    "custom_tools/providers/execution_control.py": frozenset(
        [
            "_ssh_caller",
            "close_execution_ssh_session",
            "create_execution_ssh_session",
            "enroll_execution_ssh_key",
            "get_execution_ssh_command",
            "list_execution_ssh_sessions",
            "list_execution_ssh_targets",
            "open_execution_ssh_session",
            "plan_execution_ssh_interaction",
            "plan_execution_ssh_target",
            "probe_execution_ssh_host_key",
            "read_execution_ssh_session",
            "resize_execution_ssh_session",
            "run_execution_ssh_command",
            "run_execution_ssh_sudo",
            "upload_execution_ssh_bundle",
            "write_execution_ssh_session",
        ]
    ),
    "custom_tools/workspace_scope.py": frozenset(
        ["configured_data_folders", "current_instance_layout", "workspaces_root"]
    ),
    "custom_transport/protocol1/authority_tokens.py": frozenset(
        [
            "ACCESS_REQUEST_BINDING",
            "GATEWAY_ISSUER_ROLE",
            "ROOT_TASK_BINDING",
            "SCHEDULER_ISSUER_ROLE",
            "SCHEDULE_OWNER_PERMIT_PREFIX",
            "SCHEDULE_PERMIT_PREFIX",
            "SCHEDULE_RUN_CONTEXT_PREFIX",
            "SCHEDULE_UNVOUCHED_PERMIT_PREFIX",
            "UNVOUCHED_RUN_CONTEXT_PREFIX",
            "extract_token_issuer",
            "is_schedule_permit_binding",
            "is_unvouched_authority_binding",
            "is_unvouched_permit_binding",
            "schedule_permit_binding_id",
        ]
    ),
    "custom_transport/protocol1/blobs.py": frozenset(
        [
            "BlobConcurrentWrite",
            "BlobCorrupted",
            "BlobDeleted",
            "BlobError",
            "BlobNotFound",
            "BlobStoreFull",
            "BlobSubjectListShifted",
            "BlobTooLarge",
            "BlobWriteTimedOut",
            "sha256_unpadded",
            "validate_sha256",
        ]
    ),
    "custom_transport/protocol1/work_blobs.py": frozenset(
        ["INLINE_TEXT_MAX_CHARS", "MAX_TASK_ATTACHMENT_BYTES", "canonical_sha256_b64url"]
    ),
    "knowledge_base/exporter.py": frozenset(
        ["ExportCancelledError", "ExportSizeLimitError", "KnowledgeExportError"]
    ),
    "knowledge_base/milestones.py": frozenset(["KNOWLEDGE_REVISION_MILESTONES", "LOWEST_REVISION_MILESTONE"]),
    "runtime_hosting/ssh.py": frozenset(
        [
            "CatalogSSHCredentialMaterialProvider",
            "CompositeSSHCredentialMaterialProvider",
            "ConfiguredSSHCredentialMaterialProvider",
            "SSHBundleUploadResult",
            "SSHCommandResult",
            "SSHCommandStatus",
            "SSHCredentialMaterial",
            "SSHCredentialMaterialProvider",
            "SSHHostKeyProbeResult",
            "SSHKeyEnrollResult",
            "SessionSecretScrubber",
            "StreamSecretScrubber",
            "sweep_stale_ssh_ephemeral_dirs",
        ]
    ),
    "secure_tool_broker/access_gate.py": frozenset(
        [
            "REASON_ACCESS_DENIED",
            "REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED",
            "REASON_ACCOUNT_LINK_MISSING",
            "REASON_ACCOUNT_LINK_OUTDATED",
            "REASON_COMMAND_LINE_REJECTED",
            "REASON_GATE_LINK_MISSING",
        ]
    ),
    "secure_tool_broker/credential_capture.py": frozenset(
        ["CAPTURE_APPROVAL_SOURCE", "is_agent_captured_for_person"]
    ),
    "secure_tool_broker/credential_expiry.py": frozenset(
        ["ACCOUNT_LINK_CREDENTIAL_EXPIRED", "CREDENTIAL_EXPIRED"]
    ),
    "storage/change_ledger.py": frozenset(["OPENED_BY_CONFLICT"]),
    "storage/team_custody_repository.py": frozenset(
        [
            "FormerHolderRecord",
            "IntentSetRefused",
            "LATE_WORK_STATUS_ADOPTED",
            "LATE_WORK_STATUS_EXPIRED",
            "LATE_WORK_STATUS_PENDING",
            "LATE_WORK_STATUS_REJECTED",
            "LateWorkRecord",
            "RequestIntentRecord",
            "SteeringAccountIngestResult",
            "SteeringDecisionDispatch",
            "SteeringDecisionRefused",
            "SteeringExpiryBatch",
            "SteeringSessionPlan",
            "SteeringSessionRecord",
            "SteeringTargetRecord",
            "TEAM_FORMER_HOLDERS_TABLE",
            "TEAM_LATE_WORK_TABLE",
            "TEAM_REQUEST_INTENTS_TABLE",
            "TEAM_STEERING_SESSIONS_TABLE",
            "TEAM_STEERING_TARGETS_TABLE",
        ]
    ),
    "storage/team_steering_sql.py": frozenset(["INTENT_TEXT_MAX_CHARS", "normalize_intent_text"]),
    "team_services/person_steering.py": frozenset(["PERSON_GUIDANCE_SOURCE", "TIMEOUT_GUIDANCE_SOURCE"]),
    "team_transfer/service.py": frozenset(
        ["DestinationChoices", "TransferError", "TransferFileError", "require_finished_import"]
    ),
}


def test_no_new_imported_all_reexports_in_non_facade_modules() -> None:
    """F5: Non-__init__ production modules must not list newly imported first-party names in __all__."""
    first_party_roots = {
        p.name if p.is_dir() else p.stem
        for p in REPO_ROOT.iterdir()
        if (p.is_dir() and (p / "__init__.py").exists())
        or (p.is_file() and p.suffix == ".py" and not p.name.startswith("test_"))
    } - {"tests", "scripts"}

    unexpected: list[str] = []
    stale_allowlist: list[str] = []
    seen_by_file: dict[str, set[str]] = {}
    for path in _security_scoped_python_files():
        if path.name == "__init__.py" or path.name.endswith("_ports.py"):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        facts = _module_facts(path)
        imported = {
            local_name
            for module, local_name in facts.top_level_import_froms
            if module.split(".")[0] in first_party_roots
        }
        defined = facts.top_level_defined_names
        reexported = {
            name for _lineno, name in facts.top_level_all_exports if name in imported and name not in defined
        }
        if reexported:
            seen_by_file[rel] = reexported
        allowed = _PREEXISTING_IMPORTED_ALL_REEXPORTS.get(rel, frozenset())
        extra = sorted(reexported - allowed)
        if extra:
            unexpected.append(f"{rel}: {extra}")

    for rel, allowed in sorted(_PREEXISTING_IMPORTED_ALL_REEXPORTS.items()):
        missing = sorted(allowed - seen_by_file.get(rel, set()))
        if missing:
            stale_allowlist.append(f"{rel}: {missing}")

    assert unexpected == [], f"Unexpected imported __all__ re-export(s) in non-facade modules: {unexpected}"
    assert stale_allowlist == [], f"Shrink _PREEXISTING_IMPORTED_ALL_REEXPORTS by removing stale entries: {stale_allowlist}"


def test_custom_transport_does_not_import_runtime_settings() -> None:
    """DT < DP9c invariant: custom_transport/ must have zero runtime imports from runtime_settings."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "custom_transport", forbidden_prefix="runtime_settings"
    )
    assert violations == [], f"custom_transport imports runtime_settings: {violations}"


def test_ua_kernel_has_zero_upward_project_imports() -> None:
    """DK invariant: ua_kernel/ may import only stdlib, third-party packages, and ua_kernel.*."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "ua_kernel", allowed_prefix="ua_kernel"
    )
    assert violations == [], f"ua_kernel has upward project import(s): {violations}"


def test_storage_does_not_import_assistant_gateway() -> None:
    """DS < DP1 invariant: storage/ must have zero imports from assistant_gateway."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "storage", forbidden_prefix="assistant_gateway"
    )
    assert violations == [], f"storage imports assistant_gateway: {violations}"


def test_storage_does_not_import_custom_agents() -> None:
    """Storage repositories must not import agent runtime modules."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "storage", forbidden_prefix="custom_agents"
    )
    assert violations == [], f"storage imports custom_agents: {violations}"


def test_storage_does_not_import_knowledge_base() -> None:
    """Storage repositories must not import knowledge_base service modules."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "storage", forbidden_prefix="knowledge_base"
    )
    assert violations == [], f"storage imports knowledge_base: {violations}"


def test_storage_does_not_import_runtime_hosting() -> None:
    """Storage repositories must not import runtime_hosting orchestration modules."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "storage", forbidden_prefix="runtime_hosting"
    )
    assert violations == [], f"storage imports runtime_hosting: {violations}"


# Remaining storage imports into access_control, runtime_settings, and custom_transport.
# All access_control and runtime_settings imports are gone (P33a + ua_kernel defaults);
# only downward custom_transport (DT < DS) remains pinned.
_FROZEN_STORAGE_UPWARD_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("storage.protocol1_replay_ledger", "custom_transport.protocol1.replay"),
    }
)
_STORAGE_PINNED_UPWARD_PREFIXES: tuple[str, ...] = (
    "access_control",
    "runtime_settings",
    "custom_transport",
)


def _find_storage_pinned_upward_edges(
    graph: dict[str, set[str]],
) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for prefix in _STORAGE_PINNED_UPWARD_PREFIXES:
        found.update(_find_package_edge_violations(graph, "storage", forbidden_prefix=prefix))
    return found


def test_storage_remaining_upward_imports_are_pinned_shrink_only() -> None:
    """Pin storage's remaining imports from access_control, runtime_settings, and custom_transport."""
    seen = _find_storage_pinned_upward_edges(_runtime_module_graph())
    unexpected = sorted(seen - _FROZEN_STORAGE_UPWARD_IMPORTS)
    assert unexpected == [], f"New storage upward import(s) outside frozen pin: {unexpected}"
    stale = sorted(_FROZEN_STORAGE_UPWARD_IMPORTS - seen)
    assert stale == [], f"Stale _FROZEN_STORAGE_UPWARD_IMPORTS entries — remove: {stale}"


# All upward runtime_settings imports into higher packages (access_catalog, assistant_gateway,
# config_loader, custom_agents, mcp_control, runtime_hosting, team_transfer) are gone; only
# downward storage (DS < DP9c) imports remain in this pin.
_FROZEN_RUNTIME_SETTINGS_UPWARD_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("runtime_settings.approval_cutover", "storage.config"),
        ("runtime_settings.approval_cutover", "storage.schedule_worker_repository"),
        ("runtime_settings.instance_config", "storage.config"),
        ("runtime_settings.instance_config", "storage.postgres_connection"),
        ("runtime_settings.projection", "storage.config"),
    }
)
# Packages and root modules runtime_settings may import freely; every other
# project target is treated as upward and must remain in the shrink-only pin above.
_RUNTIME_SETTINGS_ALLOWED_IMPORT_PREFIXES: frozenset[str] = frozenset(
    {
        "runtime_settings",
        "ua_kernel",
        "custom_messages",
        "config_backup_retention",
        "config_file_updates",
        "config_loader",
        "default_values",
        "env_secrets",
        "id_generation",
        "internal_credentials",
    }
)


def _find_runtime_settings_upward_edges(
    graph: dict[str, set[str]],
) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for module_name, targets in graph.items():
        if module_name != "runtime_settings" and not module_name.startswith("runtime_settings."):
            continue
        for target in targets:
            top = target.split(".", 1)[0]
            if top not in _RUNTIME_SETTINGS_ALLOWED_IMPORT_PREFIXES:
                found.add((module_name, target))
    return found


def test_runtime_settings_upward_imports_are_pinned_shrink_only() -> None:
    """Pin runtime_settings' remaining upward imports into higher packages shrink-only."""
    seen = _find_runtime_settings_upward_edges(_runtime_module_graph())
    unexpected = sorted(seen - _FROZEN_RUNTIME_SETTINGS_UPWARD_IMPORTS)
    assert unexpected == [], f"New runtime_settings upward import(s) outside frozen pin: {unexpected}"
    stale = sorted(_FROZEN_RUNTIME_SETTINGS_UPWARD_IMPORTS - seen)
    assert stale == [], f"Stale _FROZEN_RUNTIME_SETTINGS_UPWARD_IMPORTS entries — remove: {stale}"


def test_custom_transport_does_not_import_storage() -> None:
    """DT < DS invariant: custom_transport/ must have zero imports from storage."""
    violations = _find_package_edge_violations(
        _runtime_module_graph(), "custom_transport", forbidden_prefix="storage"
    )
    assert violations == [], f"custom_transport imports storage: {violations}"


_ALLOWED_TEAM_SERVICES_PROCESS_ROOTS = frozenset({"assistant_cli"})


def test_team_services_process_has_zero_non_root_importers() -> None:
    """E1 invariant: team_services.process is a process entry point with zero non-root importers."""
    offenders = _find_non_root_importers(
        _runtime_module_graph(),
        "team_services.process",
        _ALLOWED_TEAM_SERVICES_PROCESS_ROOTS,
    )
    assert offenders == [], f"Non-root module(s) import team_services.process: {offenders}"


# Typed VerifiedFrame.body invariants: production protocol 1 handlers read typed WireModel
# attributes directly instead of verified.raw["body"] / verified.raw.get("body") or
# dumping a whole typed body back into a dict for field re-parsing.
_ALLOWED_RAW_FRAME_BODY_MODULES = frozenset(
    {
        "custom_messages/wire/frame.py",
        "installation_authority/service.py",
        "team_services/relays.py",
    }
)


def _is_raw_body_access(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "raw"
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "body"
    ):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "raw"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "body"
    ):
        return True
    return False


def _find_raw_frame_body_violations(tree: ast.AST, relative: str) -> list[str]:
    if relative in _ALLOWED_RAW_FRAME_BODY_MODULES:
        return []
    offenders: list[str] = []
    for node in ast.walk(tree):
        if _is_raw_body_access(node):
            offenders.append(f"{relative}:{getattr(node, 'lineno', 0)} {ast.unparse(node)}")
    return offenders


def _is_whole_body_wire_dump_call(node: ast.AST, body_vars: set[str]) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "wire_dump"
        and node.args
    ):
        return False
    arg = node.args[0]
    if isinstance(arg, ast.Attribute) and arg.attr == "body":
        return True
    if (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr == "require_body"
    ):
        return True
    return isinstance(arg, ast.Name) and arg.id in body_vars


def _find_whole_body_wire_dump_reparsing_violations(tree: ast.AST, relative: str) -> list[str]:
    offenders: list[str] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body_vars: set[str] = set()
        whole_dumped_vars: dict[str, int] = {}
        for node in ast.walk(fn):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                val = node.value
                if val is None:
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                if (
                    (isinstance(val, ast.Attribute) and val.attr == "body")
                    or (
                        isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr == "require_body"
                    )
                ):
                    body_vars.update(names)
                elif _is_whole_body_wire_dump_call(val, body_vars):
                    for name in names:
                        whole_dumped_vars[name] = node.lineno
        for node in ast.walk(fn):
            if isinstance(node, ast.Subscript):
                if isinstance(node.value, ast.Name) and node.value.id in whole_dumped_vars:
                    offenders.append(
                        f"{relative}:{node.lineno} ({fn.name}) subscripts whole-body wire_dump "
                        f"variable {node.value.id!r} (assigned at line {whole_dumped_vars[node.value.id]})"
                    )
                elif _is_whole_body_wire_dump_call(node.value, body_vars):
                    offenders.append(
                        f"{relative}:{node.lineno} ({fn.name}) subscripts inline whole-body wire_dump"
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            ):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in whole_dumped_vars:
                    offenders.append(
                        f"{relative}:{node.lineno} ({fn.name}) calls .get() on whole-body wire_dump "
                        f"variable {node.func.value.id!r} (assigned at line {whole_dumped_vars[node.func.value.id]})"
                    )
                elif _is_whole_body_wire_dump_call(node.func.value, body_vars):
                    offenders.append(
                        f"{relative}:{node.lineno} ({fn.name}) calls .get() on inline whole-body wire_dump"
                    )
    return offenders


_RAW_FRAME_BODY_PREFILTER = re.compile(r"\.\s*raw\b")
_WIRE_DUMP_PREFILTER = re.compile(r"\bwire_dump\b")


def test_protocol1_handlers_read_typed_verified_frame_bodies() -> None:
    """Enforce typed VerifiedFrame.body reads and forbid whole-body wire_dump dict re-parsing."""
    frame_path = REPO_ROOT / "custom_messages/wire/frame.py"
    frame_tree = _parsed_ast(frame_path)
    verified_cls = next(
        (
            node
            for node in frame_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "VerifiedFrame"
        ),
        None,
    )
    assert verified_cls is not None, "VerifiedFrame class missing from custom_messages/wire/frame.py"
    member_names = {
        node.name
        for node in verified_cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    } | {
        node.target.id
        for node in verified_cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert {"body", "require_body"} <= member_names

    raw_offenders: list[str] = []
    reparsing_offenders: list[str] = []
    active_raw_modules: set[str] = set()
    for path in _production_python_files():
        text = path.read_text(encoding="utf-8")
        has_raw = bool(_RAW_FRAME_BODY_PREFILTER.search(text))
        has_wire_dump = bool(_WIRE_DUMP_PREFILTER.search(text))
        if not has_raw and not has_wire_dump:
            continue
        relative = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=str(path))
        if has_raw:
            probe_hits = _find_raw_frame_body_violations(tree, "__probe__")
            if probe_hits:
                active_raw_modules.add(relative)
                if relative not in _ALLOWED_RAW_FRAME_BODY_MODULES:
                    raw_offenders.extend(hit.replace("__probe__:", f"{relative}:", 1) for hit in probe_hits)
        if has_wire_dump:
            reparsing_offenders.extend(_find_whole_body_wire_dump_reparsing_violations(tree, relative))

    assert raw_offenders == [], f"Raw VerifiedFrame.raw['body'] read(s) outside allowlist: {raw_offenders}"
    assert reparsing_offenders == [], (
        f"Whole-body wire_dump dict re-parsing detected: {reparsing_offenders}"
    )
    _assert_shrink_only_set(
        active_raw_modules,
        _ALLOWED_RAW_FRAME_BODY_MODULES,
        label="_ALLOWED_RAW_FRAME_BODY_MODULES",
    )


# Ratchet 11: Planted-violation self-tests proving every new ratchet actually catches regressions.
def test_new_architecture_ratchets_catch_planted_violations() -> None:
    # 1. Raw NATS handle outside NATS_CLIENT_MODULES + deliver_group push consumer
    bad_nats = ast.parse("async def f(js, nc):\n    await js.publish('a', b'x')\n    await nc.subscribe('b', deliver_group='g')\n")
    assert _find_raw_nats_handle_violations(bad_nats, "custom_agents/sneaky.py")
    assert _find_nats_subscription_violations(bad_nats, "custom_agents/sneaky.py")

    # 2. Single-writer SQL ratchet catches literal, imported-constant, and dynamic-target non-owner writes
    sql_trees = {
        "storage.alpha": ast.parse(
            "FOO_TABLE = 'foo_items'\n"
            "SQL = f'CREATE TABLE {FOO_TABLE} (id TEXT); INSERT INTO {FOO_TABLE} VALUES (1)'\n"
        ),
        "custom_agents.sneaky_lit": ast.parse("SQL = 'UPDATE foo_items SET id = 2'\n"),
        "custom_agents.sneaky_imp": ast.parse(
            "from storage.alpha import FOO_TABLE\nSQL = f'DELETE FROM {FOO_TABLE} WHERE id = 1'\n"
        ),
        "custom_agents.sneaky_dyn": ast.parse(
            "def f(tbl):\n    return f'UPDATE {tbl} SET id = 2', f'DELETE FROM {tbl} WHERE id = 1'\n"
        ),
    }
    prod_multi, imported_multi, _, dynamic_writes = _find_sql_multi_writer_violations(sql_trees)
    assert "foo_items" in prod_multi and "custom_agents.sneaky_lit" in prod_multi["foo_items"]
    assert "custom_agents.sneaky_imp" in prod_multi["foo_items"] or "custom_agents.sneaky_imp" in imported_multi.get(
        "foo_items", set()
    )
    assert dynamic_writes == {
        ("custom_agents.sneaky_dyn", "UPDATE"): 1,
        ("custom_agents.sneaky_dyn", "DELETE"): 1,
    }
    # Also verify non-f-string dynamic SQL writes (+, .format, %) AND constant .format/% writes are caught.
    non_fstring_trees = {
        "storage.conv_owner": ast.parse("CREATE = 'CREATE TABLE conversation_threads (id INT)'\n"),
        "custom_agents.sneaky_concat": ast.parse(
            "def f(tbl, bind):\n"
            "    a = 'DELETE FROM ' + tbl + ' WHERE id = 1'\n"
            "    b = 'UPDATE {} SET x = 1 WHERE id = {}'.format(tbl, bind)\n"
            "    c = 'INSERT INTO %s (id) VALUES (?)' % tbl\n"
            "    d = 'DELETE FROM {} WHERE id = {}'.format('conversation_threads', bind)\n"
            "    return a, b, c, d\n"
        ),
        "custom_agents.sneaky_pct_const": ast.parse(
            "def g(bind):\n"
            "    return 'DELETE FROM %s WHERE id = ?' % 'conversation_threads'\n"
        ),
    }
    const_fmt_multi, _, _, non_fstring_dyn = _find_sql_multi_writer_violations(non_fstring_trees)
    assert non_fstring_dyn == {
        ("custom_agents.sneaky_concat", "DELETE"): 1,
        ("custom_agents.sneaky_concat", "UPDATE"): 1,
        ("custom_agents.sneaky_concat", "INSERT"): 1,
    }
    assert const_fmt_multi == {
        "conversation_threads": {"custom_agents.sneaky_concat", "custom_agents.sneaky_pct_const"}
    }
    # Also verify fail-closed dynamic target-table collectors catch all probe cases:
    # (a) manager_retention passing a new table through _run_per_group_cap(table=...)
    mr_probe_tree = ast.parse(
        "def _run_per_group_cap(s, *, table):\n"
        "    return _delete_by_single_key(c, d, table, 'id', [])\n"
        "def prune(s):\n"
        "    return _run_per_group_cap(s, table='sneaky_table')\n"
    )
    assert "sneaky_table" in _collect_manager_retention_dynamic_tables(mr_probe_tree, {})
    # (b) own-table writer targeting a foreign table via a class tuple + generator comprehension
    own_probe_tree = ast.parse(
        "class Repo:\n"
        "    _PERSON_TABLES = ('gateway_sessions', 'foreign_table')\n"
        "    def clear(self, conn):\n"
        "        return sum(conn.execute(f'DELETE FROM {table} WHERE id = 1').rowcount for table in self._PERSON_TABLES)\n"
    )
    own_probe_cols = _module_string_collection_constants(own_probe_tree, {}, {})
    own_probe_targets = _collect_own_table_dynamic_targets(
        "storage.fake_own", own_probe_tree, resolved_strings={}, resolved_collections=own_probe_cols
    )
    assert "foreign_table" in own_probe_targets
    # (c) own-table writer loop using an arbitrary variable name (`tbl`)
    alt_var_tree = ast.parse(
        "def clear(conn):\n"
        "    for tbl in ('owned_t', 'scheduled_messages'):\n"
        "        conn.execute(f'DELETE FROM {tbl} WHERE id = 1')\n"
    )
    alt_var_targets = _collect_own_table_dynamic_targets(
        "storage.fake_alt", alt_var_tree, resolved_strings={}, resolved_collections={}
    )
    assert "scheduled_messages" in alt_var_targets
    # (d) own-table writer helper receiving table as a parameter WITHOUT a runtime membership guard
    #     must fail closed even when in-module callers only pass owned tables (blocks cross-module calls).
    unguarded_param_tree = ast.parse(
        "class Repo:\n"
        "    def _put(self, conn, *, table):\n"
        "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n"
        "    def save(self, conn):\n"
        "        self._put(conn, table='owned_t')\n"
    )
    with pytest.raises(AssertionError, match="lacks a top-level runtime membership guard before SQL execution"):
        _collect_own_table_dynamic_targets(
            "storage.fake_param", unguarded_param_tree, resolved_strings={}, resolved_collections={}
        )
    # (e) own-table writer helper with a runtime membership guard resolves to its allowlist constant
    #     and reports any foreign table in that constant.
    guarded_param_tree = ast.parse(
        "class Repo:\n"
        "    _ALLOWED = frozenset({'owned_t', 'objectives'})\n"
        "    def _put(self, conn, *, table):\n"
        "        if table not in self._ALLOWED:\n"
        "            raise ValueError(table)\n"
        "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n"
    )
    guarded_param_cols = _module_string_collection_constants(guarded_param_tree, {}, {})
    guarded_targets = _collect_own_table_dynamic_targets(
        "storage.fake_guarded_param",
        guarded_param_tree,
        resolved_strings={},
        resolved_collections=guarded_param_cols,
    )
    assert "objectives" in guarded_targets
    # (e2) reassigning a guarded table parameter after the guard must fail closed
    reassigned_param_tree = ast.parse(
        "class Repo:\n"
        "    _ALLOWED = frozenset({'owned_t'})\n"
        "    def _put(self, conn, *, table):\n"
        "        if table not in self._ALLOWED:\n"
        "            raise ValueError(table)\n"
        "        table = 'scheduled_messages'\n"
        "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n"
    )
    reassigned_cols = _module_string_collection_constants(reassigned_param_tree, {}, {})
    with pytest.raises(AssertionError, match="reassigned in the function body"):
        _collect_own_table_dynamic_targets(
            "storage.fake_reassigned",
            reassigned_param_tree,
            resolved_strings={},
            resolved_collections=reassigned_cols,
        )
    # (e2b) rebinding a guarded table parameter via `with ... as table:` or `except ... as table:` must fail closed
    for label, snippet in (
        (
            "with_as",
            "class Repo:\n"
            "    _ALLOWED = frozenset({'owned_t'})\n"
            "    def _put(self, conn, *, table):\n"
            "        if table not in self._ALLOWED:\n"
            "            raise ValueError(table)\n"
            "        with conn as table:\n"
            "            pass\n"
            "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n",
        ),
        (
            "except_as",
            "class Repo:\n"
            "    _ALLOWED = frozenset({'owned_t'})\n"
            "    def _put(self, conn, *, table):\n"
            "        if table not in self._ALLOWED:\n"
            "            raise ValueError(table)\n"
            "        try:\n"
            "            pass\n"
            "        except Exception as table:\n"
            "            pass\n"
            "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n",
        ),
    ):
        rebind_tree = ast.parse(snippet)
        rebind_cols = _module_string_collection_constants(rebind_tree, {}, {})
        with pytest.raises(AssertionError, match="reassigned in the function body"):
            _collect_own_table_dynamic_targets(
                f"storage.fake_rebind_{label}",
                rebind_tree,
                resolved_strings={},
                resolved_collections=rebind_cols,
            )
    # (e3) placing the guard AFTER the dynamic SQL execute must fail closed
    late_guard_tree = ast.parse(
        "class Repo:\n"
        "    _ALLOWED = frozenset({'owned_t'})\n"
        "    def _put(self, conn, *, table):\n"
        "        conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n"
        "        if table not in self._ALLOWED:\n"
        "            raise ValueError(table)\n"
    )
    late_guard_cols = _module_string_collection_constants(late_guard_tree, {}, {})
    with pytest.raises(AssertionError, match="lacks a top-level runtime membership guard before SQL execution"):
        _collect_own_table_dynamic_targets(
            "storage.fake_late_guard",
            late_guard_tree,
            resolved_strings={},
            resolved_collections=late_guard_cols,
        )
    # (f) own-table writer parameter guarded by a dict constant catches foreign dict keys
    dict_guard_tree = ast.parse(
        "TABLE_COLS = {'owned_t': ('id',), 'conversation_threads': ('id',)}\n"
        "def _require(table):\n"
        "    if table not in TABLE_COLS:\n"
        "        raise ValueError(table)\n"
        "def import_rows(conn, table):\n"
        "    _require(table)\n"
        "    conn.execute(f'INSERT INTO {table} (id) VALUES (1)')\n"
    )
    dict_guard_cols = _module_string_collection_constants(dict_guard_tree, {}, {})
    dict_guard_targets = _collect_own_table_dynamic_targets(
        "storage.fake_dict_guard", dict_guard_tree, resolved_strings={}, resolved_collections=dict_guard_cols
    )
    assert "conversation_threads" in dict_guard_targets
    # Also verify pure imported-constant non-owner write lands in imported_multi when no literal non-owner exists
    imp_only_trees = {
        "storage.alpha": sql_trees["storage.alpha"],
        "custom_agents.sneaky_imp": sql_trees["custom_agents.sneaky_imp"],
    }
    prod_only, imp_only, _, _ = _find_sql_multi_writer_violations(imp_only_trees)
    assert prod_only == {}
    assert imp_only == {"foo_items": {"storage.alpha", "custom_agents.sneaky_imp"}}

    # 3. Uncatalogued Strands @tool catches both unusual names, common words like 'status', and aliased @strands_tool
    real_catalog = _load_catalog_function_names(REPO_ROOT / "ua_definitions" / "access" / "tools" / "functions.yaml")
    bad_tool = {
        "custom_tools/sneaky.py": ast.parse(
            "from strands import tool as strands_tool\n"
            "@tool\ndef status():\n    return 'ok'\n"
            "@strands_tool\ndef sneaky_alias():\n    return 'ok'\n"
        )
    }
    found_uncat = _find_uncatalogued_strands_tools(bad_tool, real_catalog)
    assert found_uncat == [
        ("custom_tools/sneaky.py", 3, "status"),
        ("custom_tools/sneaky.py", 6, "sneaky_alias"),
    ]

    # 4. R1 private-field detector catches external agent._secret access
    r1_trees = {
        "custom_agents.strands_agent": ast.parse("class UniversalAgent:\n    def __init__(self):\n        self._secret_bag = 1\n"),
        "custom_agents.sneaky": ast.parse("def f(agent):\n    return agent._secret_bag\n"),
    }
    ch, sites, by_mod = _count_r1_private_field_accesses(r1_trees)
    assert (ch, sites, by_mod) == (1, 1, {"custom_agents.sneaky": 1})

    # 5. instance_upgrades importer detector catches a new permanent importer
    iu_importers = _find_instance_upgrades_importers({"custom_agents.sneaky": {"instance_upgrades.foo"}})
    assert iu_importers == {"custom_agents.sneaky"}

    # 6. Silent broad except detector catches pass, continue, return None/const, and empty containers []/{}/()/set()
    for snippet in (
        "try:\n    x()\nexcept Exception:\n    pass\n",
        "try:\n    x()\nexcept:\n    return []\n",
        "try:\n    x()\nexcept BaseException:\n    return {}\n",
        "try:\n    x()\nexcept Exception:\n    return set()\n",
    ):
        assert _find_silent_broad_excepts(ast.parse(snippet), "custom_agents/sneaky.py"), snippet

    # 7. OS process execution detector catches subprocess and os.system
    assert _uses_os_process_execution(ast.parse("import subprocess\n"))
    assert _uses_os_process_execution(ast.parse("import os\nos.system('id')\n"))

    # 8. Package cycle metrics catch a planted 2-cycle
    scc, two = _package_cycle_metrics({"pkg_a.x": {"pkg_b.y"}, "pkg_b.y": {"pkg_a.x"}})
    assert (scc, two) == (2, 1)

    # 9. Module-graph strict vs all-imports detector distinguishes top-level vs lazy cycles (C17)
    top_a = ast.parse("import mod_b\n")
    top_b = ast.parse("import mod_a\n")
    lazy_b = ast.parse("def f():\n    import mod_a\n")
    known = {"mod_a", "mod_b"}
    strict_top_graph = {
        "mod_a": {t for i in _collect_imports_from_tree(top_a, include_lazy=False) if (t := _resolve_known_module(i, known))},
        "mod_b": {t for i in _collect_imports_from_tree(top_b, include_lazy=False) if (t := _resolve_known_module(i, known))},
    }
    assert len(_strongly_connected_components(strict_top_graph)) == 1
    strict_lazy_graph = {
        "mod_a": {t for i in _collect_imports_from_tree(top_a, include_lazy=False) if (t := _resolve_known_module(i, known))},
        "mod_b": {t for i in _collect_imports_from_tree(lazy_b, include_lazy=False) if (t := _resolve_known_module(i, known))},
    }
    all_lazy_graph = {
        "mod_a": {t for i in _collect_imports_from_tree(top_a, include_lazy=True) if (t := _resolve_known_module(i, known))},
        "mod_b": {t for i in _collect_imports_from_tree(lazy_b, include_lazy=True) if (t := _resolve_known_module(i, known))},
    }
    assert _strongly_connected_components(strict_lazy_graph) == []
    assert len(_strongly_connected_components(all_lazy_graph)) == 1

    # 10. Layer-boundary helpers catch planted upward and non-root entry-point imports
    planted_layers = {
        "ua_kernel.x": {"storage.y", "ua_kernel.ok"},
        "storage.z": {"assistant_gateway.w", "custom_agents.c", "knowledge_base.k", "runtime_hosting.h"},
        "custom_transport.a": {"storage.b"},
        "docker.launch_headless": {"team_services.process"},
        "assistant_cli": {"team_services.process"},
    }
    assert _find_package_edge_violations(planted_layers, "ua_kernel", allowed_prefix="ua_kernel") == [
        ("ua_kernel.x", "storage.y")
    ]
    assert _find_package_edge_violations(planted_layers, "storage", forbidden_prefix="assistant_gateway") == [
        ("storage.z", "assistant_gateway.w")
    ]
    assert _find_package_edge_violations(planted_layers, "storage", forbidden_prefix="custom_agents") == [
        ("storage.z", "custom_agents.c")
    ]
    assert _find_package_edge_violations(planted_layers, "storage", forbidden_prefix="knowledge_base") == [
        ("storage.z", "knowledge_base.k")
    ]
    assert _find_package_edge_violations(planted_layers, "storage", forbidden_prefix="runtime_hosting") == [
        ("storage.z", "runtime_hosting.h")
    ]
    assert _find_package_edge_violations(planted_layers, "custom_transport", forbidden_prefix="storage") == [
        ("custom_transport.a", "storage.b")
    ]
    assert _find_non_root_importers(
        planted_layers, "team_services.process", _ALLOWED_TEAM_SERVICES_PROCESS_ROOTS
    ) == ["docker.launch_headless"]

    # 11. Layer-boundary helpers fail closed on missing src_prefix, forbidden_prefix, or target_module
    with pytest.raises(AssertionError, match="src_prefix"):
        _find_package_edge_violations(planted_layers, "renamed_pkg", forbidden_prefix="storage")
    with pytest.raises(AssertionError, match="forbidden_prefix"):
        _find_package_edge_violations(planted_layers, "storage", forbidden_prefix="renamed_dst")
    with pytest.raises(AssertionError, match="not found in graph"):
        _find_non_root_importers(planted_layers, "team_services.renamed_process", _ALLOWED_TEAM_SERVICES_PROCESS_ROOTS)

    # 12. Moved-symbol canonical-owner guard catches non-owner shim imports
    shim_trees = {
        "custom_agents/sneaky.py": ast.parse("from secure_tools.chat_commands import ACCOUNTS_SHARE\n"),
    }
    assert _find_moved_symbol_reimport_violations(shim_trees, _CANONICAL_MOVED_SYMBOL_OWNERS) == [
        "custom_agents/sneaky.py:1 imports ACCOUNTS_SHARE from secure_tools.chat_commands (owner: ua_kernel.chat_commands)"
    ]

    # 13. Storage pinned upward-import guard catches new access_control/runtime_settings/custom_transport edges
    planted_storage_upward = {
        "storage.sneaky": {
            "access_control.people",
            "runtime_settings.knowledge",
            "custom_transport.nats_adapter",
        },
        "access_control.people": set(),
        "runtime_settings.knowledge": set(),
        "custom_transport.nats_adapter": set(),
    }
    assert _find_storage_pinned_upward_edges(planted_storage_upward) == {
        ("storage.sneaky", "access_control.people"),
        ("storage.sneaky", "runtime_settings.knowledge"),
        ("storage.sneaky", "custom_transport.nats_adapter"),
    }

    # 14. Typed VerifiedFrame.body guard catches raw body reads and whole-body wire_dump re-parsing
    planted_raw_body = ast.parse(
        "def h(verified):\n"
        "    a = verified.raw['body']\n"
        "    b = verified.raw.get('body')\n"
        "    return a, b\n"
    )
    assert len(_find_raw_frame_body_violations(planted_raw_body, "team_services/sneaky.py")) == 2

    planted_whole_dump = ast.parse(
        "def h1(verified):\n"
        "    typed = verified.require_body(SomeBody)\n"
        "    body = wire_dump(typed)\n"
        "    return body.get('field')\n"
        "def h2(verified):\n"
        "    d = wire_dump(verified.body)\n"
        "    return d['field']\n"
        "def h3(verified):\n"
        "    return wire_dump(verified.body).get('field')\n"
        "def h_ok(verified):\n"
        "    typed = verified.require_body(SomeBody)\n"
        "    sub = wire_dump(typed.software)\n"
        "    return sub.get('version')\n"
    )
    reparsing = _find_whole_body_wire_dump_reparsing_violations(planted_whole_dump, "team_services/sneaky.py")
    assert len(reparsing) == 3
    assert any("h1" in item for item in reparsing)
    assert any("h2" in item for item in reparsing)
    assert any("h3" in item for item in reparsing)
    assert not any("h_ok" in item for item in reparsing)

    # 15. Removed TaskManager forwarder guard catches attribute reads (including .task_manager),
    #     getattr/hasattr lookups on matching receivers (without flagging unrelated repos),
    #     test plain assignments, raising=False/create=True patches, and dead fake-class stub methods.
    planted_tm_prod = ast.parse(
        "def f(agent, task_manager, other_repo, box):\n"
        "    a = agent.task_manager.get_plan('p1')\n"
        "    b = getattr(task_manager, 'resolve_root_task_id', None)\n"
        "    c = hasattr(box.task_manager, 'get_after_action_report_review')\n"
        "    d = box.task_manager.restore_runtime_state()\n"
        "    ok1 = agent.task_manager.plan_coordinator.get_plan('p1')\n"
        "    ok2 = getattr(other_repo, 'get_plan', None)\n"
        "    return a, b, c, d, ok1, ok2\n"
    )
    tm_prod_hits = _find_removed_forwarder_prod_violations(
        planted_tm_prod, "custom_agents/sneaky.py", _REMOVED_TASK_MANAGER_FORWARDERS, _TASK_MANAGER_RECEIVER_NAMES
    )
    assert len(tm_prod_hits) == 4

    planted_tm_test = ast.parse(
        "class _FakeMiniTaskManager:\n"
        "    def _persist_runtime_state(self):\n"
        "        return None\n"
        "def test_sneaky(manager, monkeypatch):\n"
        "    manager.resolve_root_task_id = lambda tid: tid\n"
        "    monkeypatch.setattr(manager, 'get_plan', lambda pid: None, raising=False)\n"
        "    patch.object(manager, 'restore_runtime_state', create=True)\n"
        "    manager.runtime_operations_coordinator.resolve_root_task_id = lambda tid: tid\n"
    )
    tm_test_hits = _find_removed_forwarder_test_plain_assignments(
        planted_tm_test,
        "tests/test_sneaky.py",
        _REMOVED_TASK_MANAGER_FORWARDERS,
        _TASK_MANAGER_RECEIVER_NAMES,
        fake_class_tokens=("TaskManager",),
    )
    assert len(tm_test_hits) == 4

    # 16. Removed UniversalAgent forwarder guard catches attribute reads, getattr/hasattr lookups,
    #     test plain assignments, object.__setattr__, raising=False/create=True patches,
    #     fake-constructor kwargs, and dead fake-class stub methods.
    planted_ua_prod = ast.parse(
        "def f(agent, lead, delegation_runtime, other_obj):\n"
        "    a = agent._cancel_task_tree_locally()\n"
        "    b = getattr(lead, '_verify_delegation_target', None)\n"
        "    c = hasattr(agent, '_probe_live_named_agent_type')\n"
        "    ok1 = delegation_runtime._verify_delegation_target(lead, 'Worker')\n"
        "    ok2 = getattr(other_obj, '_verify_delegation_target', None)\n"
        "    return a, b, c, ok1, ok2\n"
    )
    ua_prod_hits = _find_removed_forwarder_prod_violations(
        planted_ua_prod,
        "custom_agents/sneaky.py",
        _REMOVED_UNIVERSAL_AGENT_FORWARDERS,
        _UNIVERSAL_AGENT_RECEIVER_NAMES,
    )
    assert len(ua_prod_hits) == 3

    planted_ua_test = ast.parse(
        "class _FakeAgent:\n"
        "    async def _probe_live_named_agent_type(self, t):\n"
        "        return None\n"
        "def test_sneaky(agent, lead, monkeypatch, delegation_runtime):\n"
        "    agent._cancel_task_tree_locally = lambda **kw: None\n"
        "    object.__setattr__(lead, '_probe_subtask_task_status', lambda **kw: None)\n"
        "    fake = SimpleNamespace(_create_subtask_request=lambda **kw: None)\n"
        "    stand_in_agent(_resolve_control_target_task_info=lambda **kw: None)\n"
        "    monkeypatch.setattr(agent, '_verify_delegation_target', lambda *a: True, raising=False)\n"
        "    patch.object(lead, '_recover_stalled_subtasks', create=True)\n"
        "    monkeypatch.setattr(delegation_runtime, '_verify_delegation_target', lambda *a: True)\n"
    )
    ua_test_hits = _find_removed_forwarder_test_plain_assignments(
        planted_ua_test,
        "tests/test_sneaky.py",
        _REMOVED_UNIVERSAL_AGENT_FORWARDERS,
        _UNIVERSAL_AGENT_RECEIVER_NAMES,
        check_fake_kwargs=True,
        fake_class_tokens=("Agent", "Lead", "Worker"),
    )
    assert len(ua_test_hits) == 7

    # 17. runtime_settings pinned upward-import guard catches any target outside its allowlist
    planted_rs_upward = {
        "runtime_settings.sneaky": {
            "ua_kernel.instance_layout",
            "default_values",
            "assistant_gateway.server",
            "custom_agents.strands_agent",
            "storage.access_repository",
            "access_control.decisions",
        },
        "ua_kernel.instance_layout": set(),
        "default_values": set(),
        "assistant_gateway.server": set(),
        "custom_agents.strands_agent": set(),
        "storage.access_repository": set(),
        "access_control.decisions": set(),
    }
    assert _find_runtime_settings_upward_edges(planted_rs_upward) == {
        ("runtime_settings.sneaky", "assistant_gateway.server"),
        ("runtime_settings.sneaky", "custom_agents.strands_agent"),
        ("runtime_settings.sneaky", "storage.access_repository"),
        ("runtime_settings.sneaky", "access_control.decisions"),
    }

    # 18. ua_kernel/agent_roles Protocol AST guard catches >10 own members, >10 combined inherited
    #     members, any leading-underscore private attribute or method name, members declared inside
    #     if TYPE_CHECKING / try blocks, self.<attr>: T annotations inside methods, nested Protocols,
    #     and unresolved external Protocol bases.
    planted_roles = {
        "ua_kernel/agent_roles/sneaky.py": ast.parse(
            "from typing import TYPE_CHECKING, Protocol\n"
            "class TooWide(Protocol):\n"
            "    a1: int\n    a2: int\n    a3: int\n    a4: int\n    a5: int\n"
            "    a6: int\n    a7: int\n    a8: int\n    a9: int\n    a10: int\n    a11: int\n"
            "class BaseSix(Protocol):\n"
            "    b1: int\n    b2: int\n    b3: int\n    b4: int\n    b5: int\n    b6: int\n"
            "class InheritedEleven(BaseSix, Protocol):\n"
            "    c1: int\n    c2: int\n    c3: int\n    c4: int\n    c5: int\n"
            "class HasPrivate(Protocol):\n"
            "    _secret: int\n"
            "    def _hidden(self) -> None: ...\n"
            "class HiddenInTypeChecking(Protocol):\n"
            "    if TYPE_CHECKING:\n"
            "        _tc_secret: int\n"
            "        t1: int\n        t2: int\n        t3: int\n        t4: int\n        t5: int\n"
            "        t6: int\n        t7: int\n        t8: int\n        t9: int\n        t10: int\n"
            "class MethodSelfAnn(Protocol):\n"
            "    def setup(self) -> None:\n"
            "        self._sneaky_attr: int\n"
            "class ExternalBaseRole(SomeExternalProtocol, Protocol):\n"
            "    ok: int\n"
            "def factory() -> None:\n"
            "    class NestedPrivate(Protocol):\n"
            "        _nested_secret: int\n"
            "class GoodRole(Protocol):\n"
            "    ok: int\n"
            "    def run(self) -> None: ...\n"
        )
    }
    role_violations = _find_ua_kernel_agent_role_protocol_violations(planted_roles)
    assert any("TooWide" in item and "11" in item for item in role_violations), role_violations
    assert any("InheritedEleven" in item and "11" in item for item in role_violations), role_violations
    assert any("HasPrivate._secret" in item for item in role_violations), role_violations
    assert any("HasPrivate._hidden" in item for item in role_violations), role_violations
    assert any("HiddenInTypeChecking._tc_secret" in item for item in role_violations), role_violations
    assert any("HiddenInTypeChecking" in item and "11" in item for item in role_violations), role_violations
    assert any("MethodSelfAnn._sneaky_attr" in item for item in role_violations), role_violations
    assert any("ExternalBaseRole" in item and "SomeExternalProtocol" in item for item in role_violations), role_violations
    assert any("NestedPrivate._nested_secret" in item for item in role_violations), role_violations
    assert not any("GoodRole" in item for item in role_violations), role_violations

    # 19. Removed agent-context private-name guard (C01, C07, C08, C13) catches attribute access,
    #     string constants (tuples, dict keys, dotted patch targets, getattr/delattr/setattr),
    #     call kwargs, limits self/cls exemption to generic names (_logger, _stop, _joined,
    #     _started_at, _db_path) so fake agent classes defining self._schedule_store or
    #     def _ensure_schedule_store are flagged, and keys allowlist by (rel, recv/kind, name).
    planted_removed = ast.parse(
        "TUPLE_REF = ('_protocol1_work_bridge',)\n"
        "DICT_REF = {'_should_exit': 1}\n"
        "class UnrelatedHelper:\n"
        "    def ok(self):\n"
        "        return self._logger\n"
        "class _FakeAgent:\n"
        "    _schedule_store: object = None\n"
        "    _should_exit = None\n"
        "    def __init__(self):\n"
        "        self._schedule_store = None\n"
        "    def _ensure_schedule_store(self):\n"
        "        return None\n"
        "class UniversalAgent:\n"
        "    def bad_self(self):\n"
        "        return self._logger\n"
        "def f(lead, hosted, monkeypatch):\n"
        "    a = lead._logger\n"
        "    b = getattr(hosted.agent, '_conversation_store', None)\n"
        "    c = delattr(lead, '_agent_host')\n"
        "    patch('custom_agents.strands_agent.UniversalAgent._configure_model')\n"
        "    patch.multiple(lead, _joined=None)\n"
        "    x = SimpleNamespace(_strands_agent=None)\n"
        "    ok = other_obj._allowed_unrelated\n"
        "    return a, b, c, x, ok\n"
    )
    removed_hits = _find_removed_agent_context_private_name_violations(
        planted_removed,
        "custom_agents/sneaky.py",
        frozenset(
            {
                "_protocol1_work_bridge",
                "_should_exit",
                "_logger",
                "_schedule_store",
                "_ensure_schedule_store",
                "_conversation_store",
                "_agent_host",
                "_configure_model",
                "_joined",
                "_strands_agent",
                "_allowed_unrelated",
            }
        ),
        allowed_entries=frozenset({("custom_agents/sneaky.py", "other_obj", "_allowed_unrelated")}),
    )
    assert len(removed_hits) == 13, removed_hits
    assert not any("_allowed_unrelated" in item for item in removed_hits), removed_hits
    assert any("defines removed field _schedule_store" in item for item in removed_hits), removed_hits
    assert any("defines removed field _should_exit" in item for item in removed_hits), removed_hits
    assert any("self._schedule_store" in item for item in removed_hits), removed_hits
    assert any("_ensure_schedule_store" in item for item in removed_hits), removed_hits
    assert any("UniversalAgent" in item or "self._logger" in item for item in removed_hits), removed_hits
    assert any("lead._logger" in item for item in removed_hits), removed_hits
    assert any("TUPLE_REF" in item or "_protocol1_work_bridge" in item for item in removed_hits), removed_hits
    assert any("_configure_model" in item for item in removed_hits), removed_hits

    # 20. Dynamic undeclared owner private-attribute ratchet catches all 4 patterns:
    #     (a) direct undeclared owner._x, (b) literal & module-constant getattr/setattr/hasattr/
    #     delattr/object.__setattr__/object.__getattribute__, (c) unresolved <dynamic-name>,
    #     and (d) private identifier string literals passed alongside an owner receiver —
    #     while excluding declared owner private fields (covered by R1).
    planted_dynamic = {
        "custom_agents.strands_agent": ast.parse(
            "class UniversalAgent:\n"
            "    def __init__(self):\n"
            "        self._declared_on_owner = 1\n"
        ),
        "custom_agents.agent_host": ast.parse(
            "class AgentProcessHost:\n"
            "    def __init__(self):\n"
            "        self._declared_host_field = 1\n"
        ),
        "custom_agents.sneaky_dynamic": ast.parse(
            "CONST_ATTR = '_from_const'\n"
            "def f(agent, dyn_name):\n"
            "    ok_declared = agent._declared_on_owner\n"
            "    ok_declared_host = agent.protocol1.agent_host._declared_host_field\n"
            "    a = agent._direct_undeclared\n"
            "    b = agent.protocol1.agent_host._host_undeclared\n"
            "    c = getattr(agent, '_lit_get', None)\n"
            "    d = hasattr(agent, CONST_ATTR)\n"
            "    object.__setattr__(agent, '_obj_set', 1)\n"
            "    e = getattr(agent, dyn_name, None)\n"
            "    g = helper(agent, '_passed_str')\n"
            "    return ok_declared, ok_declared_host, a, b, c, d, e, g\n"
        ),
    }
    dyn_names, dyn_sites, dyn_by_mod = _count_dynamic_owner_private_attr_accesses(planted_dynamic)
    assert dyn_by_mod == {"custom_agents.sneaky_dynamic": 7}, (dyn_names, dyn_sites, dyn_by_mod)
    assert dyn_names == 7, (dyn_names, dyn_sites, dyn_by_mod)
    assert dyn_sites == 7, (dyn_names, dyn_sites, dyn_by_mod)


_REMOVED_TASK_MANAGER_FORWARDERS: frozenset[str] = frozenset(
    {
        "_append_objective_event",
        "_build_after_action_report_review",
        "_build_isolated_recovery_problem_statement",
        "_build_objective_success_criteria",
        "_build_plan_step_failure_recovery_context",
        "_build_plan_step_result_summary",
        "_build_recovery_result_summary",
        "_change_objective",
        "_classify_plan_step_failure",
        "_coerce_objective_completion_policy",
        "_coerce_objective_criterion_status",
        "_coerce_objective_horizon",
        "_coerce_objective_priority",
        "_coerce_objective_status",
        "_collect_unresolved_final_review_items",
        "_compact_answer_text",
        "_enqueue_next_plan_step_task",
        "_enqueue_plan_step_task",
        "_ensure_task_plan_link",
        "_export_runtime_state",
        "_get_objective_for_plan_id",
        "_get_objective_record",
        "_get_or_create_after_action_report_batch_for_active_task",
        "_get_task_objective_id_from_context",
        "_get_task_objective_record",
        "_has_unresolved_final_review_items",
        "_mark_recovery_start_action_terminal",
        "_next_runnable_plan_step",
        "_objective_activity_context",
        "_parse_utc_timestamp",
        "_persist_runtime_state",
        "_plan_action_importance",
        "_plan_status_for_progress_state",
        "_record_late_after_action_report_for_archived_task",
        "_record_plan_progress_notice",
        "_related_task_ids_for_plan",
        "_resolve_plan_step_failure_policy",
        "_save_plan",
        "_start_isolated_recovery_for_plan_step_failure",
        "_sync_plan_from_task",
        "activate_plan_execution",
        "begin_after_action_report_completion_window",
        "begin_final_review_if_needed",
        "begin_runtime_batch_lease",
        "block_turn_actions_after",
        "build_after_action_report_batch_review_task",
        "build_turn_action_recovery_brief",
        "close_after_action_report_batch_collection_for_review",
        "complete_runtime_batch_lease",
        "count_pending_after_action_report_reviews_for_batch",
        "create_objective",
        "create_turn_action_batch",
        "due_turn_action_retry_records",
        "find_runtime_mailbox_event_by_idempotency",
        "get_active_runtime_lease",
        "get_after_action_report_review",
        "get_after_action_report_review_by_report_id",
        "get_objective",
        "get_plan",
        "get_plan_actions",
        "get_plan_objective_id",
        "get_plan_step_task_link",
        "get_recovery_link",
        "get_stored_runtime_team_id",
        "get_task_objective_id",
        "get_task_plan_id",
        "get_turn_action_batch",
        "get_turn_action_record",
        "get_user_owned_objective",
        "interrupt_runtime_batch_lease",
        "is_final_review_pending",
        "is_isolated_recovery_task",
        "is_plan_execution_root_active",
        "is_plan_step_task",
        "link_heartbeat_to_objective",
        "link_schedule_to_objective",
        "list_after_action_report_reviews",
        "list_deferred_runtime_event_root_ids",
        "list_deferred_runtime_events",
        "list_objectives",
        "list_turn_action_records",
        "list_user_owned_objectives",
        "mark_after_action_report_batch_scheduled",
        "mark_runtime_event_status",
        "mark_stale_dispatching_turn_actions",
        "mark_stale_runtime_leases",
        "mark_turn_action_batch_status",
        "mark_turn_action_record",
        "merge_plan_step_result_and_continue",
        "merge_recovery_result_and_resume_original",
        "objective_id_for_task_end",
        "project_task_state_after_batch",
        "prune_runtime_mailbox_events",
        "record_after_action_report",
        "record_plan_action",
        "record_runtime_mailbox_event",
        "render_objective_markdown",
        "resolve_after_action_report_review",
        "resolve_root_task_id",
        "restore_runtime_snapshot_rows",
        "restore_runtime_state",
        "restore_runtime_state_for_owner_ids",
        "restore_runtime_state_for_role_takeover",
        "review_objective_after_task_terminal",
        "set_custody_lost_listener",
        "set_recovery_checkpoint_schedule_id",
        "start_isolated_recovery_task",
        "try_transition_task_state",
        "update_objective_progress",
        "update_objective_status",
        "update_runtime_batch_lease",
    }
)

_TASK_MANAGER_RECEIVER_NAMES: frozenset[str] = frozenset(
    {
        "self",
        "TaskManager",
        "task_manager",
        "manager",
        "mgr",
        "tm",
        "tasks",
        "host",
        "self.task_manager",
        "agent.task_manager",
        "self._task_manager",
        "self.manager",
        "worker.task_manager",
        "lead.task_manager",
        "owner.task_manager",
        "fake_tm",
    }
)

_TASK_MANAGER_COORDINATOR_SUFFIXES: tuple[str, ...] = (
    "plan_coordinator",
    "runtime_operations_coordinator",
    "objective_coordinator",
    "after_action_report_coordinator",
    "runtime_snapshot_coordinator",
)


def _matches_forwarder_receiver(recv: str, receiver_names: frozenset[str]) -> bool:
    return recv in receiver_names or (
        "task_manager" in receiver_names and recv.endswith(".task_manager")
    )


def _find_removed_forwarder_prod_violations(
    tree: ast.AST,
    rel_path: str,
    removed_names: frozenset[str],
    receiver_names: frozenset[str],
) -> list[str]:
    """Flag removed forwarder attribute reads or getattr/hasattr/setattr lookups in production code."""
    own_class_methods: dict[int, set[str]] = {}
    for cls_node in ast.walk(tree):
        if isinstance(cls_node, ast.ClassDef) and cls_node.name not in {"UniversalAgent", "TaskManager"}:
            defined = {
                item.name
                for item in cls_node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if defined & removed_names:
                for child in ast.walk(cls_node):
                    own_class_methods[id(child)] = defined

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in removed_names:
            recv = ast.unparse(node.value)
            if recv.endswith(_TASK_MANAGER_COORDINATOR_SUFFIXES):
                continue
            if recv == "self" and node.attr in own_class_methods.get(id(node), ()):
                continue
            if _matches_forwarder_receiver(recv, receiver_names):
                violations.append(f"{rel_path}:{node.lineno} accesses removed forwarder {recv}.{node.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "hasattr", "setattr"}
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in removed_names
        ):
            recv = ast.unparse(node.args[0])
            if recv.endswith(_TASK_MANAGER_COORDINATOR_SUFFIXES):
                continue
            if recv == "self" and node.args[1].value in own_class_methods.get(id(node), ()):
                continue
            if _matches_forwarder_receiver(recv, receiver_names):
                violations.append(
                    f"{rel_path}:{node.lineno} {node.func.id}({recv}, {node.args[1].value!r}) references removed forwarder"
                )
    return violations


_TEST_FAKE_CONSTRUCTOR_NAMES: frozenset[str] = frozenset(
    {
        "SimpleNamespace",
        "Mock",
        "MagicMock",
        "AsyncMock",
    }
)


def _is_test_fake_constructor_call(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        name = node.func.id
    elif isinstance(node.func, ast.Attribute):
        name = node.func.attr
    else:
        return None
    if name in _TEST_FAKE_CONSTRUCTOR_NAMES or name.startswith("stand_in"):
        return name
    return None


def _compile_forwarder_prefilter(removed_names: frozenset[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(re.escape(name) for name in sorted(removed_names)) + r")\b")


def _kw_bool_literal(call: ast.Call, kw_name: str) -> bool | None:
    for kw in call.keywords:
        if kw.arg == kw_name and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            return kw.value.value
    return None


def _find_removed_forwarder_test_plain_assignments(
    tree: ast.AST,
    rel_path: str,
    removed_names: frozenset[str],
    receiver_names: frozenset[str],
    *,
    check_fake_kwargs: bool = False,
    fake_class_tokens: tuple[str, ...] = (),
) -> list[str]:
    """Flag plain assignments, object.__setattr__, raising=False/create=True patches, fake kwargs, and fake stub methods."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and fake_class_tokens:
            if any(token in node.name for token in fake_class_tokens):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in removed_names:
                        violations.append(
                            f"{rel_path}:{item.lineno} class {node.name} defines dead stub method {item.name}"
                        )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr in removed_names:
                    recv = ast.unparse(target.value)
                    if recv.endswith(_TASK_MANAGER_COORDINATOR_SUFFIXES):
                        continue
                    if _matches_forwarder_receiver(recv, receiver_names):
                        violations.append(f"{rel_path}:{node.lineno} assigns removed forwarder {recv}.{target.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "__setattr__"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in removed_names
        ):
            recv = ast.unparse(node.args[0])
            if _matches_forwarder_receiver(recv, receiver_names):
                violations.append(
                    f"{rel_path}:{node.lineno} object.__setattr__({recv}, {node.args[1].value!r}, ...) patches removed forwarder"
                )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setattr"
            and _kw_bool_literal(node, "raising") is False
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in removed_names
        ):
            recv = ast.unparse(node.args[0])
            if not recv.endswith(_TASK_MANAGER_COORDINATOR_SUFFIXES) and _matches_forwarder_receiver(
                recv, receiver_names
            ):
                violations.append(
                    f"{rel_path}:{node.lineno} monkeypatch.setattr({recv}, {node.args[1].value!r}, ..., raising=False) patches removed forwarder"
                )
        elif (
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "object")
                or (isinstance(node.func, ast.Name) and node.func.id == "patch")
            )
            and _kw_bool_literal(node, "create") is True
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in removed_names
        ):
            recv = ast.unparse(node.args[0])
            if not recv.endswith(_TASK_MANAGER_COORDINATOR_SUFFIXES) and _matches_forwarder_receiver(
                recv, receiver_names
            ):
                violations.append(
                    f"{rel_path}:{node.lineno} patch.object({recv}, {node.args[1].value!r}, create=True) patches removed forwarder"
                )
        elif check_fake_kwargs and isinstance(node, ast.Call):
            ctor = _is_test_fake_constructor_call(node)
            if ctor is not None:
                for kw in node.keywords:
                    if kw.arg and kw.arg in removed_names:
                        violations.append(
                            f"{rel_path}:{node.lineno} {ctor}({kw.arg}=...) stubs removed forwarder"
                        )
    return violations


def test_removed_task_manager_forwarders_are_not_referenced() -> None:
    """Removed TaskManager collaborator forwarders stay deleted and unreferenced across prod and test assignments."""
    assert _REMOVED_TASK_MANAGER_FORWARDERS, "removed forwarder list must not be empty"
    tm_path = REPO_ROOT / "custom_agents/task_manager.py"
    tm_tree = _parsed_ast(tm_path)
    tm_cls = next(
        (n for n in tm_tree.body if isinstance(n, ast.ClassDef) and n.name == "TaskManager"),
        None,
    )
    assert tm_cls is not None, "TaskManager class not found"
    current_methods = {
        n.name for n in tm_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    reintroduced = sorted(current_methods & _REMOVED_TASK_MANAGER_FORWARDERS)
    assert not reintroduced, f"Removed TaskManager forwarders reintroduced: {reintroduced}"

    # Host mixins and Protocols must not keep stale declarations for removed TaskManager forwarders.
    stale_host_decls: list[str] = []
    for rel_host, host_cls_name in (
        ("custom_agents/task_manager_terminalization.py", "TaskManagerTerminalizationMixin"),
        ("custom_agents/task_manager_runtime_control.py", "TaskManagerRuntimeControlMixin"),
        ("custom_agents/task_human_interaction_blockers.py", "TaskHumanInteractionBlockerHost"),
    ):
        host_tree = _parsed_ast(REPO_ROOT / rel_host)
        host_cls = next(
            (n for n in host_tree.body if isinstance(n, ast.ClassDef) and n.name == host_cls_name),
            None,
        )
        assert host_cls is not None, f"{host_cls_name} not found in {rel_host}"
        for stmt in host_cls.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in _REMOVED_TASK_MANAGER_FORWARDERS:
                stale_host_decls.append(f"{rel_host}:{stmt.lineno} declares removed method {stmt.name}")
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id in _REMOVED_TASK_MANAGER_FORWARDERS
            ):
                stale_host_decls.append(f"{rel_host}:{stmt.lineno} annotates removed attribute {stmt.target.id}")
    assert not stale_host_decls, "Stale TaskManager forwarder declarations on host types:\n" + "\n".join(
        stale_host_decls
    )

    tm_prefilter = _compile_forwarder_prefilter(_REMOVED_TASK_MANAGER_FORWARDERS)
    prod_violations: list[str] = []
    for path in sorted(_production_module_map().values()):
        if not tm_prefilter.search(path.read_text(encoding="utf-8")):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        prod_violations.extend(
            _find_removed_forwarder_prod_violations(
                _parsed_ast(path), rel, _REMOVED_TASK_MANAGER_FORWARDERS, _TASK_MANAGER_RECEIVER_NAMES
            )
        )
    assert not prod_violations, "Removed TaskManager forwarders referenced in production:\n" + "\n".join(prod_violations)

    test_violations: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if not tm_prefilter.search(path.read_text(encoding="utf-8")):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        test_violations.extend(
            _find_removed_forwarder_test_plain_assignments(
                _parsed_ast(path),
                rel,
                _REMOVED_TASK_MANAGER_FORWARDERS,
                _TASK_MANAGER_RECEIVER_NAMES,
                fake_class_tokens=("TaskManager",),
            )
        )
    assert not test_violations, "Removed TaskManager forwarders assigned on TaskManager handles in tests:\n" + "\n".join(
        test_violations
    )


_REMOVED_UNIVERSAL_AGENT_FORWARDERS: frozenset[str] = frozenset(
    {
        "_announce_execution_state",
        "_attempted_subtask_timeout_thresholds",
        "_build_shared_work_context",
        "_build_turn_summary",
        "_cancel_task_tree_locally",
        "_clear_active_execution_context",
        "_comms_message_from_turn_action",
        "_complete_local_task_finalization_after_dispatch",
        "_create_subtask_request",
        "_discard_runtime_state_for_team_change",
        "_enqueue_fired_scheduled_task",
        "_enqueue_heartbeat_items",
        "_execute_turn_action_record",
        "_execute_turn_action_with_recovery",
        "_execute_turn_decision_outbox",
        "_fail_recovered_executing_task",
        "_fail_subtask_and_reconcile_parent",
        "_format_subtask_timeout_threshold",
        "_format_tool_count_summary",
        "_handle_task_query_message",
        "_handle_task_response",
        "_handle_tool_setup_result",
        "_is_heartbeat_launcher",
        "_model_failover_retry_strategy_config",
        "_next_due_subtask_timeout_threshold",
        "_notify_user_delegated_work_started",
        "_parse_runtime_pause_decision",
        "_parsed_comms_routing_snapshot",
        "_prepare_local_task_finalization_before_dispatch",
        "_probe_live_named_agent_type",
        "_probe_subtask_task_status",
        "_provider_overload_error_summary",
        "_record_delegation_subtask_abort",
        "_record_model_invocation_success",
        "_record_subtask_timeout_probe",
        "_recover_stalled_subtasks",
        "_refresh_shared_work_count",
        "_request_subtask_stop",
        "_resolve_control_target_task_info",
        "_resolve_manager_identity",
        "_schedule_turn_action_recovery",
        "_scheduler_loop",
        "_send_control_status_response",
        "_send_task_cancel_response",
        "_set_active_execution_context",
        "_should_fail_stale_executing_recovery",
        "_stop_task_execution",
        "_subtask_timeout_probe_summary",
        "_task_request_transport_copy",
        "_task_response_history_transport_copy",
        "_task_status_extends_subtask_wait",
        "_turn_action_retry_delay_seconds",
        "_turn_decision_from_comms_message",
        "_turn_decision_from_structured_output",
        "_verify_delegation_target",
        "refresh_runtime_llm_selection",
    }
)

_UNIVERSAL_AGENT_RECEIVER_NAMES: frozenset[str] = frozenset(
    {
        "self",
        "agent",
        "lead",
        "worker",
        "owner",
        "requester",
        "runtime",
        "host",
        "subject",
        "replacement",
        "UniversalAgent",
    }
)


def test_removed_universal_agent_forwarders_are_not_referenced() -> None:
    """Removed UniversalAgent runtime forwarders stay deleted and unreferenced across prod and test assignments."""
    assert _REMOVED_UNIVERSAL_AGENT_FORWARDERS, "removed UniversalAgent forwarder list must not be empty"
    ua_path = REPO_ROOT / "custom_agents/strands_agent.py"
    ua_tree = _parsed_ast(ua_path)
    ua_cls = next(
        (n for n in ua_tree.body if isinstance(n, ast.ClassDef) and n.name == "UniversalAgent"),
        None,
    )
    assert ua_cls is not None, "UniversalAgent class not found"
    current_methods = {
        n.name for n in ua_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    reintroduced = sorted(current_methods & _REMOVED_UNIVERSAL_AGENT_FORWARDERS)
    assert not reintroduced, f"Removed UniversalAgent forwarders reintroduced: {reintroduced}"

    ua_prefilter = _compile_forwarder_prefilter(_REMOVED_UNIVERSAL_AGENT_FORWARDERS)
    prod_violations: list[str] = []
    for path in sorted(_production_module_map().values()):
        if not ua_prefilter.search(path.read_text(encoding="utf-8")):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        prod_violations.extend(
            _find_removed_forwarder_prod_violations(
                _parsed_ast(path), rel, _REMOVED_UNIVERSAL_AGENT_FORWARDERS, _UNIVERSAL_AGENT_RECEIVER_NAMES
            )
        )
    assert not prod_violations, "Removed UniversalAgent forwarders referenced in production:\n" + "\n".join(
        prod_violations
    )

    test_violations: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if not ua_prefilter.search(path.read_text(encoding="utf-8")):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        test_violations.extend(
            _find_removed_forwarder_test_plain_assignments(
                _parsed_ast(path),
                rel,
                _REMOVED_UNIVERSAL_AGENT_FORWARDERS,
                _UNIVERSAL_AGENT_RECEIVER_NAMES,
                check_fake_kwargs=True,
                fake_class_tokens=("Agent", "Lead", "Worker"),
            )
        )
    assert not test_violations, "Removed UniversalAgent forwarders assigned on agent handles in tests:\n" + "\n".join(
        test_violations
    )


# ---------------------------------------------------------------------------
# Phase 3A: ua_kernel/agent_roles Protocol AST guard & removed private-name guard
# ---------------------------------------------------------------------------

_MAX_UA_KERNEL_ROLE_PROTOCOL_MEMBERS = 10
_REQUIRED_UA_KERNEL_AGENT_ROLE_PROTOCOLS: frozenset[str] = frozenset(
    {
        "AgentIdentity",
        "AgentSettingsView",
        "AgentStores",
        "PendingWorkState",
        "TurnExecutionState",
        "StrandsRuntimeParts",
        "Protocol1Collaborators",
        "ScheduleSettingsView",
        "TaskLookup",
        "TaskQueueStats",
        "TaskStatePredicates",
        "TaskCommands",
        "TaskPlanLinks",
        "TaskLifecycleCallbacks",
        "HostRuntime",
    }
)


def _is_protocol_base_expr(base: ast.expr) -> bool:
    rendered = ast.unparse(base)
    return (
        rendered in {"Protocol", "Generic"}
        or rendered.endswith((".Protocol", ".Generic"))
        or rendered.startswith(("Protocol[", "typing.Protocol[", "Generic[", "typing.Generic["))
    )


def _is_protocol_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        rendered = ast.unparse(base)
        if rendered == "Protocol" or rendered.endswith(".Protocol") or rendered.startswith(("Protocol[", "typing.Protocol[")):
            return True
    return False


def _direct_class_member_names(cls_node: ast.ClassDef) -> list[tuple[str, int]]:
    members: list[tuple[str, int]] = []
    seen: set[str] = set()

    def _add(name: str, lineno: int) -> None:
        if name not in seen:
            seen.add(name)
            members.append((name, lineno))

    def _collect_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _add(stmt.name, stmt.lineno)
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.AnnAssign)
                        and isinstance(sub.target, ast.Attribute)
                        and isinstance(sub.target.value, ast.Name)
                        and sub.target.value.id == "self"
                    ):
                        _add(sub.target.attr, sub.lineno)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                _add(stmt.target.id, stmt.lineno)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        _add(target.id, stmt.lineno)
            elif isinstance(stmt, ast.If):
                _collect_stmts(stmt.body)
                _collect_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _collect_stmts(stmt.body)
                for handler in stmt.handlers:
                    _collect_stmts(handler.body)
                _collect_stmts(stmt.orelse)
                _collect_stmts(stmt.finalbody)

    _collect_stmts(cls_node.body)
    return members


def _find_ua_kernel_agent_role_protocol_violations(
    trees_by_rel: dict[str, ast.AST],
) -> list[str]:
    """Enforce <=10 combined members (own + inherited), zero private names, and local-only bases."""
    classes: dict[str, tuple[str, ast.ClassDef]] = {}
    all_class_nodes: list[tuple[str, ast.ClassDef]] = []
    for rel, tree in sorted(trees_by_rel.items()):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                all_class_nodes.append((rel, node))
                classes.setdefault(node.name, (rel, node))

    def _base_class_name(base: ast.expr) -> str | None:
        if isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Name):
            return base.id
        if isinstance(base, ast.Attribute):
            return base.attr
        return None

    def _combined_members(cls_node: ast.ClassDef, visiting: set[int]) -> set[str]:
        node_id = id(cls_node)
        if node_id in visiting:
            return set()
        visiting.add(node_id)
        members = {name for name, _ in _direct_class_member_names(cls_node)}
        for base in cls_node.bases:
            if _is_protocol_base_expr(base):
                continue
            base_name = _base_class_name(base)
            if base_name and base_name in classes:
                members |= _combined_members(classes[base_name][1], visiting)
        visiting.discard(node_id)
        return members

    violations: list[str] = []
    for rel, node in all_class_nodes:
        if not _is_protocol_class(node):
            continue
        for base in node.bases:
            if _is_protocol_base_expr(base):
                continue
            base_name = _base_class_name(base)
            if not base_name or base_name not in classes:
                violations.append(
                    f"{rel}:{node.lineno} Protocol {node.name} inherits external or unresolved base {ast.unparse(base)!r}"
                )
        for member_name, lineno in _direct_class_member_names(node):
            if member_name.startswith("_") and not member_name.startswith("__"):
                violations.append(
                    f"{rel}:{lineno} Protocol {node.name}.{member_name} uses a leading-underscore private name"
                )
        combined = _combined_members(node, set())
        if len(combined) > _MAX_UA_KERNEL_ROLE_PROTOCOL_MEMBERS:
            violations.append(
                f"{rel}:{node.lineno} Protocol {node.name} has {len(combined)} combined members "
                f"(max {_MAX_UA_KERNEL_ROLE_PROTOCOL_MEMBERS}): {sorted(combined)}"
            )
    return violations


def test_ua_kernel_agent_role_protocols_stay_narrow_and_public() -> None:
    """Every Protocol under ua_kernel/agent_roles/ has <=10 combined members and zero private names."""
    role_dir = REPO_ROOT / "ua_kernel" / "agent_roles"
    assert role_dir.is_dir(), "ua_kernel/agent_roles/ package missing"
    trees_by_rel = {
        path.relative_to(REPO_ROOT).as_posix(): _parsed_ast(path)
        for path in sorted(role_dir.rglob("*.py"))
    }
    defined_protocols = {
        node.name
        for tree in trees_by_rel.values()
        for node in tree.body
        if isinstance(node, ast.ClassDef) and _is_protocol_class(node)
    }
    missing = sorted(_REQUIRED_UA_KERNEL_AGENT_ROLE_PROTOCOLS - defined_protocols)
    assert not missing, f"Required ua_kernel/agent_roles Protocol(s) missing: {missing}"
    violations = _find_ua_kernel_agent_role_protocol_violations(trees_by_rel)
    assert violations == [], "ua_kernel/agent_roles Protocol violation(s):\n" + "\n".join(violations)


# Full Phase 3A catalog of 122 distinct private names being replaced across
# UniversalAgent (107), TaskManager (9), AgentProcessHost (4), and dynamically
# attached Protocol 1 attributes (_agent_host, _protocol1_work_bridge,
# _protocol1_custody_coordinator).
_PHASE3A_ALL_PRIVATE_NAMES: frozenset[str] = frozenset(
    {
        "_adopt_agent_id",
        "_agent_host",
        "_agent_id_by_name",
        "_agent_row_prune_after",
        "_agent_state_store",
        "_ambiguous_team_names",
        "_apply_task_processing_result",
        "_archived_lineage_ids",
        "_build_history_entry",
        "_build_team_routing_prompt_context",
        "_can_continue_pending_work",
        "_check_and_process_next_task",
        "_check_queue_backlog_warning",
        "_configure_model",
        "_configure_model_for_profile",
        "_configured_model_id",
        "_configured_model_provider",
        "_consume_stop_reason",
        "_consumed_task_steering_ids",
        "_context_debug_dump_plugin",
        "_context_engine",
        "_continue_pending_work",
        "_conversation_artifact_offloader",
        "_conversation_compactor",
        "_conversation_store",
        "_conversation_summary_generator",
        "_create_strands_agent",
        "_custody_release",
        "_db_path",
        "_decided_access_check_after",
        "_dispatch_deferred_envelope",
        "_drain_due_turn_action_outbox",
        "_drain_started",
        "_ensure_nats_transport_adapter",
        "_ensure_request_timezone",
        "_ensure_schedule_store",
        "_execution_lanes",
        "_execution_scope",
        "_finalize_conversation_turn",
        "_get_top_level_task_id",
        "_handle_after_action_report",
        "_handle_secure_credential_collection_result",
        "_handle_task_request",
        "_interrupted_turn_sessions",
        "_joined",
        "_knowledge_repository",
        "_lead_steering_coordinator",
        "_lease_loss_wind_down",
        "_liveness_observation",
        "_local_team_runtime",
        "_logger",
        "_mcp_server_failures",
        "_memory_review_store",
        "_new_strands_parts",
        "_notify_context_after_turn",
        "_on_host_loop",
        "_orphaned_work_check_after",
        "_orphaned_work_takeovers",
        "_owned_tasks",
        "_parallel_lanes",
        "_parse_iso_timestamp",
        "_pending_interrupt_responses",
        "_pending_proactive_task_steering",
        "_pending_work_failures",
        "_pending_work_requested",
        "_pending_work_retry",
        "_pending_work_task",
        "_pending_work_timers",
        "_persistent_model_capabilities",
        "_person_models",
        "_pinned_memory_repository",
        "_pool_draining",
        "_pool_missing_consumers_in_row",
        "_pool_rate_limited_types",
        "_pool_refusals_in_row",
        "_pool_wait_started_at",
        "_processed_task_steering_ids",
        "_protocol1_custody_coordinator",
        "_protocol1_work_bridge",
        "_provider_cooldown",
        "_provider_cooldown_until",
        "_queue_pressure_notifications",
        "_rebuild_runtime_llm_components",
        "_recovery_retry_deadline_seconds",
        "_refresh_self_agent_state",
        "_refresh_skills_plugins",
        "_report_record_state",
        "_resolved_context_window_tokens",
        "_resolved_max_tool_calls_per_task",
        "_resume_interrupted_task_turn",
        "_resume_parent_task_if_ready",
        "_running_turns",
        "_runtime_coordinator",
        "_runtime_loop",
        "_runtime_resume_directive",
        "_schedule_after_action_report_batch_review",
        "_schedule_provider_cooldown_retry",
        "_schedule_store",
        "_scheduler_wake",
        "_send_task_error_response",
        "_should_exit",
        "_skill_catalog_runtime_state",
        "_skills_fingerprint",
        "_start_parallel_lanes",
        "_started_at",
        "_stop",
        "_stop_reasons_by_task_id",
        "_stop_reply_owner_counts",
        "_strands_agent",
        "_strands_generation",
        "_strands_model",
        "_strands_parts",
        "_take_main_slot",
        "_task_archive_callbacks",
        "_task_custody_confirmed_callbacks",
        "_untracked_subtask_warnings",
        "_worker_hold_registry",
        "_worker_launch",
        "_worker_pool_snapshot",
        "_worker_ready",
    }
)

# All 122 Phase 3A private names have been migrated and are permanently banned.
_FROZEN_PENDING_MIGRATION_PRIVATE_NAMES: frozenset[str] = frozenset()

# Exact shrink-only (rel_path, receiver_or_kind, name) allowlist for unrelated non-self
# references or domain string constants sharing generic private names (C07, C08).
# receiver_or_kind is the unparsed receiver expression for attribute accesses, "<str>" for
# string constants (exact or dotted suffix), or "<kwarg>" for constructor/patch.multiple kwargs.
_FROZEN_UNRELATED_PRIVATE_NAME_USES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("assistant_gateway/gateway.py", "<str>", "_joined"),
        ("custom_agents/pending_report_runtime.py", "<str>", "_started_at"),
        ("custom_agents/protocol1_work.py", "<str>", "_logger"),
        ("storage/task_records.py", "instance", "_logger"),
        ("storage/objective_repository.py", "<str>", "_db_path"),
        ("team_services/custody.py", "self", "_schedule_store"),
        ("team_services/objectives.py", "self", "_schedule_store"),
        ("team_services/person_standing.py", "self", "_schedule_store"),
        ("team_services/tasks.py", "self", "_schedule_store"),
        ("team_services/team_view.py", "self", "_schedule_store"),
        ("tests/live_protocol1_work_support.py", "handle", "_stop"),
        ("tests/scheduled_run_support.py", "store._repository", "_db_path"),
        ("tests/test_conversation_attachments.py", "store", "_db_path"),
        ("tests/test_conversation_compaction_bounds.py", "store", "_db_path"),
        ("tests/test_focused_conversation_tool.py", "conversation_store", "_db_path"),
        ("tests/test_gateway_authority_tokens.py", "gw_host", "_joined"),
        ("tests/test_gateway_authority_tokens.py", "host_wrapper", "_joined"),
        ("tests/test_gateway_protocol1_work.py", "gmh", "_stop"),
        ("tests/test_gateway_protocol1_work.py", "gw_host", "_joined"),
        ("tests/test_knowledge_curation_schedules.py", "world.manager.stores.schedule_store._repository", "_db_path"),
        ("tests/test_phase4_foundation_defects.py", "<kwarg>", "_joined"),
        ("tests/test_phase4_foundation_defects.py", "<str>", "_joined"),
        ("tests/test_phase4_foundation_defects.py", "fake_message_host", "_joined"),
        ("tests/test_phase4_ledger_facts_and_questions.py", "br", "_logger"),
        ("tests/test_phase4_ledger_facts_and_questions.py", "bridge", "_logger"),
        ("tests/test_phase4_work_digest_and_intent.py", "br", "_logger"),
        ("tests/test_phase4_work_ledger_and_labels.py", "bridge", "_logger"),
        ("tests/test_phase4_worker_mediation.py", "bridge", "_logger"),
        ("tests/test_step7a_gateway_team_view.py", "mh", "_stop"),
        ("tests/test_step7b_protocol1_handbacks_and_redispatch.py", "env['custody_svc']", "_schedule_store"),
        ("tests/test_step7b_team_services_withdrawal_and_custody_decide.py", "ops", "_started_at"),
        ("tests/test_step8_objectives_operations.py", "env['obj_ops']", "_logger"),
        ("tests/test_step8_objectives_operations.py", "ops", "_logger"),
        ("tests/test_step8_tasks_progress_probe_steer.py", "ops", "_logger"),
    }
)

_PHASE3A_OWNING_AND_MIXIN_CLASSES: frozenset[str] = frozenset(
    {
        "UniversalAgent",
        "TaskManager",
        "AgentProcessHost",
        "TaskManagerRuntimeControlMixin",
        "TaskManagerTerminalizationMixin",
        "TaskHumanInteractionBlockerHost",
    }
)

# Only generic private names legitimately owned by unrelated classes qualify for the
# self/cls exemption outside owning classes (C13). Agent-specific names are flagged on
# self/cls and as method definitions in ANY class, including test fakes.
_GENERIC_SELF_EXEMPT_PRIVATE_NAMES: frozenset[str] = frozenset(
    {
        "_logger",
        "_stop",
        "_joined",
        "_started_at",
        "_db_path",
    }
)


def _matched_removed_string_name(value: str, removed_names: frozenset[str]) -> str | None:
    """Return the removed name if ``value`` equals it or ends with ``.<name>`` (C07)."""
    if value in removed_names:
        return value
    if "." in value:
        suffix = value.rsplit(".", 1)[-1]
        if suffix in removed_names:
            return suffix
    return None


def _find_removed_agent_context_private_name_violations(
    tree: ast.AST,
    rel_path: str,
    removed_names: frozenset[str],
    *,
    allowed_entries: frozenset[tuple[str, str, str]] = frozenset(),
    seen_allowed: set[tuple[str, str, str]] | None = None,
) -> list[str]:
    """Flag removed agent/manager/host private names across attributes, strings, and kwargs (C01, C07, C08).

    Exempts ``self.<name>`` and ``cls.<name>`` inside unrelated classes (classes not in
    ``_PHASE3A_OWNING_AND_MIXIN_CLASSES``) while still flagging every non-self receiver,
    every string constant matching ``name`` or ``*.<name>`` (tuples, dict keys, dotted patch
    targets, getattr/hasattr/setattr/delattr), and fake-constructor/patch.multiple kwargs.
    """
    if not removed_names:
        return []
    violations: list[str] = []

    def _record(receiver_or_kind: str, name: str, lineno: int, detail: str) -> None:
        key = (rel_path, receiver_or_kind, name)
        if key in allowed_entries:
            if seen_allowed is not None:
                seen_allowed.add(key)
            return
        violations.append(f"{rel_path}:{lineno} {detail}")

    def _iter_target_names(target: ast.AST) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            out: list[str] = []
            for elt in target.elts:
                out.extend(_iter_target_names(elt))
            return out
        return []

    def _is_generic_exempt(name: str, cls_name: str | None) -> bool:
        return (
            cls_name is not None
            and cls_name not in _PHASE3A_OWNING_AND_MIXIN_CLASSES
            and name in _GENERIC_SELF_EXEMPT_PRIVATE_NAMES
        )

    def _visit(node: ast.AST, enclosing_class: str | None, in_class_body: bool = False) -> None:
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                _visit(child, node.name, True)
            for dec in node.decorator_list:
                _visit(dec, enclosing_class, False)
            for base in node.bases:
                _visit(base, enclosing_class, False)
            for kw in node.keywords:
                _visit(kw, enclosing_class, False)
            return

        # Skip module/class/function docstrings so prose notes do not count as runtime references.
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                in_class_body
                and enclosing_class is not None
                and node.name in removed_names
                and not _is_generic_exempt(node.name, enclosing_class)
            ):
                _record(
                    f"class:{enclosing_class}",
                    node.name,
                    node.lineno,
                    f"class {enclosing_class} defines removed method {node.name}",
                )
            for child in ast.iter_child_nodes(node):
                _visit(child, enclosing_class, False)
            return

        if in_class_body and enclosing_class is not None:
            class_targets: list[ast.AST] = []
            if isinstance(node, ast.Assign):
                class_targets = list(node.targets)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                class_targets = [node.target]
            for target in class_targets:
                for target_name in _iter_target_names(target):
                    if target_name in removed_names and not _is_generic_exempt(target_name, enclosing_class):
                        _record(
                            f"class:{enclosing_class}",
                            target_name,
                            node.lineno,
                            f"class {enclosing_class} defines removed field {target_name}",
                        )

        if isinstance(node, ast.Attribute) and node.attr in removed_names:
            recv = ast.unparse(node.value)
            if recv in {"self", "cls"} and _is_generic_exempt(node.attr, enclosing_class):
                pass
            else:
                _record(recv, node.attr, node.lineno, f"accesses removed private attribute {recv}.{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            matched = _matched_removed_string_name(node.value, removed_names)
            if matched is not None:
                _record("<str>", matched, node.lineno, f"string constant {node.value!r} references removed private name {matched}")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and kw.arg in removed_names:
                    _record(
                        "<kwarg>",
                        kw.arg,
                        node.lineno,
                        f"call keyword {kw.arg}=... passes removed private name",
                    )

        for child in ast.iter_child_nodes(node):
            _visit(child, enclosing_class, False)

    _visit(tree, None, False)
    return violations


def test_removed_agent_context_private_names_are_not_referenced() -> None:
    """Removed Phase 3A private names stay unreferenced across prod and tests (C01, C07, C08)."""
    assert _FROZEN_PENDING_MIGRATION_PRIVATE_NAMES <= _PHASE3A_ALL_PRIVATE_NAMES
    removed_names = _PHASE3A_ALL_PRIVATE_NAMES - _FROZEN_PENDING_MIGRATION_PRIVATE_NAMES
    if not removed_names:
        assert _FROZEN_UNRELATED_PRIVATE_NAME_USES == frozenset()
        return

    prefilter = _compile_forwarder_prefilter(removed_names)
    violations: list[str] = []
    seen_allowed: set[tuple[str, str, str]] = set()
    scan_paths = sorted(
        set(_production_module_map().values())
        | set((REPO_ROOT / "tests").rglob("*.py"))
        | set((REPO_ROOT / "scripts").rglob("*.py"))
    )
    for path in scan_paths:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "tests/test_runtime_architecture_boundaries.py":
            continue
        if not prefilter.search(path.read_text(encoding="utf-8")):
            continue
        violations.extend(
            _find_removed_agent_context_private_name_violations(
                _parsed_ast(path),
                rel,
                removed_names,
                allowed_entries=_FROZEN_UNRELATED_PRIVATE_NAME_USES,
                seen_allowed=seen_allowed,
            )
        )
    assert not violations, "Removed agent-context private name(s) still referenced:\n" + "\n".join(
        violations
    )
    stale = sorted(_FROZEN_UNRELATED_PRIVATE_NAME_USES - seen_allowed)
    assert not stale, f"Stale _FROZEN_UNRELATED_PRIVATE_NAME_USES entries — remove: {stale}"


# ---------------------------------------------------------------------------
# Phase 3B: Cross-layer port Protocol AST guard, layer-order ratchet,
# TYPE_CHECKING guard, dynamic-import guard, and runtime_wiring isolation
# ---------------------------------------------------------------------------

_MAX_UA_KERNEL_PORT_PROTOCOL_MEMBERS = 10
_WIRED_OPERATOR_SCRIPTS: tuple[str, ...] = (
    "scripts.capture_postgres_schema",
    "scripts.check_skill_tool_names",
    "scripts.export_gateway_transcript_contract",
    "scripts.export_knowledge",
    "scripts.export_team_transfer_schemas",
    "scripts.launch_agent_type",
    "scripts.measure_tool_context",
    "scripts.measure_turn_decision_schemas",
    "scripts.migrate_legacy_single_user_owner",
    "scripts.reset_agent_storage",
    "scripts.retire_runtime_snapshots",
    "scripts.upgrade_local_schedules",
    "scripts.validate_agent_catalog",
    "scripts.verify_runtime_install",
)
_ALLOWED_RUNTIME_WIRING_IMPORTERS: frozenset[str] = frozenset(
    {
        "assistant_cli",
        "docker.launch_headless",
        "docker.run_bundle",
        "mcp.skills_mcp",
        "strands_main",
        *_WIRED_OPERATOR_SCRIPTS,
    }
)
_FROZEN_LIBRARY_DYNAMIC_IMPORT_SITES: frozenset[tuple[str, str]] = frozenset(
    {
        ("assistant_gateway/interactive_apps/__init__.py", "import_module"),
        ("assistant_gateway/interactive_apps/builtin_registry.py", "import_module"),
        ("custom_agents/agent_result_transformers.py", "import_module"),
        ("custom_agents/litellm_runtime.py", "import_module"),
        ("custom_messages/schema.py", "import_module"),
        ("storage/__init__.py", "import_module"),
    }
)
_DYNAMIC_IMPORT_TARGET_FUNCS: frozenset[str] = frozenset(
    {
        "import_module",
        "__import__",
        "spec_from_file_location",
        "module_from_spec",
        "run_module",
        "run_path",
        "resolve_name",
    }
)
_DYNAMIC_IMPORT_TARGET_MODULES: frozenset[str] = frozenset(
    {
        "importlib",
        "importlib.util",
        "builtins",
        "runpy",
        "pkgutil",
    }
)
# Explicit entry-point -> (prepare_helper, expected_wire_fn, ProcessKind) table (C08, C13, C14, C15).
_REQUIRED_ENTRY_POINT_WIRING: tuple[tuple[str, str, str, str, str], ...] = (
    ("strands_main", "run_with_args", "_prepare_agent_process", "wire_agent_ports", "AGENT"),
    ("assistant_cli", "_run_gateway_services", "_prepare_gateway_process", "wire_gateway_ports", "GATEWAY"),
    ("assistant_cli", "_run_adapter_host_service", "_prepare_adapter_host_process", "wire_adapter_host_ports", "ADAPTER_HOST"),
    ("assistant_cli", "_run_secure_tool_broker_service", "_prepare_broker_process", "wire_broker_ports", "BROKER"),
    ("assistant_cli", "_run_team_services_service", "_prepare_team_services_process", "wire_team_services_ports", "TEAM_SERVICES"),
    ("assistant_cli", "_run_installation_authority_service", "_prepare_authority_process", "wire_authority_ports", "AUTHORITY"),
    ("assistant_cli", "_run_execution_controller_service", "_prepare_execution_controller_process", "wire_execution_controller_ports", "EXECUTION_CONTROLLER"),
    ("assistant_cli", "main", "_prepare_cli_process", "wire_cli_ports", "CLI"),
    ("assistant_cli", "main", "_prepare_team_transfer_process", "wire_team_transfer_ports", "TEAM_TRANSFER"),
    ("docker.launch_headless", "main", "_prepare_launcher_process", "wire_launcher_ports", "LAUNCHER"),
    ("docker.run_bundle", "main", "_prepare_bundle_launcher_process", "wire_launcher_ports", "LAUNCHER"),
    ("mcp.skills_mcp", "main", "_prepare_skills_mcp_process", "wire_mcp_server_ports", "MCP_SERVER"),
    *(
        (script_mod, "main", "_prepare_operator_script_process", "wire_operator_script_ports", "OPERATOR_SCRIPT")
        for script_mod in _WIRED_OPERATOR_SCRIPTS
    ),
)
# Entry module closure seeds per ProcessKind reflecting every module the real process loads (C09, C14, C15).
_PROCESS_KIND_REACHABILITY_SEEDS: dict[str, tuple[str, ...]] = {
    "AGENT": ("strands_main",),
    "GATEWAY": (
        "assistant_gateway.gateway",
        "assistant_gateway.bootstrap",
        "assistant_gateway.interactive_apps",
        "assistant_gateway.onboarding_web.server",
    ),
    "ADAPTER_HOST": (
        "assistant_gateway.adapter_host",
        "assistant_gateway.adapter_host.composition",
        "runtime_hosting.manifest_rendering",
    ),
    "BROKER": ("secure_tool_broker.service",),
    "TEAM_SERVICES": ("team_services.process",),
    "AUTHORITY": ("installation_authority.process",),
    "EXECUTION_CONTROLLER": ("runtime_hosting.controller_service",),
    "UPGRADE_CHILD": ("instance_upgrades.registry",),
    "TEAM_TRANSFER": ("team_transfer.cli",),
    "MCP_SERVER": ("mcp.skills_mcp",),
    "LAUNCHER": ("docker.launch_headless", "docker.run_bundle", "docker.message_hosts"),
    "CLI": ("assistant_cli",),
    "OPERATOR_SCRIPT": _WIRED_OPERATOR_SCRIPTS,
}
# Standalone scripts/*.py with __main__ verified to reach ZERO PortSlot-declaring modules (C16).
_STANDALONE_SCRIPT_MAIN_ALLOWLIST: dict[str, str] = {
    "scripts.build_user_docs": "Static docs builder; reaches no PortSlot.",
    "scripts.check_knowledge_bundle": "Static knowledge UI bundle manifest check; stdlib only.",
    "scripts.check_mcp_sdk_compat": "MCP SDK compatibility check; reaches no PortSlot.",
    "scripts.check_personal_details": "Repo personal-details linter; stdlib only.",
    "scripts.check_port_types": "Strict mypy runner for ports and wiring; stdlib only.",
    "scripts.check_vendored_rust": "Rust vendor checksum check; stdlib only.",
    "scripts.export_access_record_schemas": "JSON schema exporter for contract models; reaches no PortSlot.",
    "scripts.export_adapter_host_contract": "Contract exporter; reaches no PortSlot.",
    "scripts.export_mcp_schemas": "MCP contract schema exporter; reaches no PortSlot.",
    "scripts.export_message_contract": "Message contract exporter; stdlib/yaml only.",
    "scripts.export_runtime_contract_schemas": "Runtime contract schema exporter; reaches no PortSlot.",
    "scripts.export_runtime_manifest_schemas": "Runtime manifest schema exporter; reaches no PortSlot.",
    "scripts.export_secret_env_docs": "Secret env doc generator; reaches no PortSlot.",
    "scripts.export_xurl_credential": "Local xurl credential converter; reaches no PortSlot.",
    "scripts.generate_gog_command_table": "CLI command table generator; stdlib only.",
    "scripts.generate_internal_credentials": "Internal credential generator; reaches no PortSlot.",
    "scripts.nightly_release": "Release automation script; stdlib only.",
    "scripts.propose_desktop_compatibility": "Release compatibility script; stdlib only.",
    "scripts.release_versions": "Release version helper; stdlib only.",
    "scripts.report_cognitive_complexity": "Complexity reporter; stdlib only.",
    "scripts.retire_memory_plugins": "Standalone SQLite/YAML migration helper; stdlib/yaml only.",
    "scripts.run_tests_in_parallel": "Launcher that shares test files between pytest processes; stdlib only.",
    "scripts.summarize_local_schedule_upgrade": "Upgrade log summarizer; stdlib only.",
    "scripts.summarize_tool_presentation_report": "Benchmark report summarizer; stdlib only.",
    "scripts.sync_hub_cli_skills": "Skill sync helper; stdlib only.",
    "scripts.sync_setup_guide_renderer": "Setup-guide renderer sync; stdlib only.",
    "scripts.sync_work_report_renderer": "Work-report renderer sync; stdlib only.",
    "scripts.template_version": "Template version checker and updater; stdlib only.",
    "scripts.upgrade_schema_fixture": "SQLite schema fixture upgrader; reaches no PortSlot.",
    "scripts.validate_release_tag": "Release tag validator; stdlib only.",
    "scripts.verify_skillspector_smoke": "CI SkillSpector smoke-test verifier and diagnostics printer; stdlib only.",
    "scripts.write_nats_mapping_config": "NATS mapping YAML writer; reaches no PortSlot.",
}
# Standalone __main__ / python -m library children verified to reach ZERO PortSlot-declaring modules (C14).
_STANDALONE_MAIN_MODULE_ALLOWLIST: dict[str, str] = {
    "assistant_gateway.onboarding_web.provider_process": "Isolated provider probe child; reaches no PortSlot.",
    "custom_tools.code_sandbox_exec": "Runs with -I -S in sandbox; stdlib only.",
    "custom_tools.tool_script_runner": "Runs with -I -S in sandbox; stdlib only.",
    "custom_tools.work_report.render_report": "Standalone HTML renderer; reaches no PortSlot.",
    "docker.distrust_compromised_roots": "Image-build stdlib-only CA root verifier.",
    "env_secrets": "CLI env-secret helper; touches only ua_kernel/stdlib.",
    "internal_credentials": "Standalone credential generator; stdlib only.",
    "mcp.noop_mcp": "No-op MCP probe server; touches only mcp_control.sdk_compat.",
    "mcp_control.managed_server": "Managed MCP proxy process; reaches no PortSlot.",
    "model_providers.diagnose": "Standalone provider diagnostics CLI; reaches no PortSlot.",
    "runtime_hosting._ssh_askpass_helper": "SSH_ASKPASS helper script; stdlib only.",
}
# Explicit allowlist for (slot_name, ProcessKind_name) pairs where a module is imported
# transitively by a process kind whose code paths never call that slot, with rationale (C09).
_PORT_SLOT_UNREACHABLE_ALLOWLIST: dict[tuple[str, str], str] = {}
# Explicit shrink-only allowlist for (slot_name, ProcessKind_name) pairs reachable ONLY via
# a bound runtime_wiring adapter's lazy method imports where the process never invokes the
# code path that calls that slot (C71).
_BROKER_TRANSFER_REGISTRY_RATIONALE = (
    "Reached only via _TeamTransferBrokerAdapter.transfer_sections() importing "
    "team_transfer.registry.TRANSFER_SECTIONS to read (name, encrypted) section metadata; "
    "the broker never runs non-credential team-transfer export/import hooks."
)
_AUTHORITY_LAZY_STRANDS_TOOLS_RATIONALE = (
    "Reached only via HydratedAgentDefinition.tools lazy Strands hydration in "
    "custom_agents.agent_catalog; installation_authority.process.catalog_agent_types "
    "reads catalog.agent_types keys only and never hydrates Strands tool callables."
)
_ADAPTER_REACHABLE_PORT_SLOT_ALLOWLIST: dict[tuple[str, str], str] = {
    ("custom_agents.tool_catalog", "AUTHORITY"): _AUTHORITY_LAZY_STRANDS_TOOLS_RATIONALE,
    ("custom_agents.tool_functions_catalog", "AUTHORITY"): _AUTHORITY_LAZY_STRANDS_TOOLS_RATIONALE,
    ("access_control.skill_acquisition", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.agent_requests", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.context_dump_maintenance", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.default_tools_catalog", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.delegation_probe", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.folder_policy", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.pending_work_runtime", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.person_model_bundle", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.protocol1_control_work", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.protocol1_work", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.sandbox_workspace_io", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.schedule_permits_runtime", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.scheduled_run_contexts", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.stale_schedules", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.task_custody", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.task_human_blockers", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.task_state_transitions", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.team_import_review_cleanup", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.tool_call_scope", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.tool_catalog", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.tool_functions_catalog", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.tool_telemetry_capture", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.turn_context", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.turn_loop_dispatch", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.verified_sender_access", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.worker_pool_limits", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.worker_steering_hold", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
    ("custom_agents.workspace_scope", "BROKER"): _BROKER_TRANSFER_REGISTRY_RATIONALE,
}


def _collect_type_checking_imports(tree: ast.AST, *, pkg: str) -> list[str]:
    """Collect project imports inside ``if TYPE_CHECKING:`` blocks."""
    imported: list[str] = []

    def visit(node: ast.AST, *, in_tc: bool = False) -> None:
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
        ):
            for child in node.body:
                visit(child, in_tc=True)
            for child in node.orelse:
                visit(child, in_tc=in_tc)
            return
        if in_tc:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".") if pkg else []
                    up = node.level - 1
                    if up:
                        parts = parts[:-up] if up <= len(parts) else []
                    base = ".".join([*parts, *([base] if base else [])])
                if base:
                    imported.append(base)
                    for alias in node.names:
                        if alias.name != "*":
                            imported.append(f"{base}.{alias.name}")
        for child in ast.iter_child_nodes(node):
            visit(child, in_tc=in_tc)

    visit(tree)
    return imported


def _find_module_level_mutable_state_violations(
    tree: ast.Module,
    rel_path: str,
) -> list[str]:
    """Reject module-level ContextVars, Locks, PortSlot instances, and mutable containers in ua_kernel/ports."""
    violations: list[str] = []
    forbidden_ctors = frozenset(
        {"ContextVar", "Lock", "RLock", "Event", "Semaphore", "PortSlot", "dict", "list", "set"}
    )
    for stmt in tree.body:
        value: ast.expr | None = None
        target_name: str | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name = stmt.targets[0].id
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            value = stmt.value
        if target_name is None or value is None or target_name == "__all__":
            continue
        if isinstance(value, (ast.Dict, ast.List, ast.Set)):
            violations.append(
                f"{rel_path}:{stmt.lineno} module-level mutable container {target_name}"
            )
        elif isinstance(value, ast.Call):
            fn = ast.unparse(value.func).rsplit(".", 1)[-1]
            if fn in forbidden_ctors:
                violations.append(
                    f"{rel_path}:{stmt.lineno} module-level mutable object {target_name} = {fn}(...)"
                )
    return violations


def test_ua_kernel_ports_protocols_stay_narrow_and_public() -> None:
    """Every Protocol in ua_kernel/ports/ has <=10 members, zero private names, zero upward imports, and zero state."""
    ports_dir = REPO_ROOT / "ua_kernel" / "ports"
    assert ports_dir.is_dir(), "ua_kernel/ports/ package missing"
    trees_by_rel = {
        path.relative_to(REPO_ROOT).as_posix(): _parsed_ast(path)
        for path in sorted(ports_dir.rglob("*.py"))
    }
    violations = _find_ua_kernel_agent_role_protocol_violations(trees_by_rel)
    assert violations == [], "ua_kernel/ports Protocol violation(s):\n" + "\n".join(violations)

    state_violations: list[str] = []
    for rel, tree in sorted(trees_by_rel.items()):
        state_violations.extend(_find_module_level_mutable_state_violations(tree, rel))
    port_slot_path = REPO_ROOT / "ua_kernel" / "port_slot.py"
    assert port_slot_path.is_file(), "ua_kernel/port_slot.py missing"
    state_violations.extend(
        _find_module_level_mutable_state_violations(_parsed_ast(port_slot_path), "ua_kernel/port_slot.py")
    )
    assert state_violations == [], "Mutable module state in ua_kernel ports/slot:\n" + "\n".join(
        state_violations
    )

    # Consumer-layer port-Protocol modules obey the same A1 <=10 member & zero-private-name cap.
    consumer_port_protocol_files = (
        "access_control/_ports.py",
        "access_control/execution_control_port.py",
        "access_control/change_service_ports.py",
        "custom_agents/_agent_service_ports.py",
        "custom_agents/_coordination_ports.py",
        "custom_agents/_task_runtime_ports.py",
        "custom_messages/contracts/tool_catalog_view.py",
        "secure_tools/_ports.py",
    )
    consumer_trees = {
        rel: _parsed_ast(REPO_ROOT / rel) for rel in consumer_port_protocol_files
    }
    consumer_violations = _find_ua_kernel_agent_role_protocol_violations(consumer_trees)
    assert consumer_violations == [], "Consumer-layer port Protocol violation(s):\n" + "\n".join(
        consumer_violations
    )

    # C60: Enforce shrink-only lower-layer mutable-state ceiling across ALL ua_kernel/** and custom_messages/**.
    frozen_lower_layer_mutable_state: dict[str, int] = {
        "custom_messages/contracts/access_v2.py": 3,
        "custom_messages/contracts/control_v1.py": 2,
        "custom_messages/endpoints.py": 1,
        "custom_messages/wire/kinds.py": 6,
        "custom_messages/wire/models.py": 1,
        "custom_messages/wire/queues.py": 8,
        "custom_messages/wire/trust.py": 1,
        "ua_kernel/auth_methods.py": 1,
        "ua_kernel/conversation_delivery_states.py": 1,
        "ua_kernel/instance_layout.py": 2,
        "ua_kernel/knowledge/sensitive_content.py": 1,
        "ua_kernel/provider_errors.py": 1,
        "ua_kernel/transfer/titles.py": 3,
    }
    observed_lower_mutable: dict[str, int] = {}
    for pkg in ("ua_kernel", "custom_messages"):
        for path in sorted((REPO_ROOT / pkg).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            hits = _find_module_level_mutable_state_violations(_parsed_ast(path), rel)
            if hits:
                observed_lower_mutable[rel] = len(hits)
    _assert_shrink_only_counts(
        observed_lower_mutable,
        frozen_lower_layer_mutable_state,
        label="lower-layer (ua_kernel/custom_messages) module-level mutable state",
    )

    # C60: Pin every OS-process-exec module to its exact architectural DP layer (no cross-layer moves).
    from tests.layer_order_map import EXPLICIT_MODULE_DP, SINGLE_DP_PACKAGE_MAP

    pinned_os_exec_dps: dict[str, str] = {
        "access_control.cedar": "DP5",
        "assistant_gateway.interactive_apps.photon": "DP1",
        "assistant_gateway.onboarding_web.provider_process": "DP1",
        "assistant_gateway.onboarding_web.server": "DP1",
        "custom_agents.skill_repository": "DP7a",
        "custom_agents.tool_script_runtime": "DP7a",
        "custom_tools.code_sandbox": "DP7s",
        "custom_tools.code_sandbox_exec": "DP7s",
        "custom_tools.non_interactive_shell": "DP7s",
        "custom_tools.openshell_sandboxes": "DP7s",
        "custom_tools.shell_execution": "DP7s",
        "docker.distrust_compromised_roots": "DPc",
        "docker.launch_headless": "DPc",
        "docker.message_hosts": "DPc",
        "docker.nats_service": "DP9s",
        "docker.run_bundle": "DPc",
        "runtime_hosting.builds": "DP7s",
        "runtime_hosting.execution_adapters": "DP7s",
        "runtime_hosting.kubernetes": "DP7s",
        "runtime_hosting.ssh": "DP7s",
        "runtime_hosting.ssh_credentials": "DP7s",
        "runtime_hosting.ssh_operations": "DP7s",
        "secure_tool_broker.auth_flows": "DP6",
        "secure_tool_broker.bitwarden_cli": "DP6",
        "secure_tool_broker.cli_process": "DP6",
        "secure_tool_broker.credential_catalog": "DP6",
        "secure_tool_broker.credential_sources.bitwarden": "DP6",
        "secure_tool_broker.credential_sources.keepass": "DP6",
        "secure_tool_broker.credential_sources.onepassword": "DP6",
        "secure_tool_broker.credential_sources.vault": "DP6",
        "secure_tool_broker.credential_state_store": "DP6",
        "secure_tool_broker.executors": "DP6",
        "secure_tool_broker.google_workspace": "DP6",
        "secure_tool_broker.installed_clis": "DP6",
        "secure_tool_broker.mcp_hosting_runtime": "DP6",
        "secure_tool_broker.sealbox_cli": "DP6",
    }
    assert set(pinned_os_exec_dps) == set(FROZEN_OS_PROCESS_EXEC_MODULES), (
        "OS-process-exec DP pin map out of sync with FROZEN_OS_PROCESS_EXEC_MODULES"
    )
    os_exec_dp_drifts: list[str] = []
    for mod, expected_dp in sorted(pinned_os_exec_dps.items()):
        actual_dp = EXPLICIT_MODULE_DP.get(mod) or SINGLE_DP_PACKAGE_MAP.get(mod.split(".")[0], "UNKNOWN")
        if actual_dp != expected_dp:
            os_exec_dp_drifts.append(f"{mod}: expected {expected_dp}, got {actual_dp}")
    assert not os_exec_dp_drifts, "OS process execution moved across DP layers:\n" + "\n".join(os_exec_dp_drifts)


def test_cross_layer_edges_respect_layer_order() -> None:
    """Enforce exhaustive explicit DP mapping, 19-DP order, 45-package order, and TYPE_CHECKING order (C05)."""
    from tests.layer_order_map import (
        DP_LAYER_INDEX,
        EXPLICIT_MODULE_DP,
        FROZEN_UPWARD_DP_EDGES,
        FROZEN_UPWARD_PACKAGE_EDGES,
        FROZEN_UPWARD_TYPE_CHECKING_EDGES,
        MULTI_DP_PACKAGES,
        PACKAGE_LAYER_INDEX,
        SINGLE_DP_PACKAGE_MAP,
    )

    modules = _production_module_map()

    # 1. Exhaustive mapping: no unlisted production module, no stale explicit entry, no unknown DP/package.
    stale_explicit = sorted(set(EXPLICIT_MODULE_DP) - set(modules))
    assert not stale_explicit, f"Stale EXPLICIT_MODULE_DP entries — remove: {stale_explicit}"

    unmapped_modules: list[str] = []
    unmapped_packages: set[str] = set()
    module_dp: dict[str, str] = {}
    for mod in sorted(modules):
        top = mod.split(".", 1)[0]
        if top not in PACKAGE_LAYER_INDEX:
            unmapped_packages.add(top)
        if mod in EXPLICIT_MODULE_DP:
            dp = EXPLICIT_MODULE_DP[mod]
        elif top in MULTI_DP_PACKAGES:
            unmapped_modules.append(mod)
            continue
        elif top in SINGLE_DP_PACKAGE_MAP:
            dp = SINGLE_DP_PACKAGE_MAP[top]
        else:
            unmapped_modules.append(mod)
            continue
        assert dp in DP_LAYER_INDEX, f"Unknown DP {dp!r} for module {mod!r}"
        module_dp[mod] = dp

    assert not unmapped_packages, f"Top-level package(s) missing from PACKAGE_LAYER_ORDER: {sorted(unmapped_packages)}"
    assert not unmapped_modules, (
        "Production module(s) missing from EXPLICIT_MODULE_DP / SINGLE_DP_PACKAGE_MAP "
        f"(no silent prefix fallback allowed): {unmapped_modules}"
    )

    # 2. Runtime cross-DP and cross-package upward edges (exact shrink-only toward 0).
    graph = _runtime_module_graph()
    actual_up_dp: set[tuple[str, str]] = set()
    actual_up_pkg: set[tuple[str, str]] = set()
    for src, targets in graph.items():
        src_dp = module_dp[src]
        src_pkg = src.split(".", 1)[0]
        for dst in targets:
            dst_dp = module_dp[dst]
            dst_pkg = dst.split(".", 1)[0]
            if src_dp != dst_dp and DP_LAYER_INDEX[dst_dp] > DP_LAYER_INDEX[src_dp]:
                actual_up_dp.add((src, dst))
            if src_pkg != dst_pkg and PACKAGE_LAYER_INDEX[dst_pkg] > PACKAGE_LAYER_INDEX[src_pkg]:
                actual_up_pkg.add((src, dst))

    new_up_dp = sorted(actual_up_dp - FROZEN_UPWARD_DP_EDGES)
    assert not new_up_dp, f"New upward cross-DP edge(s) introduced: {new_up_dp[:25]}"
    resolved_up_dp = sorted(FROZEN_UPWARD_DP_EDGES - actual_up_dp)
    assert not resolved_up_dp, (
        f"Resolved upward cross-DP edge(s) — shrink FROZEN_UPWARD_DP_EDGES ({len(resolved_up_dp)}): "
        f"{resolved_up_dp[:25]}"
    )

    new_up_pkg = sorted(actual_up_pkg - FROZEN_UPWARD_PACKAGE_EDGES)
    assert not new_up_pkg, f"New upward cross-package edge(s) introduced: {new_up_pkg[:25]}"
    resolved_up_pkg = sorted(FROZEN_UPWARD_PACKAGE_EDGES - actual_up_pkg)
    assert not resolved_up_pkg, (
        f"Resolved upward cross-package edge(s) — shrink FROZEN_UPWARD_PACKAGE_EDGES ({len(resolved_up_pkg)}): "
        f"{resolved_up_pkg[:25]}"
    )

    # 3. TYPE_CHECKING upward imports: strictly 0 in ua_kernel, shrink-only elsewhere.
    ua_kernel_tc_violations: list[tuple[str, str]] = []
    actual_up_tc: set[tuple[str, str]] = set()
    for mod, path in sorted(modules.items()):
        src_dp = module_dp[mod]
        src_pkg = mod.split(".", 1)[0]
        for imported in _module_facts(path).type_checking_imports:
            target = _resolve_known_module(imported, modules)
            if not target or target == mod:
                continue
            dst_dp = module_dp[target]
            dst_pkg = target.split(".", 1)[0]
            is_upward = (src_dp != dst_dp and DP_LAYER_INDEX[dst_dp] > DP_LAYER_INDEX[src_dp]) or (
                src_pkg != dst_pkg and PACKAGE_LAYER_INDEX[dst_pkg] > PACKAGE_LAYER_INDEX[src_pkg]
            )
            if not is_upward:
                continue
            if src_pkg == "ua_kernel":
                ua_kernel_tc_violations.append((mod, target))
            else:
                actual_up_tc.add((mod, target))

    assert not ua_kernel_tc_violations, f"ua_kernel has upward TYPE_CHECKING import(s): {ua_kernel_tc_violations}"
    new_up_tc = sorted(actual_up_tc - FROZEN_UPWARD_TYPE_CHECKING_EDGES)
    assert not new_up_tc, f"New upward TYPE_CHECKING edge(s) introduced: {new_up_tc[:25]}"
    resolved_up_tc = sorted(FROZEN_UPWARD_TYPE_CHECKING_EDGES - actual_up_tc)
    assert not resolved_up_tc, (
        f"Resolved upward TYPE_CHECKING edge(s) — shrink FROZEN_UPWARD_TYPE_CHECKING_EDGES: {resolved_up_tc[:25]}"
    )


def _find_dynamic_import_uses(tree: ast.Module) -> set[str]:
    """Find calls or references to dynamic import helpers, tracking import aliases (C11)."""
    fn_aliases: dict[str, str] = {"__import__": "__import__"}
    mod_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _DYNAMIC_IMPORT_TARGET_MODULES or alias.name.startswith("importlib."):
                    mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module in _DYNAMIC_IMPORT_TARGET_MODULES or node.module.startswith("importlib"):
                for alias in node.names:
                    if alias.name in _DYNAMIC_IMPORT_TARGET_FUNCS:
                        fn_aliases[alias.asname or alias.name] = alias.name
                    elif alias.name == "util" and node.module == "importlib":
                        mod_aliases.add(alias.asname or alias.name)

    hits: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in fn_aliases:
                hits.add(fn_aliases[node.func.id])
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _DYNAMIC_IMPORT_TARGET_FUNCS:
                base = ast.unparse(node.func.value)
                if (
                    base in mod_aliases
                    or base in _DYNAMIC_IMPORT_TARGET_MODULES
                    or any(base.startswith(ma + ".") for ma in mod_aliases)
                ):
                    hits.add(node.func.attr)
        elif isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_IMPORT_TARGET_FUNCS:
            base = ast.unparse(node.value)
            if (
                base in mod_aliases
                or base in _DYNAMIC_IMPORT_TARGET_MODULES
                or any(base.startswith(ma + ".") for ma in mod_aliases)
            ):
                hits.add(node.attr)
        elif isinstance(node, ast.Name) and node.id in fn_aliases and isinstance(node.ctx, ast.Load):
            hits.add(fn_aliases[node.id])
    return hits


_DYNAMIC_IMPORT_PREFILTER = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(tok)
        for tok in sorted(
            {"__import__", *_DYNAMIC_IMPORT_TARGET_FUNCS}
            | {mod.split(".", 1)[0] for mod in _DYNAMIC_IMPORT_TARGET_MODULES}
        )
    )
    + r")\b"
)


def test_dynamic_imports_are_confined_to_entry_points_and_allowlist() -> None:
    """Forbid unapproved dynamic-import helpers in non-DPc library packages, alias-aware (C05, C11)."""
    from tests.layer_order_map import EXPLICIT_MODULE_DP, SINGLE_DP_PACKAGE_MAP

    seen_library: set[tuple[str, str]] = set()
    for mod, path in sorted(_production_module_map().items()):
        dp = EXPLICIT_MODULE_DP.get(mod) or SINGLE_DP_PACKAGE_MAP.get(mod.split(".", 1)[0])
        if dp == "DPc":
            continue
        text = path.read_text(encoding="utf-8")
        if not _DYNAMIC_IMPORT_PREFILTER.search(text):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for target_fn in _find_dynamic_import_uses(ast.parse(text, filename=str(path))):
            seen_library.add((rel, target_fn))
    new_sites = sorted(seen_library - _FROZEN_LIBRARY_DYNAMIC_IMPORT_SITES)
    assert not new_sites, f"New dynamic import site(s) outside DPc entry points: {new_sites}"
    stale_sites = sorted(_FROZEN_LIBRARY_DYNAMIC_IMPORT_SITES - seen_library)
    assert not stale_sites, f"Stale _FROZEN_LIBRARY_DYNAMIC_IMPORT_SITES entries — remove: {stale_sites}"


def test_runtime_wiring_has_zero_library_importers() -> None:
    """Only DPc entry points may import runtime_wiring, and runtime_wiring must never import docker (C05)."""
    graph = _runtime_module_graph()
    offenders: list[tuple[str, str]] = []
    docker_edges: list[tuple[str, str]] = []
    for src, targets in sorted(graph.items()):
        if src == "runtime_wiring" or src.startswith("runtime_wiring."):
            for dst in sorted(targets):
                if dst == "docker" or dst.startswith("docker."):
                    docker_edges.append((src, dst))
            continue
        if src in _ALLOWED_RUNTIME_WIRING_IMPORTERS:
            continue
        for dst in sorted(targets):
            if dst == "runtime_wiring" or dst.startswith("runtime_wiring."):
                offenders.append((src, dst))
    assert not offenders, f"Library module(s) import runtime_wiring: {offenders}"
    assert not docker_edges, f"runtime_wiring imports docker (creates cycle with launchers): {docker_edges}"


def test_dpc_overrides_have_only_entry_point_importers() -> None:
    """Every DPc-mapped module inside a non-DPc package has zero non-DPc importers (C12)."""
    from tests.layer_order_map import EXPLICIT_MODULE_DP, SINGLE_DP_PACKAGE_MAP

    graph = _runtime_module_graph()
    dpc_entry_pkgs = frozenset({"assistant_cli", "runtime_wiring", "strands_main", "vulture_whitelist"})
    offenders: list[tuple[str, str]] = []
    for mod, dp in sorted(EXPLICIT_MODULE_DP.items()):
        if dp != "DPc":
            continue
        if mod.split(".", 1)[0] in dpc_entry_pkgs:
            continue
        for src, targets in sorted(graph.items()):
            if mod not in targets:
                continue
            src_dp = EXPLICIT_MODULE_DP.get(src) or SINGLE_DP_PACKAGE_MAP.get(src.split(".", 1)[0])
            if src_dp != "DPc":
                offenders.append((src, mod))
    assert not offenders, f"Non-DPc module(s) import DPc entry-point override(s): {offenders}"


def _resolve_port_slot_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return (direct_PortSlot_aliases, module_aliases_for_port_slot) in a module (C09)."""
    direct: set[str] = set()
    mod_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ua_kernel.port_slot":
                    mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "ua_kernel.port_slot":
            for alias in node.names:
                if alias.name == "PortSlot":
                    direct.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "ua_kernel":
            for alias in node.names:
                if alias.name == "port_slot":
                    mod_aliases.add(alias.asname or alias.name)
    return direct, mod_aliases


def _is_port_slot_call(call: ast.Call, direct: set[str], mod_aliases: set[str]) -> bool:
    func = call.func
    if isinstance(func, ast.Subscript):
        func = func.value
    if isinstance(func, ast.Name) and func.id in direct:
        return True
    if isinstance(func, ast.Attribute) and func.attr == "PortSlot":
        base = ast.unparse(func.value)
        if base in mod_aliases or base == "ua_kernel.port_slot":
            return True
    return False


def _extract_literal_process_kinds(expr: ast.expr) -> set[str] | None:
    """Extract ProcessKind member names from a literal frozenset({ProcessKind.X, ...}) expression."""
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "frozenset"
        and len(expr.args) == 1
        and isinstance(expr.args[0], (ast.Set, ast.Tuple, ast.List))
    ):
        elts = expr.args[0].elts
    elif isinstance(expr, (ast.Set, ast.Tuple, ast.List)):
        elts = expr.elts
    else:
        return None
    names: set[str] = set()
    for elt in elts:
        if isinstance(elt, ast.Attribute) and isinstance(elt.value, ast.Name) and elt.value.id == "ProcessKind":
            names.add(elt.attr)
        else:
            return None
    return names


def _ancestor_packages(module_name: str, graph: dict[str, set[str]]) -> tuple[str, ...]:
    """Return every parent package module present in ``graph`` whose ``__init__.py`` Python runs first (F2)."""
    parts = module_name.split(".")
    ancestors: list[str] = []
    for idx in range(1, len(parts)):
        pkg = ".".join(parts[:idx])
        if pkg in graph:
            ancestors.append(pkg)
    return tuple(ancestors)


def _with_ancestor_package_edges(graph: dict[str, set[str]]) -> dict[str, set[str]]:
    """Augment a module graph with implicit parent-package ``__init__.py`` edges for reachability checks (F2)."""
    augmented: dict[str, set[str]] = {}
    for mod, deps in graph.items():
        expanded = set(deps)
        expanded.update(_ancestor_packages(mod, graph))
        for dep in deps:
            expanded.update(_ancestor_packages(dep, graph))
        expanded.discard(mod)
        augmented[mod] = expanded
    return augmented


def _transitive_closure(
    graph: dict[str, set[str]],
    seeds: tuple[str, ...],
    *,
    reach_graph: dict[str, set[str]] | None = None,
) -> set[str]:
    """Compute transitive import reachability including implicit parent-package ``__init__.py`` edges (F2, F3)."""
    missing_seeds = sorted(seed for seed in seeds if seed not in graph)
    assert not missing_seeds, f"Reachability seed module(s) do not exist in graph: {missing_seeds}"
    resolved_reach_graph = reach_graph if reach_graph is not None else _with_ancestor_package_edges(graph)
    visited: set[str] = set()
    stack = list(seeds)
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        for nxt in resolved_reach_graph.get(current, ()):
            if nxt not in visited:
                stack.append(nxt)
    return visited


def test_every_port_slot_is_registered_in_runtime_wiring() -> None:
    """Enforce alias-aware PortSlot module-scope declaration, non-empty required_for, registration, and reachability (C01, C09, C71)."""
    import inspect

    from runtime_wiring import ALL_PORT_SLOTS
    from runtime_wiring.bootstrap import _ALL_GROUP_LOADERS

    declared_slots: dict[str, tuple[str, set[str]]] = {}
    slot_var_by_name: dict[str, tuple[str, str]] = {}
    nested_violations: list[str] = []

    for mod, path in sorted(_production_module_map().items()):
        if mod == "ua_kernel.port_slot":
            continue
        text = path.read_text(encoding="utf-8")
        if "port_slot" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        direct, mod_aliases = _resolve_port_slot_aliases(tree)
        if not direct and not mod_aliases:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()

        top_level_calls: set[int] = set()
        for stmt in tree.body:
            target_name: str | None = None
            value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                value = stmt.value
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    target_name = stmt.targets[0].id
            elif isinstance(stmt, ast.AnnAssign):
                value = stmt.value
                if isinstance(stmt.target, ast.Name):
                    target_name = stmt.target.id
            if not isinstance(value, ast.Call) or not _is_port_slot_call(value, direct, mod_aliases):
                continue
            top_level_calls.add(id(value))
            slot_name: str | None = None
            if value.args and isinstance(value.args[0], ast.Constant) and isinstance(value.args[0].value, str):
                slot_name = value.args[0].value
            required_kinds: set[str] | None = None
            for kw in value.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    slot_name = kw.value.value
                elif kw.arg == "required_for":
                    required_kinds = _extract_literal_process_kinds(kw.value)
            assert slot_name, f"{rel}:{stmt.lineno} PortSlot missing string literal name"
            assert required_kinds, (
                f"{rel}:{stmt.lineno} PortSlot {slot_name!r} must specify a non-empty literal "
                "frozenset({ProcessKind.X, ...}) for required_for"
            )
            assert slot_name not in declared_slots, f"Duplicate PortSlot name {slot_name!r}"
            declared_slots[slot_name] = (mod, required_kinds)
            if target_name is not None:
                slot_var_by_name[slot_name] = (mod, target_name)

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and id(node) not in top_level_calls
                and _is_port_slot_call(node, direct, mod_aliases)
            ):
                nested_violations.append(f"{rel}:{node.lineno} PortSlot constructed outside module scope")

    assert not nested_violations, "PortSlot construction outside module scope:\n" + "\n".join(nested_violations)

    registered_names = {slot.name for slot in ALL_PORT_SLOTS}
    assert len(registered_names) == len(ALL_PORT_SLOTS), "Duplicate PortSlot entry in ALL_PORT_SLOTS"
    missing = sorted(set(declared_slots) - registered_names)
    assert not missing, f"PortSlot(s) missing from runtime_wiring.bootstrap.ALL_PORT_SLOTS: {missing}"
    stale = sorted(registered_names - set(declared_slots))
    assert not stale, f"Stale PortSlot(s) in runtime_wiring.bootstrap.ALL_PORT_SLOTS: {stale}"

    # Reachability check (C09, C16, C20): any process kind whose transitive import closure reaches a
    # slot-declaring module must appear in that slot's required_for (or explicit allowlist).
    modules = _production_module_map()
    script_modules = _script_module_map()
    graph_with_scripts = _graph_with_scripts(modules, script_modules, _runtime_module_graph())
    reach_graph = _with_ancestor_package_edges(graph_with_scripts)
    reachability_gaps: list[str] = []
    used_allowlist: set[tuple[str, str]] = set()
    for kind_name, seeds in sorted(_PROCESS_KIND_REACHABILITY_SEEDS.items()):
        closure = _transitive_closure(graph_with_scripts, seeds, reach_graph=reach_graph)
        for slot_name, (slot_mod, declared_kinds) in sorted(declared_slots.items()):
            if slot_mod not in closure or kind_name in declared_kinds:
                continue
            if (slot_name, kind_name) in _PORT_SLOT_UNREACHABLE_ALLOWLIST:
                used_allowlist.add((slot_name, kind_name))
                continue
            reachability_gaps.append(
                f"ProcessKind.{kind_name} transitively imports {slot_mod} which declares "
                f"PortSlot {slot_name!r}, but {kind_name} is missing from required_for"
            )
    assert not reachability_gaps, "PortSlot required_for reachability gap(s):\n" + "\n".join(reachability_gaps)
    stale_allowlist = sorted(set(_PORT_SLOT_UNREACHABLE_ALLOWLIST) - used_allowlist)
    assert not stale_allowlist, f"Stale _PORT_SLOT_UNREACHABLE_ALLOWLIST entries — remove: {stale_allowlist}"

    # Adapter-following per-slot reachability check (C71): for every slot bound for kind K,
    # also follow the project modules its runtime_wiring adapter imports lazily inside its
    # methods. Any PortSlot referenced/required inside that expanded closure must list K in
    # required_for or appear in _ADAPTER_REACHABLE_PORT_SLOT_ALLOWLIST with a rationale.
    for loader in _ALL_GROUP_LOADERS:
        _, binder = loader()
        binder(None)

    defs_cache: dict[Path, dict[str, ast.AST]] = {}
    slot_to_adapter_imports: dict[str, set[str]] = {}
    for slot in ALL_PORT_SLOTS:
        impl = slot.require()
        obj = impl if inspect.isfunction(impl) or inspect.isclass(impl) else type(impl)
        src_file = inspect.getsourcefile(obj)
        assert src_file is not None, f"Could not locate source file for adapter of {slot.name!r}"
        src_path = Path(src_file).resolve()
        if src_path not in defs_cache:
            wtree = _parsed_ast(src_path)
            defs_cache[src_path] = {
                stmt.name: stmt
                for stmt in wtree.body
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            }
        adapter_node = defs_cache[src_path][obj.__name__]
        adapter_mods: set[str] = set()
        for node in ast.walk(adapter_node):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module in modules:
                    adapter_mods.add(node.module)
                for alias in node.names:
                    sub = f"{node.module}.{alias.name}"
                    if sub in modules:
                        adapter_mods.add(sub)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        adapter_mods.add(alias.name)
        slot_to_adapter_imports[slot.name] = adapter_mods

    by_decl_and_var = {v: k for k, v in slot_var_by_name.items()}
    by_var_only: dict[str, list[str]] = {}
    for sname, (_dmod, vname) in slot_var_by_name.items():
        by_var_only.setdefault(vname, []).append(sname)
    slot_var_prefilter = _compile_forwarder_prefilter(frozenset(by_var_only)) if by_var_only else None

    mod_used_slots: dict[str, set[str]] = {}
    for mod, path in {**modules, **script_modules}.items():
        used: set[str] = set()
        for _lineno, imp_mod, imp_name, _asname in _module_facts(path).import_from_entries:
            hit = by_decl_and_var.get((imp_mod, imp_name))
            if hit:
                used.add(hit)
            elif imp_mod in ("ua_kernel.ports", "custom_agents._ports"):
                for cand in by_var_only.get(imp_name, ()):
                    if slot_var_by_name[cand][0].startswith(imp_mod):
                        used.add(cand)
        if slot_var_prefilter is not None:
            text = path.read_text(encoding="utf-8")
            if "require" in text and slot_var_prefilter.search(text):
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr == "require":
                        if isinstance(node.value, ast.Name) and node.value.id in by_var_only:
                            for cand in by_var_only[node.value.id]:
                                if slot_var_by_name[cand][0] == mod:
                                    used.add(cand)
                        elif isinstance(node.value, ast.Attribute) and node.value.attr in by_var_only:
                            for cand in by_var_only[node.value.attr]:
                                used.add(cand)
        if used:
            mod_used_slots[mod] = used

    adapter_gaps: list[str] = []
    used_adapter_allowlist: set[tuple[str, str]] = set()
    for kind_name, seeds in sorted(_PROCESS_KIND_REACHABILITY_SEEDS.items()):
        expanded_seeds: set[str] = set(seeds)
        for slot_name, (_slot_mod, declared_kinds) in declared_slots.items():
            if kind_name in declared_kinds:
                expanded_seeds.update(slot_to_adapter_imports[slot_name])
        expanded_closure = _transitive_closure(
            graph_with_scripts, tuple(sorted(expanded_seeds)), reach_graph=reach_graph
        )
        referenced_slots: set[str] = set()
        for reached_mod in expanded_closure:
            referenced_slots.update(mod_used_slots.get(reached_mod, ()))
        for slot_name in sorted(referenced_slots):
            _slot_mod, declared_kinds = declared_slots[slot_name]
            if kind_name in declared_kinds:
                continue
            if (slot_name, kind_name) in _ADAPTER_REACHABLE_PORT_SLOT_ALLOWLIST:
                used_adapter_allowlist.add((slot_name, kind_name))
                continue
            adapter_gaps.append(
                f"ProcessKind.{kind_name} reaches PortSlot {slot_name!r} through bound adapter "
                f"method imports, but {kind_name} is missing from required_for"
            )
    assert not adapter_gaps, (
        "Adapter-following PortSlot required_for reachability gap(s):\n" + "\n".join(adapter_gaps)
    )
    stale_adapter_allowlist = sorted(set(_ADAPTER_REACHABLE_PORT_SLOT_ALLOWLIST) - used_adapter_allowlist)
    assert not stale_adapter_allowlist, (
        f"Stale _ADAPTER_REACHABLE_PORT_SLOT_ALLOWLIST entries — remove: {stale_adapter_allowlist}"
    )


def test_no_private_port_slot_impl_access_outside_port_slot() -> None:
    """Forbid touching private PortSlot._impl outside ua_kernel/port_slot.py; use PortSlot.override() in tests (C44)."""
    offenders: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        if any(part in {".git", ".venv", "__pycache__", "target", "node_modules"} for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in {"ua_kernel/port_slot.py", "tests/test_runtime_architecture_boundaries.py"}:
            continue
        text = path.read_text(encoding="utf-8")
        if "_impl" not in text and "\\x5f" not in text.lower() and "\\u005f" not in text.lower():
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_impl":
                offenders.append(f"{rel}:{node.lineno} accesses ._impl")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "_impl"
            ):
                offenders.append(f"{rel}:{node.lineno} monkeypatches '_impl'")
    assert offenders == [], "Use PortSlot.override() instead of accessing private _impl:\n" + "\n".join(offenders)


def _script_module_map() -> dict[str, Path]:
    """Return ``scripts.<stem> -> Path`` for tracked/unignored top-level Python scripts."""
    scripts_dir = REPO_ROOT / "scripts"
    return {
        f"scripts.{path.stem}": path
        for path in _project_python_files()
        if path.parent == scripts_dir and path.name != "__init__.py"
    }


def _graph_with_scripts(
    modules: dict[str, Path],
    script_modules: dict[str, Path],
    runtime_graph: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Extend ``runtime_graph`` with ``scripts.*`` nodes, preserving script-to-script edges (C20)."""
    all_modules = {**modules, **script_modules}
    combined = dict(runtime_graph)
    scripts_dir = REPO_ROOT / "scripts"
    for smod, spath in script_modules.items():
        if spath.parent == scripts_dir:
            imps: tuple[str, ...] | list[str] = _module_facts(spath).runtime_imports
        else:
            imps = _collect_imports_from_tree(_parsed_ast(spath), pkg="scripts", include_lazy=True)
        combined[smod] = {
            target for imp in imps if (target := _resolve_known_module(imp, all_modules))
        }
    return combined


def _find_allowlisted_main_slot_leaks(
    graph: dict[str, set[str]],
    allowlisted: tuple[str, ...],
    slot_modules: set[str],
) -> list[str]:
    """Return any allowlisted __main__ module or script whose transitive closure reaches a PortSlot module."""
    reach_graph = _with_ancestor_package_edges(graph)
    leaks: list[str] = []
    for mod in sorted(allowlisted):
        closure = _transitive_closure(graph, (mod,), reach_graph=reach_graph)
        reached = sorted(closure & slot_modules)
        if reached:
            leaks.append(f"{mod} transitively reaches PortSlot module(s): {reached}")
    return leaks


def test_process_entry_points_wire_ports_before_serving() -> None:
    """Every real process entry point (including wired operator scripts) must wire ports before serving (C08, C16)."""
    modules = {**_production_module_map(), **_script_module_map()}
    for mod_name, entry_fn_name, prepare_fn_name, expected_wire_fn, _kind_name in _REQUIRED_ENTRY_POINT_WIRING:
        assert mod_name in modules, f"Entry-point module {mod_name!r} missing"
        tree = _parsed_ast(modules[mod_name])
        funcs = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert prepare_fn_name in funcs, f"{mod_name}.{prepare_fn_name} missing"
        assert entry_fn_name in funcs, f"{mod_name}.{entry_fn_name} missing"

        # 1. Verify prepare helper calls expected wire_<kind>_ports().
        prepare_calls = {
            ast.unparse(sub.func).rsplit(".", 1)[-1]
            for sub in ast.walk(funcs[prepare_fn_name])
            if isinstance(sub, ast.Call)
        }
        assert expected_wire_fn in prepare_calls, (
            f"{mod_name}.{prepare_fn_name} does not call {expected_wire_fn}()"
        )

        # 2. Verify entry function calls prepare_fn_name before any await, service start, or subcommand dispatch.
        entry_node = funcs[entry_fn_name]
        body = list(entry_node.body)
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body = body[1:]

        prepare_stmt_idx: int | None = None
        for idx, stmt in enumerate(body):
            called = {
                ast.unparse(sub.func).rsplit(".", 1)[-1]
                for sub in ast.walk(stmt)
                if isinstance(sub, ast.Call)
            }
            if prepare_fn_name in called:
                prepare_stmt_idx = idx
                break
        assert prepare_stmt_idx is not None, (
            f"{mod_name}.{entry_fn_name} never calls {prepare_fn_name}()"
        )
        # No await, loop, or service-launch statement may precede the prepare call.
        for earlier in body[:prepare_stmt_idx]:
            for sub in ast.walk(earlier):
                assert not isinstance(sub, ast.Await), (
                    f"{mod_name}.{entry_fn_name} awaits before calling {prepare_fn_name}()"
                )
        # For assistant_cli.main, _prepare_cli_process runs immediately after parse_args(),
        # and _prepare_team_transfer_process runs in the dedicated `team` branch before dispatch.
        if (mod_name, entry_fn_name, prepare_fn_name) == ("assistant_cli", "main", "_prepare_cli_process"):
            assert prepare_stmt_idx <= 2, (
                f"assistant_cli.main must call _prepare_cli_process() immediately after parse_args() "
                f"(found at statement index {prepare_stmt_idx})"
            )
        elif (mod_name, entry_fn_name, prepare_fn_name) == ("assistant_cli", "main", "_prepare_team_transfer_process"):
            assert prepare_stmt_idx >= 2
        else:
            assert prepare_stmt_idx == 0, (
                f"{mod_name}.{entry_fn_name} must call {prepare_fn_name}() as its first statement "
                f"(found at statement index {prepare_stmt_idx})"
            )


def _has_main_block(tree: ast.Module) -> bool:
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        rendered = ast.unparse(node.test)
        if "__name__" in rendered and "__main__" in rendered:
            return True
    return False


def test_all_main_and_spawned_children_are_wired_or_allowlisted() -> None:
    """Every __main__ production module and operator script is either DPc-wired or proven to reach zero PortSlots (C14, C16)."""
    modules = _production_module_map()
    script_modules = _script_module_map()
    wired_modules = {entry[0] for entry in _REQUIRED_ENTRY_POINT_WIRING}
    main_modules = {mod for mod, path in modules.items() if _module_facts(path).has_main_block}
    script_main_modules = {
        mod for mod, path in script_modules.items() if _module_facts(path).has_main_block
    }

    # Collect modules declaring at least one PortSlot.
    slot_modules: set[str] = set()
    for mod, path in modules.items():
        if mod == "ua_kernel.port_slot":
            continue
        text = path.read_text(encoding="utf-8")
        if "port_slot" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        direct, mod_aliases = _resolve_port_slot_aliases(tree)
        if not direct and not mod_aliases:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_port_slot_call(node, direct, mod_aliases):
                slot_modules.add(mod)
                break

    unaccounted = sorted(main_modules - wired_modules - set(_STANDALONE_MAIN_MODULE_ALLOWLIST))
    assert not unaccounted, (
        "Production __main__ module(s) neither wired in _REQUIRED_ENTRY_POINT_WIRING nor in "
        f"_STANDALONE_MAIN_MODULE_ALLOWLIST: {unaccounted}"
    )
    stale = sorted(set(_STANDALONE_MAIN_MODULE_ALLOWLIST) - main_modules)
    assert not stale, f"Stale _STANDALONE_MAIN_MODULE_ALLOWLIST entries — remove: {stale}"

    unaccounted_scripts = sorted(
        script_main_modules - wired_modules - set(_STANDALONE_SCRIPT_MAIN_ALLOWLIST)
    )
    assert not unaccounted_scripts, (
        "Operator script __main__ module(s) neither wired in _REQUIRED_ENTRY_POINT_WIRING nor in "
        f"_STANDALONE_SCRIPT_MAIN_ALLOWLIST: {unaccounted_scripts}"
    )
    stale_scripts = sorted(set(_STANDALONE_SCRIPT_MAIN_ALLOWLIST) - script_main_modules)
    assert not stale_scripts, f"Stale _STANDALONE_SCRIPT_MAIN_ALLOWLIST entries — remove: {stale_scripts}"

    graph_with_scripts = _graph_with_scripts(modules, script_modules, _runtime_module_graph())
    slot_leaks = _find_allowlisted_main_slot_leaks(
        graph_with_scripts,
        (*_STANDALONE_MAIN_MODULE_ALLOWLIST, *_STANDALONE_SCRIPT_MAIN_ALLOWLIST),
        slot_modules,
    )
    assert not slot_leaks, (
        "Allowlisted standalone __main__ / operator script reaches PortSlot module(s) without wiring:\n"
        + "\n".join(slot_leaks)
    )


_DELETED_MODULE_REFERENCES: dict[str, str] = {
    "custom_agents.turn_action_refusal": "ua_kernel.turn_errors",
    "custom_agents/turn_action_refusal.py": "ua_kernel/turn_errors.py",
    "custom_agents.timed_waits": "runtime_settings.timed_wait_rules",
    "custom_agents/timed_waits.py": "runtime_settings/timed_wait_rules.py",
    "custom_agents.shared_work_text": "ua_kernel.shared_work_text",
    "custom_agents/shared_work_text.py": "ua_kernel/shared_work_text.py",
    "custom_agents.default_tools": "access_catalog.default_tools",
    "custom_agents/default_tools.py": "access_catalog/default_tools.py",
    "access_catalog.skill_repository": "access_catalog.skill_manifest",
    "access_catalog/skill_repository.py": "access_catalog/skill_manifest.py",
    "ua_kernel.ports.skill_repository": "access_catalog.skill_manifest",
    "ua_kernel/ports/skill_repository.py": "access_catalog/skill_manifest.py",
    "ua_kernel.ports.installed_cli": "secure_tools._ports",
    "ua_kernel/ports/installed_cli.py": "secure_tools/_ports.py",
    "custom_agents.execution_lanes": "runtime_hosting.execution_lanes",
    "custom_agents/execution_lanes.py": "runtime_hosting/execution_lanes.py",
    "custom_agents.tool_use_unwrap": "access_catalog.tool_use_unwrap",
    "custom_agents/tool_use_unwrap.py": "access_catalog/tool_use_unwrap.py",
    "custom_agents.tool_call_limits": "access_catalog.tool_call_limits",
    "custom_agents/tool_call_limits.py": "access_catalog/tool_call_limits.py",
    "team_services.outcomes": "storage.command_outcomes",
    "team_services/outcomes.py": "storage/command_outcomes.py",
    "team_services.ledger_facts": "storage.ledger_facts",
    "team_services/ledger_facts.py": "storage/ledger_facts.py",
    "runtime_hosting.ssh_network": "access_control.ssh_network",
    "runtime_hosting/ssh_network.py": "access_control/ssh_network.py",
    "runtime_hosting.authorization": "access_control.execution_authorization",
    "runtime_hosting/authorization.py": "access_control/execution_authorization.py",
    "custom_agents.agent_instructions": "ua_kernel.agent_instructions",
    "custom_agents/agent_instructions.py": "ua_kernel/agent_instructions.py",
    "custom_agents.requester_waits": "runtime_settings.requester_waits",
    "custom_agents/requester_waits.py": "runtime_settings/requester_waits.py",
    "custom_agents.thread_records": "storage.thread_records",
    "custom_agents/thread_records.py": "storage/thread_records.py",
    "custom_agents.message_routing": "runtime_settings.message_routing",
    "custom_agents/message_routing.py": "runtime_settings/message_routing.py",
    "custom_messages.contracts.generated_agent_v1": "custom_agents.team_composition",
    "custom_messages/contracts/generated_agent_v1.py": "custom_agents/team_composition.py",
    "custom_agents.task_records": "storage.task_records",
    "custom_agents/task_records.py": "storage/task_records.py",
    "custom_agents.task_runtime_state": "storage.task_runtime_state",
    "custom_agents/task_runtime_state.py": "storage/task_runtime_state.py",
    "custom_agents.task_wait_limit": "ua_kernel.task_wait_limit",
    "custom_agents/task_wait_limit.py": "ua_kernel/task_wait_limit.py",
    "custom_agents.scratch_retention": "storage.scratch_retention",
    "custom_agents/scratch_retention.py": "storage/scratch_retention.py",
    "custom_agents.schedule_repair_guidance": "runtime_settings.schedule_repair_guidance",
    "custom_agents/schedule_repair_guidance.py": "runtime_settings/schedule_repair_guidance.py",
    "custom_agents.schedule_execution_identity": "access_control.schedule_execution_identity",
    "custom_agents/schedule_execution_identity.py": "access_control/schedule_execution_identity.py",
    "custom_agents.runtime_paths": "runtime_settings.runtime_paths",
    "custom_agents/runtime_paths.py": "runtime_settings/runtime_paths.py",
    "custom_agents.output_retention": "custom_agents.saved_output_retention",
    "custom_agents/output_retention.py": "custom_agents/saved_output_retention.py",
    "custom_agents.task_manager_ports": "storage.task_manager_ports",
    "custom_agents/task_manager_ports.py": "storage/task_manager_ports.py",
    "custom_agents.context_engine._ports": "custom_agents._ports",
    "custom_agents/context_engine/_ports.py": "custom_agents/_ports.py",
}


# C64/C70: Exact-line exemption for Pydantic model docstrings/descriptions fingerprinted by
# data/schemas/team-transfer/section-contracts.json (schedules/11) and
# data/schemas/scheduled-workers/v1/ScheduleWorkerBindingV1.schema.json. Changing those
# description strings would force a spurious transfer format version bump without any wire
# or schema change; adjacent # comments point readers to the moved module paths. Each entry
# must match exactly one line so new stale references or dead exemptions fail immediately.
_FINGERPRINTED_SCHEMA_DOCSTRING_EXEMPTIONS: frozenset[tuple[str, str, str]] = frozenset(
    {
        (
            "custom_messages/contracts/routing_v1.py",
            "custom_agents.execution_lanes",
            '"(custom_agents.execution_lanes). Scheduling only; it grants nothing."',
        ),
        (
            "custom_messages/contracts/schedule_worker_v1.py",
            "custom_agents.schedule_repair_guidance",
            "(``custom_agents.schedule_repair_guidance``).",
        ),
    }
)


def test_no_stale_deleted_module_references() -> None:
    """Docs, CI workflows, production code, and tests must not name deleted modules (C54, C56, C64, C70)."""
    patterns = [
        (re.compile(rf"(?<![A-Za-z0-9_/]){re.escape(dead_ref)}(?![A-Za-z0-9_])"), dead_ref, replacement)
        for dead_ref, replacement in _DELETED_MODULE_REFERENCES.items()
    ]
    dead_ref_prefilter = re.compile(
        "|".join(re.escape(dead_ref) for dead_ref in _DELETED_MODULE_REFERENCES)
    )
    deleted_from_imports = {
        tuple(dead_ref.rsplit(".", 1)): (dead_ref, replacement)
        for dead_ref, replacement in _DELETED_MODULE_REFERENCES.items()
        if "/" not in dead_ref and "." in dead_ref
    }
    excluded_tests = {
        (REPO_ROOT / "tests" / "test_runtime_architecture_boundaries.py").resolve(),
        (REPO_ROOT / "tests" / "layer_order_map.py").resolve(),
    }
    prod_files = _production_python_files()
    prod_file_set = set(prod_files)
    targets = [
        REPO_ROOT / "README_ARCHITECTURE.md",
        REPO_ROOT / "AGENTS.md",
        *sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")),
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
        *prod_files,
        *(p for p in sorted((REPO_ROOT / "tests").rglob("*.py")) if p.resolve() not in excluded_tests),
    ]
    hits: list[str] = []
    exemption_hits: dict[tuple[str, str, str], int] = {
        exemption: 0 for exemption in _FINGERPRINTED_SCHEMA_DOCSTRING_EXEMPTIONS
    }
    for path in targets:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if dead_ref_prefilter.search(text):
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                for pat, dead_ref, replacement in patterns:
                    if pat.search(line):
                        key = (rel, dead_ref, stripped)
                        if key in exemption_hits:
                            exemption_hits[key] += 1
                            continue
                        hits.append(f"{rel}:{lineno} names deleted module {dead_ref!r} (now {replacement!r})")
        if path.suffix == ".py":
            if path in prod_file_set:
                for lineno, imp_mod, imp_name, _asname in _module_facts(path).import_from_entries:
                    match = deleted_from_imports.get((imp_mod, imp_name))
                    if match is not None:
                        dead_ref, replacement = match
                        hits.append(
                            f"{rel}:{lineno} imports deleted module {dead_ref!r} "
                            f"(now {replacement!r})"
                        )
            elif "from" in text and any(
                (mod, sym) in deleted_from_imports for mod, sym in _iter_from_import_prefilter_pairs(text)
            ):
                tree = ast.parse(text, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        for alias in node.names:
                            match = deleted_from_imports.get((node.module, alias.name))
                            if match is not None:
                                dead_ref, replacement = match
                                hits.append(
                                    f"{rel}:{node.lineno} imports deleted module {dead_ref!r} "
                                    f"(now {replacement!r})"
                                )
    assert not hits, "Stale reference(s) to deleted module(s):\n" + "\n".join(hits[:40])
    for exemption in sorted(_FINGERPRINTED_SCHEMA_DOCSTRING_EXEMPTIONS):
        assert exemption_hits[exemption] == 1, (
            f"Expected fingerprinted schema exemption {exemption!r} to match exactly 1 line, "
            f"matched {exemption_hits[exemption]}"
        )

