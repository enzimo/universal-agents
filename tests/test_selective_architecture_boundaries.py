"""Scoped package boundary checks for the selective PR #236 decoupling on release/0.10.

Ensures:
- ``custom_messages`` does not statically or transitively import ``model_providers``.
- Endpoint primitives moved to ``custom_messages.endpoints`` are never imported from
  ``model_providers.endpoints`` anywhere in the repository.
- ``assistant_gateway.onboarding_web`` does not statically or transitively import
  ``team_transfer`` (onboarding mounts ``team_transfer.onboarding_import`` through
  ``assistant_gateway.onboarding_web.extensions``).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SKIP_PARTS = frozenset({".venv", "target", "node_modules", "deleteme"})


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_custom_messages_does_not_import_model_providers() -> None:
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "custom_messages").rglob("*.py"):
        for imported in _imports(path):
            if imported == "model_providers" or imported.startswith("model_providers."):
                violations.append((path.relative_to(REPO_ROOT).as_posix(), imported))
    assert violations == []


def test_importing_custom_messages_tree_does_not_load_model_providers() -> None:
    probe = """
import importlib
import pkgutil
import sys
import custom_messages

for info in pkgutil.walk_packages(custom_messages.__path__, custom_messages.__name__ + "."):
    importlib.import_module(info.name)

loaded = sorted(
    name
    for name in sys.modules
    if name == "model_providers" or name.startswith("model_providers.")
)
if loaded:
    raise SystemExit("custom_messages import loaded model_providers: " + ", ".join(loaded))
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
    for path in REPO_ROOT.rglob("*.py"):
        if any(part in _SKIP_PARTS for part in path.relative_to(REPO_ROOT).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "model_providers.endpoints":
                for alias in node.names:
                    if alias.name in moved:
                        violations.append((path.relative_to(REPO_ROOT).as_posix(), alias.name))
    assert violations == []


def test_onboarding_web_does_not_import_team_transfer() -> None:
    violations: list[tuple[str, str]] = []
    for path in (REPO_ROOT / "assistant_gateway" / "onboarding_web").rglob("*.py"):
        for imported in _imports(path):
            if imported == "team_transfer" or imported.startswith("team_transfer."):
                violations.append((path.relative_to(REPO_ROOT).as_posix(), imported))
    assert violations == []


def test_importing_onboarding_web_server_pins_allowed_transitive_team_transfer_modules() -> None:
    """Importing onboarding_web.server never loads onboarding_import/review/service/credential_handover
    and pins the exact set of transitive team_transfer modules still reachable on release/0.10.

    On release/0.10 (without transfer_codec), assistant_gateway.application still imports
    team_transfer.export_requests and custom_agents.internal_improvement_runtime still imports
    team_transfer.review_cleanup. Pinning the exact allowed transitive set ensures no new
    indirect team_transfer dependency creeps into onboarding_web.server.
    """

    probe = """
import sys
import assistant_gateway.onboarding_web.server

allowed = {
    "team_transfer",
    "team_transfer.container",
    "team_transfer.crypto",
    "team_transfer.errors",
    "team_transfer.export_requests",
    "team_transfer.format",
    "team_transfer.private_files",
    "team_transfer.review_cleanup",
    "team_transfer.sections",
    "team_transfer.team_ids",
}
loaded = {
    name
    for name in sys.modules
    if name == "team_transfer" or name.startswith("team_transfer.")
}
unexpected = sorted(loaded - allowed)
if unexpected:
    raise SystemExit("onboarding_web.server import loaded unexpected team_transfer modules: " + ", ".join(unexpected))
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
