#!/usr/bin/env python3
"""Exercise a clean runtime-only installation without test or documentation tools."""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from pathlib import Path
import re
import runpy
import sys
import tempfile
from collections.abc import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logger = logging.getLogger(__name__)

# Tools that belong to development, written the way package indexes compare names.
DEVELOPMENT_TOOLS = frozenset(
    {
        "coverage", "complexipy", "mkdocs", "mkdocs-material", "mypy",
        "pip-audit", "pytest", "pytest-asyncio", "ruff", "vulture", "uv",
    }
)


def comparable_name(name: str) -> str:
    """A distribution name as package indexes compare it: "pip_audit" and "Pip.Audit" are "pip-audit"."""

    return re.sub(r"[-_.]+", "-", name).lower()


def development_tools_among(names: Iterable[str | None]) -> list[str]:
    """The development tools in these installed distribution names.

    A package records its name as its author wrote it, so an exact comparison
    misses "pip_audit". A damaged installation can also list an entry with no
    name at all, which is not a development tool.
    """

    return sorted({comparable_name(name) for name in names if name} & DEVELOPMENT_TOOLS)


def _prepare_operator_script_process() -> None:
    from runtime_wiring import wire_operator_script_ports

    wire_operator_script_ports()


def main() -> None:
    _prepare_operator_script_process()
    unexpected = development_tools_among(dist.metadata["Name"] for dist in importlib.metadata.distributions())
    if unexpected:
        raise SystemExit(f"Expected a runtime-only environment; found {unexpected}")

    # Import the actual entry points and service owners, including integrations
    # whose undeclared imports can be masked by a developer's environment.
    for module in (
        "strands_main", "assistant_cli", "assistant_gateway.gateway",
        "assistant_gateway.interactive_apps.discord",
        "assistant_gateway.interactive_apps.telegram",
        "assistant_gateway.interactive_apps.whatsapp",
        "secure_tool_broker.service", "activity_collector.binary",
        "custom_agents.installed_permission_registry",
        "user_docs.service",
    ):
        importlib.import_module(module)
    runpy.run_path(str(ROOT / "mcp" / "skills_mcp.py"), run_name="runtime_install_smoke")

    from config_loader import load_config
    from custom_agents.conversation_store import ConversationStore
    from runtime_settings.memory_config import normalize_memory_config

    config = load_config(None, search_default_paths=False)
    normalize_memory_config(config.get("agent.memory", {}))
    with tempfile.TemporaryDirectory(prefix="ua-runtime-install-") as directory:
        store = ConversationStore(db_path=str(Path(directory) / "conversation.db"), artifacts_dir=Path(directory) / "conversation_artifacts")
        store.ensure_thread(
            conversation_id="install-smoke", team_id="install-smoke",
            owner_agent_id="manager", owner_agent_name="manager",
            requester_name="user", requester_id="user", root_task_id="task",
            subject_preview="Runtime installation check",
        )
        assert store.get_thread("install-smoke") is not None
    logger.info("Runtime-only imports, configuration, and SQLite persistence passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
