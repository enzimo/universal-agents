"""Narrow port exposing the team's current agent definitions to tools (C39).

Backed by ``custom_tools._ports.AGENT_TYPE_SOURCE_PORT`` wired in
``runtime_wiring/agent_tools.py`` so startup verification (``assert_ports_wired``)
and ``clear_all_ports`` cover it with no module-level mutable global.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from custom_tools._ports import AGENT_TYPE_SOURCE_PORT


def current_agent_type_map() -> Mapping[str, dict[str, Any]]:
    """Every agent type the team can start now, read from the definition catalogs."""
    return AGENT_TYPE_SOURCE_PORT.require()()


__all__ = ["current_agent_type_map"]
