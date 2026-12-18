"""Shared release definition root and prompt-placeholder constants (CP6a)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

RELEASE_DEFINITION_ROOT = Path(__file__).resolve().parents[1] / "ua_definitions"


class MESSAGE_FILL_NAME(StrEnum):
    SELF_AGENT_STATUS = "{{self_agent_status}}"
    AGENT_LIST = "{{agent_list}}"
    TEAM_ID = "{{team_id_undefined}}"


__all__ = [
    "MESSAGE_FILL_NAME",
    "RELEASE_DEFINITION_ROOT",
]
