"""Pure skill front-matter metadata parsing helpers (DK layer)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

SKILL_TOOLS_METADATA_KEY = "ua-tools"


def declared_skill_tool_ids(metadata: Any, *, skill_name: str = "") -> list[str]:
    """The catalog tool ids a skill declares under ``ua-tools``, in order without repeats; [] when none or invalid."""

    if not isinstance(metadata, dict) or SKILL_TOOLS_METADATA_KEY not in metadata:
        return []
    value = metadata[SKILL_TOOLS_METADATA_KEY]
    if not isinstance(value, str):
        logger.warning(
            "A skill's ua-tools metadata is not a space-separated string; ignoring it. "
            "event=skill_tools_metadata_invalid skill_name=%s value_type=%s",
            skill_name,
            type(value).__name__,
        )
        return []
    return list(dict.fromkeys(value.split()))


__all__ = [
    "SKILL_TOOLS_METADATA_KEY",
    "declared_skill_tool_ids",
]
