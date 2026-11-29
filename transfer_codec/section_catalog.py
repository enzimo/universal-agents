"""Static summary metadata for transfer archive sections: order, display titles, and encryption flags.

Shared by ``transfer_codec.export_requests``, ``secure_tool_broker.team_export_page``,
and ``team_transfer`` so presentation never imports ``team_transfer.registry``
or any runtime host. A static boundary test verifies that this catalog matches
``team_transfer.registry.TRANSFER_SECTIONS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class SectionSummary:
    """Display metadata for one transfer section."""

    name: str
    title: str
    encrypted: bool = False


TRANSFER_SECTION_CATALOG: Final[tuple[SectionSummary, ...]] = (
    SectionSummary("settings", "Settings"),
    SectionSummary("operator_secrets", "Secrets from team.env", encrypted=True),
    SectionSummary("control", "Team files and agent types"),
    SectionSummary("skills", "Skills"),
    SectionSummary("team_tools", "Added tools"),
    SectionSummary("mcp", "MCP connections"),
    SectionSummary("procedures", "Installed procedures"),
    SectionSummary("people", "People"),
    SectionSummary("access", "Access"),
    SectionSummary("objectives", "Objectives"),
    SectionSummary("schedules", "Schedules"),
    SectionSummary("pinned_memory", "Pinned memories"),
    SectionSummary("knowledge", "Knowledge pages"),
    SectionSummary("broker_credentials", "Stored sign-ins and keys", encrypted=True),
)

SECTION_TITLES: Final[dict[str, str]] = {
    entry.name: entry.title for entry in TRANSFER_SECTION_CATALOG
}


def section_title(section: str) -> str:
    return SECTION_TITLES.get(section, section)


__all__ = [
    "SECTION_TITLES",
    "SectionSummary",
    "TRANSFER_SECTION_CATALOG",
    "section_title",
]
