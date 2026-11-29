"""Pure section-version readability checks and explicit record-upgrade dispatch.

Shared by ``secure_tool_broker.credential_transfer_api`` and ``team_transfer.sections``
so each owner keeps its own upgrade table while producing identical operator-facing
version refusal messages.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any

from transfer_codec.container import TransferFileError
from transfer_codec.format import SectionDocumentV1

SectionRecords = list[dict[str, Any]]
RecordUpgrade = Callable[[SectionRecords], SectionRecords]


def readable_version_problem(
    section: str,
    stored: int,
    version: int,
    *,
    supported_sources: Collection[int] = (),
    exported_by: str | None = None,
) -> str:
    """Why this version cannot read ``section`` at ``stored``, or empty when it can.

    It reads ``version`` and the older source versions with explicit conversion
    steps. A release can change the same section more than once, so a previous
    release's source version need not be numerically adjacent to this one.
    One message for every section, plain and encrypted, so the operator always
    learns how to continue. Older exports may need several intermediate
    releases; the transfer guide owns the release-specific paths.
    """

    valid_sources = {source for source in supported_sources if source < version}
    if stored == version or stored in valid_sources:
        return ""
    accepted = sorted({version, *valid_sources})
    readable = f"version {version} only"
    if len(accepted) > 1:
        readable = (
            "versions "
            + ", ".join(str(source) for source in accepted[:-1])
            + f" and {accepted[-1]}"
        )
    found = (
        f"This file's {section} section is version {stored}, but this version of Universal Agents reads "
        f"{readable}."
    )
    release = f" ({exported_by})" if exported_by else ""
    if stored > version:
        return f"{found} The file was exported by a newer release{release}: import it with that release or a later one."
    return (
        f"{found} The file was exported by an older release{release}: import it into a newer release that can read it "
        "and export the team again there. Repeat with newer releases until this release can read the file. "
        "See the 'Moving a team to a new version' guide for the required releases."
    )


def upgrade_section_records(
    document: SectionDocumentV1,
    version: int,
    upgrades: Mapping[tuple[int, int], RecordUpgrade],
    *,
    exported_by: str | None = None,
) -> SectionRecords:
    """Return ``document.records`` converted to ``version`` using ``upgrades``."""

    stored = document.schema_version
    supported = {source for source, target in upgrades if target == version}
    problem = readable_version_problem(
        document.section,
        stored,
        version,
        supported_sources=supported,
        exported_by=exported_by,
    )
    if problem:
        raise TransferFileError(problem)
    if stored == version:
        return list(document.records)
    return upgrades[(stored, version)](list(document.records))


__all__ = [
    "RecordUpgrade",
    "readable_version_problem",
    "upgrade_section_records",
]
