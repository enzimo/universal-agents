"""Shared helpers for finding account links by credential key and formatting tool names.

Used by both the expiry janitor (``secure_tool_broker.janitor``) and agent file
capture (``secure_tool_broker.credential_capture``) so scope-ownership matching
and catalog display-name fallback live in one place.
"""

from __future__ import annotations

from typing import Any

from custom_messages.contracts.access_v2 import (
    AccountLinkStatus,
    AccountLinkV1,
    LinkOwnerKind,
)
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope


def tool_display_name(gate: Any, tool_id: str) -> str:
    """Return the catalog display name for ``tool_id``, falling back to ``tool_id``."""

    catalog = getattr(gate, "catalog", None)
    tool = catalog.tools.get(tool_id) if catalog is not None else None
    return tool.display_name if tool is not None else tool_id


def link_matches_scope(
    link: AccountLinkV1,
    scope: CredentialOwnerScope,
    credential_key: str,
) -> bool:
    """Return True when ``link`` belongs to ``scope`` and points at ``credential_key``."""

    if link.credential_key != credential_key:
        return False
    if scope.scope_kind == "user":
        return link.owner_kind is LinkOwnerKind.PERSON and link.owner_id == scope.owner_id
    if scope.scope_kind == "team":
        return link.owner_kind is LinkOwnerKind.TEAM and link.owner_id == scope.owner_id
    return False


def active_links_for_credential(
    links_store: Any,
    team_id: str,
    scope: CredentialOwnerScope,
    credential_key: str,
) -> list[AccountLinkV1]:
    """List active links (all purposes) in ``scope`` pointing at ``credential_key``.

    Results are sorted deterministically by ``(tool_id, purpose, link_id)``.
    """

    links = links_store.list_links(team_id, purpose=None, include_revoked=False)
    matched = [
        link
        for link in links
        if link.status is AccountLinkStatus.ACTIVE and link_matches_scope(link, scope, credential_key)
    ]
    matched.sort(key=lambda link: (link.tool_id, link.purpose.value, link.link_id))
    return matched


__all__ = [
    "active_links_for_credential",
    "link_matches_scope",
    "tool_display_name",
]
