"""Cross-layer port Protocols for broker-owned credential resolution and metadata reads (P33c, CP6a)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from ua_kernel.credential_scopes import CredentialOwnerScope


class BrokerCredentialResolutionPort(Protocol):
    """Port implemented by ``secure_tool_broker`` (DP6) for SSH secret field resolution."""

    def resolve_ssh_secret_field(
        self,
        credential_key: str,
        field_name: str,
        *,
        owner_scope_kind: str,
        owner_id: str,
        team_id: str,
    ) -> str | None:
        """Resolve one SSH credential field for ``owner_scope_kind`` or return ``None`` when unset."""


class BrokerCredentialMetadataPort(Protocol):
    """Port implemented by ``secure_tool_broker.credential_catalog`` (DP6) for metadata-only reads."""

    def read_credential_metadata_readonly(
        self,
        credential_key: str,
        *,
        scope: CredentialOwnerScope,
        fallback_db_path: Path | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None: ...


__all__ = [
    "BrokerCredentialMetadataPort",
    "BrokerCredentialResolutionPort",
]
