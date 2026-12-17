"""Cross-layer port Protocol for broker-owned credential resolution (P33c)."""

from __future__ import annotations

from typing import Protocol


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


__all__ = ["BrokerCredentialResolutionPort"]
