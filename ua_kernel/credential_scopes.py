"""Canonical credential catalog owner scope value object shared across broker, execution, and agents (CP6a)."""

from __future__ import annotations

from dataclasses import dataclass

_SCOPE_KINDS = frozenset({"user", "team", "system"})


@dataclass(frozen=True)
class CredentialOwnerScope:
    """Who owns a catalog row: a person, the team, or the broker itself.

    There is no default owner. Every catalog read and write names one, from the
    signed tool context or an account link, so one person's credentials can
    never land in another's rows by omission.
    """

    scope_kind: str
    owner_id: str

    def __post_init__(self) -> None:
        kind = str(self.scope_kind or "").strip().lower()
        owner = str(self.owner_id or "").strip()
        if kind not in _SCOPE_KINDS:
            raise ValueError(f"Unsupported credential scope: {kind or '<empty>'}")
        if not owner or len(owner) > 192 or any(ord(char) < 32 or ord(char) == 127 for char in owner):
            raise ValueError("credential owner_id must be a stable non-empty identifier without control characters")
        object.__setattr__(self, "scope_kind", kind)
        object.__setattr__(self, "owner_id", owner)

    @classmethod
    def user(cls, canonical_user_id: str) -> CredentialOwnerScope:
        return cls("user", canonical_user_id)

    @classmethod
    def team(cls, team_id: str) -> CredentialOwnerScope:
        return cls("team", team_id)

    @classmethod
    def system(cls, owner_id: str = "broker") -> CredentialOwnerScope:
        return cls("system", owner_id)


__all__ = ["CredentialOwnerScope"]
