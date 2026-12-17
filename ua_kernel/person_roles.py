"""Standard person role identifiers and pure normalization helpers."""

from __future__ import annotations

from typing import Iterable

PERSON_ROLE_OWNER = "owner"
PERSON_ROLE_ADMIN = "admin"
PERSON_ROLE_MEMBER = "member"
PERSON_ROLES = (PERSON_ROLE_OWNER, PERSON_ROLE_ADMIN, PERSON_ROLE_MEMBER)
ADMINISTRATOR_ROLES = frozenset({PERSON_ROLE_OWNER, PERSON_ROLE_ADMIN})
# Each group must keep at least one active holder once it has one: the last
# owner, and the last administrator (owner or admin), cannot be removed.
ROLES_THAT_KEEP_A_HOLDER: tuple[tuple[str, ...], ...] = (
    (PERSON_ROLE_OWNER,),
    (PERSON_ROLE_OWNER, PERSON_ROLE_ADMIN),
)


def normalized_roles(roles: Iterable[str]) -> frozenset[str]:
    return frozenset(str(role).strip().lower() for role in roles if str(role).strip())


def effective_roles(roles: Iterable[str]) -> tuple[str, ...]:
    """The roles with what they imply: an owner is also an administrator."""

    held = set(normalized_roles(roles))
    if PERSON_ROLE_OWNER in held:
        held.add(PERSON_ROLE_ADMIN)
    return tuple(sorted(held))


def is_owner(roles: Iterable[str]) -> bool:
    return PERSON_ROLE_OWNER in normalized_roles(roles)


def is_administrator(roles: Iterable[str]) -> bool:
    """Whether the roles make a person a team administrator (owners are)."""

    return bool(ADMINISTRATOR_ROLES & normalized_roles(roles))


def parse_person_role(text: str) -> str | None:
    role = str(text or "").strip().lower()
    return role if role in PERSON_ROLES else None


__all__ = [
    "ADMINISTRATOR_ROLES",
    "PERSON_ROLES",
    "PERSON_ROLE_ADMIN",
    "PERSON_ROLE_MEMBER",
    "PERSON_ROLE_OWNER",
    "ROLES_THAT_KEEP_A_HOLDER",
    "effective_roles",
    "is_administrator",
    "is_owner",
    "normalized_roles",
    "parse_person_role",
]
