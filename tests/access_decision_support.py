"""Shared helpers for access-decision, grant-seeding, and uncertain-store tests."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Optional

from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)


def build_grant(
    *,
    team_id: str,
    subject: SubjectRefV1,
    target: TargetRefV1,
    level: AccessLevel,
    granted_by: SubjectRefV1,
    created_at_utc: datetime,
    grant_id: str = "new",
    kind: GrantKind = GrantKind.ACCESS,
    lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
    for_person_id: Optional[str] = None,
    task_id: Optional[str] = None,
    uses_remaining: Optional[int] = None,
    expires_at_utc: Optional[datetime] = None,
    delegation_depth: Optional[int] = None,
    delegation_mode: Any = None,
    delegate_to: Any = None,
    for_agent_type: Optional[str] = None,
    action_digest: Optional[str] = None,
    custody_token: Optional[int] = None,
    reason: str = "",
) -> GrantV1:
    """Build a ``GrantV1`` from ``SubjectRefV1`` / ``TargetRefV1`` objects with concise defaults."""
    extra: dict[str, Any] = {}
    if delegation_depth is not None:
        extra["delegation_depth"] = delegation_depth
    if delegation_mode is not None:
        extra["delegation_mode"] = delegation_mode
    if delegate_to is not None:
        extra["delegate_to"] = delegate_to
    if for_agent_type is not None:
        extra["for_agent_type"] = for_agent_type
    if action_digest is not None:
        extra["action_digest"] = action_digest
    if custody_token is not None:
        extra["custody_token"] = custody_token
    return GrantV1(
        grant_id=grant_id,
        team_id=team_id,
        kind=kind,
        subject=subject,
        target=target,
        level=level,
        lifetime=lifetime,
        granted_by=granted_by,
        created_at_utc=created_at_utc,
        for_person_id=for_person_id,
        task_id=task_id,
        uses_remaining=uses_remaining,
        expires_at_utc=expires_at_utc,
        reason=reason,
        **extra,
    )


def grant_by_person(
    service: Any,
    person: Any,
    *,
    team_id: str,
    subject: SubjectRefV1,
    target: TargetRefV1,
    level: AccessLevel,
    created_at_utc: Optional[datetime] = None,
    granted_by: Optional[SubjectRefV1] = None,
    **kwargs: Any,
) -> Any:
    """Create and record a ``GrantV1`` via ``service.grant_by_person``."""
    by = granted_by if granted_by is not None else SubjectRefV1(kind=SubjectKind.USER, id=person.person_id)
    at = created_at_utc if created_at_utc is not None else service.clock()
    return service.grant_by_person(
        person,
        build_grant(
            team_id=team_id,
            subject=subject,
            target=target,
            level=level,
            granted_by=by,
            created_at_utc=at,
            **kwargs,
        ),
    )


def folder_target(path: str) -> TargetRefV1:
    """Shorthand ``TargetRefV1(kind=TargetKind.FOLDER, id=path)``."""
    return TargetRefV1(kind=TargetKind.FOLDER, id=path)


def tool_target(tool_id: str) -> TargetRefV1:
    """Shorthand ``TargetRefV1(kind=TargetKind.TOOL, id=tool_id)``."""
    return TargetRefV1(kind=TargetKind.TOOL, id=tool_id)


@contextmanager
def uncertain_store(monkeypatch, store, operation, *, committed=False, fail_on=1):
    original = getattr(store, operation)
    read = store.get_request
    outage = False
    calls = 0

    def uncertain_write(*args, **kwargs):
        nonlocal outage, calls
        calls += 1
        if calls != fail_on:
            return original(*args, **kwargs)
        if committed:
            original(*args, **kwargs)
        outage = True
        raise sqlite3.OperationalError("connection lost while saving the outcome")

    def unavailable_readback(key):
        if outage:
            raise sqlite3.OperationalError("the store is still unreachable")
        return read(key)

    with monkeypatch.context() as failure:
        failure.setattr(store, operation, uncertain_write)
        failure.setattr(store, "get_request", unavailable_readback)
        yield
