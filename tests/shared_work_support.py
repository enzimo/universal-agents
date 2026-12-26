"""Shared test support for Phase 4 shared-work, change-ledger, team-view, access, and review suites.

Custody-row builders (``make_new_custody_request``, ``seed_custody_task``) live canonically in
``tests.protocol1_custody_support`` and are re-exported here via thin adapters so every test suite
shares one source of truth for ``NewTaskCustodyRequest`` and ``process_claim`` fields.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_transport.protocol1.ids import new_message_id
from storage.protocol1_durable_types import DurableDelivery
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission
from storage.team_custody_repository import NewTaskCustodyRequest
from tests.access_decision_support import build_grant
from tests.protocol1_custody_support import make_new_custody_request, seed_custody_task
from tests.team_services_support import make_test_verified_frame


def sqlite_settings(tmp_path: Path, name: str = "state.db") -> StorageSettings:
    """Build SQLite ``StorageSettings`` pointing at ``tmp_path / name``."""
    return StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
    )


def uuid7_like() -> str:
    """Return a time-ordered UUIDv7 string for protocol test frames."""
    return new_message_id()


class FakePeopleDirectory(PeopleDirectory):
    """Lightweight in-memory ``PeopleDirectory`` mapping ``person_ref`` -> ``PersonNow``."""

    def __init__(self, team_id: str, records: dict[str, Any]) -> None:
        self.team_id = team_id
        self._records = dict(records)

    def person_by_ref(self, ref: str) -> Optional[Any]:
        return self._records.get(ref)

    def person_ref(self, person_id: str) -> Optional[str]:
        for ref, rec in self._records.items():
            if getattr(rec, "person_id", None) == person_id:
                return ref
        return None


class StubJetStream:
    """Minimal JetStream stub capturing published ``(subject, payload)`` tuples."""

    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    async def publish(self, subject: str, payload: bytes, **_kwargs: object) -> SimpleNamespace:
        self.published.append((subject, payload))
        return SimpleNamespace(stream="TEST", seq=len(self.published))

    def decoded_frames(self) -> list[dict[str, Any]]:
        return [json.loads(raw.decode("utf-8")) for _subj, raw in self.published]


class StubBlobService:
    """Minimal blob service stub recording ``put_and_register`` calls."""

    def __init__(self) -> None:
        self.stored: list[tuple[bytes, Any, str, str]] = []

    async def put_and_register(
        self,
        data: bytes,
        owner: Any,
        *,
        media_type: str = "application/octet-stream",
        name: str = "",
    ) -> dict[str, Any]:
        from custom_transport.protocol1.blobs import sha256_unpadded

        self.stored.append((data, owner, media_type, name))
        return {
            "sha256": sha256_unpadded(data),
            "size": len(data),
            "media_type": media_type,
            "name": name or "blob.json",
        }


class StubStopper:
    """Minimal ``TeamTaskStopper`` stub recording ``stop_root_tree`` invocations."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def stop_root_tree(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class DummyTeamView:
    """Minimal ``TeamViewWriter`` stub recording ``sync_record`` tuples."""

    def __init__(self) -> None:
        self.startup_reconciled = True
        self.synced: list[tuple[str, Any]] = []

    async def sync_record(self, record: Any, *, now: datetime) -> None:
        self.synced.append((record.task_id, record.state))

    async def reconcile_startup(self, *, now: datetime) -> None:
        self.startup_reconciled = True

    async def flush_dirty_and_expired(self, *, now: datetime) -> None:
        return None


def make_team_person(
    *,
    team_id: str,
    person_id: str,
    person_ref: Optional[str] = None,
    display_name: Optional[str] = None,
    standing: PersonStanding = PersonStanding.ACTIVE,
    roles: Sequence[str] = ("member",),
    changed_at_utc: Optional[datetime] = None,
) -> TeamPersonV1:
    """Build a ``TeamPersonV1`` record with sensible test defaults."""
    return TeamPersonV1(
        team_id=team_id,
        person_id=person_id,
        standing=standing,
        roles=list(roles),
        display_name=display_name or person_id,
        person_ref=person_ref,
        changed_at_utc=changed_at_utc or datetime(2026, 12, 7, 19, 0, 0, tzinfo=timezone.utc),
    )


def make_grant(
    *,
    grant_id: str,
    team_id: str,
    subject_kind: SubjectKind,
    subject_id: str,
    target_kind: TargetKind,
    target_id: str,
    level: AccessLevel,
    created_at_utc: datetime,
    granted_by_id: str = "admin_1",
    granted_by_kind: SubjectKind = SubjectKind.USER,
    **extra: Any,
) -> GrantV1:
    """Build a ``GrantV1`` via canonical ``access_decision_support.build_grant``."""
    return build_grant(
        grant_id=grant_id,
        team_id=team_id,
        subject=SubjectRefV1(kind=subject_kind, id=subject_id),
        target=TargetRefV1(kind=target_kind, id=target_id),
        level=level,
        granted_by=SubjectRefV1(kind=granted_by_kind, id=granted_by_id),
        created_at_utc=created_at_utc,
        **extra,
    )


def make_custody_request(
    *,
    team_id: str,
    task_id: str,
    root_task_id: str,
    now: datetime,
    parent_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    origin: str = "gateway_chat",
    requester_id: str = "gateway_1",
    requester_target: str = "gateway",
    target_kind: str = "agent",
    target_id: str = "lead_1",
    dispatch_message_id: Optional[str] = None,
    copy_expires_at: Optional[datetime] = None,
    **overrides: Any,
) -> NewTaskCustodyRequest:
    """Build a ``NewTaskCustodyRequest`` via canonical ``protocol1_custody_support.make_new_custody_request``."""
    return make_new_custody_request(
        task_id,
        team_id=team_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        request_id=request_id if request_id is not None else f"req_{root_task_id}",
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=dispatch_message_id if dispatch_message_id is not None else f"msg_{task_id}",
        copy_expires_at=copy_expires_at if copy_expires_at is not None else now + timedelta(hours=1),
        now=now,
        **overrides,
    )


def make_durable_delivery(
    *,
    installation: str,
    team_id: str,
    kind: str,
    body: dict[str, Any],
    now: datetime,
    issuer_runtime: str,
    cert_roles: tuple[str, ...],
    issuer_agent: Optional[str] = None,
    session: Any = None,
    authority: Any = None,
    raw_authority: Optional[dict[str, Any]] = None,
    audience_target: str = "team",
    audience_id: Optional[str] = None,
    receiver_scope: str = "team_services:work.team",
    causation_id: Optional[str] = None,
    issued_at_iso: bool = True,
    expires_hours: Optional[int] = 1,
    agent_types: tuple[str, ...] = ("Worker",),
    connection_class: str = "connected",
) -> DurableDelivery:
    """Build a ``DurableDelivery`` with a synthetic ``VerifiedFrame`` and ``ReplayAdmission``."""
    msg_id = uuid7_like()
    aud_id = audience_id if audience_id is not None else team_id
    issued_at: Any = format_timestamp(now) if issued_at_iso else now
    exp_dt = now + timedelta(hours=expires_hours) if expires_hours is not None else None
    expires_at: Any = (format_timestamp(exp_dt) if issued_at_iso else exp_dt) if exp_dt is not None else None
    frame = SimpleNamespace(
        message_id=msg_id,
        kind=kind,
        issuer=SimpleNamespace(
            installation=installation,
            team=team_id,
            runtime=issuer_runtime,
            agent=issuer_agent,
            session="sess_1" if issuer_agent else None,
        ),
        audience=SimpleNamespace(
            installation=installation,
            team=team_id,
            target=audience_target,
            id=aud_id,
        ),
        causation_id=causation_id,
        idempotency_key=f"{kind}:{msg_id}",
        issued_at=issued_at,
        expires_at=expires_at,
    )
    raw: dict[str, Any] = {"kind": kind, "message_id": msg_id, "body": body}
    if raw_authority is not None:
        raw["authority"] = raw_authority
    verified = make_test_verified_frame(
        kind,
        body,
        frame=frame,
        raw=raw,
        certificate=SimpleNamespace(
            installation=installation,
            runtime=issuer_runtime,
            roles=cert_roles,
            agent_types=agent_types,
            connection_class=connection_class,
        ),
        session=session,
        authority=authority,
        strict=False,
    )
    admission = ReplayAdmission(
        receiver_scope=receiver_scope,
        installation=installation,
        runtime=issuer_runtime,
        membership_epoch=1,
        message_id=msg_id,
        kind=kind,
        frame_digest=f"digest:{msg_id}",
        idempotency_key=f"{kind}:{msg_id}",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(days=7),
    )
    return DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=SimpleNamespace(),
        stored_at=now,
        arrived_on=f"ua.v1.{installation}.{team_id}.work.team",
    )


def make_people_records(
    team_id: str,
    entries: Sequence[tuple[str, str, tuple[str, ...], PersonStanding]],
) -> FakePeopleDirectory:
    """Build a ``FakePeopleDirectory`` from ``(person_id, person_ref, roles, standing)`` tuples."""
    return FakePeopleDirectory(
        team_id,
        {
            ref: PersonNow(person_id=pid, person_ref=ref, roles=roles, standing=standing)
            for pid, ref, roles, standing in entries
        },
    )


__all__ = [
    "DummyTeamView",
    "FakePeopleDirectory",
    "StubBlobService",
    "StubJetStream",
    "StubStopper",
    "make_custody_request",
    "make_durable_delivery",
    "make_grant",
    "make_people_records",
    "make_team_person",
    "seed_custody_task",
    "sqlite_settings",
    "uuid7_like",
]
