"""Shared test support for Phase 4 shared-work, change-ledger, team-view, decisions, and review suites."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import ReplayKey, VerifiedFrame
from custom_transport.protocol1.durable_receiver import DurableDelivery
from storage.backends import STORAGE_BACKEND_SQLITE
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository


def sqlite_settings(tmp_path: Path, name: str = "state.db") -> StorageSettings:
    """Build SQLite ``StorageSettings`` pointing at ``tmp_path / name``."""
    return StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
    )


def uuid7_like() -> str:
    """Return a valid UUIDv7-shaped string for deterministic protocol test frames."""
    raw = uuid.uuid4().hex
    return f"{raw[0:8]}-{raw[8:12]}-7{raw[13:16]}-a{raw[17:20]}-{raw[20:32]}"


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
    kind: GrantKind = GrantKind.ACCESS,
    lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
    for_person_id: Optional[str] = None,
    uses_remaining: Optional[int] = None,
    expires_at_utc: Optional[datetime] = None,
    task_id: Optional[str] = None,
    reason: str = "",
) -> GrantV1:
    """Build a ``GrantV1`` record concisely."""
    return GrantV1(
        grant_id=grant_id,
        team_id=team_id,
        kind=kind,
        subject=SubjectRefV1(kind=subject_kind, id=subject_id),
        target=TargetRefV1(kind=target_kind, id=target_id),
        level=level,
        lifetime=lifetime,
        granted_by=SubjectRefV1(kind=granted_by_kind, id=granted_by_id),
        created_at_utc=created_at_utc,
        for_person_id=for_person_id,
        uses_remaining=uses_remaining,
        expires_at_utc=expires_at_utc,
        task_id=task_id,
        reason=reason,
    )


def make_custody_request(
    *,
    team_id: str,
    task_id: str,
    root_task_id: str,
    now: datetime,
    parent_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    task_number: int = 1,
    origin: str = "gateway_chat",
    requester_id: str = "gateway_1",
    requester_target: str = "gateway",
    target_kind: str = "agent",
    target_id: str = "lead_1",
    dispatch_message_id: Optional[str] = None,
    authority_token: Optional[dict[str, Any]] = None,
    person_ref: Optional[str] = None,
    schedule_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    conversation_id: Optional[str] = None,
    copy_expires_at: Optional[datetime] = None,
    decisions_ahead_json: Optional[str] = None,
) -> NewTaskCustodyRequest:
    """Build a ``NewTaskCustodyRequest`` with concise defaults."""
    return NewTaskCustodyRequest(
        team_id=team_id,
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        request_id=request_id if request_id is not None else f"req_{root_task_id}",
        task_number=task_number,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=dispatch_message_id if dispatch_message_id is not None else f"msg_{task_id}",
        authority_token=authority_token,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=objective_id,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
        copy_expires_at=copy_expires_at if copy_expires_at is not None else now + timedelta(hours=1),
        now=now,
        decisions_ahead_json=decisions_ahead_json,
    )


def seed_custody_task(
    custody: TeamCustodyRepository,
    *,
    team_id: str,
    task_id: str,
    root_task_id: str,
    now: datetime,
    holder_agent_id: str = "lead_1",
    person_ref: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    task_number: int = 1,
    origin: str = "gateway_chat",
    requester_id: str = "gateway_1",
    requester_target: str = "gateway",
    target_kind: str = "agent",
    target_id: Optional[str] = None,
    dispatch_message_id: Optional[str] = None,
    authority_token: Optional[dict[str, Any]] = None,
    schedule_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    conversation_id: Optional[str] = None,
    copy_expires_at: Optional[datetime] = None,
    decisions_ahead_json: Optional[str] = None,
    claim: bool = True,
    claimant_runtime_id: str = "rt_1",
    claimant_agent_type: str = "TeamArchitect",
    claimant_roles: frozenset[str] = frozenset({"lead_host"}),
    claimant_agent_types: Optional[frozenset[str]] = None,
    claimant_session_role: str = "lead",
    custody_window_minutes: int = 10,
    progress_state: Optional[str] = None,
) -> Any:
    """Record a task request copy in ``TeamCustodyRepository`` and optionally claim it."""
    req = make_custody_request(
        team_id=team_id,
        task_id=task_id,
        root_task_id=root_task_id,
        now=now,
        parent_task_id=parent_task_id,
        request_id=request_id,
        task_number=task_number,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id if target_id is not None else holder_agent_id,
        dispatch_message_id=dispatch_message_id,
        authority_token=authority_token,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=objective_id,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
        copy_expires_at=copy_expires_at,
        decisions_ahead_json=decisions_ahead_json,
    )
    record = custody.record_task_request_copy(req)
    if claim:
        claim_result = custody.process_claim(
            team_id=team_id,
            task_id=task_id,
            claimant_agent_id=holder_agent_id,
            claimant_runtime_id=claimant_runtime_id,
            claimant_agent_type=claimant_agent_type,
            claimant_roles=claimant_roles,
            claimant_agent_types=(
                claimant_agent_types if claimant_agent_types is not None else frozenset({claimant_agent_type})
            ),
            claimant_session_role=claimant_session_role,
            custody_window={
                "started_at": now.isoformat(),
                "ends_at": (now + timedelta(minutes=custody_window_minutes)).isoformat(),
            },
            now=now,
        )
        record = claim_result
    if progress_state is not None:
        with custody._connect() as conn:
            conn.begin_write()
            conn.execute(
                "UPDATE team_services_task_custody SET progress_state = ? WHERE team_id = ? AND task_id = ?",
                (progress_state, team_id, task_id),
            )
            conn.commit()
    return record


def make_shared_work_verified(
    *,
    kind: str,
    body: dict[str, Any],
    team_id: str,
    agent_id: str = "agent_lead_1",
    agent_type: str = "TeamArchitect",
    cert_roles: tuple[str, ...] = ("lead_host",),
    has_session: bool = True,
    root_task_id: str = "root_a",
    request_id: str = "req_a",
    person_ref: Optional[str] = None,
    schedule_id: Optional[str] = None,
    bound_type: str = "root_task",
    has_authority: bool = True,
    installation: str = "inst_1",
    runtime: str = "rt_1",
) -> VerifiedFrame:
    """Build a ``VerifiedFrame`` for ``SharedWorkOperations.answer`` tests."""
    body_digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    idem_suffix = str(body.get("request_id") or "019a0000-0000-7000-8000-000000000001")
    idem_key = f"{kind}:{idem_suffix}"
    frame = SimpleNamespace(
        message_id="019a0000-0000-7000-8000-000000000001",
        idempotency_key=idem_key,
        kind=kind,
        issued_at="2026-12-07T19:00:00.000Z",
        expires_at="2026-12-07T19:05:00.000Z",
        issuer=SimpleNamespace(
            installation=installation, team=team_id, runtime=runtime, agent=agent_id, session="sess_1"
        ),
        audience=SimpleNamespace(installation=installation, team=team_id, target="team", id=team_id),
    )
    cert = SimpleNamespace(roles=cert_roles, agent_types=(agent_type,)) if cert_roles else None
    session = SimpleNamespace(agent=agent_id, agent_type=agent_type, agent_role="lead") if has_session else None
    authority = None
    if has_authority:
        authority = SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type=bound_type, id=root_task_id, request_id=request_id),
                person=person_ref,
                schedule_id=schedule_id,
            )
        )
    return VerifiedFrame(
        frame=frame,  # type: ignore[arg-type]
        body=body,
        raw={"kind": kind, "body": body, "idempotency_key": idem_key, "body_digest": body_digest},
        replay_key=ReplayKey(
            installation=installation,
            runtime=runtime,
            membership_epoch=1,
            message_id=idem_key,
        ),
        frame_digest="0" * 64,
        certificate=cert,  # type: ignore[arg-type]
        authority=authority,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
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
    verified = SimpleNamespace(
        frame=frame,
        body=body,
        raw=raw,
        certificate=SimpleNamespace(
            roles=cert_roles,
            agent_types=agent_types,
            connection_class=connection_class,
        ),
        session=session,
        authority=authority,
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


def sw_claim(
    ops: Any,
    make_verified: Any,
    task_id: str,
    call_id: str,
    resources: Sequence[str],
    reason: str,
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.claim`` request through ``ops.answer``."""
    body = {
        "task_id": task_id,
        "request_id": call_id,
        "resources": list(resources),
        "reason": reason,
    }
    return ops.answer(make_verified(kind="shared_work.claim", body=body, **verified_kwargs))


def sw_wait(
    ops: Any,
    make_verified: Any,
    task_id: str,
    call_id: str,
    on: dict[str, Any],
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.wait`` request through ``ops.answer``."""
    body = {"task_id": task_id, "request_id": call_id, "on": on}
    return ops.answer(make_verified(kind="shared_work.wait", body=body, **verified_kwargs))


def sw_release(
    ops: Any,
    make_verified: Any,
    task_id: str,
    claim_id: str,
    call_id: str,
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.release`` request through ``ops.answer``."""
    body = {"task_id": task_id, "claim_id": claim_id, "request_id": call_id}
    return ops.answer(make_verified(kind="shared_work.release", body=body, **verified_kwargs))


def sw_extend(
    ops: Any,
    make_verified: Any,
    task_id: str,
    claim_id: str,
    call_id: str,
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.extend`` request through ``ops.answer``."""
    body = {"task_id": task_id, "claim_id": claim_id, "request_id": call_id}
    return ops.answer(make_verified(kind="shared_work.extend", body=body, **verified_kwargs))


def sw_note(
    ops: Any,
    make_verified: Any,
    task_id: str,
    resource: str,
    text: str,
    call_id: str,
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.note`` request through ``ops.answer``."""
    body = {"task_id": task_id, "resource": resource, "text": text, "request_id": call_id}
    return ops.answer(make_verified(kind="shared_work.note", body=body, **verified_kwargs))


def sw_check(
    ops: Any,
    make_verified: Any,
    task_id: str,
    resources: Sequence[str],
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.check`` request through ``ops.answer``."""
    body = {"task_id": task_id, "resources": list(resources)}
    return ops.answer(make_verified(kind="shared_work.check", body=body, **verified_kwargs))


def sw_count(ops: Any, make_verified: Any, task_id: str, **verified_kwargs: Any) -> dict[str, Any]:
    """Send a ``shared_work.count`` request through ``ops.answer``."""
    return ops.answer(make_verified(kind="shared_work.count", body={"task_id": task_id}, **verified_kwargs))


def sw_list(
    ops: Any,
    make_verified: Any,
    task_id: str,
    *,
    offset: Optional[int] = None,
    limit: Optional[int] = None,
    **verified_kwargs: Any,
) -> dict[str, Any]:
    """Send a ``shared_work.list`` request through ``ops.answer``."""
    body: dict[str, Any] = {"task_id": task_id}
    if offset is not None:
        body["offset"] = offset
    if limit is not None:
        body["limit"] = limit
    return ops.answer(make_verified(kind="shared_work.list", body=body, **verified_kwargs))
