"""Team-services publisher for signed protocol 1 ``block_list`` state records (11A.13).

Writes ``UA1_BLOCK_LIST_<team>`` under key ``<team>`` with:

- every active ``GrantKind.BLOCK`` in the team's access store, expanded across tool sets
  and roles into concrete ``tool_id`` / subject entries so remote hosts need neither the
  tool catalog's set definitions nor the team's role directory;
- every person whose standing is ``disabled`` or ``removed`` (by opaque ``person_ref``) so
  remote hosts stop that person's active tasks immediately upon observing the update.

Publishes at startup, whenever the team's access store version or people-standing snapshot
changes, and periodically within ``fresh_seconds`` (900 s; refreshed every 600 s by
default) even when nothing changed so remote hosts running ``fresh_check`` tools maintain
a fresh block list.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional

from access_catalog.catalog import ToolCatalog
from access_control.entities import agent_type_of
from ua_kernel.person_roles import effective_roles
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import (
    GrantKind,
    GrantStatus,
    GrantV1,
    PersonStanding,
    SubjectKind,
    TargetKind,
)
from custom_messages.wire.kinds import STATE_RECORDS
from custom_transport.protocol1.state_records import StateRecords, rising_sequence
from storage.access_repository import AccessRepository

_LOGGER = logging.getLogger(__name__)

BLOCK_LIST_RECORD = "block_list"
# Re-sign proactively well before the 900 s fresh_seconds limit so connected hosts never
# observe a stale block list between refreshes.
DEFAULT_BLOCK_LIST_REFRESH_SECONDS = 600
_MAX_BLOCK_LIST_ITEMS = 1000
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_TOOL_ID_RE = re.compile(r"^(fn|cli|http|mcp|procedure|code):[a-z0-9][a-z0-9_.-]{0,95}$")
_OPERATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}$")


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _block_entry_id(base_grant_id: str, suffix: Optional[str]) -> str:
    """Build a deterministic, schema-valid ``record_id`` (<= 128 chars) for an expanded block."""

    candidate = base_grant_id if suffix is None else f"{base_grant_id}:{suffix}"
    if len(candidate) <= 128 and _RECORD_ID_RE.fullmatch(candidate):
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:24]
    prefix = re.sub(r"[^A-Za-z0-9_.:-]", "_", base_grant_id)[:96].lstrip("_.:-") or "blk"
    return f"{prefix}:{digest}"[:128]


def _expand_target(grant: GrantV1, catalog: ToolCatalog) -> list[tuple[str, Optional[str]]]:
    """Expand a block's target into ``(tool_id, operation)`` pairs valid for ``block_list``."""

    kind = grant.target.kind
    target_id = grant.target.id
    if kind is TargetKind.TOOL:
        return [(target_id, None)] if _TOOL_ID_RE.fullmatch(target_id) else []
    if kind is TargetKind.OPERATION:
        if "#" not in target_id:
            return []
        tool_id, operation = target_id.split("#", 1)
        if not _TOOL_ID_RE.fullmatch(tool_id) or not _OPERATION_RE.fullmatch(operation):
            return []
        return [(tool_id, operation)]
    if kind is TargetKind.TOOL_SET:
        tool_ids = sorted(
            tool.tool_id
            for tool in catalog.tools.values()
            if target_id in tool.tool_sets and _TOOL_ID_RE.fullmatch(tool.tool_id)
        )
        return [(tool_id, None) for tool_id in tool_ids]
    # Folder/file/credential blocks are not tool_ids in block_list.schema.json.
    return []


def _expand_subject(
    grant: GrantV1,
    *,
    team_id: str,
    people_by_id: Mapping[str, PersonNow],
    agent_types_for_role: Optional[Callable[[str], Iterable[str]]] = None,
) -> list[dict[str, Any]]:
    """Expand a block's subject into ``block_list.schema.json`` subject objects."""

    kind = grant.subject.kind
    subject_id = grant.subject.id
    if kind is SubjectKind.TEAM:
        return [{"kind": "team"}]
    if kind is SubjectKind.AGENT_TYPE:
        agent_type = agent_type_of(team_id, subject_id) or subject_id
        return [{"kind": "agent_type", "agent_type": agent_type}]
    if kind is SubjectKind.AGENT:
        return [{"kind": "agent", "agent": subject_id}]
    if kind is SubjectKind.USER:
        person = people_by_id.get(subject_id)
        if person is None or not person.person_ref:
            _LOGGER.warning(
                "Skipped user block in team block_list because person_ref is unknown. "
                "event=block_list_unknown_user_ref grant_id=%s person_id=%s",
                grant.grant_id,
                subject_id,
            )
            return []
        return [{"kind": "person", "person": person.person_ref}]
    if kind is SubjectKind.SCHEDULE:
        schedule_id = subject_id.split("/", 1)[-1]
        if not _RECORD_ID_RE.fullmatch(schedule_id):
            return []
        return [{"kind": "schedule", "schedule_id": schedule_id}]
    if kind is SubjectKind.ROLE:
        role_name = agent_type_of(team_id, subject_id) or subject_id
        subjects: list[dict[str, Any]] = []
        seen_people: set[str] = set()
        for person in sorted(people_by_id.values(), key=lambda p: p.person_ref or p.person_id):
            if role_name in effective_roles(person.roles) and person.person_ref and person.person_ref not in seen_people:
                seen_people.add(person.person_ref)
                subjects.append({"kind": "person", "person": person.person_ref})
        if agent_types_for_role is not None:
            for agent_type in sorted({str(t).strip() for t in agent_types_for_role(role_name) if str(t).strip()}):
                subjects.append({"kind": "agent_type", "agent_type": agent_type})
        return subjects
    return []


def _grant_active_at(grant: GrantV1, now: datetime) -> bool:
    if grant.status is not GrantStatus.ACTIVE:
        return False
    if grant.expires_at_utc is not None and _utc(grant.expires_at_utc) <= _utc(now):
        return False
    return True


def build_block_list_body(
    *,
    team_id: str,
    grants: Iterable[GrantV1],
    people: PeopleDirectory,
    catalog: ToolCatalog,
    now: datetime,
    agent_types_for_role: Optional[Callable[[str], Iterable[str]]] = None,
) -> dict[str, Any]:
    """Build a schema-valid ``block_list.schema.json`` body from current team state."""

    now_utc = _utc(now)
    people_by_id = people.people()

    departed_people: list[dict[str, str]] = []
    seen_person_refs: set[str] = set()
    for person in sorted(people_by_id.values(), key=lambda p: p.person_ref or p.person_id):
        if person.standing not in {PersonStanding.DISABLED, PersonStanding.REMOVED}:
            continue
        if not person.person_ref or person.person_ref in seen_person_refs:
            continue
        seen_person_refs.add(person.person_ref)
        departed_people.append({"person": person.person_ref, "standing": person.standing.value})

    if len(departed_people) > _MAX_BLOCK_LIST_ITEMS:
        _LOGGER.error(
            "Departed people count exceeded block_list schema limit; truncating. "
            "event=block_list_people_truncated team=%s count=%d limit=%d",
            team_id,
            len(departed_people),
            _MAX_BLOCK_LIST_ITEMS,
        )
        departed_people = departed_people[:_MAX_BLOCK_LIST_ITEMS]

    active_blocks = sorted(
        (g for g in grants if g.kind is GrantKind.BLOCK and _grant_active_at(g, now_utc)),
        key=lambda g: g.grant_id,
    )

    entries: list[dict[str, Any]] = []
    seen_block_ids: set[str] = set()
    for grant in active_blocks:
        targets = _expand_target(grant, catalog)
        if not targets:
            continue
        subjects = _expand_subject(
            grant,
            team_id=team_id,
            people_by_id=people_by_id,
            agent_types_for_role=agent_types_for_role,
        )
        if not subjects:
            continue

        # Agent-created blocks stay scoped to their request and person; people's and
        # administrators' blocks carry no ``request`` and apply team-wide.
        request_scope: Optional[dict[str, str]] = None
        if grant.granted_by.kind in {SubjectKind.AGENT, SubjectKind.AGENT_TYPE}:
            if not grant.task_id or not grant.for_person_id:
                _LOGGER.warning(
                    "Skipped agent-created block in team block_list because task_id or for_person_id is missing. "
                    "event=block_list_agent_block_unscoped grant_id=%s",
                    grant.grant_id,
                )
                continue
            scoped_person = people_by_id.get(grant.for_person_id)
            if scoped_person is None or not scoped_person.person_ref:
                continue
            if not _RECORD_ID_RE.fullmatch(grant.task_id):
                continue
            request_scope = {
                "root_task_id": grant.task_id,
                "person": scoped_person.person_ref,
            }

        single = len(targets) == 1 and len(subjects) == 1
        idx = 0
        for subject in subjects:
            for tool_id, operation in targets:
                block_id = _block_entry_id(grant.grant_id, None if single else str(idx))
                idx += 1
                while block_id in seen_block_ids:
                    block_id = _block_entry_id(grant.grant_id, f"d{idx}")
                    idx += 1
                seen_block_ids.add(block_id)
                item: dict[str, Any] = {
                    "block_id": block_id,
                    "subject": dict(subject),
                    "tool_id": tool_id,
                }
                if operation is not None:
                    item["operation"] = operation
                if request_scope is not None:
                    item["request"] = dict(request_scope)
                entries.append(item)

    if len(entries) > _MAX_BLOCK_LIST_ITEMS:
        _LOGGER.error(
            "Expanded block_list entries exceeded schema limit; truncating. "
            "event=block_list_entries_truncated team=%s count=%d limit=%d",
            team_id,
            len(entries),
            _MAX_BLOCK_LIST_ITEMS,
        )
        entries = entries[:_MAX_BLOCK_LIST_ITEMS]

    return {
        "team": team_id,
        "blocks": entries,
        "people": departed_people,
    }


def _body_digest(body: Mapping[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TeamBlockListPublisher:
    """Signs and publishes ``UA1_BLOCK_LIST_<team>`` from the team's access store."""

    def __init__(
        self,
        *,
        team_id: str,
        access_repository: AccessRepository,
        people: PeopleDirectory,
        catalog_fn: Callable[[], ToolCatalog],
        records_fn: Callable[[], Optional[StateRecords]],
        agent_types_for_role: Optional[Callable[[str], Iterable[str]]] = None,
        on_access_version_changed: Optional[Callable[[], Any]] = None,
        refresh_interval_seconds: int = DEFAULT_BLOCK_LIST_REFRESH_SECONDS,
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._access_repository = access_repository
        self._people = people
        self._catalog_fn = catalog_fn
        self._records_fn = records_fn
        self._agent_types_for_role = agent_types_for_role
        self._on_access_version_changed = on_access_version_changed
        self._refresh_interval = timedelta(seconds=max(1, int(refresh_interval_seconds)))
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._logger = logger

        self._lock = asyncio.Lock()
        self._last_sequence: int = 0
        self._initialized_from_bucket: bool = False
        self._last_published_at: Optional[datetime] = None
        self._last_body_digest: Optional[str] = None
        self._last_access_version: Optional[int] = None

    async def _seed_sequence_from_bucket(self, records: StateRecords) -> None:
        if self._initialized_from_bucket:
            return
        raw = await records.raw(BLOCK_LIST_RECORD, self._team_id)
        if raw is not None:
            try:
                doc = json.loads(raw[1])
                seq = doc.get("sequence")
                if isinstance(seq, int) and seq > self._last_sequence:
                    self._last_sequence = seq
            except (ValueError, TypeError):
                pass
        self._initialized_from_bucket = True

    async def publish(self, *, force: bool = False) -> bool:
        """Publish a signed ``block_list`` if forced, changed, or due for periodic re-signing."""

        async with self._lock:
            records = self._records_fn()
            if records is None:
                return False
            now = _utc(self._clock())
            await self._seed_sequence_from_bucket(records)

            access_version, grants = await asyncio.to_thread(self._snapshot_access_state)
            version_changed = (
                self._last_access_version is not None and access_version != self._last_access_version
            )
            body = await asyncio.to_thread(
                build_block_list_body,
                team_id=self._team_id,
                grants=grants,
                people=self._people,
                catalog=self._catalog_fn(),
                now=now,
                agent_types_for_role=self._agent_types_for_role,
            )
            digest = _body_digest(body)
            due_for_refresh = (
                self._last_published_at is None
                or (now - self._last_published_at) >= self._refresh_interval
            )
            content_changed = digest != self._last_body_digest

            published = False
            if force or content_changed or due_for_refresh:
                spec = STATE_RECORDS[BLOCK_LIST_RECORD]
                lifetime = int(spec.max_lifetime_seconds or (7 * 24 * 60 * 60))
                sequence = rising_sequence(self._last_sequence, now)
                document = records.signed(
                    BLOCK_LIST_RECORD,
                    self._team_id,
                    body,
                    sequence=sequence,
                    issued_at=now,
                    expires_at=now + timedelta(seconds=lifetime),
                )
                await records.put(BLOCK_LIST_RECORD, self._team_id, document)
                self._last_sequence = sequence
                self._last_published_at = now
                self._last_body_digest = digest
                published = True
                self._logger.info(
                    "Published team block_list. event=team_block_list_published "
                    "team=%s sequence=%d blocks=%d people=%d reason=%s",
                    self._team_id,
                    sequence,
                    len(body["blocks"]),
                    len(body["people"]),
                    "forced" if force else ("changed" if content_changed else "refresh"),
                )

            self._last_access_version = access_version

        if version_changed and self._on_access_version_changed is not None:
            result = self._on_access_version_changed()
            if asyncio.iscoroutine(result):
                await result
        return published

    def _snapshot_access_state(self) -> tuple[int, list[GrantV1]]:
        return (
            self._access_repository.version(self._team_id),
            self._access_repository.list_team(self._team_id),
        )

    async def prepare(self) -> None:
        """Startup publish before ``team_services`` begins serving."""

        await self.publish(force=True)

    async def maintain(self) -> bool:
        """Periodic upkeep pass: publish immediately on change or within ``fresh_seconds``."""

        return await self.publish(force=False)


__all__ = [
    "BLOCK_LIST_RECORD",
    "DEFAULT_BLOCK_LIST_REFRESH_SECONDS",
    "TeamBlockListPublisher",
    "build_block_list_body",
]
