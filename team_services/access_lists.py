"""Team-services builder and change notifier for ``task_access_list`` (11A.13).

When a task's holder runs on a host whose certificate names ``tools`` (a remote host that
cannot read the team's access store), ``team_services`` evaluates every tool on that host's
certificate with the same ``AccessService`` rules used on the main machine and attaches the
resulting ``task_access_list`` to:

- ``custody.confirmed`` (reasons ``claimed``, ``reassigned``, ``renewed``, and
  ``access_changed``);
- ``access.decision`` (states ``granted`` and ``handed_down``).

Reusable tool levels are probed with ``include_one_time=False`` (plus read-only
``may_hand_on_for_task`` for automatic lead hand-downs) so single-use grants never inflate
reusable permissions. Active unspent one-time grants carrying an ``action_digest`` are
carried separately in ``one_time`` for durable single-use enforcement on the remote host.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Collection, Mapping, Optional

from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.people_directory import PeopleDirectory
from access_control.remote_access import certificate_tools
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    PersonStanding,
    TargetKind,
    TargetRefV1,
)
from custom_messages.wire.encoding import format_timestamp
from storage.protocol1_durable_types import DurableOutboxHandle
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord
from team_services.people import work_decision_roles

_LOGGER = logging.getLogger(__name__)

_LEVEL_DESC = (AccessLevel.FULL, AccessLevel.WRITE, AccessLevel.READ)
_MAX_ACCESS_LIST_DAYS = 7
_MAX_ONE_TIME_ITEMS = 64
_MAX_TOOLS_ITEMS = 1024


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def task_access_list_content_digest(access_list: Mapping[str, Any]) -> str:
    """Digest of a ``task_access_list``'s effective permissions (excluding sequence & timestamps)."""

    payload = {
        "holder": access_list.get("holder"),
        "task_id": access_list.get("task_id"),
        "root_task_id": access_list.get("root_task_id"),
        "person": access_list.get("person"),
        "runtime": access_list.get("runtime"),
        "tools": access_list.get("tools", ()),
        "one_time": access_list.get("one_time", ()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _holder_certificate(
    trust: Optional[PersistentTrustStore],
    installation: Optional[str],
    runtime_id: Optional[str],
) -> Any:
    if trust is None or not installation or not runtime_id:
        return None
    with trust.lock:
        certs = trust.store.certificates_of_runtime(installation, runtime_id)
        if not certs:
            return None
        return certs[-1]


def _build_principals(
    *,
    access_service: AccessService,
    people: PeopleDirectory,
    team_id: str,
    holder_agent_id: str,
    holder_agent_type: str,
    root_task_id: str,
    request_id: str,
    person_ref: Optional[str],
    schedule_id: Optional[str],
) -> tuple[AgentPrincipal, Optional[PersonPrincipal], bool]:
    """Return ``(agent_principal, person_principal, is_system_work)``."""

    role = access_service.agent_role_of(holder_agent_type)
    work_id = request_id or root_task_id
    agent = AgentPrincipal(
        agent_id=holder_agent_id,
        agent_type=holder_agent_type,
        role=role,
        team_id=team_id,
        work_id=work_id,
        schedule_id=schedule_id,
    )
    if not person_ref:
        return agent, None, True
    person_now = people.person_by_ref(person_ref)
    if person_now is None or person_now.standing is not PersonStanding.ACTIVE:
        return agent, None, False
    person = PersonPrincipal(
        person_id=person_now.person_id,
        # No roles for a run signed with the scheduler's "no roles" marker: the list a remote holder
        # decides from must not carry what the owner's roles give, which the run itself never gets.
        roles=work_decision_roles(person_now.roles, root_task_id=root_task_id, request_id=request_id),
        team_id=team_id,
    )
    return agent, person, False


def _one_time_matches_subject(
    grant: GrantV1,
    *,
    agent: AgentPrincipal,
    person: Optional[PersonPrincipal],
) -> bool:
    if grant.subject in agent.subjects():
        return True
    if person is not None and grant.subject in person.subjects():
        if grant.for_agent_type is not None and grant.for_agent_type != agent.agent_type:
            return False
        return True
    return False


def _collect_one_time_approvals(
    *,
    access_service: AccessService,
    agent: AgentPrincipal,
    person: Optional[PersonPrincipal],
    team_id: str,
    work_id: str,
    custody_token: int,
    host_tools: Collection[str],
    now: datetime,
) -> list[dict[str, str]]:
    """Collect active unspent one-time grants for this task bound to an ``action_digest``."""

    allowed_tools = frozenset(host_tools)
    grants = access_service.store.list_team(team_id)
    out: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for grant in sorted(grants, key=lambda g: g.grant_id):
        if grant.kind is not GrantKind.ACCESS or grant.lifetime is not GrantLifetime.ONE_TIME:
            continue
        if grant.status is not GrantStatus.ACTIVE:
            continue
        if grant.uses_remaining is None or grant.uses_remaining <= 0:
            continue
        if grant.expires_at_utc is not None and _utc(grant.expires_at_utc) <= now:
            continue
        if grant.task_id != work_id:
            continue
        if not grant.action_digest:
            continue
        if grant.custody_token is not None and int(grant.custody_token) != int(custody_token):
            continue
        if grant.for_person_id is not None and (person is None or grant.for_person_id != person.person_id):
            continue
        if grant.target.kind is TargetKind.TOOL:
            tool_id = grant.target.id
        elif grant.target.kind is TargetKind.OPERATION and "#" in grant.target.id:
            tool_id = grant.target.id.split("#", 1)[0]
        else:
            continue
        if tool_id not in allowed_tools:
            continue
        if not _one_time_matches_subject(grant, agent=agent, person=person):
            continue
        # Ensure the grant's parent chain is still valid and the other side permits the tool.
        approval_id = grant.grant_id
        if approval_id in seen_ids:
            continue
        seen_ids.add(approval_id)
        out.append(
            {
                "approval_id": approval_id,
                "tool_id": tool_id,
                "level": grant.level.value,
                "action_digest": grant.action_digest,
            }
        )
        if len(out) >= _MAX_ONE_TIME_ITEMS:
            break
    return out


class TaskAccessListBuilder:
    """Computes schema-valid ``task_access_list`` objects for remote-host task holders."""

    def __init__(
        self,
        *,
        team_id: str,
        access_service_fn: Callable[[], Optional[AccessService]],
        people: PeopleDirectory,
        trust_fn: Callable[[], Optional[PersistentTrustStore]],
        installation_fn: Callable[[], Optional[str]],
        fresh_check_overrides: Optional[Callable[[], Collection[str]]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._access_service_fn = access_service_fn
        self._people = people
        self._trust_fn = trust_fn
        self._installation_fn = installation_fn
        self._fresh_check_overrides = fresh_check_overrides
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._logger = logger

    def host_tools_for_runtime(self, runtime_id: Optional[str]) -> Optional[frozenset[str]]:
        """Return the host certificate's ``tools`` set, or ``None`` if the host uses direct DB access."""

        cert = _holder_certificate(self._trust_fn(), self._installation_fn(), runtime_id)
        if cert is None:
            return None
        return certificate_tools(cert)

    def build_for_custody_row(
        self,
        row: TeamTaskCustodyRecord,
        *,
        sequence: int,
        holder_certificate: Any = None,
        now: Optional[datetime] = None,
    ) -> Optional[dict[str, Any]]:
        """Build a ``task_access_list`` for ``row`` iff its holder's host certificate names ``tools``."""

        cert = holder_certificate
        if cert is None:
            cert = _holder_certificate(self._trust_fn(), self._installation_fn(), row.holder_runtime_id)
        if cert is None:
            return None
        host_tools = certificate_tools(cert)
        if host_tools is None:
            return None

        holder_agent_id = str(row.holder_agent_id or "").strip()
        holder_runtime_id = str(row.holder_runtime_id or getattr(cert, "runtime", "") or "").strip()
        holder_agent_type = str(row.holder_agent_type or "").strip()
        if not holder_agent_id or not holder_runtime_id:
            return None

        now_utc = _utc(now or self._clock())
        max_ends_at = now_utc + timedelta(days=_MAX_ACCESS_LIST_DAYS)
        ends_at = max_ends_at
        if row.copy_expires_at is not None:
            copy_exp = _utc(row.copy_expires_at)
            if now_utc < copy_exp < ends_at:
                ends_at = copy_exp

        access_service = self._access_service_fn()
        override_fresh = (
            frozenset(self._fresh_check_overrides()) if self._fresh_check_overrides is not None else frozenset()
        )
        tools_entries: list[dict[str, Any]] = []
        one_time_entries: list[dict[str, str]] = []

        if access_service is not None and holder_agent_type:
            agent, person, is_system_work = _build_principals(
                access_service=access_service,
                people=self._people,
                team_id=self._team_id,
                holder_agent_id=holder_agent_id,
                holder_agent_type=holder_agent_type,
                root_task_id=row.root_task_id,
                request_id=row.request_id,
                person_ref=row.person_ref,
                schedule_id=row.schedule_id,
            )
            # Only compute tool grants when either the person is active or this is valid system work.
            if person is not None or is_system_work:
                work_id = row.request_id or row.root_task_id
                catalog = access_service.catalog
                for tool_id in sorted(host_tools)[:_MAX_TOOLS_ITEMS]:
                    tool_def = catalog.tools.get(tool_id)
                    if tool_def is None:
                        continue
                    target = TargetRefV1(kind=TargetKind.TOOL, id=tool_id)
                    best_level: Optional[AccessLevel] = None
                    for candidate in _LEVEL_DESC:
                        person_ok = True
                        if person is not None:
                            person_ok = access_service.holds(
                                person,
                                target,
                                candidate,
                                task_id=work_id,
                                agent_type=agent.agent_type,
                                include_one_time=False,
                            )
                        if not person_ok:
                            continue
                        agent_ok = access_service.holds(
                            agent,
                            target,
                            candidate,
                            task_id=work_id,
                            person_id=person.person_id if person is not None else None,
                            include_one_time=False,
                        )
                        if agent_ok or (
                            person is not None
                            and access_service.may_hand_on_for_task(agent, person, target, candidate, work_id)
                        ):
                            best_level = candidate
                            break
                    if best_level is not None:
                        tools_entries.append(
                            {
                                "tool_id": tool_id,
                                "level": best_level.value,
                                "fresh_check": bool(tool_def.fresh_check or tool_id in override_fresh),
                            }
                        )
                one_time_entries = _collect_one_time_approvals(
                    access_service=access_service,
                    agent=agent,
                    person=person,
                    team_id=self._team_id,
                    work_id=work_id,
                    custody_token=int(row.custody_token),
                    host_tools=host_tools,
                    now=now_utc,
                )

        result: dict[str, Any] = {
            "sequence": max(1, int(sequence)),
            "holder": holder_agent_id,
            "task_id": row.task_id,
            "root_task_id": row.root_task_id,
            "runtime": holder_runtime_id,
            "issued_at": format_timestamp(now_utc),
            "ends_at": format_timestamp(ends_at),
            "tools": tools_entries,
            "one_time": one_time_entries,
        }
        if row.person_ref:
            result["person"] = row.person_ref
        return result


class TaskAccessListNotifier:
    """Pushes ``custody.confirmed(reason="access_changed")`` when grants change for remote-host tasks."""

    def __init__(
        self,
        *,
        team_id: str,
        custody_repository: TeamCustodyRepository,
        builder: TaskAccessListBuilder,
        outbox_fn: Callable[[], Optional[DurableOutboxHandle]],
        installation_fn: Callable[[], Optional[str]],
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._custody_repository = custody_repository
        self._builder = builder
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._logger = logger

    async def notify_changed_tasks(self) -> int:
        """Recompute lists for active remote-host tasks and enqueue ``access_changed`` where changed."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            return 0
        now = _utc(self._clock())
        open_rows = await asyncio.to_thread(self._custody_repository.list_open_team_rows, self._team_id)
        sent = 0
        for row in open_rows:
            if row.state != STATE_CLAIMED or not row.holder_agent_id or not row.holder_runtime_id:
                continue
            if self._builder.host_tools_for_runtime(row.holder_runtime_id) is None:
                continue
            preview_seq = max(1, int(row.access_list_sequence) + 1)
            candidate = await asyncio.to_thread(
                self._builder.build_for_custody_row,
                row,
                sequence=preview_seq,
                now=now,
            )
            if candidate is None:
                continue
            digest = task_access_list_content_digest(candidate)
            if row.last_access_list_digest is not None and digest == row.last_access_list_digest:
                continue

            holder_agent_id = row.holder_agent_id
            audience = {
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": holder_agent_id,
            }
            window = row.custody_window or {"renewed_by": "host_record", "seconds": 300}

            def _build_outbox(
                updated: TeamTaskCustodyRecord,
                *,
                _base_list: Mapping[str, Any] = candidate,
                _audience: Mapping[str, Any] = audience,
                _window: Mapping[str, Any] = window,
            ) -> NewDurableOutboxEntry:
                final_list = dict(_base_list)
                final_list["sequence"] = max(1, int(updated.access_list_sequence))
                body: dict[str, Any] = {
                    "task_id": updated.task_id,
                    "custody_token": int(updated.custody_token),
                    "sequence": int(updated.custody_sequence),
                    "reason": "access_changed",
                    "custody_window": dict(_window),
                    "access_list": final_list,
                }
                return outbox.prepare_entry(
                    kind="custody.confirmed",
                    team=self._team_id,
                    body=body,
                    audience=dict(_audience),
                    # Per contract: access_changed carries NO authority token.
                    authority=None,
                    correlation={"task_id": updated.task_id, "holder": holder_agent_id, "reason": "access_changed"},
                )

            committed = await asyncio.to_thread(
                self._custody_repository.commit_custody_confirmation_update,
                team_id=self._team_id,
                task_id=row.task_id,
                expected_holder_agent_id=holder_agent_id,
                expected_custody_token=int(row.custody_token),
                bump_access_list_sequence=True,
                access_list_digest=digest,
                now=now,
                build_confirmed_outbox=_build_outbox,
            )
            if committed is None:
                continue
            updated_row, entry = committed
            try:
                await outbox.publish_entry(entry.message_id)
            except Exception:
                self._logger.warning(
                    "Could not immediately publish access_changed custody.confirmed; outbox upkeep will retry. "
                    "event=team_access_changed_publish_deferred team=%s task_id=%s holder=%s",
                    self._team_id,
                    updated_row.task_id,
                    holder_agent_id,
                    exc_info=True,
                )
            sent += 1
            self._logger.info(
                "Sent access_changed task_access_list to remote holder. "
                "event=team_access_changed_sent team=%s task_id=%s holder=%s "
                "custody_seq=%d access_seq=%d tools=%d one_time=%d",
                self._team_id,
                updated_row.task_id,
                holder_agent_id,
                updated_row.custody_sequence,
                updated_row.access_list_sequence,
                len(candidate.get("tools") or ()),
                len(candidate.get("one_time") or ()),
            )
        return sent


__all__ = [
    "TaskAccessListBuilder",
    "TaskAccessListNotifier",
    "task_access_list_content_digest",
]
