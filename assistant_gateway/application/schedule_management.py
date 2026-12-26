"""Gateway-owned user schedule creation, lists and controls through the team services.

Creating, listing, pausing, resuming, turning off and removing schedules all go to the team
services as ``schedules.*`` commands for the signed-in person (``team_services.schedules``),
which decide whose schedules they are, vouch for the owner on ``schedules.install``, and
check who may change system schedules. A chat's own list and install name the chat by its
opaque delivery reference (``GatewayDeliveryRefs``). A change names the listed version
(``seen_version``); a chat command that names only a schedule id looks the current version
up first, so it acts on the schedule as named, as before.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
import logging
from typing import Any, Literal, Protocol
from zoneinfo import ZoneInfo

from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayIdGenerator, GatewayPersonChangeCheck
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestRoute,
)
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from ua_kernel.gateway_domain.sessions import SessionRecord
from custom_messages.contracts.routing_v1 import MessageHeader
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from ua_kernel.team_services_errors import TeamServicesUnavailable
from custom_messages.contracts.schedule_v1 import (
    SYSTEM_SCHEDULE_CHANGE_KIND,
)
from custom_messages.enums import (
    ScheduleManagementClass,
)


@dataclass(frozen=True)
class GatewayScheduleSettings:
    """Stable gateway settings required for user schedule operations."""

    instance_name: str
    response_route: str
    user_display_name: str
    request_timezone: str
    default_session_key: str
    default_owner_canonical_user_id: str
    manager_unavailable_text: str
    team_id: str = ""


class GatewayScheduleKindDefaultsStore(Protocol):
    """Local team schedule store operations for Phase S schedule kind defaults (CG-2)."""

    def list_schedule_kind_defaults(self, team_id: str) -> list[Any]: ...

    def set_schedule_kind_default(
        self,
        *,
        team_id: str,
        schedule_kind: str,
        target_agent_type: str,
        set_by: str,
        set_at_utc: str | None = None,
    ) -> Any: ...

    def remove_schedule_kind_default(self, team_id: str, schedule_kind: str) -> bool: ...


@dataclass(frozen=True)
class GatewayScheduleKindDefaultView:
    """One team-wide schedule kind default shown to administrators in Settings -> Schedules."""

    schedule_kind: str
    target_agent_type: str
    set_by: str
    set_at_utc: str


@dataclass(frozen=True)
class GatewayScheduleCreateRequest:
    """One normalized request to create a user-owned recurring schedule."""

    name: str
    instruction: str
    session_key: str | None = None
    interval_seconds: int | None = None
    cron_expression: str | None = None
    action_type: Literal["task", "fixed_message"] = "task"
    route: GatewayRequestRoute = GatewayRequestRoute()


class GatewayDeliveryRefs(Protocol):
    """Opaque delivery references of the gateway's sessions (``custom_transport.protocol1.delivery_refs``)."""

    def ref(self, session_key: str) -> str: ...


@dataclass(frozen=True)
class GatewayScheduleView:
    """A schedule as the team services list it (the contract's ``schedules.list`` row)."""

    schedule_id: str
    schedule_name: str | None
    management_class: ScheduleManagementClass
    system_schedule_kind: str | None
    objective_id: str | None
    enabled: bool
    paused_until: str | None
    next_fire_at: str | None
    instruction_preview: str
    seen_version: str
    worker: dict[str, Any]
    invalid_time_fields: tuple[str, ...] = ()
    # 'task' (runs an agent turn) or 'fixed_message' (0-turn reminder from team_services, A5).
    action_type: Literal["task", "fixed_message"] = "task"
    timing: dict[str, Any] | None = None
    repeat_count: int | None = None
    expires_at: str | None = None
    run_notes: dict[str, Any] | None = None
    # The chat the list was asked for; None for a person's list across chats.
    session_key: str | None = None

    @classmethod
    def from_wire(cls, row: dict[str, Any], *, session_key: str | None = None) -> "GatewayScheduleView":
        raw_action = row.get("action")
        raw_type = str(raw_action.get("type") or "task") if isinstance(raw_action, dict) else "task"
        action_type: Literal["task", "fixed_message"] = (
            "fixed_message" if raw_type == "fixed_message" else "task"
        )
        raw_timing = row.get("timing")
        raw_run_notes = row.get("run_notes")
        return cls(
            schedule_id=row["schedule_id"], schedule_name=row.get("name"),
            management_class=ScheduleManagementClass(row["management_class"]),
            system_schedule_kind=row.get("system_schedule_kind"), objective_id=row.get("objective_id"),
            enabled=bool(row["enabled"]), paused_until=row.get("paused_until"), next_fire_at=row.get("next_fire_at"),
            instruction_preview=str(row.get("instruction_preview") or ""), seen_version=row["seen_version"],
            worker=dict(row["worker"]), invalid_time_fields=tuple(row.get("invalid_time_fields", ())),
            action_type=action_type,
            timing=dict(raw_timing) if isinstance(raw_timing, dict) else None,
            repeat_count=int(row["repeat_count"]) if row.get("repeat_count") is not None else None,
            expires_at=str(row["expires_at"]) if row.get("expires_at") else None,
            run_notes=dict(raw_run_notes) if isinstance(raw_run_notes, dict) else None,
            session_key=session_key,
        )


@dataclass(frozen=True)
class GatewayScheduleListing:
    """The team services' answer to a schedule list."""

    success: bool
    message: str = ""
    schedules: tuple[GatewayScheduleView, ...] = ()


# The contract's page size for schedule lists; longer lists are read page by page.
SCHEDULE_PAGE_SIZE = 50
_MAX_SCHEDULE_LIST_PAGES = 200
# Dedicated change kind in ``ua_definitions/access/tools/functions.yaml`` under ``fn:schedule_kind_defaults``.
SCHEDULE_KIND_DEFAULT_CHANGE_KIND = "schedule_kind_default"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ResolvedChangeCaller:
    """Verified caller for one schedule control change."""

    person: str
    route: GatewayRequestRoute
    session: SessionRecord | None


class ScheduleControlRefused(RuntimeError):
    """A schedule control's typed refusal, kept until the channel renders its explanation."""

    def __init__(self, outcome: str, message: str) -> None:
        super().__init__(message)
        self.outcome = outcome


class GatewayScheduleApplication:
    """Own user schedule envelopes, targets, and control operations."""

    def __init__(
        self,
        *,
        settings: GatewayScheduleSettings,
        sessions: GatewaySessionService,
        request_context: GatewayRequestContextService,
        delivery: GatewayDeliveryService,
        manager: GatewayManagerClient,
        team_commands: GatewayTeamCommandService,
        id_generator: GatewayIdGenerator,
        person_changes: GatewayPersonChangeCheck | None = None,
        delivery_refs: GatewayDeliveryRefs | None = None,
        kind_defaults_store: GatewayScheduleKindDefaultsStore | None = None,
        available_agent_types: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._request_context = request_context
        self._delivery = delivery
        self._manager = manager
        # Lists and controls go to the team services (module docstring).
        self._team_commands = team_commands
        self._delivery_refs = delivery_refs
        self._id_generator = id_generator
        # Decides who may change schedules the runtime manages; without it
        # the gateway offers no system-schedule controls. The team services decide every change.
        self._person_changes = person_changes
        self._kind_defaults_store = kind_defaults_store
        self._available_agent_types = available_agent_types

    def may_change_system_schedules(self, route: GatewayRequestRoute = GatewayRequestRoute()) -> bool:
        """Whether the signed-in person may change schedules the runtime manages."""

        return self._may_change_system_schedules(self._request_context.canonical_user_id(route))

    def may_change_schedule(self, schedule: GatewayScheduleView, route: GatewayRequestRoute = GatewayRequestRoute()) -> bool:
        """Whether the signed-in person may change this listed schedule of theirs.

        A person's own schedule, yes; a schedule the runtime manages only when
        they may make ``system_schedule`` changes.
        """

        if schedule.management_class != ScheduleManagementClass.SYSTEM:
            return True
        return self.may_change_system_schedules(route)

    @staticmethod
    def listing_digest(schedule: GatewayScheduleView) -> str:
        """The digest a control on this listed schedule binds to (the list's ``seen_version``).

        The Schedules page and the chat and CLI commands send it as
        ``expected_record_digest``; the team services' store checks the same digest.
        """

        return schedule.seen_version

    def _may_change_system_schedules(self, person_id: str | None) -> bool:
        if self._person_changes is None or not person_id:
            return False
        return bool(self._person_changes.may_change(person_id, SYSTEM_SCHEDULE_CHANGE_KIND))

    def may_change_schedule_kind_defaults(
        self, route: GatewayRequestRoute = GatewayRequestRoute()
    ) -> bool:
        """Whether the signed-in person may change team-wide schedule kind defaults."""

        person_id = self._request_context.canonical_user_id(route)
        if self._person_changes is None or not person_id:
            return False
        return bool(
            self._person_changes.may_change(person_id, SCHEDULE_KIND_DEFAULT_CHANGE_KIND)
        )

    def available_kind_default_agent_types(self) -> tuple[str, ...]:
        """Configured agent types available as schedule kind default targets."""

        if self._available_agent_types is None:
            return ()
        return tuple(
            sorted(
                {
                    str(item).strip()
                    for item in self._available_agent_types()
                    if str(item).strip()
                }
            )
        )

    def list_kind_defaults(
        self, route: GatewayRequestRoute = GatewayRequestRoute()
    ) -> tuple[bool, tuple[GatewayScheduleKindDefaultView, ...]]:
        """List Phase S schedule kind defaults when the signed-in person may manage them."""

        if self._kind_defaults_store is None or not self._settings.team_id:
            return False, ()
        if not self.may_change_schedule_kind_defaults(route):
            return False, ()
        rows = self._kind_defaults_store.list_schedule_kind_defaults(self._settings.team_id)
        return True, tuple(
            GatewayScheduleKindDefaultView(
                schedule_kind=str(row.schedule_kind),
                target_agent_type=str(row.target_agent_type),
                set_by=str(row.set_by),
                set_at_utc=str(row.set_at_utc),
            )
            for row in rows
        )

    def set_kind_default(
        self,
        *,
        schedule_kind: str,
        target_agent_type: str,
        route: GatewayRequestRoute = GatewayRequestRoute(),
    ) -> tuple[GatewayScheduleKindDefaultView, ...]:
        """Set or update a schedule kind default (administrators only; grants no access)."""

        if not self.may_change_schedule_kind_defaults(route):
            raise PermissionError("Only team administrators can change schedule kind defaults.")
        if self._kind_defaults_store is None or not self._settings.team_id:
            raise RuntimeError("Schedule kind defaults are unavailable on this gateway.")
        cleaned_target = str(target_agent_type or "").strip()
        allowed_types = self.available_kind_default_agent_types()
        if allowed_types and cleaned_target not in allowed_types:
            raise ValueError(
                f"Unknown agent type '{cleaned_target}'. Available agent types: {', '.join(allowed_types)}."
            )
        actor = self._request_context.canonical_user_id(route) or "administrator"
        self._kind_defaults_store.set_schedule_kind_default(
            team_id=self._settings.team_id,
            schedule_kind=schedule_kind,
            target_agent_type=cleaned_target,
            set_by=actor,
        )
        _, updated = self.list_kind_defaults(route)
        return updated

    def remove_kind_default(
        self,
        *,
        schedule_kind: str,
        route: GatewayRequestRoute = GatewayRequestRoute(),
    ) -> tuple[bool, tuple[GatewayScheduleKindDefaultView, ...]]:
        """Remove a schedule kind default (administrators only; existing schedules stay put)."""

        if not self.may_change_schedule_kind_defaults(route):
            raise PermissionError("Only team administrators can remove schedule kind defaults.")
        if self._kind_defaults_store is None or not self._settings.team_id:
            raise RuntimeError("Schedule kind defaults are unavailable on this gateway.")
        removed = self._kind_defaults_store.remove_schedule_kind_default(
            self._settings.team_id, schedule_kind
        )
        _, updated = self.list_kind_defaults(route)
        return removed, updated

    async def add(self, request: GatewayScheduleCreateRequest) -> str:
        """Create one user-managed recurring schedule through ``schedules.install`` on team services."""

        session = self._resolve_session(request.session_key, request.route)
        schedule_id = self._id_generator.new_scheduled_job_id()
        correlation_id = self._id_generator.new_correlation_id()
        schedule_conversation_id = self._id_generator.new_conversation_id()
        resolved_route = self._resolved_route(request.route, session)
        person = self._person(request.route, session)
        person_timezone = (
            self._request_context.requester_presentation_for_session(session, resolved_route).timezone
            or self._settings.request_timezone
        )
        if request.cron_expression:
            timing: dict[str, Any] = {
                "kind": "cron",
                "expression": request.cron_expression,
                "time_zone": person_timezone,
            }
        elif request.interval_seconds is not None:
            timing = {"kind": "interval", "interval_ms": int(request.interval_seconds) * 1000}
        else:
            raise ScheduleControlRefused("invalid_request", "A schedule needs an interval or a cron expression.")
        action_obj: dict[str, Any] = (
            {"type": "fixed_message", "text": {"type": "inline", "text": request.instruction.strip()}}
            if request.action_type == "fixed_message"
            else {"type": "task", "instruction": {"type": "inline", "text": request.instruction.strip()}}
        )
        body: dict[str, Any] = {
            "schedule_id": schedule_id,
            "mode": "create",
            "name": request.name,
            "management_class": ScheduleManagementClass.USER.value,
            "timing": timing,
            "repeat_count": 0,
            "enabled": True,
            "action": action_obj,
            "run_notes": {"schedule_kind": "", "policy": {"notify": "on_change", "notify_on_failure": False}},
        }
        if self._delivery_refs is not None:
            body["deliver_to"] = {
                "delivery_ref": self._delivery_refs.ref(session.session_key),
                "conversation_id": schedule_conversation_id,
                "time_zone": person_timezone,
            }
        reply = await self._team_commands.request("schedules.install", body, person_id=person)
        if reply.get("outcome") != "ok":
            raise ScheduleControlRefused(
                str(reply.get("outcome")),
                str(reply.get("message") or "The schedule could not be created."),
            )
        self._delivery.register_scheduled_request(
            scheduled_job_id=schedule_id,
            correlation_id=correlation_id,
            session_key=session.session_key,
            request_kind="cron",
            request_text=request.instruction,
            conversation_id=schedule_conversation_id,
            followup_to_task_id=None,
            owner_canonical_user_id=person,
        )
        return schedule_id

    async def list(
        self,
        *,
        session_key: str | None = None,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        owner_wide: bool = False,
    ) -> list[GatewayScheduleView]:
        response = await self.list_with_worker_assignments(
            session_key=session_key, route=route, owner_wide=owner_wide,
        )
        if not response.success:
            raise TeamServicesUnavailable(response.message)
        return list(response.schedules)

    async def list_with_worker_assignments(
        self,
        *,
        session_key: str | None = None,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        owner_wide: bool = False,
    ) -> GatewayScheduleListing:
        """The person's schedules, with their workers, from the team services; one chat's unless ``owner_wide``."""

        session = self._resolve_session(session_key, route)
        person = self._person(route, session)
        delivery_ref: str | None = None
        if not owner_wide:
            if self._delivery_refs is None:
                _LOGGER.warning("A chat's schedule list needs the delivery reference key. "
                                "event=gateway_schedule_delivery_ref_unavailable")
                return GatewayScheduleListing(False, "This chat's schedules cannot be listed until an administrator "
                                               "restarts the team through the launcher to prepare its chat reference key.")
            delivery_ref = self._delivery_refs.ref(session.session_key)
        return await self._fetch_schedule_listing(
            person,
            delivery_ref=delivery_ref,
            session_key=None if owner_wide else session.session_key,
        )

    async def _fetch_schedule_listing(
        self,
        person: str,
        *,
        delivery_ref: str | None = None,
        session_key: str | None = None,
    ) -> GatewayScheduleListing:
        body: dict[str, Any] = {}
        if delivery_ref is not None:
            body["delivery_ref"] = delivery_ref
        listed: list[GatewayScheduleView] = []
        offset = 0
        for _ in range(_MAX_SCHEDULE_LIST_PAGES):
            reply = await self._team_commands.request(
                "schedules.list", {**body, "offset": offset, "limit": SCHEDULE_PAGE_SIZE}, person_id=person
            )
            if reply.get("outcome") != "ok":
                return GatewayScheduleListing(False, str(reply.get("message") or reply.get("outcome")))
            listed.extend(
                GatewayScheduleView.from_wire(row, session_key=session_key)
                for row in reply["schedules"]
            )
            raw_next_offset = reply.get("next_offset")
            if raw_next_offset is None:
                listed.sort(key=lambda item: (max(item.paused_until or "", item.next_fire_at or ""), item.schedule_id))
                return GatewayScheduleListing(True, "schedule_listed", tuple(listed))
            if isinstance(raw_next_offset, bool):
                return GatewayScheduleListing(False, "The schedule list returned an invalid next page cursor. Try again.")
            try:
                following = int(raw_next_offset)
            except (TypeError, ValueError):
                return GatewayScheduleListing(False, "The schedule list returned an invalid next page cursor. Try again.")
            if following <= offset:
                return GatewayScheduleListing(False, "The schedule list did not advance to its next page. Try again.")
            offset = following
        return GatewayScheduleListing(False, "The schedule list exceeded the maximum page limit. Try again.")

    async def pause(
        self,
        schedule_id: str,
        *,
        paused_until: str,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        caller = self._resolve_change_caller(session_key, route)
        wire_paused_until = self._pause_timestamp(paused_until, caller)
        return await self._change(
            "pause",
            schedule_id,
            person=caller.person,
            expected_record_digest=expected_record_digest,
            paused_until=wire_paused_until,
        )

    def _pause_timestamp(self, paused_until: str, caller: _ResolvedChangeCaller) -> str:
        """Parse a pause time in the verified caller's time zone and format it for the wire."""

        try:
            moment = datetime.fromisoformat(str(paused_until).replace("Z", "+00:00"))
            if moment.tzinfo is None:
                presentation = (
                    self._request_context.requester_presentation_for_session(caller.session, caller.route)
                    if caller.session is not None
                    else self._request_context.requester_presentation(caller.route)
                )
                zone = presentation.timezone or self._settings.request_timezone
                moment = _local_moment(moment, zone)
        except (ValueError, KeyError):
            raise ScheduleControlRefused("invalid_request", "Use a pause time such as 2030-01-01T09:30:00, "
                                         "in your time zone, or include a UTC offset such as +01:00.") from None
        # Wire encoding loads the generated models. Command-line startup needs
        # none of those; load them only when this command sends a wire timestamp.
        from custom_messages.wire.encoding import format_timestamp

        return format_timestamp(moment)

    async def resume(
        self,
        schedule_id: str,
        *,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        caller = self._resolve_change_caller(session_key, route)
        return await self._change("resume", schedule_id, person=caller.person,
                                  expected_record_digest=expected_record_digest)

    async def disable(
        self,
        schedule_id: str,
        *,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        caller = self._resolve_change_caller(session_key, route)
        return await self._change("disable", schedule_id, person=caller.person,
                                  expected_record_digest=expected_record_digest)

    async def remove(
        self,
        schedule_id: str,
        *,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        caller = self._resolve_change_caller(session_key, route)
        removed = await self._change("remove", schedule_id, person=caller.person,
                                     expected_record_digest=expected_record_digest)
        if removed:
            self._delivery.remove_scheduled_target(schedule_id)
        return removed

    async def switch_to_task(
        self,
        schedule_id: str,
        *,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        """Convert a user-owned ``fixed_message`` reminder into a ``task`` schedule (A5, C09)."""

        return await self._switch_action_type(
            schedule_id,
            target_action_type="task",
            route=route,
            session_key=session_key,
            expected_record_digest=expected_record_digest,
        )

    async def switch_to_fixed_message(
        self,
        schedule_id: str,
        *,
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        """Convert a user-owned ``task`` schedule into a 0-turn ``fixed_message`` reminder (A5, C09)."""

        return await self._switch_action_type(
            schedule_id,
            target_action_type="fixed_message",
            route=route,
            session_key=session_key,
            expected_record_digest=expected_record_digest,
        )

    async def _switch_action_type(
        self,
        schedule_id: str,
        *,
        target_action_type: Literal["task", "fixed_message"],
        route: GatewayRequestRoute,
        session_key: str | None = None,
        expected_record_digest: str | None = None,
    ) -> bool:
        """Toggle a user schedule between ``task`` and ``fixed_message`` via ``schedules.install(replace)``."""

        caller = self._resolve_change_caller(session_key, route)
        listing = await self._fetch_schedule_listing(caller.person)
        if not listing.success:
            raise TeamServicesUnavailable(listing.message)
        current = next((item for item in listing.schedules if item.schedule_id == schedule_id), None)
        if current is None:
            raise ScheduleControlRefused("not_found", "That schedule was not found.")
        if current.management_class == ScheduleManagementClass.SYSTEM:
            raise ScheduleControlRefused(
                "not_allowed",
                "System-managed schedules cannot be switched between task and fixed reminder.",
            )
        seen = expected_record_digest or current.seen_version
        if expected_record_digest and expected_record_digest != current.seen_version:
            raise ScheduleControlRefused(
                "changed",
                "The schedule changed since you listed it. Refresh and try again.",
            )
        if current.action_type == target_action_type:
            return True
        text = current.instruction_preview.strip()
        if not text:
            raise ScheduleControlRefused(
                "invalid_request",
                "The schedule has no saved text to preserve across conversion.",
            )
        if not isinstance(current.timing, dict) or not current.timing:
            raise ScheduleControlRefused(
                "invalid_request",
                "The schedule timing could not be read for conversion. Refresh and try again.",
            )
        action_obj: dict[str, Any] = (
            {"type": "fixed_message", "text": {"type": "inline", "text": text}}
            if target_action_type == "fixed_message"
            else {"type": "task", "instruction": {"type": "inline", "text": text}}
        )
        body: dict[str, Any] = {
            "schedule_id": schedule_id,
            "mode": "replace",
            "seen_version": seen,
            "management_class": ScheduleManagementClass.USER.value,
            "timing": dict(current.timing),
            "enabled": bool(current.enabled),
            "action": action_obj,
        }
        if current.schedule_name:
            body["name"] = current.schedule_name
        if current.objective_id:
            body["objective_id"] = current.objective_id
        if current.repeat_count is not None:
            body["repeat_count"] = int(current.repeat_count)
        if current.expires_at:
            body["expires_at"] = current.expires_at
        if current.paused_until:
            body["paused_until"] = current.paused_until
        if current.run_notes:
            body["run_notes"] = dict(current.run_notes)
        if target_action_type == "task":
            worker_payload: dict[str, Any] = {}
            if current.worker.get("agent_type"):
                worker_payload["agent_type"] = str(current.worker["agent_type"])
            if current.worker.get("agent_id"):
                worker_payload["agent_id"] = str(current.worker["agent_id"])
            if worker_payload:
                body["worker"] = worker_payload
        # C39: Leave deliver_to out of the toggle body so team_services preserves the schedule's
        # original delivery_ref (toggling from another chat/web session never reroutes the schedule).
        reply = await self._team_commands.request("schedules.install", body, person_id=caller.person)
        if reply.get("outcome") != "ok":
            raise ScheduleControlRefused(
                str(reply.get("outcome")),
                str(reply.get("message") or "The schedule type could not be changed."),
            )
        return True

    async def _change(
        self,
        action: str,
        schedule_id: str,
        *,
        person: str,
        expected_record_digest: str | None,
        paused_until: str | None = None,
    ) -> bool:
        """One change for the verified person; a refusal retains its outcome and explanation."""

        seen = expected_record_digest
        if seen is None:
            # A chat or CLI command names the schedule only: act on it as it is now (module docstring).
            listing = await self._fetch_schedule_listing(person)
            if not listing.success:
                raise TeamServicesUnavailable(listing.message)
            seen = next((item.seen_version for item in listing.schedules if item.schedule_id == schedule_id), None)
            if seen is None:
                raise ScheduleControlRefused("not_found", "That schedule was not found.")
        body: dict[str, Any] = {"schedule_id": schedule_id, "seen_version": seen}
        if paused_until is not None:
            body["paused_until"] = paused_until
        reply = await self._team_commands.request(f"schedules.{action}", body, person_id=person)
        if reply.get("outcome") != "ok":
            raise ScheduleControlRefused(str(reply.get("outcome")), str(reply.get("message") or
                                          "The schedule was not changed. Refresh the list and try again."))
        return True

    def _resolve_change_caller(
        self,
        session_key: str | None,
        route: GatewayRequestRoute,
    ) -> _ResolvedChangeCaller:
        """Verify the caller for a schedule change; never fall back to the default person."""

        if not _route_identifies_caller(route):
            raise PermissionError("Schedule changes require a route identifying the caller.")
        effective_route = route
        if not self._request_context.users_enabled and not str(route.canonical_user_id or "").strip():
            # With gateway users off, the interactive console sends channel="cli" without a
            # canonical_user_id; canonical_user_id() maps console routes to the instance's person
            # and leaves chat-app routes resolved to None so manager_principal refuses them.
            inferred_person = self._request_context.canonical_user_id(route)
            if inferred_person:
                effective_route = replace(route, canonical_user_id=inferred_person)
        caller = self._request_context.manager_principal(effective_route)
        requested_session_key = str(session_key or "").strip() or None
        if requested_session_key is None:
            resolved_route = replace(effective_route, canonical_user_id=caller.canonical_user_id)
            return _ResolvedChangeCaller(person=caller.canonical_user_id, route=resolved_route, session=None)
        session = self._resolve_session(requested_session_key, effective_route)
        # _resolve_session enforced session ownership against caller.canonical_user_id when
        # users are enabled, so caller.canonical_user_id is the verified signing identity.
        resolved_route = replace(
            self._resolved_route(effective_route, session),
            canonical_user_id=caller.canonical_user_id,
        )
        return _ResolvedChangeCaller(person=caller.canonical_user_id, route=resolved_route, session=session)

    def _person(self, route: GatewayRequestRoute, session: SessionRecord) -> str:
        """The signed-in person; an unregistered route is refused (``PermissionError``)."""

        return self._request_context.manager_principal(self._resolved_route(route, session)).canonical_user_id

    def _resolve_session(
        self,
        session_key: str | None,
        route: GatewayRequestRoute,
    ) -> SessionRecord:
        owner_canonical_user_id = self._request_context.canonical_user_id(route)
        return self._sessions.resolve_session(
            requested_session_key=session_key,
            default_session_key=self._settings.default_session_key,
            manager_agent_id=self._manager.manager_id,
            owner_canonical_user_id=owner_canonical_user_id,
            default_owner_canonical_user_id=(
                self._settings.default_owner_canonical_user_id
            ),
            route=GatewaySessionRoute(
                channel_name=route.channel_name,
                user_id=route.user_id,
                chat_id=route.chat_id,
                thread_id=route.thread_id,
            ),
            enforce_owner_scope=self._request_context.users_enabled,
        )

    @staticmethod
    def _resolved_route(
        route: GatewayRequestRoute,
        session: SessionRecord,
    ) -> GatewayRequestRoute:
        return replace(
            route,
            channel_name=route.channel_name or session.channel_name,
            user_id=route.user_id or session.user_id,
            chat_id=route.chat_id or session.chat_id,
            thread_id=route.thread_id or session.thread_id,
            canonical_user_id=(
                session.owner_canonical_user_id or route.canonical_user_id
            ),
        )

    def _manager_header(self, manager_id: str) -> MessageHeader:
        return MessageHeader(
            from_agent_id=self._settings.response_route,
            to_routing_path=manager_id,
            response_routing_key=self._settings.response_route,
            agent_signature="",
        )

    def _require_manager_id(self) -> str:
        manager_id = self._manager.manager_id
        if manager_id is None:
            raise RuntimeError(self._settings.manager_unavailable_text)
        return manager_id


def _route_identifies_caller(route: GatewayRequestRoute) -> bool:
    """Whether a route names an explicit channel caller (never an empty or partial route)."""

    return bool(str(route.channel_name or "").strip() and str(route.user_id or "").strip())


def _local_moment(moment: datetime, zone_name: str) -> datetime:
    """Read a typed local time in the person's zone; require an offset at a DST ambiguity or gap."""

    zone = ZoneInfo(zone_name)
    first = moment.replace(tzinfo=zone, fold=0)
    second = moment.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        raise ValueError("This local time needs an explicit UTC offset.")
    return first

