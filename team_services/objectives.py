"""Gateway Objective controls on ``svc.team`` (Step 8 A4, C04).

Serves ``objectives.list``, ``objectives.pause``, ``objectives.resume``,
``objectives.stop``, ``objectives.abandon``, and ``objectives.delete`` directly from the
team database without polling an idle or restarting lead:

- **Shared lifecycle engine & ``OBJECTIVE_RECORD_WRITERS``:** All Objective record
  writes go through ``ObjectiveCoordinator`` and ``apply_objective_lifecycle`` under the
  lead's canonical durable scope (``manager_durable_scope_id``), keeping
  ``OBJECTIVE_RECORD_WRITERS`` intact and adopting Objectives held under older lead
  scopes (``adopt_live_custody=True``) before computing ``seen_version`` or mutating.
- **Cross-process serialization (C04):** Every mutation acquires
  ``ObjectiveRepository.objective_lifecycle_lock(team_id, objective_id)`` around the
  read, whole-record ``seen_version`` check, status write, work-policy update, and
  schedule/heartbeat link switch. The lead's ``apply_objective_lifecycle`` and
  ``ObjectiveWorkSessionCoordinator`` policy updates acquire the same lock, so
  concurrent lead edits and ``team_services`` controls serialize cleanly without split
  status/policy/link state.
- **Authorization & ownership:** Gateway mutations authenticate via ``command_person``
  and enforce ``access_control.ownership.private_access(..., RESOURCE_OBJECTIVE, ...)``;
  ``objectives.list`` also accepts a ``lead_host`` ``root_task`` token scoped strictly
  to its active person. Cross-person lookups return ``not_found`` without leaking
  existence. Linked schedules mutate under ``AUTHENTICATED_GATEWAY_USER`` permits.
- **Active task stopping:** ``stop``, ``abandon``, and ``delete`` stop active tasks for
  the Objective via ``TeamTaskStopper.stop_by_objective`` (signed ``task.stop`` +
  stream withdrawal + restart barriers). ``pause`` turns off future managed runs only,
  matching baseline semantics.
- **Blob overflow:** When an Objective's inline summary fields exceed the frame budget
  or ``INLINE_TEXT_MAX_CHARS``, ``objectives.list`` stores the complete UTF-8 JSON
  summary in ``UA1_BLOBS`` and attaches ``details_file``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable, Mapping, Optional, Sequence

from access_control.ownership import (
    PRIVATE_DELETE,
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_OBJECTIVE,
    private_access,
)
from access_control.people_directory import PeopleDirectory
from ua_kernel.durable_owner_scope import manager_durable_scope_id
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.objective_lifecycle import (
    LinkSwitchResult,
    ObjectiveLifecycleOutcome,
    ObjectiveStatusChange,
    apply_objective_lifecycle,
)
from custom_agents.objective_work_config import ObjectiveWorkExecutionConfig
from custom_agents.objective_work_sessions import ObjectiveWorkSessionCoordinator
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager_objectives import ObjectiveCoordinator, ObjectiveSaveFailed
from custom_agents.task_manager_plans import PlanCoordinator
from custom_agents.task_manager_ports import (
    ObjectiveCoordinatorOperations,
    ObjectiveWorkSessionCoordinatorOperations,
    PlanCoordinatorOperations,
)
from custom_agents.task_runtime_state import (
    ObjectiveRuntimeState,
    PlanRuntimeState,
    RuntimeOwnerIdentity,
    TaskRuntimeState,
)
from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.contracts.control_v1 import (
    OBJECTIVE_PART_HEARTBEAT,
    OBJECTIVE_PART_POLICY,
    OBJECTIVE_PART_RECORD,
    OBJECTIVE_PART_SCHEDULE,
    OBJECTIVE_PART_TASK,
)
from custom_messages.enums import ObjectiveStatus, ProgressState, SystemScheduleKind
from custom_messages.records.objectives import (
    ObjectiveHeartbeatLink,
    ObjectiveRecord,
    ObjectiveScheduleLink,
    ObjectiveWorkBudget,
    ObjectiveWorkProfile,
    objective_version as compute_objective_version,
)
from custom_messages.records.plans import PlanRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.sizes import (
    INLINE_TEXT_MAX_CHARS,
    INLINE_TEXT_TYPE,
    REPLY_BODY_MAX_BYTES,
    encoded_size,
)
from custom_transport.protocol1.blobs import BlobOwner
from id_generation import new_id
from storage.schedule_permits import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
    is_system_managed_schedule,
)
from custom_agents.person_schedule_controls import schedule_owned_by
from storage.durable_owner_scope_repository import DurableOwnerScopeRepository
from storage.heartbeat_changes import HeartbeatWriter
from storage.objective_changes import ObjectiveWriter
from storage.objective_repository import ObjectiveRepository, ObjectiveView
from storage.schedule_changes import ScheduleWriter
from storage.objective_work_repository import ObjectiveWorkRepository
from storage.plan_repository import PlanRepository
from storage.team_custody_repository import TeamCustodyRepository
from team_services.outcomes import CommandOnce
from team_services.people import (
    CommandPerson,
    ROOT_TASK_BINDING,
    command_person,
)
from team_services.service import OperationFamily
from team_services.tasks import TeamTaskStopper
from team_services.team_view import TeamViewWriter
from team_services.wire_helpers import (
    AGENT_TYPE_RE as _AGENT_TYPE_RE,
    RECORD_ID_RE as _RECORD_ID_RE,
    message_reply as _message_reply,
    utc as _utc,
)

OBJECTIVE_CONTROL_ACTIONS = ("pause", "resume", "stop", "abandon", "delete")
OBJECTIVE_KINDS = ("objectives.list", *(f"objectives.{action}" for action in OBJECTIVE_CONTROL_ACTIONS))
SIDE_BY_SIDE_KINDS = frozenset(OBJECTIVE_KINDS)

_LEAD_HOST_ROLE = "lead_host"
_MAX_TITLE_CHARS = 16384
_MAX_INCOMPLETE = 50
_MAX_RECEIPTS = 50
_ITEM_OVERFLOW_RESERVE_BYTES = 2048

_TEAM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$")

_TERMINAL_STATUS_VALUES = frozenset(
    {
        ObjectiveStatus.SATISFIED.value,
        ObjectiveStatus.FAILED.value,
        ObjectiveStatus.CANCELLED.value,
        ObjectiveStatus.ABANDONED.value,
        ObjectiveStatus.DELETED.value,
    }
)
_INCOMPLETE_PARTS = frozenset(
    {
        OBJECTIVE_PART_SCHEDULE,
        OBJECTIVE_PART_HEARTBEAT,
        OBJECTIVE_PART_POLICY,
        OBJECTIVE_PART_TASK,
        OBJECTIVE_PART_RECORD,
    }
)
_CONTROL_TARGETS: dict[str, tuple[ObjectiveStatus, str]] = {
    "pause": (ObjectiveStatus.PAUSED, "Paused by authenticated user control."),
    "stop": (ObjectiveStatus.PAUSED, "Stopped by authenticated user control."),
    "resume": (ObjectiveStatus.ACTIVE, "Resumed by authenticated user control."),
    "abandon": (ObjectiveStatus.ABANDONED, "Abandoned by authenticated user control."),
    "delete": (
        ObjectiveStatus.DELETING,
        "Recoverable deletion requested by authenticated user control.",
    ),
}
_ACTIONS_THAT_STOP_WORK = frozenset({"stop", "abandon", "delete"})


def available_objective_actions(status: ObjectiveStatus) -> list[str]:
    """The control words offered for an Objective in ``status`` (matches baseline UI)."""

    if status == ObjectiveStatus.DELETED:
        return []
    if status == ObjectiveStatus.DELETING:
        return ["delete"]
    if status == ObjectiveStatus.PAUSED:
        return ["resume", "stop", "abandon", "delete"]
    if status in {
        ObjectiveStatus.SATISFIED,
        ObjectiveStatus.FAILED,
        ObjectiveStatus.CANCELLED,
        ObjectiveStatus.ABANDONED,
    }:
        return ["delete"]
    return ["pause", "stop", "abandon", "delete"]


def _wire_timestamp(raw: Optional[str], *, fallback: Optional[datetime] = None) -> Optional[str]:
    if raw:
        try:
            parsed = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
            return format_timestamp(_utc(parsed))
        except ValueError:
            pass
    if fallback is not None:
        return format_timestamp(_utc(fallback))
    return None


def _valid_pattern(value: Optional[str], pattern: re.Pattern[str]) -> Optional[str]:
    cleaned = str(value or "").strip()
    if cleaned and pattern.fullmatch(cleaned):
        return cleaned
    return None


def _whole_record_digest(objective: ObjectiveRecord) -> str:
    return contract_sha256(objective.model_dump(mode="json"))


def _inline_text(value: Optional[str]) -> tuple[Optional[dict[str, str]], bool]:
    """Return ``(text_content_dict, overflowed)`` for an optional string field."""

    if value is None:
        return None, False
    text = str(value)
    if len(text) > INLINE_TEXT_MAX_CHARS:
        return None, True
    return {"type": INLINE_TEXT_TYPE, "text": text}, False


def _parse_incomplete_items(raw_items: Sequence[str]) -> list[dict[str, str]]:
    parsed: list[dict[str, str]] = []
    for item in raw_items:
        part, _, item_id = str(item).partition(":")
        part = part.strip()
        item_id = item_id.strip()
        if part in _INCOMPLETE_PARTS and _RECORD_ID_RE.fullmatch(item_id):
            parsed.append({"part": part, "id": item_id})
    return parsed


def _objective_linked_task_ids(objective: ObjectiveRecord) -> tuple[str, ...]:
    """Task IDs linked on the Objective record, including promoted tasks with objective_id=None in custody (C17)."""

    ids: list[str] = []
    seen: set[str] = set()
    candidates: list[Optional[str]] = [
        *list(objective.related_task_ids or ()),
        *list(objective.recovery_task_ids or ()),
        objective.promoted_from_task_id,
    ]
    for candidate in candidates:
        cleaned = str(candidate or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ids.append(cleaned)
    return tuple(ids)


_RUNNING_DEPARTURE_OBJECTIVE_STATES = frozenset(
    {ObjectiveStatus.PROPOSED, ObjectiveStatus.ACTIVE, ObjectiveStatus.BLOCKED}
)


@dataclass(frozen=True)
class _ListCaller:
    """Resolved caller for ``objectives.list``: gateway command vs ``lead_host`` root task (C18)."""

    from_lead_host: bool
    person: Optional[CommandPerson]
    reason: str
    person_id: Optional[str] = None


@dataclass
class _TeamPersonLinkSwitch:
    """Turns an Objective's managed schedules and heartbeats on/off for ``person``."""

    person: CommandPerson
    schedule_store: Optional[ScheduleStore]
    heartbeat_store: Optional[HeartbeatStore]
    logger: logging.Logger
    authority_mode: ScheduleMutationAuthorityMode = ScheduleMutationAuthorityMode.AUTHENTICATED_GATEWAY_USER
    actor_principal_id: Optional[str] = None
    may_change_system_schedule: Optional[Callable[[CommandPerson], bool]] = None

    def switch_schedule(
        self, objective_id: str, link: ObjectiveScheduleLink, enabled: bool
    ) -> LinkSwitchResult:
        if self.schedule_store is None:
            return LinkSwitchResult.FAILED
        schedule = self.schedule_store.get_scheduled_message(link.schedule_id)
        if schedule is None:
            return LinkSwitchResult.MISSING
        if not schedule_owned_by(schedule, person_id=self.person.person_id, action=PRIVATE_UPDATE):
            self.logger.warning(
                "Objective control refused to mutate a schedule not owned by the caller. "
                "event=team_objective_schedule_ownership_refused "
                "objective_id=%s schedule_id=%s person_id=%s",
                objective_id,
                link.schedule_id,
                self.person.person_id,
            )
            return LinkSwitchResult.FAILED
        is_own_objective_work_schedule = (
            getattr(schedule, "system_schedule_kind", None) == SystemScheduleKind.OBJECTIVE_WORK_SESSION
            and str(getattr(schedule, "objective_id", None) or "").strip() == objective_id
        )
        if (
            is_system_managed_schedule(schedule)
            and not is_own_objective_work_schedule
            and self.authority_mode != ScheduleMutationAuthorityMode.TRUSTED_RUNTIME
        ):
            allowed = (
                self.may_change_system_schedule(self.person)
                if self.may_change_system_schedule is not None
                else False
            )
            if not allowed:
                self.logger.warning(
                    "Objective control left a protected system schedule alone. "
                    "event=team_objective_system_schedule_skipped "
                    "objective_id=%s schedule_id=%s person_id=%s",
                    objective_id,
                    link.schedule_id,
                    self.person.person_id,
                )
                return LinkSwitchResult.SKIPPED
        operation = (
            ScheduleMutationOperation.ENABLE if enabled else ScheduleMutationOperation.DISABLE
        )
        candidate = schedule.model_copy(deep=True)
        candidate.enabled = enabled
        permit = build_schedule_mutation_permit(
            schedule=schedule,
            operation=operation,
            authority_mode=self.authority_mode,
            actor_principal_id=self.actor_principal_id or self.person.person_id,
            owner_canonical_user_id=self.person.person_id,
            team_id=self.person.team_id,
            candidate=candidate,
        )
        try:
            changed = self.schedule_store.set_enabled(
                link.schedule_id,
                enabled,
                operation=operation,
                system_mutation_permit=permit,
                change_writer=ScheduleWriter.person(self.person.team_id, self.person.person_id),
            )
        except Exception as exc:
            self.logger.warning(
                "Objective control schedule mutation failed. "
                "event=team_objective_schedule_mutation_failed "
                "objective_id=%s schedule_id=%s error=%s",
                objective_id,
                link.schedule_id,
                exc,
            )
            return LinkSwitchResult.FAILED
        return LinkSwitchResult.SWITCHED if changed else LinkSwitchResult.FAILED

    def switch_heartbeat(
        self, objective_id: str, link: ObjectiveHeartbeatLink, enabled: bool
    ) -> LinkSwitchResult:
        if self.heartbeat_store is None:
            return LinkSwitchResult.FAILED
        try:
            item = self.heartbeat_store.set_item_enabled(
                link.heartbeat_item_id,
                enabled,
                writer=HeartbeatWriter.person(self.person.team_id, self.person.person_id),
            )
        except Exception as exc:
            self.logger.warning(
                "Objective control heartbeat mutation failed. "
                "event=team_objective_heartbeat_mutation_failed "
                "objective_id=%s heartbeat_item_id=%s error=%s",
                objective_id,
                link.heartbeat_item_id,
                exc,
            )
            return LinkSwitchResult.FAILED
        return LinkSwitchResult.SWITCHED if item is not None else LinkSwitchResult.MISSING


class _TeamObjectiveManager:
    """Lightweight manager facade hosting ``ObjectiveCoordinator`` for ``team_services`` (C04).

    Routes every Objective write through ``ObjectiveCoordinator`` and ``apply_objective_lifecycle``
    under the lead's canonical durable scope without instantiating a live ``TaskManager``.
    """

    def __init__(
        self,
        *,
        team_id: str,
        lead_agent_type: str,
        objective_repository: ObjectiveRepository,
        durable_owner_scope_repository: DurableOwnerScopeRepository,
        plan_repository: PlanRepository,
        objective_work_repository: Optional[ObjectiveWorkRepository],
        logger: logging.Logger,
    ) -> None:
        durable_scope = manager_durable_scope_id(
            team_id=team_id,
            named_agent_type=lead_agent_type,
            fallback_agent_id=None,
        )
        if not durable_scope:
            raise ValueError(
                f"Cannot derive durable manager scope for team={team_id!r}, lead_agent_type={lead_agent_type!r}."
            )
        self._durable_scope = durable_scope
        self.identity = RuntimeOwnerIdentity(
            owner_agent_id=durable_scope,
            owner_agent_name=lead_agent_type,
            team_id=team_id,
            owner_named_agent_type=lead_agent_type,
        )
        self.objective_repository = objective_repository
        self.objective_work_repository = objective_work_repository
        self.plan_repository = plan_repository
        self.objective_state = ObjectiveRuntimeState()
        self.plan_state = PlanRuntimeState()
        self.task_state = TaskRuntimeState()
        self._logger = logger

        self.objective_work_coordinator: Optional[ObjectiveWorkSessionCoordinator] = (
            ObjectiveWorkSessionCoordinator(
                operations=ObjectiveWorkSessionCoordinatorOperations(
                    append_objective_event=self._append_objective_event,
                    emit_activity=self._noop,
                    enqueue_next_plan_step_task=self._noop_none,
                    objectives_enabled=self._always_true,
                    persist_runtime_state=self._noop,
                    change_objective=self._change_objective,
                    save_plan=self._save_plan,
                    durable_manager_scope_id=self.durable_manager_scope_id,
                    get_objective=self.get_objective,
                    get_plan=self.get_plan,
                    get_task_info=self._noop_none,
                ),
                identity=self.identity,
                plan_state=self.plan_state,
                task_state=self.task_state,
                activity_enabled=lambda: False,
                logger=logger,
                objective_repository=objective_repository,
                objective_work_config=ObjectiveWorkExecutionConfig(
                    default_profile="standard",
                    profiles={
                        "standard": ObjectiveWorkProfile(
                            cadence_cron="0 9 * * *",
                            budget=ObjectiveWorkBudget(
                                active_seconds=300,
                                checkpoint_reserve_seconds=30,
                                turns=10,
                                checkpoint_reserve_turns=1,
                                total_tokens=100000,
                                checkpoint_reserve_tokens=5000,
                                tool_calls=50,
                                checkpoint_reserve_tool_calls=5,
                            ),
                        )
                    },
                ),
                objective_work_repository=objective_work_repository,
            )
            if objective_work_repository is not None
            else None
        )
        self.plan_coordinator = PlanCoordinator(
            operations=PlanCoordinatorOperations(
                append_objective_event=self._append_objective_event,
                build_plan_step_problem_statement=self._noop_str,
                compact_plan_step_text=self._compact_text,
                emit_activity=self._noop,
                ensure_execution_digest=self._noop_none,
                get_objective_for_plan_id=self._noop_none,
                get_task_objective_record=self._noop_none,
                get_top_level_task_id=self._noop_none,
                new_plan_id=partial(new_id, "plan_id"),
                persist_runtime_state=self._noop,
                plans_enabled=self._always_true,
                change_objective=self._change_objective,
                add_task=self._noop_none,
                append_history_entry=self._noop_none,
                append_history_entry_to_archived_task=self._noop_none,
                durable_manager_scope_id=self.durable_manager_scope_id,
                enqueue_task=self._noop_false,
                get_execution_digest=self._noop_none,
                get_task_from_db=self._noop_none,
                get_task_info=self._noop_none,
                get_task_objective_id=self._noop_none,
                is_waiting_on_task_query=self._noop_false,
                update_main_task_state=self._noop_none,
            ),
            identity=self.identity,
            objective_state=self.objective_state,
            plan_state=self.plan_state,
            task_state=self.task_state,
            logger=logger,
            objective_work_coordinator=self.objective_work_coordinator,  # type: ignore[arg-type]
            plan_repository=plan_repository,
        )
        self.objective_coordinator = ObjectiveCoordinator(
            operations=ObjectiveCoordinatorOperations(
                emit_activity=self._noop,
                new_objective_id=partial(new_id, "objective_id"),
                objectives_enabled=self._always_true,
                persist_runtime_state=self._noop,
                save_plan=self._save_plan,
                sync_plan_from_task=self._noop_none,
                add_task=self._noop_none,
                append_history_entry=self._noop_none,
                durable_manager_scope_id=self.durable_manager_scope_id,
                fail_task=self._noop_none,
                finish_task_terminalization=self._noop_none,
                get_plan=self.get_plan,
                get_task_from_db=self._noop_none,
                get_task_info=self._noop_none,
                get_task_plan_id=self._noop_none,
                is_terminal_state=self._is_terminal_state,
                set_task_plan=self._noop,
            ),
            identity=self.identity,
            objective_state=self.objective_state,
            plan_state=self.plan_state,
            task_state=self.task_state,
            logger=logger,
            durable_owner_scope_repository=durable_owner_scope_repository,
            objective_repository=objective_repository,
            objective_work_repository=objective_work_repository,
            plan_coordinator=self.plan_coordinator,
        )

    @staticmethod
    def _always_true() -> bool:
        return True

    @staticmethod
    def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    @staticmethod
    def _noop_none(*_args: Any, **_kwargs: Any) -> Any:
        return None

    @staticmethod
    def _noop_false(*_args: Any, **_kwargs: Any) -> bool:
        return False

    @staticmethod
    def _noop_str(*_args: Any, **_kwargs: Any) -> str:
        return ""

    @staticmethod
    def _compact_text(value: Any, *, max_chars: int = 1200) -> str:
        return str(value or "")[:max_chars]

    @staticmethod
    def _is_terminal_state(state: ProgressState) -> bool:
        return state in {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
            ProgressState.ABANDONED,
        }

    def durable_manager_scope_id(self) -> str:
        return self._durable_scope

    def _append_objective_event(self, *args: Any, **kwargs: Any) -> Any:
        return self.objective_coordinator._append_objective_event(*args, **kwargs)  # noqa: SLF001

    def _change_objective(self, objective_id: str, change: Any, *, step: str) -> Optional[ObjectiveRecord]:
        return self.objective_coordinator.change_objective(objective_id, change, step=step)

    def _save_plan(self, plan: PlanRecord) -> bool:
        self.plan_repository.save_plan(plan)
        return True

    def get_plan(self, plan_id: Optional[str]) -> Optional[PlanRecord]:
        if not plan_id:
            return None
        return self.plan_repository.get_plan(plan_id, owner_agent_id=self._durable_scope)

    def get_objective(self, objective_id: str) -> Optional[ObjectiveRecord]:
        return self.objective_coordinator.get_objective(objective_id)

    def get_user_owned_objective(
        self,
        objective_id: str,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        adopt_live_custody: bool = True,
    ) -> Optional[ObjectiveRecord]:
        return self.objective_coordinator.get_user_owned_objective(
            objective_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            adopt_live_custody=adopt_live_custody,
        )

    def list_user_owned_objectives(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 500,
        include_closed: bool = False,
    ) -> list[ObjectiveRecord]:
        return self.objective_coordinator.list_user_owned_objectives(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            limit=limit,
            include_closed=include_closed,
        )

    def update_objective_status(self, *args: Any, **kwargs: Any) -> Optional[ObjectiveRecord]:
        return self.objective_coordinator.update_objective_status(*args, **kwargs)


@dataclass(frozen=True)
class _PreparedControl:
    """Outcome of the locked lifecycle phase of an Objective control."""

    reply: Optional[dict[str, Any]] = None
    outcome: Optional[ObjectiveLifecycleOutcome] = None


class ObjectiveOperations:
    """Serves ``objectives.list``, ``.pause``, ``.resume``, ``.stop``, ``.abandon``, ``.delete``."""

    def __init__(
        self,
        *,
        team_id: str,
        lead_agent_type: str,
        objective_repository: ObjectiveRepository,
        durable_owner_scope_repository: DurableOwnerScopeRepository,
        plan_repository: PlanRepository,
        custody_repository: TeamCustodyRepository,
        stopper: TeamTaskStopper,
        people: PeopleDirectory,
        objective_work_repository: Optional[ObjectiveWorkRepository] = None,
        schedule_store: Optional[ScheduleStore] = None,
        heartbeat_store: Optional[HeartbeatStore] = None,
        may_change_system_schedule: Optional[Callable[[CommandPerson], bool]] = None,
        blobs: Any = None,
        team_view: Optional[TeamViewWriter] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._team_id = team_id
        self._lead_agent_type = lead_agent_type
        self._objective_repository = objective_repository
        self._durable_owner_scope_repository = durable_owner_scope_repository
        self._plan_repository = plan_repository
        self._objective_work_repository = objective_work_repository
        self._custody_repository = custody_repository
        self._stopper = stopper
        self._people = people
        self._schedule_store = schedule_store
        self._heartbeat_store = heartbeat_store
        self._may_change_system_schedule = may_change_system_schedule
        self._blobs = blobs
        self._team_view = team_view
        self._clock = clock
        self._logger = logger or logging.getLogger(__name__)
        self._manager = _TeamObjectiveManager(
            team_id=team_id,
            lead_agent_type=lead_agent_type,
            objective_repository=objective_repository,
            durable_owner_scope_repository=durable_owner_scope_repository,
            plan_repository=plan_repository,
            objective_work_repository=objective_work_repository,
            logger=self._logger,
        )

    def family(self) -> OperationFamily:
        return OperationFamily(
            handlers={kind: self.handle for kind in OBJECTIVE_KINDS},
            side_by_side=SIDE_BY_SIDE_KINDS,
        )

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        kind = verified.frame.kind
        if kind == "objectives.list":
            return await self._handle_list(verified)
        if kind.startswith("objectives."):
            action = kind.removeprefix("objectives.")
            if action in _CONTROL_TARGETS:
                return await self._handle_control(action, verified)
        raise FrameRefused("unsupported_kind", f"unsupported objective operation {kind!r}")

    # -- Caller resolution ------------------------------------------------------------

    def _list_person(self, verified: VerifiedFrame) -> _ListCaller:
        """Resolve caller for ``objectives.list`` (gateway ``command`` or ``lead_host`` ``root_task``; C18, SEC-1, SEC-5)."""

        authority = verified.authority
        certificate = verified.certificate
        session = verified.session
        if (
            authority is not None
            and certificate is not None
            and _LEAD_HOST_ROLE in certificate.roles
            and authority.token.bound_to.type == ROOT_TASK_BINDING
        ):
            if session is None or session.agent_role != "lead":
                return _ListCaller(
                    from_lead_host=True,
                    person=None,
                    reason="Only the team lead agent may list Objectives with a root task token.",
                    person_id=None,
                )
            person_ref = authority.token.person
            if not isinstance(person_ref, str) or not person_ref.strip():
                # System root tasks on lead_host omit person (pydantic.MISSING / None) and
                # carry schedule_id; they see team Objectives only.
                schedule_id = authority.token.schedule_id
                if not isinstance(schedule_id, str) or not schedule_id.strip():
                    return _ListCaller(
                        from_lead_host=True,
                        person=None,
                        reason="A system root task token must name its schedule.",
                        person_id=None,
                    )
                return _ListCaller(from_lead_host=True, person=None, reason="", person_id=None)
            now = self._people.person_by_ref(person_ref.strip())
            if now is None:
                return _ListCaller(
                    from_lead_host=True,
                    person=None,
                    reason="The root task names a person this team does not know.",
                    person_id=None,
                )
            if not now.active or not now.roles:
                return _ListCaller(
                    from_lead_host=True,
                    person=None,
                    reason=f"The person is {now.describe()} in this team.",
                    person_id=now.person_id,
                )
            return _ListCaller(
                from_lead_host=True,
                person=CommandPerson(now.person_id, self._people.team_id, now.roles),
                reason="",
                person_id=now.person_id,
            )
        check = command_person(verified, self._people, self._logger)
        return _ListCaller(
            from_lead_host=False,
            person=check.person,
            reason=check.reason,
            person_id=check.person_id,
        )

    # -- objectives.list --------------------------------------------------------------

    async def _handle_list(self, verified: VerifiedFrame) -> dict[str, Any]:
        caller = await asyncio.to_thread(self._list_person, verified)
        if caller.reason or (not caller.from_lead_host and caller.person is None):
            return _message_reply("runtime_error", caller.reason or "Authenticated person required.")

        from custom_messages.wire.frame import wire_optional
        from custom_messages.wire.models import ObjectivesListBody

        body = verified.require_body(ObjectivesListBody)
        request_id = body.request_id
        offset = max(0, int(wire_optional(body.offset, 0)))
        limit = max(1, min(int(wire_optional(body.limit, 100)), 100))
        statuses = {str(s) for s in (wire_optional(body.statuses) or ()) if str(s)}
        horizons = {str(h) for h in (wire_optional(body.horizons) or ()) if str(h)}
        # C18: Contract defaults include_closed to True for gateway callers and False for lead_host callers.
        raw_include_closed = wire_optional(body.include_closed)
        default_include_closed = not caller.from_lead_host
        explicit_include_closed = (
            default_include_closed if raw_include_closed is None else bool(raw_include_closed)
        )
        include_closed = explicit_include_closed or bool(
            statuses and (statuses & _TERMINAL_STATUS_VALUES)
        )

        try:
            page_records, total = await asyncio.to_thread(
                self._load_list_page,
                caller,
                offset=offset,
                limit=limit,
                statuses=statuses,
                horizons=horizons,
                include_closed=include_closed,
            )
            reply = await self._build_list_reply(
                caller.person,
                page_records,
                total=total,
                offset=offset,
                request_id=request_id,
            )
        except Exception:
            self._logger.exception(
                "Objectives list failed. event=team_objectives_list_failed team=%s person=%s request_id=%s",
                self._team_id,
                caller.person.person_id if caller.person is not None else None,
                request_id,
            )
            return _message_reply("runtime_error", "Objectives could not be loaded.")

        body_model("objectives.list.reply")[0].validate_python(reply)
        return reply

    def _load_list_page(
        self,
        caller: _ListCaller,
        *,
        offset: int,
        limit: int,
        statuses: set[str],
        horizons: set[str],
        include_closed: bool,
    ) -> tuple[list[tuple[ObjectiveRecord, Optional[PlanRecord], Optional[str]]], int]:
        sorted_statuses = sorted(statuses) if statuses else None
        sorted_horizons = sorted(horizons) if horizons else None
        if caller.from_lead_host:
            view = ObjectiveView(
                person_id=caller.person.person_id if caller.person is not None else None
            )
            listed, total = self._objective_repository.list_objectives_page(
                limit=limit,
                offset=offset,
                owner_agent_id=self._manager.durable_manager_scope_id(),
                statuses=sorted_statuses,
                horizons=sorted_horizons,
                include_closed=include_closed,
                view=view,
            )
            page: list[tuple[ObjectiveRecord, Optional[PlanRecord], Optional[str]]] = []
            for entry in listed:
                record = self._manager.objective_coordinator.get_objective(entry.objective_id)
                if record is None:
                    continue
                plan = (
                    self._manager.plan_coordinator.get_plan(record.current_plan_id)
                    if record.current_plan_id
                    else None
                )
                policy_status = self._read_work_policy_status(record)
                page.append((record, plan, policy_status))
            return page, total

        assert caller.person is not None
        person = caller.person
        discovered, total = self._objective_repository.list_objectives_for_user_page(
            owner_canonical_user_id=person.person_id,
            team_id=self._team_id,
            limit=limit,
            offset=offset,
            include_closed=include_closed,
            statuses=sorted_statuses,
            horizons=sorted_horizons,
        )
        page = []
        for candidate in discovered:
            decision = private_access(
                person_id=person.person_id,
                owner_id=candidate.owner_canonical_user_id,
                resource_type=RESOURCE_OBJECTIVE,
                resource_id=candidate.objective_id,
                action=PRIVATE_READ,
            )
            if not decision.allowed:
                continue
            adopted = self._manager.objective_coordinator.get_user_owned_objective(
                candidate.objective_id,
                owner_canonical_user_id=person.person_id,
                team_id=self._team_id,
                adopt_live_custody=True,
            )
            if adopted is None:
                continue
            plan = self._manager.plan_coordinator.get_plan(adopted.current_plan_id) if adopted.current_plan_id else None
            policy_status = self._read_work_policy_status(adopted)
            page.append((adopted, plan, policy_status))
        return page, total

    def _read_work_policy_status(self, objective: ObjectiveRecord) -> Optional[str]:
        if self._objective_work_repository is None:
            return None
        owner_scope = str(objective.owner_agent_id or self._manager.durable_manager_scope_id())
        try:
            policy = self._objective_work_repository.get_policy(
                objective.objective_id,
                owner_agent_id=owner_scope,
            )
        except Exception:
            self._logger.exception(
                "Objective listing could not read work policy. "
                "event=team_objective_policy_read_failed team=%s objective_id=%s",
                self._team_id,
                objective.objective_id,
            )
            return None
        if policy is None:
            return None
        raw = getattr(policy.status, "value", policy.status)
        return str(raw) if raw in {"active", "paused", "disabled"} else None

    async def _build_list_reply(
        self,
        person: Optional[CommandPerson],
        page_records: Sequence[tuple[ObjectiveRecord, Optional[PlanRecord], Optional[str]]],
        *,
        total: int,
        offset: int,
        request_id: str,
    ) -> dict[str, Any]:
        shown: list[dict[str, Any]] = []
        base_size = encoded_size({"outcome": "ok", "objectives": [], "total": total, "next_offset": total})
        current_size = base_size
        person_ref = self._people.person_ref(person.person_id) if person is not None else None

        for objective, plan, policy_status in page_records:
            wire_item, full_payload, inline_overflowed = self._encode_objective_item(
                objective, plan, policy_status
            )
            item_size = encoded_size(wire_item)
            needs_blob = inline_overflowed or item_size > (REPLY_BODY_MAX_BYTES - _ITEM_OVERFLOW_RESERVE_BYTES)
            if not needs_blob and not shown and current_size + item_size + 1 > REPLY_BODY_MAX_BYTES:
                needs_blob = True

            if needs_blob:
                blob_ref = await self._store_details_blob(
                    objective.objective_id,
                    full_payload,
                    person_ref=person_ref,
                    request_id=request_id,
                )
                if blob_ref is None:
                    if shown:
                        break
                    return _message_reply(
                        "runtime_error",
                        f"Objective {objective.objective_id} is too large to send without blob storage.",
                    )
                wire_item = self._compact_objective_item(wire_item, blob_ref)
                item_size = encoded_size(wire_item)

            if current_size + item_size + 1 > REPLY_BODY_MAX_BYTES:
                if shown:
                    break
                return _message_reply(
                    "runtime_error",
                    f"Objective {objective.objective_id} exceeds the reply frame size limit.",
                )
            shown.append(wire_item)
            current_size += item_size + 1

        reply: dict[str, Any] = {
            "outcome": "ok",
            "objectives": shown,
            "total": total,
        }
        following = offset + len(shown)
        if shown and following < total:
            reply["next_offset"] = following
        return reply

    def _encode_objective_item(
        self,
        objective: ObjectiveRecord,
        plan: Optional[PlanRecord],
        policy_status: Optional[str],
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        now = self._clock()
        seen_ver = _whole_record_digest(objective)
        obj_ver = compute_objective_version(objective)
        updated_at = _wire_timestamp(objective.updated_at, fallback=now) or format_timestamp(_utc(now))
        actions = available_objective_actions(objective.status)

        inline_overflowed = False
        wire: dict[str, Any] = {
            "objective_id": objective.objective_id,
            "seen_version": seen_ver,
            "title": str(objective.title or "")[:_MAX_TITLE_CHARS],
            "status": objective.status.value,
            "horizon": objective.horizon.value,
            "priority": objective.priority.value,
            "available_actions": actions,
            "objective_version": obj_ver,
            "updated_at": updated_at,
        }
        full: dict[str, Any] = {
            "objective_id": objective.objective_id,
            "seen_version": seen_ver,
            "title": str(objective.title or ""),
            "status": objective.status.value,
            "horizon": objective.horizon.value,
            "priority": objective.priority.value,
            "available_actions": actions,
            "objective_version": obj_ver,
            "updated_at": updated_at,
        }

        for field, raw_val in (
            ("desired_outcome", objective.desired_outcome),
            ("progress_summary", objective.progress_summary),
            ("current_focus", objective.current_focus),
            ("plan_summary", getattr(plan, "plan_summary", None) if plan is not None else None),
            ("deletion_summary", objective.deletion_summary),
        ):
            if raw_val is not None:
                full[field] = str(raw_val)
            encoded, overflowed = _inline_text(raw_val)
            if overflowed:
                inline_overflowed = True
            elif encoded is not None:
                wire[field] = encoded

        plan_steps = list(getattr(plan, "plan_steps", None) or ()) if plan is not None else []
        if not plan_steps and plan is not None:
            plan_steps = list(getattr(plan, "plan_items", None) or ())
        wire_subgoals: list[dict[str, Any]] = []
        full_subgoals: list[dict[str, Any]] = []
        for step in plan_steps:
            step_id = _valid_pattern(getattr(step, "step_id", None), _RECORD_ID_RE)
            if step_id is None:
                continue
            status_val = getattr(getattr(step, "status", None), "value", getattr(step, "status", "planned"))
            raw_title = str(getattr(step, "title", "") or "")
            raw_detail = getattr(step, "status_detail", None)
            raw_result = getattr(step, "result_summary", None) or getattr(step, "resolution_summary", None)
            full_sg: dict[str, Any] = {"step_id": step_id, "title": raw_title, "status": str(status_val)}
            if raw_detail is not None:
                full_sg["status_detail"] = str(raw_detail)
            if raw_result is not None:
                full_sg["result_summary"] = str(raw_result)
            full_subgoals.append(full_sg)

            enc_title, ov_t = _inline_text(raw_title)
            enc_detail, ov_d = _inline_text(raw_detail)
            enc_result, ov_r = _inline_text(raw_result)
            if ov_t or ov_d or ov_r:
                inline_overflowed = True
            else:
                sg_entry: dict[str, Any] = {
                    "step_id": step_id,
                    "title": enc_title or {"type": INLINE_TEXT_TYPE, "text": ""},
                    "status": str(status_val),
                }
                if enc_detail is not None:
                    sg_entry["status_detail"] = enc_detail
                if enc_result is not None:
                    sg_entry["result_summary"] = enc_result
                wire_subgoals.append(sg_entry)
        wire["subgoals"] = wire_subgoals
        full["subgoals"] = full_subgoals

        wire_criteria: list[dict[str, Any]] = []
        full_criteria: list[dict[str, Any]] = []
        for crit in objective.success_criteria:
            crit_id = _valid_pattern(crit.criterion_id, _RECORD_ID_RE)
            if crit_id is None:
                continue
            crit_ts = _wire_timestamp(crit.updated_at, fallback=now) or updated_at
            crit_status = getattr(crit.status, "value", str(crit.status))
            full_c: dict[str, Any] = {
                "criterion_id": crit_id,
                "description": str(crit.description or ""),
                "status": crit_status,
                "updated_at": crit_ts,
            }
            if crit.evidence_summary is not None:
                full_c["evidence_summary"] = str(crit.evidence_summary)
            full_criteria.append(full_c)

            enc_desc, ov_desc = _inline_text(crit.description)
            enc_ev, ov_ev = _inline_text(crit.evidence_summary)
            if ov_desc or ov_ev:
                inline_overflowed = True
            else:
                c_entry: dict[str, Any] = {
                    "criterion_id": crit_id,
                    "description": enc_desc or {"type": INLINE_TEXT_TYPE, "text": ""},
                    "status": crit_status,
                    "updated_at": crit_ts,
                }
                if enc_ev is not None:
                    c_entry["evidence_summary"] = enc_ev
                wire_criteria.append(c_entry)
        wire["success_criteria"] = wire_criteria
        full["success_criteria"] = full_criteria

        schedule_ids = [
            sid
            for link in objective.schedule_links
            if (sid := _valid_pattern(link.schedule_id, _RECORD_ID_RE)) is not None
        ]
        heartbeat_ids = [
            hid
            for link in objective.heartbeat_links
            if (hid := _valid_pattern(link.heartbeat_item_id, _RECORD_ID_RE)) is not None
        ]
        wire["schedule_ids"] = schedule_ids
        wire["heartbeat_item_ids"] = heartbeat_ids
        full["schedule_ids"] = schedule_ids
        full["heartbeat_item_ids"] = heartbeat_ids

        if policy_status is not None:
            wire["work_policy_status"] = policy_status
            full["work_policy_status"] = policy_status
        for field, raw_ts in (
            ("deletion_requested_at", objective.deletion_requested_at),
            ("deleted_at", objective.deleted_at),
            ("created_at", objective.created_at),
        ):
            formatted = _wire_timestamp(raw_ts)
            if formatted is not None:
                wire[field] = formatted
                full[field] = formatted
        for field, raw_id in (
            ("current_plan_id", objective.current_plan_id),
            ("root_conversation_id", objective.root_conversation_id),
            ("created_by_task_id", objective.created_by_task_id),
            ("promoted_from_task_id", objective.promoted_from_task_id),
        ):
            valid_id = _valid_pattern(raw_id, _RECORD_ID_RE)
            if valid_id is not None:
                wire[field] = valid_id
                full[field] = valid_id
        if objective.owner_agent_id:
            owner_str = str(objective.owner_agent_id)[:_MAX_TITLE_CHARS]
            wire["owner_agent_id"] = owner_str
            full["owner_agent_id"] = owner_str
        if objective.owner_agent_name is not None:
            name_str = str(objective.owner_agent_name)[:_MAX_TITLE_CHARS]
            wire["owner_agent_name"] = name_str
            full["owner_agent_name"] = name_str
        if objective.owner_canonical_user_id:
            owner_ref = self._people.person_ref(objective.owner_canonical_user_id)
            if owner_ref:
                wire["owner_person"] = owner_ref
                full["owner_person"] = owner_ref
        valid_team = _valid_pattern(objective.team_id, _TEAM_ID_RE)
        if valid_team is not None:
            wire["team_id"] = valid_team
            full["team_id"] = valid_team
        valid_type = _valid_pattern(objective.owner_named_agent_type, _AGENT_TYPE_RE)
        if valid_type is not None:
            wire["owner_named_agent_type"] = valid_type
            full["owner_named_agent_type"] = valid_type

        return wire, full, inline_overflowed

    @staticmethod
    def _compact_objective_item(wire: Mapping[str, Any], blob_ref: Mapping[str, Any]) -> dict[str, Any]:
        """Keep required fields + scalar metadata and replace bulky inline fields with ``details_file``."""

        kept_keys = (
            "objective_id",
            "seen_version",
            "title",
            "status",
            "horizon",
            "priority",
            "available_actions",
            "objective_version",
            "updated_at",
            "current_plan_id",
            "work_policy_status",
            "deletion_requested_at",
            "deleted_at",
            "owner_agent_id",
            "root_conversation_id",
            "created_by_task_id",
            "promoted_from_task_id",
            "owner_agent_name",
            "owner_person",
            "team_id",
            "owner_named_agent_type",
            "created_at",
        )
        compact = {key: wire[key] for key in kept_keys if key in wire}
        compact["details_file"] = dict(blob_ref)
        return compact

    async def _store_details_blob(
        self,
        objective_id: str,
        payload: Mapping[str, Any],
        *,
        person_ref: Optional[str],
        request_id: str,
    ) -> Optional[dict[str, Any]]:
        if self._blobs is None:
            return None
        raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        owner = BlobOwner(request_id=request_id, person_ref=person_ref)
        name = f"objective-{objective_id}.json"
        if hasattr(self._blobs, "put_and_register"):
            ref = await self._blobs.put_and_register(
                raw_bytes,
                owner,
                media_type="application/json",
                name=name,
            )
            return dict(ref)
        ref = await self._blobs.put(
            raw_bytes,
            media_type="application/json",
            owner=owner,
            name=name,
        )
        return dict(ref)

    # -- objectives.{pause,resume,stop,abandon,delete} --------------------------------

    async def _handle_control(self, action: str, verified: VerifiedFrame) -> dict[str, Any]:
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        once: Optional[CommandOnce] = None
        if check.person_id is not None:
            once = CommandOnce.for_frame(
                self._custody_repository,
                verified,
                team_id=self._team_id,
                person_id=check.person_id,
                clock=self._clock,
                key_taken=lambda error: _message_reply("runtime_error", str(error)),
                not_stored=_message_reply(
                    "runtime_error",
                    "The Objective change could not be recorded. Refresh Objectives before trying again.",
                ),
                logger=self._logger,
            )
            stored = await asyncio.to_thread(once.stored_reply)
            if stored is not None:
                return stored

        if check.person is None:
            reply = _message_reply("not_allowed", check.reason)
            return await asyncio.to_thread(once.final, reply) if once is not None else reply

        from pydantic import MISSING

        from custom_messages.wire.frame import wire_optional
        from custom_messages.wire.models import (
            ObjectivesAbandonBody,
            ObjectivesDeleteBody,
            ObjectivesPauseBody,
            ObjectivesResumeBody,
            ObjectivesStopBody,
        )

        body = verified.require_body(
            (ObjectivesPauseBody, ObjectivesResumeBody, ObjectivesStopBody, ObjectivesAbandonBody, ObjectivesDeleteBody)
        )
        request_id = body.request_id
        objective_id = body.objective_id
        seen_version = body.seen_version
        raw_reason = wire_optional(getattr(body, "reason", MISSING))
        reason = str(raw_reason or "").strip() or None
        kind = verified.frame.kind

        try:
            prepared = await asyncio.to_thread(
                self._apply_control_locked,
                action,
                person=check.person,
                request_id=request_id,
                objective_id=objective_id,
                seen_version=seen_version,
                reason=reason,
            )
        except Exception:
            self._logger.exception(
                "Objective control failed before task cancellation. "
                "event=team_objective_control_failed team=%s person=%s action=%s objective_id=%s",
                self._team_id,
                check.person.person_id,
                action,
                objective_id,
            )
            reply = _message_reply("runtime_error", f"Objective {objective_id} could not be updated.")
            body_model(f"{kind}.reply")[0].validate_python(reply)
            return reply

        if prepared.reply is not None:
            reply = prepared.reply
            body_model(f"{kind}.reply")[0].validate_python(reply)
            if once is None:
                return reply
            return await asyncio.to_thread(
                once.store_applied,
                reply,
                log_event="team_objective_reply_not_stored",
            )

        assert prepared.outcome is not None
        outcome = prepared.outcome
        receipts: list[dict[str, Any]] = []
        if action in _ACTIONS_THAT_STOP_WORK:
            _target_status, default_summary = _CONTROL_TARGETS[action]
            try:
                receipts = await self._stopper.stop_by_objective(
                    objective_id,
                    person=check.person,
                    command_id=request_id,
                    reason=reason or default_summary,
                    linked_task_ids=_objective_linked_task_ids(outcome.objective),
                )
            except Exception:
                self._logger.exception(
                    "Objective control failed while stopping active tasks; caller may retry safely. "
                    "event=team_objective_stop_tasks_failed team=%s person=%s action=%s objective_id=%s request_id=%s",
                    self._team_id,
                    check.person.person_id,
                    action,
                    objective_id,
                    request_id,
                )
                reply = _message_reply(
                    "runtime_error",
                    f"Active work for Objective {objective_id} could not be stopped yet. Try again shortly.",
                )
                body_model(f"{kind}.reply")[0].validate_python(reply)
                return reply

        incomplete = _parse_incomplete_items(outcome.incomplete)
        for receipt in receipts:
            if receipt["state"] != "confirmed":
                incomplete.append({"part": OBJECTIVE_PART_TASK, "id": str(receipt["root_task_id"])})

        final_objective = outcome.objective
        if action == "delete":
            try:
                final_objective = await asyncio.to_thread(
                    self._finish_deletion_locked,
                    objective_id,
                    incomplete=incomplete,
                    fallback=outcome.objective,
                )
            except ObjectiveSaveFailed:
                await self._sync_objective_team_view_best_effort(outcome.objective)
                reply = _message_reply(
                    "runtime_error",
                    f"Objective {objective_id} could not be marked deleted. Try again shortly.",
                )
                body_model(f"{kind}.reply")[0].validate_python(reply)
                return reply

        await self._sync_objective_team_view_best_effort(final_objective)

        reply = {
            "outcome": "ok",
            "objective_id": final_objective.objective_id,
            "status": final_objective.status.value,
            "seen_version": _whole_record_digest(final_objective),
            "incomplete": incomplete[:_MAX_INCOMPLETE],
            "receipts": receipts[:_MAX_RECEIPTS],
        }
        body_model(f"{kind}.reply")[0].validate_python(reply)
        if once is None:
            return reply
        return await asyncio.to_thread(
            once.store_applied,
            reply,
            log_event="team_objective_reply_not_stored",
        )

    def _apply_control_locked(
        self,
        action: str,
        *,
        person: CommandPerson,
        request_id: str,
        objective_id: str,
        seen_version: str,
        reason: Optional[str],
    ) -> _PreparedControl:
        """Check ownership, digest, and allowed action, then apply lifecycle under the cross-process lock."""

        with self._objective_repository.objective_lifecycle_lock(self._team_id, objective_id):
            objective = self._manager.objective_coordinator.get_user_owned_objective(
                objective_id,
                owner_canonical_user_id=person.person_id,
                team_id=self._team_id,
                adopt_live_custody=True,
            )
            if objective is None:
                return _PreparedControl(
                    reply=_message_reply("not_found", f"No Objective {objective_id} was found for you.")
                )
            decision = private_access(
                person_id=person.person_id,
                owner_id=objective.owner_canonical_user_id,
                resource_type=RESOURCE_OBJECTIVE,
                resource_id=objective.objective_id,
                action=PRIVATE_DELETE if action == "delete" else PRIVATE_UPDATE,
            )
            if not decision.allowed:
                return _PreparedControl(
                    reply=_message_reply("not_allowed", decision.reason or "You cannot change this Objective.")
                )
            current_version = _whole_record_digest(objective)
            target_status, default_summary = _CONTROL_TARGETS[action]
            active_op = self._objective_repository.get_control_operation(self._team_id, objective_id)
            same_control_retry = (
                active_op is not None
                and active_op.action == action
                and active_op.request_id == request_id
                and active_op.person_id == person.person_id
                and active_op.seen_version == seen_version
                and (
                    objective.status == target_status
                    or (action == "delete" and objective.status == ObjectiveStatus.DELETED)
                )
            )
            same_delete_retry = (
                action == "delete"
                and objective.status in {ObjectiveStatus.DELETING, ObjectiveStatus.DELETED}
                and objective.deletion_operation_id == request_id
            )
            if seen_version != current_version and not (same_control_retry or same_delete_retry):
                return _PreparedControl(
                    reply=_message_reply(
                        "changed_since_read",
                        f"Objective {objective_id} changed since you read it; refresh and try again.",
                        current_version=current_version,
                    )
                )
            if objective.status == ObjectiveStatus.DELETED:
                if action == "delete":
                    rebuilt = self._stopper.rebuild_receipts(
                        command_id=request_id,
                        person_id=person.person_id,
                    )[:_MAX_RECEIPTS]
                    return _PreparedControl(
                        reply={
                            "outcome": "ok",
                            "objective_id": objective.objective_id,
                            "status": ObjectiveStatus.DELETED.value,
                            "seen_version": current_version,
                            "incomplete": [],
                            "receipts": rebuilt,
                        }
                    )
                return _PreparedControl(
                    reply=_message_reply(
                        "action_unavailable",
                        f"Objective {objective_id} was already deleted.",
                        current_status=ObjectiveStatus.DELETED.value,
                    )
                )

            offered = action in available_objective_actions(objective.status)
            if not offered and target_status != objective.status:
                self._logger.info(
                    "Refused an Objective control its status does not offer. "
                    "event=team_objective_action_unavailable team=%s objective_id=%s action=%s status=%s",
                    self._team_id,
                    objective.objective_id,
                    action,
                    objective.status.value,
                )
                return _PreparedControl(
                    reply=_message_reply(
                        "action_unavailable",
                        f"Action {action!r} is unavailable while Objective {objective_id} is {objective.status.value}.",
                        current_status=objective.status.value,
                    )
                )

            # COR-1 / CON-2: record the active control operation inside the lifecycle lock before
            # mutating status so timeout/crash retries under the same (action, request_id, seen_version)
            # converge idempotently instead of caching changed_since_read.
            self._objective_repository.record_control_operation(
                self._team_id,
                objective.objective_id,
                action=action,
                request_id=request_id,
                person_id=person.person_id,
                seen_version=seen_version,
                updated_at=_utc(self._clock()).isoformat(),
            )
            deleting = action == "delete"
            outcome = apply_objective_lifecycle(
                self._manager,
                objective.objective_id,
                ObjectiveStatusChange(
                    status=target_status,
                    summary=reason or default_summary,
                    deletion_operation_id=request_id if deleting else None,
                    policy_person_id=person.person_id,
                    tolerate_missing_links=deleting,
                    writer=ObjectiveWriter.person(self._team_id, person.person_id),
                ),
                _TeamPersonLinkSwitch(
                    person=person,
                    schedule_store=self._schedule_store,
                    heartbeat_store=self._heartbeat_store,
                    logger=self._logger,
                    may_change_system_schedule=self._may_change_system_schedule,
                ),
            )
            if outcome is None:
                return _PreparedControl(
                    reply=_message_reply("not_found", f"No Objective {objective_id} was found for you.")
                )
            return _PreparedControl(outcome=outcome)

    def _finish_deletion_locked(
        self,
        objective_id: str,
        *,
        incomplete: Sequence[Mapping[str, str]],
        fallback: ObjectiveRecord,
    ) -> ObjectiveRecord:
        with self._objective_repository.objective_lifecycle_lock(self._team_id, objective_id):
            if incomplete:
                parts = ", ".join(f"{item['part']}:{item['id']}" for item in incomplete)
                waiting = f"Deletion is waiting for controls to finish: {parts}"

                def note_waiting(objective: ObjectiveRecord) -> bool:
                    # CON-2: never overwrite a completed DELETED tombstone's summary on a racing retry.
                    if objective.status == ObjectiveStatus.DELETED:
                        return False
                    if objective.deletion_summary == waiting:
                        return False
                    objective.deletion_summary = waiting
                    return True

                updated = self._manager.objective_coordinator.change_objective(objective_id, note_waiting)
                return updated or fallback

            deleted = self._manager.objective_coordinator.update_objective_status(
                objective_id,
                ObjectiveStatus.DELETED,
                summary=(
                    "Future execution is disabled and linked active work was stopped. "
                    "Plans, evidence, checkpoints, and audit history were retained."
                ),
                user_visible=True,
            )
            if deleted is None:
                raise ObjectiveSaveFailed(objective_id)
            return deleted

    async def _sync_objective_team_view_best_effort(self, objective: ObjectiveRecord) -> None:
        if self._team_view is None:
            return
        try:
            await self._team_view.sync_objective(objective, now=self._clock())
        except Exception:
            self._logger.warning(
                "Could not mirror Objective change to UA1_TEAM_VIEW; short sync loop will retry. "
                "event=team_objective_view_sync_deferred team=%s objective_id=%s status=%s",
                self._team_id,
                objective.objective_id,
                objective.status.value,
                exc_info=True,
            )

    # -- Person departure support (A5) ------------------------------------------------

    async def stop_person_objectives(
        self,
        person_id: str,
        *,
        reason: str,
        command_id: str,
        actor_principal_id: str = "team_services",
    ) -> tuple[int, list[str]]:
        """Pause/stop all running personal Objectives owned by ``person_id`` under ``objective_lifecycle_lock``."""

        objectives = await asyncio.to_thread(
            self._manager.objective_coordinator.list_user_owned_objectives,
            owner_canonical_user_id=person_id,
            team_id=self._team_id,
            limit=1000,
            include_closed=False,
        )
        owner = CommandPerson(person_id, self._team_id, ())
        stopped_count = 0
        problems: list[str] = []

        for candidate in objectives:
            if self._team_view is not None:
                try:
                    await self._team_view.delete_objective(candidate.objective_id)
                except Exception:
                    self._logger.warning(
                        "Could not remove departed person's Objective from UA1_TEAM_VIEW; sync loop will retry. "
                        "event=person_departure_objective_view_delete_failed team=%s objective_id=%s",
                        self._team_id,
                        candidate.objective_id,
                        exc_info=True,
                    )
            if candidate.status not in _RUNNING_DEPARTURE_OBJECTIVE_STATES:
                continue
            obj_command_id = f"{command_id}:{candidate.objective_id}"[:200]
            try:
                outcome = await asyncio.to_thread(
                    self._pause_for_departure_locked,
                    candidate.objective_id,
                    owner=owner,
                    reason=reason,
                    actor_principal_id=actor_principal_id,
                )
            except Exception as exc:  # noqa: BLE001 - reported; remaining objectives still stop
                self._logger.exception(
                    "Could not stop a departed person's Objective. "
                    "event=person_departure_objective_stop_failed team=%s person_id=%s objective_id=%s",
                    self._team_id,
                    person_id,
                    candidate.objective_id,
                )
                problems.append(f"Objective {candidate.objective_id} could not be stopped ({exc}).")
                continue

            if outcome is None:
                continue

            receipts = await self._stopper.stop_by_objective(
                outcome.objective.objective_id,
                person=owner,
                command_id=obj_command_id,
                reason=reason,
                linked_task_ids=_objective_linked_task_ids(outcome.objective),
            )
            incomplete = list(outcome.incomplete)
            for receipt in receipts:
                if receipt["state"] != "confirmed":
                    incomplete.append(f"{OBJECTIVE_PART_TASK}:{receipt['root_task_id']}")
            if incomplete:
                problems.append(
                    f"Objective {candidate.objective_id} could not be fully stopped ({', '.join(incomplete)})."
                )
            else:
                stopped_count += 1

        return stopped_count, problems

    def _pause_for_departure_locked(
        self,
        objective_id: str,
        *,
        owner: CommandPerson,
        reason: str,
        actor_principal_id: str,
    ) -> Optional[ObjectiveLifecycleOutcome]:
        with self._objective_repository.objective_lifecycle_lock(self._team_id, objective_id):
            objective = self._manager.objective_coordinator.get_user_owned_objective(
                objective_id,
                owner_canonical_user_id=owner.person_id,
                team_id=self._team_id,
                adopt_live_custody=True,
            )
            if objective is None or objective.status not in _RUNNING_DEPARTURE_OBJECTIVE_STATES:
                return None
            return apply_objective_lifecycle(
                self._manager,
                objective.objective_id,
                ObjectiveStatusChange(
                    status=ObjectiveStatus.PAUSED,
                    summary=reason,
                    policy_person_id=owner.person_id,
                ),
                _TeamPersonLinkSwitch(
                    person=owner,
                    schedule_store=self._schedule_store,
                    heartbeat_store=self._heartbeat_store,
                    logger=self._logger,
                    authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
                    actor_principal_id=actor_principal_id,
                ),
            )


__all__ = [
    "OBJECTIVE_CONTROL_ACTIONS",
    "OBJECTIVE_KINDS",
    "ObjectiveOperations",
    "SIDE_BY_SIDE_KINDS",
    "available_objective_actions",
]
