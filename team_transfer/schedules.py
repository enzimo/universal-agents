"""The ``schedules`` section: schedules, where they deliver, the heartbeat list and worker setup.

What travels, and why:

- **Schedules** (``ScheduledMessage``, each as its own document with its
  remaining run count). They keep their ids, on/off state and pause (owner's
  decision). Recurring schedules arrive without a next run time, so the store
  computes it from the import time and runs missed during the move are
  skipped. A one-time schedule keeps its time; if that time passed during the
  move it arrives turned off and is listed. Claims, run permits, run identity
  and the run notes' ledger and state are runtime data and stay behind; the
  manager issues new permits once the gateway has recorded the people.
- **Which schedules.** People's schedules travel when their owner is
  imported. Schedules the runtime manages travel when they are configuration:
  memory reviews, internal-improvement maintenance, Objective work sessions
  (when their objective is imported) and unclassified ones (kept protected as
  they were). The heartbeat launcher is replaced at every gateway start (its
  on/off is the heartbeat setting the ``settings`` section carries), pickup
  checks are obsolete, and after-action reviews, provider-overload retries and
  recovery checkpoints are one-time follow-ups of work that does not move;
  these are listed as not imported. A team maintenance schedule (team memory
  review, internal improvement) whose person is not imported still travels:
  the gateway names a current person at its next start.
- **Who a person's schedule works for.** Vouching is stored directly on each
  schedule row (``scheduled_messages.owner_vouched``), set when a person
  installs a schedule or an administrator vouches it. Export reads
  ``owner_vouched`` directly without needing any signing key, strips runtime
  credentials (``task_context``, ``schedule_run``, and source-keyed
  ``delivery_ref``), and import writes ``owner_vouched`` directly without
  signing anything; ``team_services`` issues fresh scheduler-signed protocol 1
  run permits after start.
- **Under a new team id** (owner's decision 103), the records follow it as they are read:
  ``team_transfer.schedule_team_ids`` says what changes, including the team's maintenance
  schedule, whose ids are built from the team id.
- **Sessions** (routing records only). A person's schedule delivers through a
  chat session, which no other section carries. This section carries the
  sessions carried schedules and delivery targets use, and each imported
  person's current session per chat, with their names and chat routes but no
  conversation: the session's conversation and last task are history and stay
  behind, and so does a Web Chat thread's Run concurrently setting
  (``SessionRecord.parallel_thread``): a carried session starts with the
  concurrent default (on), like any new session. A schedule made in
  a thread set to Run concurrently keeps its own copy in its payload and still
  runs in parallel. Locked saved Ask conversation threads
  (``gateway_sessions.saved_knowledge_page IS NOT NULL``) are never exported:
  locking moves any ``gateway_scheduled_targets`` rows off the locked thread
  onto the person's fresh Ask thread in the same transaction, and export skips
  locked Ask threads (redirecting any remaining schedule target or
  ``delivery_ref`` onto the person's unlocked Ask thread) so a saved Ask thread
  is never reopened on import. Whether a session is its chat's
  current one travels too
  (``channel_current``), because that is where the person's next message
  goes. Sessions are written in key order and an older session a schedule
  uses can sort after the current one, so the writer saves every session
  without switching its chat (``upsert_session_without_switching_chat``) and
  then gives the chat its exported current session. A chat that already has a
  current session (a later batch, after people used the new instance) keeps
  it; the plan lists the session that was current in the export.
- **Delivery targets** (``gateway_scheduled_targets``). Their conversation id
  is kept: it is the id the schedule's own runs use (saved in the schedule's
  task meta), so replies of the first run after the move still find their
  schedule. No conversation content moves with it.
- **Heartbeat list** (source and items). Same instance name, same source id.
  Run times (``last_*``) are runtime data and stay behind.
- **Worker bindings** of people's schedules (``ScheduleWorkerBindingV1``),
  written through the repository's own guarded ``configure`` as revision 1.
  Their saved definition records are review evidence and stay behind (the
  runtime records the current definition again). A binding that was waiting
  for review is imported unblocked and listed: the new instance checks it
  again at its next run. Bindings of system-managed schedules need a schedule
  permit and are left for TeamLead to set up again.
- **Worker pool sizes** TeamArchitect set: the lasting size, and a temporary
  size only while it lasts.
- **Automation jobs and managed services** depend on code revisions, builds
  and artifact files this version of the transfer does not carry yet. They are
  listed so the operator sets them up again; SSH sessions are live leases and
  are not listed.
"""

from __future__ import annotations

import hmac
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterable, Optional

from pydantic import BaseModel

from team_transfer.schedule_records import (
    CarriedScheduleV2,
    ExecutionRecordV1,
    HeartbeatItemV1,
    HeartbeatSourceV1,
    ScheduledTargetV1,
    ScheduleKindDefaultV1,
    ScheduleRecordKind,
    ScheduleTransferRecordV2,
    SessionRouteV1,
    is_one_time,
    record_key,
    run_time_passed,
)
from team_transfer.schedule_writers import ScheduleWriter
from team_transfer.schedule_team_ids import renamed_schedules
from team_transfer.sections import (
    SECTION_UPGRADES,
    TEAM_ID_RENAMES,
    ExportSource,
    ImportContext,
    PlannedRecord,
    RecordOutcome,
    SectionExport,
    SectionFiles,
    SectionRecords,
)

if TYPE_CHECKING:
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

logger = logging.getLogger(__name__)

_ACTIVE_SESSION = "active"
_TEAM_SCOPE = "*"
_NOT_CARRIED_YET = (
    "not carried by the team transfer yet; set it up again in the new instance"
)


def _record(kind: ScheduleRecordKind, record_id: str, **payload: Any) -> dict[str, Any]:
    return ScheduleTransferRecordV2(
        kind=kind, record_id=record_id, **payload
    ).model_dump(mode="json")


# -- which schedules travel ----------------------------------------------------------


def _kind_reasons() -> dict[str, str]:
    """System schedule kinds that do not travel, with the reason listed for each."""

    from custom_messages.enums import SystemScheduleKind

    one_time = "a one-time follow-up of work that does not move"
    return {
        SystemScheduleKind.HEARTBEAT_LAUNCHER.value: (
            "the gateway sets it up again at every start; whether it runs is the heartbeat setting, which is carried"
        ),
        SystemScheduleKind.DELEGATION_ASSURANCE.value: "an obsolete pickup check; this version no longer runs it",
        SystemScheduleKind.AFTER_ACTION_REPORT_REVIEW.value: one_time,
        SystemScheduleKind.PROVIDER_OVERLOAD_RETRY.value: one_time,
        SystemScheduleKind.ISOLATED_RECOVERY_CHECKPOINT.value: one_time,
    }


def _team_kinds() -> frozenset[str]:
    """System schedules for the whole team (``scope`` ``TEAM`` in ``custom_messages.system_schedules``).

    They travel without their person: the gateway names their current person
    at each start. Team kinds that do not travel at all (the heartbeat
    launcher, after-action report reviews) are turned away first by
    ``_kind_reasons``.
    """

    from custom_messages.system_schedules import SystemScheduleScope, system_schedule_specs

    return frozenset(spec.kind.value for spec in system_schedule_specs() if spec.scope is SystemScheduleScope.TEAM)


def _expired(schedule: "ScheduledMessage", now: datetime) -> bool:
    if not schedule.expires_at_utc:
        return False
    end = datetime.fromisoformat(schedule.expires_at_utc.replace("Z", "+00:00"))
    return (end if end.tzinfo else end.replace(tzinfo=timezone.utc)) <= now


# -- export ---------------------------------------------------------------------------


def _schedule_store(config: Any) -> Any:
    from custom_agents.schedule_store import ScheduleStore

    return ScheduleStore(
        storage_settings=config.manager_storage_settings,
        default_cron_timezone=config.user.timezone,
    )


def _gateway_repository(config: Any) -> Any:
    from storage.gateway_state_repository import create_gateway_state_repository

    return create_gateway_state_repository(config.state_storage_settings)


def _without_runtime_data(schedule: "ScheduledMessage") -> "ScheduledMessage":
    """The schedule as configuration: no run identity, tokens, source delivery_ref, or run ledger/state."""

    from custom_messages.contracts.schedule_v1 import (
        ScheduleMemoryLedger,
        ScheduleMemoryState,
    )

    copy = schedule.model_copy(deep=True)
    gateway_context = getattr(copy.payload_meta, "gateway_context", None)
    if gateway_context is not None:
        gateway_context.task_context = None
        gateway_context.schedule_run = None
        gateway_context.delivery_ref = None
    if copy.schedule_memory is not None:
        copy.schedule_memory = copy.schedule_memory.model_copy(
            update={"ledger": ScheduleMemoryLedger(), "state": ScheduleMemoryState()}
        )
    return copy


def _unlocked_schedule_session(repository: Any, session: Any, *, schedule_id: str) -> Any:
    """Return ``session`` if unlocked, or redirect a locked saved Ask thread to the owner's unlocked Ask thread."""

    if session is None or getattr(session, "saved_knowledge_page", None) is None:
        return session
    from ua_kernel.knowledge.vocabulary import KNOWLEDGE_ASK_THREAD_PREFIX

    owner = getattr(session, "owner_canonical_user_id", None)
    channel_name = getattr(session, "channel_name", None)
    chat_id = getattr(session, "chat_id", None)
    replacement = None
    if owner and channel_name and chat_id:
        replacement = repository.find_web_chat_session_by_alias_prefix(
            owner_canonical_user_id=owner,
            channel_name=channel_name,
            chat_id=chat_id,
            alias_prefix=KNOWLEDGE_ASK_THREAD_PREFIX,
            include_archived=False,
            exclude_saved_ask=True,
        )
        if replacement is None:
            replacement = repository.find_web_chat_session_by_alias_prefix(
                owner_canonical_user_id=owner,
                channel_name=channel_name,
                chat_id=chat_id,
                alias_prefix=KNOWLEDGE_ASK_THREAD_PREFIX,
                include_archived=True,
                exclude_saved_ask=True,
            )
    if replacement is not None:
        logger.warning(
            "Redirected carried schedule away from a locked saved Ask thread. "
            "event=team_transfer_schedule_redirected_from_locked_ask_session "
            "schedule_id=%s old_session_key=%s new_session_key=%s",
            schedule_id,
            session.session_key,
            replacement.session_key,
        )
        return replacement
    logger.warning(
        "Skipped schedule target pointing at a locked saved Ask thread with no unlocked replacement. "
        "event=team_transfer_locked_ask_session_skipped schedule_id=%s session_key=%s",
        schedule_id,
        session.session_key,
    )
    return None


def _resolve_session_for_delivery_ref(
    repository: Any,
    delivery_refs: Any,
    *,
    owner: Optional[str],
    delivery_ref: str,
) -> Any:
    """Find the source gateway session whose HMAC matches ``delivery_ref`` (C31)."""

    candidates: list[Any] = []
    if owner:
        count = repository.count_sessions(owner_canonical_user_id=owner)
        if count:
            candidates = repository.list_sessions(limit=count, owner_canonical_user_id=owner)
    else:
        candidates = repository.list_unowned_sessions(limit=10_000)
    for session in candidates:
        if hmac.compare_digest(delivery_refs.ref(session.session_key), delivery_ref):
            return session
    return None


@dataclass
class _Export:
    """Collects the section's records while reading the old instance."""

    source: ExportSource
    records: list[dict[str, Any]] = field(default_factory=list)
    session_keys: set[str] = field(default_factory=set)
    # Schedules with an opaque delivery_ref (agent-made schedules that may not yet have a
    # gateway_scheduled_targets row): schedule_id -> (owner, delivery_ref, conversation_id).
    schedule_delivery_refs: dict[str, tuple[Optional[str], str, Optional[str]]] = field(
        default_factory=dict
    )

    def schedules(self) -> list[str]:
        from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
        from ua_kernel.transfer.errors import TransferError

        store = _schedule_store(self.source.config)
        ids = []
        for row in store.all_rows():
            schedule_id = str(row["schedule_id"])
            schedule = store.get_scheduled_message(schedule_id)
            if schedule is None:
                raise TransferError(
                    f"The schedule {schedule_id} cannot be read, so the export stops."
                )
            owner = owner_canonical_user_id_for_schedule(schedule)
            gateway_context = getattr(schedule.payload_meta, "gateway_context", None)
            raw_delivery_ref = str(
                row.get("delivery_ref")
                or getattr(gateway_context, "delivery_ref", None)
                or ""
            ).strip()
            if raw_delivery_ref:
                self.schedule_delivery_refs[schedule_id] = (
                    owner,
                    raw_delivery_ref,
                    getattr(schedule.payload_meta, "conversation_id", None),
                )
            from team_transfer.schedule_markdown import render_schedule

            entry = CarriedScheduleV2(
                # Zero is exhausted, even if its last run was still active.
                # Work does not move; never restore an extra fire on import.
                remaining_count=row.get("remaining_count"),
                owner_vouched=bool(row.get("owner_vouched")),
                markdown=render_schedule(
                    _without_runtime_data(schedule).model_dump(mode="json")
                ),
            )
            self.records.append(
                _record(ScheduleRecordKind.SCHEDULE, schedule_id, schedule=entry)
            )
            ids.append(schedule_id)
        return ids

    def targets(self, schedule_ids: list[str]) -> None:
        repository = _gateway_repository(self.source.config)
        delivery_refs: Any = None
        delivery_refs_loaded = False
        for schedule_id in schedule_ids:
            target = repository.get_scheduled_target(schedule_id)
            if target is not None:
                target_session = repository.get_session(target.session_key)
                if target_session is not None and getattr(
                    target_session, "saved_knowledge_page", None
                ) is not None:
                    replacement = _unlocked_schedule_session(
                        repository, target_session, schedule_id=schedule_id
                    )
                    if replacement is None:
                        continue
                    target_session_key = replacement.session_key
                else:
                    target_session_key = target.session_key
                carried = ScheduledTargetV1(
                    schedule_id=schedule_id,
                    session_key=target_session_key,
                    conversation_id=target.conversation_id,
                    owner_person_id=target.owner_canonical_user_id,
                )
                self.records.append(
                    _record(
                        ScheduleRecordKind.SCHEDULED_TARGET, schedule_id, target=carried
                    )
                )
                self._uses_session(target_session_key)
                continue
            ref_info = self.schedule_delivery_refs.get(schedule_id)
            if ref_info is None:
                continue
            owner, delivery_ref, conversation_id = ref_info
            if not delivery_refs_loaded:
                delivery_refs_loaded = True
                try:
                    from custom_transport.protocol1.delivery_refs import DeliveryRefs

                    delivery_refs = DeliveryRefs.load(self.source.layout, self.source.team_id)
                except (FileNotFoundError, OSError, ValueError) as exc:
                    logger.warning(
                        "Cannot resolve schedule delivery_ref during export because the source delivery-ref "
                        "key is unavailable. event=team_transfer_delivery_ref_key_missing error=%s",
                        exc,
                    )
            if delivery_refs is None:
                continue
            session = _resolve_session_for_delivery_ref(
                repository, delivery_refs, owner=owner, delivery_ref=delivery_ref
            )
            if session is None:
                logger.warning(
                    "Schedule delivery_ref did not match any source session; no scheduled target carried. "
                    "event=team_transfer_schedule_delivery_ref_unresolved schedule_id=%s owner=%s",
                    schedule_id,
                    owner or "-",
                )
                continue
            session = _unlocked_schedule_session(
                repository, session, schedule_id=schedule_id
            )
            if session is None:
                continue
            carried = ScheduledTargetV1(
                schedule_id=schedule_id,
                session_key=session.session_key,
                conversation_id=conversation_id,
                owner_person_id=owner or session.owner_canonical_user_id,
            )
            self.records.append(
                _record(
                    ScheduleRecordKind.SCHEDULED_TARGET, schedule_id, target=carried
                )
            )
            self._uses_session(session.session_key)

    def sessions(self) -> None:
        repository = _gateway_repository(self.source.config)
        current = _current_sessions(
            repository, _team_people(repository, self.source.team_id)
        )
        sessions = []
        for session_key in sorted(self.session_keys | set(current)):
            session = repository.get_session(session_key)
            if session is None:
                logger.warning(
                    "A schedule names a chat session that does not exist; it is not carried. "
                    "event=team_transfer_session_missing session_key=%s",
                    session_key,
                )
                continue
            if getattr(session, "saved_knowledge_page", None) is not None:
                logger.warning(
                    "Skipping locked saved Ask thread during team transfer export. "
                    "event=team_transfer_locked_ask_session_skipped session_key=%s",
                    session_key,
                )
                continue
            route = _session_route(session, channel_current=session_key in current)
            sessions.append(
                _record(ScheduleRecordKind.SESSION, session_key, session=route)
            )
        # Sessions first: schedules and delivery targets use them.
        self.records[:0] = sessions

    def heartbeat(self) -> None:
        from custom_agents.heartbeat_store import HeartbeatStore

        source_id = self.source.config.heartbeat.source_id
        store = HeartbeatStore(
            storage_settings=self.source.config.manager_storage_settings
        )
        found = store.get_source(source_id) if source_id else None
        if found is None:
            return
        source = HeartbeatSourceV1(
            source_id=found.source_id, title=found.title, enabled=found.enabled
        )
        self.records.append(
            _record(
                ScheduleRecordKind.HEARTBEAT_SOURCE,
                found.source_id,
                heartbeat_source=source,
            )
        )
        for item in store.list_items(found.source_id, enabled_only=False):
            carried = HeartbeatItemV1(
                heartbeat_item_id=item.heartbeat_item_id,
                source_id=item.source_id,
                title=item.title,
                instruction=item.instruction,
                conversation_id=item.conversation_id,
                target_agent_type=item.target_agent_type,
                objective_id=item.objective_id,
                enabled=item.enabled,
                source_key=item.source_key,
            )
            self.records.append(
                _record(
                    ScheduleRecordKind.HEARTBEAT_ITEM,
                    item.heartbeat_item_id,
                    heartbeat_item=carried,
                )
            )

    def workers(self) -> None:
        from storage.schedule_worker_repository import ScheduleWorkerRepository
        from storage.worker_pool_repository import WorkerPoolRepository

        storage = self.source.config.manager_storage_settings
        for binding in ScheduleWorkerRepository(storage).list_bindings(
            self.source.team_id
        ):
            document = binding.model_dump(mode="json")
            self.records.append(
                _record(
                    ScheduleRecordKind.WORKER_BINDING,
                    binding.schedule_id,
                    document=document,
                )
            )
        for limit in WorkerPoolRepository(storage).list_limits(self.source.team_id):
            self.records.append(
                _record(
                    ScheduleRecordKind.POOL_LIMIT,
                    limit.scope,
                    document=limit.model_dump(mode="json"),
                )
            )

    def execution(self) -> None:
        from storage.read_only import repositories_are_read_only

        if repositories_are_read_only():
            # Execution records are refused on import; they cannot be a
            # dependency of any accepted record in a later batch.
            return
        from storage.execution_control_repository import (
            create_execution_control_repository,
        )

        repository = create_execution_control_repository(
            self.source.config.manager_storage_settings
        )
        for kind, records, id_field in (
            (
                ScheduleRecordKind.EXECUTION_JOB,
                repository.list_jobs(team_id=self.source.team_id),
                "job_id",
            ),
            (
                ScheduleRecordKind.MANAGED_SERVICE,
                repository.list_managed_services(team_id=self.source.team_id),
                "service_id",
            ),
        ):
            for record in records:
                record_id = getattr(record, id_field)
                listed = ExecutionRecordV1(
                    record_id=record_id,
                    name=record.name,
                    owner_kind=record.owner.scope_kind.value,
                    owner_id=record.owner.owner_id,
                )
                self.records.append(_record(kind, record_id, execution=listed))

    def kind_defaults(self) -> None:
        from custom_agents.schedule_store import ScheduleStore

        store = ScheduleStore(
            storage_settings=self.source.config.manager_storage_settings,
            default_cron_timezone=self.source.config.user.timezone,
        )
        for entry in store.list_kind_defaults(self.source.team_id):
            record = ScheduleKindDefaultV1(
                schedule_kind=entry.schedule_kind,
                target_agent_type=entry.target_agent_type,
                set_by=entry.set_by,
                set_at_utc=entry.set_at_utc,
            )
            self.records.append(
                _record(
                    ScheduleRecordKind.KIND_DEFAULT,
                    entry.schedule_kind,
                    kind_default=record,
                )
            )

    def _uses_session(self, session_key: Optional[str]) -> None:
        if session_key:
            self.session_keys.add(session_key)


def _team_people(repository: Any, team_id: str) -> list[str]:
    from access_control.people import MEMBERSHIP_STATUS_REMOVED

    return sorted(
        member.canonical_user_id
        for member in repository.list_team_people(team_id)
        if member.membership_status != MEMBERSHIP_STATUS_REMOVED
    )


def _current_sessions(repository: Any, people: Iterable[str]) -> set[str]:
    """Each person's sessions that are their chat's current one."""

    current: set[str] = set()
    for person in people:
        count = repository.count_sessions(
            status=_ACTIVE_SESSION, owner_canonical_user_id=person
        )
        if not count:
            continue
        sessions = repository.list_sessions(
            limit=count, status=_ACTIVE_SESSION, owner_canonical_user_id=person
        )
        current.update(
            session.session_key
            for session in sessions
            if getattr(session, "saved_knowledge_page", None) is None
            and _chat_current(repository, session)
        )
    return current


def _chat_current(repository: Any, session: Any) -> bool:
    if not (session.channel_name and session.user_id and session.chat_id):
        return False
    found = repository.get_active_session_for_channel(
        channel_name=session.channel_name,
        user_id=session.user_id,
        chat_id=session.chat_id,
        thread_id=session.thread_id,
    )
    return found is not None and found.session_key == session.session_key


def _session_route(session: Any, *, channel_current: bool) -> SessionRouteV1:
    return SessionRouteV1(
        session_key=session.session_key,
        session_alias=session.session_alias,
        manager_agent_id=session.manager_agent_id,
        channel_name=session.channel_name,
        user_id=session.user_id,
        chat_id=session.chat_id,
        thread_id=session.thread_id,
        owner_person_id=session.owner_canonical_user_id,
        status=session.status,
        channel_current=channel_current,
    )


# -- planning ---------------------------------------------------------------------------

_PLAN_ORDER = tuple(ScheduleRecordKind)


@dataclass
class _Known:
    """What the new instance will have, from this version and the sections planned before this one."""

    team_id: str
    people: set[str]
    objectives: set[str]
    agent_types: set[str]
    heartbeat_source_id: Optional[str]
    now: datetime
    default_cron_timezone: str
    accepted: set[str] = field(default_factory=set)
    schedules: dict[str, "ScheduledMessage"] = field(default_factory=dict)
    # A later batch: the session each chat of the target already continues in (``SessionRouteV1.chat``).
    current_chats: dict[tuple[str, str, str, str], str] = field(default_factory=dict)

    @classmethod
    def build(cls, context: ImportContext) -> "_Known":
        from team_transfer.access import known_agent_types
        from team_transfer.settings import planned_config

        config = planned_config(context)
        objectives = {
            key.split("/", 1)[1]
            for key in context.accepted("objectives")
            if key.startswith("objective/")
        }
        known = cls(
            team_id=context.team_id,
            people=context.accepted("people"),
            objectives=objectives,
            agent_types=known_agent_types(context),
            heartbeat_source_id=config.heartbeat.source_id,
            now=datetime.now(timezone.utc),
            default_cron_timezone=config.user.timezone,
        )
        from custom_messages.contracts.schedule_v1 import ScheduledMessage

        known.accepted.update(context.baseline_keys.get("schedules", ()))
        for raw in context.baseline.get("schedules", ()):
            record = ScheduleTransferRecordV2.model_validate(raw)
            if record.kind is ScheduleRecordKind.SCHEDULE:
                schedule = ScheduledMessage.model_validate(record.schedule.document)
                known.schedules[schedule.schedule_id] = schedule
            elif record.kind is ScheduleRecordKind.SESSION:
                session: SessionRouteV1 = record.payload
                if session.channel_current and session.chat:
                    known.current_chats[session.chat] = session.session_key
        return known

    def person_problem(self, person_id: Optional[str]) -> str:
        if person_id and person_id not in self.people:
            return f"it belongs to {person_id}, who is not imported"
        return ""


_Outcome = tuple[RecordOutcome, str]
_IMPORT: _Outcome = (RecordOutcome.IMPORT, "")


def _refused(reason: str) -> _Outcome:
    return RecordOutcome.REFUSED, reason


def _attention(reasons: list[str]) -> _Outcome:
    return (RecordOutcome.ATTENTION, "; ".join(reasons)) if reasons else _IMPORT


def _plan_session(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    session: SessionRouteV1 = record.payload
    problem = known.person_problem(session.owner_person_id)
    if problem:
        return _refused(problem)
    current = known.current_chats.get(session.chat) if session.channel_current and session.chat else None
    if current and current != session.session_key:
        return _attention(
            [f"it was its chat's current session, but the chat already continues in {current} here, which stays current"]
        )
    return _IMPORT


def _schedule_problem(schedule: "ScheduledMessage", known: _Known) -> str:
    """Why the schedule does not travel ("" when it does)."""

    from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
    from custom_messages.enums import SystemScheduleKind

    kind = schedule.effective_system_schedule_kind
    owner = owner_canonical_user_id_for_schedule(schedule)
    if kind is not None and kind.value in _kind_reasons():
        return _kind_reasons()[kind.value]
    if _expired(schedule, known.now):
        return "it expired before the import"
    if kind is None and not owner:
        return "it is a person's schedule that names no person"
    if (
        kind is SystemScheduleKind.OBJECTIVE_WORK_SESSION
        and schedule.objective_id not in known.objectives
    ):
        return f"its objective {schedule.objective_id} is not imported"
    if kind is not None and kind.value in _team_kinds():
        return ""
    return known.person_problem(owner)


def _schedule_attention(
    schedule: "ScheduledMessage", entry: CarriedScheduleV2, known: _Known
) -> list[str]:
    from access_control.schedule_ownership import owner_canonical_user_id_for_schedule

    reasons = []
    owner = owner_canonical_user_id_for_schedule(schedule)
    if schedule.enabled and run_time_passed(schedule, known.now):
        reasons.append("its one run was due during the move; it is turned off")
    if schedule.effective_system_schedule_kind is not None:
        if owner and owner not in known.people:
            reasons.append(
                f"its person {owner} is not imported; the gateway names a current person at its next start"
            )
    elif not entry.owner_vouched:
        reasons.append(
            "nobody vouched for its owner in the old instance either, so it runs without the owner's roles"
        )
    agent_type = schedule.claim_named_agent_type
    if agent_type and agent_type not in known.agent_types:
        reasons.append(
            f"no agent type {agent_type} exists in the new instance, so nothing picks it up"
        )
    return reasons


def _plan_schedule(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    entry: CarriedScheduleV2 = record.payload
    schedule = ScheduledMessage.model_validate(entry.document)
    if schedule.schedule_id != record.record_id:
        return _refused("its schedule ID does not match the transfer record")
    if is_one_time(schedule) and not schedule.next_fire_at:
        return _refused("it is a one-time schedule with no run time")
    timing_problem = _next_run_problem(schedule, known)
    if timing_problem:
        return _refused(timing_problem)
    problem = _schedule_problem(schedule, known)
    if problem:
        return _refused(problem)
    known.schedules[schedule.schedule_id] = schedule
    return _attention(_schedule_attention(schedule, entry, known))


def _next_run_problem(schedule: "ScheduledMessage", known: _Known) -> str:
    """Check the same recurrence the writer will compute after dropping old runs."""
    if is_one_time(schedule):
        return ""
    from zoneinfo import ZoneInfoNotFoundError
    from custom_agents.schedule_store import compute_next_fire_at, fill_cron_timezone

    candidate = schedule.model_copy(deep=True)
    try:
        fill_cron_timezone(candidate, known.default_cron_timezone)
        compute_next_fire_at(
            interval_ms=candidate.interval_ms,
            cron_expression=candidate.cron_expression,
            cron_timezone=candidate.cron_timezone,
            from_time=known.now,
        )
    except (ValueError, OverflowError, ZoneInfoNotFoundError):
        return "its timing cannot produce a next run; correct the recurrence and time zone"
    return ""


def _plan_target(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    target: ScheduledTargetV1 = record.payload
    if (
        record_key(ScheduleRecordKind.SCHEDULE, target.schedule_id)
        not in known.accepted
    ):
        return _refused(f"its schedule {target.schedule_id} is not imported")
    if record_key(ScheduleRecordKind.SESSION, target.session_key) not in known.accepted:
        return _refused(f"its chat session {target.session_key} is not imported")
    problem = known.person_problem(target.owner_person_id)
    return _refused(problem) if problem else _IMPORT


def _plan_heartbeat_source(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    source: HeartbeatSourceV1 = record.payload
    if source.source_id != known.heartbeat_source_id:
        return _refused(
            f"the new instance's heartbeat list is {known.heartbeat_source_id}"
        )
    return _IMPORT


def _plan_heartbeat_item(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    item: HeartbeatItemV1 = record.payload
    if (
        record_key(ScheduleRecordKind.HEARTBEAT_SOURCE, item.source_id)
        not in known.accepted
    ):
        return _refused(f"its heartbeat list {item.source_id} is not imported")
    if item.objective_id and item.objective_id not in known.objectives:
        return _refused(f"its objective {item.objective_id} is not imported")
    if item.target_agent_type and item.target_agent_type not in known.agent_types:
        return _refused(
            f"the agent type {item.target_agent_type} does not exist in the new instance"
        )
    return _IMPORT


def _plan_binding(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    from access_control.schedule_execution_identity import execution_digest
    from storage.schedule_permits import is_system_managed_schedule
    from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
    from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerBindingV1

    binding = ScheduleWorkerBindingV1.model_validate(record.document)
    schedule = known.schedules.get(binding.schedule_id)
    if schedule is None:
        return _refused(f"its schedule {binding.schedule_id} is not imported")
    if is_system_managed_schedule(schedule):
        return _refused(
            "the schedule is one the runtime manages; TeamLead sets up its worker again"
        )
    if (binding.owner_canonical_user_id, binding.team_id) != (
        owner_canonical_user_id_for_schedule(schedule),
        schedule.claim_team_id,
    ):
        return _refused("it names a different owner or team than its schedule")
    if binding.target_agent_type not in known.agent_types:
        return _refused(
            f"the agent type {binding.target_agent_type} does not exist in the new instance"
        )
    if binding.target_agent_type != schedule.claim_named_agent_type:
        return _refused(
            "its worker type differs from the edited schedule's worker type; set up its worker again in the destination"
        )
    reasons = []
    if binding.blocked_reason:
        reasons.append(
            f"it was waiting for review ({binding.blocked_reason}); the new instance checks it again"
        )
    if (
        execution_digest(schedule, binding.definition_digest)
        != binding.execution_digest
    ):
        reasons.append(
            "its schedule changed since the worker was set up, so the schedule waits for review"
        )
    return _attention(reasons)


def _plan_pool_limit(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    from storage.worker_pool_repository import WorkerPoolLimitV1

    limit = WorkerPoolLimitV1.model_validate(record.document)
    if limit.scope != _TEAM_SCOPE and limit.scope not in known.agent_types:
        return _refused(
            f"the agent type {limit.scope} does not exist in the new instance"
        )
    if limit.lasting_max_workers is None and not limit.temporary_active(known.now):
        return _refused("it held only a temporary size, which has ended")
    return _IMPORT


def _plan_kind_default(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    entry: ScheduleKindDefaultV1 = record.payload
    if entry.target_agent_type not in known.agent_types:
        return _refused(
            f"the agent type {entry.target_agent_type} does not exist in the new instance"
        )
    return _IMPORT


def _plan_execution(record: ScheduleTransferRecordV2, known: _Known) -> _Outcome:
    return _refused(_NOT_CARRIED_YET)


_PLANNERS: dict[
    ScheduleRecordKind, Callable[[ScheduleTransferRecordV2, _Known], _Outcome]
] = {
    ScheduleRecordKind.SESSION: _plan_session,
    ScheduleRecordKind.SCHEDULE: _plan_schedule,
    ScheduleRecordKind.SCHEDULED_TARGET: _plan_target,
    ScheduleRecordKind.HEARTBEAT_SOURCE: _plan_heartbeat_source,
    ScheduleRecordKind.HEARTBEAT_ITEM: _plan_heartbeat_item,
    ScheduleRecordKind.WORKER_BINDING: _plan_binding,
    ScheduleRecordKind.POOL_LIMIT: _plan_pool_limit,
    ScheduleRecordKind.KIND_DEFAULT: _plan_kind_default,
    ScheduleRecordKind.EXECUTION_JOB: _plan_execution,
    ScheduleRecordKind.MANAGED_SERVICE: _plan_execution,
}


def _in_plan_order(records: SectionRecords) -> list[ScheduleTransferRecordV2]:
    parsed = [ScheduleTransferRecordV2.model_validate(raw) for raw in records]
    return sorted(parsed, key=lambda record: _PLAN_ORDER.index(record.kind))


def _missing_schedule_setup(schedule, known, source):
    from storage.schedule_permits import is_system_managed_schedule

    required = [ScheduleRecordKind.SCHEDULED_TARGET]
    if not is_system_managed_schedule(schedule):
        required.append(ScheduleRecordKind.WORKER_BINDING)
    return [
        record_key(kind, schedule.schedule_id)
        for kind in required
        if record_key(kind, schedule.schedule_id) in source
        and record_key(kind, schedule.schedule_id) not in known.accepted
    ]


def _require_related_records(records, planned, known, context):
    """A selected schedule must retain its saved worker and delivery setup."""
    source = context.scratch.get("schedules.source_keys", set())
    blocked = {}
    for decision in planned:
        if (
            not decision.key.startswith("schedule/")
            or decision.outcome is RecordOutcome.REFUSED
        ):
            continue
        schedule_id = decision.key.split("/", 1)[1]
        missing = _missing_schedule_setup(known.schedules[schedule_id], known, source)
        if missing:
            blocked[schedule_id] = (
                "its saved setup is not selected, present, or accepted: "
                + ", ".join(missing)
            )
    if not blocked:
        return planned
    parsed = {record.key: record for record in _in_plan_order(records)}
    checked = []
    for decision in planned:
        record = parsed[decision.key]
        if (
            decision.outcome is not RecordOutcome.REFUSED
            and record.kind
            in {
                ScheduleRecordKind.SCHEDULE,
                ScheduleRecordKind.SCHEDULED_TARGET,
                ScheduleRecordKind.WORKER_BINDING,
            }
            and record.record_id in blocked
        ):
            reason = (
                blocked[record.record_id]
                if record.kind is ScheduleRecordKind.SCHEDULE
                else f"its schedule {record.record_id} is refused"
            )
            checked.append(
                PlannedRecord("schedules", decision.key, RecordOutcome.REFUSED, reason)
            )
        else:
            checked.append(decision)
    return checked


class SchedulesSection:
    name: ClassVar[str] = "schedules"
    # 3: two new system schedule kinds (knowledge curation) in ScheduledMessage.
    # 4: the payload Task and TaskSteering can carry the chat message a person
    #    replied to (Task.replied_message).
    # 5: ScheduledMessage carries its store-owned timing_revision.
    # 6: the payload's GatewayContext can mark a request from a parallel thread
    #    (GatewayContext.parallel_thread). A schedule created in a parallel
    #    thread keeps the mark, so its runs get parallel lanes of their own
    #    (runtime_hosting.execution_lanes).
    # 7: protocol 1 authority tokens replace SignedTaskContextV1 / SignedSchedulePermitV1,
    #    and GatewayContext gains opaque delivery_ref. Export strips runtime credentials and
    #    source delivery_ref, resolves delivery_ref into scheduled_target + session, carries
    #    owner_vouched directly without signing keys, and import stores owner_vouched directly.
    # 8: GatewayContext drops chat fields (session_key, channel_name, user_id, chat_id,
    #    thread_id); schedules carry only opaque delivery_ref while chat routes live in
    #    gateway_scheduled_targets + sessions.
    # 9: ManagerEscalationContext adds optional protocol 1 task.question reply metadata
    #    (reply_question_id, reply_worker_agent_id, reply_worker_task_id); older exports
    #    omit them and default to None.
    # 10: MessageMeta adds optional pass-by-reference root_request metadata and lead
    #     decisions_ahead; ScheduledMessage adds action_type ('task' | 'fixed_message'),
    #     fixed_message_text, fixed_message_attachments, and fixed_message_edge_id.
    # 11: Phase S adds optional schedule kind defaults (ScheduleRecordKind.KIND_DEFAULT,
    #     ScheduleKindDefaultV1) carrying team-wide schedule_kind -> target_agent_type defaults.
    # 12: Protocol 1.4 adds optional Task.knowledge_view (custom_messages.contracts.knowledge_view_v1)
    #     on ScheduledMessage's payload Task; v11 exports omit it and default to None.
    schema_version: ClassVar[int] = 12
    encrypted: ClassVar[bool] = False
    after_start: ClassVar[bool] = False
    record_model: ClassVar[type[BaseModel]] = ScheduleTransferRecordV2

    def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
        exported = _Export(source)
        exported.targets(exported.schedules())
        exported.sessions()
        exported.heartbeat()
        exported.workers()
        exported.kind_defaults()
        exported.execution()
        return SectionExport(records=exported.records)

    def plan(
        self, records: SectionRecords, context: ImportContext
    ) -> list[PlannedRecord]:
        known = _Known.build(context)
        planned = []
        for record in _in_plan_order(records):
            try:
                outcome, reason = _PLANNERS[record.kind](record, known)
            except ValueError as exc:  # this version's model refuses the document
                outcome, reason = _refused(f"this version refuses it: {exc}")
            if outcome is not RecordOutcome.REFUSED:
                known.accepted.add(record.key)
            planned.append(PlannedRecord(self.name, record.key, outcome, reason))
        return _require_related_records(records, planned, known, context)

    def apply(
        self, records: SectionRecords, plan: list[PlannedRecord], context: ImportContext
    ) -> None:
        accepted = {
            record.key for record in plan if record.outcome is not RecordOutcome.REFUSED
        }
        writer = ScheduleWriter.open(context)
        for record in _in_plan_order(records):
            if record.key in accepted:
                writer.write(record)
        logger.info(
            "Team schedules imported. event=team_transfer_schedules_imported records=%s refused=%s",
            len(accepted),
            len(plan) - len(accepted),
        )


__all__ = ["SchedulesSection"]


def _strip_legacy_schedule_credentials(
    record: dict[str, Any],
    *,
    existing_target_ids: set[str],
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Drop pre-v8 signed contexts, delivery_ref, and chat fields from a schedule's Markdown YAML.

    Vouching is already carried in ``schedule.owner_vouched``; the old 0.9
    ``SignedTaskContextV1`` shape does not validate against protocol 1 ``AuthorityToken``.
    When a pre-v8 schedule carried ``payload_meta.gateway_context.session_key`` without a
    matching ``scheduled_target`` record, synthesize that ``scheduled_target`` record before
    removing the legacy chat fields so the schedule's chat route is preserved on import (C50).
    """

    import yaml
    from team_transfer.schedule_markdown import _BLOCK

    if record.get("kind") != ScheduleRecordKind.SCHEDULE.value:
        return record, None
    entry = record.get("schedule")
    if not isinstance(entry, dict) or not isinstance(entry.get("markdown"), str):
        return record, None
    markdown = entry["markdown"]
    matches = list(_BLOCK.finditer(markdown))
    if len(matches) != 1:
        return record, None
    match = matches[0]
    try:
        doc = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return record, None
    if not isinstance(doc, dict):
        return record, None
    meta = doc.get("payload_meta")
    gw = meta.get("gateway_context") if isinstance(meta, dict) else None

    synthesized_target: Optional[dict[str, Any]] = None
    changed = False
    if isinstance(gw, dict):
        legacy_session_key = str(gw.get("session_key") or "").strip()
        schedule_id = str(doc.get("schedule_id") or record.get("record_id") or "").strip()
        if legacy_session_key and schedule_id and schedule_id not in existing_target_ids:
            raw_conv = meta.get("conversation_id") if isinstance(meta, dict) else None
            conversation_id = str(raw_conv).strip() if isinstance(raw_conv, str) and raw_conv.strip() else None
            raw_owner = gw.get("canonical_user_id") or doc.get("owner_canonical_user_id")
            owner_person_id = str(raw_owner).strip() if isinstance(raw_owner, str) and raw_owner.strip() else None
            synthesized_target = _record(
                ScheduleRecordKind.SCHEDULED_TARGET,
                schedule_id,
                target=ScheduledTargetV1(
                    schedule_id=schedule_id,
                    session_key=legacy_session_key,
                    conversation_id=conversation_id,
                    owner_person_id=owner_person_id,
                ),
            )
            existing_target_ids.add(schedule_id)

        for key in ("task_context", "schedule_run", "delivery_ref"):
            if gw.get(key) is not None:
                gw[key] = None
                changed = True
        for legacy_chat_key in ("session_key", "channel_name", "user_id", "chat_id", "thread_id"):
            if legacy_chat_key in gw:
                gw.pop(legacy_chat_key, None)
                changed = True

    # Strip pre-6a non-blob attachment storage_refs (e.g. storage_type="local" or "nats_object_store")
    # so v3-v7 schedule archives validate cleanly against step 6a's blob-only AttachmentStorageRef (F20).
    payload = doc.get("payload")
    raw_attachments = payload.get("attachments") if isinstance(payload, dict) else None
    if isinstance(raw_attachments, list):
        for attachment in raw_attachments:
            if not isinstance(attachment, dict):
                continue
            raw_refs = attachment.get("storage_refs")
            if not isinstance(raw_refs, list):
                continue
            filtered_refs = [
                ref
                for ref in raw_refs
                if isinstance(ref, dict) and str(ref.get("storage_type") or "") == "blob"
            ]
            if len(filtered_refs) != len(raw_refs):
                attachment["storage_refs"] = filtered_refs
                changed = True

    if not changed:
        return record, synthesized_target
    dumped = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    updated_markdown = (
        markdown[: match.start()] + "```yaml\n" + dumped + "```" + markdown[match.end() :]
    )
    return {**record, "schedule": {**entry, "markdown": updated_markdown}}, synthesized_target


def _upgrade_schedules_to_v8(records: SectionRecords) -> SectionRecords:
    existing_target_ids: set[str] = set()
    for record in records:
        if record.get("kind") != ScheduleRecordKind.SCHEDULED_TARGET.value:
            continue
        target = record.get("target")
        target_schedule_id = (
            target.get("schedule_id") if isinstance(target, dict) else None
        ) or record.get("record_id")
        if isinstance(target_schedule_id, str) and target_schedule_id.strip():
            existing_target_ids.add(target_schedule_id.strip())
    upgraded: list[dict[str, Any]] = []
    synthesized_targets: list[dict[str, Any]] = []
    for record in records:
        updated, synthesized = _strip_legacy_schedule_credentials(
            record, existing_target_ids=existing_target_ids
        )
        upgraded.append(updated)
        if synthesized is not None:
            synthesized_targets.append(synthesized)
    return upgraded + synthesized_targets


# V4 added optional Task.replied_message, V5 added timing_revision (initial value 0),
# V6 added optional GatewayContext.parallel_thread (false when missing), V7 replaced
# legacy SignedTaskContextV1/SignedSchedulePermitV1 with protocol 1 AuthorityToken while
# carrying vouching in owner_vouched and stripping carried task_context/schedule_run/delivery_ref,
# and V8 removed chat fields (session_key, channel_name, user_id, chat_id, thread_id) from
# GatewayContext, V9 added optional ManagerEscalationContext protocol 1 task.question reply
# metadata, and V10 added optional MessageMeta root_request/decisions_ahead fields plus
# ScheduledMessage fixed_message fields (action_type defaults to 'task' when omitted),
# and V11 added optional ScheduleRecordKind.KIND_DEFAULT records for Phase S schedule kind defaults,
# and V12 added optional Task.knowledge_view (omitted in earlier exports and defaulting to None).
for _previous_schedules_version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
    SECTION_UPGRADES[
        (SchedulesSection.name, _previous_schedules_version, SchedulesSection.schema_version)
    ] = _upgrade_schedules_to_v8

# Under a new team id (team_transfer.schedule_team_ids).
TEAM_ID_RENAMES[SchedulesSection.name] = renamed_schedules
