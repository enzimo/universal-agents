"""Backend-neutral repository boundary for live runtime snapshot persistence."""

from __future__ import annotations

from storage.sql_dialect import SqlDialect, table_exists

import logging
import json
import sqlite3
from typing import Any
from custom_messages.contracts.runtime_snapshot_v3 import (
    TERMINALIZED_TASK_STATES,
    TaskSnapshotRecord,
    TaskTerminalizationRecord,
    decode_runtime_snapshot,
)
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.enums import ProgressState, is_subtask_terminal_state
from custom_messages.wire.authority_bindings import is_schedule_permit_binding
from storage.schedule_worker_repository import ScheduleWorkerRepository
from storage.schedule_occurrences import ensure_occurrence_schema
from storage.scheduled_run_problems import ScheduledRunProblems
from storage.change_ledger_schema import ensure_ledger_tables
from storage.change_ledger import record_task_request_state, require_same_request_identity
from storage.protocol1_replay_ledger import (
    ReplayAdmission,
    ReplayStatus,
    admit_once,
    ensure_replay_ledger_table,
)
from storage import task_custody_repository as custody
from storage.task_custody_repository import TaskCustodyFinished, TaskCustodyRow
from storage.team_custody_fsm import STATE_CLAIMED, STATE_HANDED_BACK, TERMINAL_CUSTODY_STATES
from storage.runtime_snapshot_layout import (
    assemble_snapshot, canonical_json, parse_storage_header,
    payload_digest, split_snapshot,
)
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Collection, List, Optional, Protocol, Sequence

from .config import StorageSettings
from .postgres_connection import (
    PostgresConnection,
    ensure_storage_parent_dir,
    redact_postgres_dsn,
)
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .deferred_messages_sql import (
    check_deferred_message,
    delete_deferred_messages_row_in_tx,
    ensure_deferred_messages_schema,
    insert_deferred_messages_row_in_tx,
    locked_deferred_messages_in_tx,
    replace_deferred_messages_recovery_in_tx,
    update_deferred_messages_row_in_tx,
)
from .runtime_custody import (
    CustodyStore, DeferredMessageClaim, RuntimeCustodyLost, RuntimeRecoveryConflict,
    deferred_message_id,
)
from .schema_setup import begin_schema_setup
from .sqlite_connection import connect_sqlite
from .table_columns import ensure_column
from .thread_record_sql import (
    TaskThreadDelegationRow as TaskThreadDelegationRow,
    TaskThreadQuestionRow as TaskThreadQuestionRow,
    TaskThreadRecordRow as TaskThreadRecordRow,
    ThreadAuthorityUpdate as ThreadAuthorityUpdate,
    ThreadDelegationHolderUpdate as ThreadDelegationHolderUpdate,
    ThreadRecordChanges as ThreadRecordChanges,
    ThreadRoutingContext as ThreadRoutingContext,
    apply_thread_record_changes_on_conn,
    close_thread_delegation_on_conn,
    close_thread_question_on_conn,
    close_thread_record_on_conn,
    delete_thread_records_for_owners_on_conn,
    delete_thread_records_for_tasks_on_conn,
    ensure_thread_record_schema,
    get_thread_delegation_by_child_on_conn,
    get_thread_question_on_conn,
    get_thread_record_on_conn,
    get_thread_routing_context_on_conn,
    list_thread_delegations_on_conn,
    list_thread_questions_on_conn,
    list_thread_records_on_conn,
    set_thread_record_root_request_ref_on_conn,
    transfer_thread_records_on_conn,
)
from .work_ledger_sql import (
    PersonSubtaskLedgerRecord as PersonSubtaskLedgerRecord,
    WorkLedgerApplyResult as WorkLedgerApplyResult,
    WorkLedgerChanges as WorkLedgerChanges,
    WorkLedgerEventRow as WorkLedgerEventRow,
    WorkLedgerLabelRow as WorkLedgerLabelRow,
    WorkLedgerTaskRow as WorkLedgerTaskRow,
    WorkLedgerWaitRow as WorkLedgerWaitRow,
    allocate_work_ledger_progress_sequence_on_conn,
    apply_work_ledger_changes_on_conn,
    close_work_ledger_tasks_on_conn,
    delete_work_ledger_for_owners_on_conn,
    ensure_work_ledger_schema,
    get_ledger_event_by_id_on_conn,
    get_ledger_label_by_idempotency_on_conn,
    get_ledger_label_by_record_id_on_conn,
    get_ledger_label_on_conn,
    get_ledger_task_by_number_on_conn,
    get_ledger_task_on_conn,
    ScopedLedgerEventsPage,
    list_ledger_events_since_on_conn,
    query_scoped_ledger_events_on_conn,
    list_ledger_labels_on_conn,
    list_ledger_subtask_labels_for_person_on_conn,
    list_ledger_tasks_for_person_on_conn,
    list_ledger_tasks_on_conn,
    list_ledger_waits_on_conn,
    list_visible_ledger_task_ids_on_conn,
    transfer_work_ledger_on_conn,
)

_CLOSED_TEAM_CUSTODY_STATES = TERMINAL_CUSTODY_STATES | frozenset({STATE_HANDED_BACK})


@dataclass(frozen=True)
class TeamCustodyGuardState:
    """Subset of a ``team_services_task_custody`` row checked by recovery guards."""

    state: str
    holder_agent_id: Optional[str]
    prior_holder_agent_id: Optional[str]
    stop_requested: bool


def allows_unarchived_terminal_recovery(
    custody_state: TeamCustodyGuardState,
    *,
    allowed_holders: Collection[str],
    task_progress_state: Optional[ProgressState],
    record_terminal_state: Optional[ProgressState],
) -> bool:
    """Whether recovery may keep an unarchived terminal task whose team custody row closed or stopped.

    Shared by ``_transfer_task_custody``, ``_tasks_not_held_by_owner``, and
    ``_taken_by_other_agents`` (C01, C13, F1):
    - The snapshot must carry a terminal ``TaskProgressState``. When a
      ``TaskTerminalizationRecord`` is present, its ``terminal_state`` must match
      (legacy unarchived terminal tasks without a record are also allowed so neither
      restart nor ``--fail-runtime-task`` destroys them without archiving).
    - The effective custody holder (``holder_agent_id`` when set, else ``prior_holder_agent_id``)
      must belong to ``allowed_holders`` so another agent's subsequent claim or completion is never overridden.
    - Any terminal custody state (``TERMINAL_CUSTODY_STATES``) is allowed when this lineage
      was the effective holder (for example a ``FAILED`` task whose row was closed as ``cancelled``
      by dead-holder stop cleanup), so recovery keeps the task and finishes archiving without a reply.
    - An open ``STATE_CLAIMED`` row with ``stop_requested`` held by an allowed holder is also
      allowed because ``team_services`` still expects the holder's ``task.result`` to close the row.
    - ``STATE_HANDED_BACK``, ``STATE_QUEUED``, and rows held or closed by another agent stay refused.
    """
    if task_progress_state not in TERMINALIZED_TASK_STATES:
        return False
    if record_terminal_state is not None and record_terminal_state != task_progress_state:
        return False
    effective_holder = custody_state.holder_agent_id or custody_state.prior_holder_agent_id
    if not effective_holder or effective_holder not in allowed_holders:
        return False
    if custody_state.state in TERMINAL_CUSTODY_STATES:
        return True
    if custody_state.state == STATE_CLAIMED and custody_state.stop_requested:
        return True
    return False


def _parse_progress_state(raw_value: Any) -> Optional[ProgressState]:
    if isinstance(raw_value, ProgressState):
        return raw_value
    if not isinstance(raw_value, str) or not raw_value:
        return None
    try:
        return ProgressState(raw_value)
    except ValueError:
        return None


def _snapshot_terminal_states_from_records(
    records: dict[tuple[str, str], str],
    task_id: str,
) -> tuple[Optional[ProgressState], Optional[ProgressState]]:
    raw_task_json = records.get(("tasks", task_id))
    if not raw_task_json:
        return None, None
    try:
        task_payload = json.loads(raw_task_json)
    except (ValueError, TypeError):
        return None, None
    if not isinstance(task_payload, dict):
        return None, None
    task_state = _parse_progress_state(task_payload.get("state"))
    raw_rec_json = records.get(("terminalization_records", task_id))
    if not raw_rec_json:
        return task_state, None
    try:
        rec_payload = json.loads(raw_rec_json)
    except (ValueError, TypeError):
        return task_state, None
    if not isinstance(rec_payload, dict):
        return task_state, None
    return task_state, _parse_progress_state(rec_payload.get("terminal_state"))


@dataclass
class TaskRuntimeSnapshotRow:
    owner_agent_id: str
    owner_agent_name: Optional[str]
    team_id: Optional[str]
    owner_named_agent_type: Optional[str]
    runtime_state_json: str
    updated_at: Optional[str]


@dataclass
class DeferredMessageSnapshotRow:
    owner_agent_id: str
    owner_agent_name: Optional[str]
    team_id: Optional[str]
    owner_named_agent_type: Optional[str]
    messages_json: str
    updated_at: Optional[str]


@dataclass(frozen=True)
class RuntimeTaskCancellationRow:
    """Durable task-level member of a cancelled execution graph."""

    team_id: str
    task_id: str
    root_task_id: str
    canonical_user_id: Optional[str]
    command_id: str
    reason: str
    cancelled_at: str


STABLE_IDENTITY_ACTIVE = "active"
STABLE_IDENTITY_RETIRED = "retired"


@dataclass(frozen=True)
class StableAgentIdentityRow:
    """Persisted stable ``agent_id`` bound to one configured agent slot (11A.6)."""

    team_id: str
    agent_id: str
    identity_slot: str
    host_runtime: str
    named_agent_type: str
    role: str
    status: str
    created_at: str
    updated_at: str
    retired_at: Optional[str] = None


@dataclass(frozen=True)
class HeldTaskRecords:
    """One holder's saved records of one task, read without assembling its whole snapshot.

    Each value is the record's saved JSON (``runtime_snapshot_layout`` sections): ``task``
    is the ``TaskSnapshotRecord``, ``task_queries`` its ``TaskQuery`` list,
    ``human_interaction_blocker`` its one wait record, ``recoverable_pauses`` its pause
    records. They show the holder's last save, so a change the holder has not saved yet
    is not among them (``team_services.task_activity``).
    """

    task: Optional[dict[str, Any]] = None
    task_queries: tuple[dict[str, Any], ...] = ()
    human_interaction_blocker: Optional[dict[str, Any]] = None
    recoverable_pauses: tuple[dict[str, Any], ...] = ()


# Sections read by ``read_held_task_records`` under the task's id (``runtime_snapshot_layout``).
_HELD_TASK_SECTIONS = ("tasks", "task_queries", "human_interaction_blockers")
_HELD_PAUSE_SECTION = "recoverable_pause_records"


class RuntimeStateRepository(Protocol):
    def save_task_runtime_task(
        self, *, owner_agent_id: str, task: TaskSnapshotRecord,
        task_plan_links: dict[str, str], task_objective_links: dict[str, str],
        plan_objective_links: dict[str, str],
        deferred_message_id: Optional[str] = None,
        terminalization_record: Optional[TaskTerminalizationRecord] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None: ...

    def commit_task_runtime_recovery(
        self, *, sources: Sequence[TaskRuntimeSnapshotRow], replacement: TaskRuntimeSnapshotRow,
    ) -> None: ...

    def commit_incremental_task_adoption(
        self,
        *,
        source: TaskRuntimeSnapshotRow,
        remaining_source: Optional[TaskRuntimeSnapshotRow],
        replacement: Optional[TaskRuntimeSnapshotRow],
        adopted_task_ids: Sequence[str],
        expect_replacement_existing: bool,
    ) -> None: ...

    def commit_deferred_messages_recovery(
        self, *, sources: Sequence[DeferredMessageSnapshotRow], replacement: DeferredMessageSnapshotRow,
    ) -> None: ...

    def save_task_runtime(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        runtime_state_json: str,
        expect_existing: bool,
        schedule_admission: ScheduleOccurrenceV1 | None = None,
        deferred_message_id: Optional[str] = None,
        consume_deferred_message: bool = False,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None: ...

    def admit_protocol1_task_runtime(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        runtime_state_json: str,
        expect_existing: bool,
        replay_admission: ReplayAdmission,
        schedule_admission: ScheduleOccurrenceV1 | None = None,
        deferred_message_id: Optional[str] = None,
        consume_deferred_message: bool = False,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus: ...

    def commit_protocol1_replay_with_thread_changes(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        replay_admission: ReplayAdmission,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus: ...

    def apply_work_ledger_changes(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        changes: WorkLedgerChanges,
        durable: bool = False,
    ) -> WorkLedgerApplyResult: ...

    def allocate_work_ledger_progress_sequence(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        custody_token: int,
        emitted_at: Optional[str] = None,
        bump_sequence: bool = True,
        durable: bool = True,
    ) -> int: ...

    def get_work_ledger_task(
        self, *, team_id: str, owner_agent_id: str, task_id: str
    ) -> Optional[WorkLedgerTaskRow]: ...

    def get_work_ledger_task_by_number(
        self, *, team_id: str, owner_agent_id: str, task_number: int
    ) -> Optional[WorkLedgerTaskRow]: ...

    def list_work_ledger_tasks(
        self, *, team_id: str, owner_agent_id: str, open_only: bool = False
    ) -> list[WorkLedgerTaskRow]: ...

    def list_work_ledger_tasks_for_person(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: str,
        completed_since_utc: Optional[str] = None,
        limit: int = 12,
    ) -> list[WorkLedgerTaskRow]: ...

    def list_work_ledger_subtask_labels_for_person(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: str,
        completed_since_utc: Optional[str] = None,
        limit: int = 12,
    ) -> list[PersonSubtaskLedgerRecord]: ...

    def open_scheduled_run_problem_ids(
        self,
        *,
        team_id: str,
        schedule_ids: Sequence[str],
    ) -> frozenset[str]: ...

    def list_work_ledger_visible_task_ids(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: Optional[str],
        root_task_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> frozenset[str]: ...

    def get_work_ledger_label(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        label_kind: str,
        label_number: int,
    ) -> Optional[WorkLedgerLabelRow]: ...

    def get_work_ledger_label_by_record_id(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        label_kind: str,
        record_id: str,
        task_id: Optional[str] = None,
    ) -> Optional[WorkLedgerLabelRow]: ...

    def get_work_ledger_label_by_idempotency(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        label_kind: str,
        idempotency_key: str,
    ) -> Optional[WorkLedgerLabelRow]: ...

    def list_work_ledger_labels(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        label_kind: Optional[str] = None,
        open_only: bool = False,
        include_closed_with_pending_wakes: bool = False,
    ) -> list[WorkLedgerLabelRow]: ...

    def list_work_ledger_waits(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        open_only: bool = False,
    ) -> list[WorkLedgerWaitRow]: ...

    def get_work_ledger_event_by_id(
        self, *, team_id: str, owner_agent_id: str, event_id: str
    ) -> Optional[WorkLedgerEventRow]: ...

    def list_work_ledger_events_since(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        after_seq: int = 0,
        limit: int = 50,
    ) -> list[WorkLedgerEventRow]: ...

    def query_work_ledger_events_since(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        after_seq: int = 0,
        limit: int = 50,
        newest_first: bool = False,
        filter_scope: bool = False,
        person_ref: Optional[str] = None,
        is_team_lead: bool = False,
        current_root_task_id: Optional[str] = None,
        current_task_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> ScopedLedgerEventsPage: ...

    def clear_task_runtime(
        self,
        owner_agent_id: str,
        *,
        team_id: Optional[str] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None: ...

    def get_task_custody(self, team_id: str, task_ids: Sequence[str]) -> dict[str, TaskCustodyRow]: ...
    def get_team_custody_states(
        self, team_id: str, task_ids: Sequence[str]
    ) -> dict[str, TeamCustodyGuardState]: ...
    def holds_local_scheduled_run(
        self,
        team_id: str,
        agent_id: str,
        *,
        schedule_id: Optional[str],
        root_task_id: Optional[str] = None,
    ) -> bool: ...

    def local_scheduled_run_task_ids(
        self,
        team_id: str,
        agent_id: str,
        *,
        schedule_id: Optional[str],
        root_task_id: Optional[str] = None,
    ) -> list[str]: ...

    def get_task_runtime_team_id(self, owner_agent_id: str) -> Optional[str]: ...

    def load_task_runtime_by_owner(self, owner_agent_id: str) -> List[TaskRuntimeSnapshotRow]: ...


    def peek_task_runtime_by_role(self, team_id: str, owner_named_agent_type: str) -> List[TaskRuntimeSnapshotRow]: ...

    def peek_task_runtime_by_team(self, team_id: str) -> List[TaskRuntimeSnapshotRow]: ...


    def add_deferred_message(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        message_id: str,
        envelope_json: str,
        first: bool,
        expect_existing: bool,
    ) -> None: ...

    def admit_protocol1_deferred_message(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        message_id: str,
        envelope_json: str,
        first: bool,
        expect_existing: bool,
        replay_admission: ReplayAdmission,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus: ...

    def remove_deferred_messages(
        self, *, owner_agent_id: str, message_ids: Sequence[str], expect_existing: bool,
    ) -> None: ...

    def get_deferred_messages_team_id(self, owner_agent_id: str) -> Optional[str]: ...

    def load_deferred_messages_by_owner(self, owner_agent_id: str) -> List[DeferredMessageSnapshotRow]: ...


    def peek_deferred_messages_by_role(
        self,
        team_id: str,
        owner_named_agent_type: str,
    ) -> List[DeferredMessageSnapshotRow]: ...

    def record_task_cancellations(
        self,
        *,
        team_id: str,
        root_task_id: str,
        task_ids: List[str],
        canonical_user_id: Optional[str],
        command_id: str,
        reason: str,
        cancelled_at: str,
    ) -> None: ...

    def read_held_task_records(self, owner_agent_id: str, task_id: str) -> HeldTaskRecords: ...

    def list_task_cancellations_for_command(
        self, *, team_id: str, command_id: str
    ) -> List[RuntimeTaskCancellationRow]: ...

    def get_task_cancellation(
        self,
        *,
        team_id: str,
        task_id: str,
    ) -> Optional[RuntimeTaskCancellationRow]: ...

    def get_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
    ) -> Optional[StableAgentIdentityRow]: ...

    def get_stable_agent_identity_by_agent_id(
        self,
        *,
        team_id: str,
        agent_id: str,
    ) -> Optional[StableAgentIdentityRow]: ...

    def list_stable_agent_identities(
        self,
        *,
        team_id: str,
        status: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]: ...

    def claim_or_get_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        host_runtime: str,
        named_agent_type: str,
        role: str,
        candidate_agent_id: str,
        now: Optional[str] = None,
    ) -> StableAgentIdentityRow: ...

    def reassign_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        host_runtime: str,
        named_agent_type: str,
        role: str,
        new_agent_id: str,
        now: Optional[str] = None,
    ) -> tuple[Optional[StableAgentIdentityRow], StableAgentIdentityRow]: ...

    def retire_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        now: Optional[str] = None,
    ) -> Optional[StableAgentIdentityRow]: ...

    def retire_unconfigured_stable_agent_identities(
        self,
        *,
        team_id: str,
        active_slots: Sequence[str],
        role: str = "worker",
        now: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]: ...

    def get_task_thread_record(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
    ) -> Optional[TaskThreadRecordRow]: ...

    def set_task_thread_root_request_ref(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        root_request_ref_json: str,
        now: Optional[str] = None,
    ) -> bool: ...

    def list_task_thread_records(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadRecordRow]: ...

    def get_task_thread_delegation_by_child(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        child_task_id: str,
    ) -> Optional[TaskThreadDelegationRow]: ...

    def list_task_thread_delegations(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        parent_task_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadDelegationRow]: ...

    def get_task_thread_question(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        question_id: str,
    ) -> Optional[TaskThreadQuestionRow]: ...

    def get_task_thread_routing_context(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        question_id: Optional[str] = None,
    ) -> ThreadRoutingContext: ...

    def list_task_thread_questions(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadQuestionRow]: ...


class _RelationalRuntimeStateRepository:
    """Shared record operations for runtime snapshot persistence."""

    _dialect: SqlDialect
    _logger: logging.Logger
    _authority_verifier: Any = None

    _recovery_lock_clause = ""

    def set_authority_verifier(self, verifier: Any) -> None:
        """Bind an explicit ``AuthorityTokenVerifier`` for change-ledger task attribution."""

        self._authority_verifier = verifier

    def _begin_recovery(self, conn: Any) -> None:
        """Start the locking transaction (each backend overrides this)."""
        raise NotImplementedError

    def _connect(self) -> Any:
        """Open a connection (each backend overrides this)."""
        raise NotImplementedError


    def commit_task_runtime_recovery(
        self, *, sources: Sequence[TaskRuntimeSnapshotRow], replacement: TaskRuntimeSnapshotRow,
    ) -> None:
        self._commit_task_runtime_recovery(sources=sources, replacement=replacement)

    def commit_incremental_task_adoption(
        self,
        *,
        source: TaskRuntimeSnapshotRow,
        remaining_source: Optional[TaskRuntimeSnapshotRow],
        replacement: Optional[TaskRuntimeSnapshotRow],
        adopted_task_ids: Sequence[str],
        expect_replacement_existing: bool,
    ) -> None:
        """Atomically move ``adopted_task_ids`` from ``source`` to ``replacement`` or retire excluded tasks from ``source`` (C31, C42)."""

        adopted_ids = tuple(dict.fromkeys(str(tid) for tid in adopted_task_ids if str(tid).strip()))
        if replacement is not None:
            if not adopted_ids:
                raise ValueError("Incremental task adoption requires at least one adopted task id.")
            if source.owner_agent_id == replacement.owner_agent_id:
                raise ValueError("Incremental task adoption requires distinct source and replacement owners.")
        if remaining_source is not None and remaining_source.owner_agent_id != source.owner_agent_id:
            raise ValueError("remaining_source must keep the source owner_agent_id.")

        owners = sorted(
            {source.owner_agent_id}
            | ({replacement.owner_agent_id} if replacement is not None else set())
        )
        placeholders = ",".join(f"{self._dialect.bind}" for _ in owners)
        columns = "owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at"
        replacement_parts = (
            split_snapshot(decode_runtime_snapshot(replacement.runtime_state_json))
            if replacement is not None
            else None
        )
        remaining_parts = (
            split_snapshot(decode_runtime_snapshot(remaining_source.runtime_state_json))
            if remaining_source is not None
            else None
        )
        expected_source = self._snapshot_values(source)
        now_iso = datetime.now(timezone.utc).isoformat()
        bind = self._dialect.bind
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                locked_rows = conn.execute(
                    f"SELECT {columns} FROM active_task_runtime WHERE owner_agent_id IN ({placeholders}) "
                    f"ORDER BY owner_agent_id{self._recovery_lock_clause}",
                    owners,
                ).fetchall()
                raw_headers = {str(r[0]): str(r[4]) for r in locked_rows}
                read_rows = self._read_task_rows(
                    conn,
                    f"SELECT {columns} FROM active_task_runtime WHERE owner_agent_id IN ({placeholders})",
                    owners,
                )
                current = {row.owner_agent_id: self._snapshot_values(row) for row in read_rows}
                if current.get(source.owner_agent_id) != expected_source:
                    raise RuntimeRecoveryConflict("Incremental adoption source snapshot changed.")
                if replacement is not None and replacement_parts is not None:
                    replacement_exists = replacement.owner_agent_id in current
                    if expect_replacement_existing and not replacement_exists:
                        raise RuntimeCustodyLost(replacement.owner_agent_id, CustodyStore.TASK_RUNTIME)
                    if not expect_replacement_existing and replacement_exists:
                        raise RuntimeRecoveryConflict("Incremental adoption destination row appeared concurrently.")

                    # Verify replacement's pre-existing confirmed tasks against both its locked
                    # active_task_runtime row and team_services_task_custody so concurrent partial
                    # takeover of replacement's own work cannot resurrect a moved task.
                    preexisting_executed = custody.executed_task_ids(replacement_parts.records) - set(adopted_ids)
                    preexisting_confirmed = {
                        tid
                        for tid in preexisting_executed
                        if not json.loads(replacement_parts.records[("tasks", tid)]).get("awaiting_custody", False)
                    }
                    lost_replacement_ids: set[str] = set()
                    if replacement_exists and preexisting_confirmed:
                        existing_replacement_task_ids = set(
                            parse_storage_header(raw_headers[replacement.owner_agent_id])["task_order"]
                        )
                        lost_replacement_ids.update(preexisting_confirmed - existing_replacement_task_ids)
                    if replacement.team_id and preexisting_confirmed:
                        lost_replacement_ids.update(
                            self._tasks_not_held_by_owner(
                                conn,
                                team_id=replacement.team_id,
                                owner_agent_id=replacement.owner_agent_id,
                                task_ids=preexisting_confirmed,
                                records=replacement_parts.records,
                            )
                        )
                        for tid in sorted(preexisting_confirmed - lost_replacement_ids):
                            finished_by = custody.finished_by_team(
                                conn, self._dialect, team_id=replacement.team_id, task_id=tid
                            )
                            if finished_by is not None and finished_by != replacement.owner_agent_id:
                                lost_replacement_ids.add(tid)
                    if lost_replacement_ids:
                        raise RuntimeCustodyLost(
                            replacement.owner_agent_id,
                            CustodyStore.TASK_RUNTIME,
                            lost_task_ids=tuple(sorted(lost_replacement_ids)),
                        )

                    self._transfer_task_custody(
                        conn,
                        sources=[source.owner_agent_id],
                        replacement=replacement,
                        records=replacement_parts.records,
                        only_task_ids=set(adopted_ids),
                    )

                if remaining_source is None or remaining_parts is None:
                    self._delete_task_runtime_rows_with_connection(conn, [source.owner_agent_id])
                else:
                    conn.execute(
                        f"""UPDATE active_task_runtime
                            SET owner_agent_name = {bind},
                                team_id = {bind},
                                owner_named_agent_type = {bind},
                                runtime_state_json = {bind},
                                updated_at = {bind}
                            WHERE owner_agent_id = {bind}""",
                        (
                            remaining_source.owner_agent_name,
                            remaining_source.team_id,
                            remaining_source.owner_named_agent_type,
                            remaining_parts.header_json,
                            now_iso,
                            source.owner_agent_id,
                        ),
                    )
                    self._write_task_records(
                        conn,
                        source.owner_agent_id,
                        remaining_parts.records,
                        replace_all=True,
                        team_id=remaining_source.team_id,
                    )

                if replacement is not None and replacement_parts is not None:
                    conn.execute(
                        f"""INSERT INTO active_task_runtime
                            (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at)
                        VALUES ({bind}, {bind}, {bind}, {bind}, {bind}, {bind})
                        ON CONFLICT(owner_agent_id) DO UPDATE SET
                            owner_agent_name = excluded.owner_agent_name,
                            team_id = excluded.team_id,
                            owner_named_agent_type = excluded.owner_named_agent_type,
                            runtime_state_json = excluded.runtime_state_json,
                            updated_at = excluded.updated_at""",
                        (
                            replacement.owner_agent_id,
                            replacement.owner_agent_name,
                            replacement.team_id,
                            replacement.owner_named_agent_type,
                            replacement_parts.header_json,
                            now_iso,
                        ),
                    )
                    self._write_task_records(
                        conn,
                        replacement.owner_agent_id,
                        replacement_parts.records,
                        replace_all=True,
                        team_id=replacement.team_id,
                    )
                    ScheduleWorkerRepository.transfer_custody(
                        conn,
                        self._dialect,
                        sources=(source.owner_agent_id,),
                        replacement_agent_id=replacement.owner_agent_id,
                        team_id=replacement.team_id,
                        task_ids=adopted_ids,
                    )
                    from storage.schedule_repository import transfer_task_timer_claims

                    transfer_task_timer_claims(
                        conn,
                        self._dialect,
                        sources=(source.owner_agent_id,),
                        replacement_agent_id=replacement.owner_agent_id,
                        team_id=replacement.team_id,
                        task_ids=adopted_ids,
                    )
                    transfer_thread_records_on_conn(
                        conn,
                        self._dialect,
                        sources=(source.owner_agent_id,),
                        replacement_agent_id=replacement.owner_agent_id,
                        team_id=replacement.team_id,
                        task_ids=adopted_ids,
                    )
                    if replacement.team_id:
                        transfer_work_ledger_on_conn(
                            conn,
                            self._dialect,
                            team_id=replacement.team_id,
                            source_owner_agent_ids=(source.owner_agent_id,),
                            target_owner_agent_id=replacement.owner_agent_id,
                            task_ids=adopted_ids,
                        )
                # F4 / C11 / C12: Clean up thread records and close retired work ledger tasks.
                if remaining_source is None or remaining_parts is None:
                    delete_thread_records_for_owners_on_conn(
                        conn,
                        self._dialect,
                        [source.owner_agent_id],
                    )
                    delete_work_ledger_for_owners_on_conn(
                        conn,
                        self._dialect,
                        [source.owner_agent_id],
                        delete_counters=True,
                    )
                elif source.team_id:
                    previous_source_task_ids = set(
                        parse_storage_header(raw_headers[source.owner_agent_id])["task_order"]
                    )
                    remaining_task_ids = set(
                        parse_storage_header(remaining_parts.header_json)["task_order"]
                    )
                    retired_source_ids = previous_source_task_ids - remaining_task_ids - set(adopted_ids)
                    if retired_source_ids:
                        delete_thread_records_for_tasks_on_conn(
                            conn,
                            self._dialect,
                            team_id=source.team_id,
                            owner_agent_id=source.owner_agent_id,
                            task_ids=sorted(retired_source_ids),
                        )
                        close_work_ledger_tasks_on_conn(
                            conn,
                            self._dialect,
                            team_id=source.team_id,
                            owner_agent_id=source.owner_agent_id,
                            task_ids=sorted(retired_source_ids),
                            terminal_state="abandoned",
                        )
                    self._close_terminal_snapshot_tasks_on_conn(
                        conn,
                        team_id=source.team_id,
                        owner_agent_id=source.owner_agent_id,
                        records=remaining_parts.records,
                        close_delegated_threads=True,
                    )
                if replacement is not None and replacement_parts is not None and replacement.team_id:
                    self._close_terminal_snapshot_tasks_on_conn(
                        conn,
                        team_id=replacement.team_id,
                        owner_agent_id=replacement.owner_agent_id,
                        records=replacement_parts.records,
                        close_delegated_threads=True,
                    )
                conn.commit()
        except RuntimeCustodyLost as lost:
            self._log_custody_refused(lost)
            raise
        except Exception:
            self._logger.exception(
                "Incremental task adoption did not commit",
                extra={
                    "event": "runtime_incremental_adoption_failed",
                    "source_owner_id": source.owner_agent_id,
                    "destination_owner_id": (
                        replacement.owner_agent_id if replacement is not None else None
                    ),
                    "adopted_task_ids": list(adopted_ids),
                },
            )
            raise

    def commit_deferred_messages_recovery(
        self, *, sources: Sequence[DeferredMessageSnapshotRow], replacement: DeferredMessageSnapshotRow,
    ) -> None:
        expected = {row.owner_agent_id: self._snapshot_values(row) for row in sources}
        if not expected or len(expected) != len(sources):
            raise ValueError("Recovery requires distinct source owners.")
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                replace_deferred_messages_recovery_in_tx(
                    conn,
                    self._dialect,
                    expected=expected,
                    replacement_values=self._snapshot_values(replacement),
                )
                conn.commit()
        except Exception:
            self._logger.exception(
                "Runtime recovery transfer did not commit",
                extra={
                    "event": "runtime_recovery_commit_failed",
                    "state_table": "agent_deferred_messages",
                    "source_owner_ids": sorted(expected),
                    "destination_owner_id": replacement.owner_agent_id,
                },
            )
            raise

    def _commit_task_runtime_recovery(
        self,
        *,
        sources: Sequence[TaskRuntimeSnapshotRow],
        replacement: TaskRuntimeSnapshotRow,
    ) -> None:
        """Compare the read versions and replace custody in one transaction.

        Reading a snapshot never consumes it. Callers decode before entering this
        transaction and may expose restored work only after it commits. Concurrent
        replacements can both read, but only one can consume the exact sources.
        """
        expected = {row.owner_agent_id: self._snapshot_values(row) for row in sources}
        if not expected or len(expected) != len(sources):
            raise ValueError("Recovery requires distinct source owners.")
        owners = sorted(set(expected) | {replacement.owner_agent_id})
        placeholders = ",".join(f"{self._dialect.bind}" for _ in owners)
        columns = "owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at"
        parts = split_snapshot(decode_runtime_snapshot(replacement.runtime_state_json))
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                rows = conn.execute(
                    f"SELECT {columns} FROM active_task_runtime WHERE owner_agent_id IN ({placeholders}) "
                    f"ORDER BY owner_agent_id{self._recovery_lock_clause}",
                    owners,
                ).fetchall()
                read_rows = self._read_task_rows(
                    conn,
                    f"SELECT {columns} FROM active_task_runtime WHERE owner_agent_id IN ({placeholders})",
                    owners,
                )
                current = {row.owner_agent_id: self._snapshot_values(row) for row in read_rows}
                if current != expected:
                    raise RuntimeRecoveryConflict("Runtime recovery source or destination changed.")
                self._delete_task_runtime_rows_with_connection(conn, list(expected))
                values = (*self._snapshot_values(replacement)[:4], parts.header_json, datetime.now(timezone.utc).isoformat())
                # INSERT, not UPSERT: a concurrently created destination must
                # abort this transfer instead of overwriting accepted work.
                conn.execute(
                    f"INSERT INTO active_task_runtime ({columns}) VALUES "
                    f"({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})",
                    values,
                )
                self._write_task_records(
                    conn, replacement.owner_agent_id, parts.records, replace_all=True, team_id=replacement.team_id,
                )
                self._transfer_task_custody(conn, sources=list(expected), replacement=replacement, records=parts.records)
                ScheduleWorkerRepository.transfer_custody(
                    conn, self._dialect, sources=tuple(expected),
                    replacement_agent_id=replacement.owner_agent_id,
                    team_id=replacement.team_id,
                    task_ids=tuple(key for section, key in parts.records if section == "tasks"),
                )
                from storage.schedule_repository import transfer_task_timer_claims

                transfer_task_timer_claims(
                    conn, self._dialect, sources=tuple(expected),
                    replacement_agent_id=replacement.owner_agent_id, team_id=replacement.team_id,
                    task_ids=tuple(key for section, key in parts.records if section == "tasks"),
                )
                transfer_thread_records_on_conn(
                    conn, self._dialect, sources=tuple(expected),
                    replacement_agent_id=replacement.owner_agent_id, team_id=replacement.team_id,
                    task_ids=tuple(key for section, key in parts.records if section == "tasks"),
                )
                if replacement.team_id:
                    kept_task_ids = {key for section, key in parts.records if section == "tasks"}
                    transfer_work_ledger_on_conn(
                        conn,
                        self._dialect,
                        team_id=replacement.team_id,
                        source_owner_agent_ids=tuple(expected),
                        target_owner_agent_id=replacement.owner_agent_id,
                        task_ids=tuple(sorted(kept_task_ids)),
                    )
                    if replacement.owner_agent_id in expected:
                        raw_self_header = next(
                            (str(r[4]) for r in rows if str(r[0]) == replacement.owner_agent_id),
                            None,
                        )
                        if raw_self_header:
                            prev_self_ids = set(parse_storage_header(raw_self_header)["task_order"])
                            dropped_self_ids = prev_self_ids - kept_task_ids
                            if dropped_self_ids:
                                close_work_ledger_tasks_on_conn(
                                    conn,
                                    self._dialect,
                                    team_id=replacement.team_id,
                                    owner_agent_id=replacement.owner_agent_id,
                                    task_ids=sorted(dropped_self_ids),
                                    terminal_state="abandoned",
                                )
                    self._close_terminal_snapshot_tasks_on_conn(
                        conn,
                        team_id=replacement.team_id,
                        owner_agent_id=replacement.owner_agent_id,
                        records=parts.records,
                        close_delegated_threads=True,
                    )
                retired_sources = [owner for owner in expected if owner != replacement.owner_agent_id]
                if retired_sources:
                    delete_thread_records_for_owners_on_conn(conn, self._dialect, retired_sources)
                    delete_work_ledger_for_owners_on_conn(
                        conn, self._dialect, retired_sources, delete_counters=True
                    )
                conn.commit()
        except Exception:
            self._logger.exception(
                "Runtime recovery transfer did not commit",
                extra={"event": "runtime_recovery_commit_failed", "state_table": "active_task_runtime",
                       "source_owner_ids": sorted(expected), "destination_owner_id": replacement.owner_agent_id},
            )
            raise

    def _transfer_task_custody(
        self, conn: Any, *, sources: list[str], replacement: TaskRuntimeSnapshotRow | DeferredMessageSnapshotRow,
        records: dict[tuple[str, str], str],
        only_task_ids: Optional[set[str]] = None,
    ) -> None:
        """Read-only guard in recovery: refuse tasks finished in ``completed_tasks`` or held/closed in ``team_services_task_custody`` (A4)."""

        if not isinstance(replacement, TaskRuntimeSnapshotRow) or not replacement.team_id:
            return
        team_id = replacement.team_id
        adopted = sorted(
            tid for tid in custody.executed_task_ids(records) if only_task_ids is None or tid in only_task_ids
        )
        if not adopted:
            return
        for task_id in adopted:
            finished_by = custody.finished_by_team(conn, self._dialect, team_id=team_id, task_id=task_id)
            if finished_by is not None:
                raise RuntimeRecoveryConflict(
                    f"Task {task_id} was already finished by agent {finished_by}. (during recovery)"
                )
        if self._team_custody_table_exists(conn):
            p = self._dialect.bind
            placeholders = ",".join(p for _ in adopted)
            allowed = set(sources) | {replacement.owner_agent_id}
            # C26: When a replacement restarts while its takeover of a gone holder's task is
            # still pending custody.decide, the snapshot record remembers takeover_from_agent_id;
            # keep that former holder in the allowed set for that awaiting task.
            pending_takeover_holder: dict[str, str] = {}
            for tid in adopted:
                raw_task_json = records.get(("tasks", tid))
                if not raw_task_json:
                    continue
                try:
                    parsed = json.loads(raw_task_json)
                except (ValueError, TypeError):
                    continue
                if (
                    isinstance(parsed, dict)
                    and parsed.get("awaiting_custody") is True
                    and isinstance(parsed.get("takeover_from_agent_id"), str)
                    and parsed["takeover_from_agent_id"].strip()
                ):
                    pending_takeover_holder[tid] = parsed["takeover_from_agent_id"].strip()
            rows = conn.execute(
                f"""SELECT task_id, state, holder_agent_id, prior_holder_agent_id, stop_requested_at
                    FROM team_services_task_custody
                    WHERE team_id = {p} AND task_id IN ({placeholders})""",
                (team_id, *adopted),
            ).fetchall()
            for row in rows:
                tid = str(row[0])
                custody_state = TeamCustodyGuardState(
                    state=str(row[1]),
                    holder_agent_id=None if row[2] is None else str(row[2]),
                    prior_holder_agent_id=None if row[3] is None else str(row[3]),
                    stop_requested=row[4] is not None,
                )
                task_allowed = allowed | ({pending_takeover_holder[tid]} if tid in pending_takeover_holder else set())
                if (
                    custody_state.state == STATE_CLAIMED
                    and custody_state.holder_agent_id is not None
                    and custody_state.holder_agent_id not in task_allowed
                ):
                    raise RuntimeRecoveryConflict(
                        f"Task {tid} is held by agent {custody_state.holder_agent_id}. (during recovery)"
                    )
                if custody_state.state in _CLOSED_TEAM_CUSTODY_STATES or custody_state.stop_requested:
                    task_prog_state, rec_term_state = _snapshot_terminal_states_from_records(records, tid)
                    if allows_unarchived_terminal_recovery(
                        custody_state,
                        allowed_holders=task_allowed,
                        task_progress_state=task_prog_state,
                        record_terminal_state=rec_term_state,
                    ):
                        continue
                    raise RuntimeRecoveryConflict(
                        f"Task {tid} is no longer claimable in team custody (state={custody_state.state}). (during recovery)"
                    )

    @staticmethod
    def _snapshot_values(
        row: TaskRuntimeSnapshotRow | DeferredMessageSnapshotRow,
    ) -> tuple[str, Optional[str], Optional[str], Optional[str], str, Optional[str]]:
        payload = row.runtime_state_json if isinstance(row, TaskRuntimeSnapshotRow) else row.messages_json
        return (row.owner_agent_id, row.owner_agent_name, row.team_id,
                row.owner_named_agent_type, payload, row.updated_at)

    def _init_schema(self) -> None:
        backend_name = self._dialect.name
        storage_target = redact_postgres_dsn(self._dsn) if backend_name == "Postgres" else self._db_path
        try:
            ensure_storage_parent_dir(self._db_path)
            with self._connect() as conn:
                begin_schema_setup(conn, __name__)
                ensure_ledger_tables(conn, self._dialect)
                ensure_replay_ledger_table(conn, self._dialect)
                ensure_occurrence_schema(conn)
                ScheduledRunProblems.ensure_schema(conn)
                if self._table_exists_on_conn(conn, self._dialect, "runtime_task_custody"):
                    from storage.team_custody_repository import ensure_team_custody_schema

                    ensure_team_custody_schema(conn, self._dialect)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS active_task_runtime (
                        owner_agent_id TEXT PRIMARY KEY,
                        owner_agent_name TEXT,
                        team_id TEXT,
                        owner_named_agent_type TEXT,
                        runtime_state_json TEXT NOT NULL,
                        updated_at TEXT
                    )
                    """
                )
                ensure_column(conn, "active_task_runtime", "team_id", "TEXT", logger=self._logger)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS active_task_runtime_records (
                        owner_agent_id TEXT NOT NULL,
                        section TEXT NOT NULL,
                        record_id TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        payload_digest TEXT NOT NULL,
                        PRIMARY KEY (owner_agent_id, section, record_id)
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_active_task_runtime_team ON active_task_runtime(team_id, updated_at DESC)"
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_active_task_runtime_team_type
                    ON active_task_runtime(team_id, owner_named_agent_type, updated_at DESC)
                    """
                )
                ensure_deferred_messages_schema(conn, logger=self._logger)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runtime_task_cancellations (
                        team_id TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        root_task_id TEXT NOT NULL,
                        canonical_user_id TEXT,
                        command_id TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        cancelled_at TEXT NOT NULL,
                        PRIMARY KEY (team_id, task_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_runtime_task_cancellations_root
                    ON runtime_task_cancellations(team_id, root_task_id, cancelled_at DESC)
                    """
                )
                # A repeated tasks.cancel finds what it already stopped by its command id
                # (team_services.tasks, Step 8 C10).
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_runtime_task_cancellations_command
                    ON runtime_task_cancellations(team_id, command_id)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_stable_identities (
                        team_id TEXT NOT NULL,
                        agent_id TEXT NOT NULL,
                        identity_slot TEXT NOT NULL,
                        host_runtime TEXT NOT NULL,
                        named_agent_type TEXT NOT NULL,
                        role TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'active',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        retired_at TEXT,
                        PRIMARY KEY (team_id, agent_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_stable_identities_active_slot
                    ON agent_stable_identities(team_id, identity_slot)
                    WHERE status = 'active'
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_agent_stable_identities_team_status
                    ON agent_stable_identities(team_id, status, identity_slot)
                    """
                )
                ensure_thread_record_schema(conn)
                ensure_work_ledger_schema(conn)
                conn.commit()
            self._logger.info(f"{backend_name} runtime-state repository initialized at {storage_target}")
        except Exception as exc:
            self._logger.error(f"Failed to initialize {backend_name} runtime-state repository: {exc}")
            raise


    def _close_terminal_snapshot_tasks_on_conn(
        self,
        conn: Any,
        *,
        team_id: str,
        owner_agent_id: str,
        records: dict[tuple[str, str], str],
        close_delegated_threads: bool = False,
    ) -> None:
        """Close open WorkLedger entries (and on recovery/adoption, delegated thread rows) for terminal snapshot tasks."""

        delegated_subtask_ids = (
            {
                record_key
                for section, record_key in records
                if section == "subtask_to_parent_map"
            }
            if close_delegated_threads
            else set()
        )
        now_iso = datetime.now(timezone.utc).isoformat() if close_delegated_threads else ""
        terminal_by_state: dict[str, list[str]] = {}
        for section, record_key in records:
            if section != "tasks":
                continue
            task_state, rec_state = _snapshot_terminal_states_from_records(records, record_key)
            effective_state = rec_state or task_state
            if effective_state in TERMINALIZED_TASK_STATES:
                terminal_by_state.setdefault(effective_state.value, []).append(record_key)
            if (
                close_delegated_threads
                and record_key in delegated_subtask_ids
                and task_state is not None
                and is_subtask_terminal_state(task_state)
            ):
                # Ensure transferred pre-upgrade or adopted finished delegated subtasks
                # close their thread-delegation and thread-question rows under the
                # destination owner as well as on same-owner restores.
                close_thread_delegation_on_conn(
                    conn,
                    self._dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    child_task_id=record_key,
                    now=now_iso,
                )
                close_thread_question_on_conn(
                    conn,
                    self._dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    question_id=record_key,
                    now=now_iso,
                )
        for term_state, tids in terminal_by_state.items():
            close_work_ledger_tasks_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_ids=tids,
                terminal_state=term_state,
            )

    def _write_task_runtime_on_conn(
        self,
        conn: Any,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        parts: Any,
        expect_existing: bool,
        schedule_admission: ScheduleOccurrenceV1 | None,
        deferred_message_id: Optional[str],
        consume_deferred_message: bool,
        explicit_closed_task_ids: Collection[str] = (),
    ) -> None:
        bind = self._dialect.bind
        previous = conn.execute(
            f"SELECT runtime_state_json FROM active_task_runtime WHERE owner_agent_id = {bind}{self._recovery_lock_clause}",
            (owner_agent_id,),
        ).fetchone()
        if previous is None and expect_existing:
            raise RuntimeCustodyLost(owner_agent_id, CustodyStore.TASK_RUNTIME)
        previous_task_ids = set(parse_storage_header(previous[0])["task_order"]) if previous is not None else set()
        if deferred_message_id is not None:
            check_deferred_message(
                conn, self._dialect, DeferredMessageClaim(owner_agent_id, deferred_message_id),
                consume=consume_deferred_message, logger=self._logger,
            )
        if team_id:
            saved_executed = custody.executed_task_ids(parts.records)
            entering = saved_executed - previous_task_ids
            # Refuse saving any confirmed task (awaiting_custody=False) entering this row
            # whose authoritative team_services custody row no longer names this owner as the
            # active claimed holder (another holder, handed_back, queued, or terminal).
            # Unconfirmed tasks (awaiting_custody=True) may still be racing a claim and are settled
            # by custody.confirmed / custody.moved.
            entering_confirmed = {
                tid
                for tid in entering
                if not json.loads(parts.records[("tasks", tid)]).get("awaiting_custody", False)
            }
            moved_elsewhere = self._tasks_not_held_by_owner(
                conn,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_ids=entering_confirmed,
            )
            if moved_elsewhere:
                raise RuntimeCustodyLost(
                    owner_agent_id,
                    CustodyStore.TASK_RUNTIME,
                    lost_task_ids=moved_elsewhere,
                )
            for task_id in sorted(entering):
                finished_by = custody.finished_by_team(conn, self._dialect, team_id=team_id, task_id=task_id)
                if finished_by is not None:
                    raise TaskCustodyFinished(task_id, finished_by)
        conn.execute(
            f"""INSERT INTO active_task_runtime
                (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at)
            VALUES ({bind}, {bind}, {bind}, {bind}, {bind}, {bind})
            ON CONFLICT(owner_agent_id) DO UPDATE SET
                owner_agent_name = excluded.owner_agent_name, team_id = excluded.team_id,
                owner_named_agent_type = excluded.owner_named_agent_type,
                runtime_state_json = excluded.runtime_state_json, updated_at = excluded.updated_at""",
            (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, parts.header_json, datetime.now(timezone.utc).isoformat()),
        )
        self._write_task_records(conn, owner_agent_id, parts.records, replace_all=True, team_id=team_id)
        current_task_ids = set(parse_storage_header(parts.header_json)["task_order"])
        removed_task_ids = previous_task_ids - current_task_ids
        if removed_task_ids and team_id:
            delete_thread_records_for_tasks_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_ids=sorted(removed_task_ids),
            )
            # C08 / C11: Close ledger entries for archived/removed tasks without overriding explicit
            # closure reasons (such as handed_back) supplied in work_ledger_changes.
            default_removed_ids = sorted(removed_task_ids - set(explicit_closed_task_ids))
            if default_removed_ids:
                close_work_ledger_tasks_on_conn(
                    conn,
                    self._dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    task_ids=default_removed_ids,
                    terminal_state="completed",
                )
        if team_id:
            self._close_terminal_snapshot_tasks_on_conn(
                conn,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                records=parts.records,
            )
        if schedule_admission is not None:
            ScheduleWorkerRepository.commit_admission(conn, self._dialect, schedule_admission)

    def _validate_and_save_task_runtime(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        runtime_state_json: str,
        expect_existing: bool,
        schedule_admission: ScheduleOccurrenceV1 | None,
        deferred_message_id: Optional[str],
        consume_deferred_message: bool,
        replay_admission: Optional[ReplayAdmission] = None,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus:
        if consume_deferred_message and deferred_message_id is None:
            raise ValueError("Consuming a deferred message requires its message id")
        parts = split_snapshot(decode_runtime_snapshot(runtime_state_json))
        if schedule_admission is not None and (
            ("tasks", schedule_admission.coalesced_into_task_id or schedule_admission.task_id) not in parts.records
            or schedule_admission.agent_id != owner_agent_id
            or schedule_admission.team_id != team_id
            or schedule_admission.named_agent_type != owner_named_agent_type
        ):
            raise ValueError("Schedule admission must match durable task custody")
        try:
            # C13 / Decision 82: keep self._connect() (defer_flush=True in agent processes);
            # send_barrier / flush_local_pause_commits flush the WAL before anything leaves the process.
            with self._connect() as conn:
                self._begin_recovery(conn)

                explicit_closed_task_ids = (
                    tuple(c.task_id for c in work_ledger_changes.task_closures)
                    if work_ledger_changes is not None
                    else ()
                )

                def _apply(tx_conn: Any) -> None:
                    self._write_task_runtime_on_conn(
                        tx_conn,
                        owner_agent_id=owner_agent_id,
                        owner_agent_name=owner_agent_name,
                        team_id=team_id,
                        owner_named_agent_type=owner_named_agent_type,
                        parts=parts,
                        expect_existing=expect_existing,
                        schedule_admission=schedule_admission,
                        deferred_message_id=deferred_message_id,
                        consume_deferred_message=consume_deferred_message,
                        explicit_closed_task_ids=explicit_closed_task_ids,
                    )
                    apply_thread_record_changes_on_conn(
                        tx_conn,
                        self._dialect,
                        team_id=team_id,
                        owner_agent_id=owner_agent_id,
                        changes=thread_changes,
                    )
                    apply_work_ledger_changes_on_conn(
                        tx_conn,
                        self._dialect,
                        team_id=team_id,
                        owner_agent_id=owner_agent_id,
                        changes=work_ledger_changes,
                    )

                if replay_admission is not None:
                    status = admit_once(conn, self._dialect, replay_admission, _apply)
                    if status is not ReplayStatus.NEW:
                        return status
                else:
                    _apply(conn)
                conn.commit()
                return ReplayStatus.NEW
        except RuntimeCustodyLost as lost:
            self._log_custody_refused(lost)
            raise
        except TaskCustodyFinished:
            raise  # expected refusal; the admitting caller logs it
        except Exception:
            self._logger.exception("Failed to persist active runtime state", extra={"owner_agent_id": owner_agent_id})
            raise

    def save_task_runtime(
        self, *, owner_agent_id: str, owner_agent_name: Optional[str], team_id: Optional[str],
        owner_named_agent_type: Optional[str], runtime_state_json: str, expect_existing: bool,
        schedule_admission: ScheduleOccurrenceV1 | None = None,
        deferred_message_id: Optional[str] = None,
        consume_deferred_message: bool = False,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        """Save an owner's whole snapshot; ``expect_existing`` when it already saved one.

        An owner that saved before must still find its row. If another agent
        took the work over meanwhile, the row is gone and the save is refused
        with ``RuntimeCustodyLost`` before any record, terminal outcome or
        schedule admission is written.

        ``deferred_message_id`` requires this exact message in the owner's
        locked deferred row. Only explicit new-task admission sets
        ``consume_deferred_message`` and removes it in the same transaction.
        Intermediate handler writes check custody without consuming the message,
        so restart can replay unfinished handling. A recreated row without the
        message cannot authorize a stale dispatch.

        Entering tasks are checked against ``completed_tasks`` in the same
        transaction and raise ``TaskCustodyFinished`` if already archived.
        """
        self._validate_and_save_task_runtime(
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            team_id=team_id,
            owner_named_agent_type=owner_named_agent_type,
            runtime_state_json=runtime_state_json,
            expect_existing=expect_existing,
            schedule_admission=schedule_admission,
            deferred_message_id=deferred_message_id,
            consume_deferred_message=consume_deferred_message,
            thread_changes=thread_changes,
            work_ledger_changes=work_ledger_changes,
        )

    def admit_protocol1_task_runtime(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        runtime_state_json: str,
        expect_existing: bool,
        replay_admission: ReplayAdmission,
        schedule_admission: ScheduleOccurrenceV1 | None = None,
        deferred_message_id: Optional[str] = None,
        consume_deferred_message: bool = False,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus:
        """Atomically record a protocol 1 replay entry, runtime snapshot, thread-record, and work-ledger changes."""

        return self._validate_and_save_task_runtime(
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            team_id=team_id,
            owner_named_agent_type=owner_named_agent_type,
            runtime_state_json=runtime_state_json,
            expect_existing=expect_existing,
            schedule_admission=schedule_admission,
            deferred_message_id=deferred_message_id,
            consume_deferred_message=consume_deferred_message,
            replay_admission=replay_admission,
            thread_changes=thread_changes,
            work_ledger_changes=work_ledger_changes,
        )

    def commit_protocol1_replay_with_thread_changes(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        replay_admission: ReplayAdmission,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus:
        """Atomically commit a protocol 1 replay entry with thread-record and/or work-ledger changes."""

        with self._connect() as conn:
            self._begin_recovery(conn)

            def _apply(tx_conn: Any) -> None:
                apply_thread_record_changes_on_conn(
                    tx_conn,
                    self._dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    changes=thread_changes,
                )
                apply_work_ledger_changes_on_conn(
                    tx_conn,
                    self._dialect,
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    changes=work_ledger_changes,
                )

            status = admit_once(conn, self._dialect, replay_admission, _apply)
            if status is ReplayStatus.NEW:
                conn.commit()
            return status

    def _log_custody_refused(self, lost: RuntimeCustodyLost) -> None:
        self._logger.warning(
            "Refused a save: another agent took this agent's saved work over. "
            "event=runtime_custody_refused owner_agent_id=%s store=%s",
            lost.owner_agent_id,
            lost.store.value,
        )

    def save_task_runtime_task(
        self, *, owner_agent_id: str, task: TaskSnapshotRecord,
        task_plan_links: dict[str, str], task_objective_links: dict[str, str],
        plan_objective_links: dict[str, str],
        deferred_message_id: Optional[str] = None,
        terminalization_record: Optional[TaskTerminalizationRecord] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        """Commit one admitted task and links resolved while writing its history.

        This cannot admit work. The initial full-state admission must already
        own this task, and recovery cannot race a partial write past its fence.
        """
        bind = self._dialect.bind
        records = {("tasks", task.task_id): canonical_json(task.model_dump(mode="json"))}
        if terminalization_record is not None:
            if terminalization_record.task_id != task.task_id:
                raise ValueError(
                    f"Terminalization record task_id {terminalization_record.task_id!r} "
                    f"does not match task {task.task_id!r}"
                )
            records[("terminalization_records", task.task_id)] = canonical_json(
                terminalization_record.model_dump(mode="json")
            )
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                row = conn.execute(
                    f"SELECT runtime_state_json, team_id FROM active_task_runtime WHERE owner_agent_id = {bind}{self._recovery_lock_clause}",
                    (owner_agent_id,),
                ).fetchone()
                if row is None:
                    raise RuntimeCustodyLost(owner_agent_id, CustodyStore.TASK_RUNTIME)
                owned_task_ids = set(parse_storage_header(row[0])["task_order"])
                if task.task_id not in owned_task_ids:
                    row_team_id = row[1]
                    is_delegated_subtask = (
                        conn.execute(
                            f"SELECT 1 FROM active_task_runtime_records "
                            f"WHERE owner_agent_id = {bind} AND section = 'subtask_to_parent_map' AND record_id = {bind}",
                            (owner_agent_id, task.task_id),
                        ).fetchone()
                        is not None
                    )
                    if row_team_id and not task.awaiting_custody and not is_delegated_subtask:
                        moved = self._tasks_not_held_by_owner(
                            conn,
                            team_id=str(row_team_id),
                            owner_agent_id=owner_agent_id,
                            task_ids=(task.task_id,),
                        )
                        if not moved:
                            finished_by = custody.finished_by_team(
                                conn, self._dialect, team_id=str(row_team_id), task_id=task.task_id
                            )
                            if finished_by is not None and finished_by != owner_agent_id:
                                moved = (task.task_id,)
                        if moved:
                            raise RuntimeCustodyLost(
                                owner_agent_id,
                                CustodyStore.TASK_RUNTIME,
                                lost_task_ids=moved,
                            )
                    raise RuntimeRecoveryConflict("Task history requires existing durable task custody")
                # Filter link upserts against the locked row's task_order so a partial takeover
                # of another task never has its removed plan/objective links resurrected.
                kept_task_plan_links = {
                    tid: plan_id
                    for tid, plan_id in task_plan_links.items()
                    if tid in owned_task_ids
                }
                kept_task_objective_links = {
                    tid: obj_id
                    for tid, obj_id in task_objective_links.items()
                    if tid in owned_task_ids
                }
                kept_plan_ids = set(kept_task_plan_links.values())
                kept_plan_objective_links = {
                    plan_id: obj_id
                    for plan_id, obj_id in plan_objective_links.items()
                    if plan_id in kept_plan_ids
                }
                for section, links in (
                    ("task_to_plan_id", kept_task_plan_links),
                    ("task_to_objective_id", kept_task_objective_links),
                    ("plan_to_objective_id", kept_plan_objective_links),
                ):
                    records.update({(section, key): canonical_json(value) for key, value in links.items()})
                if deferred_message_id is not None:
                    check_deferred_message(
                        conn, self._dialect, DeferredMessageClaim(owner_agent_id, deferred_message_id),
                        consume=False, logger=self._logger,
                    )
                self._write_task_records(conn, owner_agent_id, records, replace_all=False, team_id=row[1])
                if row[1]:
                    effective_term = (
                        terminalization_record.terminal_state
                        if terminalization_record is not None
                        else task.state
                    )
                    if effective_term in TERMINALIZED_TASK_STATES:
                        close_work_ledger_tasks_on_conn(
                            conn,
                            self._dialect,
                            team_id=str(row[1]),
                            owner_agent_id=owner_agent_id,
                            task_ids=(task.task_id,),
                            terminal_state=effective_term.value,
                        )
                    if work_ledger_changes is not None and not work_ledger_changes.is_empty:
                        apply_work_ledger_changes_on_conn(
                            conn,
                            self._dialect,
                            team_id=str(row[1]),
                            owner_agent_id=owner_agent_id,
                            changes=work_ledger_changes,
                        )
                conn.execute(f"UPDATE active_task_runtime SET updated_at = {bind} WHERE owner_agent_id = {bind}",
                             (datetime.now(timezone.utc).isoformat(), owner_agent_id))
                conn.commit()
        except RuntimeCustodyLost as lost:
            # The coordinator knows whether this owner ever saved and logs which case it is.
            self._logger.warning(
                "Refused a task history write: this agent no longer holds its saved work. "
                "event=runtime_history_write_refused owner_agent_id=%s task_id=%s store=%s message_id=%s",
                lost.owner_agent_id,
                task.task_id,
                lost.store.value,
                deferred_message_id,
            )
            raise
        except Exception:
            self._logger.exception("Failed to persist task history", extra={"owner_agent_id": owner_agent_id, "task_id": task.task_id})
            raise

    def _write_task_records(
        self, conn: Any, owner_agent_id: str, records: dict[tuple[str, str], str], *, replace_all: bool,
        team_id: Optional[str],
    ) -> None:
        bind = self._dialect.bind
        # Compare compact digests, never read unrelated histories back merely
        # to decide whether their rows need an UPDATE.
        existing = {(row[0], row[1]): row[2] for row in conn.execute(
            f"SELECT section, record_id, payload_digest FROM active_task_runtime_records WHERE owner_agent_id = {bind}",
            (owner_agent_id,),
        ).fetchall()}
        if replace_all:
            for section, record_id in existing.keys() - records.keys():
                conn.execute(f"DELETE FROM active_task_runtime_records WHERE owner_agent_id = {bind} AND section = {bind} AND record_id = {bind}",
                             (owner_agent_id, section, record_id))
            delegated_subtask_ids = {
                record_id
                for section, record_id in records
                if section == "subtask_to_parent_map"
            }
        else:
            delegated_subtask_ids = {
                record_id
                for section, record_id in existing
                if section == "subtask_to_parent_map"
            } | {
                record_id
                for section, record_id in records
                if section == "subtask_to_parent_map"
            }
        # Competing snapshot owners can admit the same roots in a different
        # model order. Acquire their request-row locks in the same task order
        # before custody checks choose the one holder, instead of deadlocking.
        for (section, record_id), payload in sorted(records.items()):
            digest = payload_digest(payload)
            if existing.get((section, record_id)) == digest:
                continue
            task, previous_state = (
                self._checked_task_snapshot(conn, owner_agent_id, record_id, payload, saved=(section, record_id) in existing)
                if section == "tasks" else (None, None)
            )
            conn.execute(f"""INSERT INTO active_task_runtime_records
                (owner_agent_id, section, record_id, payload_json, payload_digest)
                VALUES ({bind}, {bind}, {bind}, {bind}, {bind})
                ON CONFLICT(owner_agent_id, section, record_id) DO UPDATE SET
                    payload_json = excluded.payload_json, payload_digest = excluded.payload_digest""",
                (owner_agent_id, section, record_id, payload, digest))
            if task is not None:
                self._record_task_outcome(
                    conn,
                    owner_agent_id,
                    team_id,
                    task,
                    previous_state=previous_state,
                    is_delegated_subtask=record_id in delegated_subtask_ids,
                )

    def _checked_task_snapshot(
        self, conn: Any, owner_agent_id: str, task_id: str, payload: str, *, saved: bool,
    ) -> tuple[TaskSnapshotRecord, Any]:
        """Validate only the changed task's immutable request identity; also return its saved state.

        The saved state is None for a task this owner never saved.
        """

        task = TaskSnapshotRecord.model_validate_json(payload)
        if not saved:
            return task, None
        p = self._dialect.bind
        previous = conn.execute(
            f"SELECT payload_json FROM active_task_runtime_records "
            f"WHERE owner_agent_id={p} AND section={p} AND record_id={p}",
            (owner_agent_id, "tasks", task_id),
        ).fetchone()
        saved_task = TaskSnapshotRecord.model_validate_json(previous[0])
        require_same_request_identity(saved_task, task)
        return task, saved_task.state

    def _record_task_outcome(
        self, conn: Any, owner_agent_id: str, team_id: Optional[str], task: TaskSnapshotRecord,
        *, previous_state: Any, is_delegated_subtask: bool = False,
    ) -> None:
        """Keep request lifecycle and schedule outcomes in the task's transaction."""

        from custom_messages.enums import ProgressState

        record_task_request_state(
            conn,
            self._dialect,
            team_id=team_id,
            task=task,
            now=datetime.now(timezone.utc),
            verifier=self._authority_verifier,
            previous_state=previous_state if isinstance(previous_state, ProgressState) else None,
        )
        if task.state != previous_state:
            # Only on entering a state: a later save of an old failure must
            # not reopen a problem a newer run resolved.
            ScheduledRunProblems.record_outcome(conn, self._dialect, task, team_id, owner_agent_id)
        if task.state in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED, ProgressState.ABANDONED}:
            ScheduleWorkerRepository.record_terminal_task(
                conn, self._dialect, agent_id=owner_agent_id, task_id=task.task_id, outcome=task.state.value,
            )
        if team_id and task.state != previous_state and task.state in TERMINALIZED_TASK_STATES:
            now_iso = datetime.now(timezone.utc).isoformat()
            close_thread_record_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task.task_id,
                now=now_iso,
            )
            close_thread_delegation_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=task.task_id,
                now=now_iso,
            )
            close_thread_question_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                question_id=task.task_id,
                now=now_iso,
            )
        elif (
            team_id
            and is_delegated_subtask
            and task.state != previous_state
            and is_subtask_terminal_state(task.state)
        ):
            # Delegated subtask records finish in PARTIAL without adding PARTIAL
            # to TERMINALIZED_TASK_STATES (local root tasks keep PARTIAL runnable).
            now_iso = datetime.now(timezone.utc).isoformat()
            close_thread_delegation_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=task.task_id,
                now=now_iso,
            )
            close_thread_question_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                question_id=task.task_id,
                now=now_iso,
            )

    @staticmethod
    def _table_exists_on_conn(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
        return table_exists(conn, dialect, table_name)

    def clear_task_runtime(
        self,
        owner_agent_id: str,
        *,
        team_id: Optional[str] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        self._delete_task_runtime_rows(
            [owner_agent_id],
            "active task runtime",
            team_id=team_id,
            work_ledger_changes=work_ledger_changes,
        )

    def _team_custody_table_exists(self, conn: Any) -> bool:
        return self._table_exists_on_conn(conn, self._dialect, "team_services_task_custody")

    def _tasks_not_held_by_owner(
        self,
        conn: Any,
        *,
        team_id: str,
        owner_agent_id: str,
        task_ids: Sequence[str] | set[str] | frozenset[str],
        records: Optional[dict[tuple[str, str], str]] = None,
    ) -> tuple[str, ...]:
        """Return any ``task_ids`` whose ``team_services_task_custody`` row is not actively claimed by ``owner_agent_id``."""

        ids = sorted({str(tid) for tid in task_ids if tid})
        if not ids or not self._team_custody_table_exists(conn):
            return ()
        p = self._dialect.bind
        placeholders = ",".join(p for _ in ids)
        rows = conn.execute(
            f"""SELECT task_id, state, holder_agent_id, prior_holder_agent_id, stop_requested_at
                FROM team_services_task_custody
                WHERE team_id = {p}
                  AND task_id IN ({placeholders})
                  AND (state != {p} OR holder_agent_id IS NULL OR holder_agent_id != {p})""",
            (team_id, *ids, STATE_CLAIMED, owner_agent_id),
        ).fetchall()
        not_held: list[str] = []
        for row in rows:
            tid = str(row[0])
            if records is not None:
                custody_state = TeamCustodyGuardState(
                    state=str(row[1]),
                    holder_agent_id=None if row[2] is None else str(row[2]),
                    prior_holder_agent_id=None if row[3] is None else str(row[3]),
                    stop_requested=row[4] is not None,
                )
                task_prog_state, rec_term_state = _snapshot_terminal_states_from_records(records, tid)
                if allows_unarchived_terminal_recovery(
                    custody_state,
                    allowed_holders={owner_agent_id},
                    task_progress_state=task_prog_state,
                    record_terminal_state=rec_term_state,
                ):
                    continue
            not_held.append(tid)
        return tuple(sorted(not_held))

    def get_task_custody(self, team_id: str, task_ids: Sequence[str]) -> dict[str, TaskCustodyRow]:
        """Who holds each of these tasks in ``team_services_task_custody`` (A4)."""
        ids = sorted({str(task_id) for task_id in task_ids if task_id})
        if not ids:
            return {}
        found: dict[str, TaskCustodyRow] = {}
        with self._connect() as conn:
            if self._team_custody_table_exists(conn):
                p = self._dialect.bind
                placeholders = ",".join(p for _ in ids)
                rows = conn.execute(
                    f"""SELECT team_id, task_id, state, holder_agent_id, holder_agent_type,
                               COALESCE(claimed_at, created_at)
                        FROM team_services_task_custody
                        WHERE team_id = {p}
                          AND task_id IN ({placeholders})""",
                    (team_id, *ids),
                ).fetchall()
                for row in rows:
                    tid = str(row[1])
                    if str(row[2]) == STATE_CLAIMED and row[3] is not None:
                        found[tid] = TaskCustodyRow(
                            team_id=str(row[0]),
                            task_id=tid,
                            holder_agent_id=str(row[3]),
                            holder_named_agent_type=None if row[4] is None else str(row[4]),
                            claimed_at=str(row[5]),
                        )
        return found

    def get_team_custody_states(
        self, team_id: str, task_ids: Sequence[str]
    ) -> dict[str, TeamCustodyGuardState]:
        """Return ``task_id -> TeamCustodyGuardState`` from ``team_services_task_custody``."""

        ids = sorted({str(task_id) for task_id in task_ids if task_id})
        if not ids:
            return {}
        with self._connect() as conn:
            if not self._team_custody_table_exists(conn):
                return {}
            p = self._dialect.bind
            placeholders = ",".join(p for _ in ids)
            rows = conn.execute(
                f"""SELECT task_id, state, holder_agent_id, prior_holder_agent_id, stop_requested_at
                    FROM team_services_task_custody
                    WHERE team_id = {p}
                      AND task_id IN ({placeholders})""",
                (team_id, *ids),
            ).fetchall()
        return {
            str(row[0]): TeamCustodyGuardState(
                state=str(row[1]),
                holder_agent_id=None if row[2] is None else str(row[2]),
                prior_holder_agent_id=None if row[3] is None else str(row[3]),
                stop_requested=row[4] is not None,
            )
            for row in rows
        }

    def _read_team_custody_states(
        self, team_id: str, task_ids: Sequence[str]
    ) -> dict[str, tuple[str, Optional[str], Optional[str]]]:
        """Return ``task_id -> (state, holder_agent_id, schedule_id)`` for rows owned by ``team_services_task_custody``."""

        ids = sorted({str(task_id) for task_id in task_ids if task_id})
        if not ids:
            return {}
        with self._connect() as conn:
            if not self._team_custody_table_exists(conn):
                return {}
            p = self._dialect.bind
            placeholders = ",".join(p for _ in ids)
            rows = conn.execute(
                f"""SELECT task_id, state, holder_agent_id, schedule_id
                    FROM team_services_task_custody
                    WHERE team_id = {p}
                      AND task_id IN ({placeholders})""",
                (team_id, *ids),
            ).fetchall()
        return {
            str(row[0]): (
                str(row[1]),
                None if row[2] is None else str(row[2]),
                None if row[3] is None else str(row[3]),
            )
            for row in rows
        }

    def holds_local_scheduled_run(
        self,
        team_id: str,
        agent_id: str,
        *,
        schedule_id: Optional[str],
        root_task_id: Optional[str] = None,
    ) -> bool:
        """Whether ``agent_id`` holds an active local scheduled run in runtime state/custody (#227 F18, C02, F4)."""

        return bool(
            self.local_scheduled_run_task_ids(
                team_id,
                agent_id,
                schedule_id=schedule_id,
                root_task_id=root_task_id,
            )
        )

    def local_scheduled_run_task_ids(
        self,
        team_id: str,
        agent_id: str,
        *,
        schedule_id: Optional[str],
        root_task_id: Optional[str] = None,
    ) -> list[str]:
        """Return active local scheduled-run task ids held by ``agent_id`` in runtime state (C39)."""

        if not team_id or not agent_id:
            return []
        if root_task_id:
            with self._connect() as conn:
                if self._team_custody_table_exists(conn):
                    p = self._dialect.bind
                    owned_by_team_custody = (
                        conn.execute(
                            f"SELECT 1 FROM team_services_task_custody WHERE team_id = {p} AND task_id = {p}",
                            (team_id, root_task_id),
                        ).fetchone()
                        is not None
                    )
                    if owned_by_team_custody:
                        # F4 / F3: Tasks owned by team_services_task_custody are decided exclusively by
                        # TeamCustodyRepository.holds_root_task / holds_schedule_task (with person_ref and
                        # schedule_id matching); never fall back to local snapshots.
                        return []
        non_permit_root_task_id = (
            root_task_id
            if root_task_id and not is_schedule_permit_binding(str(root_task_id))
            else None
        )

        def _matches_root_task(
            tid_val: str,
            task_ctx_val: Any,
            gw_task_ctx_val: Any,
            expected_root_id: str,
        ) -> bool:
            if tid_val == expected_root_id:
                return True
            for ctx in (task_ctx_val, gw_task_ctx_val):
                if isinstance(ctx, dict):
                    bound = ctx.get("bound_to")
                    if isinstance(bound, dict) and bound.get("id") == expected_root_id:
                        return True
                    if ctx.get("task_context_id") == expected_root_id:
                        return True
            return False

        matched_ids: list[str] = []
        seen_ids: set[str] = set()
        terminal = {"completed", "partial", "failed", "cancelled", "rejected", "abandoned"}
        for snapshot in self.load_task_runtime_by_owner(agent_id):
            if snapshot.team_id != team_id:
                continue
            try:
                state = json.loads(snapshot.runtime_state_json)
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if not isinstance(state, dict):
                continue
            tasks = state.get("tasks")
            if isinstance(tasks, list):
                task_entries = [
                    (str(entry.get("task_id") or ""), entry)
                    for entry in tasks
                    if isinstance(entry, dict) and entry.get("task_id")
                ]
            elif isinstance(tasks, dict):
                task_entries = [
                    (str(tid), entry)
                    for tid, entry in tasks.items()
                    if isinstance(entry, dict) and tid
                ]
            else:
                continue
            delegated = set(state.get("subtask_to_parent_map", {}).keys()) if isinstance(
                state.get("subtask_to_parent_map"), dict
            ) else set()
            candidate_ids = [tid for tid, _ in task_entries if tid not in delegated]
            team_custody_states = self._read_team_custody_states(team_id, candidate_ids)
            for tid, entry in task_entries:
                if tid in delegated:
                    continue
                if bool(entry.get("awaiting_custody")):
                    continue
                task_state = str(entry.get("state") or "").lower()
                if task_state in terminal:
                    continue
                # F4: Skip tasks already owned by team_services_task_custody (authoritative custody
                # is checked directly against TeamCustodyRepository with person_ref and schedule_id).
                if tid in team_custody_states:
                    continue
                meta = entry.get("meta")
                meta_dict = meta if isinstance(meta, dict) else {}
                gw_ctx = meta_dict.get("gateway_context")
                gw_dict = gw_ctx if isinstance(gw_ctx, dict) else {}
                run_id = meta_dict.get("schedule_run_identity")
                task_ctx = meta_dict.get("task_context")
                gw_task_ctx = gw_dict.get("task_context")
                schedule_matched = False
                if schedule_id:
                    if gw_dict.get("schedule_id") == schedule_id or gw_dict.get("scheduled_job_id") == schedule_id:
                        schedule_matched = True
                    sched_run = gw_dict.get("schedule_run")
                    if isinstance(sched_run, dict):
                        permit = sched_run.get("permit")
                        if isinstance(permit, dict) and permit.get("schedule_id") == schedule_id:
                            schedule_matched = True
                    if isinstance(gw_task_ctx, dict) and gw_task_ctx.get("schedule_id") == schedule_id:
                        schedule_matched = True
                    if isinstance(run_id, dict) and run_id.get("schedule_id") == schedule_id:
                        schedule_matched = True
                    if isinstance(task_ctx, dict) and task_ctx.get("schedule_id") == schedule_id:
                        schedule_matched = True
                    if schedule_matched:
                        if non_permit_root_task_id is None or _matches_root_task(
                            tid, task_ctx, gw_task_ctx, non_permit_root_task_id
                        ):
                            if tid not in seen_ids:
                                seen_ids.add(tid)
                                matched_ids.append(tid)
                    continue
                if root_task_id and _matches_root_task(tid, task_ctx, gw_task_ctx, root_task_id):
                    if tid not in seen_ids:
                        seen_ids.add(tid)
                        matched_ids.append(tid)
        return matched_ids

    def get_task_runtime_team_id(self, owner_agent_id: str) -> Optional[str]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    f"""
                    SELECT team_id
                    FROM active_task_runtime
                    WHERE owner_agent_id = {self._dialect.bind}
                    """,
                    (owner_agent_id,),
                ).fetchone()
            return row[0] if row else None
        except Exception as exc:
            self._logger.error(f"Failed to load stored runtime team id for {owner_agent_id}: {exc}")
            return None

    def load_task_runtime_by_owner(self, owner_agent_id: str) -> List[TaskRuntimeSnapshotRow]:
        return self._load_task_runtime_rows(
            f"""
            SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at
            FROM active_task_runtime
            WHERE owner_agent_id = {self._dialect.bind}
            """,
            (owner_agent_id,),
        )


    def peek_task_runtime_by_role(
        self,
        team_id: str,
        owner_named_agent_type: str,
    ) -> List[TaskRuntimeSnapshotRow]:
        return self._load_task_runtime_rows(
            f"""
            SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at
            FROM active_task_runtime
            WHERE team_id = {self._dialect.bind} AND owner_named_agent_type = {self._dialect.bind}
            ORDER BY updated_at ASC
            """,
            (team_id, owner_named_agent_type),
        )

    def peek_task_runtime_by_team(self, team_id: str) -> List[TaskRuntimeSnapshotRow]:
        """Every agent's saved work in the team, read-only (stuck-task check, takeover).

        One unreadable snapshot is logged and skipped, so it cannot hide the rest.
        """
        return self._load_task_runtime_rows(
            f"""
            SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at
            FROM active_task_runtime
            WHERE team_id = {self._dialect.bind}
            ORDER BY updated_at ASC
            """,
            (team_id,),
            skip_unreadable=True,
        )

    def read_held_task_records(self, owner_agent_id: str, task_id: str) -> HeldTaskRecords:
        """The saved records of ``task_id`` in ``owner_agent_id``'s snapshot (``HeldTaskRecords``).

        Reads only that holder's rows of four sections by primary key, never another
        agent's snapshot or the whole of this one (team services read it per task,
        ``team_services.task_activity``). A record that does not parse is logged and left out.
        """

        p = self._dialect.bind
        placeholders = ", ".join(p for _ in _HELD_TASK_SECTIONS)
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT section, record_id, payload_json FROM active_task_runtime_records
                    WHERE owner_agent_id = {p}
                      AND ((section IN ({placeholders}) AND record_id = {p}) OR section = {p})""",
                (owner_agent_id, *_HELD_TASK_SECTIONS, task_id, _HELD_PAUSE_SECTION),
            ).fetchall()
        task: Optional[dict[str, Any]] = None
        queries: tuple[dict[str, Any], ...] = ()
        blocker: Optional[dict[str, Any]] = None
        pauses: list[dict[str, Any]] = []
        for row in rows:
            section, record_id = str(row[0]), str(row[1])
            try:
                payload = json.loads(row[2])
            except (TypeError, ValueError):
                self._logger.error(
                    "A saved task record could not be read. event=held_task_record_unreadable "
                    "owner_agent_id=%s section=%s record_id=%s",
                    owner_agent_id, section, record_id,
                )
                continue
            if section == "tasks" and isinstance(payload, dict):
                task = payload
            elif section == "task_queries" and isinstance(payload, list):
                queries = tuple(item for item in payload if isinstance(item, dict))
            elif section == "human_interaction_blockers" and isinstance(payload, dict):
                blocker = payload
            elif section == _HELD_PAUSE_SECTION and isinstance(payload, dict) and payload.get("task_id") == task_id:
                pauses.append(payload)
        return HeldTaskRecords(
            task=task,
            task_queries=queries,
            human_interaction_blocker=blocker,
            recoverable_pauses=tuple(pauses),
        )

    def _write_deferred_message(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        message_id: str,
        envelope_json: str,
        first: bool,
        expect_existing: bool,
        replay_admission: Optional[ReplayAdmission] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus:
        envelope = json.loads(envelope_json)
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)

                def _apply(tx_conn: Any) -> None:
                    messages = locked_deferred_messages_in_tx(tx_conn, self._dialect, owner_agent_id)
                    if messages is None and expect_existing:
                        raise RuntimeCustodyLost(owner_agent_id, CustodyStore.DEFERRED_MESSAGES)
                    if messages is None:
                        insert_deferred_messages_row_in_tx(
                            tx_conn,
                            self._dialect,
                            owner_agent_id=owner_agent_id,
                            owner_agent_name=owner_agent_name,
                            team_id=team_id,
                            owner_named_agent_type=owner_named_agent_type,
                            messages=[envelope],
                        )
                    elif all(deferred_message_id(item) != message_id for item in messages):
                        update_deferred_messages_row_in_tx(
                            tx_conn,
                            self._dialect,
                            owner_agent_id=owner_agent_id,
                            messages=[envelope, *messages] if first else [*messages, envelope],
                        )
                    if work_ledger_changes is not None and not work_ledger_changes.is_empty and team_id:
                        apply_work_ledger_changes_on_conn(
                            tx_conn,
                            self._dialect,
                            team_id=team_id,
                            owner_agent_id=owner_agent_id,
                            changes=work_ledger_changes,
                        )

                if replay_admission is not None:
                    status = admit_once(conn, self._dialect, replay_admission, _apply)
                    if status is not ReplayStatus.NEW:
                        return status
                else:
                    _apply(conn)
                conn.commit()
                return ReplayStatus.NEW
        except RuntimeCustodyLost as lost:
            self._log_custody_refused(lost)
            raise
        except Exception:
            self._logger.exception("Failed to persist a deferred message", extra={"owner_agent_id": owner_agent_id})
            raise

    def add_deferred_message(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        message_id: str,
        envelope_json: str,
        first: bool,
        expect_existing: bool,
    ) -> None:
        """Add one message to the owner's deferred row (at the front when ``first``).

        Writes change only the named messages, never the whole list from memory,
        so a message another save has just taken out (a hand-off) cannot come
        back. With ``expect_existing`` the row must still be this owner's.
        """
        self._write_deferred_message(
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            team_id=team_id,
            owner_named_agent_type=owner_named_agent_type,
            message_id=message_id,
            envelope_json=envelope_json,
            first=first,
            expect_existing=expect_existing,
        )

    def admit_protocol1_deferred_message(
        self,
        *,
        owner_agent_id: str,
        owner_agent_name: Optional[str],
        team_id: Optional[str],
        owner_named_agent_type: Optional[str],
        message_id: str,
        envelope_json: str,
        first: bool,
        expect_existing: bool,
        replay_admission: ReplayAdmission,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> ReplayStatus:
        """Atomically record a protocol 1 replay entry and persist a deferred message in one transaction (C03)."""

        return self._write_deferred_message(
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            team_id=team_id,
            owner_named_agent_type=owner_named_agent_type,
            message_id=message_id,
            envelope_json=envelope_json,
            first=first,
            expect_existing=expect_existing,
            replay_admission=replay_admission,
            work_ledger_changes=work_ledger_changes,
        )

    def remove_deferred_messages(
        self, *, owner_agent_id: str, message_ids: Sequence[str], expect_existing: bool,
    ) -> None:
        """Remove the named messages from the owner's deferred row; delete the row once it is empty."""
        drop = set(message_ids)
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                messages = locked_deferred_messages_in_tx(conn, self._dialect, owner_agent_id)
                if messages is None and expect_existing:
                    raise RuntimeCustodyLost(owner_agent_id, CustodyStore.DEFERRED_MESSAGES)
                if messages is not None:
                    remaining = [item for item in messages if deferred_message_id(item) not in drop]
                    if remaining:
                        update_deferred_messages_row_in_tx(
                            conn,
                            self._dialect,
                            owner_agent_id=owner_agent_id,
                            messages=remaining,
                        )
                    else:
                        delete_deferred_messages_row_in_tx(conn, self._dialect, owner_agent_id)
                conn.commit()
        except RuntimeCustodyLost as lost:
            self._log_custody_refused(lost)
            raise
        except Exception:
            self._logger.exception("Failed to remove deferred messages", extra={"owner_agent_id": owner_agent_id})
            raise

    def get_deferred_messages_team_id(self, owner_agent_id: str) -> Optional[str]:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    f"""
                    SELECT team_id
                    FROM agent_deferred_messages
                    WHERE owner_agent_id = {self._dialect.bind}
                    """,
                    (owner_agent_id,),
                ).fetchone()
            return row[0] if row else None
        except Exception as exc:
            self._logger.error(f"Failed to load deferred message team id for {owner_agent_id}: {exc}")
            return None

    def load_deferred_messages_by_owner(self, owner_agent_id: str) -> List[DeferredMessageSnapshotRow]:
        return self._load_deferred_message_rows(
            f"""
            SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at
            FROM agent_deferred_messages
            WHERE owner_agent_id = {self._dialect.bind}
            """,
            (owner_agent_id,),
        )


    def peek_deferred_messages_by_role(
        self,
        team_id: str,
        owner_named_agent_type: str,
    ) -> List[DeferredMessageSnapshotRow]:
        return self._load_deferred_message_rows(
            f"""
            SELECT owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at
            FROM agent_deferred_messages
            WHERE team_id = {self._dialect.bind} AND owner_named_agent_type = {self._dialect.bind}
            ORDER BY updated_at ASC
            """,
            (team_id, owner_named_agent_type),
        )

    def record_task_cancellations(
        self,
        *,
        team_id: str,
        root_task_id: str,
        task_ids: List[str],
        canonical_user_id: Optional[str],
        command_id: str,
        reason: str,
        cancelled_at: str,
    ) -> None:
        normalized_task_ids = [
            task_id for task_id in dict.fromkeys(task_ids) if str(task_id).strip()
        ]
        if not team_id or not root_task_id or not normalized_task_ids:
            raise ValueError(
                "Runtime cancellation requires team_id, root_task_id, and task_ids."
            )
        try:
            with self._connect() as conn:
                for task_id in normalized_task_ids:
                    conn.execute(
                        f"""
                        INSERT INTO runtime_task_cancellations
                            (team_id, task_id, root_task_id, canonical_user_id,
                             command_id, reason, cancelled_at)
                        VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                        ON CONFLICT(team_id, task_id) DO UPDATE SET
                            root_task_id = excluded.root_task_id,
                            canonical_user_id = excluded.canonical_user_id,
                            command_id = excluded.command_id,
                            reason = excluded.reason,
                            cancelled_at = excluded.cancelled_at
                        """,
                        (
                            team_id,
                            task_id,
                            root_task_id,
                            canonical_user_id,
                            command_id,
                            reason,
                            cancelled_at,
                        ),
                    )
                self._close_cancelled_requests(conn, team_id, normalized_task_ids)
                conn.commit()
        except Exception as exc:
            self._logger.error(
                "Failed to persist runtime cancellation root=%s team=%s: %s",
                root_task_id,
                team_id,
                exc,
            )
            raise

    def _close_cancelled_requests(self, conn: Any, team_id: str, task_ids: list[str]) -> None:
        """A persisted stop closes root requests even if recovery drops their task.

        Read identities from saved, team-scoped task records, never the command
        body. A stop of only a delegated task leaves its root request open.
        No snapshot row lock is taken: the request row itself serializes this
        closure with checked writes and concurrent terminal saves.
        """

        from custom_messages.enums import ProgressState

        p = self._dialect.bind
        placeholders = ", ".join([p] * len(task_ids))
        records = conn.execute(
            f"SELECT r.payload_json FROM active_task_runtime_records r "
            f"JOIN active_task_runtime a ON a.owner_agent_id=r.owner_agent_id "
            f"WHERE a.team_id={p} AND r.section={p} AND r.record_id IN ({placeholders}) "
            "ORDER BY r.record_id, r.owner_agent_id",
            (team_id, "tasks", *task_ids),
        ).fetchall()
        for row in records:
            task = TaskSnapshotRecord.model_validate_json(row[0])
            record_task_request_state(
                conn, self._dialect, team_id=team_id,
                task=task.model_copy(update={"state": ProgressState.CANCELLED}),
                now=datetime.now(timezone.utc),
                verifier=self._authority_verifier,
            )

    def list_task_cancellations_for_command(
        self, *, team_id: str, command_id: str
    ) -> List[RuntimeTaskCancellationRow]:
        """The restart barriers one stop command recorded, by task id (index ``..._command``)."""

        if not team_id or not command_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT team_id, task_id, root_task_id, canonical_user_id, command_id, reason, cancelled_at
                    FROM runtime_task_cancellations
                    WHERE team_id = {p} AND command_id = {p}
                    ORDER BY root_task_id, task_id""",
                (team_id, command_id),
            ).fetchall()
        return [
            RuntimeTaskCancellationRow(
                team_id=row[0],
                task_id=row[1],
                root_task_id=row[2],
                canonical_user_id=row[3],
                command_id=row[4],
                reason=row[5],
                cancelled_at=row[6],
            )
            for row in rows
        ]

    def get_task_cancellation(
        self,
        *,
        team_id: str,
        task_id: str,
    ) -> Optional[RuntimeTaskCancellationRow]:
        if not team_id or not task_id:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    f"""
                    SELECT team_id, task_id, root_task_id, canonical_user_id,
                           command_id, reason, cancelled_at
                    FROM runtime_task_cancellations
                    WHERE team_id = {self._dialect.bind} AND task_id = {self._dialect.bind}
                    """,
                    (team_id, task_id),
                ).fetchone()
            if row is None:
                return None
            return RuntimeTaskCancellationRow(
                team_id=row[0],
                task_id=row[1],
                root_task_id=row[2],
                canonical_user_id=row[3],
                command_id=row[4],
                reason=row[5],
                cancelled_at=row[6],
            )
        except Exception as exc:
            self._logger.error(
                "Failed to load runtime cancellation task=%s team=%s: %s",
                task_id,
                team_id,
                exc,
            )
            raise


    def _load_task_runtime_rows(
        self, query: str, params: tuple, *, skip_unreadable: bool = False
    ) -> List[TaskRuntimeSnapshotRow]:
        try:
            with self._connect() as conn:
                return self._read_task_rows(conn, query, params, skip_unreadable=skip_unreadable)
        except Exception:
            self._logger.exception("Failed to load active runtime rows")
            raise

    def _read_task_rows(
        self, conn: Any, owner_query: str, params: Any, *, skip_unreadable: bool = False
    ) -> List[TaskRuntimeSnapshotRow]:
        # One statement observes the header and its records at the same database
        # snapshot, including PostgreSQL's default READ COMMITTED isolation.
        rows = conn.execute(f"""WITH owners AS ({owner_query})
            SELECT o.owner_agent_id, o.owner_agent_name, o.team_id, o.owner_named_agent_type,
                   o.runtime_state_json, o.updated_at, r.section, r.record_id, r.payload_json
              FROM owners o LEFT JOIN active_task_runtime_records r ON o.owner_agent_id = r.owner_agent_id
             ORDER BY o.updated_at, o.owner_agent_id, r.section, r.record_id""", params).fetchall()
        owners: dict[str, tuple[Any, dict[tuple[str, str], str]]] = {}
        for row in rows:
            _, records = owners.setdefault(row[0], (row, {}))
            if row[6] is not None:
                records[(row[6], row[7])] = row[8]
        snapshots = []
        for row, records in owners.values():
            try:
                payload = assemble_snapshot(row[4], records)
            except ValueError:
                self._logger.error(
                    "event=runtime_snapshot_unreadable owner_agent_id=%s team_id=%s named_agent_type=%s",
                    row[0], row[2], row[3],
                )
                if skip_unreadable:
                    continue
                raise
            snapshots.append(TaskRuntimeSnapshotRow(
                owner_agent_id=row[0], owner_agent_name=row[1], team_id=row[2],
                owner_named_agent_type=row[3], runtime_state_json=payload, updated_at=row[5],
            ))
        return snapshots

    def _load_deferred_message_rows(
        self,
        query: str,
        params: tuple,
    ) -> List[DeferredMessageSnapshotRow]:
        try:
            with self._connect() as conn:
                rows = conn.execute(query, params).fetchall()
            return [
                DeferredMessageSnapshotRow(
                    owner_agent_id=row[0],
                    owner_agent_name=row[1],
                    team_id=row[2],
                    owner_named_agent_type=row[3],
                    messages_json=row[4],
                    updated_at=row[5],
                )
                for row in rows
            ]
        except Exception as exc:
            self._logger.error(f"Failed to load deferred message rows: {exc}")
            raise

    def _delete_task_runtime_rows(
        self,
        owner_agent_ids: List[str],
        description: str,
        *,
        team_id: Optional[str] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        unique_owner_ids = [owner_id for owner_id in dict.fromkeys(owner_agent_ids) if owner_id]
        if not unique_owner_ids:
            return
        try:
            with self._connect() as conn:
                self._begin_recovery(conn)
                placeholders = ",".join(self._dialect.bind for _ in unique_owner_ids)
                locked = conn.execute(
                    f"SELECT owner_agent_id, team_id FROM active_task_runtime WHERE owner_agent_id IN ({placeholders}) ORDER BY owner_agent_id{self._recovery_lock_clause}",
                    sorted(unique_owner_ids),
                ).fetchall()
                resolved_team_id = team_id or next(
                    (str(r[1]) for r in locked if len(r) > 1 and r[1]), None
                )
                self._delete_task_runtime_rows_with_connection(conn, unique_owner_ids)
                if work_ledger_changes is not None and not work_ledger_changes.is_empty:
                    if resolved_team_id and len(unique_owner_ids) == 1:
                        # Apply final-task ledger changes (e.g. R labels, explicit handed_back
                        # closures, ledger.fact events) BEFORE blanket open-row closure.
                        apply_work_ledger_changes_on_conn(
                            conn,
                            self._dialect,
                            team_id=resolved_team_id,
                            owner_agent_id=unique_owner_ids[0],
                            changes=work_ledger_changes,
                        )
                    else:
                        self._logger.warning(
                            "Dropped work_ledger_changes during clear_task_runtime because team_id was missing "
                            "or multiple owners were cleared together. "
                            "event=work_ledger_clear_changes_dropped owners=%s team_id=%s",
                            unique_owner_ids,
                            resolved_team_id or "-",
                        )
                delete_thread_records_for_owners_on_conn(conn, self._dialect, unique_owner_ids)
                delete_work_ledger_for_owners_on_conn(conn, self._dialect, unique_owner_ids)
                conn.commit()
        except Exception:
            self._logger.exception("Failed to delete runtime state", extra={"state_kind": description})
            raise

    @staticmethod
    def _delete_task_runtime_rows_with_connection(conn: Any, owner_agent_ids: List[str]) -> None:
        unique_owner_ids = [owner_id for owner_id in dict.fromkeys(owner_agent_ids) if owner_id]
        if not unique_owner_ids:
            return
        placeholders = ",".join([f"{conn.dialect.bind}"] * len(unique_owner_ids))
        conn.execute(f"DELETE FROM active_task_runtime_records WHERE owner_agent_id IN ({placeholders})", unique_owner_ids)
        conn.execute(
            f"DELETE FROM active_task_runtime WHERE owner_agent_id IN ({placeholders})",
            unique_owner_ids,
        )

    def _connect_durable(self) -> Any:
        return self._connect()

    @staticmethod
    def _row_to_stable_identity(row: Sequence[Any]) -> StableAgentIdentityRow:
        return StableAgentIdentityRow(
            team_id=str(row[0]),
            agent_id=str(row[1]),
            identity_slot=str(row[2]),
            host_runtime=str(row[3]),
            named_agent_type=str(row[4]),
            role=str(row[5]),
            status=str(row[6]),
            created_at=str(row[7]),
            updated_at=str(row[8]),
            retired_at=str(row[9]) if row[9] is not None else None,
        )

    def get_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
    ) -> Optional[StableAgentIdentityRow]:
        b = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
        return None if row is None else self._row_to_stable_identity(row)

    def get_stable_agent_identity_by_agent_id(
        self,
        *,
        team_id: str,
        agent_id: str,
    ) -> Optional[StableAgentIdentityRow]:
        b = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND agent_id = {b}
                """,
                (team_id, agent_id),
            ).fetchone()
        return None if row is None else self._row_to_stable_identity(row)

    def list_stable_agent_identities(
        self,
        *,
        team_id: str,
        status: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]:
        b = self._dialect.bind
        query = (
            "SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type, "
            "role, status, created_at, updated_at, retired_at "
            f"FROM agent_stable_identities WHERE team_id = {b}"
        )
        params: list[Any] = [team_id]
        if status is not None:
            query += f" AND status = {b}"
            params.append(status)
        query += " ORDER BY identity_slot ASC, created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_stable_identity(r) for r in rows]

    def claim_or_get_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        host_runtime: str,
        named_agent_type: str,
        role: str,
        candidate_agent_id: str,
        now: Optional[str] = None,
    ) -> StableAgentIdentityRow:
        """Atomically persist ``candidate_agent_id`` once for ``identity_slot`` or return the existing active row."""

        ts = now or datetime.now(timezone.utc).isoformat()
        b = self._dialect.bind
        with self._connect_durable() as conn:
            self._begin_recovery(conn)
            existing = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                {self._recovery_lock_clause}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return self._row_to_stable_identity(existing)
            conn.execute(
                f"""
                INSERT INTO agent_stable_identities (
                    team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                    role, status, created_at, updated_at, retired_at
                )
                VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, NULL)
                ON CONFLICT (team_id, identity_slot) WHERE status = 'active' DO NOTHING
                """,
                (
                    team_id,
                    candidate_agent_id,
                    identity_slot,
                    host_runtime,
                    named_agent_type,
                    role,
                    STABLE_IDENTITY_ACTIVE,
                    ts,
                    ts,
                ),
            )
            winner = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
            conn.commit()
        if winner is not None:
            return self._row_to_stable_identity(winner)
        return StableAgentIdentityRow(
            team_id=team_id,
            agent_id=candidate_agent_id,
            identity_slot=identity_slot,
            host_runtime=host_runtime,
            named_agent_type=named_agent_type,
            role=role,
            status=STABLE_IDENTITY_ACTIVE,
            created_at=ts,
            updated_at=ts,
            retired_at=None,
        )

    def reassign_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        host_runtime: str,
        named_agent_type: str,
        role: str,
        new_agent_id: str,
        now: Optional[str] = None,
    ) -> tuple[Optional[StableAgentIdentityRow], StableAgentIdentityRow]:
        """Atomically retire the active row for ``identity_slot`` and store ``new_agent_id`` (C01)."""

        ts = now or datetime.now(timezone.utc).isoformat()
        b = self._dialect.bind
        with self._connect_durable() as conn:
            self._begin_recovery(conn)
            existing = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                {self._recovery_lock_clause}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
            retired_row: Optional[StableAgentIdentityRow] = None
            if existing is not None:
                prev = self._row_to_stable_identity(existing)
                if prev.agent_id == new_agent_id:
                    conn.commit()
                    return None, prev
                conn.execute(
                    f"""
                    UPDATE agent_stable_identities
                    SET status = {b}, updated_at = {b}, retired_at = {b}
                    WHERE team_id = {b} AND agent_id = {b} AND status = {b}
                    """,
                    (
                        STABLE_IDENTITY_RETIRED,
                        ts,
                        ts,
                        team_id,
                        prev.agent_id,
                        STABLE_IDENTITY_ACTIVE,
                    ),
                )
                retired_row = StableAgentIdentityRow(
                    team_id=prev.team_id,
                    agent_id=prev.agent_id,
                    identity_slot=prev.identity_slot,
                    host_runtime=prev.host_runtime,
                    named_agent_type=prev.named_agent_type,
                    role=prev.role,
                    status=STABLE_IDENTITY_RETIRED,
                    created_at=prev.created_at,
                    updated_at=ts,
                    retired_at=ts,
                )
            conn.execute(
                f"""
                INSERT INTO agent_stable_identities (
                    team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                    role, status, created_at, updated_at, retired_at
                )
                VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, NULL)
                ON CONFLICT (team_id, identity_slot) WHERE status = 'active' DO NOTHING
                """,
                (
                    team_id,
                    new_agent_id,
                    identity_slot,
                    host_runtime,
                    named_agent_type,
                    role,
                    STABLE_IDENTITY_ACTIVE,
                    ts,
                    ts,
                ),
            )
            active = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
            conn.commit()
        if active is not None:
            return retired_row, self._row_to_stable_identity(active)
        new_row = StableAgentIdentityRow(
            team_id=team_id,
            agent_id=new_agent_id,
            identity_slot=identity_slot,
            host_runtime=host_runtime,
            named_agent_type=named_agent_type,
            role=role,
            status=STABLE_IDENTITY_ACTIVE,
            created_at=ts,
            updated_at=ts,
            retired_at=None,
        )
        return retired_row, new_row

    def retire_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        now: Optional[str] = None,
    ) -> Optional[StableAgentIdentityRow]:
        """Mark the active stable identity for ``identity_slot`` retired."""

        ts = now or datetime.now(timezone.utc).isoformat()
        b = self._dialect.bind
        with self._connect_durable() as conn:
            self._begin_recovery(conn)
            existing = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND identity_slot = {b} AND status = {b}
                {self._recovery_lock_clause}
                """,
                (team_id, identity_slot, STABLE_IDENTITY_ACTIVE),
            ).fetchone()
            if existing is None:
                conn.commit()
                return None
            prev = self._row_to_stable_identity(existing)
            conn.execute(
                f"""
                UPDATE agent_stable_identities
                SET status = {b}, updated_at = {b}, retired_at = {b}
                WHERE team_id = {b} AND agent_id = {b} AND status = {b}
                """,
                (STABLE_IDENTITY_RETIRED, ts, ts, team_id, prev.agent_id, STABLE_IDENTITY_ACTIVE),
            )
            conn.commit()
        return StableAgentIdentityRow(
            team_id=prev.team_id,
            agent_id=prev.agent_id,
            identity_slot=prev.identity_slot,
            host_runtime=prev.host_runtime,
            named_agent_type=prev.named_agent_type,
            role=prev.role,
            status=STABLE_IDENTITY_RETIRED,
            created_at=prev.created_at,
            updated_at=ts,
            retired_at=ts,
        )

    def retire_unconfigured_stable_agent_identities(
        self,
        *,
        team_id: str,
        active_slots: Sequence[str],
        role: str = "worker",
        now: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]:
        """Retire active stable identities of ``role`` whose slots are no longer configured (C10)."""

        ts = now or datetime.now(timezone.utc).isoformat()
        keep = set(active_slots)
        b = self._dialect.bind
        retired: List[StableAgentIdentityRow] = []
        with self._connect_durable() as conn:
            self._begin_recovery(conn)
            rows = conn.execute(
                f"""
                SELECT team_id, agent_id, identity_slot, host_runtime, named_agent_type,
                       role, status, created_at, updated_at, retired_at
                FROM agent_stable_identities
                WHERE team_id = {b} AND role = {b} AND status = {b}
                ORDER BY identity_slot ASC
                {self._recovery_lock_clause}
                """,
                (team_id, role, STABLE_IDENTITY_ACTIVE),
            ).fetchall()
            for raw in rows:
                prev = self._row_to_stable_identity(raw)
                if prev.identity_slot in keep:
                    continue
                conn.execute(
                    f"""
                    UPDATE agent_stable_identities
                    SET status = {b}, updated_at = {b}, retired_at = {b}
                    WHERE team_id = {b} AND agent_id = {b} AND status = {b}
                    """,
                    (STABLE_IDENTITY_RETIRED, ts, ts, team_id, prev.agent_id, STABLE_IDENTITY_ACTIVE),
                )
                retired.append(
                    StableAgentIdentityRow(
                        team_id=prev.team_id,
                        agent_id=prev.agent_id,
                        identity_slot=prev.identity_slot,
                        host_runtime=prev.host_runtime,
                        named_agent_type=prev.named_agent_type,
                        role=prev.role,
                        status=STABLE_IDENTITY_RETIRED,
                        created_at=prev.created_at,
                        updated_at=ts,
                        retired_at=ts,
                    )
                )
            conn.commit()
        return retired

    # -- Per-task thread records (11A.1, C01) ------------------------------------------

    def get_task_thread_record(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
    ) -> Optional[TaskThreadRecordRow]:
        with self._connect() as conn:
            return get_thread_record_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
            )

    def set_task_thread_root_request_ref(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        root_request_ref_json: str,
        now: Optional[str] = None,
    ) -> bool:
        with self._connect() as conn:
            conn.begin_write()
            updated = set_thread_record_root_request_ref_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                root_request_ref_json=root_request_ref_json,
                now=now,
            )
            conn.commit()
            return updated

    def list_task_thread_records(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadRecordRow]:
        with self._connect() as conn:
            return list_thread_records_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                status=status,
            )

    def get_task_thread_delegation_by_child(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        child_task_id: str,
    ) -> Optional[TaskThreadDelegationRow]:
        with self._connect() as conn:
            return get_thread_delegation_by_child_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=child_task_id,
            )

    def list_task_thread_delegations(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        parent_task_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadDelegationRow]:
        with self._connect() as conn:
            return list_thread_delegations_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                parent_task_id=parent_task_id,
                status=status,
            )

    def get_task_thread_question(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        question_id: str,
    ) -> Optional[TaskThreadQuestionRow]:
        with self._connect() as conn:
            return get_thread_question_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                question_id=question_id,
            )

    def get_task_thread_routing_context(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        question_id: Optional[str] = None,
    ) -> ThreadRoutingContext:
        with self._connect() as conn:
            return get_thread_routing_context_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                question_id=question_id,
            )

    def list_task_thread_questions(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadQuestionRow]:
        with self._connect() as conn:
            return list_thread_questions_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                status=status,
            )

    # -- Durable WorkLedger operations (11A.7, 11A.8) ---------------------------------

    def apply_work_ledger_changes(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        changes: WorkLedgerChanges,
        durable: bool = False,
    ) -> WorkLedgerApplyResult:
        """Apply ``WorkLedgerChanges`` atomically; ``durable=True`` commits with synchronous=FULL."""

        if changes.is_empty:
            return WorkLedgerApplyResult()
        connect = self._connect_durable if durable else self._connect
        with connect() as conn:
            self._begin_recovery(conn)
            result = apply_work_ledger_changes_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                changes=changes,
            )
            conn.commit()
            return result

    def allocate_work_ledger_progress_sequence(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        custody_token: int,
        emitted_at: Optional[str] = None,
        bump_sequence: bool = True,
        durable: bool = True,
    ) -> int:
        """Atomically allocate the single durable holder message sequence for ``task_id`` (C25, C29)."""

        connect = self._connect_durable if durable else self._connect
        with connect() as conn:
            self._begin_recovery(conn)
            seq = allocate_work_ledger_progress_sequence_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                custody_token=custody_token,
                emitted_at=emitted_at,
                bump_sequence=bump_sequence,
            )
            conn.commit()
            return seq

    def get_work_ledger_task(
        self, *, team_id: str, owner_agent_id: str, task_id: str
    ) -> Optional[WorkLedgerTaskRow]:
        with self._connect() as conn:
            return get_ledger_task_on_conn(
                conn, self._dialect, team_id=team_id, owner_agent_id=owner_agent_id, task_id=task_id
            )

    def get_work_ledger_task_by_number(
        self, *, team_id: str, owner_agent_id: str, task_number: int
    ) -> Optional[WorkLedgerTaskRow]:
        with self._connect() as conn:
            return get_ledger_task_by_number_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_number=task_number,
            )

    def list_work_ledger_tasks(
        self, *, team_id: str, owner_agent_id: str, open_only: bool = False
    ) -> list[WorkLedgerTaskRow]:
        with self._connect() as conn:
            return list_ledger_tasks_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                open_only=open_only,
            )

    def list_work_ledger_tasks_for_person(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: str,
        completed_since_utc: Optional[str] = None,
        limit: int = 12,
    ) -> list[WorkLedgerTaskRow]:
        with self._connect() as conn:
            return list_ledger_tasks_for_person_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                person_ref=person_ref,
                completed_since_utc=completed_since_utc,
                limit=limit,
            )

    def list_work_ledger_subtask_labels_for_person(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: str,
        completed_since_utc: Optional[str] = None,
        limit: int = 12,
    ) -> list[PersonSubtaskLedgerRecord]:
        with self._connect() as conn:
            return list_ledger_subtask_labels_for_person_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                person_ref=person_ref,
                completed_since_utc=completed_since_utc,
                limit=limit,
            )

    def open_scheduled_run_problem_ids(
        self,
        *,
        team_id: str,
        schedule_ids: Sequence[str],
    ) -> frozenset[str]:
        with self._connect() as conn:
            return ScheduledRunProblems.open_problem_schedule_ids_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                schedule_ids=schedule_ids,
            )

    def list_work_ledger_visible_task_ids(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: Optional[str],
        root_task_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> frozenset[str]:
        with self._connect() as conn:
            return list_visible_ledger_task_ids_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                person_ref=person_ref,
                root_task_id=root_task_id,
                task_id=task_id,
            )

    def get_work_ledger_label(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        label_kind: str,
        label_number: int,
    ) -> Optional[WorkLedgerLabelRow]:
        with self._connect() as conn:
            return get_ledger_label_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                label_number=label_number,
            )

    def get_work_ledger_label_by_record_id(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        label_kind: str,
        record_id: str,
        task_id: Optional[str] = None,
    ) -> Optional[WorkLedgerLabelRow]:
        with self._connect() as conn:
            return get_ledger_label_by_record_id_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                label_kind=label_kind,
                record_id=record_id,
                task_id=task_id,
            )

    def get_work_ledger_label_by_idempotency(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        label_kind: str,
        idempotency_key: str,
    ) -> Optional[WorkLedgerLabelRow]:
        with self._connect() as conn:
            return get_ledger_label_by_idempotency_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                idempotency_key=idempotency_key,
            )

    def list_work_ledger_labels(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        label_kind: Optional[str] = None,
        open_only: bool = False,
        include_closed_with_pending_wakes: bool = False,
    ) -> list[WorkLedgerLabelRow]:
        with self._connect() as conn:
            return list_ledger_labels_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                label_kind=label_kind,
                open_only=open_only,
                include_closed_with_pending_wakes=include_closed_with_pending_wakes,
            )

    def list_work_ledger_waits(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: Optional[str] = None,
        open_only: bool = False,
    ) -> list[WorkLedgerWaitRow]:
        with self._connect() as conn:
            return list_ledger_waits_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                task_id=task_id,
                open_only=open_only,
            )

    def get_work_ledger_event_by_id(
        self, *, team_id: str, owner_agent_id: str, event_id: str
    ) -> Optional[WorkLedgerEventRow]:
        with self._connect() as conn:
            return get_ledger_event_by_id_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                event_id=event_id,
            )

    def list_work_ledger_events_since(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        after_seq: int = 0,
        limit: int = 50,
    ) -> list[WorkLedgerEventRow]:
        with self._connect() as conn:
            return list_ledger_events_since_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                after_seq=after_seq,
                limit=limit,
            )

    def query_work_ledger_events_since(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        after_seq: int = 0,
        limit: int = 50,
        newest_first: bool = False,
        filter_scope: bool = False,
        person_ref: Optional[str] = None,
        is_team_lead: bool = False,
        current_root_task_id: Optional[str] = None,
        current_task_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> ScopedLedgerEventsPage:
        with self._connect() as conn:
            return query_scoped_ledger_events_on_conn(
                conn,
                self._dialect,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                after_seq=after_seq,
                limit=limit,
                newest_first=newest_first,
                filter_scope=filter_scope,
                person_ref=person_ref,
                is_team_lead=is_team_lead,
                current_root_task_id=current_root_task_id,
                current_task_id=current_task_id,
                task_id=task_id,
            )


class SqliteRuntimeStateRepository(SqliteRepositoryMixin, _RelationalRuntimeStateRepository):
    """SQLite lifecycle and database-specific operations."""

    # An agent's task runtime is written many times per task and acted on
    # outside the agent only through what it sends, so in an agent process
    # its commits are flushed before each send (storage.sqlite_connection,
    # "Flushing before sending").
    _sqlite_defer_flush = True

    def __init__(
        self,
        db_path: str,
        logger: Optional[logging.Logger] = None,
        *,
        authority_verifier: Any = None,
    ):
        self._authority_verifier = authority_verifier
        super().__init__(db_path, logger=logger)

    def _connect_durable(self) -> sqlite3.Connection:
        # Stable agent identities are rare writes that must be durable on disk
        # immediately (synchronous=FULL) before any session or recovery runs.
        return connect_sqlite(self._db_path, logger=self._logger, defer_flush=False)

    def _begin_recovery(self, conn: sqlite3.Connection | PostgresConnection) -> None:
        conn.execute("BEGIN IMMEDIATE")


class PostgresRuntimeStateRepository(PostgresRepositoryMixin, _RelationalRuntimeStateRepository):
    """Postgres implementation for runtime snapshot persistence."""

    _recovery_lock_clause = " FOR UPDATE"

    def _begin_recovery(self, conn: sqlite3.Connection | PostgresConnection) -> None:
        # psycopg starts a transaction on the locking SELECT. Ordered row locks
        # serialize overlapping source sets without relying on SQLite syntax.
        pass

    def __init__(
        self,
        dsn: str,
        logger: Optional[logging.Logger] = None,
        *,
        authority_verifier: Any = None,
    ):
        self._authority_verifier = authority_verifier
        super().__init__(dsn, logger=logger)


def create_runtime_state_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
    authority_verifier: Any = None,
) -> RuntimeStateRepository:
    return create_backend_repository(
        storage_settings,
        repository_name="RuntimeStateRepository",
        sqlite_cls=SqliteRuntimeStateRepository,
        postgres_cls=PostgresRuntimeStateRepository,
        logger=logger,
        authority_verifier=authority_verifier,
    )


def delete_retired_owner_snapshot_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    owner_agent_id: str,
    team_id: str,
    delete_records: bool,
) -> int:
    """Delete an archived owner's ``active_task_runtime`` (and optional record) rows inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers must already hold ``LOCK TABLE ... IN EXCLUSIVE MODE``
    (or equivalent row locks) on ``active_task_runtime`` (and
    ``active_task_runtime_records`` when ``delete_records`` is True) and
    acquire no extra advisory lock here.
    """

    bind = dialect.bind
    if delete_records:
        conn.execute(
            f"DELETE FROM active_task_runtime_records WHERE owner_agent_id = {bind}",
            (owner_agent_id,),
        )
    deleted = conn.execute(
        f"DELETE FROM active_task_runtime WHERE owner_agent_id = {bind} AND team_id = {bind}",
        (owner_agent_id, team_id),
    )
    return int(deleted.rowcount or 0)
