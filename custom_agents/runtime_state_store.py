"""Runtime-facing wrapper around the storage-backed runtime snapshot repository."""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence
from custom_messages.contracts.runtime_snapshot_v3 import (
    TaskSnapshotRecord,
    TaskTerminalizationRecord,
)
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1

from default_values import STORAGE_DEFAULTS
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import (
    DeferredMessageSnapshotRow,
    RuntimeTaskCancellationRow,
    StableAgentIdentityRow,
    TaskRuntimeSnapshotRow,
    TeamCustodyGuardState,
    create_runtime_state_repository,
)
from storage.task_custody_repository import TaskCustodyRow
from storage.thread_record_sql import (
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
    ThreadRecordChanges,
    ThreadRoutingContext,
)
from storage.work_ledger_sql import (
    PersonSubtaskLedgerRecord,
    WorkLedgerApplyResult,
    WorkLedgerChanges,
    WorkLedgerEventRow,
    WorkLedgerLabelRow,
    WorkLedgerTaskRow,
    WorkLedgerWaitRow,
)


class RuntimeStateStore:
    """Runtime-facing live snapshot store backed by the selected repository."""

    def __init__(
        self,
        db_path: str = STORAGE_DEFAULTS.task_history_db_path.value,
        logger: logging.Logger = None,
        storage_settings: Optional[StorageSettings] = None,
        authority_verifier: Any = None,
    ):
        self._db_path = storage_settings.sqlite_path if storage_settings and storage_settings.sqlite_path else db_path
        self._logger = logger or logging.getLogger(__name__)
        self._storage_settings = storage_settings or resolve_storage_settings(
            {"backend": STORAGE_DEFAULTS.backend.value, STORAGE_BACKEND_SQLITE: {"path": db_path}}
        )
        self._repository = create_runtime_state_repository(
            self._storage_settings,
            logger=self._logger,
            authority_verifier=authority_verifier,
        )

    def set_authority_verifier(self, verifier: Any) -> None:
        """Bind an explicit ``AuthorityTokenVerifier`` on the underlying runtime state repository."""

        setter = getattr(self._repository, "set_authority_verifier", None)
        if callable(setter):
            setter(verifier)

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
    ) -> None:
        self._repository.save_task_runtime(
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

        return self._repository.admit_protocol1_task_runtime(
            owner_agent_id=owner_agent_id,
            owner_agent_name=owner_agent_name,
            team_id=team_id,
            owner_named_agent_type=owner_named_agent_type,
            runtime_state_json=runtime_state_json,
            expect_existing=expect_existing,
            replay_admission=replay_admission,
            schedule_admission=schedule_admission,
            deferred_message_id=deferred_message_id,
            consume_deferred_message=consume_deferred_message,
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

        return self._repository.commit_protocol1_replay_with_thread_changes(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            replay_admission=replay_admission,
            thread_changes=thread_changes,
            work_ledger_changes=work_ledger_changes,
        )

    def get_task_custody(self, team_id: str, task_ids: Sequence[str]) -> dict[str, TaskCustodyRow]:
        return self._repository.get_task_custody(team_id, task_ids)

    def get_team_custody_states(
        self, team_id: str, task_ids: Sequence[str]
    ) -> dict[str, TeamCustodyGuardState]:
        return self._repository.get_team_custody_states(team_id, task_ids)

    def holds_local_scheduled_run(
        self,
        team_id: str,
        agent_id: str,
        *,
        schedule_id: Optional[str],
        root_task_id: Optional[str] = None,
    ) -> bool:
        return self._repository.holds_local_scheduled_run(
            team_id,
            agent_id,
            schedule_id=schedule_id,
            root_task_id=root_task_id,
        )

    def save_task_runtime_task(
        self, *, owner_agent_id: str, task: TaskSnapshotRecord,
        task_plan_links: dict[str, str], task_objective_links: dict[str, str],
        plan_objective_links: dict[str, str],
        deferred_message_id: Optional[str] = None,
        terminalization_record: Optional[TaskTerminalizationRecord] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        self._repository.save_task_runtime_task(
            owner_agent_id=owner_agent_id, task=task, task_plan_links=task_plan_links,
            task_objective_links=task_objective_links, plan_objective_links=plan_objective_links,
            deferred_message_id=deferred_message_id,
            terminalization_record=terminalization_record,
            work_ledger_changes=work_ledger_changes,
        )

    def clear_task_runtime(
        self,
        owner_agent_id: str,
        *,
        team_id: Optional[str] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
    ) -> None:
        self._repository.clear_task_runtime(
            owner_agent_id,
            team_id=team_id,
            work_ledger_changes=work_ledger_changes,
        )

    def commit_task_runtime_recovery(
        self, *, sources: Sequence[TaskRuntimeSnapshotRow], replacement: TaskRuntimeSnapshotRow,
    ) -> None:
        self._repository.commit_task_runtime_recovery(sources=sources, replacement=replacement)

    def commit_incremental_task_adoption(
        self,
        *,
        source: TaskRuntimeSnapshotRow,
        remaining_source: Optional[TaskRuntimeSnapshotRow],
        replacement: Optional[TaskRuntimeSnapshotRow],
        adopted_task_ids: Sequence[str],
        expect_replacement_existing: bool,
    ) -> None:
        self._repository.commit_incremental_task_adoption(
            source=source,
            remaining_source=remaining_source,
            replacement=replacement,
            adopted_task_ids=adopted_task_ids,
            expect_replacement_existing=expect_replacement_existing,
        )

    def commit_deferred_messages_recovery(
        self, *, sources: Sequence[DeferredMessageSnapshotRow], replacement: DeferredMessageSnapshotRow,
    ) -> None:
        self._repository.commit_deferred_messages_recovery(sources=sources, replacement=replacement)

    def get_task_runtime_team_id(self, owner_agent_id: str) -> Optional[str]:
        return self._repository.get_task_runtime_team_id(owner_agent_id)

    def load_task_runtime_by_owner(self, owner_agent_id: str) -> List[TaskRuntimeSnapshotRow]:
        return self._repository.load_task_runtime_by_owner(owner_agent_id)


    def peek_task_runtime_by_role(
        self,
        team_id: str,
        owner_named_agent_type: str,
    ) -> List[TaskRuntimeSnapshotRow]:
        return self._repository.peek_task_runtime_by_role(team_id, owner_named_agent_type)

    def peek_task_runtime_by_team(self, team_id: str) -> List[TaskRuntimeSnapshotRow]:
        return self._repository.peek_task_runtime_by_team(team_id)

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
        self._repository.add_deferred_message(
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
        """Atomically record a protocol 1 replay entry and persist a deferred message (C03, C41)."""

        return self._repository.admit_protocol1_deferred_message(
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
        self._repository.remove_deferred_messages(
            owner_agent_id=owner_agent_id, message_ids=message_ids, expect_existing=expect_existing,
        )

    def get_deferred_messages_team_id(self, owner_agent_id: str) -> Optional[str]:
        return self._repository.get_deferred_messages_team_id(owner_agent_id)

    def load_deferred_messages_by_owner(self, owner_agent_id: str) -> List[DeferredMessageSnapshotRow]:
        return self._repository.load_deferred_messages_by_owner(owner_agent_id)


    def peek_deferred_messages_by_role(
        self,
        team_id: str,
        owner_named_agent_type: str,
    ) -> List[DeferredMessageSnapshotRow]:
        return self._repository.peek_deferred_messages_by_role(team_id, owner_named_agent_type)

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
        self._repository.record_task_cancellations(
            team_id=team_id,
            root_task_id=root_task_id,
            task_ids=task_ids,
            canonical_user_id=canonical_user_id,
            command_id=command_id,
            reason=reason,
            cancelled_at=cancelled_at,
        )

    def get_task_cancellation(
        self,
        *,
        team_id: str,
        task_id: str,
    ) -> Optional[RuntimeTaskCancellationRow]:
        return self._repository.get_task_cancellation(
            team_id=team_id,
            task_id=task_id,
        )

    def get_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
    ) -> Optional[StableAgentIdentityRow]:
        return self._repository.get_stable_agent_identity(
            team_id=team_id,
            identity_slot=identity_slot,
        )

    def get_stable_agent_identity_by_agent_id(
        self,
        *,
        team_id: str,
        agent_id: str,
    ) -> Optional[StableAgentIdentityRow]:
        return self._repository.get_stable_agent_identity_by_agent_id(
            team_id=team_id,
            agent_id=agent_id,
        )

    def list_stable_agent_identities(
        self,
        *,
        team_id: str,
        status: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]:
        return self._repository.list_stable_agent_identities(
            team_id=team_id,
            status=status,
        )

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
        return self._repository.claim_or_get_stable_agent_identity(
            team_id=team_id,
            identity_slot=identity_slot,
            host_runtime=host_runtime,
            named_agent_type=named_agent_type,
            role=role,
            candidate_agent_id=candidate_agent_id,
            now=now,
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
        return self._repository.reassign_stable_agent_identity(
            team_id=team_id,
            identity_slot=identity_slot,
            host_runtime=host_runtime,
            named_agent_type=named_agent_type,
            role=role,
            new_agent_id=new_agent_id,
            now=now,
        )

    def retire_stable_agent_identity(
        self,
        *,
        team_id: str,
        identity_slot: str,
        now: Optional[str] = None,
    ) -> Optional[StableAgentIdentityRow]:
        return self._repository.retire_stable_agent_identity(
            team_id=team_id,
            identity_slot=identity_slot,
            now=now,
        )

    def retire_unconfigured_stable_agent_identities(
        self,
        *,
        team_id: str,
        active_slots: Sequence[str],
        role: str = "worker",
        now: Optional[str] = None,
    ) -> List[StableAgentIdentityRow]:
        return self._repository.retire_unconfigured_stable_agent_identities(
            team_id=team_id,
            active_slots=active_slots,
            role=role,
            now=now,
        )

    def get_task_thread_record(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
    ) -> Optional[TaskThreadRecordRow]:
        return self._repository.get_task_thread_record(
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
        return self._repository.set_task_thread_root_request_ref(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
            root_request_ref_json=root_request_ref_json,
            now=now,
        )

    def list_task_thread_records(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        status: Optional[str] = None,
    ) -> List[TaskThreadRecordRow]:
        return self._repository.list_task_thread_records(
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
        return self._repository.get_task_thread_delegation_by_child(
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
        return self._repository.list_task_thread_delegations(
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
        return self._repository.get_task_thread_question(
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
        return self._repository.get_task_thread_routing_context(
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
        return self._repository.list_task_thread_questions(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
            status=status,
        )

    def apply_work_ledger_changes(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        changes: WorkLedgerChanges,
        durable: bool = False,
    ) -> WorkLedgerApplyResult:
        return self._repository.apply_work_ledger_changes(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            changes=changes,
            durable=durable,
        )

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
        return self._repository.allocate_work_ledger_progress_sequence(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
            custody_token=custody_token,
            emitted_at=emitted_at,
            bump_sequence=bump_sequence,
            durable=durable,
        )

    def get_work_ledger_task(
        self, *, team_id: str, owner_agent_id: str, task_id: str
    ) -> Optional[WorkLedgerTaskRow]:
        return self._repository.get_work_ledger_task(
            team_id=team_id, owner_agent_id=owner_agent_id, task_id=task_id
        )

    def get_work_ledger_task_by_number(
        self, *, team_id: str, owner_agent_id: str, task_number: int
    ) -> Optional[WorkLedgerTaskRow]:
        return self._repository.get_work_ledger_task_by_number(
            team_id=team_id, owner_agent_id=owner_agent_id, task_number=task_number
        )

    def list_work_ledger_tasks(
        self, *, team_id: str, owner_agent_id: str, open_only: bool = False
    ) -> List[WorkLedgerTaskRow]:
        return self._repository.list_work_ledger_tasks(
            team_id=team_id, owner_agent_id=owner_agent_id, open_only=open_only
        )

    def list_work_ledger_tasks_for_person(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        person_ref: str,
        completed_since_utc: str,
        limit: int = 8,
    ) -> List[WorkLedgerTaskRow]:
        return self._repository.list_work_ledger_tasks_for_person(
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
        completed_since_utc: str,
        limit: int = 8,
    ) -> List[PersonSubtaskLedgerRecord]:
        return self._repository.list_work_ledger_subtask_labels_for_person(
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
        return self._repository.open_scheduled_run_problem_ids(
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
        return self._repository.list_work_ledger_visible_task_ids(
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
        return self._repository.get_work_ledger_label(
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
        return self._repository.get_work_ledger_label_by_record_id(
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
        return self._repository.get_work_ledger_label_by_idempotency(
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
    ) -> List[WorkLedgerLabelRow]:
        return self._repository.list_work_ledger_labels(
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
    ) -> List[WorkLedgerWaitRow]:
        return self._repository.list_work_ledger_waits(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
            open_only=open_only,
        )

    def get_work_ledger_event_by_id(
        self, *, team_id: str, owner_agent_id: str, event_id: str
    ) -> Optional[WorkLedgerEventRow]:
        return self._repository.get_work_ledger_event_by_id(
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
    ) -> List[WorkLedgerEventRow]:
        return self._repository.list_work_ledger_events_since(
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
    ) -> Any:
        return self._repository.query_work_ledger_events_since(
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
