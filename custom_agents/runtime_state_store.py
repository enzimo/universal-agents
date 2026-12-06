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
from storage.backends import STORAGE_BACKEND_SQLITE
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
        thread_record: Optional[TaskThreadRecordRow] = None,
        thread_delegation: Optional[TaskThreadDelegationRow] = None,
        thread_question: Optional[TaskThreadQuestionRow] = None,
        delete_thread_task_id: Optional[str] = None,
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
            thread_record=thread_record,
            thread_delegation=thread_delegation,
            thread_question=thread_question,
            delete_thread_task_id=delete_thread_task_id,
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
        thread_record: Optional[TaskThreadRecordRow] = None,
    ) -> ReplayStatus:
        """Atomically record a protocol 1 replay entry, runtime snapshot, and optional thread record."""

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
            thread_record=thread_record,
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
    ) -> None:
        self._repository.save_task_runtime_task(
            owner_agent_id=owner_agent_id, task=task, task_plan_links=task_plan_links,
            task_objective_links=task_objective_links, plan_objective_links=plan_objective_links,
            deferred_message_id=deferred_message_id,
            terminalization_record=terminalization_record,
        )

    def clear_task_runtime(self, owner_agent_id: str) -> None:
        self._repository.clear_task_runtime(owner_agent_id)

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

    def upsert_task_thread_record(self, row: TaskThreadRecordRow) -> None:
        self._repository.upsert_task_thread_record(row)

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

    def close_task_thread_record(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
        now: Optional[str] = None,
    ) -> bool:
        return self._repository.close_task_thread_record(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
            now=now,
        )

    def delete_task_thread_record(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        task_id: str,
    ) -> None:
        self._repository.delete_task_thread_record(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            task_id=task_id,
        )

    def upsert_task_thread_delegation(self, row: TaskThreadDelegationRow) -> None:
        self._repository.upsert_task_thread_delegation(row)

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

    def update_task_thread_delegation_holder(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        child_task_id: str,
        holder_agent_id: Optional[str],
        now: Optional[str] = None,
    ) -> bool:
        return self._repository.update_task_thread_delegation_holder(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            child_task_id=child_task_id,
            holder_agent_id=holder_agent_id,
            now=now,
        )

    def close_task_thread_delegation(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        child_task_id: str,
        now: Optional[str] = None,
    ) -> bool:
        return self._repository.close_task_thread_delegation(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            child_task_id=child_task_id,
            now=now,
        )

    def upsert_task_thread_question(self, row: TaskThreadQuestionRow) -> None:
        self._repository.upsert_task_thread_question(row)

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

    def close_task_thread_question(
        self,
        *,
        team_id: str,
        owner_agent_id: str,
        question_id: str,
        now: Optional[str] = None,
    ) -> bool:
        return self._repository.close_task_thread_question(
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            question_id=question_id,
            now=now,
        )
