"""Runtime snapshot export and restore coordination for TaskManager."""

from __future__ import annotations

from collections import deque
from custom_agents.runtime_snapshot_codec import (
    ALREADY_FINISHED,
    FINISHED_BY_ANOTHER_AGENT,
    HELD_BY_ANOTHER_AGENT,
    NOT_IN_ADOPTION_BATCH,
    LeftOutDelegation,
    SnapshotSource,
    capture_runtime_snapshot,
    capture_task,
    extract_remaining_snapshot,
    merge_adopted_workflow_state,
    restore_snapshot_state,
    shallow_clone_workflow_state,
)
from custom_messages.contracts.runtime_snapshot_v3 import (
    TERMINALIZED_TASK_STATES,
    TaskSnapshotRecord,
    decode_runtime_snapshot,
)

from custom_agents.task_manager_ports import RuntimeSnapshotCoordinatorOperations
from custom_agents.task_runtime_state import (
    ExecutionRuntimeState,
    ObjectiveRuntimeState,
    PlanRuntimeState,
    RuntimeOwnerIdentity,
    TaskRuntimeState,
    WorkflowRuntimeState,
    forget_task_records,
)
import logging
from custom_agents.deferred_message_runtime import DeferredHandoff, pending_deferred_handoff
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost, RuntimeRecoveryConflict
from storage.runtime_state_repository import (
    RuntimeStateRepository,
    allows_unarchived_terminal_recovery,
)
from storage.thread_record_sql import ThreadRecordChanges
from storage.work_ledger_sql import WorkLedgerChanges
from custom_messages.enums import ProgressState, TaskActivityStage, TaskActivityType

import json
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1

from custom_agents.runtime_state_store import TaskRuntimeSnapshotRow
from storage.team_custody_repository import (
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    TERMINAL_CUSTODY_STATES,
)


def _keep_terminal_despite_cancellation_tombstone(
    item: TaskSnapshotRecord, source: SnapshotSource
) -> bool:
    """Keep unarchived terminal tasks across restore/adoption even when a cancellation tombstone exists (F1)."""
    if item.state not in TERMINALIZED_TASK_STATES:
        return False
    rec = source.snapshot.terminalization_records.get(item.task_id)
    if rec is not None and rec.terminal_state == item.state:
        return True
    return item.task_id not in source.snapshot.subtask_to_parent_map


def _needs_unnotified_failed_custody(info: Any, terminalization_records: Any) -> bool:
    """Whether a restored ``FAILED`` task still needs Protocol 1 custody to notify its requester."""
    if getattr(info, "state", None) != ProgressState.FAILED:
        return False
    if not isinstance(terminalization_records, dict):
        return False
    record = terminalization_records.get(info.task.task_id)
    return bool(
        record is not None
        and record.terminal_state == ProgressState.FAILED
        and not record.requester_notified
        and getattr(getattr(info, "meta", None), "is_response_requested", False)
    )




class RuntimeSnapshotCoordinator:
    """Persist and restore TaskManager active-runtime snapshots.

    It remembers whether this owner holds a saved row (``_holds_custody``)
    and which tasks that row held (``_saved_task_ids``): after its first save
    or an adopted recovery it holds one, after it clears its row it does not.
    A save made while holding one must find the row; when it is gone another
    agent took the work over (``RuntimeCustodyLost``). The coordinator then
    drops every task from memory in the same task-lane operation, so nothing
    here can run or save them again, and tells the custody listener
    (``custom_agents.custody_loss``) which tasks were taken over: only those in
    the last saved row. A task added by the refused save itself was never
    saved here; its caller rolls the admission back and its delivery is
    retried as a new one.
    """

    def __init__(
        self,
        *,
        operations: RuntimeSnapshotCoordinatorOperations,
        execution_state: ExecutionRuntimeState,
        identity: RuntimeOwnerIdentity,
        objective_state: ObjectiveRuntimeState,
        plan_state: PlanRuntimeState,
        task_state: TaskRuntimeState,
        logger: logging.Logger,
        runtime_state_store: RuntimeStateRepository,
    ) -> None:
        self.operations = operations
        self.execution_state = execution_state
        self.identity = identity
        self.objective_state = objective_state
        self.plan_state = plan_state
        self.task_state = task_state
        self._logger = logger
        self.runtime_state_store = runtime_state_store
        self.state = WorkflowRuntimeState(
            task_state, plan_state, objective_state, execution_state
        )
        self._holds_custody = False
        self._saved_task_ids: frozenset[str] = frozenset()
        self._custody_lost_listener: Optional[Callable[[tuple[str, ...]], None]] = None

    def set_custody_lost_listener(self, listener: Optional[Callable[[tuple[str, ...]], None]]) -> None:
        """Called with the released task ids when a save finds the work taken over."""
        self._custody_lost_listener = listener

    def _release_lost_custody(self, lost: RuntimeCustodyLost) -> frozenset[str]:
        """Forget lost work in memory: either specific moved tasks (C39) or the whole row.

        Returns the set of dropped task ids (including subtasks of moved tasks).
        """
        if lost.lost_task_ids:
            drop_tree: set[str] = set(lost.lost_task_ids)
            changed = True
            while changed:
                changed = False
                for child, parent in list(self.task_state.subtask_to_parent_map.items()):
                    if parent in drop_tree and child not in drop_tree:
                        drop_tree.add(child)
                        changed = True
            released = tuple(sorted(tid for tid in drop_tree if tid in self.task_state.tasks))
            for tid in released:
                forget_task_records(self.state, tid)
                self.task_state.tasks.pop(tid, None)
                parent_id: Optional[str] = self.task_state.subtask_to_parent_map.pop(tid, None)
                if parent_id and parent_id in self.task_state.task_to_subtask_list:
                    self.task_state.task_to_subtask_list[parent_id] = [
                        sub for sub in self.task_state.task_to_subtask_list[parent_id] if sub.task.task_id != tid
                    ]
                self.task_state.task_to_subtask_list.pop(tid, None)
                self.task_state.waiting_top_level_task_ids.discard(tid)
                if self.task_state.current_in_progress_task_id == tid:
                    self.task_state.current_in_progress_task_id = None
                if tid in self.task_state.task_queue:
                    self.task_state.task_queue = deque(q for q in self.task_state.task_queue if q != tid)
            if self.operations.clear_waiting_activity_state is not None:
                self.operations.clear_waiting_activity_state(drop_tree)
            self._saved_task_ids = frozenset(self.task_state.tasks)
            if not self.task_state.tasks:
                self._holds_custody = False
            notify_ids = released or tuple(sorted(lost.lost_task_ids))
            self._logger.warning(
                "Another agent holds custody of moved task(s); dropped only those task(s) from memory without "
                "saving or replying (C39). event=runtime_custody_lost owner_agent_id=%s store=%s "
                "task_ids=%s remaining_task_ids=%s partial=True",
                lost.owner_agent_id,
                lost.store.value,
                list(notify_ids),
                sorted(self.task_state.tasks),
            )
            if self._custody_lost_listener is not None:
                try:
                    self._custody_lost_listener(notify_ids)
                except Exception:
                    self._logger.exception(
                        "Could not tell the agent about released work. event=custody_listener_failed "
                        "owner_agent_id=%s store=%s",
                        lost.owner_agent_id,
                        lost.store.value,
                    )
            return frozenset(drop_tree)

        released = tuple(sorted(self._saved_task_ids))
        never_saved = sorted(set(self.task_state.tasks) - self._saved_task_ids)
        self.state.restore(
            WorkflowRuntimeState(
                TaskRuntimeState(), PlanRuntimeState(), ObjectiveRuntimeState(), ExecutionRuntimeState()
            )
        )
        self._holds_custody = False
        self._saved_task_ids = frozenset()
        if self.operations.clear_waiting_activity_state is not None:
            self.operations.clear_waiting_activity_state(None)
        self._logger.warning(
            "Another agent took this agent's saved work over; dropped it from memory without "
            "saving or replying. event=runtime_custody_lost owner_agent_id=%s store=%s task_ids=%s "
            "unsaved_task_ids=%s",
            lost.owner_agent_id,
            lost.store.value,
            list(released),
            never_saved,
        )
        if self._custody_lost_listener is not None:
            try:
                self._custody_lost_listener(released)
            except Exception:
                # The refusal itself must still reach the caller; the work is already released.
                self._logger.exception(
                    "Could not tell the agent about released work. event=custody_listener_failed "
                    "owner_agent_id=%s store=%s",
                    lost.owner_agent_id,
                    lost.store.value,
                )
        return frozenset(released)

    def _export_runtime_state(self) -> Dict[str, Any]:
        return capture_runtime_snapshot(
            self.state,
            plans_enabled=self.operations.plans_enabled(),
            objectives_enabled=self.operations.objectives_enabled(),
            logger=self._logger,
        ).model_dump(mode="json")

    def _persist_runtime_state(
        self, *, schedule_admission: "ScheduleOccurrenceV1 | None" = None,
        deferred_admission_task_id: Optional[str] = None,
        replay_admission: Optional[ReplayAdmission] = None,
        task_id: Optional[str] = None,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
        admission_intent_text: Optional[str] = None,
        admission_deadline_at: Optional[str] = None,
        admission_deadline_rule: Optional[str] = None,
    ) -> Optional[ReplayStatus]:
        owner_agent_id = self.identity.owner_agent_id
        if not owner_agent_id:
            if schedule_admission is not None:
                raise ValueError("Schedule admission requires durable runtime identity")
            if replay_admission is not None:
                raise ValueError("Protocol 1 replay admission requires durable runtime identity")
            return None

        # Every save checks the dispatch's exact message. Only the request's
        # explicit admission can remove it before the whole handler finishes.
        handoff = pending_deferred_handoff()
        try:
            if handoff is not None and isinstance(handoff.failure, RuntimeCustodyLost):
                raise handoff.failure
            return self._write_runtime_state(
                owner_agent_id,
                schedule_admission,
                handoff,
                deferred_admission_task_id,
                replay_admission=replay_admission,
                thread_changes=thread_changes,
                work_ledger_changes=work_ledger_changes,
                admission_intent_text=admission_intent_text,
            )
        except RuntimeCustodyLost as lost:
            if lost.store is CustodyStore.TASK_RUNTIME and lost.lost_task_ids:
                dropped_tree = self._release_lost_custody(lost)
                # C45 (Probe V): Retry the save once for the remaining unmoved tasks after
                # dropping ONLY the moved tasks, and raise RuntimeCustodyLost only when the
                # operation had no target task_id or targeted one of the moved tasks!
                if task_id is not None and task_id not in dropped_tree:
                    try:
                        return self._write_runtime_state(
                            owner_agent_id,
                            schedule_admission,
                            handoff,
                            deferred_admission_task_id,
                            replay_admission=replay_admission,
                            thread_changes=thread_changes,
                            work_ledger_changes=work_ledger_changes,
                            admission_intent_text=admission_intent_text,
                        )
                    except Exception as retry_error:
                        self._note_failed_save(retry_error, handoff)
                        raise
                if handoff is not None:
                    handoff.failure = lost
                raise
            self._note_failed_save(lost, handoff)
            raise
        except Exception as error:
            self._note_failed_save(error, handoff)
            raise

    def _write_runtime_state(
        self, owner_agent_id: str, schedule_admission: "ScheduleOccurrenceV1 | None",
        handoff: Optional[DeferredHandoff], deferred_admission_task_id: Optional[str],
        *,
        replay_admission: Optional[ReplayAdmission] = None,
        thread_changes: Optional[ThreadRecordChanges] = None,
        work_ledger_changes: Optional[WorkLedgerChanges] = None,
        admission_intent_text: Optional[str] = None,
        admission_deadline_at: Optional[str] = None,
        admission_deadline_rule: Optional[str] = None,
    ) -> Optional[ReplayStatus]:
        if not self.task_state.tasks:
            if work_ledger_changes is not None and not work_ledger_changes.is_empty:
                self.runtime_state_store.clear_task_runtime(
                    owner_agent_id,
                    team_id=self.identity.team_id,
                    work_ledger_changes=work_ledger_changes,
                )
            else:
                self.runtime_state_store.clear_task_runtime(owner_agent_id)
            self._holds_custody = False
            self._saved_task_ids = frozenset()
            return None
        consume_message = (
            handoff is not None and deferred_admission_task_id is not None
            and deferred_admission_task_id == handoff.admission_task_id
        )
        effective_ledger_changes = work_ledger_changes
        if (
            effective_ledger_changes is None
            and deferred_admission_task_id is not None
            and deferred_admission_task_id in self.task_state.tasks
            and deferred_admission_task_id not in self._saved_task_ids
        ):
            from custom_agents.work_ledger import build_admission_work_ledger_changes

            admitted_info = self.task_state.tasks[deferred_admission_task_id]
            parent_root_task_id = self._resolve_parent_root_task_id(admitted_info)
            effective_ledger_changes = build_admission_work_ledger_changes(
                admitted_info,
                thread_changes=thread_changes,
                parent_root_task_id=parent_root_task_id,
                intent_text=admission_intent_text,
                deadline_at=admission_deadline_at,
                deadline_rule=admission_deadline_rule,
            )
        extra_kwargs: dict[str, Any] = {}
        if schedule_admission is not None:
            extra_kwargs["schedule_admission"] = schedule_admission
        if thread_changes is not None and not thread_changes.is_empty():
            extra_kwargs["thread_changes"] = thread_changes
        if effective_ledger_changes is not None and not effective_ledger_changes.is_empty:
            extra_kwargs["work_ledger_changes"] = effective_ledger_changes
        if replay_admission is not None:
            status: ReplayStatus = self.runtime_state_store.admit_protocol1_task_runtime(
                owner_agent_id=owner_agent_id,
                owner_agent_name=self.identity.owner_agent_name,
                team_id=self.identity.team_id,
                owner_named_agent_type=self.identity.owner_named_agent_type,
                runtime_state_json=json.dumps(self._export_runtime_state()),
                expect_existing=self._holds_custody,
                replay_admission=replay_admission,
                deferred_message_id=None if handoff is None else handoff.message_id,
                consume_deferred_message=consume_message,
                **extra_kwargs,
            )
            if status is not ReplayStatus.NEW:
                return status
        else:
            self.runtime_state_store.save_task_runtime(
                owner_agent_id=owner_agent_id,
                owner_agent_name=self.identity.owner_agent_name,
                team_id=self.identity.team_id,
                owner_named_agent_type=self.identity.owner_named_agent_type,
                runtime_state_json=json.dumps(self._export_runtime_state()),
                expect_existing=self._holds_custody,
                deferred_message_id=None if handoff is None else handoff.message_id,
                consume_deferred_message=consume_message,
                **extra_kwargs,
            )
        self._holds_custody = True
        self._saved_task_ids = frozenset(self.task_state.tasks)
        if handoff is not None and consume_message:
            handoff.committed = True
        return ReplayStatus.NEW if replay_admission is not None else None

    def _resolve_parent_root_task_id(self, task_info: Any) -> Optional[str]:
        """Resolve a child/recovery task's root_task_id from its parent chain or parent WorkLedger row (C15)."""

        task = getattr(task_info, "task", None)
        task_id = str(getattr(task, "task_id", "") or "").strip()
        parent_id = (
            self.task_state.subtask_to_parent_map.get(task_id)
            or getattr(task, "parent_task_id", None)
        )
        if not parent_id:
            return None
        visited: set[str] = {task_id}
        curr_id: Optional[str] = str(parent_id).strip()
        last_ancestor: Optional[str] = curr_id
        while curr_id and curr_id not in visited:
            visited.add(curr_id)
            last_ancestor = curr_id
            parent_info = self.task_state.tasks.get(curr_id)
            if parent_info is not None:
                p1_root = getattr(parent_info, "protocol1_root_task_id", None)
                if isinstance(p1_root, str) and p1_root.strip():
                    return p1_root.strip()
            if self.identity.team_id and self.identity.owner_agent_id:
                get_task = getattr(self.runtime_state_store, "get_work_ledger_task", None)
                if callable(get_task):
                    parent_row = get_task(
                        team_id=self.identity.team_id,
                        owner_agent_id=self.identity.owner_agent_id,
                        task_id=curr_id,
                    )
                    if parent_row is not None and parent_row.root_task_id:
                        return str(parent_row.root_task_id)
            next_parent = self.task_state.subtask_to_parent_map.get(curr_id)
            if not next_parent and parent_info is not None:
                next_parent = getattr(getattr(parent_info, "task", None), "parent_task_id", None)
            curr_id = str(next_parent).strip() if next_parent else None
        return last_ancestor

    def _note_failed_save(self, error: Exception, handoff: Optional[DeferredHandoff]) -> None:
        if handoff is not None:
            handoff.failure = error
        if not isinstance(error, RuntimeCustodyLost):
            self._logger.error(f"Failed to persist active runtime state: {error}")
        elif error.store is CustodyStore.TASK_RUNTIME:
            self._release_lost_custody(error)
        # A refused deferred row leaves this agent's task row and tasks alone;
        # the inbox drops its messages (deferred_message_runtime).

    def persist_task_history(self, task_id: str) -> bool:
        """Save this task's mutation; raises ``RuntimeCustodyLost`` if another agent took the row."""
        if not self.identity.owner_agent_id:
            return True
        handoff = pending_deferred_handoff()
        try:
            if handoff is not None and isinstance(handoff.failure, RuntimeCustodyLost):
                raise handoff.failure
            task_info = self.task_state.tasks[task_id]
            terminalization_record = self.execution_state.terminalization_records.get(task_id)
            if (
                terminalization_record is not None
                and task_info.state != terminalization_record.terminal_state
            ):
                self._logger.warning(
                    "Skipped terminalization record during task history save whose task is not in its recorded terminal state. "
                    "event=terminalization_record_state_mismatch phase=persist_task_history task_id=%s record_state=%s task_state=%s",
                    task_id,
                    terminalization_record.terminal_state.value,
                    task_info.state.value,
                    extra={
                        "event": "terminalization_record_state_mismatch",
                        "phase": "persist_task_history",
                        "task_id": task_id,
                        "record_state": terminalization_record.terminal_state.value,
                        "task_state": task_info.state.value,
                    },
                )
                terminalization_record = None
            self.runtime_state_store.save_task_runtime_task(
                owner_agent_id=self.identity.owner_agent_id,
                task=capture_task(task_info),
                task_plan_links=self.plan_state.task_to_plan_id if self.operations.plans_enabled() else {},
                task_objective_links=self.objective_state.task_to_objective_id if self.operations.objectives_enabled() else {},
                plan_objective_links=self.objective_state.plan_to_objective_id if self.operations.objectives_enabled() else {},
                deferred_message_id=None if handoff is None else handoff.message_id,
                terminalization_record=terminalization_record,
            )
            return True
        except RuntimeCustodyLost as lost:
            if handoff is not None:
                handoff.failure = lost
            if lost.store is CustodyStore.DEFERRED_MESSAGES:
                # The task row is still ours; only this message was transferred.
                raise
            if self._holds_custody:
                self._release_lost_custody(lost)
                raise
        # Never saved: the task was not admitted durably, so nothing was taken
        # over. Raised outside the handler so no custody loss travels with it.
        self._logger.error(
            "A task history write came before this agent ever saved the task. "
            "event=task_history_before_admission owner_agent_id=%s task_id=%s",
            self.identity.owner_agent_id,
            task_id,
        )
        raise RuntimeRecoveryConflict("Task history requires existing durable task custody")

    def get_stored_runtime_team_id(self) -> Optional[str]:
        if not self.identity.owner_agent_id:
            return None
        return self.runtime_state_store.get_task_runtime_team_id(self.identity.owner_agent_id)



    def _restore_runtime_rows(self, rows: List[TaskRuntimeSnapshotRow]) -> Optional[Dict[str, Any]]:
        if not rows:
            return None
        if not self.identity.owner_agent_id:
            self._logger.warning("Cannot restore runtime state before owner identity is configured.")
            return None
        rows = list(rows)
        if self.identity.owner_agent_id not in {row.owner_agent_id for row in rows}:
            rows.extend(self.runtime_state_store.load_task_runtime_by_owner(self.identity.owner_agent_id))
        previous_state = self.state.checkpoint()
        committed = False
        left_out: list[LeftOutDelegation] = []
        try:
            sources = [SnapshotSource(row.owner_agent_id, row.updated_at, decode_runtime_snapshot(row.runtime_state_json)) for row in rows]
            source_owner_by_task: dict[str, str] = {}
            for src in sources:
                for item in src.snapshot.tasks:
                    if item.task_id not in src.snapshot.subtask_to_parent_map:
                        source_owner_by_task[item.task_id] = src.owner_agent_id
            cancelled = {
                item.task_id for source in sources for item in source.snapshot.tasks
                if self.operations.is_execution_cancelled(item.task_id)
                and not _keep_terminal_despite_cancellation_tombstone(item, source)
            }
            restored = restore_snapshot_state(
                sources, cancelled=cancelled, plans_enabled=self.operations.plans_enabled(),
                objectives_enabled=self.operations.objectives_enabled(), logger=self._logger,
                taken_elsewhere=self._taken_by_other_agents(sources, {row.owner_agent_id for row in rows}),
                left_out_delegations=left_out,
            )
            self.state.restore(restored)
            self.runtime_state_store.commit_task_runtime_recovery(
                sources=rows,
                replacement=TaskRuntimeSnapshotRow(
                    owner_agent_id=self.identity.owner_agent_id,
                    owner_agent_name=self.identity.owner_agent_name,
                    team_id=self.identity.team_id,
                    owner_named_agent_type=self.identity.owner_named_agent_type,
                    runtime_state_json=json.dumps(self._export_runtime_state()), updated_at=None,
                ),
            )
            committed = True
            self._holds_custody = True
            self._saved_task_ids = frozenset(self.task_state.tasks)
            self._reconcile_restored_plans()
            self._persist_runtime_state()
            self._logger.info("Restored %s active tasks for %s", len(restored.task_state.tasks), self.identity.owner_agent_id)
            taken_over_from_owner = {
                task_id: source_owner_by_task[task_id]
                for task_id, info in restored.task_state.tasks.items()
                if task_id not in restored.task_state.subtask_to_parent_map
                and task_id in source_owner_by_task
                and source_owner_by_task[task_id] != self.identity.owner_agent_id
                and (
                    info.state.value not in {"completed", "failed", "cancelled", "abandoned"}
                    or _needs_unnotified_failed_custody(
                        info, restored.execution_state.terminalization_records
                    )
                )
            }
            return {
                "stored_team_id": rows[0].team_id,
                "task_count": len(restored.task_state.tasks),
                "source_owner_agent_ids": [row.owner_agent_id for row in rows],
                "top_level_task_ids": sorted(task_id for task_id, info in restored.task_state.tasks.items() if info.task.parent_task_id is None),
                "taken_over_from_owner": taken_over_from_owner,
                # Their workers are told to stop after recovery (orphaned_subtasks).
                "left_out_delegations": left_out,
            }
        except Exception:
            if not committed:
                self.state.restore(previous_state)
            self._logger.exception(
                "Active runtime restoration did not finish",
                extra={"event": "runtime_restore_failed", "owner_agent_id": self.identity.owner_agent_id,
                       "custody_committed": committed},
            )
            raise

    def _taken_by_other_agents(self, sources: List[SnapshotSource], source_owner_ids: set[str]) -> dict[str, str]:
        """Saved tasks another agent of the team holds, or any agent finished; recovery must not adopt them.

        Another agent took the task over after this snapshot's owner stopped
        (``custom_agents.task_custody``), and runs or ran it; adopting the
        saved copy as well ran it twice (2026-10-17). A task in the team's
        finished-task archive is finished whoever archived it, the snapshot's
        own owner included (it stopped between archiving and saving); the
        recovery transaction refuses it too (``task_custody_repository``), so
        this read keeps a second read from conflicting again (2026-10-18).
        Returns task id -> reason.
        """
        team_id = self.identity.team_id
        if not team_id:
            return {}
        executed = sorted({
            item.task_id for source in sources for item in source.snapshot.tasks
            if item.task_id not in source.snapshot.subtask_to_parent_map
        })
        pending_takeover_holder: dict[str, str] = {}
        snapshot_terminal_states: dict[str, tuple[ProgressState, Optional[ProgressState]]] = {}
        for source in sources:
            records_map = source.snapshot.terminalization_records
            for item in source.snapshot.tasks:
                if item.task_id in source.snapshot.subtask_to_parent_map:
                    continue
                rec = records_map.get(item.task_id)
                snapshot_terminal_states[item.task_id] = (
                    item.state,
                    rec.terminal_state if rec is not None else None,
                )
                if item.awaiting_custody and item.takeover_from_agent_id:
                    pending_takeover_holder[item.task_id] = item.takeover_from_agent_id
        allowed = source_owner_ids | {self.identity.owner_agent_id}
        taken: dict[str, str] = {}
        for task_id, custody_state in self.runtime_state_store.get_team_custody_states(
            team_id, executed
        ).items():
            task_allowed = allowed | (
                {pending_takeover_holder[task_id]} if task_id in pending_takeover_holder else set()
            )
            if (
                custody_state.state == STATE_CLAIMED
                and custody_state.holder_agent_id is not None
                and custody_state.holder_agent_id not in task_allowed
            ):
                taken[task_id] = HELD_BY_ANOTHER_AGENT
            elif custody_state.state == STATE_HANDED_BACK:
                taken[task_id] = HELD_BY_ANOTHER_AGENT
            elif custody_state.stop_requested or custody_state.state in TERMINAL_CUSTODY_STATES:
                task_prog_state, rec_term_state = snapshot_terminal_states.get(task_id, (None, None))
                if not allows_unarchived_terminal_recovery(
                    custody_state,
                    allowed_holders=task_allowed,
                    task_progress_state=task_prog_state,
                    record_terminal_state=rec_term_state,
                ):
                    taken[task_id] = ALREADY_FINISHED
        for task_id in executed:
            if task_id in taken:
                continue
            archived = self.operations.get_task_from_db(task_id, include_all_agents=True)
            if archived is not None and archived.get("team_id") == team_id:
                taken[task_id] = (
                    ALREADY_FINISHED if archived.get("owner_agent_id") in allowed else FINISHED_BY_ANOTHER_AGENT
                )
        return taken

    def _reconcile_restored_plans(self, *, only_task_ids: Optional[Collection[str]] = None) -> None:
        if not self.operations.plans_enabled():
            return
        scope = set(only_task_ids) if only_task_ids is not None else None
        for task_id, info in self.task_state.tasks.items():
            if scope is not None and task_id not in scope:
                continue
            parent_id = self.task_state.subtask_to_parent_map.get(task_id) or info.task.parent_task_id
            self.operations.ensure_task_plan_link(
                info, parent_task_info=self.task_state.tasks.get(parent_id) if parent_id else None, create=False,
            )
        if self.operations.objectives_enabled():
            for task_id, plan_id in self.plan_state.task_to_plan_id.items():
                if scope is not None and task_id not in scope:
                    continue
                objective_id = self.objective_state.plan_to_objective_id.get(plan_id)
                if objective_id:
                    self.objective_state.task_to_objective_id.setdefault(task_id, objective_id)
        for task_id in list(self.task_state.tasks):
            if scope is not None and task_id not in scope:
                continue
            self.operations.sync_plan_from_task(task_id, create=False)

    def adopt_tasks_from_owner(
        self,
        source_owner_agent_id: str,
        task_ids: Sequence[str],
        *,
        protocol1_awaiting_custody: bool = False,
        awaiting_custody_since: Optional[str] = None,
        custody_token: Optional[int] = None,
        takeover_from_agent_id: Optional[str] = None,
        retire_excluded_from_source: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Incrementally adopt only ``task_ids`` from ``source_owner_agent_id`` onto a live agent (C31).

        Never calls ``state.restore`` and never replaces or mutates any existing live ``TaskInfo``,
        ``current_in_progress_task_id``, or ``task_queue`` entries on this agent. Commits the DB
        transfer before mutating in-memory state so a conflict or DB error leaves live state untouched.
        """

        if not self.identity.owner_agent_id:
            self._logger.warning("Cannot adopt tasks before owner identity is configured.")
            return None
        requested = {str(tid).strip() for tid in task_ids if str(tid).strip()}
        if not requested or source_owner_agent_id == self.identity.owner_agent_id:
            return None
        source_rows = self.runtime_state_store.load_task_runtime_by_owner(source_owner_agent_id)
        if not source_rows:
            return None
        source_row = source_rows[0]
        source_snapshot = decode_runtime_snapshot(source_row.runtime_state_json)
        source_task_ids = {item.task_id for item in source_snapshot.tasks}
        adopt_roots = {
            tid
            for tid in requested
            if tid in source_task_ids
            and tid not in source_snapshot.subtask_to_parent_map
            and tid not in self.task_state.tasks
        }
        if not adopt_roots:
            return None

        adopt_tree: set[str] = set(adopt_roots)
        changed = True
        while changed:
            changed = False
            for child, parent in source_snapshot.subtask_to_parent_map.items():
                if parent in adopt_tree and child not in adopt_tree and child not in self.task_state.tasks:
                    adopt_tree.add(child)
                    changed = True

        source = SnapshotSource(source_row.owner_agent_id, source_row.updated_at, source_snapshot)
        cancelled = {
            item.task_id
            for item in source_snapshot.tasks
            if item.task_id in adopt_tree
            and self.operations.is_execution_cancelled(item.task_id)
            and not _keep_terminal_despite_cancellation_tombstone(item, source)
        }
        taken_elsewhere = self._taken_by_other_agents([source], {source_row.owner_agent_id})
        excluded: dict[str, str] = {
            tid: reason for tid, reason in taken_elsewhere.items() if tid in adopt_tree
        }
        for tid in source_task_ids - adopt_tree:
            excluded[tid] = NOT_IN_ADOPTION_BATCH

        left_out: list[LeftOutDelegation] = []
        plans_enabled = self.operations.plans_enabled()
        objectives_enabled = self.operations.objectives_enabled()
        adopted_workflow = restore_snapshot_state(
            [source],
            cancelled=cancelled,
            plans_enabled=plans_enabled,
            objectives_enabled=objectives_enabled,
            logger=self._logger,
            taken_elsewhere=excluded,
            left_out_delegations=left_out,
        )
        if not adopted_workflow.task_state.tasks:
            if not retire_excluded_from_source:
                return None
            removed_from_source = set(adopt_tree)
            remaining_snap = extract_remaining_snapshot(
                source_snapshot,
                removed_task_ids=removed_from_source,
                plans_enabled=plans_enabled,
                objectives_enabled=objectives_enabled,
            )
            remaining_row = (
                TaskRuntimeSnapshotRow(
                    owner_agent_id=source_row.owner_agent_id,
                    owner_agent_name=source_row.owner_agent_name,
                    team_id=source_row.team_id,
                    owner_named_agent_type=source_row.owner_named_agent_type,
                    runtime_state_json=json.dumps(remaining_snap.model_dump(mode="json")),
                    updated_at=None,
                )
                if remaining_snap is not None
                else None
            )
            self.runtime_state_store.commit_incremental_task_adoption(
                source=source_row,
                remaining_source=remaining_row,
                replacement=None,
                adopted_task_ids=(),
                expect_replacement_existing=self._holds_custody,
            )
            return {
                "restored": False,
                "stored_team_id": source_row.team_id,
                "task_count": 0,
                "source_owner_agent_ids": [source_owner_agent_id],
                "adopted_task_ids": [],
                "all_adopted_task_ids": [],
                "retired_task_ids": sorted(removed_from_source),
                "remaining_source_present": remaining_row is not None,
                "left_out_delegations": left_out,
            }

        for tid, info in adopted_workflow.task_state.tasks.items():
            if tid in adopted_workflow.task_state.subtask_to_parent_map:
                continue
            info.needs_takeover_transition = True
            if protocol1_awaiting_custody:
                if (
                    info.state.value in {"completed", "failed", "cancelled", "abandoned"}
                    and not _needs_unnotified_failed_custody(
                        info, adopted_workflow.execution_state.terminalization_records
                    )
                ):
                    continue
                info.protocol1_custody = True
                info.awaiting_custody = True
                info.awaiting_custody_since = awaiting_custody_since
                if custody_token is not None and custody_token >= 1:
                    info.custody_token = int(custody_token)
                info.takeover_from_agent_id = takeover_from_agent_id
                adopted_rec = adopted_workflow.execution_state.terminalization_records.get(tid)
                if adopted_rec is not None:
                    adopted_rec.awaiting_custody_attempts = 0
                    adopted_rec.last_awaiting_custody_attempt_at = None

        adopted_ids = sorted(adopted_workflow.task_state.tasks)
        adopted_executed_ids = sorted(
            tid for tid in adopted_ids if tid not in adopted_workflow.task_state.subtask_to_parent_map
        )
        removed_from_source = (
            (set(adopted_ids) | set(adopt_tree)) if retire_excluded_from_source else set(adopted_ids)
        )
        remaining_snap = extract_remaining_snapshot(
            source_snapshot,
            removed_task_ids=removed_from_source,
            plans_enabled=plans_enabled,
            objectives_enabled=objectives_enabled,
        )
        remaining_row = (
            TaskRuntimeSnapshotRow(
                owner_agent_id=source_row.owner_agent_id,
                owner_agent_name=source_row.owner_agent_name,
                team_id=source_row.team_id,
                owner_named_agent_type=source_row.owner_named_agent_type,
                runtime_state_json=json.dumps(remaining_snap.model_dump(mode="json")),
                updated_at=None,
            )
            if remaining_snap is not None
            else None
        )
        # Build merged snapshot JSON on a shallow clone first so live self.state stays untouched if DB commit fails.
        # If one of replacement's own pre-existing tasks moved away concurrently, release only the lost
        # task(s) and retry once so approved adoption commits without resurrecting moved tasks.
        for _attempt in range(2):
            preview_state = shallow_clone_workflow_state(self.state)
            merge_adopted_workflow_state(
                preview_state,
                adopted_workflow,
                plans_enabled=plans_enabled,
                objectives_enabled=objectives_enabled,
            )
            merged_json = json.dumps(
                capture_runtime_snapshot(
                    preview_state,
                    plans_enabled=plans_enabled,
                    objectives_enabled=objectives_enabled,
                    logger=self._logger,
                ).model_dump(mode="json")
            )
            replacement_row = TaskRuntimeSnapshotRow(
                owner_agent_id=self.identity.owner_agent_id,
                owner_agent_name=self.identity.owner_agent_name,
                team_id=self.identity.team_id,
                owner_named_agent_type=self.identity.owner_named_agent_type,
                runtime_state_json=merged_json,
                updated_at=None,
            )
            try:
                self.runtime_state_store.commit_incremental_task_adoption(
                    source=source_row,
                    remaining_source=remaining_row,
                    replacement=replacement_row,
                    adopted_task_ids=adopted_ids,
                    expect_replacement_existing=self._holds_custody,
                )
                break
            except RuntimeCustodyLost as lost:
                if lost.store is CustodyStore.TASK_RUNTIME:
                    self._release_lost_custody(lost)
                    if _attempt == 0:
                        continue
                raise

        merge_adopted_workflow_state(
            self.state,
            adopted_workflow,
            plans_enabled=plans_enabled,
            objectives_enabled=objectives_enabled,
        )
        self._holds_custody = True
        self._saved_task_ids = frozenset(self.task_state.tasks)
        self._reconcile_restored_plans(only_task_ids=adopted_ids)
        if plans_enabled:
            self._persist_runtime_state()
        top_level_ids = sorted(
            tid
            for tid in adopted_ids
            if self.task_state.tasks[tid].task.parent_task_id is None
        )
        for tid in top_level_ids:
            self.operations.emit_activity(
                activity_type=TaskActivityType.WORKER_RECLAIMED,
                stage=TaskActivityStage.RUNNING,
                task_id=tid,
                summary="Recovered work from stale worker runtime state.",
                detail="This worker incrementally adopted approved task state from another worker id.",
                details={
                    "source_owner_agent_ids": [source_owner_agent_id],
                    "adopted_task_ids": adopted_ids,
                },
            )
        self._logger.info(
            "Incrementally adopted %d task(s) from %s into %s. event=runtime_tasks_incrementally_adopted "
            "source_owner_agent_id=%s owner_agent_id=%s adopted_task_ids=%s remaining_source=%s",
            len(adopted_ids),
            source_owner_agent_id,
            self.identity.owner_agent_id,
            source_owner_agent_id,
            self.identity.owner_agent_id,
            adopted_ids,
            remaining_row is not None,
        )
        return {
            "source_owner_agent_id": source_owner_agent_id,
            "adopted_task_ids": adopted_executed_ids,
            "all_adopted_task_ids": adopted_ids,
            "top_level_task_ids": top_level_ids,
            "left_out_delegations": left_out,
            "remaining_source_present": remaining_row is not None,
        }

    def restore_runtime_state(self) -> Optional[Dict[str, Any]]:
        if not self.identity.owner_agent_id:
            self._logger.warning(
                "Cannot restore runtime state before owner identity is configured."
            )
            return None
        rows = self.runtime_state_store.load_task_runtime_by_owner(
            self.identity.owner_agent_id
        )
        restored = self._restore_runtime_rows(rows)
        if restored and restored.get("task_count"):
            for task_id in restored.get("top_level_task_ids", []):
                self.operations.emit_activity(
                    activity_type=TaskActivityType.WORKER_CLAIMED,
                    stage=TaskActivityStage.RUNNING,
                    task_id=task_id,
                    summary="Worker claimed persisted task state after restart.",
                    detail="Recovered tracked task state owned by this worker from durable runtime storage.",
                    details={
                        "source_owner_agent_ids": restored.get(
                            "source_owner_agent_ids", []
                        ),
                        "restored_task_count": restored.get("task_count"),
                    },
                )
        return restored

    def restore_runtime_snapshot_rows(
        self, rows: List[TaskRuntimeSnapshotRow]
    ) -> Optional[Dict[str, Any]]:
        """Restore read runtime snapshot rows and commit their custody into in-memory task state."""
        return self._restore_runtime_rows(rows)

    def restore_runtime_state_for_role_takeover(self) -> Optional[Dict[str, Any]]:
        if not self.identity.team_id or not self.identity.owner_named_agent_type:
            return None
        rows = self.runtime_state_store.peek_task_runtime_by_role(
            self.identity.team_id,
            self.identity.owner_named_agent_type,
        )
        restored = self._restore_runtime_rows(rows)
        if restored and restored.get("task_count"):
            for task_id in restored.get("top_level_task_ids", []):
                self.operations.emit_activity(
                    activity_type=TaskActivityType.WORKER_RECLAIMED,
                    stage=TaskActivityStage.RUNNING,
                    task_id=task_id,
                    summary="Recovered work from another worker instance.",
                    detail="This worker reclaimed persisted runtime state during same-role takeover.",
                    details={
                        "source_owner_agent_ids": restored.get(
                            "source_owner_agent_ids", []
                        ),
                        "restored_task_count": restored.get("task_count"),
                    },
                )
        return restored

    def restore_runtime_state_for_owner_ids(
        self, owner_agent_ids: List[str]
    ) -> Optional[Dict[str, Any]]:
        rows: List[TaskRuntimeSnapshotRow] = []
        for owner_agent_id in owner_agent_ids:
            rows.extend(
                self.runtime_state_store.load_task_runtime_by_owner(owner_agent_id)
            )
        restored = self._restore_runtime_rows(rows)
        if restored and restored.get("task_count"):
            for task_id in restored.get("top_level_task_ids", []):
                self.operations.emit_activity(
                    activity_type=TaskActivityType.WORKER_RECLAIMED,
                    stage=TaskActivityStage.RUNNING,
                    task_id=task_id,
                    summary="Recovered work from stale worker runtime state.",
                    detail="This worker reclaimed persisted task state that was previously owned by another worker id.",
                    details={
                        "source_owner_agent_ids": restored.get(
                            "source_owner_agent_ids", []
                        ),
                        "restored_task_count": restored.get("task_count"),
                    },
                )
        return restored
