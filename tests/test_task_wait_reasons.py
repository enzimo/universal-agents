"""Which saved records explain why a task is not running (custom_agents.task_wait_reasons).

Each legitimate wait is found from the saved record the runtime writes for it,
and a record that no longer holds the task (finished, answered, superseded,
merged, or from an earlier pause) does not count. The stuck-task check reports
a task with no reason (tests/test_stuck_tasks.py).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import pytest

from custom_agents.runtime_task_controls import QUEUE_PAUSE_EVENT
from custom_agents.task_message_runtime import SECURE_CREDENTIAL_RESULT_EVENT
from custom_agents.task_steering_runtime import INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY
from custom_agents.task_wait_reasons import (
    OutsideRecords,
    SavedWork,
    WaitReason,
    saved_wait_reason,
    wait_reason,
)
from custom_agents.task_human_interaction_blockers import ANSWER_HELD_AT_KEY, ANSWER_HELD_BY_KEY
from custom_agents.timed_waits import TIMED_WAIT_KIND, WAIT_TOOL_NAME, timed_wait_record
from custom_messages.records.tool_setup_runs import (
    RUN_FINISHED,
    RUN_STOPPED,
    RUN_WAITING,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    BATCH_WAITING_EXTERNAL_RESULT,
    RecoverablePauseRecord,
    RecoveryTaskLink,
    RuntimeMailboxEventRecord,
    RuntimeSnapshotV3,
    TaskRuntimeLeaseRecord,
    TaskSnapshotRecord,
    TurnActionBatchRecord,
)
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskQuery
from custom_messages.enums import ExecutionPlanItemStatus, MessageMetaType, ProgressState
from custom_messages.records.plans import PlanRecord, PlanStepRecord
from custom_messages.system_schedules import PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX

START = datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc)
W = ProgressState.WAITING


def at(minutes: float) -> str:
    return (START + timedelta(minutes=minutes)).isoformat()


def record(task_id: str = "t", state: ProgressState = W, *, parent: str | None = None, states=None, history=()) -> TaskSnapshotRecord:
    """A task that ran at minute 1 and moved to ``state`` at minute 2."""
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Check two registrars",
        parent_task_id=parent,
        task_state=states or [(ProgressState.ACCEPTED, at(0)), (ProgressState.IN_PROGRESS, at(1)), (state, at(2))],
    )
    task.execution_history = list(history)
    return TaskSnapshotRecord(
        task_id=task_id, state=state, task=task, header=MessageHeader(), meta=MessageMeta(), owner_person_id=None
    )


def entry(minutes: float, **details: Any) -> TaskHistoryEntry:
    return TaskHistoryEntry(summary="event", timestamp=at(minutes), details=details)


OWNER = "agent-lead"  # the agent process that saved the work


def work(*records: TaskSnapshotRecord, now: datetime | None = None, **sections: Any) -> SavedWork:
    return SavedWork.from_snapshot(
        RuntimeSnapshotV3(schema_version=3, tasks=list(records), **sections),
        owner_agent_id=OWNER,
        now=now or START,
    )


def setup_record(run_id: str = "run-1", *, held_by: str | None = None) -> dict[str, dict[str, Any]]:
    """The task's set_up_tools record; ``held_by`` marks its answer as held for the lane by that process."""
    record = {"kind": "tool_setup_run", "run_id": run_id, "interrupt_id": "i1"}
    if held_by is not None:
        record |= {ANSWER_HELD_AT_KEY: at(3), ANSWER_HELD_BY_KEY: held_by}
    return {"t": record}


def timed_record(resume_at_minutes: float, *, held_by: str | None = None) -> dict[str, dict[str, Any]]:
    """The task's timed_wait record; ``resume_at_minutes`` is relative to START."""
    rec = timed_wait_record(
        interrupt_id="int-tw",
        call_id="call-tw",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-tw",
        minutes=10,
        reason="Portainer redeploy",
        requested_at=at(resume_at_minutes - 10),
        resume_at=at(resume_at_minutes),
    )
    if held_by is not None:
        rec |= {ANSWER_HELD_AT_KEY: at(0), ANSWER_HELD_BY_KEY: held_by}
    return {"t": rec}


def interrupt(minutes: float, *, waits_on_requester: bool) -> TaskHistoryEntry:
    return entry(minutes, event=INTERRUPT_REQUEST_EVENT, **{INTERRUPT_WAITS_ON_REQUESTER_KEY: waits_on_requester})


def lease(status: str = "active", root: str = "t") -> dict[str, TaskRuntimeLeaseRecord]:
    return {"l1": TaskRuntimeLeaseRecord(lease_id="l1", root_task_id=root, source_task_id=root, owner_agent_id="lead", status=status)}


def event(status: str) -> dict[str, RuntimeMailboxEventRecord]:
    return {
        "e1": RuntimeMailboxEventRecord(
            event_id="e1", root_task_id="t", event_type="task_response", event_class="deferrable", status=status
        )
    }


def query(*types: MessageMetaType) -> dict[str, list[TaskQuery]]:
    return {"t": [TaskQuery(query_type=kind, message="Which registrar?", parent_task_id="t") for kind in types]}


def pause(status: str) -> dict[str, RecoverablePauseRecord]:
    return {"p1": RecoverablePauseRecord(task_id="t", pause_id="p1", trigger="delegated_subtask_timeout", status=status)}


def batch(batch_id: str, status: str, minutes: float) -> tuple[str, TurnActionBatchRecord]:
    return batch_id, TurnActionBatchRecord(batch_id=batch_id, source_task_id="t", status=status, created_at=at(minutes))


def recovery(merge_status: str = "pending") -> dict[str, RecoveryTaskLink]:
    return {
        "rec": RecoveryTaskLink(
            original_task_id="t", original_plan_id="plan", recovery_task_id="rec", branch_id="b",
            failure_type="tool_error", failure_summary="A tool failed.", merge_status=merge_status,
        )
    }


def queue_paused_at(paused_at: str) -> TaskSnapshotRecord:
    paused = [(ProgressState.ACCEPTED, at(0)), (ProgressState.PAUSED, at(2))]
    return record(state=ProgressState.PAUSED, states=paused, history=[entry(2, event=QUEUE_PAUSE_EVENT, paused_at=paused_at)])


WAITS: dict[str, tuple[WaitReason, Callable[[], SavedWork]]] = {
    "queued": (WaitReason.QUEUED, lambda: work(record(state=ProgressState.ACCEPTED), task_queue=["t"])),
    "running batch": (WaitReason.RUNNING_ACTIONS, lambda: work(record(), runtime_leases=lease())),
    "pending event": (WaitReason.PENDING_EVENT, lambda: work(record(), runtime_mailbox_events=event("deferred"))),
    "event being handled": (WaitReason.PENDING_EVENT, lambda: work(record(), runtime_mailbox_events=event("processing"))),
    "delegated work": (
        WaitReason.DELEGATED_WORK,
        lambda: work(record(), record("sub", ProgressState.IN_PROGRESS, parent="t"), subtask_to_parent_map={"sub": "t"}),
    ),
    "question": (WaitReason.QUESTION, lambda: work(record(), task_queries=query(MessageMetaType.REQUEST))),
    "recoverable pause": (
        WaitReason.RECOVERABLE_PAUSE, lambda: work(record(state=ProgressState.PAUSED), recoverable_pause_records=pause("pending"))
    ),
    "other person decision": (
        WaitReason.PERSON_DECISION,
        lambda: work(record(), human_interaction_blockers={"t": {"kind": "human_decision"}}),
    ),
    # A setup-run or timed-wait record whose answer this process holds for the lane.
    "setup answer held for the lane": (
        WaitReason.ANSWER_HELD, lambda: work(record(), human_interaction_blockers=setup_record(held_by=OWNER))
    ),
    "timed wait answer held for the lane": (
        WaitReason.ANSWER_HELD,
        lambda: work(record(), human_interaction_blockers=timed_record(-30, held_by=OWNER)),
    ),
    "timed wait in the future": (
        WaitReason.TIMED_WAIT,
        lambda: work(record(), human_interaction_blockers=timed_record(10)),
    ),
    "timed wait overdue within grace": (
        WaitReason.TIMED_WAIT,
        lambda: work(record(), human_interaction_blockers=timed_record(-4)),
    ),
    "timed wait with stale mark while timer still running": (
        WaitReason.TIMED_WAIT,
        lambda: work(record(), human_interaction_blockers=timed_record(10, held_by="agent-before-restart")),
    ),
    "outside result": (
        WaitReason.OUTSIDE_RESULT,
        lambda: work(record(), turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.5)])),
    ),
    "outside result after an earlier form's result": (
        WaitReason.OUTSIDE_RESULT,
        lambda: work(
            record(history=[entry(1.2, event=SECURE_CREDENTIAL_RESULT_EVENT)]),
            turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.5)]),
        ),
    ),
    "requester answer": (
        WaitReason.REQUESTER_ANSWER, lambda: work(record(history=[interrupt(1.5, waits_on_requester=True)]))
    ),
    "isolated recovery": (
        WaitReason.ISOLATED_RECOVERY,
        lambda: work(record(), record("rec", ProgressState.IN_PROGRESS), recovery_links=recovery()),
    ),
    "queue pause": (WaitReason.QUEUE_PAUSE, lambda: work(queue_paused_at(at(2)))),
}


@pytest.mark.parametrize("name", list(WAITS))
def test_each_saved_wait_is_found(name: str) -> None:
    reason, build = WAITS[name]
    saved = build()
    assert saved_wait_reason(saved, saved.tasks["t"]) is reason


ENDED: dict[str, Callable[[], SavedWork]] = {
    "a finished delegation": lambda: work(
        record(), record("sub", ProgressState.COMPLETED, parent="t"), subtask_to_parent_map={"sub": "t"}
    ),
    "an answered question": lambda: work(record(), task_queries=query(MessageMetaType.REQUEST, MessageMetaType.RESPONSE)),
    "a decided pause": lambda: work(record(state=ProgressState.PAUSED), recoverable_pause_records=pause("retry_scheduled")),
    "an outside result followed by a later batch": lambda: work(
        record(), turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.2), batch("b2", "completed", 1.6)])
    ),
    # The batch keeps its waiting status after the wait ends (review F1).
    "an outside result that has arrived": lambda: work(
        record(history=[entry(1.8, event=SECURE_CREDENTIAL_RESULT_EVENT)]),
        turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.5)]),
    ),
    "an outside result after which the task ran again": lambda: work(
        record(states=[(ProgressState.IN_PROGRESS, at(1)), (W, at(1.6)), (ProgressState.IN_PROGRESS, at(3)), (W, at(4))]),
        turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.5)]),
    ),
    # A received record logs an event handled when it arrived (review F2).
    "a received record of an event handled when it arrived": lambda: work(
        record(), runtime_mailbox_events=event("received")
    ),
    # An access or setup-run interrupt waits through its blocker; once that is
    # cleared its history entry explains nothing (review C01).
    "an access or setup-run interrupt whose blocker is cleared": lambda: work(
        record(history=[interrupt(1.5, waits_on_requester=False)])
    ),
    "a requester interrupt answered before the task ran again": lambda: work(
        record(
            states=[(ProgressState.IN_PROGRESS, at(1)), (W, at(1.5)), (ProgressState.IN_PROGRESS, at(3)), (W, at(4))],
            history=[interrupt(1.4, waits_on_requester=True)],
        )
    ),
    "a merged recovery": lambda: work(record(), record("rec", ProgressState.IN_PROGRESS), recovery_links=recovery("resumed")),
    # Saved work alone cannot tell whether an access request or setup run still
    # waits (the store decides), and a mark from an earlier process of the agent is stale (C01).
    "an access-request record": lambda: work(
        record(), human_interaction_blockers={"t": {"kind": "access_request", "access_request_id": "req-1"}}
    ),
    "a setup-run record with no held answer": lambda: work(record(), human_interaction_blockers=setup_record()),
    "a setup answer held by an earlier process": lambda: work(
        record(), human_interaction_blockers=setup_record(held_by="agent-before-restart")
    ),
    "an overdue timed wait past grace": lambda: work(
        record(), human_interaction_blockers=timed_record(-6)
    ),
    "an overdue timed wait held by an earlier process": lambda: work(
        record(), human_interaction_blockers=timed_record(-6, held_by="agent-before-restart")
    ),
    "a timed wait with no resume time": lambda: work(
        record(), human_interaction_blockers={"t": {"kind": TIMED_WAIT_KIND, "interrupt_id": "int-tw"}}
    ),
    "a finished recovery task": lambda: work(record(), record("rec", ProgressState.COMPLETED), recovery_links=recovery()),
    "a queue pause marker from an earlier pause": lambda: work(queue_paused_at(at(0.5))),
    "a released lease": lambda: work(record(), runtime_leases=lease("completed")),
    "a handled event": lambda: work(record(), runtime_mailbox_events=event("processed")),
    "another task's queue entry": lambda: work(record(state=ProgressState.ACCEPTED), task_queue=["other"]),
}


@pytest.mark.parametrize("name", list(ENDED))
def test_records_that_no_longer_hold_the_task_explain_nothing(name: str) -> None:
    saved = ENDED[name]()
    assert saved_wait_reason(saved, saved.tasks["t"]) is None


def _plan(*statuses: ExecutionPlanItemStatus, active: str | None = "root") -> PlanRecord:
    steps = [PlanStepRecord(title=f"Step {index}", objective="Do it", status=status) for index, status in enumerate(statuses)]
    return PlanRecord(root_task_id="root", active_execution_task_id=active, plan_steps=steps)


# -- waits recorded in team stores (OutsideRecords) ---------------------------------------


class Readers:
    """Fake store readers that count their calls."""

    def __init__(self, *, schedules=(), runs=None, plans=None, failing=None):
        self.calls = {"schedules": 0, "runs": 0, "plans": 0}
        self.schedules, self.runs, self.plans, self.failing = list(schedules), runs or {}, plans or {}, failing

    def records(self, waiting_access=(), *, waiting_access_request_ids=()) -> OutsideRecords:
        return OutsideRecords(
            waiting_access_task_ids=frozenset(waiting_access),
            waiting_access_request_ids=frozenset(waiting_access_request_ids),
            schedule_rows=self.schedule_rows,
            setup_runs_for_task=self.setup_runs,
            plan=self.plan,
        )

    def schedule_rows(self):
        self.calls["schedules"] += 1
        if self.failing == "schedules":
            raise RuntimeError("database is locked")
        return self.schedules

    def setup_runs(self, task_id):
        self.calls["runs"] += 1
        if self.failing == "runs":
            raise ValueError("damaged row")
        return self.runs.get(task_id, [])

    def plan(self, plan_id, scope):
        self.calls["plans"] += 1
        if self.failing == "plans":
            raise ValueError("damaged row")
        assert scope == "manager:team:TeamArchitect"
        return self.plans.get(plan_id)


SCOPE = "manager:team:TeamArchitect"


def schedule(name: str, *, enabled: int = 1, remaining: int | None = 1) -> dict[str, Any]:
    return {"schedule_name": name, "enabled": enabled, "remaining_count": remaining}


def run(status: str, *, run_id: str = "run-1", page: str = "waiting") -> ToolSetupRunV1:
    """A run with one sign-in page; waiting for it by default."""
    return ToolSetupRunV1(
        run_id=run_id, team_id="team", person_id="jordan", task_id="t", agent_id="lead",
        agent_type="TeamArchitect", tool_ids=("http:registrar",), status=status,
        pieces=(RunPieceV1(piece_id="sign_in", tool_id="http:registrar", kind="sign_in", status=page, attempt=1),),
    )


RETRY = PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX


@pytest.mark.parametrize(
    ("reason", "readers", "waiting_access", "sections"),
    [
        (WaitReason.ACCESS_REQUEST, Readers(), {"t"}, {}),
        (WaitReason.RETRY_TIMER, Readers(schedules=[schedule(f"{RETRY}t:pause-1")]), (), {}),
        (
            WaitReason.SETUP_RUN,
            Readers(runs={"t": [run(RUN_FINISHED, run_id="run-0"), run(RUN_WAITING)]}),
            (),
            {"human_interaction_blockers": setup_record()},
        ),
        (
            WaitReason.PLAN_EXECUTION,
            Readers(plans={"plan-1": _plan(ExecutionPlanItemStatus.PLANNED, active="t")}),
            (),
            {"task_to_plan_id": {"t": "plan-1"}},
        ),
    ],
)
def test_each_store_recorded_wait_is_found(reason, readers, waiting_access, sections) -> None:
    saved = work(record(), **sections)
    assert wait_reason(saved, saved.tasks["t"], readers.records(waiting_access), plan_scope=SCOPE) is reason


@pytest.mark.parametrize(
    "readers",
    [
        pytest.param(Readers(schedules=[schedule(f"{RETRY}t2:pause-1")]), id="another task's retry timer"),
        pytest.param(Readers(schedules=[schedule(f"{RETRY}t:pause-1", enabled=0)]), id="a turned-off timer"),
        pytest.param(Readers(schedules=[schedule(f"{RETRY}t:pause-1", remaining=0)]), id="a timer with no runs left"),
        pytest.param(Readers(schedules=[schedule("t:pause-1")]), id="a schedule of another kind"),
        pytest.param(Readers(runs={"t": [run(RUN_FINISHED), run(RUN_STOPPED)]}), id="ended setup runs"),
        # Since 2026-11-19 a waiting run counts only through the record that names it.
        pytest.param(Readers(runs={"t": [run(RUN_WAITING)]}), id="a waiting setup run with no record"),
        pytest.param(Readers(plans={"plan-1": _plan(ExecutionPlanItemStatus.COMPLETED, active="t")}), id="a finished plan"),
    ],
)
def test_store_records_that_no_longer_hold_the_task_explain_nothing(readers) -> None:
    saved = work(record(), task_to_plan_id={"t": "plan-1"})
    assert wait_reason(saved, saved.tasks["t"], readers.records(), plan_scope=SCOPE) is None


def test_bubbled_subtask_credential_result_does_not_clear_parent_outside_result_wait(tmp_path) -> None:
    """PR #256: a bubbled worker SECURE_CREDENTIAL_RESULT_EVENT never clears the parent's outside-result wait."""

    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import TaskHistoryEntry
    from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
    from custom_messages.records.task_results import TaskResultUpdate

    manager = TaskManager(db_path=str(tmp_path / "wait_reasons_bubble.db"))
    manager.set_owner_identity("lead", "Lead", "team_t", "TeamArchitect")
    assert manager.add_task(
        Task(task_id="t", task_type=MessageMetaType.REQUEST, problem_statement="root"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="c_root", conversation_id="conv_wr"),
        owner_person_id=None,
    )
    assert manager.add_subtask(
        "t",
        Task(task_id="sub_wr", parent_task_id="t", task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(from_agent_id="lead", to_routing_path="team_t_Worker"),
        MessageMeta(msg_correlation_id="c_sub", conversation_id="conv_wr", to_named_agent_type="Worker"),
    )
    worker_result = TaskHistoryEntry(
        summary="Worker received credential result",
        timestamp=at(1.8),
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={"event": SECURE_CREDENTIAL_RESULT_EVENT},
    )
    assert manager.update_task_result("sub_wr", TaskResultUpdate(execution_history=[worker_result])) is not None
    manager.bubble_subtask_result("t", "sub_wr")

    parent_info = manager.get_task_info("t")
    assert parent_info is not None
    assert any(
        (item.details or {}).get("event") == SECURE_CREDENTIAL_RESULT_EVENT
        for item in parent_info.task.execution_history
    )
    saved = work(
        record(history=list(parent_info.task.execution_history)),
        turn_action_batches=dict([batch("b1", BATCH_WAITING_EXTERNAL_RESULT, 1.5)]),
    )
    assert saved_wait_reason(saved, saved.tasks["t"]) is WaitReason.OUTSIDE_RESULT


def test_a2_schema_unreadable_setup_run_and_missing_interrupt_id_timer_do_not_excuse_wait() -> None:
    """A2: UnreadableToolSetupRunError and timed waits without interrupt_id return None rather than excusing or raising."""

    from storage.tool_setup_run_repository import UnreadableToolSetupRunError

    saved_setup = work(record(), human_interaction_blockers=setup_record())
    outside = Readers().records()
    outside.setup_runs_for_task = lambda _task_id: (_ for _ in ()).throw(
        UnreadableToolSetupRunError("old schema", run_id="run-1", task_id="t")
    )
    assert wait_reason(saved_setup, saved_setup.tasks["t"], outside, plan_scope=SCOPE) is None

    now = datetime.now(timezone.utc)
    saved_timer = work(
        record(),
        human_interaction_blockers={
            "t": {
                "kind": TIMED_WAIT_KIND,
                "tool": WAIT_TOOL_NAME,
                "minutes": 10,
                "resume_at": (now + timedelta(minutes=10)).isoformat(),
            }
        },
        now=now,
    )
    assert wait_reason(saved_timer, saved_timer.tasks["t"], Readers().records(), plan_scope=SCOPE) is None


def test_a3_access_request_blocker_requires_waiting_row_in_access_store() -> None:
    """A3: an access_request blocker excuses a wait only while a waited request id is still WAITING in the store."""

    single_blocker = {"t": {"kind": "access_request", "access_request_id": "req-1"}}
    saved_single = work(record(), human_interaction_blockers=single_blocker)
    assert (
        wait_reason(
            saved_single,
            saved_single.tasks["t"],
            Readers().records(waiting_access={"t"}, waiting_access_request_ids={"req-1"}),
            plan_scope=SCOPE,
        )
        is WaitReason.ACCESS_REQUEST
    )
    assert (
        wait_reason(
            saved_single,
            saved_single.tasks["t"],
            Readers().records(waiting_access={"t"}, waiting_access_request_ids={"req-other"}),
            plan_scope=SCOPE,
        )
        is None
    )
    assert wait_reason(saved_single, saved_single.tasks["t"], Readers().records(), plan_scope=SCOPE) is None

    batch_blocker = {
        "t": {
            "kind": "access_request",
            "access_request_id": "req-1",
            "access_request_ids": ["req-1", "req-2"],
        }
    }
    saved_batch = work(record(), human_interaction_blockers=batch_blocker)
    assert (
        wait_reason(
            saved_batch,
            saved_batch.tasks["t"],
            Readers().records(waiting_access_request_ids={"req-2"}),
            plan_scope=SCOPE,
        )
        is WaitReason.ACCESS_REQUEST
    )
    assert wait_reason(saved_batch, saved_batch.tasks["t"], Readers().records(), plan_scope=SCOPE) is None

    empty_blocker = {"t": {"kind": "access_request"}}
    saved_empty = work(record(), human_interaction_blockers=empty_blocker)
    assert (
        wait_reason(
            saved_empty,
            saved_empty.tasks["t"],
            Readers().records(waiting_access={"t"}, waiting_access_request_ids={"req-1"}),
            plan_scope=SCOPE,
        )
        is None
    )


def test_f7_waiting_access_fallback_does_not_mask_unreadable_setup_or_timed_wait() -> None:
    """F7: a task with a setup_run or timed_wait blocker is never excused via waiting_access_task_ids."""

    from storage.tool_setup_run_repository import UnreadableToolSetupRunError

    saved_setup = work(record(), human_interaction_blockers=setup_record("run-old"))

    def _unreadable(_task_id: str):
        raise UnreadableToolSetupRunError("unreadable schema", run_id="run-old", task_id="t")

    outside_setup = OutsideRecords(
        waiting_access_task_ids=frozenset({"t"}),
        waiting_access_request_ids=frozenset({"req-from-old-setup"}),
        schedule_rows=lambda: [],
        setup_runs_for_task=_unreadable,
        plan=lambda _pid, _scope: None,
    )
    assert wait_reason(saved_setup, saved_setup.tasks["t"], outside_setup, plan_scope=SCOPE) is None

    saved_timer = work(
        record(),
        human_interaction_blockers={"t": {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"}},
    )
    assert (
        wait_reason(
            saved_timer,
            saved_timer.tasks["t"],
            Readers().records(waiting_access={"t"}, waiting_access_request_ids={"req-1"}),
            plan_scope=SCOPE,
        )
        is None
    )


def test_f9_setup_run_with_missing_or_decided_access_request_is_not_excused() -> None:
    """F9: _setup_run_waits does not excuse a setup run whose waiting access piece has no WAITING request row."""

    access_run = ToolSetupRunV1(
        run_id="run-acc",
        team_id="team",
        person_id="jordan",
        task_id="t",
        agent_id="lead",
        agent_type="TeamArchitect",
        tool_ids=("cli:github",),
        status=RUN_WAITING,
        pieces=(
            RunPieceV1(
                piece_id="access:cli:github",
                tool_id="cli:github",
                kind="access",
                status="waiting",
                request_id="req-gh",
            ),
        ),
    )
    saved = work(record(), human_interaction_blockers=setup_record("run-acc"))
    readers = Readers(runs={"t": [access_run]})

    assert (
        wait_reason(
            saved,
            saved.tasks["t"],
            readers.records(waiting_access={"t"}, waiting_access_request_ids={"req-gh"}),
            plan_scope=SCOPE,
        )
        is WaitReason.SETUP_RUN
    )
    assert (
        wait_reason(
            saved,
            saved.tasks["t"],
            readers.records(waiting_access=(), waiting_access_request_ids=()),
            plan_scope=SCOPE,
        )
        is None
    )
