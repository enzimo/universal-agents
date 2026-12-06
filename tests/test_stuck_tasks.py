"""People are told when a task is stuck, and when its warning clears.

Real SQLite snapshot, agent-status, access, handback, incident and Inbox
stores; each agent's saved work is written through the real snapshot store, as
its runtime writes it. The chat side is the gateway-bound ``UserNotification``
the lead publishes, captured at ``team_comms``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from access_control.people import PERSON_ROLE_ADMIN
from custom_agents import task_context_runtime
from custom_agents.agent_state_store import AgentStateStore
from custom_agents.durable_owner_scope import manager_durable_scope_id
from custom_agents.runtime_task_controls import QUEUE_PAUSE_EVENT
from custom_agents.schedule_store import ScheduleStore
from custom_agents.stuck_tasks import (
    TASK_HANDBACK_UNCLAIMED,
    TASK_OWNER_GONE,
    TASK_WAITING_FOR_ACCESS,
    TASK_WAITING_FOR_ANSWER,
    TASK_WAITING_ON_NOTHING,
    report_stuck_tasks,
)
from custom_agents.task_human_interaction_blockers import (
    clear_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import GUIDANCE_ACCEPTED_EVENT
from custom_agents import paused_wait_resume, tool_setup_run_runtime
from custom_agents.timed_waits import WAIT_TOOL_NAME, timed_wait_record
from custom_agents.tool_setup_runs import DONE, RUN_FINISHED, RUN_WAITING, TOOL_SETUP_RUN_KIND, RunPieceV1, ToolSetupRunV1
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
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
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskQuery
from custom_messages.contracts.worker_handback_v1 import (
    HandedBackTaskV1,
    WorkerLeaseLossEvidenceV1,
    WorkerTaskHandbackV1,
)
from custom_messages.enums import (
    ControlType,
    ExecutionPlanItemStatus,
    MessageMetaType,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.records.plans import PlanRecord, PlanStepRecord
from custom_messages.system_schedules import PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX
from storage.access_repository import AccessRepository
from storage.stuck_work_repository import StuckWorkRepository
from storage.tool_setup_run_repository import ToolSetupRunRepository
from storage.worker_handback_repository import HANDBACK_STATUS_REDISPATCHED, WorkerHandbackRepository
from tests.broker_access_support import context_signer, use_scheduler_key
from tests.change_approval_support import use_signed_contexts
from time_presentation import format_user_timestamp

GATEWAY_ROUTE = "gateway.instance.responses"
REQUEST = "Compare ETH/BTC momentum strategies and report the backtest results"


@pytest.fixture
def lead(tmp_path, monkeypatch):
    use_signed_contexts(monkeypatch)
    task_context_runtime._verifier.cache_clear()
    manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    manager.set_owner_identity(agent_id="lead", agent_name="lead", team_id="team", named_agent_type="TeamArchitect")
    yield SimpleNamespace(
        id="lead",
        name="lead",
        team_id="team",
        is_team_lead=True,
        instance_config_path=None,
        schedule_maintenance={},
        task_manager=manager,
        _schedule_store=ScheduleStore(storage_settings=manager.storage_settings),
        _agent_state_store=AgentStateStore(storage_settings=manager.storage_settings, logger=logging.getLogger("t")),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _logger=logging.getLogger("stuck-tasks-test"),
    )
    task_context_runtime._verifier.cache_clear()


def iso(moment: datetime) -> str:
    return moment.isoformat()


def record(task_id, *, state=ProgressState.IN_PROGRESS, parent=None, signed=True, at=None, route=GATEWAY_ROUTE):
    at = at or datetime.now(timezone.utc)
    context = GatewayContext(
        canonical_user_id="jordan",
        session_key="telegram:jordan",
        channel_name="telegram",
        chat_id="42",
        task_context=context_signer().issue(team_id="team", person_id="jordan") if signed else None,
    )
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=REQUEST if parent is None else "Fetch daily candles",
        parent_task_id=parent,
        task_state=[(ProgressState.ACCEPTED, iso(at)), (state, iso(at))],
    )
    return TaskSnapshotRecord(
        task_id=task_id,
        state=state,
        task=task,
        header=MessageHeader(response_routing_key=route),
        meta=MessageMeta(gateway_context=context),
        owner_person_id="jordan" if signed else None,
    )


def save(lead, owner, agent_type, records, **sections):
    snapshot = RuntimeSnapshotV3(schema_version=3, tasks=list(records), **sections)
    lead.task_manager.runtime_state_store.save_task_runtime(
        expect_existing=False,
        owner_agent_id=owner,
        owner_agent_name=owner,
        team_id="team",
        owner_named_agent_type=agent_type,
        runtime_state_json=snapshot.model_dump_json(),
    )


def seen(lead, agent_id, agent_type="WebResearchAgent"):
    lead._agent_state_store.upsert(
        AgentStatus(
            status_type=MessageMetaType.RESPONSE, info_type=ControlType.STATUS_REQUEST_BASIC,
            named_agent_type=agent_type, self_id=agent_id, is_paused=False, is_executing=True,
            has_execution_capacity=False, is_busy=True, name=agent_id, tools=[], team_id="team",
            agent_role="worker",
        )
    )


def notices(lead, person_id="jordan", roles=()):
    return [n for n, _ in AccessRepository(lead.task_manager.storage_settings).notices_for("team", person_id=person_id, roles=roles)]


def admin_notices(lead):
    return notices(lead, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))


def record_people(lead, *people):
    AccessRepository(lead.task_manager.storage_settings).replace_people(
        "team",
        [
            TeamPersonV1(team_id="team", person_id=person_id, standing=PersonStanding.ACTIVE, roles=roles,
                         changed_at_utc=datetime.now(timezone.utc))
            for person_id, roles in people
        ],
        at=datetime.now(timezone.utc),
    )


def chats(lead):
    return [call.kwargs["message"] for call in lead.team_comms.send_message.await_args_list]


def open_incidents(lead):
    return StuckWorkRepository(lead.task_manager.storage_settings).open_incidents("team", "task")


def lead_waits_on(lead, *children):
    """The lead's request waiting on work it delegated; a parent saves a record of each delegation."""
    delegated = [record(child, parent="root", route="lead") for child in children]
    save(lead, "lead", "TeamArchitect", [record("root", state=ProgressState.WAITING), *delegated],
         subtask_to_parent_map={child: "root" for child in children})


@pytest.mark.asyncio
async def test_a_request_whose_worker_stopped_is_reported_once_as_the_persons_request(lead):
    lead_waits_on(lead, "child-a", "child-b")
    save(lead, "worker-1", "WebResearchAgent", [
        record("child-a", parent="root", route="lead"), record("child-b", parent="root", route="lead"),
    ])
    soon = datetime.now(timezone.utc) + timedelta(minutes=2)
    await report_stuck_tasks(lead, now=soon)  # not gone long enough yet
    assert not notices(lead)

    later = datetime.now(timezone.utc) + timedelta(minutes=11)
    for second in range(3):
        await report_stuck_tasks(lead, now=later + timedelta(seconds=second))
    (notice,) = notices(lead)
    assert notice.title == f'Your request "{REQUEST}" stopped'
    assert "starts another agent to take the work over" in notice.summary
    (admin,) = admin_notices(lead)
    assert REQUEST not in admin.title + admin.summary  # a person's task stays private
    assert "WebResearchAgent" in admin.summary
    (envelope,) = chats(lead)
    assert envelope.msg_header.to_routing_path == GATEWAY_ROUTE
    assert envelope.msg_content.reason == "work_stuck"
    assert envelope.msg_meta.gateway_context.session_key == "telegram:jordan"
    (incident,) = open_incidents(lead)
    assert (incident.subject_id, incident.reason) == ("root", TASK_OWNER_GONE)

    lead.task_manager.runtime_state_store.clear_task_runtime("worker-1")  # taken over
    await report_stuck_tasks(lead, now=later + timedelta(minutes=1))
    assert chats(lead)[-1].msg_content.reason == "work_recovered"
    assert f'The warning for your request "{REQUEST}" has cleared' in chats(lead)[-1].msg_content.text
    assert not open_incidents(lead)


@pytest.mark.asyncio
async def test_an_unanswered_question_reminds_the_person_after_a_day(lead):
    now = datetime.now(timezone.utc)
    pause = RecoverablePauseRecord(
        task_id="root", pause_id="p1", trigger="delegated_subtask_timeout", created_at=iso(now - timedelta(days=2))
    )
    save(lead, "lead", "TeamArchitect", [record("root", state=ProgressState.PAUSED)], recoverable_pause_records={"p1": pause})
    await report_stuck_tasks(lead, now=now)
    (notice,) = notices(lead)
    assert notice.title.endswith("is waiting for your answer")
    assert open_incidents(lead)[0].reason == TASK_WAITING_FOR_ANSWER


@pytest.mark.asyncio
async def test_an_undecided_access_request_reminds_the_person_and_administrators(lead):
    now = datetime.now(timezone.utc)
    save(lead, "lead", "TeamArchitect", [record("root", state=ProgressState.WAITING)],
         human_interaction_blockers={"root": {"kind": "access_request", "access_request_id": "req-1"}})
    AccessRepository(lead.task_manager.storage_settings).create_request(
        AccessRequestV1(
            request_id="req-1", team_id="team", requester_agent_id="lead", requester_agent_type="TeamArchitect",
            person_id="jordan",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"), level=AccessLevel.READ,
            reason="Read the repository", task_id="root", created_at_utc=now - timedelta(days=1, minutes=5),
        )
    )
    await report_stuck_tasks(lead, now=now)
    (notice,) = notices(lead)
    assert notice.title.endswith("is waiting for an access decision")
    assert "Settings > Inbox" in notice.summary
    assert admin_notices(lead)
    assert open_incidents(lead)[0].reason == TASK_WAITING_FOR_ACCESS


@pytest.mark.asyncio
async def test_a_handed_back_task_nobody_picked_up_is_reported(lead):
    now = datetime.now(timezone.utc)
    held = record("root")
    handback = WorkerTaskHandbackV1(
        handback_id="hb-1", team_id="team", worker_agent_id="worker-1", worker_named_agent_type="WebResearchAgent",
        evidence=WorkerLeaseLossEvidenceV1(lease_lost_at_utc=now - timedelta(hours=1), reason="lease lost"),
        handed_back=HandedBackTaskV1(
            task_id="root", disposition="interrupted", prior_state="in_progress",
            task=held.task, header=held.header, meta=held.meta,
        ),
    )
    repository = WorkerHandbackRepository(lead.task_manager.storage_settings)
    repository.record(handback)
    repository.set_status("hb-1", "team", HANDBACK_STATUS_REDISPATCHED)
    await report_stuck_tasks(lead, now=now + timedelta(hours=1))
    (notice,) = notices(lead)
    assert notice.title.endswith("is waiting for an agent")
    assert admin_notices(lead)
    assert open_incidents(lead)[0].reason == TASK_HANDBACK_UNCLAIMED


def maintenance_record(monkeypatch, at):
    use_scheduler_key(monkeypatch)
    held = record("maintenance", signed=False, route="lead", at=at)
    held.meta.requester_type = RequesterType.TIMER_REQUESTER
    task_context_runtime.sign_system_context(held.meta, team_id="team", schedule_id="maintenance-schedule")
    return held


def heartbeat_at(lead, when):
    seen(lead, "maintenance-worker", "InternalImprovementAgent")
    status = lead._agent_state_store.get_by_id("maintenance-worker")
    status.last_seen_at = iso(when)
    lead._agent_state_store.upsert(status)


# -- a task waiting on nothing (task_waiting_on_nothing) -------------------------------

# The threshold is no_progress_after_seconds (2 hours by default), counted from
# the first pass that sees the task, which must then see it on every pass.
PAST_THRESHOLD = timedelta(hours=2, minutes=1)
STRANDED_TITLE = f'Your request "{REQUEST}" will not continue on its own'


def waiting_reasons(lead):
    return {incident.reason for incident in open_incidents(lead)}


def alive(lead, agent_id, when, agent_type="WebResearchAgent"):
    seen(lead, agent_id, agent_type)
    status = lead._agent_state_store.get_by_id(agent_id)
    status.last_seen_at = iso(when)
    lead._agent_state_store.upsert(status)


def with_history(held, *entries):
    task = held.task.model_copy(update={"execution_history": [*held.task.execution_history, *entries]})
    return held.model_copy(update={"task": task})


def moved_to(held, state, when):
    """The same request (same signed identity) after a state change."""
    task = held.task.model_copy(update={"task_state": [*held.task.task_state, (state, iso(when))]})
    return held.model_copy(update={"state": state, "task": task})


def guidance(when):
    return TaskHistoryEntry(
        summary="Mid-turn proactive steering accepted: why did you stop?",
        timestamp=iso(when),
        details={"event": GUIDANCE_ACCEPTED_EVENT},
    )


def strand_the_incidents_request(lead, started):
    """The incident's sequence through the real TaskManager, which saves the lead's work itself.

    It ran, paused for set_up_tools and resumed; an earlier action batch waited
    for a credential form and a later one finished; the saved workflow queued it
    to continue, and its turn's result then set it WAITING, which removed the
    queue entry. Its setup run is finished and its access request granted.
    """
    manager = lead.task_manager
    held = record("root", state=ProgressState.ACCEPTED, at=started)
    assert manager.add_task(held.task.model_copy(update={"task_state": []}), held.header, held.meta, owner_person_id="jordan")

    def moment(minutes):
        return iso(started + timedelta(minutes=minutes))

    manager.update_main_task_state("root", ProgressState.IN_PROGRESS, moment(0))
    record_human_interaction_blocker(manager, "root", {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1"})
    manager.update_main_task_state("root", ProgressState.WAITING, moment(1))
    clear_human_interaction_blocker(manager, "root")
    manager.update_main_task_state("root", ProgressState.IN_PROGRESS, moment(10))
    form = manager.create_turn_action_batch("root", [{"action_type": "secure_credential_collection_request"}])
    manager.mark_turn_action_batch_status(form.batch_id, BATCH_WAITING_EXTERNAL_RESULT)
    answer = manager.create_turn_action_batch("root", [{"action_type": "task_response"}])
    manager.mark_turn_action_batch_status(answer.batch_id, "completed")
    manager.update_main_task_state("root", ProgressState.ACCEPTED, moment(20))
    assert manager.enqueue_task("root", front=True)
    manager.update_main_task_state("root", ProgressState.WAITING, moment(21))
    assert "root" not in manager.task_state.task_queue

    ToolSetupRunRepository(manager.storage_settings).create(
        ToolSetupRunV1(
            run_id="run-1", team_id="team", person_id="jordan", task_id="root", agent_id="lead",
            agent_type="TeamArchitect", tool_ids=("http:registrar",), status=RUN_FINISHED,
        )
    )
    AccessRepository(manager.storage_settings).create_request(
        AccessRequestV1(
            request_id="req-1", team_id="team", requester_agent_id="lead", requester_agent_type="TeamArchitect",
            person_id="jordan", subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="http:registrar"), level=AccessLevel.READ,
            reason="Check prices", task_id="root", created_at_utc=started, status=AccessRequestStatus.GRANTED,
        )
    )
    return started + timedelta(minutes=21)


@pytest.mark.asyncio
async def test_the_incidents_stranded_request_is_reported_once_and_cleared_when_it_moves(lead, caplog):
    stopped = strand_the_incidents_request(lead, datetime.now(timezone.utc) - timedelta(hours=1))
    first = datetime.now(timezone.utc)
    await report_stuck_tasks(lead, now=first)
    assert not notices(lead) and not chats(lead)  # not told before it has lasted the threshold
    assert waiting_reasons(lead) == {TASK_WAITING_ON_NOTHING}

    caplog.set_level(logging.WARNING)
    for minute in range(3):
        await report_stuck_tasks(lead, now=first + PAST_THRESHOLD + timedelta(minutes=minute))
    (notice,) = notices(lead)
    assert notice.title == STRANDED_TITLE
    assert format_user_timestamp(stopped, timezone_name=None) in notice.summary
    assert "/stop task root" in notice.summary and "Settings > Tasks" in notice.summary
    assert "send your request again" in notice.summary and "ask your assistant" not in notice.summary
    assert not admin_notices(lead)  # the person can recover; the warning records it for operators
    (envelope,) = chats(lead)
    assert envelope.msg_content.reason == "work_stuck"
    assert envelope.msg_header.to_routing_path == GATEWAY_ROUTE
    assert caplog.text.count("event=stuck_work_notified") == 1
    assert "reason=task_waiting_on_nothing" in caplog.text
    assert "detail=task_id=root owner_agent_id=lead owner_agent_type=TeamArchitect state=waiting" in caplog.text

    manager = lead.task_manager
    manager.update_main_task_state("root", ProgressState.ACCEPTED, iso(first + PAST_THRESHOLD))
    assert manager.enqueue_task("root")
    await report_stuck_tasks(lead, now=first + PAST_THRESHOLD + timedelta(minutes=5))
    assert chats(lead)[-1].msg_content.reason == "work_recovered"
    assert f'The warning for your request "{REQUEST}" has cleared' in chats(lead)[-1].msg_content.text
    assert not open_incidents(lead)


def finish_setup_with_a_live_turn(lead, monkeypatch):
    """A run ends through the real ``advance`` while the task's paused turn is live and its lane is busy.

    The answer waits in memory until the lane is free (``execution_lanes_runtime``).
    """
    manager = lead.task_manager
    started = datetime.now(timezone.utc) - timedelta(minutes=30)
    held = record("root", state=ProgressState.ACCEPTED, at=started)
    assert manager.add_task(held.task.model_copy(update={"task_state": []}), held.header, held.meta, owner_person_id="jordan")
    manager.update_main_task_state("root", ProgressState.IN_PROGRESS, iso(started))
    # set_up_tools paused the turn durably: its record, then WAITING (durable_wait_runtime).
    record_human_interaction_blocker(manager, "root", {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1"})
    manager.update_main_task_state("root", ProgressState.WAITING, iso(started + timedelta(minutes=1)))
    ToolSetupRunRepository(manager.storage_settings).create(
        ToolSetupRunV1(
            run_id="run-1", team_id="team", person_id="jordan", task_id="root", agent_id="lead",
            agent_type="TeamArchitect", tool_ids=("http:registrar",),
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="http:registrar", kind="sign_in", status=DONE),),
        )
    )
    woken = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda _agent, _run: {"status": "ready", "tools": []})
    return woken


@pytest.mark.asyncio
async def test_a_finished_setup_run_resumes_the_task_and_is_never_reported_stuck(lead, monkeypatch):
    """A finished setup run resumes onto a fresh turn immediately via resume_from_note."""
    woken = finish_setup_with_a_live_turn(lead, monkeypatch)
    manager = lead.task_manager

    await tool_setup_run_runtime.advance(lead, "run-1")  # the last page ended: the run finishes

    assert woken, "the drain is woken for the fresh turn"
    assert manager.get_task_info("root").state == ProgressState.ACCEPTED
    assert "root" in manager.task_state.task_queue
    first = datetime.now(timezone.utc)
    await report_stuck_tasks(lead, now=first)
    await report_stuck_tasks(lead, now=first + PAST_THRESHOLD)
    assert TASK_WAITING_ON_NOTHING not in waiting_reasons(lead)
    assert not notices(lead) and not chats(lead)


def preempted():
    paused = record("root", state=ProgressState.PAUSED)
    return [with_history(paused, TaskHistoryEntry(summary="Task paused because task other was preempted.")
                         )], {}


# -- every legitimate wait is left alone (review A2) ----------------------------------------


def blocker(kind, **fields):
    return {"human_interaction_blockers": {"root": {"kind": kind, **fields}}}


def outside_wait(content_type):
    """The outbox barrier after a credential form or signup automation request."""
    held = with_history(
        record("root", state=ProgressState.WAITING),
        TaskHistoryEntry(summary="Waiting for the result.", details={
            "event": "turn_action_external_wait_barrier", "batch_id": "b1", "content_type": content_type,
        }),
    )
    batch = TurnActionBatchRecord(
        batch_id="b1", source_task_id="root", status=BATCH_WAITING_EXTERNAL_RESULT, created_at=iso(datetime.now(timezone.utc))
    )
    return [held], {"turn_action_batches": {"b1": batch}}


def waiting_access_request(lead):
    AccessRepository(lead.task_manager.storage_settings).create_request(
        AccessRequestV1(
            request_id="req-1", team_id="team", requester_agent_id="lead", requester_agent_type="TeamArchitect",
            person_id="jordan", subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="http:registrar"), level=AccessLevel.READ,
            reason="Check prices", task_id="root", created_at_utc=datetime.now(timezone.utc),
        )
    )
    return [record("root", state=ProgressState.WAITING)], {}


def setup_run(lead, status=RUN_WAITING, page="waiting"):
    """The task's set_up_tools run, with one sign-in page."""
    ToolSetupRunRepository(lead.task_manager.storage_settings).create(
        ToolSetupRunV1(
            run_id="run-1", team_id="team", person_id="jordan", task_id="root", agent_id="lead",
            agent_type="TeamArchitect", tool_ids=("http:registrar",), status=status,
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="http:registrar", kind="sign_in", status=page),),
        )
    )


def setup_wait():
    """The task's set_up_tools record."""
    return blocker(TOOL_SETUP_RUN_KIND, run_id="run-1")


def waiting_setup_run(lead):
    setup_run(lead)
    return [record("root", state=ProgressState.WAITING)], setup_wait()


def timed_wait(resume_at: datetime):
    """The task's timed_wait record."""
    rec = timed_wait_record(
        wait_id="wait-tw",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-tw",
        minutes=240,
        reason="Portainer redeploy",
        requested_at=iso(resume_at - timedelta(hours=4)),
        resume_at=iso(resume_at),
    )
    return {"human_interaction_blockers": {"root": rec}}


def running_timed_wait(lead):
    return [record("root", state=ProgressState.WAITING)], timed_wait(datetime.now(timezone.utc) + timedelta(hours=4))


def running_plan(lead):
    lead.task_manager.plan_repository.save_plan(
        PlanRecord(
            plan_id="plan-1", owner_agent_id=manager_durable_scope_id(team_id="team", named_agent_type="TeamArchitect"),
            team_id="team", root_task_id="root", active_execution_task_id="root",
            plan_steps=[PlanStepRecord(title="Compare prices", objective="Both registrars", status=ExecutionPlanItemStatus.PLANNED)],
        )
    )
    return [record("root", state=ProgressState.WAITING)], {"task_to_plan_id": {"root": "plan-1"}}


def retry_timer(lead):
    held = record("root", state=ProgressState.PAUSED)
    lead._schedule_store.add(
        ScheduledMessage(
            schedule_id="retry-1", schedule_name=f"{PROVIDER_OVERLOAD_RETRY_SCHEDULE_NAME_PREFIX}root:pause-1",
            management_class=ScheduleManagementClass.SYSTEM, system_schedule_kind=SystemScheduleKind.PROVIDER_OVERLOAD_RETRY,
            payload=held.task, payload_header=held.header, payload_meta=held.meta, repeat_count=1,
            next_fire_at=iso(datetime.now(timezone.utc) + timedelta(minutes=5)),
        ),
        claim_agent_id="lead", claim_named_agent_type="TeamArchitect", claim_team_id="team",
    )
    return [held], {}


def saved_only(records, **sections):
    return lambda lead: (records(), sections)


W = ProgressState.WAITING
LEGITIMATE_WAITS = {
    "queued": saved_only(lambda: [record("root", state=ProgressState.ACCEPTED)], task_queue=["root"]),
    "delegated work": lambda lead: (
        [record("root", state=W), record("child-a", parent="root", route="lead")], {"subtask_to_parent_map": {"child-a": "root"}}
    ),
    "question": saved_only(
        lambda: [record("root", state=W)],
        task_queries={"root": [TaskQuery(query_type=MessageMetaType.REQUEST, message="Which registrar?", parent_task_id="root")]},
    ),
    "recoverable pause": saved_only(
        lambda: [record("root", state=ProgressState.PAUSED)],
        recoverable_pause_records={"p1": RecoverablePauseRecord(task_id="root", pause_id="p1", trigger="tool_call_budget")},
    ),
    "access request blocker": lambda lead: (
        waiting_access_request(lead)[0],
        blocker("access_request", access_request_id="req-1"),
    ),
    "secure credential form": lambda lead: outside_wait("SecureCredentialCollectionRequest"),
    "signup automation": lambda lead: outside_wait("SignupAutomationRequest"),
    "running action batch": saved_only(
        lambda: [record("root", state=W)],
        runtime_leases={"l1": TaskRuntimeLeaseRecord(lease_id="l1", root_task_id="root", source_task_id="root", owner_agent_id="lead")},
    ),
    "held reply": saved_only(
        lambda: [record("root", state=W)],
        runtime_mailbox_events={"e1": RuntimeMailboxEventRecord(
            event_id="e1", root_task_id="root", event_type="task_response", event_class="deferrable", status="deferred",
        )},
    ),
    "isolated recovery": saved_only(
        lambda: [record("root", state=W), record("rec", state=ProgressState.ACCEPTED, signed=False, route="lead")],
        task_queue=["rec"],
        recovery_links={"rec": RecoveryTaskLink(
            original_task_id="root", original_plan_id="plan-1", recovery_task_id="rec", branch_id="b",
            failure_type="tool_error", failure_summary="A tool failed.",
        )},
    ),
    "queue pause": lambda lead: (
        [with_history(
            record("root", state=ProgressState.PAUSED, at=PAUSED_AT),
            TaskHistoryEntry(summary="Queue pause: later", details={"event": QUEUE_PAUSE_EVENT, "paused_at": iso(PAUSED_AT)}),
        )],
        {},
    ),
    "final review queued": saved_only(
        lambda: [record("root", state=ProgressState.PARTIAL)], task_queue=["root"], final_review_pending_task_ids=["root"]
    ),
    "access request in the store": waiting_access_request,
    # A setup-run record counts only while its run waits (task_wait_reasons).
    "setup run waiting for its page": waiting_setup_run,
    "timed wait running": running_timed_wait,
    "plan in the store": running_plan,
    "retry timer in the schedule store": retry_timer,
}
PAUSED_AT = datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("name", list(LEGITIMATE_WAITS))
@pytest.mark.asyncio
async def test_a_legitimate_wait_is_never_reported_as_waiting_on_nothing(lead, name):
    records, sections = LEGITIMATE_WAITS[name](lead)
    save(lead, "lead", "TeamArchitect", records, **sections)
    first = datetime.now(timezone.utc)
    await report_stuck_tasks(lead, now=first)
    await report_stuck_tasks(lead, now=first + PAST_THRESHOLD)
    assert TASK_WAITING_ON_NOTHING not in waiting_reasons(lead)
    assert STRANDED_TITLE not in [notice.title for notice in notices(lead)]


@pytest.mark.asyncio
async def test_an_overdue_timed_wait_beyond_grace_is_reported_as_waiting_on_nothing(lead):
    """A6: an overdue timed wait beyond the grace period is reported stuck, never excused as a person decision."""
    now = datetime.now(timezone.utc)
    overdue_resume_at = now - timedelta(minutes=6)
    save(
        lead,
        "lead",
        "TeamArchitect",
        [record("root", state=ProgressState.WAITING)],
        **timed_wait(overdue_resume_at),
    )
    await report_stuck_tasks(lead, now=now)
    await report_stuck_tasks(lead, now=now + PAST_THRESHOLD)
    assert waiting_reasons(lead) == {TASK_WAITING_ON_NOTHING}
    assert STRANDED_TITLE in [notice.title for notice in notices(lead)]


# -- a store that cannot be read (review C02) -------------------------------------------------


def damaged(*_args, **_kwargs):
    raise ValueError("The stored row does not match this version's model.")
