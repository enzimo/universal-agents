"""InternalImprovementAgent's maintenance runs are system work (access plan 7c).

Real Cedar, SQLite, TaskManager, instance folders and schedule store. The
scheduler signs each maintenance run for no person, and InternalImprovementAgent
is a built-in system agent, so the run may do its duties: files in ``agents/``
and ``team/``, sandboxed code, memory-review cleanup, model lookup, and
recording its own schedule's run. It reaches nothing of any person's: not their
folders and not their schedules. A worker given the same context is refused.

MemReviewAgent's runs work for the schedule's owner, so the person side
applies to them: a member's review may read that member's review jobs, and
only those.

When a maintenance run escalates to TeamArchitect, the team lead's task works
for the maintenance schedule's stored owner (the first user), with their
current roles from the gateway's copy of the team's people, so findings reach
a person; a person named in the escalation itself is ignored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from custom_agents import folder_access
from custom_agents.access_runtime import decide_call, verified_person_id
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentStoreRegistry,
)
from custom_agents.code_access import CODE_SHELL_TOOL_ID, code_access
from custom_agents.internal_improvement_runtime import (
    build_internal_improvement_schedule,
    enqueue_internal_improvement_job,
    prepare_internal_improvement_schedule_for_manager,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_context_runtime import sign_system_escalation
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    ScheduleManagementClass,
)
from custom_tools.non_interactive_file_tools import file_write
from custom_tools.providers.memory import resolve_memory_review_job
from custom_tools.providers.memory_review_inspection import (
    get_memory_review_job,
    list_pending_memory_review_jobs,
)
from custom_tools.providers.schedules import (
    get_schedule_telemetry,
    list_scheduled_jobs,
    record_scheduled_run,
    update_scheduled_job,
)
from custom_tools.workspace_scope import current_workspace_scope
from storage.access_repository import AccessRepository
from tests.broker_access_support import (
    broker_person_ref,
    forget_task_context_keys,
    signed_scheduler_token,
    signed_task_token,
)
from tests.scheduled_run_support import bind_test_scheduler
from tests.task_work_support import acting_as, set_agent_ref
from tests.test_internal_improvement_runtime import _Manager, _Worker
from tests.tool_result_support import tool_json
from ua_kernel.instance_layout import InstanceLayout
from tests.cedar_test_support import CEDAR_BINARY, needs_cedar

ROOT = Path(__file__).resolve().parents[1]
BINARY = CEDAR_BINARY
TEAM = _Manager.team_id
# The person who set up the instance: the maintenance schedule's stored owner,
# whose own schedule and folder the maintenance run must not reach.
FIRST_USER = "user_123"
MEMBER = "bob"
OTHER_MEMBER = "carol"
SYSTEM_TYPES = ("InternalImprovementAgent", "KnowledgeCuratorAgent", "MemReviewAgent")
MAINTENANCE_TASK = "maintenance_task"
NOW = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)
REVIEW_TASK = "member_review_task"

def verified_person_for(agent):
    """Whom ``agent`` verifiably works for in the task it works on (tests.task_work_support)."""

    with acting_as(agent):
        return verified_person_id(agent)


def decide_for(agent, function, arguments):
    """The access hook's decision for ``agent`` in the task it works on (tests.task_work_support)."""

    with acting_as(agent):
        return decide_call(agent, function, arguments)


pytestmark = needs_cedar


def _dispatched_maintenance_run(schedules: ScheduleStore, scheduler: Any) -> tuple[ScheduledMessage, object]:
    """The manager's dispatch of one maintenance run, as the worker receives it."""

    manager = _Manager()
    manager.stores.schedule_store = schedules
    schedule = prepare_internal_improvement_schedule_for_manager(
        manager, build_internal_improvement_schedule(_Worker("worker_maintenance"))
    )
    assert schedule is not None
    schedule.next_fire_at = "2026-09-25T12:00:00+00:00"
    schedules.add(schedule)
    scheduler.renew_permits()
    assert asyncio.run(enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule))
    return schedule, manager.team_comms.sent[0][0]


def _person_schedule() -> ScheduledMessage:
    return ScheduledMessage(
        schedule_id="sched_first_user_reminder",
        schedule_name="Water the plants",
        # People's schedules say so explicitly; missing provenance counts as system-managed.
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Remind me to water the plants."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path="manager_1"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=FIRST_USER)),
        interval_ms=86_400_000,
    )


def _member_review_meta() -> MessageMeta:
    signed = signed_task_token(MEMBER, team_id=TEAM, roles=("member",))
    return MessageMeta(
        conversation_id="conversation_member",
        requester_type=RequesterType.TIMER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=MEMBER, task_context=signed),
    )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    folder_access.forget_kept_answers()

    db_path = str(layout.root / "manager.db")
    tasks = TaskManager(db_path=db_path)
    tasks.set_owner_identity("agent-InternalImprovementAgent", "InternalImprovementAgent", TEAM, "InternalImprovementAgent")
    schedules = ScheduleStore(db_path=db_path, storage_settings=tasks.storage_settings)
    AccessRepository(tasks.storage_settings).replace_people(
        TEAM,
        [TeamPersonV1(person_ref=broker_person_ref(MEMBER), team_id=TEAM, person_id=MEMBER, standing=PersonStanding.ACTIVE, roles=("member",), changed_at_utc=NOW)],
        at=NOW,
    )
    sched = bind_test_scheduler(monkeypatch, store=schedules, team_id=TEAM, storage_settings=tasks.storage_settings)
    from tests.test_internal_improvement_runtime import _probe_manager_availability

    monkeypatch.setattr(
        "custom_agents.delegation_runtime._probe_live_named_agent_type",
        _probe_manager_availability,
    )

    schedule, envelope = _dispatched_maintenance_run(schedules, sched.scheduler)
    envelope.msg_content.task_id = MAINTENANCE_TASK
    tasks.add_task(envelope.msg_content, envelope.msg_header, envelope.msg_meta, owner_person_id=None)
    tasks.add_task(Task(task_id=REVIEW_TASK, task_type=MessageMetaType.REQUEST), MessageHeader(), _member_review_meta(), owner_person_id=None)
    schedules.add(_person_schedule())
    reviews = MemoryReviewStore(str(layout.root / "reviews.db"), logger=logging.getLogger("test.reviews"))

    def agent(
        agent_type: str, *, role: str = "system", task_id: str = MAINTENANCE_TASK, lead: bool = False
    ) -> SimpleNamespace:
        return SimpleNamespace(
            id=f"agent-{agent_type}",
            name=agent_type,
            named_agent_type=agent_type,
            team_id=TEAM,
            is_team_lead=lead,
            access_role=role,
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=tasks,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            test_task_id=task_id,
            pending_work=AgentPendingWorkState(scheduler_wake=None),
            named_agent_type_queue_map={},
            team_comms=None,
            logger=logging.getLogger(f"test.{agent_type}"),
            stores=AgentStoreRegistry(
                schedule_store=schedules,
                memory_review_store=reviews,
                conversation_store=None,
            ),
        )

    yield SimpleNamespace(
        layout=layout,
        schedule=schedule,
        reviews=reviews,
        agent=agent,
        tasks=tasks,
        schedules=schedules,
        scheduler=sched.scheduler,
        verifier=sched.verifier,
    )
    set_agent_ref(None)
    forget_task_context_keys()


def test_a_maintenance_run_may_do_its_duties_with_no_person(world) -> None:
    maintenance = world.agent("InternalImprovementAgent")

    for function, arguments in (
        ("file_write", {"path": "report.md"}),
        ("shell", {"command": "cargo build --release"}),
        ("python_env", {"action": "run"}),
        ("inspect_memory_review_cleanup", {}),
        ("maintain_memory_review_jobs", {"operation": "archive"}),
        ("maintain_memory_review_jobs", {"operation": "purge"}),
        ("lookup_model_capability_candidates", {}),
        ("get_telemetry_summary", {}),
        ("get_telemetry_usage", {}),
        ("get_telemetry_observations", {}),
        ("get_runtime_configuration_context", {}),
        ("record_scheduled_run", {}),
        ("request_access", {}),
    ):
        decision = decide_for(maintenance, function, arguments)
        assert decision is not None and decision.allowed, (function, decision and decision.reason)

    # Changing schedules or publishing is not a system duty.
    assert not decide_for(maintenance, "update_scheduled_job", {}).allowed
    assert not decide_for(maintenance, "publish_single_page_site", {}).allowed


def test_its_files_and_code_reach_only_the_shared_folders(world) -> None:
    maintenance = world.agent("InternalImprovementAgent")
    set_agent_ref(maintenance)
    person_folder = world.layout.person_dir(FIRST_USER)
    person_folder.mkdir(parents=True, exist_ok=True)

    written = file_write(path="maintenance-report.md", content="nothing stale")
    refused = file_write(path=str(person_folder / "report.md"), content="should not land")

    assert written["status"] == "success"
    assert (world.layout.agents_dir / "maintenance-report.md").read_text(encoding="utf-8") == "nothing stale"
    assert refused["status"] == "error" and not (person_folder / "report.md").exists()
    planned = code_access(maintenance, current_workspace_scope(maintenance), tool_id=CODE_SHELL_TOOL_ID)
    reachable = {Path(os.path.realpath(path)) for path in (*planned.read_write, *planned.read_only)}
    assert reachable == {
        Path(os.path.realpath(world.layout.agents_dir)),
        Path(os.path.realpath(world.layout.team_dir)),
    }


def test_it_records_and_sees_only_the_schedule_its_context_names(world) -> None:
    set_agent_ref(world.agent("InternalImprovementAgent"))
    schedule_id = world.schedule.schedule_id

    recorded = json.loads(record_scheduled_run(outcome="no_change", state_summary="Nothing stale."))
    listed = json.loads(list_scheduled_jobs())
    telemetry = json.loads(get_schedule_telemetry(include_schedules=True))

    assert recorded["recorded"] is True and recorded["schedule_id"] == schedule_id
    assert [item["schedule_id"] for item in listed["schedules"]] == [schedule_id]
    assert telemetry["summary"]["total"] == 1 and telemetry["schedules"][0]["schedule_id"] == schedule_id
    # Nothing of a person's schedules, even the first user's.
    person_schedule = _person_schedule().schedule_id
    assert json.loads(record_scheduled_run(schedule_id=person_schedule, outcome="success")).get("recorded") is not True
    assert json.loads(list_scheduled_jobs(schedule_id=person_schedule)).get("schedules") in (None, [])
    # A change to its own (system) schedule needs a person.
    changed = tool_json(
        update_scheduled_job(
            schedule_id=schedule_id,
            expected_record_digest=listed["schedules"][0]["record_digest"],
            interval_seconds=60,
        )
    )
    assert changed.get("updated") is not True and "approval_required" not in json.dumps(changed)


def test_a_worker_given_work_for_no_person_is_refused(world) -> None:
    worker = world.agent("WebResearchAgent", role="worker")

    for function in ("file_write", "shell", "record_scheduled_run", "request_access"):
        assert not decide_for(worker, function, {}).allowed, function
    set_agent_ref(worker)
    refused = json.loads(list_scheduled_jobs())
    assert refused["error"] == "system_work_own_schedule_only" and "schedules" not in refused


def test_a_members_memory_review_reads_only_that_members_jobs(world) -> None:
    review = world.agent("MemReviewAgent", task_id=REVIEW_TASK)

    # The person side applies: a member's review needs the member to hold the tool.
    assert decide_for(review, "get_memory_review_job", {}).allowed
    assert decide_for(review, "list_pending_memory_review_jobs", {}).allowed
    # Team-wide cleanup is not a member's to authorize.
    assert not decide_for(review, "maintain_memory_review_jobs", {"operation": "archive"}).allowed

    def job(person: str, index: int):
        return world.reviews.enqueue_review_job(
            owner_team_id=TEAM,
            owner_named_agent_type="MemReviewAgent",
            task_id=f"task_{person}_{index}",
            conversation_id=f"conversation_{person}",
            turn_index=index,
            source_payload={"review_kind": "conversation_window", "canonical_user_id": person, "turns": [person]},
        )

    own = job(MEMBER, 1)
    other = job(OTHER_MEMBER, 2)
    set_agent_ref(review)

    assert json.loads(get_memory_review_job(own.review_job_id))["review_job_id"] == own.review_job_id
    assert "error" in json.loads(get_memory_review_job(other.review_job_id))
    listed = json.loads(list_pending_memory_review_jobs())
    assert [item["review_job_id"] for item in listed["jobs"]] == [own.review_job_id]
    assert json.loads(resolve_memory_review_job(other.review_job_id))["error_code"] == "not_found"
    assert world.reviews.get_review_job(other.review_job_id).status == "queued"
    assert json.loads(resolve_memory_review_job(own.review_job_id))["status"] == "completed"


# -- Escalations from system work reach the maintenance schedule's owner ------

ESCALATION_TASK = "escalation_task"


def _escalation(world, **gateway_fields) -> MessageMeta:
    """TeamArchitect's copy of a maintenance run's escalation, as the worker's delegation builds it."""

    meta = world.tasks.get_task_info(MAINTENANCE_TASK).meta.model_copy(deep=True)
    for name, value in gateway_fields.items():
        setattr(meta.gateway_context, name, value)
    meta.requester_type = RequesterType.AGENT_REQUESTER
    meta.manager_escalation = ManagerEscalationContext(
        escalation_type="worker_result",
        source_task_id=MAINTENANCE_TASK,
        source_schedule_id=world.schedule.schedule_id,
        source_named_agent_type="InternalImprovementAgent",
    )
    return meta


def _store_with(world, name: str, schedule: ScheduledMessage) -> ScheduleStore:
    store = ScheduleStore(db_path=str(world.layout.root / f"{name}.db"))
    store.add(schedule)
    return store


def _record_first_user(world, standing: PersonStanding = PersonStanding.ACTIVE) -> None:
    """What the gateway keeps in the access store: the first user's standing and current roles."""

    roles = ("admin", "owner") if standing is PersonStanding.ACTIVE else ()
    AccessRepository(world.tasks.storage_settings).replace_people(
        TEAM,
        [
            TeamPersonV1(person_ref=broker_person_ref(FIRST_USER), team_id=TEAM, person_id=FIRST_USER, standing=standing, roles=roles, changed_at_utc=NOW),
            TeamPersonV1(person_ref=broker_person_ref(MEMBER), team_id=TEAM, person_id=MEMBER, standing=PersonStanding.ACTIVE, roles=("member",), changed_at_utc=NOW),
        ],
        at=NOW,
    )
    if standing is PersonStanding.ACTIVE:
        world.scheduler.issue_permit_for_schedule(world.schedule.schedule_id)


def _team_lead(world, store: ScheduleStore) -> SimpleNamespace:
    lead = world.agent("TeamArchitect", role="worker", task_id=ESCALATION_TASK, lead=True)
    lead.stores.schedule_store = store
    return lead


def _admit(world, lead, meta: MessageMeta) -> MessageMeta:
    """What the team lead's admission does (task_message_runtime.handle_task_request)."""

    admitted = sign_system_escalation(lead, meta, task_id=ESCALATION_TASK)
    world.tasks.add_task(Task(task_id=ESCALATION_TASK, task_type=MessageMetaType.REQUEST), MessageHeader(), admitted, owner_person_id=None)
    return admitted


def _verified(world, meta: MessageMeta):
    gw = meta.gateway_context
    return resolve_task_identity(
        verifier=world.verifier,
        team_id=TEAM,
        task_context=gw.task_context,
        schedule_run=gw.schedule_run,
        schedule_runs=ScheduleRunLookup.from_storage(world.tasks.storage_settings),
    )


def test_a_person_named_in_the_escalation_is_ignored(world) -> None:
    _record_first_user(world)
    lead = _team_lead(world, world.schedules)
    forged = _escalation(world, canonical_user_id="mallory")
    forged.manager_escalation.source_schedule_id = _person_schedule().schedule_id

    admitted = _admit(world, lead, forged)

    context = _verified(world, admitted)
    assert (context.person_id, context.schedule_id) == (FIRST_USER, world.schedule.schedule_id)
    assert admitted.gateway_context.canonical_user_id == FIRST_USER


def _ownerless_maintenance_schedule() -> ScheduledMessage:
    manager = _Manager()
    manager.bootstrap_config = {"instance_name": "nova", "timezone": "America/Chicago"}
    schedule = prepare_internal_improvement_schedule_for_manager(
        manager, build_internal_improvement_schedule(_Worker("worker_ownerless"))
    )
    assert schedule is not None
    return schedule


@pytest.mark.parametrize("standing", [None, PersonStanding.DISABLED, PersonStanding.REMOVED])
def test_the_owner_has_no_roles_unless_the_gateway_recorded_them_as_active(world, caplog, standing) -> None:
    """None: the gateway has not recorded the team's people yet (fails closed)."""

    if standing is not None:
        _record_first_user(world, standing)
    lead = _team_lead(world, world.schedules)

    with caplog.at_level(logging.WARNING, logger="custom_agents.task_context_runtime"):
        admitted = _admit(world, lead, _escalation(world))

    assert admitted is not None and _verified(world, admitted).person_id is None
    assert "event=system_escalation_refused reason=owner_not_active" in caplog.text
    assert not decide_for(lead, "notify_user", {}).allowed


@pytest.mark.asyncio
# A delegated escalation has the worker's task as parent; a worker_result
# report is its own task with none (custom_agents.worker_result_reports).
@pytest.mark.parametrize("parent_task_id", ["worker_task_1", None])
async def test_the_team_leads_admission_signs_the_escalation_for_the_owner(tmp_path, monkeypatch, parent_task_id) -> None:
    from custom_agents import task_message_runtime
    from custom_messages.enums import SystemScheduleKind
    from tests.test_turn_action_outbox import _make_agent

    db_path = str(tmp_path / "tasks.db")
    tasks = TaskManager(db_path=db_path)
    tasks.set_owner_identity("lead", "Lead", "test_team", "TeamArchitect")
    lead = _make_agent(tmp_path, task_manager=tasks)
    object.__setattr__(lead, "paused", True)  # admit only; no model turn
    store = ScheduleStore(db_path=db_path, storage_settings=tasks.storage_settings)
    store.add(
        ScheduledMessage(
            schedule_id="int_imp_review_test",
            schedule_name="internal_improvement:maintenance:test_team",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Maintenance."),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=FIRST_USER)),
            interval_ms=60_000,
        )
    )
    AccessRepository(tasks.storage_settings).replace_people(
        "test_team",
        [TeamPersonV1(person_ref=broker_person_ref(FIRST_USER), team_id="test_team", person_id=FIRST_USER, standing=PersonStanding.ACTIVE, roles=("admin", "owner"), changed_at_utc=NOW)],
        at=NOW,
    )
    sched = bind_test_scheduler(monkeypatch, store=store, team_id="test_team", storage_settings=tasks.storage_settings)
    sched.scheduler.renew_permits()
    setattr(lead.stores, 'schedule_store', store)
    escalation = MessageMeta(
        gateway_context=GatewayContext(
            canonical_user_id="mallory",  # forged; ignored
            task_context=signed_scheduler_token(None, team_id="test_team", schedule_id="int_imp_review_test"),
        ),
        requester_type=RequesterType.AGENT_REQUESTER,
    )
    escalation.manager_escalation = ManagerEscalationContext(escalation_type="worker_result")

    try:
        await task_message_runtime.handle_task_request(
            lead,
            Task(task_id="escalation_1", parent_task_id=parent_task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(from_agent_id="worker_1", response_routing_key="worker_1"),
            escalation,
        )
        stored = tasks.get_task_info("escalation_1").meta.gateway_context
        context = resolve_task_identity(
            verifier=sched.verifier,
            team_id="test_team",
            task_context=stored.task_context,
            schedule_run=stored.schedule_run,
            schedule_runs=ScheduleRunLookup.from_storage(tasks.storage_settings),
        )
        assert (stored.canonical_user_id, context.person_id) == (FIRST_USER, FIRST_USER)
    finally:
        forget_task_context_keys()
