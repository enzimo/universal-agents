"""A schedule whose runs fail is reported once per problem, with real stores and signatures.

The run's outcome is saved with its terminal snapshot (``storage.scheduled_run_problems``)
and the team lead reports it through the stuck-work notices
(``custom_agents.scheduled_run_failures``).
"""

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.access_workflow_runtime import WorkflowCompletionRefused
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
)
from custom_agents.scheduled_run_failures import report_failing_scheduled_runs
from custom_agents.stuck_work import RECOVERED_NOTICE_REASON
from custom_agents.turn_failure_runtime import fail_task_after_turn_error
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from storage.access_repository import AccessRepository
from storage.scheduled_run_problems import ScheduledRunProblems
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_scheduler_token,
)
from tests.scheduled_run_support import ANN, SCHEDULE_ID, TEAM, build_world
from tests.test_schedule_final_runs import start_final_run

DAILY = 86_400_000
NAME = "Starship launch check"


@pytest.fixture
def world(tmp_path, monkeypatch):
    yield build_world(tmp_path, monkeypatch)
    forget_task_context_keys()


def lead(world):
    from tests.protocol1_work_support import attach_agent_protocol1_work

    manager = SimpleNamespace(
        id="manager", name="manager", team_id=TEAM, is_team_lead=True, instance_config_path=None,
        task_manager=world.tasks, schedule_maintenance={},
        team_comms=SimpleNamespace(send_message=AsyncMock()), logger=logging.getLogger("failure-test"),
        stores=AgentStoreRegistry(schedule_store=world.store),
    )
    manager._p1_harness = attach_agent_protocol1_work(manager)
    return manager


def notices(world, person=ANN, roles=()):
    return [notice for notice, _read in AccessRepository(world.tasks.storage_settings).notices_for(
        TEAM, person_id=person, roles=roles,
    )]


def report(world, manager=None):
    manager = manager or lead(world)
    before = len(manager._p1_harness.js.person_notifies())
    asyncio.run(report_failing_scheduled_runs(manager))
    manager.team_comms.send_message.assert_not_awaited()
    return manager._p1_harness.js.person_notifies()[before:]


def finish(world, task_id, state=ProgressState.FAILED):
    assert world.tasks.update_main_task_state(task_id, state, datetime.now(timezone.utc).isoformat())


def another_run(world, run, task_id):
    """A later run of the same schedule, with the same signed identity."""
    world.tasks.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Check launches."),
        run.header, run.meta, owner_person_id=ANN,
    )
    return task_id


def problems(world):
    return ScheduledRunProblems(world.tasks.storage_settings).problems(TEAM)


def test_a_failing_recurring_job_is_reported_once_per_problem_and_once_when_it_works_again(world):
    run = start_final_run(world, interval=DAILY, count=None)
    finish(world, run.task.task_id)
    [failed] = report(world)
    assert "you will not be told again" in failed.body["text"]

    finish(world, another_run(world, run, "task_second_failure"))
    assert report(world) == [], "a further failure of the same problem says nothing"

    finish(world, another_run(world, run, "task_works"), ProgressState.COMPLETED)
    [recovered] = report(world)
    assert recovered.body["reason"] == {"source": "code", "code": RECOVERED_NOTICE_REASON}
    assert recovered.body["text"].startswith(f'Scheduled job "{NAME}" is working again')
    assert [notice.title for notice in notices(world)] == [
        f'Scheduled job "{NAME}" is working again', f'Scheduled job "{NAME}" stopped before finishing',
    ]
    assert report(world) == [] and problems(world) == ()

    finish(world, another_run(world, run, "task_new_problem"))
    assert len(report(world)) == 1, "a failure after it worked again is a new problem"


@pytest.mark.parametrize("work", ["person", "team"])
def test_a_refused_workflow_answer_is_never_quoted_in_notices(world, work):
    """The agent's last reply reaches only the run's requester, never notices (lead's decision, 2026-11-16)."""
    run = start_final_run(world, interval=DAILY, count=None)
    task_id = run.task.task_id
    if work == "team":
        team_meta = run.meta.model_copy(deep=True)
        team_meta.gateway_context.schedule_run = None
        team_meta.gateway_context.task_context = signed_scheduler_token(None, team_id=TEAM, schedule_id=SCHEDULE_ID)
        task_id = "task_team_workflow_refusal"
        world.tasks.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Check launches."),
            run.header,
            team_meta,
            owner_person_id=None,
        )
    finish(world, task_id, ProgressState.IN_PROGRESS)
    reply = "The second registrar's account ID is still needed."
    worker = SimpleNamespace(
        id=world.worker.id, name="researcher", team_id=TEAM, named_agent_type=world.worker.named_agent_type,
        task_manager=world.tasks, team_comms=SimpleNamespace(send_message=AsyncMock()),
        send_task_error_response=AsyncMock(), notify_context_after_turn=AsyncMock(),
        logger=logging.getLogger("workflow-refusal"), strands_runtime=AgentStrandsRuntimeState(strands_agent=None),
        protocol1=AgentProtocol1Collaborators(custody_release=None),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
    )
    refusal = WorkflowCompletionRefused(
        workflow_id="access_flow_1", task_id=task_id, title="Check domain prices", attempted_answer=reply,
    )

    asyncio.run(fail_task_after_turn_error(
        worker, task_id, world.tasks.get_task_info(task_id), refusal,
    ))

    assert reply in worker.send_task_error_response.await_args.args[3]  # the run's own requester
    messages = report(world)
    sent_notices = notices(world, "usr_admin", roles=("admin",)) if work == "team" else notices(world)
    assert len(messages) == (1 if work == "person" else 0) and len(sent_notices) == 1
    for text in [str(message.raw) for message in messages] + [sent_notices[0].model_dump_json()]:
        assert "registrar" not in text and "unfinished steps" not in text


def test_a_rolled_back_terminal_snapshot_records_no_problem(world, monkeypatch):
    run = start_final_run(world)
    original = ScheduledRunProblems.record_outcome

    def record_then_fail(conn, dialect, task, team_id, agent_id):
        original(conn, dialect, task, team_id, agent_id)
        if task.state == ProgressState.FAILED:
            raise RuntimeError("snapshot commit failed")

    monkeypatch.setattr(ScheduledRunProblems, "record_outcome", staticmethod(record_then_fail))
    with pytest.raises(RuntimeError, match="snapshot commit failed"):
        finish(world, run.task.task_id)
    assert problems(world) == ()
    assert world.store.worker_records.for_task(run.task.task_id, TEAM).finished_at_utc is None
