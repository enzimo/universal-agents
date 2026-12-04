"""Durable-wait resume and recovery tests for ``set_up_tools`` runs.

When ``set_up_tools`` pauses a turn, ``durable_wait_runtime`` saves the
``tool_setup_run`` wait record, transitions the task to ``WAITING``, flushes
SQLite to disk, and starts the run. When the run finishes, ``advance`` (or
startup/scheduler recovery) clears the wait record, writes the durable outcome
note, sets the task to ``ACCEPTED``, and places it at the front of the queue
through ``paused_wait_resume.resume_from_note``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents import durable_wait_runtime, paused_wait_resume, runtime_recovery, tool_setup_run_runtime
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.tool_setup_run_runtime import run_repository
from custom_agents.tool_setup_runs import (
    DONE,
    RUN_FINISHED,
    TOOL_SETUP_RUN_KIND,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.runtime_context import DurableWaitRequest

TASK = "task-lead"
AGENT_ID = "agent-lead"
RESULT = {"status": "ready", "tools": [{"tool_id": "cli:github", "ready": True}]}
PASS = 100.0  # a scheduler pass's monotonic time, past any earlier pacing


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@pytest.fixture
def woken(monkeypatch: pytest.MonkeyPatch) -> list:
    """Wake-ups of the drain; none runs, as when the task's lane is busy."""

    calls: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", calls.append)
    return calls


@pytest.fixture
def lead(tmp_path: Path) -> SimpleNamespace:
    """TeamLead with one task that is waiting on a durable setup run."""

    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    assert manager.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    manager.update_main_task_state(TASK, ProgressState.WAITING, _now())
    return SimpleNamespace(
        id=AGENT_ID,
        name="TeamArchitect",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        _refresh_self_agent_state=AsyncMock(),
        _logger=logging.getLogger("test.setup_run_resume_wait"),
    )


@pytest.fixture(autouse=True)
def settled_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs saved by a test count as settled; the grace for runs between two steps has its own test."""

    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: RESULT)


def pause_on_setup(
    agent: SimpleNamespace,
    run_id: str = "run-1",
    *,
    task_id: str = TASK,
    page: str = DONE,
) -> None:
    """Record a waiting ``tool_setup_run`` blocker and its stored run."""

    record_human_interaction_blocker(
        agent.task_manager,
        task_id,
        {"kind": TOOL_SETUP_RUN_KIND, "run_id": run_id},
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id=run_id,
            team_id="team",
            person_id="user-1",
            task_id=task_id,
            agent_id=agent.id,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status=page, attempt=1),),
        )
    )


def record_of(agent: SimpleNamespace, task_id: str = TASK) -> dict | None:
    return get_human_interaction_blocker(agent.task_manager, task_id)


def ended(agent: SimpleNamespace, run_id: str = "run-1") -> ToolSetupRunV1:
    """The stored run, saved as finished (what ``advance`` saves before it resumes the task)."""

    repository = run_repository(agent)
    return repository.save(repository.get(run_id).model_copy(update={"status": RUN_FINISHED}))


def another_waiting_task(agent: SimpleNamespace, task_id: str) -> None:
    """A second waiting task owned by the same agent."""

    manager = agent.task_manager
    assert manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert manager.get_next_task_to_process() == task_id
    manager.update_main_task_state(task_id, ProgressState.WAITING, _now())


def queue_another_task(agent: SimpleNamespace) -> None:
    """Other work already waits in the queue, so 'at the front' means something."""

    assert agent.task_manager.add_task(
        Task(task_id="other", task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert list(agent.task_manager.task_state.task_queue) == ["other"]


def resumed_from_note(agent: SimpleNamespace, note_start: str) -> None:
    """The single durable-wait resume path: note, runnable, at the front of the queue, record removed."""

    manager = agent.task_manager
    assert record_of(agent) is None
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == [TASK, "other"]
    assert manager.read_runtime_resume_directive(TASK).startswith(note_start)


def count_reads(monkeypatch: pytest.MonkeyPatch) -> list:
    """Calls of the recovery's read of the agent's setup-run records, so a test sees that a pass looked."""

    reads: list = []
    original = tool_setup_run_runtime._setup_run_waits
    monkeypatch.setattr(tool_setup_run_runtime, "_setup_run_waits", lambda agent: reads.append(1) or original(agent))
    return reads


def persist_fails_once(monkeypatch: pytest.MonkeyPatch, manager: TaskManager) -> None:
    """The next runtime-state save raises, as when the database is locked; later saves work."""

    original = manager._persist_runtime_state
    failures = [RuntimeError("database is locked")]

    def persist(*args, **kwargs):
        if failures:
            raise failures.pop()
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_persist_runtime_state", persist)


# -- single-path durable note resume & once-only concurrency --------------------------------


@pytest.mark.asyncio
async def test_advance_resumes_waiting_task_from_a_note_and_clears_blocker(lead, woken, results) -> None:
    pause_on_setup(lead)
    queue_another_task(lead)

    assert await tool_setup_run_runtime.advance(lead, "run-1") is True

    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert '"status": "ready"' in lead.task_manager.read_runtime_resume_directive(TASK)
    assert woken == [lead]


@pytest.mark.asyncio
async def test_two_resumes_at_once_queue_the_task_once(lead, woken, monkeypatch) -> None:
    pause_on_setup(lead)
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: {"status": "ready", "run": run.run_id})
    run = ended(lead)

    results_list = await asyncio.gather(*(tool_setup_run_runtime._resume(lead, run) for _ in range(2)))

    manager = lead.task_manager
    assert sorted(results_list) == [False, True]
    assert record_of(lead) is None
    assert list(manager.task_state.task_queue) == [TASK]
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    note = manager.read_runtime_resume_directive(TASK)
    assert note.count('"run": "run-1"') == 1 and note.startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
    resumes = [
        entry
        for entry in manager.get_task_history_entries(TASK, limit=None)
        if (entry.details or {}).get("event") == "tool_setup_run_resume"
    ]
    assert len(resumes) == 1
    assert woken == [lead]


@pytest.mark.asyncio
async def test_c16_requeued_accepted_task_with_setup_run_blocker_resumes_once_when_run_ends(
    lead, woken, results
) -> None:
    """C16: a task holding a setup-run blocker in ACCEPTED (e.g. re-queued while waiting) resumes once when the run ends."""

    pause_on_setup(lead)
    queue_another_task(lead)
    # Simulate the task having been transitioned to ACCEPTED while still holding its setup-run blocker.
    lead.task_manager.update_main_task_state(TASK, ProgressState.ACCEPTED, _now())

    assert await tool_setup_run_runtime.advance(lead, "run-1") is True

    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert '"status": "ready"' in lead.task_manager.read_runtime_resume_directive(TASK)
    assert woken == [lead]
    # A second call is a no-op once the blocker is cleared.
    assert await tool_setup_run_runtime.advance(lead, "run-1") is False


# -- recovery at start and on each scheduler pass -------------------------------------------


@pytest.mark.asyncio
async def test_a_pass_resumes_a_task_whose_run_ended_without_resuming_it(lead, woken, results, caplog) -> None:
    pause_on_setup(lead)
    ended(lead)  # saved as ended, but the wake-up was lost
    queue_another_task(lead)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert woken == [lead]
    assert "event=tool_setup_run_recovered" in caplog.text and "why=not_resumed" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_resumes_a_task_whose_run_is_not_stored(lead, woken, caplog) -> None:
    """stage_run records the wait before start_run opens it; a missing run never ends on its own."""
    pause_on_setup(lead)
    queue_another_task(lead)
    record_human_interaction_blocker(lead.task_manager, TASK, {**record_of(lead), "run_id": "run-gone"})

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    resumed_from_note(lead, tool_setup_run_runtime.RUN_NOT_FOUND_NOTE)
    assert "event=tool_setup_run_not_found" in caplog.text and "run_id=run-gone" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_leaves_a_run_that_still_waits_for_its_page_alone(lead, woken, monkeypatch) -> None:
    pause_on_setup(lead, page="waiting")

    reads = count_reads(monkeypatch)
    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert reads == [1], "the pass looked"
    assert record_of(lead) == {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1"}
    assert run_repository(lead).get("run-1").status == "waiting"
    assert not woken and not lead.task_manager.task_state.task_queue


@pytest.mark.asyncio
async def test_a_pass_finishes_a_run_whose_advance_was_lost(lead, woken, results, caplog) -> None:
    """The last page's result was saved, but the run was never settled."""
    pause_on_setup(lead)  # its one page is done; the run is still saved as waiting
    queue_another_task(lead)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    assert run_repository(lead).get("run-1").status == RUN_FINISHED
    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert woken == [lead]
    assert "event=tool_setup_run_advanced_on_recovery" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_opens_a_page_whose_advance_was_lost(lead, woken, monkeypatch) -> None:
    """An expired page was saved to be offered again, but no new page was opened."""
    pause_on_setup(lead, page="pending")
    opened: list = []

    async def open_page(agent, run, piece, task_info):
        opened.append(piece.piece_id)
        return await tool_setup_run_runtime._save(agent, run.with_piece(piece.model_copy(update={"status": "waiting"})))

    monkeypatch.setattr(tool_setup_run_runtime, "_open", open_page)

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert opened == ["sign_in"]
    assert run_repository(lead).get("run-1").status == "waiting"
    assert record_of(lead)["run_id"] == "run-1" and not lead.task_manager.task_state.task_queue


@pytest.mark.asyncio
async def test_a_pass_never_touches_another_agents_run(lead, woken) -> None:
    """Only this agent's tasks are read; a run of a task it does not hold is left to its holder."""
    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-elsewhere",
            team_id="team",
            person_id="user-1",
            task_id="task-of-another-agent",
            agent_id="agent-other",
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            status=RUN_FINISHED,
        )
    )

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert run_repository(lead).get("run-elsewhere").status == RUN_FINISHED
    assert not lead.task_manager.task_state.task_queue and not woken


@pytest.mark.asyncio
async def test_a_pass_runs_at_most_once_a_minute(lead, woken, monkeypatch) -> None:
    reads = count_reads(monkeypatch)
    for moment in (PASS, PASS + 30, PASS + tool_setup_run_runtime.SETUP_RUN_RECOVERY_SECONDS + 1):
        await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=moment)
    assert reads == [1, 1]


@pytest.mark.asyncio
async def test_one_task_that_fails_does_not_stop_recovery_for_the_others(
    lead, woken, results, monkeypatch, caplog
) -> None:
    another_waiting_task(lead, "task-two")
    for task_id, run_id in ((TASK, "run-1"), ("task-two", "run-2")):
        pause_on_setup(lead, run_id, task_id=task_id)
        ended(lead, run_id)
    original = tool_setup_run_runtime._resume

    async def fails_for_the_first(agent, run, **kwargs):
        if run.task_id == TASK:
            raise RuntimeError("database is locked")
        return await original(agent, run, **kwargs)

    monkeypatch.setattr(tool_setup_run_runtime, "_resume", fails_for_the_first)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    assert lead.task_manager.task_state.task_queue[0] == "task-two"
    assert record_of(lead)["run_id"] == "run-1", "the failed task keeps its record for the next pass"
    failure = next(line for line in caplog.text.splitlines() if "event=tool_setup_run_recovery_failed" in line)
    assert f"task_id={TASK}" in failure and "stage=resume" in failure and "error_type=RuntimeError" in failure


@pytest.mark.asyncio
async def test_a_failed_atomic_note_resume_rolls_back_and_next_pass_resumes_once(
    lead, woken, results, monkeypatch, caplog
) -> None:
    """A single-write failure keeps the record intact on disk and the next pass resumes once."""
    pause_on_setup(lead)
    ended(lead)
    manager = lead.task_manager
    persist_fails_once(monkeypatch, manager)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0
    assert record_of(lead) == {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1"}
    assert manager.get_task_info(TASK).state == ProgressState.WAITING
    assert manager.read_runtime_resume_directive(TASK) is None
    assert list(manager.task_state.task_queue) == []
    assert "event=tool_setup_run_recovery_failed" in caplog.text

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 61) == 1

    assert record_of(lead) is None
    assert list(manager.task_state.task_queue) == [TASK]
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert manager.read_runtime_resume_directive(TASK).count(tool_setup_run_runtime.RUN_ENDED_NOTE) == 1
    resumes = [
        entry
        for entry in manager.get_task_history_entries(TASK, limit=None)
        if (entry.details or {}).get("event") == "tool_setup_run_resume"
    ]
    assert len(resumes) == 1


# -- where recovery runs --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_recovery_queues_without_waking_and_a_failure_does_not_stop_the_start(
    monkeypatch, caplog
) -> None:
    calls: list = []

    async def recover(agent, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("database is locked")

    monkeypatch.setattr(tool_setup_run_runtime, "resume_ended_setup_runs", recover)
    agent = SimpleNamespace(id="agent-lead", _logger=logging.getLogger("test.setup_run_resume_wait"))

    with caplog.at_level(logging.ERROR):
        await runtime_recovery._resume_ended_setup_runs(agent)

    assert calls == [{"at_start": True}]
    assert "event=setup_run_recovery_failed" in caplog.text


@pytest.mark.parametrize("fails", [False, True], ids=["runs", "fails"])
@pytest.mark.asyncio
async def test_each_scheduler_pass_runs_the_recovery_and_goes_on_after_a_failure(
    monkeypatch, caplog, fails
) -> None:
    from custom_agents import scheduled_runtime
    from tests.test_schedule_tools import _LoopAgent

    agent = _LoopAgent(can_start=False)
    calls: list = []
    alerts: list = []
    order: list = []

    async def recover(item):
        calls.append(item)
        order.append("recovery")
        if fails:
            raise RuntimeError("database is locked")
        return 0

    async def nothing(_agent):
        return None

    async def report(_agent):
        alerts.append(_agent)
        order.append("stuck check")

    monkeypatch.setattr(scheduled_runtime, "resume_ended_setup_runs", recover)
    monkeypatch.setattr(scheduled_runtime, "resume_decided_access_waits", nothing)
    monkeypatch.setattr(scheduled_runtime, "take_over_orphaned_work", nothing)
    monkeypatch.setattr(scheduled_runtime, "report_stuck_tasks", report)

    with caplog.at_level(logging.ERROR):
        await scheduled_runtime._scheduler_pass(agent, {}, asyncio.sleep)

    assert calls == [agent] and alerts == [agent]
    assert order == ["recovery", "stuck check"]
    assert ("event=setup_run_recovery_failed" in caplog.text) is fails


@pytest.mark.asyncio
async def test_a_pass_leaves_a_run_another_step_is_working_on(lead, woken, results, monkeypatch, caplog) -> None:
    """A run in the middle of its own step is not a lost wake-up, so no warning names it."""
    pause_on_setup(lead)  # the page is done, but the run is not settled yet: still_waits is false

    lock = tool_setup_run_runtime._lock(lead, "run-1")
    with caplog.at_level(logging.WARNING):
        async with lock:  # advance, stage_run or _resume holds it
            assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0
        monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 30.0)
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 61) == 0  # just saved
    assert run_repository(lead).get("run-1").status == "waiting"
    assert "event=tool_setup_run_" not in caplog.text and not woken

    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)  # later: the run has settled
    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 122) == 1
    assert run_repository(lead).get("run-1").status == RUN_FINISHED


@pytest.mark.asyncio
async def test_start_recovery_does_not_wait_for_a_recently_saved_run(lead, woken, results, monkeypatch) -> None:
    """At start no step of the new process can be part-way through a run: a run the old one just saved is recovered."""
    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 30.0)
    pause_on_setup(lead)
    ended(lead)

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS, at_start=True) == 1

    assert record_of(lead) is None and list(lead.task_manager.task_state.task_queue) == [TASK]
    assert not woken, "startup wakes the drain itself"


@pytest.mark.asyncio
async def test_a_pass_skips_a_finished_task_that_still_has_a_record(lead, woken, monkeypatch) -> None:
    """A finished task never resumes; ending a task normally removes its record too."""
    pause_on_setup(lead)
    ended(lead)
    lead.task_manager.update_main_task_state(TASK, ProgressState.COMPLETED, _now())
    reads = count_reads(monkeypatch)

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert reads == [1]
    assert record_of(lead) is not None and not lead.task_manager.task_state.task_queue and not woken


# -- durable pause sequencing: blocker before WAITING, flush before start_run, race guards --


@pytest.mark.asyncio
async def test_b3_setup_run_blocker_saved_before_waiting_and_crash_recovers_to_waiting_and_opens_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker is saved before WAITING; a crash right before WAITING recovers to WAITING,
    announces the workflow, and opens pending pages instead of re-queueing at once."""

    db_path = tmp_path / "setup_crash.db"
    manager = TaskManager(db_path=str(db_path))
    manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    task = Task(task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Set up GitHub")
    header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway_chat")
    meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-1")
    assert manager.add_task(task, header, meta, owner_person_id="user-1")
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())

    agent = SimpleNamespace(
        id=AGENT_ID,
        name="TeamArchitect",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        _logger=logging.getLogger("test.setup_run_b3"),
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id="run-b3",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            workflow_id="wf-b3",
            workflow_announced=False,
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status="pending", attempt=0),),
        )
    )

    orig_update = manager.update_main_task_state

    def crash_on_waiting(task_id: str, new_state: ProgressState, *args, **kwargs):
        if new_state == ProgressState.WAITING:
            raise RuntimeError("simulated crash before WAITING")
        return orig_update(task_id, new_state, *args, **kwargs)

    monkeypatch.setattr(manager, "update_main_task_state", crash_on_waiting)
    wait_req = DurableWaitRequest(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id="run-b3",
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-b3", "summary": "Set up GitHub"},
        tool_name="set_up_tools",
    )
    with pytest.raises(RuntimeError, match="simulated crash before WAITING"):
        await durable_wait_runtime.pause_for_durable_wait(
            agent, wait_request=wait_req, task=task, msg_meta=meta
        )

    # Reload from SQLite in a fresh process: state is still IN_PROGRESS, but setup-run blocker is durable.
    restarted_mgr = TaskManager(db_path=str(db_path))
    restarted_mgr.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    restarted_agent = SimpleNamespace(
        id=AGENT_ID,
        name="TeamArchitect",
        team_id="team",
        named_agent_type="TeamArchitect",
        same_role_runtime_takeover_enabled=False,
        task_manager=restarted_mgr,
        deferred_inbox=SimpleNamespace(
            stored_team_id=AsyncMock(return_value=None),
            restore_role=AsyncMock(return_value=False),
            restore=AsyncMock(return_value=False),
        ),
        _logger=logging.getLogger("test.setup_run_b3_restarted"),
        _recovery_retry_deadline_seconds=lambda: 1.0,
        _parse_iso_timestamp=lambda v: datetime.fromisoformat(v) if v else None,
    )

    announced: list[str] = []
    opened: list[str] = []

    async def fake_announce(_agent, run: ToolSetupRunV1) -> ToolSetupRunV1:
        announced.append(run.run_id)
        return await tool_setup_run_runtime._save(_agent, run.model_copy(update={"workflow_announced": True}))

    async def fake_open(_agent, run: ToolSetupRunV1, piece: RunPieceV1, _task_info) -> ToolSetupRunV1:
        opened.append(piece.piece_id)
        return await tool_setup_run_runtime._save(
            _agent, run.with_piece(piece.model_copy(update={"status": "waiting", "attempt": 1}))
        )

    monkeypatch.setattr(tool_setup_run_runtime, "_announce_workflow", fake_announce)
    monkeypatch.setattr(tool_setup_run_runtime, "_open", fake_open)

    await runtime_recovery.recover_runtime_after_restart(restarted_agent)

    assert restarted_mgr.get_task_info(TASK).state == ProgressState.WAITING
    assert list(restarted_mgr.task_state.task_queue) == []
    saved_blocker = get_human_interaction_blocker(restarted_mgr, TASK)
    assert saved_blocker is not None and saved_blocker["kind"] == TOOL_SETUP_RUN_KIND
    assert saved_blocker["run_id"] == "run-b3"
    saved_run = run_repository(restarted_agent).get("run-b3")
    assert saved_run is not None
    assert saved_run.workflow_announced is True
    assert saved_run.pieces[0].status == "waiting"
    assert announced == ["run-b3"]
    assert opened == ["sign_in"]


@pytest.mark.asyncio
async def test_setup_run_pause_is_flushed_to_disk_after_its_record_and_waiting_are_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup-run record and WAITING are flushed once before start_run announces or opens pages."""

    from storage import runtime_state_repository
    from storage.runtime_state_repository import SqliteRuntimeStateRepository

    db_path = tmp_path / "setup_flush.db"
    manager = TaskManager(db_path=str(db_path))
    manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    task = Task(task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Set up GitHub")
    header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway_chat")
    meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-1")
    assert manager.add_task(task, header, meta, owner_person_id="user-1")
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    agent = SimpleNamespace(
        id=AGENT_ID,
        name="TeamArchitect",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        _logger=logging.getLogger("test.setup_run_flush"),
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id="run-flush",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            workflow_id="wf-flush",
            workflow_announced=False,
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status="pending", attempt=0),),
        )
    )
    steps: list[Any] = []

    def recording_flush(_path: str) -> str | None:
        payload = json.loads(
            SqliteRuntimeStateRepository(str(db_path)).load_task_runtime_by_owner(AGENT_ID)[0].runtime_state_json
        )
        saved_task = next(item for item in payload["tasks"] if item["task"]["task_id"] == TASK)
        steps.append((
            "flush",
            saved_task["state"],
            payload["human_interaction_blockers"][TASK]["kind"],
            payload["human_interaction_blockers"][TASK]["run_id"],
        ))
        return None

    async def recording_start_run(_agent, *, task_id: str, run_id: str) -> None:
        steps.append(("start_run", run_id))

    monkeypatch.setattr(runtime_state_repository, "sync_sqlite_commits_to_disk", recording_flush)
    monkeypatch.setattr(tool_setup_run_runtime, "start_run", recording_start_run)
    wait_req = DurableWaitRequest(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id="run-flush",
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-flush", "summary": "Set up GitHub"},
        tool_name="set_up_tools",
    )
    await durable_wait_runtime.pause_for_durable_wait(
        agent, wait_request=wait_req, task=task, msg_meta=meta
    )

    assert steps == [
        ("flush", ProgressState.WAITING.value, TOOL_SETUP_RUN_KIND, "run-flush"),
        ("start_run", "run-flush"),
    ]


@pytest.mark.asyncio
async def test_b3_decision_arriving_between_stage_run_and_waiting_save_resumes_once(
    tmp_path: Path, woken: list, results, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the setup run settles while the task is still IN_PROGRESS (between stage_run and WAITING),
    advance refuses while executing and start_run resumes the task immediately once WAITING is saved."""

    manager = TaskManager(db_path=str(tmp_path / "interleave.db"))
    manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    task = Task(task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Set up GitHub")
    header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway_chat")
    meta = MessageMeta(conversation_id="conv-1", msg_correlation_id="corr-1")
    assert manager.add_task(task, header, meta, owner_person_id="user-1")
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())

    agent = SimpleNamespace(
        id=AGENT_ID,
        name="TeamArchitect",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        _refresh_self_agent_state=AsyncMock(),
        _logger=logging.getLogger("test.setup_run_interleave"),
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id="run-race",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            pieces=(RunPieceV1(piece_id="access", tool_id="cli:github", kind="access", status=DONE, attempt=1),),
        )
    )

    # Interleave: right as WAITING is about to be saved, advance() settles the run while task is still IN_PROGRESS.
    orig_update = manager.update_main_task_state
    settled_before_waiting = asyncio.Event()
    early_advance_result: list[bool] = []
    orig_run = manager.operations_runtime.run

    async def intercepting_run(fn, *args, **kwargs):
        if fn == orig_update and len(args) >= 2 and args[1] == ProgressState.WAITING and not settled_before_waiting.is_set():
            settled_before_waiting.set()
            early_advance_result.append(await tool_setup_run_runtime.advance(agent, "run-race"))
        return await orig_run(fn, *args, **kwargs)

    monkeypatch.setattr(manager.operations_runtime, "run", intercepting_run)
    wait_req = DurableWaitRequest(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id="run-race",
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-race", "summary": "Set up GitHub"},
        tool_name="set_up_tools",
    )
    await durable_wait_runtime.pause_for_durable_wait(
        agent, wait_request=wait_req, task=task, msg_meta=meta
    )

    assert settled_before_waiting.is_set()
    assert early_advance_result == [False], "advance refuses to queue while task is still IN_PROGRESS"
    # start_run's resume_if_settled picked up the finished run right after WAITING was saved and flushed.
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(manager, TASK) is None
    assert list(manager.task_state.task_queue) == [TASK]
    assert manager.read_runtime_resume_directive(TASK).startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert len(woken) == 1


@pytest.mark.asyncio
async def test_c09_resume_refuses_note_path_while_task_is_executing(lead, woken, caplog) -> None:
    """_resume refuses the note path while the task is still IN_PROGRESS with a setup-run blocker."""

    pause_on_setup(lead)
    ended(lead)
    lead.task_manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    run = run_repository(lead).get("run-1")

    with caplog.at_level(logging.INFO):
        resumed = await tool_setup_run_runtime._resume(lead, run, wake=True)

    assert resumed is False
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.IN_PROGRESS
    assert record_of(lead) is not None
    assert list(lead.task_manager.task_state.task_queue) == []
    assert woken == []
    assert "event=tool_setup_run_executing_with_blocker" in caplog.text


@pytest.mark.asyncio
async def test_f8_setup_run_recovery_does_not_repeat_failed_workflow_announcement_every_pass(
    lead, woken, monkeypatch, caplog
) -> None:
    """A permanent workflow-notice send failure is attempted at most once per process, not on every recovery pass."""

    pause_on_setup(lead)
    run = run_repository(lead).get("run-1")
    assert run is not None
    run_repository(lead).save(
        run.model_copy(
            update={
                "workflow_id": "wf-f8",
                "workflow_announced": False,
                "pieces": (
                    RunPieceV1(piece_id="access", tool_id="cli:github", kind="access", status="waiting", attempt=0),
                ),
            }
        )
    )
    send_mock = AsyncMock(side_effect=RuntimeError("chat transport down"))
    lead.team_comms = SimpleNamespace(send_message=send_mock)
    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)
    monkeypatch.setattr(tool_setup_run_runtime, "_names", lambda _a, _r: {"cli:github": "GitHub"})
    monkeypatch.setattr(
        tool_setup_run_runtime,
        "_chat_envelope",
        lambda _a, notice, _ti, **_k: (notice, "gateway_chat"),
    )

    with caplog.at_level(logging.WARNING):
        lead._setup_run_check_after = 0.0
        await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=100.0)
        lead._setup_run_check_after = 0.0
        await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=200.0)
        lead._setup_run_check_after = 0.0
        await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=300.0)

    assert send_mock.await_count == 1
    assert caplog.text.count("event=tool_setup_workflow_notice_failed") == 1


@pytest.mark.asyncio
async def test_c24_stage_run_returns_false_when_blocker_write_loses_custody_and_pause_stops_cleanly(
    lead, monkeypatch
) -> None:
    """C24: if recording the setup-run blocker loses custody, stage_run returns (run_id, False)
    and pause_for_durable_wait stops cleanly without starting the run or saving WAITING."""

    manager = lead.task_manager
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-c24",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status="pending", attempt=0),),
        )
    )
    start_run_mock = AsyncMock()
    monkeypatch.setattr(tool_setup_run_runtime, "start_run", start_run_mock)

    info = manager.get_task_info(TASK)

    def lose_custody(host, task_id, *a, **k):
        host.task_state.tasks.pop(task_id, None)
        return False

    monkeypatch.setattr(tool_setup_run_runtime, "record_blocker_with_history", lose_custody)

    wait_req = DurableWaitRequest(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id="run-c24",
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-c24", "summary": "Set up GitHub"},
        tool_name="set_up_tools",
    )
    paused = await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )

    assert paused.kind == TOOL_SETUP_RUN_KIND
    start_run_mock.assert_not_awaited()
    assert manager.get_task_info(TASK) is None
    assert get_human_interaction_blocker(manager, TASK) is None


@pytest.mark.asyncio
async def test_f3_early_access_decision_during_in_progress_setup_does_not_open_pages_before_waiting(
    lead, woken, monkeypatch
) -> None:
    """F3: an early AccessRequestResolvedV1 arriving while set_up_tools's pausing turn is still
    IN_PROGRESS (or before SETUP_RUN_BLOCKER is recorded) settles state only and does NOT open
    setup pages until WAITING and the blocker commit."""

    from custom_agents.tool_setup_runs import (
        PENDING,
        PIECE_ACCESS,
        WAITING,
        RunPieceV1,
        ToolSetupRunV1,
    )
    from custom_messages.contracts.credentials_v1 import TOOL_SETUP_SIGN_IN
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    manager = lead.task_manager
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    run = ToolSetupRunV1(
        run_id="run-f3-early",
        team_id=str(lead.team_id),
        person_id="user-1",
        person_roles=("owner",),
        task_id=TASK,
        agent_id="agent-lead",
        agent_type="TeamArchitect",
        tool_ids=("cli:github",),
        level="write",
        pieces=(
            RunPieceV1(
                piece_id="access:cli:github",
                tool_id="cli:github",
                kind=PIECE_ACCESS,
                status=WAITING,
                request_id="req-f3-1",
            ),
            RunPieceV1(
                piece_id="sign_in:cli:github",
                tool_id="cli:github",
                kind=TOOL_SETUP_SIGN_IN,
                status=PENDING,
                depends_on=("access:cli:github",),
            ),
        ),
    )
    run_repository(lead).create(run)

    opened_pages: list[str] = []

    async def record_open(agent, cur_run, piece, task_info):
        opened_pages.append(piece.piece_id)
        return cur_run.with_piece(piece.model_copy(update={"status": WAITING, "attempt": 1}))

    monkeypatch.setattr(tool_setup_run_runtime, "_open", record_open)

    decided = AccessRequestV1(
        request_id="req-f3-1",
        team_id=str(lead.team_id),
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="agent-lead",
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{lead.team_id}/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )
    # Early decision arrives while task is still IN_PROGRESS and has no SETUP_RUN_BLOCKER yet.
    handled = await tool_setup_run_runtime.on_access_decided(lead, decided)
    assert handled is True
    assert opened_pages == [], "advance() must NOT open setup pages while the pausing turn is IN_PROGRESS"
    saved = run_repository(lead).get("run-f3-early")
    assert saved is not None and saved.piece("access:cli:github").status == DONE

    # Once the pausing turn persists SETUP_RUN_BLOCKER and transitions to WAITING, advance opens the page.
    manager.task_state.human_interaction_blockers[TASK] = {
        "kind": TOOL_SETUP_RUN_KIND,
        "run_id": "run-f3-early",
    }
    manager.update_main_task_state(TASK, ProgressState.WAITING, _now())
    await tool_setup_run_runtime.advance(lead, "run-f3-early")
    assert opened_pages == ["sign_in:cli:github"]


@pytest.mark.asyncio
async def test_c46_early_access_decision_ending_setup_run_still_closes_workflow_access_steps(
    lead, woken, monkeypatch
) -> None:
    """C46: when an early access decision arrives while the task is IN_PROGRESS and ends the
    setup run (no remaining page pieces), advance() still calls complete_access_steps so the
    workflow's access steps do not stay open."""

    from custom_agents.tool_setup_runs import PIECE_ACCESS, WAITING, RunPieceV1, ToolSetupRunV1
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    manager = lead.task_manager
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    run = ToolSetupRunV1(
        run_id="run-c46-access-only",
        team_id=str(lead.team_id),
        person_id="user-1",
        person_roles=("owner",),
        task_id=TASK,
        agent_id="agent-lead",
        agent_type="TeamArchitect",
        workflow_id="wf-c46",
        tool_ids=("cli:github",),
        level="write",
        pieces=(
            RunPieceV1(
                piece_id="access:cli:github",
                tool_id="cli:github",
                kind=PIECE_ACCESS,
                status=WAITING,
                request_id="req-c46-1",
                workflow_step_id="step-access-github",
            ),
        ),
    )
    run_repository(lead).create(run)

    completed_steps_runs: list[str] = []
    monkeypatch.setattr(
        tool_setup_run_runtime,
        "complete_access_steps",
        lambda _agent, cur_run: completed_steps_runs.append(cur_run.run_id),
    )

    decided = AccessRequestV1(
        request_id="req-c46-1",
        team_id=str(lead.team_id),
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="agent-lead",
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{lead.team_id}/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )
    assert await tool_setup_run_runtime.on_access_decided(lead, decided) is True
    saved = run_repository(lead).get("run-c46-access-only")
    assert saved is not None and saved.status != WAITING
    assert completed_steps_runs == ["run-c46-access-only"]


def _insert_legacy_setup_run(agent: SimpleNamespace, run_id: str, *, task_id: str = TASK) -> None:
    """Insert a raw pre-PR252 tool_setup_runs row containing the removed interrupt_id field."""

    repo = run_repository(agent)
    payload = ToolSetupRunV1(
        run_id=run_id,
        team_id=str(agent.team_id),
        person_id="user-1",
        task_id=task_id,
        agent_id=agent.id,
        agent_type="TeamArchitect",
        tool_ids=("cli:github",),
        level="write",
        pieces=(RunPieceV1(piece_id="access:cli:github", tool_id="cli:github", kind="access", status="waiting"),),
    ).model_dump(mode="json")
    payload["interrupt_id"] = "legacy-int-1"
    with repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO tool_setup_runs (run_id, team_id, task_id, status, version, updated_at, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, str(agent.team_id), task_id, "waiting", 1, _now(), json.dumps(payload)),
        )
        conn.commit()


@pytest.mark.asyncio
async def test_a2_unreadable_setup_run_recovery_fails_task_once_and_stops_retrying(
    lead, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: a pre-PR252 ToolSetupRunV1 row (extra interrupt_id) fails the task once cleanly and stops retrying."""

    lead._send_task_error_response = AsyncMock()
    record_human_interaction_blocker(lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-1"})
    _insert_legacy_setup_run(lead, "run-old-1")

    with caplog.at_level(logging.WARNING):
        resumed = await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS)

    assert resumed == 0
    assert get_human_interaction_blocker(lead.task_manager, TASK) is None
    assert lead.task_manager.get_task_info(TASK) is None
    archived = lead.task_manager.get_task_from_db(TASK)
    assert archived is not None and archived["status"] == ProgressState.FAILED
    assert any(tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE in err for err in archived["main_task"].errors)
    lead._send_task_error_response.assert_awaited_once()
    assert lead._send_task_error_response.await_args.args[3] == tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE

    warnings = [r for r in caplog.records if "event=tool_setup_run_unreadable_failed" in r.getMessage()]
    assert len(warnings) == 1
    assert "event=tool_setup_run_recovery_failed" not in caplog.text

    # Subsequent recovery pass sees nothing and emits no more warnings or retries.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 120.0) == 0
    assert caplog.records == []
    assert lead._send_task_error_response.await_count == 1


@pytest.mark.asyncio
async def test_a2_unreadable_setup_run_ordinary_db_error_still_retries(
    lead, results, woken, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: ordinary database errors during setup-run recovery reads still log recovery_failed and keep retrying."""

    import sqlite3

    lead._send_task_error_response = AsyncMock()
    pause_on_setup(lead, "run-db-err", page=DONE)
    repo = run_repository(lead)
    orig_get = repo.get
    calls = 0

    def _flaky_get(run_id: str):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_get(run_id)

    monkeypatch.setattr(repo, "get", _flaky_get)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0
    assert "event=tool_setup_run_recovery_failed" in caplog.text
    assert get_human_interaction_blocker(lead.task_manager, TASK) is not None
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead._send_task_error_response.assert_not_awaited()

    # Once the DB recovers, the next pass resumes the valid run normally.
    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 120.0) == 1
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(lead.task_manager, TASK) is None


@pytest.mark.asyncio
async def test_f11_unreadable_setup_run_db_error_while_failing_keeps_blocker_and_retries(
    lead, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F11: a DB error inside fail_task for an unreadable setup row keeps the blocker, logs stage=fail_unreadable, and retries."""

    import sqlite3

    lead._send_task_error_response = AsyncMock()
    record_human_interaction_blocker(lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-db-f11"})
    _insert_legacy_setup_run(lead, "run-old-db-f11")
    mgr = lead.task_manager
    orig_fail = mgr.fail_task
    calls = 0

    def _flaky_fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_fail(*args, **kwargs)

    monkeypatch.setattr(mgr, "fail_task", _flaky_fail)
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0
    assert get_human_interaction_blocker(mgr, TASK) is not None
    assert mgr.get_task_info(TASK).state == ProgressState.WAITING
    lead._send_task_error_response.assert_not_awaited()
    assert "event=tool_setup_run_recovery_failed" in caplog.text
    assert "stage=fail_unreadable" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 120.0) == 0
    assert get_human_interaction_blocker(mgr, TASK) is None
    assert mgr.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    lead._send_task_error_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_a2_unreadable_setup_run_access_decision_page_result_and_advance_paths(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: on_access_decided, apply_page_result/handle_tool_setup_result, and advance fail closed without raising."""

    from custom_agents.task_human_interaction_blockers import ACCESS_REQUEST_BLOCKER
    from custom_agents.tool_setup_runtime import handle_tool_setup_result
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_messages.contracts.credentials_v1 import ToolSetupResultV1

    def _make_lead(name: str) -> SimpleNamespace:
        manager = TaskManager(db_path=str(tmp_path / f"{name}.db"))
        manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
        assert manager.add_task(
            Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
            MessageHeader(from_agent_id="gateway"),
            MessageMeta(),
            owner_person_id=None,
        )
        assert manager.get_next_task_to_process() == TASK
        manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
        manager.update_main_task_state(TASK, ProgressState.WAITING, _now())
        return SimpleNamespace(
            id=AGENT_ID,
            name="TeamArchitect",
            team_id="team",
            named_agent_type="TeamArchitect",
            task_manager=manager,
            _send_task_error_response=AsyncMock(),
            _logger=logging.getLogger(f"test.{name}"),
        )

    decided = AccessRequestV1(
        request_id="req-old-1",
        team_id="team",
        kind=AccessRequestKind.ACCESS,
        requester_agent_id=AGENT_ID,
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )

    # 1. on_access_decided on a task waiting on an unreadable setup run fails the task and claims the notice.
    lead_setup = _make_lead("access-setup")
    record_human_interaction_blocker(lead_setup.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-a"})
    _insert_legacy_setup_run(lead_setup, "run-old-a")
    assert await tool_setup_run_runtime.on_access_decided(lead_setup, decided) is True
    assert lead_setup.task_manager.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    assert get_human_interaction_blocker(lead_setup.task_manager, TASK) is None
    lead_setup._send_task_error_response.assert_awaited_once()

    # 2. on_access_decided when an old unreadable row exists alongside an active access_request blocker returns False
    #    without raising or failing the task so access_request_runtime resumes immediately.
    lead_req = _make_lead("access-req")
    record_human_interaction_blocker(
        lead_req.task_manager, TASK, {"kind": ACCESS_REQUEST_BLOCKER, "request_ids": ["req-old-1"]}
    )
    _insert_legacy_setup_run(lead_req, "run-old-finished")
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.on_access_decided(lead_req, decided) is False
    assert "event=tool_setup_run_unreadable_skipped_for_access_decision" in caplog.text
    assert lead_req.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead_req._send_task_error_response.assert_not_awaited()

    # 3. handle_tool_setup_result on an unreadable active setup run fails the task cleanly without raising.
    lead_page = _make_lead("page-result")
    record_human_interaction_blocker(lead_page.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-p"})
    _insert_legacy_setup_run(lead_page, "run-old-p")
    info_p = lead_page.task_manager.get_task_info(TASK)
    page_result = ToolSetupResultV1(
        setup_request_id="setup-req-old-1",
        parent_task_id=TASK,
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        status="completed",
    )
    await handle_tool_setup_result(lead_page, page_result, info_p.header, info_p.meta)
    assert lead_page.task_manager.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    assert get_human_interaction_blocker(lead_page.task_manager, TASK) is None
    lead_page._send_task_error_response.assert_awaited_once()

    # 4. advance on an unreadable setup run fails the task cleanly without raising.
    lead_adv = _make_lead("advance-old")
    record_human_interaction_blocker(lead_adv.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-adv"})
    _insert_legacy_setup_run(lead_adv, "run-old-adv")
    assert await tool_setup_run_runtime.advance(lead_adv, "run-old-adv") is False
    assert lead_adv.task_manager.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    assert get_human_interaction_blocker(lead_adv.task_manager, TASK) is None
    lead_adv._send_task_error_response.assert_awaited_once()

    # 5. An older unreadable row on the same task must NOT kill a newer valid setup run when an unrelated
    #    decision or late page result arrives, and a terminal task's page result returns NO_RUN cleanly.
    lead_mixed = _make_lead("mixed-runs")
    _insert_legacy_setup_run(lead_mixed, "run-old-history")
    run_repository(lead_mixed).create(
        ToolSetupRunV1(
            run_id="run-new-valid",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            level="write",
            pieces=(
                RunPieceV1(
                    piece_id="access:cli:github",
                    tool_id="cli:github",
                    kind="access",
                    status="waiting",
                    request_id="req-new-valid",
                ),
            ),
        )
    )
    record_human_interaction_blocker(
        lead_mixed.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-new-valid"}
    )
    assert await tool_setup_run_runtime.on_access_decided(lead_mixed, decided) is False
    applied_mixed = await tool_setup_run_runtime.apply_page_result(lead_mixed, page_result)
    assert applied_mixed.outcome is tool_setup_run_runtime.PageResultOutcome.NO_RUN
    assert lead_mixed.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead_mixed._send_task_error_response.assert_not_awaited()

    # Terminal task with unreadable old setup row returns NO_RUN cleanly (so orphaned answer path runs).
    lead_term = _make_lead("terminal-page")
    _insert_legacy_setup_run(lead_term, "run-old-term")
    lead_term.task_manager.fail_task(TASK, "earlier failure", _now())
    applied_term = await tool_setup_run_runtime.apply_page_result(lead_term, page_result)
    assert applied_term.outcome is tool_setup_run_runtime.PageResultOutcome.NO_RUN


@pytest.mark.asyncio
async def test_c01_unreadable_historical_row_does_not_block_matching_decision_or_page_result_for_valid_run(
    lead: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: an unreadable finished setup row on a task does not stop a decision or page result reaching a readable run."""

    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_messages.contracts.credentials_v1 import ToolSetupResultV1

    lead._send_task_error_response = AsyncMock()
    _insert_legacy_setup_run(lead, "run-old-finished")
    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-new-readable",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            level="write",
            pieces=(
                RunPieceV1(
                    piece_id="access:cli:github",
                    tool_id="cli:github",
                    kind="access",
                    status="waiting",
                    request_id="req-new-readable",
                ),
                RunPieceV1(
                    piece_id="sign_in:cli:github",
                    tool_id="cli:github",
                    kind="sign_in",
                    status="waiting",
                    setup_request_id="setup-req-new-readable",
                ),
            ),
        )
    )
    record_human_interaction_blocker(
        lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-new-readable"}
    )
    # Keep advance from opening external pages during the decision check.
    monkeypatch.setattr(tool_setup_run_runtime, "advance", AsyncMock(return_value=False))

    matching_decision = AccessRequestV1(
        request_id="req-new-readable",
        team_id="team",
        kind=AccessRequestKind.ACCESS,
        requester_agent_id=AGENT_ID,
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )
    assert await tool_setup_run_runtime.on_access_decided(lead, matching_decision) is True
    after_decision = run_repository(lead).get("run-new-readable")
    assert after_decision is not None
    assert after_decision.pieces[0].status == DONE
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead._send_task_error_response.assert_not_awaited()

    matching_page = ToolSetupResultV1(
        setup_request_id="setup-req-new-readable",
        parent_task_id=TASK,
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        status="completed",
    )
    applied = await tool_setup_run_runtime.apply_page_result(lead, matching_page)
    assert applied.outcome is tool_setup_run_runtime.PageResultOutcome.APPLIED
    after_page = run_repository(lead).get("run-new-readable")
    assert after_page is not None
    assert after_page.pieces[1].status == DONE
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead._send_task_error_response.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_hook", ["_emit_activity", "review_objective_after_task_terminal"])
async def test_c02_c14_unreadable_setup_run_fail_post_write_error_still_notifies_and_clears_blocker(
    lead: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing_hook: str,
) -> None:
    """C02/C14: fail_task raising after FAILED was saved still clears blocker, notifies once, and logs one warning."""

    import sqlite3

    lead._send_task_error_response = AsyncMock()
    record_human_interaction_blocker(lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-post"})
    _insert_legacy_setup_run(lead, "run-old-post")

    orig = getattr(lead.task_manager, failing_hook)
    raised = [False]

    def _fail_once(*args: object, **kwargs: object) -> object:
        if not raised[0]:
            raised[0] = True
            raise sqlite3.OperationalError(f"sqlite busy in {failing_hook}")
        return orig(*args, **kwargs)

    monkeypatch.setattr(lead.task_manager, failing_hook, _fail_once)

    with caplog.at_level(logging.WARNING):
        for step in range(4):
            assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=100.0 + step * 100.0) == 0

    assert raised[0] is True
    assert get_human_interaction_blocker(lead.task_manager, TASK) is None
    assert paused_wait_resume.saved_as_failed(lead.task_manager, TASK) is True
    lead._send_task_error_response.assert_awaited_once()
    assert lead._send_task_error_response.await_args.args[3] == tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE
    assert "event=unreadable_wait_fail_post_write_error" in caplog.text
    assert "event=tool_setup_run_recovery_failed" not in caplog.text
    unreadable_warnings = [r for r in caplog.records if "event=tool_setup_run_unreadable_failed" in r.getMessage()]
    assert len(unreadable_warnings) == 1


@pytest.mark.asyncio
async def test_c02_c14_unreadable_setup_run_withdraws_waiting_requests_from_earlier_agent_id(
    lead: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02/C14: failing an unreadable setup run withdraws waiting requests created under an earlier agent id."""

    from custom_agents.access_runtime import register_task_access_cleanup, runtime_requests
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from storage.access_repository import AccessRepository

    lead._send_task_error_response = AsyncMock()
    register_task_access_cleanup(lead)
    store = AccessRepository(lead.task_manager.storage_settings)
    old_req = AccessRequestV1(
        request_id="req-old-agent-id",
        team_id="team",
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="earlier-agent-before-upgrade",
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.WAITING,
        created_at_utc=datetime.now(timezone.utc),
    )
    other_task_req = old_req.model_copy(
        update={"request_id": "req-other-task", "task_id": "other-task-still-running"}
    )
    store.create_request(old_req)
    store.create_request(other_task_req)

    record_human_interaction_blocker(lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-req"})
    _insert_legacy_setup_run(lead, "run-old-req")

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=100.0) == 0

    assert lead.task_manager.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    lead._send_task_error_response.assert_awaited_once()
    reloaded = store.get_request("req-old-agent-id")
    assert reloaded is not None
    assert reloaded.status is AccessRequestStatus.WITHDRAWN
    assert reloaded.decision_note in {
        "The task ended (failed) first.",
        tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE,
    }
    other = store.get_request("req-other-task")
    assert other is not None and other.status is AccessRequestStatus.WAITING

    # Fault isolation: a withdraw failure logs a warning without undoing the task's FAILED state or notification.
    task2 = "task-withdraw-error"
    assert lead.task_manager.add_task(
        Task(task_id=task2, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert lead.task_manager.get_next_task_to_process() == task2
    lead.task_manager.update_main_task_state(task2, ProgressState.IN_PROGRESS, _now())
    lead.task_manager.update_main_task_state(task2, ProgressState.WAITING, _now())
    store.create_request(old_req.model_copy(update={"request_id": "req-boom", "task_id": task2}))
    record_human_interaction_blocker(lead.task_manager, task2, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-boom"})
    _insert_legacy_setup_run(lead, "run-old-boom", task_id=task2)

    real_requests = runtime_requests(lead)

    class _FailingWithdrawRequests:
        service = real_requests.service

        def withdraw(self, request_id: str, *, why: str) -> object:
            raise RuntimeError("transient withdraw error")

    monkeypatch.setattr("custom_agents.access_runtime.runtime_requests", lambda _agent: _FailingWithdrawRequests())
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=200.0) == 0
    assert lead.task_manager.get_task_from_db(task2)["status"] == ProgressState.FAILED
    assert lead._send_task_error_response.await_count == 2
    assert "event=access_request_withdraw_failed" in caplog.text


@pytest.mark.asyncio
async def test_c02_c14_unreadable_setup_run_custody_lost_sends_no_message_and_keeps_record(
    lead: SimpleNamespace,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02/C14: RuntimeCustodyLost on TASK_RUNTIME sends no error response and leaves the new owner's wait intact."""

    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from storage.access_repository import AccessRepository

    lead._send_task_error_response = AsyncMock()
    store = AccessRepository(lead.task_manager.storage_settings)
    waiting_req = AccessRequestV1(
        request_id="req-custody-kept",
        team_id="team",
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="earlier-agent-id",
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.WRITE,
        reason="Need GitHub",
        task_id=TASK,
        status=AccessRequestStatus.WAITING,
        created_at_utc=datetime.now(timezone.utc),
    )
    store.create_request(waiting_req)
    record_human_interaction_blocker(lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-custody"})
    _insert_legacy_setup_run(lead, "run-old-custody")

    # A replacement agent takes over custody of the saved runtime row.
    new_owner = TaskManager(db_path=str(tmp_path / "manager.db"))
    new_owner.set_owner_identity("agent-lead-replacement", "TeamArchitect", "team", "TeamArchitect")
    assert new_owner.restore_runtime_state_for_owner_ids([AGENT_ID])

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead) == 0

    lead._send_task_error_response.assert_not_awaited()
    assert "event=unreadable_wait_custody_moved" in caplog.text
    assert "event=tool_setup_run_unreadable_failed" not in caplog.text
    assert new_owner.get_task_info(TASK) is not None
    assert new_owner.get_task_info(TASK).state == ProgressState.WAITING
    assert get_human_interaction_blocker(new_owner, TASK) == {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-custody"}
    kept = store.get_request("req-custody-kept")
    assert kept is not None and kept.status is AccessRequestStatus.WAITING


@pytest.mark.asyncio
async def test_f8_restart_after_failed_state_persisted_on_unreadable_setup_run_finishes_cleanup(
    tmp_path: Path,
) -> None:
    """F8: restarting right after _save_task_state_change saved FAILED for an unreadable setup row still archives and notifies."""

    db_path = str(tmp_path / "f8_setup.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("ta-1", "TeamArchitect", "team", "TeamArchitect")
    mgr1.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    mgr1.get_next_task_to_process()
    mgr1.update_main_task_state(TASK, ProgressState.WAITING, _now())
    record_human_interaction_blocker(mgr1, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-old-mid-fail"})
    lead1 = SimpleNamespace(id="ta-1", team_id="team", named_agent_type="TeamArchitect", task_manager=mgr1)
    _insert_legacy_setup_run(lead1, "run-old-mid-fail")
    mgr1._save_task_state_change(mgr1.get_task_info(TASK), ProgressState.FAILED, _now())

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("ta-2", "TeamArchitect", "team", "TeamArchitect")
    assert mgr2.restore_runtime_state_for_owner_ids(["ta-1"]) is not None
    send_err = AsyncMock()
    lead2 = SimpleNamespace(
        id="ta-2",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=mgr2,
        _send_task_error_response=send_err,
    )
    await tool_setup_run_runtime.resume_ended_setup_runs(lead2, now=PASS, at_start=True)
    assert mgr2.get_task_info(TASK) is None
    assert get_human_interaction_blocker(mgr2, TASK) is None
    assert mgr2.get_task_from_db(TASK)["status"] == ProgressState.FAILED
    send_err.assert_awaited_once()
    assert send_err.await_args.args[3] == tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE


@pytest.mark.asyncio
async def test_f9_setup_run_recovery_rebinds_agent_id_applies_decisions_and_handles_deleted_request_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F9: recovery rebinds waiting access pieces to a restarted lead id, applies decided rows, and closes deleted rows."""

    from custom_agents import access_runtime
    from custom_agents.tool_setup_runs import DONE, FAILED, PIECE_ACCESS, RUN_STOPPED, still_waits
    from custom_messages.contracts.access_v2 import AccessReviewChoice
    from custom_tools.providers.tool_setup import set_up_tools
    from tests.access_workflow_support import TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, lead_agent, pause_turn, the_run

    use_signed_contexts(monkeypatch)
    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)

    # Part 1: restart with a new lead agent_id rebinds requester_agent_id and applies a decision whose notice was lost.
    lead1 = lead_agent(tmp_path / "part1")
    old_lead_id = lead1.id
    lead1.task_manager.get_next_task_to_process()
    lead1.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, _now())
    broker_states(
        monkeypatch,
        {"cli:github": {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}},
    )
    tc1 = ToolCall("tu-f9-1", "set_up_tools")
    res1 = run_tool(lead1, set_up_tools, ["cli:github"], tc1, purpose="check github")
    assert res1["status"] == "waiting"
    await pause_turn(lead1, tc1.waits[0])
    run1 = the_run(lead1)
    req_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
    store = access_runtime.runtime_access(lead1).service.store
    assert store.get_request(req_id).requester_agent_id == old_lead_id

    # Restart on a new agent_id taking over old_lead_id's state.
    mgr2 = TaskManager(db_path=str(tmp_path / "part1" / "manager.db"))
    mgr2.set_owner_identity("ta-f9-2", "TeamArchitect", TEAM, "TeamArchitect")
    assert mgr2.restore_runtime_state_for_owner_ids([old_lead_id]) is not None
    lead2_attrs = {
        k: v
        for k, v in vars(lead1).items()
        if k not in ("_tool_setup_run_repository", "_access_workflow_service", "_tool_setup_run_locks", "_setup_run_check_after")
    }
    lead2_attrs["id"] = "ta-f9-2"
    lead2_attrs["task_manager"] = mgr2
    lead2 = SimpleNamespace(**lead2_attrs)

    await tool_setup_run_runtime.resume_ended_setup_runs(lead2, now=PASS, at_start=True)
    assert store.get_request(req_id).requester_agent_id == "ta-f9-2"
    assert run_repository(lead2).get(run1.run_id).agent_id == "ta-f9-2"

    # Decide directly in store (simulating lost notice); next recovery pass reconciles and applies DONE.
    access_runtime.runtime_requests(lead2).decide(req_id, reviewer=OWNER, choice=AccessReviewChoice.APPROVE, note="ok")
    await tool_setup_run_runtime.resume_ended_setup_runs(lead2, now=PASS + 120.0)
    run_after = run_repository(lead2).get(run1.run_id)
    assert next(p for p in run_after.pieces if p.kind == PIECE_ACCESS).status == DONE
    assert still_waits(run_after) is True  # sign_in page is still waiting

    # Part 2: deleted access_requests row under a tool_setup_run closes the piece with a warning and resumes the task.
    lead_del = lead_agent(tmp_path / "part2")
    lead_del.task_manager.get_next_task_to_process()
    lead_del.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, _now())
    broker_states(
        monkeypatch,
        {"cli:github": {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}},
    )
    tc_del = ToolCall("tu-f9-del", "set_up_tools")
    run_tool(lead_del, set_up_tools, ["cli:github"], tc_del, purpose="check github")
    await pause_turn(lead_del, tc_del.waits[0])
    run_del = the_run(lead_del)
    req_del = next(p.request_id for p in run_del.pieces if p.kind == PIECE_ACCESS)
    store_del = access_runtime.runtime_access(lead_del).service.store
    with store_del._connect() as conn:
        conn.execute("DELETE FROM access_requests WHERE request_id = ?", (req_del,))
        conn.commit()
    assert store_del.get_request(req_del) is None

    with caplog.at_level(logging.WARNING):
        resumed = await tool_setup_run_runtime.resume_ended_setup_runs(lead_del, now=PASS, at_start=True)
    assert resumed == 1
    assert "event=tool_setup_run_access_request_missing" in caplog.text
    settled_del = run_repository(lead_del).get(run_del.run_id)
    assert settled_del is not None and settled_del.status == RUN_STOPPED
    assert next(p for p in settled_del.pieces if p.kind == PIECE_ACCESS).status == FAILED
    assert lead_del.task_manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    note = lead_del.task_manager.read_runtime_resume_directive("task-lead") or ""
    assert "no longer exists" in note


@pytest.mark.asyncio
async def test_c24_reconcile_recovered_run_records_denial_seen_on_save_conflict_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C24(d): a denial first seen on a save-conflict retry inside _reconcile_recovered_run still closes its workflow step."""

    from custom_agents import access_runtime
    from custom_agents.access_workflows import workflow_service_for
    from custom_agents.tool_setup_runs import PIECE_ACCESS
    from custom_messages.contracts.access_v2 import AccessReviewChoice
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_tools.providers.tool_setup import set_up_tools
    from storage.tool_setup_run_repository import ToolSetupRunRepository
    from tests.access_workflow_support import TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, lead_agent, pause_turn, the_run

    use_signed_contexts(monkeypatch)
    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)

    lead1 = lead_agent(tmp_path / "c24_retry_deny")
    old_lead_id = lead1.id
    lead1.task_manager.get_next_task_to_process()
    lead1.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, _now())
    broker_states(
        monkeypatch,
        {"cli:github": {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}},
    )
    tc1 = ToolCall("tu-c24-retry", "set_up_tools")
    res1 = run_tool(lead1, set_up_tools, ["cli:github"], tc1, purpose="check github")
    assert res1["status"] == "waiting"
    await pause_turn(lead1, tc1.waits[0])
    run1 = the_run(lead1)
    assert run1.workflow_id is not None
    access_piece = next(p for p in run1.pieces if p.kind == PIECE_ACCESS)
    req_id = access_piece.request_id
    assert req_id is not None

    # Restart on a new lead agent_id so the initial reconcile modifies agent_id and calls save_setup_run_with_retry.
    mgr2 = TaskManager(db_path=str(tmp_path / "c24_retry_deny" / "manager.db"))
    mgr2.set_owner_identity("ta-c24-2", "TeamArchitect", TEAM, "TeamArchitect")
    assert mgr2.restore_runtime_state_for_owner_ids([old_lead_id]) is not None
    lead2_attrs = {
        k: v
        for k, v in vars(lead1).items()
        if k not in ("_tool_setup_run_repository", "_access_workflow_service", "_tool_setup_run_locks", "_setup_run_check_after")
    }
    lead2_attrs["id"] = "ta-c24-2"
    lead2_attrs["task_manager"] = mgr2
    lead2 = SimpleNamespace(**lead2_attrs)

    real_save = ToolSetupRunRepository.save
    conflict_injected = {"done": False}

    def _save_with_concurrent_denial(self, run):
        if not conflict_injected["done"]:
            conflict_injected["done"] = True
            # Concurrent update bumps the run version AND denies the access request before the retry runs.
            access_runtime.runtime_requests(lead2).decide(
                req_id, reviewer=OWNER, choice=AccessReviewChoice.DENY, note="no"
            )
            latest = self.get(run.run_id)
            assert latest is not None
            real_save(self, latest)
        return real_save(self, run)

    recorded_denials: list[str] = []
    real_record_denial = tool_setup_run_runtime.record_denial

    def _spy_record_denial(agent, run, request):
        recorded_denials.append(request.request_id)
        return real_record_denial(agent, run, request)

    monkeypatch.setattr(tool_setup_run_runtime, "record_denial", _spy_record_denial)
    monkeypatch.setattr(ToolSetupRunRepository, "save", _save_with_concurrent_denial)
    reconciled = await tool_setup_run_runtime._reconcile_recovered_run(lead2, run_repository(lead2).get(run1.run_id))
    assert conflict_injected["done"] is True
    assert recorded_denials == [req_id]
    assert reconciled.workflow_id == run1.workflow_id
    wf = workflow_service_for(lead2).repository.get(run1.workflow_id)
    assert wf is not None
    step = wf.step(access_piece.workflow_step_id)
    assert step.blocked_by_person is True
    assert step.state is WorkflowStepState.FAILED
