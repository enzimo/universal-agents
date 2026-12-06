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
from unittest.mock import AsyncMock

import pytest

from custom_agents import paused_wait_resume, tool_setup_run_runtime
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
