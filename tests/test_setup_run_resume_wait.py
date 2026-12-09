"""A task waiting to resume a finished setup run keeps its saved record until the turn resumes.

When a ``set_up_tools`` run ends while the task's paused turn is still in
memory, the answer waits for the task's lane. The task's saved record of the
wait (its ``tool_setup_run`` blocker) stays, marked, and only the answer the
resumed turn takes removes it, just before that turn runs
(``task_steering_runtime._resume_interrupted_task_turn``). Real TaskManager
and setup-run store (SQLite); the paused turn is a stand-in session and the
resumed turn a stub, so the tests see what is saved when the turn starts.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents import paused_wait_resume, runtime_recovery, task_steering_runtime, tool_setup_run_runtime
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    clear_answered_blocker,
    get_human_interaction_blocker,
    record_human_interaction_blocker,
    answer_held,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import resume_interrupted_task_turn
from custom_agents.tool_setup_run_runtime import run_repository
from custom_agents.tool_setup_runs import (
    DONE,
    RUN_FINISHED,
    TOOL_SETUP_RUN_KIND,
    TOOL_SETUP_RUN_RESPONSE_KIND,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, ProgressState, TaskSteeringStatus, TaskSteeringType
from custom_tools.tool_stop import ToolStop

TASK = "task-lead"
AGENT_ID = "agent-lead"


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
    """TeamLead with one task that is waiting (its turn paused)."""

    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(AGENT_ID, "TeamArchitect", "team", "TeamArchitect")
    assert manager.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST), MessageHeader(from_agent_id="gateway"), MessageMeta(),
        owner_person_id=None,
    )
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    manager.update_main_task_state(TASK, ProgressState.WAITING, _now())
    return SimpleNamespace(
        id=AGENT_ID,
        team_id="team",
        task_manager=manager,
        _interrupted_turn_sessions={},
        _pending_interrupt_responses={},
        _set_active_execution_context=lambda task_id: ToolStop(agent_id=AGENT_ID, task_id=task_id),
        _clear_active_execution_context=lambda: None,
        _refresh_self_agent_state=AsyncMock(),
        _logger=logging.getLogger("test.setup_run_resume_wait"),
    )


def pause_on_setup(
    agent: SimpleNamespace, run_id: str = "run-1", interrupt_id: str = "i1", *, task_id: str = TASK, page: str = DONE
) -> None:
    """set_up_tools paused the turn: its run (one sign-in page, ``page``), its record and the live session."""

    record_human_interaction_blocker(
        agent.task_manager, task_id, {"kind": TOOL_SETUP_RUN_KIND, "run_id": run_id, "interrupt_id": interrupt_id}
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id=run_id, team_id="team", person_id="user-1", task_id=task_id, agent_id=agent.id,
            agent_type="TeamArchitect", tool_ids=("cli:github",), interrupt_id=interrupt_id,
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status=page, attempt=1),),
        )
    )
    agent._interrupted_turn_sessions[task_id] = SimpleNamespace(
        task_id=task_id, interrupts=[SimpleNamespace(interrupt_id=interrupt_id)],
        strands=SimpleNamespace(replace_before_next_turn=True),
    )


def record_of(agent: SimpleNamespace) -> dict | None:
    return get_human_interaction_blocker(agent.task_manager, TASK)


def answer(interrupt_id: str, run_id: str) -> TaskSteering:
    return TaskSteering(
        steering_id=f"tool_setup_resume_{run_id}",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=TASK,
        interrupt_responses=[
            {"interrupt_id": interrupt_id, "response": {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": run_id}}
        ],
        status=TaskSteeringStatus.PENDING,
    )


def stub_turn(monkeypatch: pytest.MonkeyPatch, agent: SimpleNamespace, then=None) -> list:
    """The resumed turn: it records the task's record when it starts, then does ``then``."""

    seen: list = []

    async def run_resumed_turn(_agent, session, steering, task_info, response_blocks, tool_stop):
        seen.append(record_of(agent))
        if then is not None:
            then()
        return None

    monkeypatch.setattr(task_steering_runtime, "_run_resumed_turn", run_resumed_turn)
    return seen


# -- the record stays until the turn resumes ---------------------------------------------


@pytest.mark.asyncio
async def test_a_run_ending_with_a_live_turn_marks_the_record_and_holds_the_answer(lead, woken) -> None:
    pause_on_setup(lead)

    await tool_setup_run_runtime.advance(lead, "run-1")

    record = record_of(lead)
    assert record["run_id"] == "run-1" and answer_held(record, AGENT_ID)
    [held] = lead._pending_interrupt_responses[TASK].interrupt_responses
    assert held == {"interrupt_id": "i1", "response": {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": "run-1"}}
    assert woken == [lead]
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    assert TASK not in lead.task_manager.task_state.task_queue


@pytest.mark.asyncio
async def test_the_answered_record_is_removed_just_before_the_resumed_turn_runs(lead, woken, monkeypatch) -> None:
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    seen = stub_turn(monkeypatch, lead)

    await resume_interrupted_task_turn(lead, TASK)

    assert seen == [None]
    assert record_of(lead) is None


@pytest.mark.parametrize(("interrupt_id", "run_id"), [("i1", "run-2"), ("i2", "run-1")], ids=["another run", "another interrupt"])
@pytest.mark.asyncio
async def test_an_answer_for_another_wait_leaves_the_record(lead, woken, monkeypatch, interrupt_id, run_id) -> None:
    pause_on_setup(lead)
    lead._pending_interrupt_responses[TASK] = answer(interrupt_id, run_id)
    seen = stub_turn(monkeypatch, lead)

    await resume_interrupted_task_turn(lead, TASK)

    assert [item["run_id"] for item in seen] == ["run-1"]
    assert record_of(lead)["run_id"] == "run-1"


@pytest.mark.asyncio
async def test_a_new_pause_in_the_resumed_turn_keeps_its_own_record(lead, woken, monkeypatch) -> None:
    """The resumed turn calls set_up_tools again; its new record must survive the old answer's cleanup."""
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")

    def pause_again() -> None:
        record_human_interaction_blocker(
            lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-2", "interrupt_id": "i2"}
        )

    seen = stub_turn(monkeypatch, lead, then=pause_again)

    await resume_interrupted_task_turn(lead, TASK)

    assert seen == [None]
    record = record_of(lead)
    assert record["run_id"] == "run-2" and not answer_held(record)


ACCESS_RECORD = {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": "req-1", "access_request_ids": ["req-1"], "interrupt_id": "i1"}
SETUP_RECORD = {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1", "interrupt_id": "i1"}


@pytest.mark.parametrize(
    ("record", "answers", "removed"),
    [
        (ACCESS_RECORD, [("i1", {"access_request_id": "req-1", "status": "granted"})], True),
        (ACCESS_RECORD, [("i1", {"access_request_id": "req-2"})], False),
        (ACCESS_RECORD, [("i2", {"access_request_id": "req-1"})], False),
        (SETUP_RECORD, [("i1", {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": "run-1"})], True),
        (SETUP_RECORD, [("i1", {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": "run-2"})], False),
        (SETUP_RECORD, [("i1", {"access_request_id": "req-1"})], False),
        (SETUP_RECORD, [], False),
    ],
    ids=[
        "access answered", "another request", "another interrupt",
        "setup answered", "another run", "an access answer", "no structured answer",
    ],
)
def test_only_the_answer_a_record_waits_for_removes_it(lead, record, answers, removed) -> None:
    record_human_interaction_blocker(lead.task_manager, TASK, record)

    assert clear_answered_blocker(lead.task_manager, TASK, answers) is removed
    assert (record_of(lead) is None) is removed


# -- once only -----------------------------------------------------------------------------


def ended(agent: SimpleNamespace, run_id: str = "run-1") -> ToolSetupRunV1:
    """The stored run, saved as finished (what ``advance`` saves before it resumes the task)."""

    repository = run_repository(agent)
    return repository.save(repository.get(run_id).model_copy(update={"status": RUN_FINISHED}))


@pytest.mark.asyncio
async def test_a_run_seen_ending_twice_at_once_answers_the_paused_turn_once(lead, woken) -> None:
    pause_on_setup(lead)
    run = ended(lead)

    results = await asyncio.gather(*(tool_setup_run_runtime._resume(lead, run) for _ in range(2)))

    assert sorted(results) == [False, True]
    assert woken == [lead]
    assert answer_held(record_of(lead), AGENT_ID)


@pytest.mark.asyncio
async def test_without_a_live_turn_two_resumes_at_once_queue_the_task_once(lead, woken, monkeypatch) -> None:
    pause_on_setup(lead)
    lead._interrupted_turn_sessions.clear()  # the paused turn is gone
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: {"status": "ready", "run": run.run_id})
    run = ended(lead)

    results = await asyncio.gather(*(tool_setup_run_runtime._resume(lead, run) for _ in range(2)))

    manager = lead.task_manager
    assert sorted(results) == [False, True]
    assert record_of(lead) is None
    assert list(manager.task_state.task_queue) == [TASK]
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    note = manager.read_runtime_resume_directive(TASK)
    assert note.count('"run": "run-1"') == 1 and note.startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
    resumes = [entry for entry in manager.get_task_history_entries(TASK, limit=None)
               if (entry.details or {}).get("event") == "tool_setup_run_resume"]
    assert len(resumes) == 1


# -- answers a paused turn cannot take (A3) ---------------------------------------------------

RESULT = {"status": "ready", "tools": [{"tool_id": "cli:github", "ready": True}]}


def another_waiting_task(agent: SimpleNamespace, task_id: str) -> None:
    """A second task of the agent whose turn paused too."""

    manager = agent.task_manager
    assert manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST), MessageHeader(from_agent_id="gateway"), MessageMeta(),
        owner_person_id=None,
    )
    assert manager.get_next_task_to_process() == task_id
    manager.update_main_task_state(task_id, ProgressState.WAITING, _now())


def queue_another_task(agent: SimpleNamespace) -> None:
    """Other work already waits in the queue, so 'at the front' means something."""

    assert agent.task_manager.add_task(
        Task(task_id="other", task_type=MessageMetaType.REQUEST), MessageHeader(from_agent_id="gateway"), MessageMeta(),
        owner_person_id=None,
    )
    assert list(agent.task_manager.task_state.task_queue) == ["other"]


def resumed_from_note(agent: SimpleNamespace, note_start: str) -> None:
    """The no-live-turn path: note, runnable, at the front of the queue, record removed, once."""

    manager = agent.task_manager
    assert record_of(agent) is None
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == [TASK, "other"]
    assert manager.read_runtime_resume_directive(TASK).startswith(note_start)


@pytest.mark.asyncio
async def test_a_held_answer_whose_paused_turn_is_gone_resumes_the_task_from_a_note(lead, woken, monkeypatch, caplog) -> None:
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: RESULT)
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    queue_another_task(lead)
    lead._interrupted_turn_sessions.clear()  # the paused turn ended after its answer was held
    seen = stub_turn(monkeypatch, lead)

    with caplog.at_level(logging.WARNING):
        assert await resume_interrupted_task_turn(lead, TASK) is None

    assert seen == [], "no turn to resume"
    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert '"status": "ready"' in lead.task_manager.read_runtime_resume_directive(TASK)
    assert "event=tool_setup_answer_not_taken" in caplog.text and "why=paused_turn_gone" in caplog.text


@pytest.mark.asyncio
async def test_an_answer_the_sdk_cannot_take_resumes_the_task_from_a_note_and_drops_the_turn(
    lead, woken, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: RESULT)
    monkeypatch.setattr(task_steering_runtime, "_build_interrupt_response_blocks", lambda session, steering: [])
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    queue_another_task(lead)
    session = lead._interrupted_turn_sessions[TASK]
    seen = stub_turn(monkeypatch, lead)

    with caplog.at_level(logging.WARNING):
        assert await resume_interrupted_task_turn(lead, TASK) is None

    assert seen == []
    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert TASK not in lead._interrupted_turn_sessions and session.strands.replace_before_next_turn
    assert "why=answer_not_converted" in caplog.text and "event=tool_setup_paused_turn_dropped" in caplog.text
    events = [(entry.details or {}).get("event") for entry in lead.task_manager.get_task_history_entries(TASK, limit=None)]
    assert "task_steering_interrupt_response_empty" in events and "tool_setup_run_resume" in events


@pytest.mark.asyncio
async def test_a_held_answer_for_a_run_that_is_not_stored_resumes_saying_so(lead, woken, monkeypatch, caplog) -> None:
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    queue_another_task(lead)
    # The answer names a run the store does not have (its row is gone).
    record_human_interaction_blocker(lead.task_manager, TASK, {**record_of(lead), "run_id": "run-gone"})
    lead._pending_interrupt_responses[TASK] = answer("i1", "run-gone")
    lead._interrupted_turn_sessions.clear()

    with caplog.at_level(logging.WARNING):
        await resume_interrupted_task_turn(lead, TASK)

    resumed_from_note(lead, tool_setup_run_runtime.RUN_NOT_FOUND_NOTE)
    assert "event=tool_setup_run_not_found" in caplog.text and "run_id=run-gone" in caplog.text


def text_answer() -> TaskSteering:
    return TaskSteering(
        steering_id="answer-1", steering_type=TaskSteeringType.INTERRUPT_RESPONSE, target_task_id=TASK,
        guidance_text="Use the work account.", status=TaskSteeringStatus.PENDING,
    )


@pytest.mark.parametrize("branch", ["paused_turn_gone", "answer_not_converted"])
@pytest.mark.asyncio
async def test_other_answers_keep_their_handling_in_those_branches(lead, woken, monkeypatch, branch) -> None:
    access = {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": "req-1", "interrupt_id": "i1"}
    record_human_interaction_blocker(lead.task_manager, TASK, access)
    lead._pending_interrupt_responses[TASK] = text_answer()
    if branch == "answer_not_converted":
        lead._interrupted_turn_sessions[TASK] = SimpleNamespace(
            task_id=TASK, interrupts=[SimpleNamespace(interrupt_id="i1")], strands=SimpleNamespace(replace_before_next_turn=True)
        )
        monkeypatch.setattr(task_steering_runtime, "_build_interrupt_response_blocks", lambda session, steering: [])

    await resume_interrupted_task_turn(lead, TASK)

    assert record_of(lead) == access
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    assert not lead.task_manager.task_state.task_queue and not woken


@pytest.mark.asyncio
async def test_a_failure_while_resuming_from_a_note_leaves_the_record_for_recovery(lead, woken, monkeypatch, caplog) -> None:
    """Review C06: the handoff runs in the drain; raising there would hold back every other task."""
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    lead._interrupted_turn_sessions.clear()

    async def unreadable(agent, run_id):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(tool_setup_run_runtime, "_load", unreadable)

    with caplog.at_level(logging.WARNING):
        assert await resume_interrupted_task_turn(lead, TASK) is None

    # The record stays for recovery, without its mark: no paused turn waits for
    # the answer any more (review F1/F3), so the stuck check may report the task.
    record = record_of(lead)
    assert record["run_id"] == "run-1" and not answer_held(record)
    assert not lead.task_manager.task_state.task_queue
    assert "event=tool_setup_answer_not_taken_failed" in caplog.text and "error_type=RuntimeError" in caplog.text


# -- recovery at start and on each scheduler pass (A4) ----------------------------------------

PASS = 100.0  # a scheduler pass's monotonic time, past any earlier pacing


@pytest.fixture(autouse=True)
def settled_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs saved by a test count as settled; the grace for runs between two steps has its own test."""

    monkeypatch.setattr(tool_setup_run_runtime, "RECENT_RUN_SECONDS", 0.0)


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", lambda agent, run: RESULT)


def count_reads(monkeypatch: pytest.MonkeyPatch) -> list:
    """Calls of the recovery's read of the agent's setup-run records, so a test sees that a pass looked."""

    reads: list = []
    original = tool_setup_run_runtime._setup_run_waits
    monkeypatch.setattr(tool_setup_run_runtime, "_setup_run_waits", lambda agent: reads.append(1) or original(agent))
    return reads


@pytest.mark.asyncio
async def test_a_pass_answers_a_live_turn_whose_run_ended_without_resuming_it(lead, woken, caplog) -> None:
    pause_on_setup(lead)
    ended(lead)  # saved as ended, but the wake-up was lost

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    assert answer_held(record_of(lead), AGENT_ID) and TASK in lead._pending_interrupt_responses
    assert woken == [lead]
    assert "event=tool_setup_run_recovered" in caplog.text and "why=not_resumed" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_resumes_a_task_with_no_live_turn_from_a_note(lead, woken, results) -> None:
    pause_on_setup(lead)
    ended(lead)
    queue_another_task(lead)
    lead._interrupted_turn_sessions.clear()

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    resumed_from_note(lead, tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert woken == [lead]


@pytest.mark.asyncio
async def test_a_pass_resumes_a_task_whose_run_is_not_stored_and_drops_its_paused_turn(lead, woken, caplog) -> None:
    """stage_run records the wait before start_run opens it; a missing run never ends on its own."""
    pause_on_setup(lead)
    queue_another_task(lead)
    record_human_interaction_blocker(lead.task_manager, TASK, {**record_of(lead), "run_id": "run-gone"})

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    resumed_from_note(lead, tool_setup_run_runtime.RUN_NOT_FOUND_NOTE)
    assert TASK not in lead._interrupted_turn_sessions
    assert "event=tool_setup_run_not_found" in caplog.text and "run_id=run-gone" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_leaves_an_answer_held_for_a_busy_lane_alone(lead, woken) -> None:
    """The companion of the stuck-task test: the per-pass recovery must not resume a held answer twice."""
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    woken.clear()

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert answer_held(record_of(lead), AGENT_ID) and TASK in lead._pending_interrupt_responses
    assert not woken and not lead.task_manager.task_state.task_queue


@pytest.mark.asyncio
async def test_a_pass_finishes_a_run_whose_advance_was_lost(lead, woken, caplog) -> None:
    """Review C04: the last page's result was saved, but the run was never settled."""
    pause_on_setup(lead)  # its one page is done; the run is still saved as waiting

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1

    assert run_repository(lead).get("run-1").status == RUN_FINISHED
    assert answer_held(record_of(lead), AGENT_ID) and woken == [lead]
    assert "event=tool_setup_run_advanced_on_recovery" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_never_touches_another_agents_run(lead, woken) -> None:
    """Only this agent's tasks are read; a run of a task it does not hold is left to its holder."""
    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-elsewhere", team_id="team", person_id="user-1", task_id="task-of-another-agent",
            agent_id="agent-other", agent_type="TeamArchitect", tool_ids=("cli:github",), interrupt_id="i9",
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
    """Review C05 / F2 / C02: a single-write failure keeps the record intact on disk and the next pass resumes once."""
    pause_on_setup(lead)
    ended(lead)
    lead._interrupted_turn_sessions.clear()
    manager = lead.task_manager
    persist_fails_once(monkeypatch, manager)

    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0
    assert record_of(lead) == {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1", "interrupt_id": "i1"}
    assert manager.get_task_info(TASK).state == ProgressState.WAITING
    assert manager.read_runtime_resume_directive(TASK) is None
    assert list(manager.task_state.task_queue) == []
    assert "event=tool_setup_run_recovery_failed" in caplog.text

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 61) == 1

    assert record_of(lead) is None
    assert list(manager.task_state.task_queue) == [TASK]
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert manager.read_runtime_resume_directive(TASK).count(tool_setup_run_runtime.RUN_ENDED_NOTE) == 1
    resumes = [entry for entry in manager.get_task_history_entries(TASK, limit=None)
               if (entry.details or {}).get("event") == "tool_setup_run_resume"]
    assert len(resumes) == 1


# -- where recovery runs ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_draining_agents_scheduler_pass_still_runs_setup_run_recovery(monkeypatch, caplog) -> None:
    """Review EVD-03: the real scheduler pass of an agent that drains for another message contract still runs the
    setup-run recovery, so a run that ends while it drains resumes its own task (the drain test below shows what
    that recovery then does)."""

    from custom_agents import scheduled_runtime
    from custom_agents.contract_drain_state import ContractDrain
    from tests.test_schedule_tools import _LoopAgent

    agent = _LoopAgent(can_start=False)
    agent._contract_drain = ContractDrain(reason="another message contract", started_at=datetime.now(timezone.utc))
    calls: list = []

    async def recover(item):
        calls.append(item)
        return 0

    async def nothing(_agent):
        return None

    monkeypatch.setattr(scheduled_runtime, "resume_ended_setup_runs", recover)
    monkeypatch.setattr(scheduled_runtime, "resume_decided_access_waits", nothing)
    monkeypatch.setattr(scheduled_runtime, "take_over_orphaned_work", nothing)
    monkeypatch.setattr(scheduled_runtime, "report_stuck_tasks", nothing)

    with caplog.at_level(logging.ERROR):
        await scheduled_runtime._scheduler_pass(agent, {}, asyncio.sleep)

    assert calls == [agent]
    assert "event=setup_run_recovery_failed" not in caplog.text


# -- project review fixes: a mark only while its answer is held; a failed resume is retried ----


def persist_fails_once(monkeypatch: pytest.MonkeyPatch, manager: TaskManager) -> None:
    """The next runtime-state save raises, as when the database is locked; later saves work."""

    original = manager._persist_runtime_state
    failures = [RuntimeError("database is locked")]

    def persist(*args, **kwargs):
        if failures:
            raise failures.pop()
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_persist_runtime_state", persist)


@pytest.mark.asyncio
async def test_a_failed_save_of_the_mark_leaves_the_record_unmarked_for_recovery(lead, woken, monkeypatch) -> None:
    """Review F1 (GEN-1): a mark saved without its answer would hide a stranded task from the stuck check."""
    pause_on_setup(lead)
    persist_fails_once(monkeypatch, lead.task_manager)

    with pytest.raises(RuntimeError):
        await tool_setup_run_runtime.advance(lead, "run-1")

    assert record_of(lead) == {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-1", "interrupt_id": "i1"}
    assert TASK not in lead._pending_interrupt_responses and not woken
    # The next pass answers the paused turn, once.
    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 1
    assert answer_held(record_of(lead), AGENT_ID) and TASK in lead._pending_interrupt_responses
    assert woken == [lead]
    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS + 61) == 0


@pytest.mark.asyncio
async def test_a_dropped_turn_takes_the_mark_with_it_even_when_the_resume_then_fails(lead, woken, monkeypatch) -> None:
    """Review F3 (CRIT-1): no paused turn and no answer, so nothing may claim an answer is held."""
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    lead._interrupted_turn_sessions.clear()  # the paused turn ended after its answer was held

    def unreadable(agent, run):
        raise RuntimeError("the catalog could not be read")

    monkeypatch.setattr(tool_setup_run_runtime, "outcome_for", unreadable)

    assert await resume_interrupted_task_turn(lead, TASK) is None

    record = record_of(lead)
    assert record["run_id"] == "run-1" and not answer_held(record)


@pytest.mark.asyncio
async def test_start_recovery_removes_every_mark_even_when_it_cannot_resume_the_task_yet(lead, woken, monkeypatch, caplog) -> None:
    """Review F4 (GEN-2): an agent whose id is fixed in its configuration keeps that id across a restart."""
    pause_on_setup(lead)
    await tool_setup_run_runtime.advance(lead, "run-1")
    lead._interrupted_turn_sessions.clear()
    lead._pending_interrupt_responses.clear()  # the restart: same agent id, nothing in memory

    async def unreadable(agent, run_id):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(tool_setup_run_runtime, "_load", unreadable)

    with caplog.at_level(logging.INFO):
        await runtime_recovery._clear_stale_wait_answer_marks(lead)
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS, at_start=True) == 0

    assert not answer_held(record_of(lead)), "the stuck check can report it if recovery keeps failing"
    assert "event=wait_answer_marks_cleared" in caplog.text


@pytest.mark.parametrize("marked", [True, False], ids=["marked record", "unmarked record"])
@pytest.mark.asyncio
async def test_a_resumed_turn_holding_the_setup_interrupt_ends_only_a_marked_record(lead, woken, monkeypatch, marked) -> None:
    """Review F5 (CONC-2): another answer replaced the held setup answer, but the run has ended.

    ``set_up_tools`` re-reads the run, so the turn still gets its result. An
    unmarked record's run still waits; that record must stay to resume the
    task later.
    """
    pause_on_setup(lead, page="done" if marked else "waiting")
    if marked:
        await tool_setup_run_runtime.advance(lead, "run-1")
    lead._pending_interrupt_responses[TASK] = text_answer()  # replaces the held answer, if any
    seen = stub_turn(monkeypatch, lead)

    await resume_interrupted_task_turn(lead, TASK)

    if marked:
        assert seen == [None] and record_of(lead) is None
    else:
        assert [item["run_id"] for item in seen] == ["run-1"] and record_of(lead)["run_id"] == "run-1"


def test_an_answer_replacing_a_held_setup_answer_is_logged(lead, caplog) -> None:
    """Review F5 (CONC-2)."""
    lead._pending_interrupt_responses[TASK] = answer("i1", "run-1")

    with caplog.at_level(logging.WARNING):
        task_steering_runtime._note_replaced_setup_answer(lead, TASK, text_answer())
        task_steering_runtime._note_replaced_setup_answer(lead, "task-without-a-held-answer", text_answer())

    assert caplog.text.count("event=tool_setup_answer_replaced") == 1
    assert f"task_id={TASK}" in caplog.text and "replaced_steering_id=tool_setup_resume_run-1" in caplog.text


@pytest.mark.asyncio
async def test_a_pass_skips_a_finished_task_that_still_has_a_record(lead, woken, monkeypatch) -> None:
    """Review F9 (EVD-04): a finished task never resumes; ending a task normally removes its record too."""
    pause_on_setup(lead)
    ended(lead)
    lead._interrupted_turn_sessions.clear()
    lead.task_manager.update_main_task_state(TASK, ProgressState.COMPLETED, _now())
    reads = count_reads(monkeypatch)

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=PASS) == 0

    assert reads == [1]
    assert record_of(lead) is not None and not lead.task_manager.task_state.task_queue and not woken


# A draining agent (contract drain) ---------------------------------------------------------------------------
#
# Brief A4 and the messaging project's rule: an agent whose process runs another message contract finishes what
# it already holds and takes over nothing. Setup-run recovery reads only the agent's own tasks and starts no
# agent, like resume_decided_access_waits, so it needs no drain check of its own (plan decision D6).

OWN_TASK, LATER_TASK, GONE_TASK = "task-own", "task-own-later", "task-of-a-gone-lead"
DRAINING_LEAD, GONE_LEAD = "lead-draining", "lead-gone"


def _saved_setup_waits(tmp_path: Path, owner: str, *waits: tuple[str, str, bool]) -> None:
    """A TeamLead process saved tasks paused on set_up_tools, each ``(task id, run id, run ended)``, and stopped.

    One TaskManager saves all of an owner's tasks, because each save replaces that owner's snapshot in the shared
    store. A run that has not ended still waits for its page.
    """

    manager = TaskManager(db_path=str(tmp_path / "instance.db"))
    manager.set_owner_identity(owner, owner, "team", "TeamArchitect")
    stopped = SimpleNamespace(id=owner, task_manager=manager, _interrupted_turn_sessions={})
    for task_id, run_id, run_ended in waits:
        assert manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST), MessageHeader(from_agent_id="gateway"),
            MessageMeta(), owner_person_id=None,
        )
        assert manager.get_next_task_to_process() == task_id
        manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, _now())
        manager.update_main_task_state(task_id, ProgressState.WAITING, _now())
        pause_on_setup(stopped, run_id, f"i-{run_id}", task_id=task_id, page=DONE if run_ended else "waiting")
        if run_ended:
            ended(stopped, run_id)
    manager._persist_runtime_state()


def _starting_lead(tmp_path: Path, *, draining: bool) -> SimpleNamespace:
    """The draining lead's process starts again with the same agent id (custody tests' starting agent)."""

    from custom_agents.contract_drain_state import ContractDrain

    manager = TaskManager(db_path=str(tmp_path / "instance.db"))
    manager.set_owner_identity(DRAINING_LEAD, DRAINING_LEAD, "team", "TeamArchitect")
    agent = SimpleNamespace(
        id=DRAINING_LEAD, team_id="team", named_agent_type="TeamArchitect", same_role_runtime_takeover_enabled=True,
        task_manager=manager, _logger=logging.getLogger("test.setup_run_resume_wait"),
        deferred_inbox=SimpleNamespace(stored_team_id=AsyncMock(return_value=None),
                                       restore_role=AsyncMock(return_value=False),
                                       restore=AsyncMock(return_value=False)),
        _recovery_retry_deadline_seconds=lambda: None, _interrupted_turn_sessions={}, _pending_interrupt_responses={},
    )
    if draining:
        # The stricter drain of a pool worker, which holds back tasks it never started (critique C04); a lead's own
        # drain holds back nothing.
        agent._contract_drain = ContractDrain(reason="another message contract", started_at=datetime.now(timezone.utc),
                                              holds_back_unstarted=True)
    return agent


def _left_to_the_gone_lead(agent: SimpleNamespace) -> None:
    """The gone lead's task is neither taken over nor resumed: it stays saved under that lead, its run ended."""

    manager = agent.task_manager
    assert manager.get_task_info(GONE_TASK) is None
    saved = {row.owner_agent_id for row in manager.runtime_state_store.peek_task_runtime_by_role("team", "TeamArchitect")}
    assert GONE_LEAD in saved
    assert run_repository(agent).get("run-gone").status == RUN_FINISHED


@pytest.mark.asyncio
@pytest.mark.parametrize("draining", [True, False], ids=["draining", "not_draining"])
async def test_a_draining_agent_resumes_its_own_ended_setup_runs_and_takes_over_no_other(
    tmp_path, monkeypatch, woken, results, draining, caplog
) -> None:
    from custom_agents import runtime_recovery
    from custom_agents.lease_loss_wind_down import may_start_next_task

    # The draining lead saved two tasks: one whose run ended while it was down, one whose run still waits.
    _saved_setup_waits(tmp_path, DRAINING_LEAD, (OWN_TASK, "run-own", True), (LATER_TASK, "run-own-later", False))
    _saved_setup_waits(tmp_path, GONE_LEAD, (GONE_TASK, "run-gone", True))
    # The other lead is gone: a fresh non-draining replacement (with no own saved work) takes it over.
    monkeypatch.setattr(runtime_recovery, "gone_owner_ids",
                        AsyncMock(side_effect=lambda _agent, ids, **_kw: [owner for owner in ids if owner == GONE_LEAD]))
    monkeypatch.setattr(runtime_recovery, "tell_task_about_its_restarts", AsyncMock())
    agent = _starting_lead(tmp_path, draining=draining)
    manager = agent.task_manager

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(agent)
    # C10: Startup WorkLedger terminal reconciliation must succeed with zero pickle/reconcile warnings.
    assert "work_ledger_terminal_reconcile_failed" not in caplog.text

    if not draining:
        # Phase 4 Step 1 C08 Option a: an agent with its own saved state restores its own work first
        # (resuming OWN_TASK), while a fresh non-draining replacement without own saved state takes
        # over GONE_LEAD's saved work and resumes GONE_TASK.
        assert list(manager.task_state.task_queue) == [OWN_TASK]
        assert manager.read_runtime_resume_directive(OWN_TASK).startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
        replacement = _starting_lead(tmp_path, draining=False)
        replacement.id = "lead-fresh-replacement"
        replacement.task_manager.set_owner_identity(
            "lead-fresh-replacement", "lead-fresh-replacement", "team", "TeamArchitect"
        )
        with caplog.at_level(logging.WARNING):
            await runtime_recovery.recover_runtime_after_restart(replacement)
        assert "work_ledger_terminal_reconcile_failed" not in caplog.text
        assert list(replacement.task_manager.task_state.task_queue) == [GONE_TASK]
        assert replacement.task_manager.read_runtime_resume_directive(GONE_TASK).startswith(
            tool_setup_run_runtime.RUN_ENDED_NOTE
        )
        return

    # At start: its own task whose run ended resumes from a note, once, at the front of its queue, without waking
    # the drain; the task whose run still waits keeps waiting.
    assert list(manager.task_state.task_queue) == [OWN_TASK]
    assert get_human_interaction_blocker(manager, OWN_TASK) is None
    assert manager.get_task_info(OWN_TASK).state == ProgressState.ACCEPTED
    assert manager.read_runtime_resume_directive(OWN_TASK).startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert get_human_interaction_blocker(manager, LATER_TASK)["run_id"] == "run-own-later"
    assert woken == []
    _left_to_the_gone_lead(agent)

    # C22: A fresh draining replacement with NO saved work of its own must also refuse to adopt
    # GONE_LEAD's saved work on startup (proving is_contract_draining blocks _take_over_saved_tasks).
    draining_replacement = _starting_lead(tmp_path, draining=True)
    draining_replacement.id = "lead-fresh-draining-replacement"
    draining_replacement.task_manager.set_owner_identity(
        "lead-fresh-draining-replacement", "lead-fresh-draining-replacement", "team", "TeamArchitect"
    )
    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(draining_replacement)
    assert "work_ledger_terminal_reconcile_failed" not in caplog.text
    assert list(draining_replacement.task_manager.task_state.task_queue) == []
    _left_to_the_gone_lead(draining_replacement)

    # Critique C07: the run the waiting task holds ends after the start, with no wake-up reaching the agent, while
    # it drains. Only the scheduler pass resumes that task: once, from a note, and still not the gone lead's.
    ended(agent, "run-own-later")
    reads = count_reads(monkeypatch)
    past_the_pacing = agent._setup_run_check_after + 1  # The start set the pass's pacing from the real clock.
    assert await tool_setup_run_runtime.resume_ended_setup_runs(agent, now=past_the_pacing) == 1
    assert reads == [1], "the pass read the records"
    assert list(manager.task_state.task_queue) == [LATER_TASK, OWN_TASK]
    assert get_human_interaction_blocker(manager, LATER_TASK) is None
    assert manager.read_runtime_resume_directive(LATER_TASK).startswith(tool_setup_run_runtime.RUN_ENDED_NOTE)
    assert woken == [agent]
    _left_to_the_gone_lead(agent)
    assert await tool_setup_run_runtime.resume_ended_setup_runs(agent, now=agent._setup_run_check_after + 1) == 0
    assert reads == [1, 1] and list(manager.task_state.task_queue) == [LATER_TASK, OWN_TASK]

    # Critique C04: even a drain that holds back unstarted tasks starts a resumed one, which ran before.
    assert await may_start_next_task(agent) is True
    assert manager.add_task(
        Task(task_id="task-never-started", task_type=MessageMetaType.REQUEST), MessageHeader(from_agent_id="gateway"),
        MessageMeta(), owner_person_id=None,
    )
    for resumed in (LATER_TASK, OWN_TASK):
        manager.task_state.task_queue.remove(resumed)
    assert await may_start_next_task(agent) is False


# -- #206 / B3 / C08: setup-run blocker saved before WAITING ----------------------------------


@pytest.mark.asyncio
async def test_c09_decision_in_flight_in_complete_access_steps_while_turn_pauses(
    tmp_path: Path, woken: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: advance() settled a new run (empty interrupt_id) and blocked in complete_access_steps while
    stage_run ran; _resume must reload the run under lock so it sees interrupt_id and holds the answer."""

    from custom_tools.runtime_context import task_work

    manager = TaskManager(db_path=str(tmp_path / "c09.db"))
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
        _interrupted_turn_sessions={},
        _pending_interrupt_responses={},
        _set_active_execution_context=lambda tid: ToolStop(agent_id=AGENT_ID, task_id=tid),
        _clear_active_execution_context=lambda: None,
        _refresh_self_agent_state=AsyncMock(),
        _logger=logging.getLogger("test.setup_run_c09"),
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        mid_turn_steering_config={},
    )
    # New run: interrupt_id is empty until stage_run persists it.
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id="run-c09",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            interrupt_id="",
            pieces=(RunPieceV1(piece_id="access", tool_id="cli:github", kind="access", status=DONE, attempt=1),),
        )
    )

    import threading

    entered_complete = threading.Event()
    release_complete = threading.Event()

    def slow_complete_access_steps(_agent, _run) -> None:
        entered_complete.set()
        assert release_complete.wait(timeout=5.0)

    monkeypatch.setattr(tool_setup_run_runtime, "complete_access_steps", slow_complete_access_steps)

    # Start advance() before stage_run runs: it loads run-c09 with interrupt_id="", settles it,
    # releases the lock, and blocks inside complete_access_steps.
    advance_task = asyncio.create_task(tool_setup_run_runtime.advance(agent, "run-c09"))
    for _ in range(200):
        if entered_complete.is_set():
            break
        await asyncio.sleep(0.005)
    assert entered_complete.is_set()

    # Right before ProgressState.WAITING is saved (after stage_run saved blocker + interrupt_id),
    # release advance()'s _resume so it runs with its stale run object while the task is still IN_PROGRESS.
    orig_update = manager.update_main_task_state
    orig_run = manager.operations_runtime.run
    released = False

    async def intercepting_run(fn, *args, **kwargs):
        nonlocal released
        if fn == orig_update and len(args) >= 2 and args[1] == ProgressState.WAITING and not released:
            released = True
            release_complete.set()
            assert await advance_task is True
        return await orig_run(fn, *args, **kwargs)

    monkeypatch.setattr(manager.operations_runtime, "run", intercepting_run)

    fake_result = SimpleNamespace(
        interrupts=[
            SimpleNamespace(
                id="int-c09",
                name="tool_setup_run",
                reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-c09", "summary": "Set up GitHub"},
            )
        ]
    )
    with task_work(TASK) as work:
        work.strands = SimpleNamespace(replace_before_next_turn=False)
        await task_steering_runtime.send_interrupt_request_for_result(
            agent,
            result=fake_result,
            task=task,
            msg_header=header,
            msg_meta=meta,
            invoke_kwargs={},
            callback_handler=lambda **_kw: None,
            full_prompt="Set up GitHub",
        )

    assert released is True
    assert manager.get_task_info(TASK).state == ProgressState.WAITING
    assert list(manager.task_state.task_queue) == []
    blocker = get_human_interaction_blocker(manager, TASK)
    assert blocker is not None and blocker["run_id"] == "run-c09"
    assert answer_held(blocker, AGENT_ID)
    assert TASK in agent._pending_interrupt_responses
    assert len(woken) == 1

    # Resuming the paused turn succeeds once and clears the blocker.
    seen = stub_turn(monkeypatch, agent)
    await resume_interrupted_task_turn(agent, TASK)
    assert seen == [None]
    assert get_human_interaction_blocker(manager, TASK) is None
    assert TASK not in agent._pending_interrupt_responses


@pytest.mark.asyncio
async def test_f7_setup_run_settled_inside_stage_run_window_resumes_immediately_in_start_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7: a setup run settled between stage_run's blocker write and interrupt_id save resumes immediately in start_run."""

    import threading
    from custom_tools.runtime_context import task_work

    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    manager = TaskManager(db_path=str(tmp_path / "f7_gap.db"))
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
        _interrupted_turn_sessions={},
        _pending_interrupt_responses={},
        _set_active_execution_context=lambda tid: ToolStop(agent_id=AGENT_ID, task_id=tid),
        _clear_active_execution_context=lambda: None,
        _refresh_self_agent_state=AsyncMock(),
        _logger=logging.getLogger("test.f7"),
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        mid_turn_steering_config={},
    )
    run_repository(agent).create(
        ToolSetupRunV1(
            run_id="run-f7",
            team_id="team",
            person_id="user-1",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            interrupt_id="",
            pieces=(RunPieceV1(piece_id="access", tool_id="cli:github", kind="access", status=DONE, attempt=1),),
        )
    )
    entered = threading.Event()
    release = threading.Event()

    def slow_complete(_agent, _run) -> None:
        entered.set()
        assert release.wait(timeout=5.0)

    monkeypatch.setattr(tool_setup_run_runtime, "complete_access_steps", slow_complete)
    advance_task = asyncio.create_task(tool_setup_run_runtime.advance(agent, "run-f7"))
    for _ in range(200):
        if entered.is_set():
            break
        await asyncio.sleep(0.005)
    assert entered.is_set()

    orig_run = manager.operations_runtime.run
    advance_result: list[bool] = []

    async def intercept(fn, *args, **kwargs):
        result = await orig_run(fn, *args, **kwargs)
        target = getattr(fn, "func", None)
        if target is not None and target.__name__ == "record_human_interaction_blocker" and not advance_result:
            # Blocker just written by stage_run; interrupt_id not yet saved on the run.
            release.set()
            advance_result.append(await advance_task)
        return result

    monkeypatch.setattr(manager.operations_runtime, "run", intercept)
    fake_result = SimpleNamespace(
        interrupts=[
            SimpleNamespace(
                id="int-f7",
                name="tool_setup_run",
                reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-f7", "summary": "s"},
            )
        ]
    )
    with task_work(TASK) as work:
        work.strands = SimpleNamespace(replace_before_next_turn=False)
        await task_steering_runtime.send_interrupt_request_for_result(
            agent,
            result=fake_result,
            task=task,
            msg_header=header,
            msg_meta=meta,
            invoke_kwargs={},
            callback_handler=lambda **_kw: None,
            full_prompt="s",
        )

    assert advance_result == [False]
    assert TASK in agent._pending_interrupt_responses
    assert len(woken) == 1
    blocker = get_human_interaction_blocker(manager, TASK)
    assert blocker is not None and answer_held(blocker, AGENT_ID)


# -- CP4b: unreadable setup runs, shared request routing, and recovery reconciliation -----


@pytest.mark.asyncio
async def test_cp4b_unreadable_setup_run_fails_on_recovery_and_page_result_and_skips_other_access_wait(
    lead, caplog: pytest.LogCaptureFixture
) -> None:
    """CP4b: unreadable setup runs fail cleanly via fail_unreadable_wait_task and never block unrelated access waits."""

    import json
    from datetime import datetime, timezone

    from custom_agents import tool_setup_runtime
    from custom_agents.task_human_interaction_blockers import ACCESS_REQUEST_BLOCKER, record_human_interaction_blocker
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_messages.contracts.credentials_v1 import ToolSetupResultV1

    lead._send_task_error_response = AsyncMock()
    repo = run_repository(lead)

    def _insert_unreadable(run_id: str, task_id: str, status: str = "waiting") -> None:
        bad = ToolSetupRunV1(
            run_id=run_id,
            team_id="team",
            person_id="jordan",
            task_id=task_id,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status="waiting"),),
        ).model_dump(mode="json")
        bad["legacy_extra_field"] = "old"
        with repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                "INSERT INTO tool_setup_runs (run_id, team_id, task_id, status, version, updated_at, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, "team", task_id, status, 1, _now(), json.dumps(bad)),
            )
            conn.commit()

    # 1. Task waiting on an access_request blocker alongside an unreadable historical setup run:
    #    on_access_decided skips the unreadable run and returns False so access_request_runtime handles it.
    _insert_unreadable("run-old-hist", TASK, status="finished")
    record_human_interaction_blocker(
        lead.task_manager, TASK, {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": "req-other"}
    )
    req = AccessRequestV1(
        request_id="req-other",
        team_id="team",
        requester_agent_id=AGENT_ID,
        requester_agent_type="TeamArchitect",
        person_id="jordan",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.READ,
        reason="Read",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.on_access_decided(lead, req) is False
    assert "event=tool_setup_run_unreadable_skipped_for_access_decision" in caplog.text
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.WAITING
    lead._send_task_error_response.assert_not_awaited()

    # 2. Task actively waiting on an unreadable setup run: incoming page result fails it cleanly with UNREADABLE.
    caplog.clear()
    _insert_unreadable("run-bad-page", TASK, status="waiting")
    record_human_interaction_blocker(
        lead.task_manager, TASK, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-bad-page", "interrupt_id": "i-bad"}
    )
    page_result = ToolSetupResultV1(
        parent_task_id=TASK,
        setup_request_id="setup-req-bad",
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        status="completed",
        source="task_request",
    )
    with caplog.at_level(logging.WARNING):
        await tool_setup_runtime.handle_tool_setup_result(
            lead, page_result, MessageHeader(from_agent_id="gateway"), MessageMeta()
        )
    assert get_human_interaction_blocker(lead.task_manager, TASK) is None
    archived = lead.task_manager.get_task_from_db(TASK)
    assert archived is not None and archived["status"] == ProgressState.FAILED
    lead._send_task_error_response.assert_awaited_once()
    assert lead._send_task_error_response.await_args.args[3] == tool_setup_run_runtime.UNREADABLE_SETUP_RUN_MESSAGE
    assert "event=tool_setup_run_unreadable_failed" in caplog.text

    # 3. Recovery pass (resume_ended_setup_runs) on another task waiting on an unreadable setup run fails it cleanly.
    caplog.clear()
    lead._send_task_error_response.reset_mock()
    task2 = "task-bad-recovery"
    assert lead.task_manager.add_task(
        Task(task_id=task2, task_type=MessageMetaType.REQUEST, problem_statement="Setup"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id="jordan",
    )
    assert lead.task_manager.get_next_task_to_process() == task2
    lead.task_manager.update_main_task_state(task2, ProgressState.WAITING, _now())
    _insert_unreadable("run-bad-rec", task2, status="waiting")
    record_human_interaction_blocker(
        lead.task_manager, task2, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-bad-rec", "interrupt_id": "i-rec"}
    )
    lead._setup_run_check_after = 0.0
    with caplog.at_level(logging.WARNING):
        assert await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=100.0, at_start=True) == 0
    assert get_human_interaction_blocker(lead.task_manager, task2) is None
    archived2 = lead.task_manager.get_task_from_db(task2)
    assert archived2 is not None and archived2["status"] == ProgressState.FAILED
    lead._send_task_error_response.assert_awaited_once()
    assert "event=tool_setup_run_unreadable_failed" in caplog.text


@pytest.mark.asyncio
async def test_cp4b_on_access_decided_returns_false_when_task_waits_on_access_request_blocker(
    lead,
) -> None:
    """CP4b: if an access_request blocker reused a request id from a stopped setup run, on_access_decided returns False."""

    from datetime import datetime, timezone

    from custom_agents.task_human_interaction_blockers import ACCESS_REQUEST_BLOCKER, record_human_interaction_blocker
    from custom_agents.tool_setup_runs import RUN_STOPPED, STOP_REASON_SUPERSEDED
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-superseded",
            team_id="team",
            person_id="jordan",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            status=RUN_STOPPED,
            stop_reason=STOP_REASON_SUPERSEDED,
            pieces=(
                RunPieceV1(
                    piece_id="access:cli:github",
                    tool_id="cli:github",
                    kind="access",
                    status="waiting",
                    request_id="req-shared",
                ),
            ),
        )
    )
    record_human_interaction_blocker(
        lead.task_manager, TASK, {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": "req-shared"}
    )
    req = AccessRequestV1(
        request_id="req-shared",
        team_id="team",
        requester_agent_id=AGENT_ID,
        requester_agent_type="TeamArchitect",
        person_id="jordan",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.READ,
        reason="Read",
        task_id=TASK,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )

    assert await tool_setup_run_runtime.on_access_decided(lead, req) is False
    updated = run_repository(lead).get("run-superseded")
    assert updated is not None and updated.pieces[0].status == DONE


@pytest.mark.asyncio
async def test_cp4b_recovery_reconciles_missing_access_request_row_and_resumes_task(
    lead, woken: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CP4b: recovery closes a waiting setup-run access piece whose request row vanished and resumes the task."""

    from types import SimpleNamespace as _NS

    from custom_agents import access_runtime
    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
    from custom_agents.tool_setup_runs import RUN_STOPPED

    run_repository(lead).create(
        ToolSetupRunV1(
            run_id="run-missing-req",
            team_id="team",
            person_id="jordan",
            task_id=TASK,
            agent_id=AGENT_ID,
            agent_type="TeamArchitect",
            tool_ids=("cli:github",),
            interrupt_id="i-missing",
            pieces=(
                RunPieceV1(
                    piece_id="access:cli:github",
                    tool_id="cli:github",
                    kind="access",
                    status="waiting",
                    request_id="req-vanished",
                ),
            ),
        )
    )
    record_human_interaction_blocker(
        lead.task_manager,
        TASK,
        {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-missing-req", "interrupt_id": "i-missing"},
    )
    fake_store = _NS(get_request=lambda _rid: None)
    fake_reqs = _NS(service=_NS(store=fake_store), notify_stored=lambda _r: None)
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _a: fake_reqs)
    monkeypatch.setattr(tool_setup_run_runtime, "_names", lambda _a, _r: {"cli:github": "GitHub"})
    monkeypatch.setattr(tool_setup_run_runtime, "complete_access_steps", lambda _a, _r: 0)

    lead._setup_run_check_after = 0.0
    with caplog.at_level(logging.WARNING):
        resumed = await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=200.0, at_start=True)

    assert resumed == 1
    assert "event=tool_setup_run_access_request_missing" in caplog.text
    after = run_repository(lead).get("run-missing-req")
    assert after is not None and after.status == RUN_STOPPED
    assert "no longer exists" in after.pieces[0].note
    assert get_human_interaction_blocker(lead.task_manager, TASK) is None
    assert lead.task_manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    directive = lead.task_manager.read_runtime_resume_directive(TASK) or ""
    assert "no longer exists" in directive
