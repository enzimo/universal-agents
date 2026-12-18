"""Tests for generalized local-wait blocker records and shared paused-wait resume helpers."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents import paused_wait_resume
from custom_agents.agent_runtime_state import AgentTurnExecutionState
from custom_agents.task_human_interaction_blockers import (
    clear_answer_marks,
    clear_answered_blocker,
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
    mark_answer_held,
    record_human_interaction_blocker,
    remove_answer_mark,
)
from runtime_settings.task_blocker_rules import (
    ACCESS_REQUEST_BLOCKER,
    ANSWER_HELD_AT_KEY,
    ANSWER_HELD_BY_KEY,
    SETUP_RUN_BLOCKER,
    TIMED_WAIT_BLOCKER,
    answer_held,
    is_setup_run_blocker,
    is_timed_wait_blocker,
    is_wait_blocker,
)
from custom_agents.task_manager import TaskManager
from runtime_settings.timed_wait_rules import TIMED_WAIT_RESPONSE_KIND
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskSteeringStatus,
    TaskSteeringType,
)
from custom_messages.records.tool_setup_runs import TOOL_SETUP_RUN_RESPONSE_KIND

TASK = "task-wait"
AGENT_ID = "agent-worker"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@pytest.fixture
def manager(tmp_path: Path) -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / "manager.db"))
    mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
    assert mgr.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert mgr.get_next_task_to_process() == TASK
    mgr.update_main_task_state(TASK, ProgressState.WAITING, _now())
    return mgr


def _timed_record(interrupt_id: str = "i-wait", *, held_by: str | None = None) -> dict:
    record = {
        "kind": TIMED_WAIT_BLOCKER,
        "interrupt_id": interrupt_id,
        "minutes": 10,
        "resume_at": "2026-11-26T06:00:00+00:00",
        "reason": "wait for redeploy",
    }
    if held_by is not None:
        record |= {ANSWER_HELD_AT_KEY: _now(), ANSWER_HELD_BY_KEY: held_by}
    return record


def test_wait_blocker_predicates_and_mark_lifecycle_for_timed_wait(manager: TaskManager) -> None:
    record = _timed_record("i-wait")
    assert is_timed_wait_blocker(record)
    assert is_timed_wait_blocker(record, "i-wait")
    assert not is_timed_wait_blocker(record, "i-other")
    assert not is_setup_run_blocker(record)
    assert not is_wait_blocker(record, ACCESS_REQUEST_BLOCKER)

    record_human_interaction_blocker(manager, TASK, record)
    assert not answer_held(get_human_interaction_blocker(manager, TASK))

    # Wrong kind or wrong wait id refuses to mark.
    assert not mark_answer_held(manager, TASK, SETUP_RUN_BLOCKER, "i-wait", holder_id=AGENT_ID, at=_now())
    assert not mark_answer_held(manager, TASK, TIMED_WAIT_BLOCKER, "i-other", holder_id=AGENT_ID, at=_now())

    # Compare-and-set marks once.
    assert mark_answer_held(manager, TASK, TIMED_WAIT_BLOCKER, "i-wait", holder_id=AGENT_ID, at=_now())
    assert not mark_answer_held(manager, TASK, TIMED_WAIT_BLOCKER, "i-wait", holder_id=AGENT_ID, at=_now())

    stored = get_human_interaction_blocker(manager, TASK)
    assert answer_held(stored)
    assert answer_held(stored, AGENT_ID)
    assert not answer_held(stored, "agent-other")

    # Removing the mark keeps the record unmarked.
    assert remove_answer_mark(manager, TASK, TIMED_WAIT_BLOCKER, "i-other") is None
    unmarked = remove_answer_mark(manager, TASK, TIMED_WAIT_BLOCKER, "i-wait")
    assert unmarked == record
    assert not answer_held(get_human_interaction_blocker(manager, TASK))

    assert clear_human_interaction_blocker(manager, TASK)
    assert get_human_interaction_blocker(manager, TASK) is None


def test_clear_answer_marks_clears_both_setup_and_timed_wait_marks(manager: TaskManager) -> None:
    task_two = "task-setup"
    assert manager.add_task(
        Task(task_id=task_two, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait", held_by=AGENT_ID))
    record_human_interaction_blocker(
        manager,
        task_two,
        {
            "kind": SETUP_RUN_BLOCKER,
            "run_id": "run-1",
            "interrupt_id": "i-setup",
            ANSWER_HELD_AT_KEY: _now(),
            ANSWER_HELD_BY_KEY: AGENT_ID,
        },
    )

    cleared = clear_answer_marks(manager)
    assert set(cleared) == {TASK, task_two}
    assert not answer_held(get_human_interaction_blocker(manager, TASK))
    assert not answer_held(get_human_interaction_blocker(manager, task_two))


@pytest.mark.parametrize(
    ("record", "answers", "resumed_ids", "answered_ids", "expected"),
    [
        # Unmarked timed wait cleared by any answer to its interrupt id (including stray text answers).
        (_timed_record("i1"), [], ["i1"], ["i1"], True),
        (_timed_record("i1"), [("i1", {"kind": TIMED_WAIT_RESPONSE_KIND})], [], [], True),
        # Unmarked timed wait NOT cleared when another interrupt in the same step is answered.
        (_timed_record("i1"), [("i2", {"access_request_id": "req-1"})], ["i1", "i2"], ["i2"], False),
        # Marked timed wait cleared when its session resumes, even if another answer replaced the held one (C01).
        (_timed_record("i1", held_by=AGENT_ID), [], ["i1", "i2"], ["i2"], True),
        # Marked timed wait NOT cleared if its interrupt is not in the resumed session.
        (_timed_record("i1", held_by=AGENT_ID), [], ["i2"], ["i2"], False),
        # Unmarked setup run is NOT cleared by answered_interrupt_ids alone (must match its run answer).
        ({"kind": SETUP_RUN_BLOCKER, "run_id": "run-1", "interrupt_id": "i1"}, [], ["i1"], ["i1"], False),
        (
            {"kind": SETUP_RUN_BLOCKER, "run_id": "run-1", "interrupt_id": "i1"},
            [("i1", {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": "run-1"})],
            ["i1"],
            ["i1"],
            True,
        ),
        # Access request is NOT cleared by answered_interrupt_ids alone.
        (
            {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": "req-1", "access_request_ids": ["req-1"], "interrupt_id": "i1"},
            [],
            ["i1"],
            ["i1"],
            False,
        ),
    ],
)
def test_clear_answered_blocker_timed_wait_and_existing_rules(
    manager: TaskManager,
    record: dict,
    answers: list,
    resumed_ids: list[str],
    answered_ids: list[str],
    expected: bool,
) -> None:
    record_human_interaction_blocker(manager, TASK, record)
    removed = clear_answered_blocker(
        manager,
        TASK,
        answers,
        resumed_interrupt_ids=resumed_ids,
        answered_interrupt_ids=answered_ids,
    )
    assert removed is expected
    assert (get_human_interaction_blocker(manager, TASK) is None) is expected


# -- shared paused_wait_resume helpers (Unit 9) ---------------------------------------------


def _fake_agent(manager: TaskManager, *, interrupt_id: str | None = "i-wait") -> SimpleNamespace:
    sessions = {}
    if interrupt_id is not None:
        sessions[TASK] = SimpleNamespace(
            task_id=TASK,
            msg_meta=None,
            interrupts=[SimpleNamespace(interrupt_id=interrupt_id)],
            strands=SimpleNamespace(replace_before_next_turn=False),
        )
    return SimpleNamespace(
        id=AGENT_ID,
        task_manager=manager,
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions=sessions,
            pending_interrupt_responses={},
        ),
    )


def _timed_steering(interrupt_id: str = "i-wait") -> TaskSteering:
    return TaskSteering(
        steering_id=f"timed_wait_resume_{interrupt_id}",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=TASK,
        target_agent_id=AGENT_ID,
        interrupt_responses=[{"interrupt_id": interrupt_id, "response": {"kind": TIMED_WAIT_RESPONSE_KIND}}],
        status=TaskSteeringStatus.PENDING,
    )


@pytest.mark.asyncio
async def test_hand_answer_to_paused_turn_refuses_to_overwrite_when_replace_pending_is_false(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: the timed-wait path never replaces an answer already pending for the task."""
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait"))
    agent = _fake_agent(manager, interrupt_id="i-wait")
    existing = TaskSteering(
        steering_id="existing-answer",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=TASK,
        guidance_text="already pending",
        status=TaskSteeringStatus.PENDING,
    )
    agent.turn_execution.pending_interrupt_responses[TASK] = existing

    held = await paused_wait_resume.hand_answer_to_paused_turn(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="i-wait",
        steering=_timed_steering("i-wait"),
        replace_pending=False,
    )

    assert held is False
    assert agent.turn_execution.pending_interrupt_responses[TASK] is existing
    assert not answer_held(get_human_interaction_blocker(manager, TASK))
    assert not woken


@pytest.mark.asyncio
async def test_hand_answer_to_paused_turn_unmarks_if_other_answer_arrives_during_save(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C11: if another answer arrives while mark_answer_held is saving, undo the mark and leave it."""
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait"))
    agent = _fake_agent(manager, interrupt_id="i-wait")
    arrived = TaskSteering(
        steering_id="person-answer-mid-save",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=TASK,
        guidance_text="arrived while marking",
        status=TaskSteeringStatus.PENDING,
    )
    original_run = manager.operations_runtime.run
    placed = False

    async def racing_run(fn, *args, **kwargs):
        nonlocal placed
        result = await original_run(fn, *args, **kwargs)
        if not placed and result is True:
            placed = True
            agent.turn_execution.pending_interrupt_responses[TASK] = arrived
        return result

    monkeypatch.setattr(manager.operations_runtime, "run", racing_run)

    held = await paused_wait_resume.hand_answer_to_paused_turn(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="i-wait",
        steering=_timed_steering("i-wait"),
        replace_pending=False,
    )

    assert placed is True
    assert held is False
    assert agent.turn_execution.pending_interrupt_responses[TASK] is arrived
    assert not answer_held(get_human_interaction_blocker(manager, TASK))
    assert not woken


@pytest.mark.asyncio
async def test_hand_answer_to_paused_turn_unmarks_if_turn_stops_during_save(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the paused turn disappears while mark_answer_held is saving, remove the mark and leave no orphan answer."""

    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait"))
    agent = _fake_agent(manager, interrupt_id="i-wait")
    original_run = manager.operations_runtime.run
    stopped = False

    async def racing_stop(fn, *args, **kwargs):
        nonlocal stopped
        result = await original_run(fn, *args, **kwargs)
        if not stopped and result is True:
            stopped = True
            agent.turn_execution.interrupted_turn_sessions.pop(TASK, None)
        return result

    monkeypatch.setattr(manager.operations_runtime, "run", racing_stop)

    held = await paused_wait_resume.hand_answer_to_paused_turn(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="i-wait",
        steering=_timed_steering("i-wait"),
        interrupt_id="i-wait",
        replace_pending=False,
    )

    assert stopped is True
    assert held is False
    assert TASK not in agent.turn_execution.pending_interrupt_responses
    assert not answer_held(get_human_interaction_blocker(manager, TASK))
    assert not woken


@pytest.mark.asyncio
async def test_hand_answer_to_paused_turn_marks_and_wakes_for_timed_wait(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait"))
    agent = _fake_agent(manager, interrupt_id="i-wait")
    steering = _timed_steering("i-wait")

    assert paused_wait_resume.paused_turn_waits(agent, TASK, "i-wait")
    assert not paused_wait_resume.paused_turn_waits(agent, TASK, "")
    assert not paused_wait_resume.paused_turn_waits(agent, TASK, "i-other")

    held = await paused_wait_resume.hand_answer_to_paused_turn(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="i-wait",
        steering=steering,
        replace_pending=False,
    )

    assert held is True
    assert agent.turn_execution.pending_interrupt_responses[TASK] is steering
    assert answer_held(get_human_interaction_blocker(manager, TASK), AGENT_ID)
    assert woken == [agent]


@pytest.mark.asyncio
async def test_drop_paused_turn_and_resume_from_note_for_timed_wait(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    log_spec = paused_wait_resume.WaitLogSpec(
        label="timed-wait",
        dropped_event="timed_wait_paused_turn_dropped",
    )
    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait", held_by=AGENT_ID))
    agent = _fake_agent(manager, interrupt_id="i-wait")
    session = agent.turn_execution.interrupted_turn_sessions[TASK]

    with caplog.at_level(logging.WARNING):
        dropped = paused_wait_resume.drop_paused_turn(agent, TASK, "i-wait", why="paused_turn_gone", log=log_spec)
    assert dropped is True
    assert TASK not in agent.turn_execution.interrupted_turn_sessions
    assert session.strands.replace_before_next_turn is True
    assert "event=timed_wait_paused_turn_dropped" in caplog.text

    resumed = await paused_wait_resume.resume_from_note(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="i-wait",
        note="The 10-minute wait ended at 2026-11-26T06:00:00Z.",
        history="Timed wait ended; the task resumes.",
        history_details={"event": "timed_wait_ended", "interrupt_id": "i-wait", "how": "note"},
        wake=True,
    )

    assert resumed is True
    assert get_human_interaction_blocker(manager, TASK) is None
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == [TASK]
    assert "10-minute wait ended" in manager.read_runtime_resume_directive(TASK)
    assert woken == [agent]


def test_c02_resume_wait_from_note_rolls_back_when_task_not_ready(
    manager: TaskManager, caplog: pytest.LogCaptureFixture
) -> None:
    """C02: if another hold (such as a pending recoverable pause) blocks readiness, every mutation rolls back."""
    from custom_agents.task_state_transitions import resume_wait_from_note
    from custom_messages.enums import RecoverablePauseTrigger

    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait"))
    manager.create_recoverable_pause(
        TASK,
        trigger=RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED,
        friendly_reason="Waiting for operator approval to continue.",
    )
    before = manager.runtime_snapshot_coordinator._export_runtime_state()

    with caplog.at_level(logging.WARNING):
        resumed = resume_wait_from_note(
            manager,
            TASK,
            kind=TIMED_WAIT_BLOCKER,
            wait_id="i-wait",
            note="Should roll back.",
            history="Wait ended.",
            history_details={"event": "timed_wait_ended"},
            timestamp=_now(),
        )

    assert resumed is False
    assert "event=wait_resume_not_ready" in caplog.text
    assert manager.runtime_snapshot_coordinator._export_runtime_state() == before
    assert get_human_interaction_blocker(manager, TASK) is not None
    assert manager.read_runtime_resume_directive(TASK) is None
    assert list(manager.task_state.task_queue) == []


def test_c03_resume_wait_from_note_handles_custody_loss_and_persist_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C03: persist error rolls back; TaskCustodyTakenOver returns False; RuntimeCustodyLost stays emptied."""
    from custom_agents.task_state_transitions import resume_wait_from_note
    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    def _fresh(name: str) -> TaskManager:
        mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
        mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
        assert mgr.add_task(
            Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
            MessageHeader(from_agent_id="gateway"),
            MessageMeta(),
            owner_person_id=None,
        )
        assert mgr.get_next_task_to_process() == TASK
        mgr.update_main_task_state(TASK, ProgressState.WAITING, _now())
        record_human_interaction_blocker(mgr, TASK, _timed_record("i-wait"))
        return mgr

    # 1. Transient DB error: rolls back completely.
    mgr_err = _fresh("err")
    before_err = mgr_err.runtime_snapshot_coordinator._export_runtime_state()
    monkeypatch.setattr(mgr_err.runtime_snapshot_coordinator, "_persist_runtime_state", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("locked")))
    with pytest.raises(RuntimeError, match="locked"):
        resume_wait_from_note(
            mgr_err, TASK, kind=TIMED_WAIT_BLOCKER, wait_id="i-wait",
            note="Note", history="Ended", history_details={}, timestamp=_now(),
        )
    assert mgr_err.runtime_snapshot_coordinator._export_runtime_state() == before_err

    # 2. TaskCustodyTakenOver: drops just this task and returns normally -> returns False.
    mgr_taken = _fresh("taken")
    monkeypatch.setattr(mgr_taken.runtime_snapshot_coordinator, "_persist_runtime_state", lambda *_a, **_k: mgr_taken._forget_task(TASK))
    assert (
        resume_wait_from_note(
            mgr_taken, TASK, kind=TIMED_WAIT_BLOCKER, wait_id="i-wait",
            note="Note", history="Ended", history_details={}, timestamp=_now(),
        )
        is False
    )
    assert mgr_taken.get_task_info(TASK) is None

    # 3. RuntimeCustodyLost: empties state and raises -> rollback does not re-populate emptied state.
    mgr_lost = _fresh("lost")

    def lose_all(*_a, **_k):
        lost = RuntimeCustodyLost(AGENT_ID, CustodyStore.TASK_RUNTIME)
        mgr_lost.runtime_snapshot_coordinator._release_lost_custody(lost)
        raise lost

    monkeypatch.setattr(mgr_lost.runtime_snapshot_coordinator, "_persist_runtime_state", lose_all)
    with pytest.raises(RuntimeCustodyLost):
        resume_wait_from_note(
            mgr_lost, TASK, kind=TIMED_WAIT_BLOCKER, wait_id="i-wait",
            note="Note", history="Ended", history_details={}, timestamp=_now(),
        )
    assert mgr_lost.task_state.tasks == {}
    assert mgr_lost.task_state.human_interaction_blockers == {}
    assert list(mgr_lost.task_state.task_queue) == []


def test_c01_clear_answered_blocker_with_resume_note_and_turn_start_notes_release(
    manager: TaskManager,
) -> None:
    """C01: clearing a timed-wait blocker saves its resume note atomically, and TurnStartNotes releases only it."""
    from custom_agents.task_runtime_state import TurnStartNotes
    from custom_agents.task_state_transitions import (
        clear_answered_blocker_with_resume_note,
    )

    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait", held_by=AGENT_ID))
    manager.append_runtime_resume_directive(TASK, "Earlier restart note.")
    manager.append_runtime_resume_directive(TASK, "Mid-pause correction.")

    cleared, note = clear_answered_blocker_with_resume_note(
        manager,
        TASK,
        answers=[("i-wait", {"kind": TIMED_WAIT_RESPONSE_KIND})],
        resumed_interrupt_ids=["i-wait"],
        answered_interrupt_ids=["i-wait"],
        now=datetime(2026, 11, 26, 6, 10, 0, tzinfo=timezone.utc),
    )
    assert cleared is True
    assert note is not None and "10-minute wait (wait for redeploy) ended" in note
    assert get_human_interaction_blocker(manager, TASK) is None
    stored = manager.read_runtime_resume_directive(TASK) or ""
    assert "Earlier restart note." in stored and "Mid-pause correction." in stored and note in stored

    # Releasing start notes removes what the turn read + the live-resumed timed-wait note, keeping the mid-pause note.
    start_notes = TurnStartNotes.with_live_wait_directive(
        TurnStartNotes.read(TASK, "Earlier restart note.", None),
        TASK,
        note,
    )
    assert start_notes is not None
    manager.release_turn_start_notes(start_notes)
    assert manager.read_runtime_resume_directive(TASK) == "Mid-pause correction."


def test_c17_repeated_live_waits_keep_only_the_latest_live_wait_note(
    manager: TaskManager,
) -> None:
    """C17: consecutive live waits inside one turn replace the earlier live-wait note instead of accumulating."""
    from custom_agents.task_runtime_state import TurnStartNotes
    from custom_agents.task_state_transitions import (
        clear_answered_blocker_with_resume_note,
    )

    manager.append_runtime_resume_directive(TASK, "Earlier restart note.")
    start_notes = TurnStartNotes.read(TASK, "Earlier restart note.", None)

    record_human_interaction_blocker(manager, TASK, _timed_record("i-wait-1", held_by=AGENT_ID))
    cleared_1, note_1 = clear_answered_blocker_with_resume_note(
        manager,
        TASK,
        answers=[("i-wait-1", {"kind": TIMED_WAIT_RESPONSE_KIND})],
        resumed_interrupt_ids=["i-wait-1"],
        answered_interrupt_ids=["i-wait-1"],
        replace_directives=start_notes.trailing_resume_directives if start_notes is not None else (),
        now=datetime(2026, 11, 26, 6, 10, 0, tzinfo=timezone.utc),
    )
    assert cleared_1 is True and note_1 is not None
    start_notes = TurnStartNotes.with_live_wait_directive(start_notes, TASK, note_1)
    assert start_notes is not None and start_notes.trailing_resume_directives == (note_1,)

    # Second live wait in the same paused turn replaces note_1 with note_2 in the same write.
    record_human_interaction_blocker(
        manager,
        TASK,
        {
            "kind": TIMED_WAIT_BLOCKER,
            "interrupt_id": "i-wait-2",
            "minutes": 5,
            "requested_at": "2026-11-26T06:10:00+00:00",
            "resume_at": "2026-11-26T06:15:00+00:00",
            "reason": "second poll",
            ANSWER_HELD_AT_KEY: _now(),
            ANSWER_HELD_BY_KEY: AGENT_ID,
        },
    )
    cleared_2, note_2 = clear_answered_blocker_with_resume_note(
        manager,
        TASK,
        answers=[("i-wait-2", {"kind": TIMED_WAIT_RESPONSE_KIND})],
        resumed_interrupt_ids=["i-wait-2"],
        answered_interrupt_ids=["i-wait-2"],
        replace_directives=start_notes.trailing_resume_directives,
        now=datetime(2026, 11, 26, 6, 15, 0, tzinfo=timezone.utc),
    )
    assert cleared_2 is True and note_2 is not None
    start_notes = TurnStartNotes.with_live_wait_directive(start_notes, TASK, note_2)
    stored = manager.read_runtime_resume_directive(TASK) or ""
    assert "Earlier restart note." in stored
    assert note_1 not in stored
    assert note_2 in stored
    assert stored.count("the task was resumed at") == 1


@pytest.mark.asyncio
async def test_c15_failed_live_clear_unmarks_record_so_next_pass_resumes_once(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C15: a failed save while clearing a live timer answer leaves the record unmarked so the next pass hands a fresh answer."""
    from datetime import timedelta
    from unittest.mock import AsyncMock

    from custom_agents import task_steering_runtime, timed_wait_runtime
    from runtime_settings import timed_wait_rules as timed_waits_rules
    from custom_tools.tool_stop import ToolStop

    base = datetime(2026, 11, 26, 6, 0, 0, tzinfo=timezone.utc)
    now_box = [base + timedelta(minutes=10)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    record_human_interaction_blocker(
        manager,
        TASK,
        {
            "kind": TIMED_WAIT_BLOCKER,
            "interrupt_id": "i-c15",
            "call_id": "call-c15",
            "tool": "wait",
            "tool_use_id": "tu-c15",
            "minutes": 10,
            "reason": "c15 retry",
            "requested_at": base.isoformat(),
            "resume_at": (base + timedelta(minutes=10)).isoformat(),
        },
    )
    agent = _fake_agent(manager, interrupt_id="i-c15")
    agent.turn_execution.interrupted_turn_sessions[TASK].start_notes = None
    monkeypatch.setattr(
        "custom_agents.turn_registry.start_turn",
        lambda _agent, tid: ToolStop(agent_id=AGENT_ID, task_id=tid),
    )
    monkeypatch.setattr("custom_agents.turn_registry.end_turn", lambda _agent: None)
    agent.refresh_self_agent_state = AsyncMock()
    agent.logger = logging.getLogger("test.c15")

    # 1. First pass marks the record and hands the answer to the live paused turn.
    assert await timed_wait_runtime.resume_due_timed_waits(agent) == 1
    assert answer_held(get_human_interaction_blocker(manager, TASK), AGENT_ID)
    assert TASK in agent.turn_execution.pending_interrupt_responses

    # 2. The live resume pops the answer, then fails while persisting the clear+note write.
    orig_persist = manager.runtime_snapshot_coordinator._persist_runtime_state
    fail_once = [True]

    def fail_clear(*args, **kwargs):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("database is locked")
        return orig_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_clear)
    with pytest.raises(RuntimeError, match="database is locked"):
        await task_steering_runtime.resume_interrupted_task_turn(agent, TASK)

    # Record is back UNMARKED (not hidden from recovery or stuck-task check), no note saved, no pending answer.
    blocker_after_fail = get_human_interaction_blocker(manager, TASK)
    assert blocker_after_fail is not None and not answer_held(blocker_after_fail)
    assert TASK not in agent.turn_execution.pending_interrupt_responses
    assert manager.read_runtime_resume_directive(TASK) is None

    # 3. Next pass finds the unmarked due record and hands a fresh answer; live turn then resumes once with one note.
    now_box[0] = base + timedelta(minutes=11)
    assert await timed_wait_runtime.resume_due_timed_waits(agent) == 1
    assert answer_held(get_human_interaction_blocker(manager, TASK), AGENT_ID)
    assert TASK in agent.turn_execution.pending_interrupt_responses

    ran: list[str] = []

    async def fake_run(_agent, session, _steering, _task_info, _blocks, _stop):
        ran.append(session.task_id)
        return "ok"

    monkeypatch.setattr(task_steering_runtime, "_run_resumed_turn", fake_run)
    assert await task_steering_runtime.resume_interrupted_task_turn(agent, TASK) == "ok"
    assert ran == [TASK]
    assert get_human_interaction_blocker(manager, TASK) is None
    stored_note = manager.read_runtime_resume_directive(TASK) or ""
    assert stored_note.count("c15 retry") == 1


@pytest.mark.asyncio
async def test_c39_pending_recovery_directive_appends_without_overwriting_earlier_directives(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C39: pending_recovery_directive appends to trailing_resume_directives without duplicates,
    preserving both a timed_wait_note on the same resume and earlier clarifying-question directives."""
    from unittest.mock import AsyncMock

    from custom_agents import task_steering_runtime
    from custom_agents.task_runtime_state import TurnStartNotes
    from custom_tools.tool_stop import ToolStop

    # 1. Direct helper checks: None existing, append, deduplicate, and blank no-op.
    notes = TurnStartNotes.append_trailing_directive(None, TASK, "  first note  ")
    assert notes is not None and notes.trailing_resume_directives == ("first note",)
    notes = TurnStartNotes.append_trailing_directive(notes, TASK, "first note")
    assert notes is not None and notes.trailing_resume_directives == ("first note",)
    notes = TurnStartNotes.append_trailing_directive(notes, TASK, "   ")
    assert notes is not None and notes.trailing_resume_directives == ("first note",)
    notes = TurnStartNotes.append_trailing_directive(notes, TASK, "second note")
    assert notes is not None and notes.trailing_resume_directives == ("first note", "second note")

    async def fake_run(
        _agent: object,
        session: SimpleNamespace,
        _steering: object,
        _task_info: object,
        _blocks: object,
        _stop: object,
    ) -> TurnStartNotes | None:
        start_notes = session.start_notes
        assert start_notes is None or isinstance(start_notes, TurnStartNotes)
        return start_notes

    monkeypatch.setattr(task_steering_runtime, "_run_resumed_turn", fake_run)

    # 2. Combined timed_wait_note + pending_recovery_directive on the same live resume.
    recovery_a = "Runtime mid-turn interrupt response received for steering event steer-a: answer A"
    manager.append_runtime_resume_directive(TASK, "Initial start note.")
    manager.append_runtime_resume_directive(TASK, recovery_a)
    record_human_interaction_blocker(manager, TASK, _timed_record("i-c39-wait", held_by=AGENT_ID))

    agent = _fake_agent(manager, interrupt_id="i-c39-wait")
    agent.turn_execution.interrupted_turn_sessions[TASK].start_notes = TurnStartNotes.read(TASK, "Initial start note.", None)
    agent.turn_execution.interrupted_turn_sessions[TASK].pending_recovery_directive = recovery_a
    agent.turn_execution.pending_interrupt_responses[TASK] = _timed_steering("i-c39-wait")
    monkeypatch.setattr(
        "custom_agents.turn_registry.start_turn",
        lambda _agent, tid: ToolStop(agent_id=AGENT_ID, task_id=tid),
    )
    monkeypatch.setattr("custom_agents.turn_registry.end_turn", lambda _agent: None)
    agent.refresh_self_agent_state = AsyncMock()
    agent.logger = logging.getLogger("test.c39")

    resumed_notes = await task_steering_runtime.resume_interrupted_task_turn(agent, TASK)
    assert resumed_notes is not None
    assert len(resumed_notes.trailing_resume_directives) == 2
    assert "10-minute wait (wait for redeploy) ended" in resumed_notes.trailing_resume_directives[0]
    assert resumed_notes.trailing_resume_directives[1] == recovery_a
    assert agent.turn_execution.interrupted_turn_sessions[TASK].pending_recovery_directive is None

    # 3. Subsequent clarifying-question pause in the same turn (no human_interaction_blocker):
    #    both earlier directives stay tracked alongside the new clarifying-question directive.
    recovery_b = "Runtime mid-turn interrupt response received for steering event steer-b: answer B"
    manager.append_runtime_resume_directive(TASK, recovery_b)
    agent.turn_execution.interrupted_turn_sessions[TASK].interrupts = [SimpleNamespace(interrupt_id="i-c39-clarify-2")]
    agent.turn_execution.interrupted_turn_sessions[TASK].pending_recovery_directive = recovery_b
    agent.turn_execution.pending_interrupt_responses[TASK] = TaskSteering(
        steering_id="steer-b",
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=TASK,
        target_agent_id=AGENT_ID,
        interrupt_responses=[{"interrupt_id": "i-c39-clarify-2", "response": "answer B"}],
        status=TaskSteeringStatus.PENDING,
    )

    resumed_notes_2 = await task_steering_runtime.resume_interrupted_task_turn(agent, TASK)
    assert resumed_notes_2 is not None
    assert len(resumed_notes_2.trailing_resume_directives) == 3
    assert resumed_notes_2.trailing_resume_directives[1:] == (recovery_a, recovery_b)

    # Unrelated mid-turn note added after resumes stays intact when all three trailing directives release.
    manager.append_runtime_resume_directive(TASK, "Unrelated later note.")
    manager.release_turn_start_notes(resumed_notes_2)
    assert manager.read_runtime_resume_directive(TASK) == "Unrelated later note."


@pytest.mark.asyncio
async def test_fail_unreadable_wait_task_skips_executing_and_is_idempotent_on_already_failed(
    manager: TaskManager,
) -> None:
    """fail_unreadable_wait_task skips IN_PROGRESS tasks and completes already-FAILED cleanup once."""

    from unittest.mock import AsyncMock

    record_human_interaction_blocker(manager, TASK, {"kind": "timed_wait", "resume_at": "2026-11-19T12:00:00+00:00"})
    agent = _fake_agent(manager, interrupt_id="i-unreadable")
    agent.send_task_error_response = AsyncMock()
    agent.finalize_conversation_turn = AsyncMock()

    # Executing task (IN_PROGRESS): untouched.
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, "2026-11-19T12:00:00+00:00")
    assert (
        await paused_wait_resume.fail_unreadable_wait_task(
            agent,
            task_id=TASK,
            message="Unreadable wait",
            log_event="test_unreadable_failed",
        )
        is False
    )
    assert get_human_interaction_blocker(manager, TASK) is not None
    agent.send_task_error_response.assert_not_awaited()

    # Simulate task already persisted as FAILED (deferred archive) before blocker cleared or requester notified.
    info = manager.get_task_info(TASK)
    assert info is not None
    info.meta.is_response_requested = True
    manager.update_main_task_state(TASK, ProgressState.WAITING, "2026-11-19T12:01:00+00:00")
    manager.fail_task(
        TASK,
        "Unreadable wait",
        "2026-11-19T12:02:00+00:00",
        defer_archive_until_notified=True,
    )
    assert manager.get_task_info(TASK) is not None
    assert manager.get_task_info(TASK).state == ProgressState.FAILED

    assert (
        await paused_wait_resume.fail_unreadable_wait_task(
            agent,
            task_id=TASK,
            message="Unreadable wait",
            log_event="test_unreadable_failed",
        )
        is True
    )
    assert get_human_interaction_blocker(manager, TASK) is None
    assert agent.finalize_conversation_turn.await_count == 1
    assert agent.send_task_error_response.await_count == 1
    assert TASK not in agent.turn_execution.interrupted_turn_sessions

    # Second call after blocker cleared and archived is a clean no-op.
    assert (
        await paused_wait_resume.fail_unreadable_wait_task(
            agent,
            task_id=TASK,
            message="Unreadable wait",
            log_event="test_unreadable_failed",
        )
        is False
    )
    assert agent.finalize_conversation_turn.await_count == 1
    assert agent.send_task_error_response.await_count == 1


def test_tool_setup_run_repository_for_task_partitioned_separates_unreadable_rows(tmp_path) -> None:
    """UnreadableToolSetupRunError is raised by get/for_task and separated by for_task_partitioned."""

    import json

    from custom_messages.records.tool_setup_runs import (
        RUN_WAITING,
        RunPieceV1,
        ToolSetupRunV1,
    )
    from storage.config import resolve_storage_settings
    from storage.tool_setup_run_repository import (
        ToolSetupRunRepository,
        UnreadableToolSetupRunError,
    )

    repo = ToolSetupRunRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "setup_runs.db")}})
    )
    valid = ToolSetupRunV1(
        run_id="run-valid",
        team_id="team",
        person_id="user-1",
        task_id="task-1",
        agent_id="lead",
        agent_type="TeamArchitect",
        tool_ids=("cli:github",),
        status=RUN_WAITING,
        pieces=(RunPieceV1(piece_id="p1", tool_id="cli:github", kind="access", status="waiting"),),
    )
    repo.create(valid)

    bad_payload = valid.model_dump(mode="json")
    bad_payload["run_id"] = "run-bad"
    bad_payload["unexpected_extra_field"] = "boom"
    with repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO tool_setup_runs (run_id, team_id, task_id, status, version, updated_at, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("run-bad", "team", "task-1", "waiting", 1, "2026-11-19T12:00:00+00:00", json.dumps(bad_payload)),
        )
        conn.commit()

    with pytest.raises(UnreadableToolSetupRunError) as get_exc:
        repo.get("run-bad")
    assert get_exc.value.run_id == "run-bad" and get_exc.value.task_id == "task-1"

    with pytest.raises(UnreadableToolSetupRunError):
        repo.for_task(team_id="team", task_id="task-1")

    readable, unreadable = repo.for_task_partitioned(team_id="team", task_id="task-1")
    assert [r.run_id for r in readable] == ["run-valid"]
    assert len(unreadable) == 1 and unreadable[0].run_id == "run-bad" and unreadable[0].task_id == "task-1"


@pytest.mark.asyncio
async def test_c20_already_failed_notified_and_finalized_archives_without_duplicate_reply(
    manager: TaskManager,
) -> None:
    """C20: already-FAILED task with requester_notified=True and turn_finalized=True archives without double reply."""

    from unittest.mock import AsyncMock

    info = manager.get_task_info(TASK)
    assert info is not None
    info.meta.is_response_requested = True
    record_human_interaction_blocker(manager, TASK, {"kind": "timed_wait", "resume_at": "2026-11-19T12:00:00+00:00"})

    # Task persisted as FAILED (deferred archive), turn finalized, and requester already notified,
    # while archive failed earlier and left the unreadable blocker behind.
    manager.fail_task(
        TASK,
        "Unreadable wait",
        "2026-11-19T12:02:00+00:00",
        defer_archive_until_notified=True,
    )
    manager.mark_terminal_turn_finalized(TASK)
    manager.mark_terminal_requester_notified(TASK)
    assert manager.get_task_info(TASK) is not None
    assert manager.get_task_info(TASK).state == ProgressState.FAILED

    agent = _fake_agent(manager, interrupt_id="i-c20")
    agent.send_task_error_response = AsyncMock()
    agent.finalize_conversation_turn = AsyncMock()

    assert (
        await paused_wait_resume.fail_unreadable_wait_task(
            agent,
            task_id=TASK,
            message="Unreadable wait",
            log_event="test_c20_unreadable_failed",
        )
        is True
    )
    assert get_human_interaction_blocker(manager, TASK) is None
    assert manager.get_task_info(TASK) is None
    archived = manager.get_task_from_db(TASK)
    assert archived is not None and archived["status"] == ProgressState.FAILED
    agent.finalize_conversation_turn.assert_not_awaited()
    agent.send_task_error_response.assert_not_awaited()


def test_c21_unreadable_waiting_setup_run_does_not_block_outlived_run_sweep(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C21: one unreadable WAITING setup run logs a warning and never stops the team's outlived-run sweep."""

    import json

    from custom_agents.access_runtime import withdraw_requests_of_finished_tasks
    from custom_messages.records.tool_setup_runs import (
        RUN_STOPPED,
        RUN_WAITING,
        TASK_ENDED_STOP_REASON,
        RunPieceV1,
        ToolSetupRunV1,
    )
    from storage.config import resolve_storage_settings
    from storage.tool_setup_run_repository import ToolSetupRunRepository

    db_path = tmp_path / "c21.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = ToolSetupRunRepository(settings)

    # Persist an archived finished task whose WAITING setup run outlived it.
    mgr = TaskManager(db_path=str(db_path))
    archive = mgr.task_archive_repository
    mgr.set_owner_identity(AGENT_ID, "Lead", "team", "TeamArchitect")
    assert mgr.add_task(
        Task(task_id="task-finished", task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert mgr.get_next_task_to_process() == "task-finished"
    mgr.complete_task("task-finished", "2026-11-19T12:00:00+00:00")
    assert mgr.get_task_from_db("task-finished") is not None

    valid_outlived = ToolSetupRunV1(
        run_id="run-outlived",
        team_id="team",
        person_id="user-1",
        task_id="task-finished",
        agent_id=AGENT_ID,
        agent_type="TeamArchitect",
        tool_ids=("cli:github",),
        status=RUN_WAITING,
        pieces=(RunPieceV1(piece_id="p1", tool_id="cli:github", kind="access", status="waiting"),),
    )
    repo.create(valid_outlived)

    bad_payload = valid_outlived.model_dump(mode="json")
    bad_payload["run_id"] = "run-bad-waiting"
    bad_payload["task_id"] = "task-bad"
    bad_payload["legacy_unknown_field"] = "unreadable"
    with repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO tool_setup_runs (run_id, team_id, task_id, status, version, updated_at, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("run-bad-waiting", "team", "task-bad", "waiting", 1, "2026-11-19T12:00:00+00:00", json.dumps(bad_payload)),
        )
        conn.commit()

    readable, unreadable = repo.list_waiting_partitioned(team_id="team")
    assert [r.run_id for r in readable] == ["run-outlived"]
    assert len(unreadable) == 1 and unreadable[0].run_id == "run-bad-waiting"

    with caplog.at_level(logging.WARNING):
        withdraw_requests_of_finished_tasks(
            None,
            archive,
            team_id="team",
            runtime_state_store=mgr.runtime_state_store,
            setup_run_repository=repo,
        )

    stopped = repo.get("run-outlived")
    assert stopped is not None and stopped.status == RUN_STOPPED and stopped.stop_reason == TASK_ENDED_STOP_REASON
    assert "event=tool_setup_run_unreadable" in caplog.text
    assert "run_id=run-bad-waiting" in caplog.text


@pytest.mark.asyncio
async def test_c22_fail_unreadable_wait_task_never_fails_task_without_blocker(
    manager: TaskManager,
) -> None:
    """C22: fail_unreadable_wait_task with expected_blocker=None refuses to fail a task with no blocker."""

    from unittest.mock import AsyncMock

    assert get_human_interaction_blocker(manager, TASK) is None
    agent = _fake_agent(manager, interrupt_id=None)
    agent.send_task_error_response = AsyncMock()

    assert (
        await paused_wait_resume.fail_unreadable_wait_task(
            agent,
            task_id=TASK,
            message="Unreadable wait",
            log_event="test_c22_should_not_fail",
            expected_blocker=None,
        )
        is False
    )
    info = manager.get_task_info(TASK)
    assert info is not None and info.state == ProgressState.WAITING
    agent.send_task_error_response.assert_not_awaited()
