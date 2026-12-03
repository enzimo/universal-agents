"""Tests for generalized local-wait blocker records and shared paused-wait resume helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents import paused_wait_resume
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    SETUP_RUN_BLOCKER,
    TIMED_WAIT_BLOCKER,
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
    is_setup_run_blocker,
    is_timed_wait_blocker,
    is_wait_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState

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


def _timed_record(wait_id: str = "w-wait") -> dict:
    return {
        "kind": TIMED_WAIT_BLOCKER,
        "wait_id": wait_id,
        "minutes": 10,
        "resume_at": "2026-11-26T06:00:00+00:00",
        "reason": "wait for redeploy",
    }


def _setup_record(run_id: str = "run-1") -> dict:
    return {
        "kind": SETUP_RUN_BLOCKER,
        "run_id": run_id,
    }


def test_wait_blocker_predicates_and_lifecycle(manager: TaskManager) -> None:
    record = _timed_record("w-wait")
    assert is_timed_wait_blocker(record)
    assert is_timed_wait_blocker(record, "w-wait")
    assert not is_timed_wait_blocker(record, "w-other")
    assert not is_setup_run_blocker(record)
    assert not is_wait_blocker(record, ACCESS_REQUEST_BLOCKER)

    setup = _setup_record("run-1")
    record_human_interaction_blocker(manager, TASK, setup)
    assert is_setup_run_blocker(get_human_interaction_blocker(manager, TASK), "run-1")
    assert clear_human_interaction_blocker(manager, TASK)
    assert get_human_interaction_blocker(manager, TASK) is None


def _fake_agent(manager: TaskManager, **_kwargs) -> SimpleNamespace:
    return SimpleNamespace(
        id=AGENT_ID,
        task_manager=manager,
    )


@pytest.mark.asyncio
async def test_resume_from_note_for_timed_wait(
    manager: TaskManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    record_human_interaction_blocker(manager, TASK, _timed_record("w-wait"))
    agent = _fake_agent(manager, interrupt_id=None)

    resumed = await paused_wait_resume.resume_from_note(
        agent,
        task_id=TASK,
        kind=TIMED_WAIT_BLOCKER,
        wait_id="w-wait",
        note="The 10-minute wait ended at 2026-11-26T06:00:00Z.",
        history="Timed wait ended; the task resumes.",
        history_details={"event": "timed_wait_ended", "wait_id": "w-wait", "how": "note"},
        wake=True,
    )

    assert resumed is True
    assert get_human_interaction_blocker(manager, TASK) is None
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == [TASK]
    assert "10-minute wait ended" in manager.read_runtime_resume_directive(TASK)
    assert woken == [agent]


@pytest.mark.parametrize(
    ("kind", "wait_id", "record", "parent_task_id"),
    [
        (TIMED_WAIT_BLOCKER, "i-top", _timed_record("i-top"), None),
        (TIMED_WAIT_BLOCKER, "i-del", _timed_record("i-del"), "parent-on-lead"),
        (
            SETUP_RUN_BLOCKER,
            "run-1",
            {"kind": SETUP_RUN_BLOCKER, "run_id": "run-1", "interrupt_id": "i-setup"},
            None,
        ),
    ],
    ids=["top_level_timed_wait", "delegated_timed_wait", "setup_run_wait"],
)
def test_c02_atomic_resume_wait_from_note_matches_multi_step_sequence(
    tmp_path: Path,
    kind: str,
    wait_id: str,
    record: dict,
    parent_task_id: str | None,
) -> None:
    """C02 differential test: single-write resume_wait_from_note produces the same persisted state as the old sequence."""
    from custom_agents.task_state_transitions import resume_wait_from_note
    from custom_messages.enums import TaskHistoryImportance, TaskHistoryType

    ts = "2026-11-26T06:10:00+00:00"
    note = "Wait ended; continue."
    history = "Wait ended; task resumed."
    details = {"event": "wait_ended", "id": wait_id}

    def _setup(name: str) -> TaskManager:
        mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
        mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
        assert mgr.add_task(
            Task(task_id=TASK, task_type=MessageMetaType.REQUEST, parent_task_id=parent_task_id),
            MessageHeader(from_agent_id="lead"),
            MessageMeta(),
            owner_person_id=None,
        )
        assert mgr.get_next_task_to_process() == TASK
        mgr.update_main_task_state(TASK, ProgressState.WAITING, "2026-11-26T06:00:00+00:00")
        record_human_interaction_blocker(mgr, TASK, record)
        return mgr

    old_mgr = _setup("old")
    old_mgr.append_runtime_resume_directive(TASK, note)
    assert clear_human_interaction_blocker(old_mgr, TASK)
    old_mgr.append_history_entry(
        TASK,
        history,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=ts,
        details=details,
    )
    old_mgr.update_main_task_state(TASK, ProgressState.ACCEPTED, ts)
    assert old_mgr.enqueue_task(TASK, front=True)

    new_mgr = _setup("new")
    persist_calls: list[int] = []
    orig_persist = new_mgr._persist_runtime_state

    def counting_persist(*args, **kwargs):
        persist_calls.append(1)
        return orig_persist(*args, **kwargs)

    new_mgr._persist_runtime_state = counting_persist  # type: ignore[method-assign]
    assert resume_wait_from_note(
        new_mgr,
        TASK,
        kind=kind,
        wait_id=wait_id,
        note=note,
        history=history,
        history_details=details,
        timestamp=ts,
        front=True,
    )
    assert len(persist_calls) == 1

    # Compare all durable fields (excluding generated history entry_ids).
    old_info, new_info = old_mgr.get_task_info(TASK), new_mgr.get_task_info(TASK)
    assert new_info.state == old_info.state == ProgressState.ACCEPTED
    assert [s for s, _ in new_info.task.task_state] == [s for s, _ in old_info.task.task_state]
    assert new_info.task.task_state[1:] == old_info.task.task_state[1:]
    assert list(new_mgr.task_state.task_queue) == list(old_mgr.task_state.task_queue) == [TASK]
    assert new_mgr.task_state.waiting_top_level_task_ids == old_mgr.task_state.waiting_top_level_task_ids
    assert new_mgr.task_state.current_in_progress_task_id == old_mgr.task_state.current_in_progress_task_id
    assert new_mgr.task_state.human_interaction_blockers == old_mgr.task_state.human_interaction_blockers == {}
    assert new_mgr.read_runtime_resume_directive(TASK) == old_mgr.read_runtime_resume_directive(TASK) == note
    old_hist = [(e.entry_type, e.importance, e.summary, e.details, e.timestamp) for e in old_info.task.execution_history]
    new_hist = [(e.entry_type, e.importance, e.summary, e.details, e.timestamp) for e in new_info.task.execution_history]
    assert [row[:-1] for row in new_hist] == [row[:-1] for row in old_hist]
    assert new_hist[-2:] == old_hist[-2:]
    reloaded = TaskManager(db_path=str(tmp_path / "new.db"))
    reloaded.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
    reloaded.restore_runtime_state()
    assert reloaded.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(reloaded.task_state.task_queue) == [TASK]
    assert reloaded.read_runtime_resume_directive(TASK) == note
    assert get_human_interaction_blocker(reloaded, TASK) is None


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
    before = manager._export_runtime_state()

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
    assert manager._export_runtime_state() == before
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
    before_err = mgr_err._export_runtime_state()
    monkeypatch.setattr(mgr_err, "_persist_runtime_state", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("locked")))
    with pytest.raises(RuntimeError, match="locked"):
        resume_wait_from_note(
            mgr_err, TASK, kind=TIMED_WAIT_BLOCKER, wait_id="i-wait",
            note="Note", history="Ended", history_details={}, timestamp=_now(),
        )
    assert mgr_err._export_runtime_state() == before_err

    # 2. TaskCustodyTakenOver: drops just this task and returns normally -> returns False.
    mgr_taken = _fresh("taken")
    monkeypatch.setattr(mgr_taken, "_persist_runtime_state", lambda *_a, **_k: mgr_taken._forget_task(TASK))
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

    monkeypatch.setattr(mgr_lost, "_persist_runtime_state", lose_all)
    with pytest.raises(RuntimeCustodyLost):
        resume_wait_from_note(
            mgr_lost, TASK, kind=TIMED_WAIT_BLOCKER, wait_id="i-wait",
            note="Note", history="Ended", history_details={}, timestamp=_now(),
        )
    assert mgr_lost.task_state.tasks == {}
    assert mgr_lost.task_state.human_interaction_blockers == {}
    assert list(mgr_lost.task_state.task_queue) == []


def test_c01_resume_wait_from_note_refuses_while_task_is_not_waiting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C01: resume_wait_from_note refuses while IN_PROGRESS, keeping the blocker intact until WAITING commits."""
    from custom_agents.task_state_transitions import resume_wait_from_note

    mgr = TaskManager(db_path=str(tmp_path / "c01.db"))
    mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
    assert mgr.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert mgr.get_next_task_to_process() == TASK
    mgr.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())
    # Task is IN_PROGRESS (pause has saved its blocker, not yet transitioned to WAITING).
    record_human_interaction_blocker(mgr, TASK, _timed_record("w-early"))
    before = mgr._export_runtime_state()

    with caplog.at_level(logging.INFO):
        assert (
            resume_wait_from_note(
                mgr,
                TASK,
                kind=TIMED_WAIT_BLOCKER,
                wait_id="w-early",
                note="Too early",
                history="Too early",
                history_details={"event": "timed_wait_ended"},
                timestamp=_now(),
            )
            is False
        )
    assert "event=wait_resume_not_waiting" in caplog.text
    assert mgr._export_runtime_state() == before
    assert get_human_interaction_blocker(mgr, TASK) is not None

    # Once WAITING is saved, the same resume succeeds cleanly in one write.
    mgr.update_main_task_state(TASK, ProgressState.WAITING, _now())
    assert (
        resume_wait_from_note(
            mgr,
            TASK,
            kind=TIMED_WAIT_BLOCKER,
            wait_id="w-early",
            note="Wait ended.",
            history="Wait ended.",
            history_details={"event": "timed_wait_ended"},
            timestamp=_now(),
        )
        is True
    )
    assert mgr.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK]
    assert get_human_interaction_blocker(mgr, TASK) is None


def test_c06_requeue_task_with_note_is_atomic_and_rolls_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: requeue_task_with_note commits note+history+ACCEPTED+queue in one write and rolls back on failure."""
    from custom_agents.task_state_transitions import requeue_task_with_note

    mgr = TaskManager(db_path=str(tmp_path / "c06.db"))
    mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
    assert mgr.add_task(
        Task(task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    assert mgr.get_next_task_to_process() == TASK
    mgr.update_main_task_state(TASK, ProgressState.IN_PROGRESS, _now())

    before = mgr._export_runtime_state()
    orig_persist = mgr._persist_runtime_state
    calls = [0]

    def fail_once(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("disk busy")
        return orig_persist(*args, **kwargs)

    monkeypatch.setattr(mgr, "_persist_runtime_state", fail_once)
    with pytest.raises(RuntimeError, match="disk busy"):
        requeue_task_with_note(
            mgr,
            TASK,
            note="Wait refused at start.",
            history="Timed wait refused at start.",
            history_details={"event": "timed_wait_refused"},
            timestamp=_now(),
            front=True,
        )
    assert mgr._export_runtime_state() == before
    assert mgr.get_task_info(TASK).state == ProgressState.IN_PROGRESS
    assert mgr.read_runtime_resume_directive(TASK) is None

    # Retry succeeds in one persist call.
    calls[0] = 0
    monkeypatch.setattr(mgr, "_persist_runtime_state", lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), orig_persist(*a, **k)))
    assert (
        requeue_task_with_note(
            mgr,
            TASK,
            note="Wait refused at start.",
            history="Timed wait refused at start.",
            history_details={"event": "timed_wait_refused"},
            timestamp=_now(),
            front=True,
        )
        is True
    )
    assert calls[0] == 1
    assert mgr.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK]
    assert mgr.read_runtime_resume_directive(TASK) == "Wait refused at start."


# -- A3: missing access-request rows resume from note and log a warning -----------------------


def _access_agent(tmp_path: Path, name: str, *, task_id: str = TASK):
    from storage.access_repository import AccessRepository

    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity(AGENT_ID, "Worker", "team", "Worker")
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run tool"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id="person-1",
    )
    assert mgr.get_next_task_to_process() == task_id
    mgr.update_main_task_state(task_id, ProgressState.WAITING, _now())
    store = AccessRepository(mgr.storage_settings)
    agent = SimpleNamespace(
        id=AGENT_ID,
        team_id="team",
        named_agent_type="Worker",
        task_manager=mgr,
        authorization_config={"enabled": True},
    )
    return agent, mgr, store


def _make_access_request(request_id: str, *, task_id: str = TASK, status: str = "waiting"):
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestStatus,
        AccessRequestV1,
        AccessReviewChoice,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    st = AccessRequestStatus(status)
    decision = AccessReviewChoice.APPROVE if st is AccessRequestStatus.GRANTED else None
    return AccessRequestV1(
        request_id=request_id,
        team_id="team",
        requester_agent_id=AGENT_ID,
        requester_agent_type="Worker",
        person_id="person-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="Worker"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.READ,
        reason="Need github read",
        task_id=task_id,
        created_at_utc=datetime.now(timezone.utc),
        status=st,
        decision=decision,
    )


def _delete_access_request_row(store, request_id: str) -> None:
    with store._connect() as conn:
        conn.begin_write()
        conn.execute("DELETE FROM access_requests WHERE request_id = ?", (request_id,))
        conn.commit()


@pytest.mark.asyncio
async def test_a3_missing_access_request_row_resumes_on_poll_and_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A3: a WAITING task whose access request row was deleted resumes from a note on poll and logs a warning."""

    from custom_agents import access_request_runtime, access_runtime

    agent, mgr, store = _access_agent(tmp_path, "a3_poll")
    req = _make_access_request("req-deleted-1")
    store.create_request(req)
    record_human_interaction_blocker(
        mgr,
        TASK,
        {"kind": ACCESS_REQUEST_BLOCKER, "wait_id": "req-deleted-1", "access_request_id": "req-deleted-1"},
    )
    _delete_access_request_row(store, "req-deleted-1")

    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    monkeypatch.setattr(
        access_runtime,
        "runtime_requests",
        lambda _agent: SimpleNamespace(service=SimpleNamespace(store=store)),
    )

    with caplog.at_level(logging.WARNING):
        resumed = await access_request_runtime.resume_decided_access_waits(agent, now=100.0)

    assert resumed == 1
    assert get_human_interaction_blocker(mgr, TASK) is None
    assert mgr.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK]
    assert woken == [agent]
    note = mgr.read_runtime_resume_directive(TASK) or ""
    assert "req-deleted-1" in note
    assert "no longer exist" in note
    warnings = [r for r in caplog.records if "event=access_request_missing_row" in r.getMessage()]
    assert len(warnings) == 1
    assert "missing_request_ids=req-deleted-1" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_a3_missing_access_request_row_resumes_in_resume_if_all_decided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A3: resume_if_all_decided immediately resumes when the waited access request row is already gone."""

    from custom_agents import access_request_runtime, access_runtime

    agent, mgr, store = _access_agent(tmp_path, "a3_immediate")
    record_human_interaction_blocker(
        mgr,
        TASK,
        {"kind": ACCESS_REQUEST_BLOCKER, "wait_id": "req-gone-now", "access_request_id": "req-gone-now"},
    )

    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    monkeypatch.setattr(
        access_runtime,
        "runtime_requests",
        lambda _agent: SimpleNamespace(service=SimpleNamespace(store=store)),
    )

    with caplog.at_level(logging.WARNING):
        resumed = await access_request_runtime.resume_if_all_decided(
            agent, task_id=TASK, request_ids=["req-gone-now"]
        )

    assert resumed is True
    assert get_human_interaction_blocker(mgr, TASK) is None
    assert mgr.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK]
    assert woken == [agent]
    note = mgr.read_runtime_resume_directive(TASK) or ""
    assert "req-gone-now" in note
    assert "no longer exist" in note
    assert "event=access_request_missing_row" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["poll", "event"])
async def test_a3_batch_with_missing_row_waits_while_sibling_waiting_then_resumes_with_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, via: str
) -> None:
    """A3: in a batch wait, a missing sibling does not interrupt a still-WAITING sibling; once decided, both are reported."""

    from custom_agents import access_request_runtime, access_runtime, tool_setup_run_runtime
    from custom_messages.contracts.access_v2 import AccessRequestResolvedV1

    agent, mgr, store = _access_agent(tmp_path, f"a3_batch_{via}")
    req1 = _make_access_request("req-b1", status="waiting")
    req2 = _make_access_request("req-b2", status="waiting")
    store.create_request(req1)
    store.create_request(req2)
    record_human_interaction_blocker(
        mgr,
        TASK,
        {
            "kind": ACCESS_REQUEST_BLOCKER,
            "wait_id": "batch-w1",
            "access_request_id": "req-b1",
            "access_request_ids": ["req-b1", "req-b2"],
        },
    )
    _delete_access_request_row(store, "req-b2")

    woken: list = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)
    monkeypatch.setattr(
        access_runtime,
        "runtime_requests",
        lambda _agent: SimpleNamespace(service=SimpleNamespace(store=store)),
    )

    # While req-b1 is still WAITING, the task must stay paused.
    assert await access_request_runtime.resume_decided_access_waits(agent, now=100.0) == 0
    assert await access_request_runtime.resume_if_all_decided(
        agent, task_id=TASK, request_ids=["req-b1", "req-b2"]
    ) is False
    assert mgr.get_task_info(TASK).state == ProgressState.WAITING
    assert get_human_interaction_blocker(mgr, TASK) is not None

    # Once req-b1 is decided, the task resumes with req-b1's decision AND req-b2 reported as missing.
    store.finish_request(_make_access_request("req-b1", status="granted"))

    async def _not_setup(*_a, **_k) -> bool:
        return False

    monkeypatch.setattr(tool_setup_run_runtime, "on_access_decided", _not_setup)

    with caplog.at_level(logging.WARNING):
        if via == "poll":
            assert await access_request_runtime.resume_decided_access_waits(agent, now=200.0) == 1
        else:
            await access_request_runtime.handle_access_request_resolved(
                agent,
                message=AccessRequestResolvedV1(message_id="msg-b1", request_id="req-b1", team_id="team"),
            )

    assert get_human_interaction_blocker(mgr, TASK) is None
    assert mgr.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK]
    assert woken == [agent]
    note = mgr.read_runtime_resume_directive(TASK) or ""
    assert "req-b1" in note and '"status": "granted"' in note
    assert "req-b2" in note and '"status": "missing"' in note
    assert "no longer exist" in note
    warnings = [r for r in caplog.records if "event=access_request_missing_row" in r.getMessage()]
    assert len(warnings) == 1
    assert "missing_request_ids=req-b2" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_a3_db_error_reading_request_is_not_treated_as_missing_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A3: an ordinary database error reading a request propagates instead of resuming as a missing row."""

    import sqlite3
    from custom_agents import access_request_runtime, access_runtime

    agent, mgr, store = _access_agent(tmp_path, "a3_dberr")
    record_human_interaction_blocker(
        mgr,
        TASK,
        {"kind": ACCESS_REQUEST_BLOCKER, "wait_id": "req-err", "access_request_id": "req-err"},
    )
    monkeypatch.setattr(
        store,
        "get_request",
        lambda _rid: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    monkeypatch.setattr(
        access_runtime,
        "runtime_requests",
        lambda _agent: SimpleNamespace(service=SimpleNamespace(store=store)),
    )

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        await access_request_runtime.resume_if_all_decided(agent, task_id=TASK, request_ids=["req-err"])
    assert mgr.get_task_info(TASK).state == ProgressState.WAITING
    assert get_human_interaction_blocker(mgr, TASK) is not None


@pytest.mark.asyncio
async def test_f8_mid_transition_fail_task_error_and_restart_complete_terminalization_and_notify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8: mid-transition fail_task error or restart after FAILED persisted still archives, cleans up, and tells the person."""

    from datetime import datetime, timezone
    from custom_agents import access_runtime, paused_wait_resume, timed_wait_runtime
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

    # Probe 6a: fail_task raises on tracking _persist_runtime_state after _save_task_state_change saved FAILED.
    mgr_a = TaskManager(db_path=str(tmp_path / "f8a.db"))
    mgr_a.set_owner_identity("agent-1", "Worker", "team", "Worker")
    task_a = "task-f8a-timer"
    mgr_a.add_task(
        Task(task_id=task_a, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    mgr_a.get_next_task_to_process()
    mgr_a.update_main_task_state(task_a, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr_a, task_a, {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"})

    sent_a: list[str] = []

    async def _send_err_a(_task, _hdr, _meta, msg):
        sent_a.append(msg)

    agent_a = SimpleNamespace(
        id="agent-1",
        team_id="team",
        named_agent_type="Worker",
        task_manager=mgr_a,
        _send_task_error_response=_send_err_a,
    )
    orig_persist = mgr_a._persist_runtime_state
    calls_a = {"n": 0}

    def _fail_tracking_once():
        calls_a["n"] += 1
        if calls_a["n"] == 1:
            raise RuntimeError("transient sqlite busy during tracking persist")
        return orig_persist()

    mgr_a._persist_runtime_state = _fail_tracking_once
    ok_a = await paused_wait_resume.fail_unreadable_wait_task(
        agent_a,
        task_id=task_a,
        message=timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE,
        log_event="timed_wait_unreadable_failed",
    )
    mgr_a._persist_runtime_state = orig_persist
    assert ok_a is True
    assert sent_a == [timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE]
    assert mgr_a.get_task_info(task_a) is None
    assert task_a not in mgr_a.task_state.waiting_top_level_task_ids
    assert mgr_a.get_task_from_db(task_a)["status"] == ProgressState.FAILED
    assert get_human_interaction_blocker(mgr_a, task_a) is None

    # Probe 6b: process crashes right after _save_task_state_change persisted FAILED; restarted process finishes cleanup.
    db_b = str(tmp_path / "f8b.db")
    mgr1 = TaskManager(db_path=db_b)
    mgr1.set_owner_identity("agent-1", "Worker", "team", "Worker")
    task_b = "task-f8b-restart"
    mgr1.add_task(
        Task(task_id=task_b, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        owner_person_id=None,
    )
    mgr1.get_next_task_to_process()
    mgr1.update_main_task_state(task_b, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr1, task_b, {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"})
    store_b = AccessRepository(mgr1.storage_settings)
    store_b.create_request(
        AccessRequestV1(
            request_id="req-f8b-old",
            team_id="team",
            kind=AccessRequestKind.ACCESS,
            requester_agent_id="agent-1",
            requester_agent_type="Worker",
            person_id="user-1",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team/Worker"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
            level=AccessLevel.READ,
            reason="Need GitHub",
            task_id=task_b,
            status=AccessRequestStatus.WAITING,
            created_at_utc=datetime.now(timezone.utc),
        )
    )
    # Persist FAILED without archiving or clearing blocker (simulated crash right after _save_task_state_change).
    mgr1._save_task_state_change(mgr1.get_task_info(task_b), ProgressState.FAILED, datetime.now(timezone.utc).isoformat())

    mgr2 = TaskManager(db_path=db_b)
    mgr2.set_owner_identity("agent-2", "Worker", "team", "Worker")
    assert mgr2.restore_runtime_state_for_owner_ids(["agent-1"]) is not None
    sent_b: list[str] = []

    async def _send_err_b(_task, _hdr, _meta, msg):
        sent_b.append(msg)

    agent2 = SimpleNamespace(
        id="agent-2",
        team_id="team",
        named_agent_type="Worker",
        task_manager=mgr2,
        _send_task_error_response=_send_err_b,
    )
    withdrawn_ids: list[str] = []

    def _fake_requests(_agent):
        return SimpleNamespace(
            service=SimpleNamespace(store=store_b, end_task_grants=lambda _ids: None),
            withdraw=lambda rid, why="": withdrawn_ids.append(rid),
        )

    monkeypatch.setattr(access_runtime, "runtime_requests", _fake_requests)
    await timed_wait_runtime.resume_due_timed_waits(agent2, at_start=True)
    assert sent_b == [timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE]
    assert mgr2.get_task_info(task_b) is None
    assert get_human_interaction_blocker(mgr2, task_b) is None
    assert mgr2.get_task_from_db(task_b)["status"] == ProgressState.FAILED
    assert withdrawn_ids == ["req-f8b-old"]
    # Subsequent pass does not send a duplicate message.
    await timed_wait_runtime.resume_due_timed_waits(agent2, at_start=False)
    assert len(sent_b) == 1


@pytest.mark.asyncio
async def test_c23_finish_failed_task_terminalization_does_not_duplicate_plan_step_retry_or_recovery_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C23: re-running terminalization after merges already ran never queues a 2nd RETRY_STEP task or duplicates recovery merge/history."""

    from unittest.mock import AsyncMock

    from custom_agents import timed_wait_runtime
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ExecutionPlanItemStatus, PlanStepFailurePolicy, TaskHistoryType

    # Part 1: fail_task raises in objective_work_coordinator.finish_for_task (after merge_plan_step_result_and_continue
    # already queued one RETRY_STEP task, before _save_completed_task archived the step task).
    # finish_failed_task_terminalization runs on the still-active FAILED step task and must NOT queue a 2nd retry or duplicate history.
    mgr_1 = TaskManager(db_path=str(tmp_path / "c23_finish.db"))
    mgr_1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    assert mgr_1.add_task(
        Task(task_id="root-c23-1", task_type=MessageMetaType.REQUEST, problem_statement="Root task"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv-c23-1"),
        owner_person_id=None,
    )
    plan_1 = mgr_1.activate_plan_execution(
        "root-c23-1",
        steps=[{"title": "Fragile step", "objective": "Retry once on transient failure"}],
        final_review=False,
    )
    assert plan_1 is not None
    step_task_1 = plan_1.plan_steps[0].current_step_task_id
    assert step_task_1 is not None
    mgr_1.update_main_task_state(step_task_1, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr_1, step_task_1, {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"})

    orig_finish = mgr_1.objective_work_coordinator.finish_for_task
    finish_calls = {"n": 0}

    def _fail_finish_once(*args, **kwargs):
        finish_calls["n"] += 1
        if finish_calls["n"] == 1:
            raise RuntimeError("transient error in finish_for_task after merges ran")
        return orig_finish(*args, **kwargs)

    monkeypatch.setattr(mgr_1.objective_work_coordinator, "finish_for_task", _fail_finish_once)
    agent_1 = SimpleNamespace(
        id="agent-1",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=mgr_1,
        _send_task_error_response=AsyncMock(),
    )
    ok_1 = await paused_wait_resume.fail_unreadable_wait_task(
        agent_1,
        task_id=step_task_1,
        message=timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE,
        log_event="timed_wait_unreadable_failed",
    )
    assert ok_1 is True
    assert finish_calls["n"] == 2
    assert mgr_1.get_task_info(step_task_1) is None
    plan_1_after = mgr_1.get_plan(plan_1.plan_id)
    assert plan_1_after is not None
    assert plan_1_after.plan_steps[0].last_failure_policy == PlanStepFailurePolicy.RETRY_STEP
    assert plan_1_after.plan_steps[0].status == ExecutionPlanItemStatus.IN_PROGRESS
    retry_links_1 = [
        tid
        for tid, lnk in mgr_1.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan_1.plan_id and tid != step_task_1
    ]
    assert len(retry_links_1) == 1
    archived_1 = mgr_1.get_task_from_db(step_task_1)["main_task"]
    failed_entries_1 = [
        e
        for e in archived_1.execution_history
        if e.entry_type == TaskHistoryType.ERROR_EVENT
        and e.summary == f"Task failed: {timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE}"
    ]
    assert len(failed_entries_1) == 1

    # Part 2: fail_task raises in review_objective_after_task_terminal for a plan-step task with RETRY_STEP.
    mgr_2 = TaskManager(db_path=str(tmp_path / "c23_review.db"))
    mgr_2.set_owner_identity("agent-2", "Manager", "team", "TeamArchitect")
    assert mgr_2.add_task(
        Task(task_id="root-c23-2", task_type=MessageMetaType.REQUEST, problem_statement="Root task"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv-c23-2"),
        owner_person_id=None,
    )
    plan_2 = mgr_2.activate_plan_execution(
        "root-c23-2",
        steps=[{"title": "Fragile step 2", "objective": "Retry once on transient failure"}],
        final_review=False,
    )
    assert plan_2 is not None
    step_task_2 = plan_2.plan_steps[0].current_step_task_id
    assert step_task_2 is not None
    mgr_2.update_main_task_state(step_task_2, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr_2, step_task_2, {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"})

    monkeypatch.setattr(
        mgr_2,
        "review_objective_after_task_terminal",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("transient error in objective review")),
    )
    agent_2 = SimpleNamespace(
        id="agent-2",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=mgr_2,
        _send_task_error_response=AsyncMock(),
    )
    ok_2 = await paused_wait_resume.fail_unreadable_wait_task(
        agent_2,
        task_id=step_task_2,
        message=timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE,
        log_event="timed_wait_unreadable_failed",
    )
    assert ok_2 is True
    retry_links_2 = [
        tid
        for tid, lnk in mgr_2.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan_2.plan_id and tid != step_task_2
    ]
    assert len(retry_links_2) == 1

    # Part 3: isolated recovery task whose fail_task raises in finish_for_task -> second pass skips duplicate recovery merge.
    mgr_3 = TaskManager(db_path=str(tmp_path / "c23_recovery.db"))
    mgr_3.set_owner_identity("agent-3", "Manager", "team", "TeamArchitect")
    assert mgr_3.add_task(
        Task(task_id="root-c23-3", task_type=MessageMetaType.REQUEST, problem_statement="Root task"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv-c23-3"),
        owner_person_id=None,
    )
    plan_3 = mgr_3.activate_plan_execution(
        "root-c23-3",
        steps=[{"title": "Step 3", "objective": "Do step 3"}],
        final_review=False,
    )
    assert plan_3 is not None
    rec_info = mgr_3.start_isolated_recovery_task(
        "root-c23-3",
        failure_type="critical_context_pressure",
        failure_summary="Context too large",
        recovery_brief="Recover cleanly",
        recovery_task_id="rec-c23-3",
        branch_id="branch-c23-3",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="conv-rec-c23-3"),
        agent_name="Manager",
        agent_id="agent-3",
    )
    assert rec_info is not None
    mgr_3.update_main_task_state("rec-c23-3", ProgressState.WAITING, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr_3, "rec-c23-3", {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"})

    orig_finish_3 = mgr_3.objective_work_coordinator.finish_for_task
    finish_calls_3 = {"n": 0}

    def _fail_finish_3_once(*args, **kwargs):
        finish_calls_3["n"] += 1
        if finish_calls_3["n"] == 1:
            raise RuntimeError("transient error after recovery merge")
        return orig_finish_3(*args, **kwargs)

    monkeypatch.setattr(mgr_3.objective_work_coordinator, "finish_for_task", _fail_finish_3_once)
    agent_3 = SimpleNamespace(
        id="agent-3",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=mgr_3,
        _send_task_error_response=AsyncMock(),
    )
    ok_3 = await paused_wait_resume.fail_unreadable_wait_task(
        agent_3,
        task_id="rec-c23-3",
        message=timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE,
        log_event="timed_wait_unreadable_failed",
    )
    assert ok_3 is True
    assert finish_calls_3["n"] == 2
    orig_history = mgr_3.get_task_info("root-c23-3").task.execution_history
    recovery_merge_entries = [e for e in orig_history if "Isolated recovery did not complete cleanly." in e.summary]
    assert len(recovery_merge_entries) == 1
