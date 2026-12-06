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
    get_human_interaction_blocker,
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
