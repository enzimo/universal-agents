"""Regression tests for Phase 4 Step 9 Checkpoint 1:
- C31/C32: Confirmed Protocol 1 task.stop records requester_notified=True only after
  send_task_cancel_response succeeds (leaving unarchived for retry on error/crash).
- C02: Explicit stop of a running confirmed turn executes local cancellation cleanup
  (stop history + conversation finalization) once rather than twice.
- C03: failure_reply_in_flight suppresses concurrent recovery sweeps during synchronous
  cancel reply delivery, and both duplicate task.stop compensating branches mark
  requester_notified after sending.
- C01: Priority steering lane ordering stays strictly within MAX_PARALLEL_LANES=4 and
  never widens ordinary (non-Run-concurrently) threads off MAIN_LANE.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents import control_runtime, task_terminalization_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
)
from custom_agents.execution_lanes import (
    MAX_PARALLEL_LANES,
    lane_for_task,
    parallel_lane,
)
from custom_agents.execution_lanes_runtime import (
    ParallelLanes,
    parallel_lanes_with_work,
    start_parallel_lanes,
)
from custom_agents.lead_steering_runtime import (
    get_lead_steering_coordinator,
    request_priority_steering_turn,
)
from custom_agents.protocol1_control_work import (
    DecodedTaskStop,
    Protocol1ControlCoordinator,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_queue_safety import next_ready_task
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from runtime_hosting.agent_execution import MAIN_LANE, AgentExecutionLanes
from storage.config import resolve_storage_settings
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from tests.task_work_support import TurnHost, register_turn

NOW = datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)
TEAM_ID = "team_step9_cp1"


def _sqlite_settings(tmp_path: Path, name: str = "cp1.db") -> Any:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def _make_confirmed_p1_agent(
    tmp_path: Path,
    *,
    db_name: str = "cp1.db",
    agent_id: str = "worker_c31",
    task_id: str = "task_c31",
    custody_token: int = 5,
    send_mock: Any | None = None,
) -> tuple[Any, TaskManager, TeamCustodyRepository, Path]:
    db_path = tmp_path / db_name
    settings = _sqlite_settings(tmp_path, db_name)
    tm = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm.set_owner_identity(agent_id, "WorkerC31", TEAM_ID, "Researcher")

    custody_repo = TeamCustodyRepository(settings)
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_ID,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="agent",
            target_id=agent_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token=None,
            person_ref="pref-alice",
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
            sender_session_role="lead",
        )
    )
    claim_res = custody_repo.process_claim(
        team_id=TEAM_ID,
        task_id=task_id,
        claimant_agent_id=agent_id,
        claimant_runtime_id="host-1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"hold_seconds": 60, "renew_every_seconds": 20},
        claimant_session_id=f"sess_{agent_id}",
        now=NOW,
    )
    assert claim_res.record is not None
    actual_token = int(claim_res.record.custody_token)

    assert tm.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="confirmed work"),
        MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1"),
        MessageMeta(
            is_response_requested=True,
            gateway_context=GatewayContext(canonical_user_id="alice"),
        ),
        owner_person_id="alice",
        protocol1_custody=True,
        awaiting_custody=False,
        custody_token=actual_token or custody_token,
    )

    agent = TurnHost(
        id=agent_id,
        name="WorkerC31",
        team_id=TEAM_ID,
        is_team_lead=False,
        task_manager=tm,
        team_comms=SimpleNamespace(send_message=send_mock or AsyncMock()),
        logger=logging.getLogger(__name__),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            agent_id_by_name={},
        ),
        finalize_conversation_turn=AsyncMock(),
        named_agent_type_queue_map={},
        _protocol1_team_custody_repo=custody_repo,
    )
    return agent, tm, custody_repo, db_path


@pytest.mark.asyncio
async def test_c31_confirmed_stop_keeps_unarchived_on_send_error_and_recovers_after_restart(
    tmp_path: Path,
) -> None:
    """C31: direct confirmed task.stop leaves requester_notified=False until reply succeeds."""
    attempts = {"count": 0}
    sent_payloads: list[dict[str, Any]] = []

    async def _send_reply(**kwargs: Any) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient NATS disconnect during cancelled reply")
        sent_payloads.append(kwargs)

    agent, tm, custody_repo, db_path = _make_confirmed_p1_agent(
        tmp_path, db_name="c31_crash.db", task_id="task_c31_confirmed", send_mock=_send_reply
    )
    info = tm.get_task_info("task_c31_confirmed")
    assert info is not None and info.awaiting_custody is False

    # 1. First stop attempt fails inside send_task_cancel_response.
    with pytest.raises(RuntimeError, match="transient NATS disconnect"):
        await control_runtime.stop_task_execution(
            agent,
            task_info=info,
            reason="Stopped by requester.",
            cascade_to_subtasks=False,
            send_response=True,
        )

    assert attempts["count"] == 1
    assert sent_payloads == []
    still_live = tm.get_task_info("task_c31_confirmed")
    assert still_live is not None
    assert still_live.state == ProgressState.CANCELLED
    rec = tm.execution_state.terminalization_records.get("task_c31_confirmed")
    assert rec is not None and rec.requester_notified is False

    # 2. Simulate process restart from durable snapshot; sweep retries once and archives.
    settings = _sqlite_settings(tmp_path, "c31_crash.db")
    tm2 = TaskManager(db_path=str(db_path), storage_settings=settings)
    tm2.set_owner_identity("worker_c31", "WorkerC31", TEAM_ID, "Researcher")
    assert tm2.runtime_snapshot_coordinator.restore_runtime_state() is not None

    rec2 = tm2.execution_state.terminalization_records.get("task_c31_confirmed")
    assert rec2 is not None and rec2.requester_notified is False
    assert tm2.get_task_info("task_c31_confirmed") is not None

    agent2 = TurnHost(
        id="worker_c31",
        name="WorkerC31",
        team_id=TEAM_ID,
        is_team_lead=False,
        task_manager=tm2,
        team_comms=SimpleNamespace(send_message=_send_reply),
        logger=logging.getLogger(__name__),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            agent_id_by_name={},
        ),
        finalize_conversation_turn=AsyncMock(),
        named_agent_type_queue_map={},
        _protocol1_team_custody_repo=custody_repo,
    )

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2,
        (NOW + timedelta(seconds=10)).isoformat(),
        spaced_pass=False,
        notify_failed_requesters=True,
    )

    assert attempts["count"] == 2
    assert len(sent_payloads) == 1
    assert tm2.get_task_info("task_c31_confirmed") is None
    assert "task_c31_confirmed" not in tm2.execution_state.terminalization_records
    archived = tm2.get_task_from_db("task_c31_confirmed")
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value


@pytest.mark.asyncio
async def test_c02_explicit_stop_of_running_confirmed_turn_runs_cleanup_once(
    tmp_path: Path,
) -> None:
    """C02: stopping a running confirmed turn writes one stop history entry and finalizes once."""
    agent, tm, _custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name="c02_once.db", task_id="task_c02_running"
    )
    info = tm.get_task_info("task_c02_running")
    assert info is not None
    assert tm.update_main_task_state("task_c02_running", ProgressState.IN_PROGRESS, NOW.isoformat())

    started = asyncio.Event()

    async def _running_turn() -> None:
        started.set()
        await asyncio.Event().wait()

    turn = asyncio.create_task(_running_turn())
    register_turn(agent, "task_c02_running", turn)

    async def _owner() -> None:
        try:
            await turn
        except asyncio.CancelledError:
            await control_runtime.handle_interrupted_turn(
                agent, task_id="task_c02_running", task_info=info
            )

    owner = asyncio.create_task(_owner())
    try:
        await started.wait()
        result = await control_runtime.stop_task_execution(
            agent,
            task_info=info,
            reason="Stopped while running.",
            cascade_to_subtasks=False,
            send_response=True,
        )
    finally:
        await asyncio.wait_for(owner, 5.0)

    assert result["active_execution_cancelled"] is True
    assert agent.team_comms.send_message.await_count == 1
    assert agent.finalize_conversation_turn.await_count == 1
    assert tm.get_task_info("task_c02_running") is None

    archived = tm.get_task_from_db("task_c02_running")
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value
    main_task = archived["main_task"]
    stop_entries = [
        entry
        for entry in (main_task.execution_history or [])
        if (entry.details or {}).get("reason") == "stop_control"
    ]
    assert len(stop_entries) == 1


@pytest.mark.asyncio
async def test_c03_non_spaced_sweep_blocked_by_in_flight_cancel_reply(
    tmp_path: Path,
) -> None:
    """C03: a non-spaced sweep running while send_task_cancel_response is blocked sends no duplicate."""
    send_entered = asyncio.Event()
    release_send = asyncio.Event()
    send_calls = {"count": 0}

    async def _slow_send(**_kwargs: Any) -> None:
        send_calls["count"] += 1
        send_entered.set()
        await release_send.wait()

    agent, tm, _custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name="c03_race.db", task_id="task_c03_race", send_mock=_slow_send
    )
    info = tm.get_task_info("task_c03_race")
    assert info is not None

    stop_coro = asyncio.create_task(
        control_runtime.cancel_task_tree_locally(
            agent,
            task_info=info,
            reason="Stopped by requester.",
            signal_pending_subtasks=False,
            send_response=True,
        )
    )
    await asyncio.wait_for(send_entered.wait(), 5.0)

    # While send_task_cancel_response is still in flight, fire a non-spaced recovery sweep.
    await task_terminalization_runtime._notify_pending_cancelled_requesters(
        agent,
        tm,
        now_ts=(NOW + timedelta(seconds=1)).isoformat(),
        spaced_pass=False,
    )
    assert send_calls["count"] == 1

    release_send.set()
    await asyncio.wait_for(stop_coro, 5.0)

    assert send_calls["count"] == 1
    assert tm.get_task_info("task_c03_race") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["stopped_tasks", "is_terminal"])
async def test_c03_duplicate_task_stop_compensating_send_marks_notified_and_prevents_sweep_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
) -> None:
    """C03: both duplicate task.stop compensating branches mark requester_notified and archive."""
    control_runtime.register_protocol1_stop_executor_hook()
    task_id = f"task_c03_dup_{branch}"
    agent, tm, custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name=f"c03_{branch}.db", task_id=task_id
    )
    # Put task into CANCELLED with requester_notified=False (simulating earlier send error).
    assert tm.cancel_task(task_id, "Stopped earlier.", NOW.isoformat(), requester_notified=False)
    assert tm.get_task_info(task_id) is not None

    comp_calls = {"count": 0}

    async def _fake_compensating_send(*_args: Any, **_kwargs: Any) -> bool:
        comp_calls["count"] += 1
        return True

    monkeypatch.setattr(
        "custom_agents.protocol1_control_work.send_compensating_cancelled_result",
        _fake_compensating_send,
    )

    ctrl = Protocol1ControlCoordinator(
        agent_id=agent.id,
        logger=logging.getLogger(__name__),
    )
    if branch == "stopped_tasks":
        ctrl.record_task_stopped(task_id, response_sent=False)

    decoded = DecodedTaskStop(
        task_id=task_id,
        stop_id=f"stop_{branch}",
        reason="Stopped by requester.",
        cascade_to_subtasks=False,
        sender_agent_id=None,
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=NOW + timedelta(minutes=10),
    )
    verified: Any = SimpleNamespace(
        frame=SimpleNamespace(
            message_id=f"msg_stop_{branch}",
            issuer=SimpleNamespace(agent=None, runtime="team_services"),
        ),
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=None,
    )
    outcome = await ctrl.handle_task_stop(
        decoded,
        verified,
        agent=agent,
        team_custody_repo=custody_repo,
        team_id=TEAM_ID,
    )
    assert outcome == ("already_stopped" if branch == "stopped_tasks" else "already_terminal")
    assert comp_calls["count"] == 1
    assert tm.get_task_info(task_id) is None

    # A subsequent non-spaced sweep must emit zero extra replies.
    await task_terminalization_runtime._notify_pending_cancelled_requesters(
        agent,
        tm,
        now_ts=(NOW + timedelta(seconds=5)).isoformat(),
        spaced_pass=False,
    )
    assert agent.team_comms.send_message.await_count == 0
    assert custody_repo.get(TEAM_ID, task_id) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["stopped_tasks", "is_terminal"])
async def test_f3_duplicate_task_stop_compensating_send_clears_awaiting_custody_and_unconfirmed_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
) -> None:
    """F3/C24: using a real Protocol1CustodyCoordinator, when a duplicate/terminal task.stop
    compensating send succeeds for a task whose local TaskInfo still had awaiting_custody=True,
    clear_unconfirmed_stop_reply disarms _dropped_terminal_reply_meta, awaiting_custody is cleared,
    the task archives cleanly, and a subsequent late custody.confirmed (custody_token=1) emits
    zero duplicate cancelled task.result replies."""
    from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
    from custom_agents.protocol1_delegation import DecodedCustodyConfirmed

    control_runtime.register_protocol1_stop_executor_hook()
    task_id = f"task_f3_await_{branch}"
    agent, tm, custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name=f"f3_{branch}.db", task_id=task_id
    )
    assert tm.cancel_task(task_id, "Stopped while unconfirmed.", NOW.isoformat(), requester_notified=False)
    info = tm.get_task_info(task_id)
    assert info is not None
    info.awaiting_custody = True

    late_results: list[tuple[str, str, int]] = []

    async def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    real_coord = Protocol1CustodyCoordinator(
        agent_id=agent.id,
        task_manager=tm,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        ack_wait_seconds=60.0,
    )
    real_coord.record_unconfirmed_stop(
        task_id,
        task=info.task,
        header=info.header,
        meta=info.meta,
        reason="Stopped while unconfirmed.",
        reply_target="agent",
        reply_id="lead_1",
        sequence=1,
        custody_token=0,
    )
    assert task_id in real_coord._dropped_terminal_reply_meta
    agent.protocol1.custody_coordinator = real_coord

    comp_calls = {"count": 0}

    async def _fake_compensating_send(*_args: Any, **_kwargs: Any) -> bool:
        comp_calls["count"] += 1
        return True

    monkeypatch.setattr(
        "custom_agents.protocol1_control_work.send_compensating_cancelled_result",
        _fake_compensating_send,
    )

    ctrl = Protocol1ControlCoordinator(
        agent_id=agent.id,
        logger=logging.getLogger(__name__),
    )
    if branch == "stopped_tasks":
        ctrl.record_task_stopped(task_id, response_sent=False)

    decoded = DecodedTaskStop(
        task_id=task_id,
        stop_id=f"stop_f3_{branch}",
        reason="Stopped by requester.",
        cascade_to_subtasks=False,
        sender_agent_id=None,
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=NOW + timedelta(minutes=10),
    )
    verified: Any = SimpleNamespace(
        frame=SimpleNamespace(
            message_id=f"msg_stop_f3_{branch}",
            issuer=SimpleNamespace(agent=None, runtime="team_services"),
        ),
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=None,
    )
    outcome = await ctrl.handle_task_stop(
        decoded,
        verified,
        agent=agent,
        team_custody_repo=custody_repo,
        team_id=TEAM_ID,
    )
    assert outcome == ("already_stopped" if branch == "stopped_tasks" else "already_terminal")
    assert comp_calls["count"] == 1
    assert task_id not in real_coord._dropped_terminal_reply_meta
    assert tm.get_task_info(task_id) is None
    archived = tm.get_task_from_db(task_id)
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value

    # C24: Deliver the in-flight custody.confirmed (custody_token=1 < floor 2) to the real coordinator
    # and prove _emit_late_terminal_closing_result never fires a duplicate cancelled task.result.
    late_confirmed = DecodedCustodyConfirmed(
        task_id=task_id,
        custody_token=1,
        sequence=2,
        reason="claim_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    late_outcome = await real_coord.handle_custody_confirmed(
        late_confirmed,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert late_outcome == "stale"
    assert real_coord.buffered_event_count == 0
    assert late_results == []
    assert agent.team_comms.send_message.await_count == 0


@pytest.mark.asyncio
async def test_c07_no_reply_stop_of_running_confirmed_turn_archives_and_sweep_sends_zero_replies(
    tmp_path: Path,
) -> None:
    """C07: stop_task_execution(send_response=False) on a running confirmed turn (e.g. cut-off deadline)
    archives immediately without leaving requester_notified=False for recovery sweeps."""
    agent, tm, _custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name="c07_noreply.db", task_id="task_c07_noreply"
    )
    info = tm.get_task_info("task_c07_noreply")
    assert info is not None
    assert tm.update_main_task_state("task_c07_noreply", ProgressState.IN_PROGRESS, NOW.isoformat())

    started = asyncio.Event()

    async def _running_turn() -> None:
        started.set()
        await asyncio.Event().wait()

    turn = asyncio.create_task(_running_turn())
    register_turn(agent, "task_c07_noreply", turn)

    async def _owner() -> None:
        try:
            await turn
        except asyncio.CancelledError:
            await control_runtime.handle_interrupted_turn(
                agent, task_id="task_c07_noreply", task_info=info
            )

    owner = asyncio.create_task(_owner())
    try:
        await started.wait()
        await control_runtime.stop_task_execution(
            agent,
            task_info=info,
            reason="Cut-off deadline partial result already sent.",
            cascade_to_subtasks=False,
            send_response=False,
        )
    finally:
        await asyncio.wait_for(owner, 5.0)

    # Task must be archived immediately, and a non-spaced sweep must send zero cancelled replies.
    assert tm.get_task_info("task_c07_noreply") is None
    assert "task_c07_noreply" not in tm.execution_state.terminalization_records
    archived = tm.get_task_from_db("task_c07_noreply")
    assert archived is not None and archived["status"] == ProgressState.CANCELLED.value
    assert agent.team_comms.send_message.await_count == 0

    await task_terminalization_runtime._notify_pending_cancelled_requesters(
        agent,
        tm,
        now_ts=(NOW + timedelta(seconds=5)).isoformat(),
        spaced_pass=False,
    )
    assert agent.team_comms.send_message.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["stopped_tasks", "is_terminal"])
async def test_c08_duplicate_task_stop_skips_compensating_send_while_other_reply_in_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
) -> None:
    """C08: duplicate task.stop skips compensating send when another path holds failure_reply_in_flight."""
    control_runtime.register_protocol1_stop_executor_hook()
    task_id = f"task_c08_inflight_{branch}"
    agent, tm, custody_repo, _db_path = _make_confirmed_p1_agent(
        tmp_path, db_name=f"c08_{branch}.db", task_id=task_id
    )
    assert tm.cancel_task(task_id, "Stopped earlier.", NOW.isoformat(), requester_notified=False)

    comp_calls = {"count": 0}

    async def _fake_compensating_send(*_args: Any, **_kwargs: Any) -> bool:
        comp_calls["count"] += 1
        return True

    monkeypatch.setattr(
        "custom_agents.protocol1_control_work.send_compensating_cancelled_result",
        _fake_compensating_send,
    )

    ctrl = Protocol1ControlCoordinator(agent_id=agent.id, logger=logging.getLogger(__name__))
    if branch == "stopped_tasks":
        ctrl.record_task_stopped(task_id, response_sent=False)

    decoded = DecodedTaskStop(
        task_id=task_id,
        stop_id=f"stop_c08_{branch}",
        reason="Stopped by requester.",
        cascade_to_subtasks=False,
        sender_agent_id=None,
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=NOW + timedelta(minutes=10),
    )
    verified: Any = SimpleNamespace(
        frame=SimpleNamespace(
            message_id=f"msg_stop_c08_{branch}",
            issuer=SimpleNamespace(agent=None, runtime="team_services"),
        ),
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=None,
    )

    with task_terminalization_runtime.failure_reply_in_flight(agent, task_id):
        outcome = await ctrl.handle_task_stop(
            decoded,
            verified,
            agent=agent,
            team_custody_repo=custody_repo,
            team_id=TEAM_ID,
        )

    assert outcome == ("already_stopped" if branch == "stopped_tasks" else "already_terminal")
    assert comp_calls["count"] == 0
    assert tm.get_task_info(task_id) is not None


@pytest.mark.asyncio
async def test_c01_steering_keeps_main_lane_serialized_and_orders_parallel_steering_first_within_cap(
    tmp_path: Path,
) -> None:
    """C01: ordinary threads stay serialized on MAIN_LANE; parallel steering takes priority within cap=4."""
    tm = TaskManager(db_path=str(tmp_path / "lanes.db"))
    tm.set_owner_identity("lead_1", "TeamLead", TEAM_ID, "TeamArchitect")
    tm.parallel_lanes_enabled = True

    def _add_root(tid: str, *, parallel: bool, state: ProgressState = ProgressState.ACCEPTED) -> None:
        assert tm.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"work {tid}"),
            MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="alice",
                    parallel_thread=parallel,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                )
            ),
            owner_person_id="alice",
        )
        if state != ProgressState.ACCEPTED:
            assert tm.update_main_task_state(tid, state, NOW.isoformat())

    # 1. Ordinary (non-Run-concurrently) threads stay strictly on MAIN_LANE.
    _add_root("main_running", parallel=False, state=ProgressState.IN_PROGRESS)
    _add_root("main_queued", parallel=False, state=ProgressState.ACCEPTED)
    _add_root("main_steered", parallel=False, state=ProgressState.WAITING)

    lead = SimpleNamespace(
        id="lead_1",
        is_team_lead=True,
        paused=False,
        should_exit=asyncio.Event(),
        task_manager=tm,
        deferred_inbox=None,
        turn_execution=AgentTurnExecutionState(
            pending_interrupt_responses={},
            parallel_lanes=ParallelLanes(),
            execution_lanes=AgentExecutionLanes(),
        ),
        logger=logging.getLogger(__name__),
        pending_work=AgentPendingWorkState(owned_tasks=set()),
    )
    lead.get_runtime_coordinator = lambda: SimpleNamespace(enabled=lambda: False, available=lambda: False)

    assert await request_priority_steering_turn(lead, "main_steered") is True
    # Must NOT be widened to a parallel lane; stays on MAIN_LANE at front of queue.
    assert lane_for_task(tm, "main_steered") == MAIN_LANE
    assert next_ready_task(tm, MAIN_LANE) is None  # main_running holds main slot
    assert tm.update_main_task_state("main_running", ProgressState.WAITING, NOW.isoformat())
    # Next main-lane turn after main_running finishes is main_steered (ahead of main_queued).
    assert next_ready_task(tm, MAIN_LANE) == "main_steered"

    # 2. Run concurrently threads get their own parallel:<root> lane; at MAX_PARALLEL_LANES=4
    # the cap stays fixed, and a priority-steered parallel lane is ordered first for any freed slot.
    for idx in range(1, MAX_PARALLEL_LANES + 3):
        _add_root(f"par_{idx}", parallel=True, state=ProgressState.ACCEPTED)

    assert lane_for_task(tm, "par_6") == parallel_lane("par_6")
    get_lead_steering_coordinator(lead).mark_priority_requested("par_6")

    ordered = await parallel_lanes_with_work(lead)
    assert ordered[0] == parallel_lane("par_6")

    # Simulate 4 running parallel lanes at the cap: start_parallel_lanes must not start a 5th.
    gate = asyncio.Event()
    started_lanes: list[str] = []

    async def _hold_lane(lane_name: str) -> None:
        started_lanes.append(lane_name)
        await gate.wait()

    for idx in range(1, MAX_PARALLEL_LANES + 1):
        lane_name = parallel_lane(f"par_{idx}")
        lead.turn_execution.parallel_lanes.workers[lane_name] = asyncio.create_task(_hold_lane(lane_name))

    try:
        await start_parallel_lanes(lead)
        assert len(lead.turn_execution.parallel_lanes.workers) == MAX_PARALLEL_LANES
        assert parallel_lane("par_6") not in lead.turn_execution.parallel_lanes.workers
        assert lead.turn_execution.parallel_lanes.limited is True
    finally:
        gate.set()
        await asyncio.gather(*lead.turn_execution.parallel_lanes.workers.values(), return_exceptions=True)
