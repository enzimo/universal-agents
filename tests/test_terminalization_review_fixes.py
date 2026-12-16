"""Regression tests for PR #280 review findings F1–F14 (excluding F12/F13/F15 covered elsewhere).

Every test here reproduces a concrete defect verified on commit 280ed195 and
asserts the fixed behavior.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents import (
    contract_drain,
    lease_loss_wind_down,
    runtime_recovery,
    subtask_watchdog_runtime,
    task_terminalization_runtime,
    turn_failure_runtime,
)
from custom_agents.provider_limits import ProviderLimitExhausted
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_delegation import (
    DecodedCustodyConfirmed,
    DecodedCustodyMoved,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_terminalization import (
    MAX_SPACED_TERMINALIZATION_ATTEMPTS,
    MIN_FORCE_ARCHIVE_AGE_SECONDS,
    MIN_SPACED_RETRY_INTERVAL_SECONDS,
    TaskManagerTerminalizationMixin,
    run_fail_task_sync,
)
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    TaskTerminalizationRecord,
    TerminalEffect,
)
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveEventType,
    ProgressState,
    TaskHistoryType,
)
from custom_messages.records.objectives import ObjectiveEventRecord
from storage.activity_collector_repository import create_activity_collector_repository
from storage.config import resolve_storage_settings
from storage.team_custody_repository import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_FAILED,
    TeamCustodyRepository,
)
import strands_main
from tests.test_operator_snapshot_custody import _seed_runtime_task
from tests.test_terminalization_engine import _setup_task_with_objective
from tests.test_terminalization_protocol1_custody import (
    TEAM,
    _add_task,
    _fake_agent,
    _manager_with_settings,
    _seed_custody_row,
    _sqlite_settings,
)

_BASE_UTC = datetime.now(timezone.utc) + timedelta(hours=1)


def _utc(offset_seconds: int = 0) -> str:
    return (_BASE_UTC + timedelta(seconds=offset_seconds)).isoformat()


def _make_manager(db_path: Path, *, owner_id: str = "agent_a", team_id: str = TEAM) -> TaskManager:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}}
    )
    mgr = TaskManager(db_path=str(db_path), storage_settings=settings)
    mgr.set_owner_identity(owner_id, owner_id, team_id, TEAM_ARCHITECT_AGENT_TYPE)
    return mgr


# ---------------------------------------------------------------------------
# F1: Unarchived terminal tasks with cancellation tombstones, closed custody
# rows (including mismatched terminal state), or legacy records are never
# dropped without archiving.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f1_cancelled_and_failed_tasks_with_tombstone_survive_restart_and_archive_without_reply(
    tmp_path: Path,
) -> None:
    """F1 (FA-1): Terminal tasks with runtime_task_cancellations tombstones survive restart and adoption and archive without replying."""
    db = tmp_path / "f1_tombstone.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(mgr, "task_cancel_1", response_requested=True)
    _add_task(mgr, "task_failed_tomb", response_requested=True)

    mgr.record_execution_graph_cancelled(
        root_task_id="task_cancel_1",
        task_ids=["task_cancel_1"],
        canonical_user_id="user_1",
        command_id="cmd_1",
        reason="user stopped",
        cancelled_at=_utc(0),
    )
    mgr.record_execution_graph_cancelled(
        root_task_id="task_failed_tomb",
        task_ids=["task_failed_tomb"],
        canonical_user_id="user_1",
        command_id="cmd_2",
        reason="parent stopped",
        cancelled_at=_utc(0),
    )

    # Archive fails during cancel_task -> task_cancel_1 remains CANCELLED + record on disk.
    orig_save = mgr.task_archive_repository.save_completed_task
    mgr.task_archive_repository.save_completed_task = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("transient archive failure")
    )
    with pytest.raises(RuntimeError, match="transient archive failure"):
        mgr.cancel_task("task_cancel_1", "user stopped", _utc(1))
    mgr.task_archive_repository.save_completed_task = orig_save

    # task_failed_tomb failed with deferred archive while a cancellation tombstone also exists.
    assert (
        mgr.fail_task(
            "task_failed_tomb", "worker crashed", _utc(1), defer_archive_until_notified=True
        )
        is True
    )

    # Simulate restart: both tasks and records must survive restore.
    mgr2 = _make_manager(db, owner_id="agent_a")
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert mgr2.get_task_info("task_cancel_1") is not None
    assert "task_cancel_1" in mgr2.execution_state.terminalization_records
    assert mgr2.get_task_info("task_failed_tomb") is not None
    assert "task_failed_tomb" in mgr2.execution_state.terminalization_records

    # Startup sweep finishes and archives both without sending a failure reply.
    agent2 = _fake_agent(mgr2, agent_id="agent_a")
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(5), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent2._send_task_error_response.await_count == 0
    assert mgr2.get_task_info("task_cancel_1") is None
    assert mgr2.get_task_info("task_failed_tomb") is None
    assert mgr2.get_task_from_db("task_cancel_1")["status"] == ProgressState.CANCELLED
    assert mgr2.get_task_from_db("task_failed_tomb")["status"] == ProgressState.FAILED


def test_f1_cancelled_task_with_tombstone_survives_incremental_adoption(tmp_path: Path) -> None:
    """F1 (FA-1): adopt_tasks_from_owner preserves terminal tasks with cancellation tombstones."""
    db = tmp_path / "f1_adopt_tombstone.db"
    mgr_a = _make_manager(db, owner_id="agent_a")
    _add_task(mgr_a, "task_adopt_cancel", response_requested=True)
    mgr_a.record_execution_graph_cancelled(
        root_task_id="task_adopt_cancel",
        task_ids=["task_adopt_cancel"],
        canonical_user_id="user_1",
        command_id="cmd_adopt",
        reason="user stopped",
        cancelled_at=_utc(0),
    )
    orig_save = mgr_a.task_archive_repository.save_completed_task
    mgr_a.task_archive_repository.save_completed_task = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("transient archive failure")
    )
    with pytest.raises(RuntimeError):
        mgr_a.cancel_task("task_adopt_cancel", "user stopped", _utc(1))
    mgr_a.task_archive_repository.save_completed_task = orig_save

    mgr_b = _make_manager(db, owner_id="agent_b")
    adopted = mgr_b.runtime_snapshot_coordinator.adopt_tasks_from_owner(
        "agent_a", ["task_adopt_cancel"]
    )
    assert adopted is not None
    assert mgr_b.get_task_info("task_adopt_cancel") is not None
    assert "task_adopt_cancel" in mgr_b.execution_state.terminalization_records
    mgr_b.finish_pending_terminalizations(now_ts=_utc(5), spaced_pass=False)
    assert mgr_b.get_task_info("task_adopt_cancel") is None
    assert mgr_b.get_task_from_db("task_adopt_cancel")["status"] == ProgressState.CANCELLED


@pytest.mark.asyncio
async def test_f1_failed_task_with_cancelled_custody_row_kept_and_archived_without_reply(
    tmp_path: Path,
) -> None:
    """F1 (FAO-01): FAILED task whose custody row closed as CANCELLED with prior_holder=self archives without reply."""
    settings = _sqlite_settings(tmp_path, "f1_fao01")
    custody_repo = TeamCustodyRepository(settings)
    mgr_a = _manager_with_settings(settings, owner_id="agent_a", team_id=TEAM)
    _add_task(mgr_a, "task_fa01", response_requested=True, custody_token=1)
    assert (
        mgr_a.fail_task(
            "task_fa01", "turn error", _utc(0), defer_archive_until_notified=True
        )
        is True
    )

    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="task_fa01",
        state=STATE_CANCELLED,
        holder_agent_id=None,
        prior_holder_agent_id="agent_a",
        stop_requested=True,
    )

    mgr_restart = _manager_with_settings(settings, owner_id="agent_a", team_id=TEAM)
    assert mgr_restart.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert mgr_restart.get_task_info("task_fa01") is not None
    assert "task_fa01" in mgr_restart.execution_state.terminalization_records

    agent = _fake_agent(mgr_restart, agent_id="agent_a", custody_repo=custody_repo)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent._send_task_error_response.await_count == 0
    assert mgr_restart.get_task_info("task_fa01") is None
    assert mgr_restart.get_task_from_db("task_fa01")["status"] == ProgressState.FAILED


@pytest.mark.parametrize(
    ("custody_state", "holder", "prior"),
    [(STATE_FAILED, None, "worker"), (STATE_CANCELLED, None, "worker"), (STATE_CLAIMED, "worker", None)],
)
def test_f1_operator_command_archives_legacy_terminal_task_with_closed_custody_row(
    tmp_path: Path, custody_state: str, holder: str | None, prior: str | None
) -> None:
    """F1 (DI-1): --fail-runtime-task finishes a legacy unarchived terminal task even when its custody row is closed."""
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    )
    _seed_runtime_task(settings, task_id="task-legacy", legacy_terminal=True)
    custody_repo = TeamCustodyRepository(settings)
    _seed_custody_row(
        custody_repo,
        team_id="team",
        task_id="task-legacy",
        state=custody_state,
        holder_agent_id=holder,
        prior_holder_agent_id=prior,
    )

    result = strands_main._fail_persisted_runtime_task(
        storage_settings=settings,
        db_path=settings.sqlite_path,
        owner_agent_id="worker",
        task_id="task-legacy",
        reason="Operator finish legacy",
    )
    assert result["archived"] is True
    assert result["unarchived_task_ids"] == []
    check_mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    archived = check_mgr.get_task_from_db("task-legacy")
    assert archived is not None
    assert archived["status"] == ProgressState.FAILED


# ---------------------------------------------------------------------------
# F2: All five run_fail_task callers skip reply when outcome.terminalized is False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f2_all_five_run_fail_task_callers_skip_reply_for_already_terminal_task(
    tmp_path: Path,
) -> None:
    """F2 (FA-2): Already-terminal or already-archived tasks never get a second/conflicting FAILED reply."""
    db = tmp_path / "f2_callers.db"
    mgr = _make_manager(db, owner_id="agent_a")

    def _make_caller_agent() -> SimpleNamespace:
        return SimpleNamespace(
            id="agent_a",
            name="agent_a",
            team_id=TEAM,
            named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
            task_manager=mgr,
            _logger=mgr._logger,
            _conversation_store=None,
            _conversation_compactor=None,
            _conversation_artifact_offloader=None,
            _conversation_summary_generator=None,
            _finalize_conversation_turn=AsyncMock(),
            _notify_context_after_turn=AsyncMock(),
            _send_task_error_response=AsyncMock(),
            _recovery_retry_deadline_seconds=lambda: 60.0,
        )

    # 1. turn_failure_runtime.fail_task_after_turn_error (already cancelled & archived)
    _add_task(mgr, "t_turn_err", response_requested=True)
    info1 = mgr.get_task_info("t_turn_err")
    assert info1 is not None
    assert mgr.cancel_task("t_turn_err", "stopped", _utc(0)) is True
    agent1 = _make_caller_agent()
    await turn_failure_runtime.fail_task_after_turn_error(
        agent1, "t_turn_err", info1, RuntimeError("turn exploded")
    )
    assert agent1._send_task_error_response.await_count == 0
    assert agent1._notify_context_after_turn.await_count == 0

    # 2. runtime_recovery.fail_recovered_executing_task (already failed & unarchived)
    _add_task(mgr, "t_stale_rec", response_requested=True)
    info2 = mgr.get_task_info("t_stale_rec")
    assert info2 is not None
    assert mgr.fail_task("t_stale_rec", "first fail", _utc(0), defer_archive_until_notified=True) is True
    agent2 = _make_caller_agent()
    await runtime_recovery.fail_recovered_executing_task(
        agent2, info2, now_ts=_utc(1), reason="stale recovery", snapshot_age_seconds=120.0
    )
    assert agent2._send_task_error_response.await_count == 0

    # 3. runtime_recovery.discard_runtime_state_for_team_change (concurrently cancelled between check and run_fail_task)
    _add_task(mgr, "t_team_chg", response_requested=True)
    info3 = mgr.get_task_info("t_team_chg")
    assert info3 is not None
    agent3 = _make_caller_agent()

    async def _cancel_during_finalize(_info: Any, **_kw: Any) -> None:
        mgr.cancel_task("t_team_chg", "concurrent stop", _utc(2))

    agent3._finalize_conversation_turn = AsyncMock(side_effect=_cancel_during_finalize)
    await runtime_recovery.discard_runtime_state_for_team_change(agent3, previous_team_id="old_team")
    assert agent3._send_task_error_response.await_count == 0

    # 4. subtask_watchdog_runtime._fail_subtask_and_reconcile_parent (parent cancelled concurrently before run_fail_task)
    _add_task(mgr, "t_parent_4", response_requested=True)
    assert mgr.add_subtask(
        "t_parent_4",
        Task(task_id="t_sub_4", task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(),
        MessageMeta(),
    )
    sub_info4 = mgr.get_task_info("t_sub_4")
    assert sub_info4 is not None
    agent4 = _make_caller_agent()
    agent4._notify_context_after_turn = AsyncMock(
        side_effect=lambda **_kw: mgr.cancel_task("t_parent_4", "concurrent stop", _utc(3))
    )
    await subtask_watchdog_runtime._fail_subtask_and_reconcile_parent(
        agent4,
        parent_task_id="t_parent_4",
        subtask_info=sub_info4,
        error_message="subtask died",
        resume_parent=False,
        from_runtime_mailbox=True,
    )
    assert agent4._send_task_error_response.await_count == 0

    # 5. subtask_watchdog_runtime._recover_stalled_subtasks (TaskQuery timeout racing cancel)
    _add_task(mgr, "t_query_5", response_requested=True)
    info5 = mgr.get_task_info("t_query_5")
    assert info5 is not None
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
    pending_q = TaskQuery(
        task_query_id="q-5",
        task_id="t_query_5",
        query_type=MessageMetaType.REQUEST,
        query="Need clarification",
    )
    mgr.add_task_query("t_query_5", pending_q)
    mgr.append_history_entry(
        "t_query_5",
        "Sent TaskQuery q-5",
        entry_type=TaskHistoryType.QUERY_EVENT,
        timestamp=old_ts,
        related_task_id="q-5",
        details={"query_type": MessageMetaType.REQUEST.value},
    )
    agent5 = _make_caller_agent()
    agent5.paused = False
    agent5.subtask_timeout_seconds = 60.0
    agent5._subtask_stall_timeout_seconds = 60.0
    agent5._task_query_timeout_seconds = 10.0
    agent5.subtask_stall_timeout_seconds = 60.0
    agent5._delegation_status_timeout_seconds = 60.0

    def _parse_and_cancel_concurrently(ts: str | None) -> datetime | None:
        if not ts:
            return None
        mgr.cancel_task("t_query_5", "concurrent stop", _utc(5))
        return datetime.fromisoformat(ts)

    agent5._parse_iso_timestamp = _parse_and_cancel_concurrently
    await subtask_watchdog_runtime._recover_stalled_subtasks(agent5)
    assert agent5._send_task_error_response.await_count == 0
    assert agent5._notify_context_after_turn.await_count == 0


# ---------------------------------------------------------------------------
# F3: _sync_existing_step_task_to_plan never reverts a COMPLETED step
# ---------------------------------------------------------------------------


def test_f3_sync_existing_step_task_never_reverts_completed_step_after_save_failure(
    tmp_path: Path,
) -> None:
    """F3 (FA-3): Spaced sweep after retry_task_2 already completed never reverts step to IN_PROGRESS."""
    db = tmp_path / "f3_plan_step.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(mgr, "root_1", response_requested=True)

    plan = mgr.plan_coordinator.activate_plan_execution(
        "root_1",
        steps=[{"title": "Step One", "objective": "Run step 1"}],
        final_review=False,
    )
    assert plan is not None
    plan.plan_steps[0].max_attempts = 3
    assert mgr.plan_coordinator._save_plan(plan)

    step_links = [
        link for link in mgr.plan_state.plan_step_task_links.values() if link.root_task_id == "root_1"
    ]
    assert len(step_links) == 1
    step_id = step_links[0].step_id
    step1_id = step_links[0].step_task_id
    step1_info = mgr.get_task_info(step1_id)
    assert step1_info is not None
    step1_info.task.errors = ["transient timeout"]

    # Fail _save_plan twice specifically when saving retry_task_2 (attempt_count >= 2).
    orig_save_plan = mgr.plan_coordinator._save_plan
    fail_countdown = {"count": 2}

    def _flaky_save_plan(p: Any) -> bool:
        if (
            any(s.step_id == step_id and s.attempt_count >= 2 for s in p.plan_steps)
            and fail_countdown["count"] > 0
        ):
            fail_countdown["count"] -= 1
            return False
        return orig_save_plan(p)

    step_created_at = datetime.fromisoformat(step_links[0].created_at)

    def _step_utc(offset_seconds: int) -> str:
        return (step_created_at + timedelta(seconds=offset_seconds)).isoformat()

    mgr.plan_coordinator._save_plan = _flaky_save_plan  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError):
            mgr.fail_task(step1_id, "transient timeout", _step_utc(10))
        res2 = mgr.finish_task_terminalization(step1_id, timestamp=_step_utc(11), spaced_pass=False)
        assert res2 is not None and res2.archived is False
    finally:
        mgr.plan_coordinator._save_plan = orig_save_plan  # type: ignore[method-assign]

    retry_ids = [
        tid
        for tid, link in mgr.plan_state.plan_step_task_links.items()
        if link.step_id == step_id and tid != step1_id
    ]
    assert len(retry_ids) == 1
    retry2_id = retry_ids[0]

    # Plan DB recovers; retry2 executes and completes before step1's 30s spaced pass.
    mgr.complete_task(retry2_id, _step_utc(20))
    plan_after_retry2 = mgr.plan_coordinator.get_plan(plan.plan_id)
    assert plan_after_retry2 is not None
    assert plan_after_retry2.plan_steps[0].status == ExecutionPlanItemStatus.COMPLETED
    assert retry2_id in plan_after_retry2.plan_steps[0].step_task_ids

    # Now at t+45s, spaced sweep finishes step1_id.
    mgr.finish_pending_terminalizations(now_ts=_step_utc(45), spaced_pass=True)
    plan_after_sweep = mgr.plan_coordinator.get_plan(plan.plan_id)
    assert plan_after_sweep is not None
    step_after = plan_after_sweep.plan_steps[0]
    assert step_after.status == ExecutionPlanItemStatus.COMPLETED
    assert step_after.current_step_task_id is None
    assert retry2_id in step_after.step_task_ids
    assert mgr.get_task_info(step1_id) is None
    assert mgr.get_task_from_db(step1_id) is not None


# ---------------------------------------------------------------------------
# F4: Stale custody.moved and late takeover refusal obey drop_unconfirmed guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f4_stale_custody_moved_and_late_refusal_preserve_held_terminal_task(
    tmp_path: Path,
) -> None:
    """F4 (SEC-1/GEN-1): Stale custody.moved (after restart) and late _drop_adopted_task keep a confirmed FAILED task."""
    settings = _sqlite_settings(tmp_path, "f4_stale_moved")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    info = _add_task(
        mgr, "t-held", custody_token=5, protocol1_custody=True, awaiting_custody=False
    )
    info.custody_sequence = 6
    mgr.runtime_snapshot_coordinator._persist_runtime_state()
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-held",
        state=STATE_CLAIMED,
        holder_agent_id="agent-b",
        prior_holder_agent_id="agent-a",
        custody_token=5,
    )
    assert mgr.fail_task("t-held", "boom", _utc(0), defer_archive_until_notified=True) is True

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)

    async def _on_terminal_lost(tid: str, outcome: str) -> bool:
        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, tid, outcome=outcome
        )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    # Fresh coordinator (empty in-memory high-water sequence, as after restart).
    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_terminal_custody_lost=_on_terminal_lost,
        custody_row_lookup=lambda tid: custody_repo.get(TEAM, tid),
        ack_wait_seconds=60.0,
    )

    # 1. Stale sequence (< 6) and older token (< 5).
    res_old = await coord.handle_custody_moved(
        DecodedCustodyMoved(task_id="t-held", custody_token=4, sequence=4, reason="adopted_elsewhere")
    )
    assert res_old == "stale"
    assert mgr.get_task_info("t-held") is not None
    assert "t-held" in mgr.execution_state.terminalization_records
    assert mgr.get_task_from_db("t-held") is None

    # 2. Stale sequence (== 6) with current token.
    res_eq = await coord.handle_custody_moved(
        DecodedCustodyMoved(task_id="t-held", custody_token=5, sequence=6, reason="adopted_elsewhere")
    )
    assert res_eq == "stale"
    assert mgr.get_task_info("t-held") is not None

    # 3. Stale token (< 5) even with higher sequence.
    res_old_tok = await coord.handle_custody_moved(
        DecodedCustodyMoved(task_id="t-held", custody_token=4, sequence=7, reason="adopted_elsewhere")
    )
    assert res_old_tok == "stale"
    assert mgr.get_task_info("t-held") is not None

    # 4. Late takeover refusal on already-confirmed task (awaiting_custody=False).
    dropped = await coord._drop_adopted_task("t-held", reason="claimed_elsewhere")
    assert dropped is False
    assert mgr.get_task_info("t-held") is not None
    assert "t-held" in mgr.execution_state.terminalization_records
    assert mgr.get_task_from_db("t-held") is None


# ---------------------------------------------------------------------------
# F5: awaiting_custody uses its own counter/anchor and late confirmation closes
# ---------------------------------------------------------------------------


class _AwaitingHost(TaskManagerTerminalizationMixin):
    def __init__(self) -> None:
        self._logger = logging.getLogger("f5_test")
        self.runtime_snapshot_coordinator = SimpleNamespace(_persist_runtime_state=lambda *_a, **_k: None)


def test_f5_awaiting_custody_bound_ignores_prior_owner_attempts_and_runs_before_failed_effects() -> None:
    """F5 (FAO-02): Adopted task is never force-archived on first spaced pass due to prior owner's attempts."""
    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    failed_at = (now - timedelta(minutes=10)).isoformat()
    awaiting_since = (now - timedelta(seconds=5)).isoformat()
    record = TaskTerminalizationRecord(
        task_id="t1",
        terminal_state=ProgressState.FAILED,
        reason="boom",
        timestamp=failed_at,
        first_failed_at=failed_at,
        failed_attempts=4,
        last_spaced_attempt_at=(now - timedelta(minutes=7)).isoformat(),
    )
    info = SimpleNamespace(
        awaiting_custody=True,
        awaiting_custody_since=awaiting_since,
        takeover_from_agent_id="agent-a",
    )
    host = _AwaitingHost()

    # Direct check: awaiting_custody_since is 5s ago, attempts=0 -> must NOT force-archive.
    forced = host._can_archive_while_awaiting_custody(
        info, record, now_ts=now.isoformat(), spaced_pass=True
    )
    assert forced is False
    assert record.awaiting_custody_attempts == 1
    assert record.requester_notified is False
    assert info.awaiting_custody is True

    # Even with failed_effects present (which would hit prior owner's force bound), awaiting_custody still holds!
    record.last_awaiting_custody_attempt_at = (now - timedelta(seconds=35)).isoformat()
    can_archive = host._can_proceed_to_archive(
        info,
        record,
        failed_effects=[TerminalEffect.HISTORY],
        aar_failed=False,
        first_error=RuntimeError("transient"),
        now_ts=now.isoformat(),
        spaced_pass=True,
        raise_on_failure=False,
        defer_archive_until_notified=True,
    )
    assert can_archive is False
    assert record.awaiting_custody_attempts == 2
    assert info.awaiting_custody is True


@pytest.mark.asyncio
async def test_f5_late_custody_confirmed_after_awaiting_timeout_emits_closing_result(
    tmp_path: Path,
) -> None:
    """F5 (FAO-02): After awaiting_custody times out and archives, a late custody.confirmed emits a closing result."""
    settings = _sqlite_settings(tmp_path, "f5_late_confirm")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-late",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert mgr.fail_task("t-late", "adopted boom", _utc(5), defer_archive_until_notified=True) is True

    late_results: list[tuple[str, str, int]] = []

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        ack_wait_seconds=60.0,
    )
    agent = _fake_agent(mgr, agent_id="agent-b")
    agent._protocol1_work_bridge = SimpleNamespace(custody_coordinator=coord)

    # 4 spaced passes (< 300s) keep it deferred; 5th pass (>= 300s) force-archives and records drop watermark.
    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(idx * int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            notify_failed_requesters=True,
        )
    assert mgr.get_task_info("t-late") is not None

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(int(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10)),
        spaced_pass=True,
        notify_failed_requesters=True,
    )
    assert mgr.get_task_info("t-late") is None
    assert mgr.get_task_from_db("t-late")["status"] == ProgressState.FAILED

    # Now a late custody.confirmed arrives with fresh token 9: must NOT buffer forever!
    decoded = DecodedCustodyConfirmed(
        task_id="t-late",
        custody_token=9,
        sequence=12,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert outcome == "stale"
    assert coord.buffered_event_count == 0
    assert late_results == [("t-late", "adopted boom", 9)]


@pytest.mark.asyncio
async def test_f5_late_custody_confirmed_after_confirmation_timeout_emits_closing_result(
    tmp_path: Path,
) -> None:
    """F5 (FAO-02): Confirmation timeout on an awaiting_custody terminal task also handles a late custody.confirmed."""
    settings = _sqlite_settings(tmp_path, "f5_conf_timeout")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-to",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert mgr.fail_task("t-to", "timed out boom", _utc(1), defer_archive_until_notified=True) is True

    late_results: list[tuple[str, str, int]] = []

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        custody_row_lookup=lambda _tid: None,
        ack_wait_seconds=60.0,
    )
    assert await coord._on_confirmation_timeout("t-to") is True
    assert mgr.get_task_info("t-to") is None
    assert mgr.get_task_from_db("t-to")["status"] == ProgressState.FAILED

    decoded = DecodedCustodyConfirmed(
        task_id="t-to",
        custody_token=11,
        sequence=14,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert outcome == "stale"
    assert coord.buffered_event_count == 0
    assert late_results == [("t-to", "timed out boom", 11)]


# ---------------------------------------------------------------------------
# F6: contract_drain holds_work counts pending records without looping drain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f6_contract_drain_holds_work_for_pending_record_without_rearm_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 (GEN-2): Pending terminalization records count as held work in contract_drain without hot-looping."""
    db = tmp_path / "f6_drain.db"
    mgr = _make_manager(db, owner_id="worker-1")
    _add_task(mgr, "t-pending", response_requested=True)
    assert mgr.fail_task("t-pending", "boom", _utc(0), defer_archive_until_notified=True) is True

    assert contract_drain._unfinished_task_ids(mgr) == ["t-pending"]

    done_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(0))
    await done_task
    wind_down = SimpleNamespace(
        task=done_task,
        last_remaining_ids=frozenset({"t-pending"}),
        last_remaining_deferred_ids=frozenset(),
        finished_at_monotonic=0.0,
        retry_attempt=0,
        exit_on_complete=False,
    )
    drain_state = SimpleNamespace(
        holds_back_unstarted=True,
        reason="contract_drain",
        cause="contract_changed",
    )
    agent = SimpleNamespace(
        _worker_ready=True,
        task_manager=mgr,
        deferred_inbox=None,
        _lease_loss_wind_down=wind_down,
        _contract_drain=drain_state,
        _should_exit=asyncio.Event(),
    )

    rearmed = {"count": 0}
    monkeypatch.setattr(
        lease_loss_wind_down,
        "start_lease_loss_wind_down",
        lambda *a, **k: rearmed.__setitem__("count", rearmed["count"] + 1),
    )
    assert await contract_drain.holds_work(agent) is True
    assert rearmed["count"] == 0


# ---------------------------------------------------------------------------
# F7: Reference-counted failure_reply_in_flight blocks concurrent sweep
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f7_failure_reply_in_flight_refcounted_blocks_concurrent_sweep(
    tmp_path: Path,
) -> None:
    """F7 (FA-4): An overlapping caller exiting failure_reply_in_flight does not clear Caller 1's guard."""
    db = tmp_path / "f7_refcount.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(mgr, "t_race", response_requested=True)
    assert mgr.fail_task("t_race", "boom", _utc(0), defer_archive_until_notified=True) is True
    info = mgr.get_task_info("t_race")
    assert info is not None

    send_started = asyncio.Event()
    allow_finish = asyncio.Event()
    sent_calls: list[str] = []

    async def _send_error(task: Any, _hdr: Any, _meta: Any, msg: str, **_kw: Any) -> None:
        sent_calls.append(f"{task.task_id}:{msg}")
        if len(sent_calls) == 1:
            send_started.set()
            await allow_finish.wait()

    agent = _fake_agent(mgr, agent_id="agent_a")
    agent._send_task_error_response = _send_error

    async def _caller_1() -> None:
        with task_terminalization_runtime.failure_reply_in_flight(agent, "t_race"):
            await _send_error(info.task, info.header, info.meta, "caller1")

    async def _caller_2_and_sweep() -> None:
        await send_started.wait()
        with task_terminalization_runtime.failure_reply_in_flight(agent, "t_race"):
            pass
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent, _utc(1), spaced_pass=False, notify_failed_requesters=True, wake=False
        )
        allow_finish.set()

    await asyncio.gather(_caller_1(), _caller_2_and_sweep())
    assert sent_calls == ["t_race:caller1"]


# ---------------------------------------------------------------------------
# F8: run_fail_task_sync and --fail-runtime-task report real archive state
# ---------------------------------------------------------------------------


def test_f8_run_fail_task_sync_and_operator_cli_report_real_archive_state_for_awaiting_custody(
    tmp_path: Path,
) -> None:
    """F8 (FA-5): awaiting_custody task is reported as archived=False and marked requester_notified=True."""
    db = tmp_path / "f8_awaiting.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(
        mgr,
        "task_sync_await",
        response_requested=True,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    _add_task(
        mgr,
        "task_cli_await",
        response_requested=True,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )

    # Direct run_fail_task_sync check.
    sync_outcome = run_fail_task_sync(
        mgr,
        "task_sync_await",
        "sync fail",
        _utc(1),
        post_write_event="test_sync_await",
    )
    assert sync_outcome.terminalized is True
    assert sync_outcome.archived is False
    assert mgr.get_task_info("task_sync_await") is not None

    # Operator CLI check.
    result = strands_main._fail_persisted_runtime_task(
        db_path=str(db),
        storage_settings=None,
        owner_agent_id="agent_a",
        task_id="task_cli_await",
        reason="operator aborted",
    )
    assert result["archived"] is False
    assert result["unarchived_task_ids"] == ["task_cli_await"]

    mgr_check = _make_manager(db, owner_id="agent_a")
    mgr_check.runtime_snapshot_coordinator.restore_runtime_state()
    rec = mgr_check.execution_state.terminalization_records.get("task_cli_await")
    assert rec is not None
    assert rec.requester_notified is True
    assert mgr_check.get_task_from_db("task_cli_await") is None


# ---------------------------------------------------------------------------
# F9: Terminal activity id is lineage-scoped across agents
# ---------------------------------------------------------------------------


def test_f9_terminal_activity_ids_are_lineage_scoped_across_agents(tmp_path: Path) -> None:
    """F9 (DI-2): Lead and worker cancelling the same task_id both persist their own terminal activity event."""
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "f9_activity.db")}}
    )
    collector = create_activity_collector_repository(settings)

    def _wire_collector(mgr: TaskManager, agent_id: str) -> None:
        def _emit(**kwargs: Any) -> None:
            event_id = kwargs.get("activity_event_id")
            if not event_id:
                return
            collector.upsert_events(
                [
                    TaskActivityEvent(
                        activity_event_id=event_id,
                        team_id=TEAM,
                        agent_id=agent_id,
                        agent_name=agent_id,
                        task_id=kwargs["task_id"],
                        activity_type=kwargs["activity_type"],
                        stage=kwargs["stage"],
                        summary=kwargs["summary"],
                        detail=kwargs.get("detail"),
                        details=kwargs.get("details") or {},
                        created_at=kwargs["created_at"],
                    )
                ]
            )

        mgr._emit_activity = _emit  # type: ignore[method-assign]

    lead_mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    lead_mgr.set_owner_identity("lead-1", "Lead", TEAM, TEAM_ARCHITECT_AGENT_TYPE)
    _wire_collector(lead_mgr, "lead-1")
    _add_task(lead_mgr, "shared-task")

    worker_mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    worker_mgr.set_owner_identity("worker-1", "Worker", TEAM, "Researcher")
    _wire_collector(worker_mgr, "worker-1")
    _add_task(worker_mgr, "shared-task")

    assert lead_mgr.cancel_task("shared-task", "stopped", _utc(0), review_objective=False) is True
    assert worker_mgr.cancel_task("shared-task", "stopped", _utc(1), review_objective=False) is True

    # Repeat emit on worker lineage must still deduplicate via ON CONFLICT DO NOTHING.
    dup_rec = TaskTerminalizationRecord(
        task_id="shared-task",
        terminal_state=ProgressState.CANCELLED,
        reason="stopped",
        timestamp=_utc(1),
        archive_id="worker-1::shared-task",
    )
    worker_mgr._run_activity_effect(dup_rec)

    events = [
        e
        for e in collector.list_recent_events(team_id=TEAM, limit=20)
        if e.task_id == "shared-task"
    ]
    assert len(events) == 2
    assert {e.agent_id for e in events} == {"lead-1", "worker-1"}
    assert {e.activity_event_id for e in events} == {
        "activity_terminal_lead-1::shared-task_cancelled",
        "activity_terminal_worker-1::shared-task_cancelled",
    }


# ---------------------------------------------------------------------------
# F10: Archiving a root preserves/finishes pending delegated subtask records
# ---------------------------------------------------------------------------


def test_f10_archiving_root_preserves_and_finishes_pending_subtask_terminalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F10 (DI-3): Root archival detaches a child whose archive still fails so the next sweep archives it."""
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "f10_subtask.db")}}
    )
    mgr = TaskManager(db_path=settings.sqlite_path, storage_settings=settings)
    mgr.set_owner_identity("lead", "Lead", TEAM, TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr.add_task(
        Task(task_id="root", task_type=MessageMetaType.REQUEST, problem_statement="r"),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )
    assert mgr.add_subtask(
        "root",
        Task(task_id="child", task_type=MessageMetaType.REQUEST, problem_statement="c"),
        MessageHeader(),
        MessageMeta(),
    )

    repo = mgr.task_archive_repository
    orig = type(repo).save_completed_task

    def _flaky(self_repo: Any, **kw: Any) -> Any:
        if kw["task_id"] == "child":
            raise RuntimeError("archive outage for child")
        return orig(self_repo, **kw)

    monkeypatch.setattr(type(repo), "save_completed_task", _flaky)
    with pytest.raises(RuntimeError, match="archive outage for child"):
        mgr.cancel_task("child", "stop", _utc(0), review_objective=False)
    assert "child" in mgr.execution_state.terminalization_records

    # Root cancels while child's archive is still failing.
    assert mgr.cancel_task("root", "stop", _utc(1), review_objective=False) is True
    assert repo.get_archived_task_by_archive_id("lead::root") is not None
    # Child and its pending record must still be alive (detached from root) for the sweep!
    assert mgr.get_task_info("child") is not None
    assert "child" in mgr.execution_state.terminalization_records

    # Archive recovers; sweep archives child cleanly.
    monkeypatch.setattr(type(repo), "save_completed_task", orig)
    results = mgr.finish_pending_terminalizations(now_ts=_utc(60), spaced_pass=True)
    assert any(r.task_id == "child" and r.archived for r in results)
    assert mgr.get_task_info("child") is None
    assert repo.get_archived_task_by_archive_id("lead::child") is not None


# ---------------------------------------------------------------------------
# F11: OBJECTIVE_REVIEW completion mark is persisted before archive write
# ---------------------------------------------------------------------------


def test_f11_objective_review_completion_mark_persisted_before_archive_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F11 (EA-1): Crashing at archive write keeps OBJECTIVE_REVIEW durably recorded even if event_log rolls past 200."""
    db = str(tmp_path / "f11_obj_review.db")
    mgr = TaskManager(db_path=db)
    mgr.set_owner_identity("agent-1", "Manager", TEAM, TEAM_ARCHITECT_AGENT_TYPE)
    objective_id = _setup_task_with_objective(mgr, "t_obj_1")

    class _StopAtArchive(BaseException):
        pass

    monkeypatch.setattr(
        mgr.task_archive_repository,
        "save_completed_task",
        lambda *a, **k: (_ for _ in ()).throw(_StopAtArchive()),
    )
    with pytest.raises(_StopAtArchive):
        mgr.fail_task("t_obj_1", "boom", _utc(0))

    # Restart on the same DB: OBJECTIVE_REVIEW must already be in the durable record.
    mgr2 = TaskManager(db_path=db)
    mgr2.set_owner_identity("agent-1", "Manager", TEAM, TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    rec = mgr2.execution_state.terminalization_records["t_obj_1"]
    assert TerminalEffect.OBJECTIVE_REVIEW in rec.completed_effects

    # Push 210 filler events onto the Objective so the earlier REVIEW_COMPLETED rolls off event_log.
    def _roll_event_log(obj: Any) -> bool:
        for idx in range(210):
            obj.event_log.append(
                ObjectiveEventRecord(
                    event_id=f"filler_{idx}",
                    event_type=ObjectiveEventType.PROGRESS_UPDATED,
                    summary=f"filler {idx}",
                    created_at=_utc(idx + 1),
                )
            )
        obj.event_log = obj.event_log[-200:]
        return True

    stored_before = mgr2.objective_coordinator.get_objective(objective_id)
    assert stored_before is not None
    updated_obj = mgr2.objective_repository.change_objective(
        objective_id,
        owner_agent_id=stored_before.owner_agent_id or "agent-1",
        change=_roll_event_log,
    )
    assert updated_obj is not None

    review_calls = {"count": 0}
    orig_review = mgr2.objective_coordinator.review_objective_after_task_terminal

    def _count_review(*a: Any, **k: Any) -> Any:
        review_calls["count"] += 1
        return orig_review(*a, **k)

    monkeypatch.setattr(mgr2.objective_coordinator, "review_objective_after_task_terminal", _count_review)
    mgr2.finish_pending_terminalizations(now_ts=_utc(300), spaced_pass=False)
    assert review_calls["count"] == 0
    assert mgr2.get_task_info("t_obj_1") is None
    assert mgr2.get_task_from_db("t_obj_1") is not None


# ---------------------------------------------------------------------------
# F14: Retried failure reply preserves ProviderLimitExhausted failure metadata
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f14_retried_failure_reply_preserves_provider_limit_failure(
    tmp_path: Path,
) -> None:
    """F14 (GEN-3): Task.failure is saved before run_fail_task so retried replies and archive keep provider_limited."""
    db = tmp_path / "f14_provider_limit.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(mgr, "t_prov", response_requested=True, custody_token=3)
    info = mgr.get_task_info("t_prov")
    assert info is not None

    failure_payload = TaskFailureV1(
        category=TaskFailureCategory.PROVIDER_LIMITED,
        provider="anthropic",
        model_id="claude-sonnet",
        attempts=3,
    )
    err = ProviderLimitExhausted("rate limited after retries", failure=failure_payload)

    sent_tasks: list[Task] = []
    attempt = {"n": 0}

    async def _flaky_send(task: Task, _hdr: Any, _meta: Any, _msg: str, **_kw: Any) -> None:
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise RuntimeError("transient NATS error")
        sent_tasks.append(task)

    agent = SimpleNamespace(
        id="agent_a",
        name="agent_a",
        team_id=TEAM,
        named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
        task_manager=mgr,
        _logger=mgr._logger,
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _conversation_summary_generator=None,
        _notify_context_after_turn=AsyncMock(),
        _send_task_error_response=_flaky_send,
    )

    with pytest.raises(RuntimeError, match="transient NATS error"):
        await turn_failure_runtime.fail_task_after_turn_error(agent, "t_prov", info, err)

    # Simulate restart and sweep retry: retried reply MUST still carry provider_limited failure!
    mgr2 = _make_manager(db, owner_id="agent_a")
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    agent2 = _fake_agent(mgr2, agent_id="agent_a")
    agent2._send_task_error_response = _flaky_send

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert len(sent_tasks) == 1
    assert sent_tasks[0].failure is not None
    assert sent_tasks[0].failure.category == TaskFailureCategory.PROVIDER_LIMITED
    assert sent_tasks[0].failure.provider == "anthropic"
    assert sent_tasks[0].failure.model_id == "claude-sonnet"
    assert sent_tasks[0].failure.attempts == 3

    archived = mgr2.get_task_from_db("t_prov")
    assert archived is not None
    assert archived["main_task"].failure is not None
    assert archived["main_task"].failure.category == TaskFailureCategory.PROVIDER_LIMITED


# ---------------------------------------------------------------------------
# C16: Held-by-self STATE_CLAIMED + stop_requested still gets one closing reply
# despite cancellation tombstone; lookup errors never mark requester_notified.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c16_tombstone_with_held_by_self_stop_requested_custody_still_sends_one_reply(
    tmp_path: Path,
) -> None:
    """C16/C13: A cancellation tombstone must not skip the closing reply while this agent holds STATE_CLAIMED."""
    settings = _sqlite_settings(tmp_path, "c16_held_stop_req")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent_a", team_id=TEAM)
    _add_task(
        mgr,
        "task_c16_held",
        response_requested=True,
        custody_token=4,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    mgr.record_execution_graph_cancelled(
        root_task_id="task_c16_held",
        task_ids=["task_c16_held"],
        canonical_user_id="user_1",
        command_id="cmd_c16",
        reason="user stopped",
        cancelled_at=_utc(0),
    )
    assert (
        mgr.fail_task(
            "task_c16_held", "stopped mid-flight", _utc(1), defer_archive_until_notified=True
        )
        is True
    )
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="task_c16_held",
        state=STATE_CLAIMED,
        holder_agent_id="agent_a",
        custody_token=4,
        stop_requested=True,
    )

    agent = _fake_agent(
        mgr,
        agent_id="agent_a",
        custody_repo=custody_repo,
        bridge=SimpleNamespace(custody_coordinator=None),
    )
    await runtime_recovery.prepare_protocol1_takeover_tasks(
        agent, {"task_c16_held": "agent_a"}
    )
    # Takeover preparation must confirm the held-by-self stop_requested row instead of suppressing the reply.
    info_after_prep = mgr.get_task_info("task_c16_held")
    assert info_after_prep is not None
    assert info_after_prep.awaiting_custody is False
    assert info_after_prep.custody_token == 4
    rec_after_prep = mgr.execution_state.terminalization_records.get("task_c16_held")
    assert rec_after_prep is not None and rec_after_prep.requester_notified is False

    # Sweep must send exactly one closing reply with custody_token=4 and archive the task.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(5), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent._send_task_error_response.await_count == 1
    assert agent._send_task_error_response.await_args.kwargs.get("custody_token") == 4
    assert mgr.get_task_info("task_c16_held") is None
    assert mgr.get_task_from_db("task_c16_held")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c16_cancellation_lookup_error_leaves_requester_notified_false_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: Transient cancellation lookup errors never fail closed to suppress an owed failure reply."""
    db = tmp_path / "c16_lookup_err.db"
    mgr = _make_manager(db, owner_id="agent_a")
    _add_task(mgr, "task_c16_store_err", response_requested=True)
    _add_task(mgr, "task_c16_fn_err", response_requested=True)
    assert (
        mgr.fail_task(
            "task_c16_store_err", "boom 1", _utc(0), defer_archive_until_notified=True
        )
        is True
    )
    assert (
        mgr.fail_task(
            "task_c16_fn_err", "boom 2", _utc(0), defer_archive_until_notified=True
        )
        is True
    )

    # 1. Underlying store raises: admission check still fails closed, but reply sweep leaves task pending.
    orig_get_cancel = mgr.runtime_state_store.get_task_cancellation

    def _db_locked(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("database is locked")

    monkeypatch.setattr(mgr.runtime_state_store, "get_task_cancellation", _db_locked)
    assert mgr.is_execution_cancelled("task_c16_store_err") is True

    agent = _fake_agent(mgr, agent_id="agent_a")
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(5), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent._send_task_error_response.await_count == 0
    rec1 = mgr.execution_state.terminalization_records.get("task_c16_store_err")
    assert rec1 is not None and rec1.requester_notified is False
    assert mgr.get_task_info("task_c16_store_err") is not None

    # Restore store: next pass succeeds and sends the owed reply for task_c16_store_err.
    monkeypatch.setattr(mgr.runtime_state_store, "get_task_cancellation", orig_get_cancel)

    # 2. Direct monkeypatch where is_execution_cancelled itself raises.
    orig_is_cancelled = mgr.is_execution_cancelled
    seen_fail_closed: list[bool] = []

    def _raise_for_second(tid: str, *, fail_closed: bool = True) -> bool:
        seen_fail_closed.append(fail_closed)
        if tid == "task_c16_fn_err":
            raise RuntimeError("connection dropped")
        return orig_is_cancelled(tid, fail_closed=fail_closed)

    monkeypatch.setattr(mgr, "is_execution_cancelled", _raise_for_second)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert seen_fail_closed and all(flag is False for flag in seen_fail_closed)
    assert agent._send_task_error_response.await_count == 1
    assert agent._send_task_error_response.await_args.args[0].task_id == "task_c16_store_err"
    assert mgr.get_task_info("task_c16_store_err") is None

    # task_c16_fn_err stayed pending with requester_notified=False.
    rec2 = mgr.execution_state.terminalization_records.get("task_c16_fn_err")
    assert rec2 is not None and rec2.requester_notified is False
    assert mgr.get_task_info("task_c16_fn_err") is not None

    # Once lookup recovers, task_c16_fn_err sends its one reply and archives.
    monkeypatch.setattr(mgr, "is_execution_cancelled", orig_is_cancelled)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(15), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent._send_task_error_response.await_count == 2
    assert mgr.get_task_info("task_c16_fn_err") is None
    assert mgr.get_task_from_db("task_c16_fn_err")["status"] == ProgressState.FAILED


# ---------------------------------------------------------------------------
# C17: Awaiting-custody timeout on pass N followed by archive on pass N+1
# (or confirmation in between, or direct finish_task_terminalization call)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c17_awaiting_timeout_then_later_archive_still_emits_late_custody_closing_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: Awaiting timeout on pass N with failed HISTORY, archived on pass N+1, still handles late custody.confirmed."""
    settings = _sqlite_settings(tmp_path, "c17_split_pass")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-c17-split",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )

    history_should_fail = {"flag": True}
    orig_append_history = mgr.append_history_entry

    def _flaky_history(tid: str, summary: str, *args: Any, **kwargs: Any) -> Any:
        if (
            history_should_fail["flag"]
            and tid == "t-c17-split"
            and summary.startswith("Task failed:")
        ):
            raise RuntimeError("transient history outage")
        return orig_append_history(tid, summary, *args, **kwargs)

    monkeypatch.setattr(mgr, "append_history_entry", _flaky_history)
    with pytest.raises(RuntimeError, match="transient history outage"):
        mgr.fail_task(
            "t-c17-split", "adopted split boom", _utc(5), defer_archive_until_notified=True
        )
    assert "t-c17-split" in mgr.execution_state.terminalization_records
    assert TerminalEffect.HISTORY not in mgr.execution_state.terminalization_records["t-c17-split"].completed_effects

    late_results: list[tuple[str, str, int]] = []

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        ack_wait_seconds=60.0,
    )
    agent = _fake_agent(mgr, agent_id="agent-b")
    agent._protocol1_work_bridge = SimpleNamespace(custody_coordinator=coord)

    # 4 spaced passes (< 300s) advance awaiting_custody_attempts to 4.
    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(idx * int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            notify_failed_requesters=True,
        )

    # Pass N (>= 300s): awaiting timeout bound is reached, but HISTORY still fails so task stays unarchived.
    pass_n_offset = int(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(pass_n_offset),
        spaced_pass=True,
        notify_failed_requesters=True,
    )
    assert mgr.get_task_info("t-c17-split") is not None
    assert mgr.get_task_info("t-c17-split").awaiting_custody is True
    assert mgr.execution_state.terminalization_records["t-c17-split"].requester_notified is False

    # Pass N+1: HISTORY recovers and archives the task.
    history_should_fail["flag"] = False
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(pass_n_offset + int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
        spaced_pass=True,
        notify_failed_requesters=True,
    )
    assert mgr.get_task_info("t-c17-split") is None
    assert mgr.get_task_from_db("t-c17-split")["status"] == ProgressState.FAILED

    # Late custody.confirmed after pass N+1 must emit one closing result and not buffer.
    decoded = DecodedCustodyConfirmed(
        task_id="t-c17-split",
        custody_token=9,
        sequence=12,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert outcome == "stale"
    assert coord.buffered_event_count == 0
    assert late_results == [("t-c17-split", "adopted split boom", 9)]


@pytest.mark.asyncio
async def test_c17_late_custody_confirmed_between_awaiting_timeout_and_archive_emits_closing_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: A custody.confirmed arriving after pass N timeout while task is still unarchived sends one closing reply."""
    settings = _sqlite_settings(tmp_path, "c17_between_passes")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    info_mid = _add_task(
        mgr,
        "t-c17-mid",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    info_mid.protocol1_origin = "system_work"
    mgr.runtime_snapshot_coordinator._persist_runtime_state()

    history_should_fail = {"flag": True}
    orig_append_history = mgr.append_history_entry

    def _flaky_history(tid: str, summary: str, *args: Any, **kwargs: Any) -> Any:
        if (
            history_should_fail["flag"]
            and tid == "t-c17-mid"
            and summary.startswith("Task failed:")
        ):
            raise RuntimeError("transient history outage")
        return orig_append_history(tid, summary, *args, **kwargs)

    monkeypatch.setattr(mgr, "append_history_entry", _flaky_history)
    with pytest.raises(RuntimeError, match="transient history outage"):
        mgr.fail_task(
            "t-c17-mid", "adopted mid boom", _utc(5), defer_archive_until_notified=True
        )
    assert "t-c17-mid" in mgr.execution_state.terminalization_records
    assert TerminalEffect.HISTORY not in mgr.execution_state.terminalization_records["t-c17-mid"].completed_effects

    agent = _fake_agent(mgr, agent_id="agent-b")

    async def _on_confirmed(tid: str) -> None:
        await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(agent, tid)

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_on_confirmed,
        ack_wait_seconds=60.0,
    )
    agent._protocol1_work_bridge = SimpleNamespace(custody_coordinator=coord)

    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(idx * int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            notify_failed_requesters=True,
        )
    pass_n_offset = int(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(pass_n_offset),
        spaced_pass=True,
        notify_failed_requesters=True,
    )
    assert mgr.get_task_info("t-c17-mid") is not None

    # Late custody.confirmed arrives BEFORE pass N+1 while HISTORY is still failing.
    decoded = DecodedCustodyConfirmed(
        task_id="t-c17-mid",
        custody_token=10,
        sequence=13,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert outcome == "confirmed"
    assert agent._send_task_error_response.await_count == 1
    assert agent._send_task_error_response.await_args.kwargs.get("custody_token") == 10

    # Pass N+1 recovers HISTORY and archives without sending a second reply.
    history_should_fail["flag"] = False
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(pass_n_offset + int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
        spaced_pass=True,
        notify_failed_requesters=True,
    )
    assert agent._send_task_error_response.await_count == 1
    assert mgr.get_task_info("t-c17-mid") is None
    assert mgr.get_task_from_db("t-c17-mid")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c17_direct_finish_task_terminalization_awaiting_timeout_still_emits_late_custody_closing_result(
    tmp_path: Path,
) -> None:
    """C17: Direct finish_task_terminalization awaiting timeout also enables late custody.confirmed closing result."""
    settings = _sqlite_settings(tmp_path, "c17_direct_finish")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-c17-direct",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert (
        mgr.fail_task(
            "t-c17-direct", "direct timeout boom", _utc(1), defer_archive_until_notified=True
        )
        is True
    )

    late_results: list[tuple[str, str, int]] = []

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        ack_wait_seconds=60.0,
    )

    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        res = mgr.finish_task_terminalization(
            "t-c17-direct",
            timestamp=_utc(idx * int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            defer_archive_until_notified=True,
        )
        assert res is not None and res.archived is False

    res_final = mgr.finish_task_terminalization(
        "t-c17-direct",
        timestamp=_utc(int(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10)),
        spaced_pass=True,
        defer_archive_until_notified=True,
    )
    assert res_final is not None
    assert res_final.archived is True
    assert res_final.awaiting_custody_timed_out is True
    assert res_final.awaiting_custody_archive_meta is not None

    decoded = DecodedCustodyConfirmed(
        task_id="t-c17-direct",
        custody_token=12,
        sequence=15,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    outcome = await coord.handle_custody_confirmed(
        decoded,
        verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
        host_connection_class="connected",
    )
    assert outcome == "stale"
    assert coord.buffered_event_count == 0
    assert late_results == [("t-c17-direct", "direct timeout boom", 12)]


@pytest.mark.asyncio
async def test_c19_pr277_confirm_callbacks_and_release_reason_coexist_with_c17_terminal_custody(
    tmp_path: Path,
) -> None:
    """C19: Merged PR #277 confirm-time callbacks and release_reason coexist with C17 late-confirm closing."""
    from custom_agents.task_manager_ports import (
        CUSTODY_MOVED_REASSIGNED,
        add_task_custody_confirmed_callback,
    )

    settings = _sqlite_settings(tmp_path, "c19_pr277_c17")
    mgr = _manager_with_settings(settings, owner_id="agent-b")

    confirmed_callbacks: list[str] = []
    released_callbacks: list[tuple[str, str | None]] = []
    add_task_custody_confirmed_callback(mgr, confirmed_callbacks.append)
    mgr.add_task_release_callback(lambda tid, reason: released_callbacks.append((tid, reason)))

    # 1. Live awaiting task: custody.confirmed clears awaiting_custody and fires #277 confirm callback,
    #    then custody.moved(reassigned) passes release_reason="reassigned" to release callbacks.
    info_live = _add_task(
        mgr,
        "t-live-277",
        response_requested=True,
        custody_token=1,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    info_live.protocol1_origin = "system_work"
    mgr.runtime_snapshot_coordinator._persist_runtime_state()

    # 2. Terminal awaiting task that times out and archives before late custody.confirmed arrives.
    _add_task(
        mgr,
        "t-term-c17",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert (
        mgr.fail_task(
            "t-term-c17", "c17 timeout", _utc(1), defer_archive_until_notified=True
        )
        is True
    )

    late_results: list[tuple[str, str, int]] = []

    async def _on_late_terminal(
        task: Any, _hdr: Any, _meta: Any, reason: str, _state: Any, token: int
    ) -> None:
        late_results.append((task.task_id, reason, token))

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_noop,
        on_confirmed=_noop,
        on_late_terminal_custody_confirmed=_on_late_terminal,
        ack_wait_seconds=60.0,
    )

    # Confirm the live task: fires #277 confirm callback once.
    live_confirmed = DecodedCustodyConfirmed(
        task_id="t-live-277",
        custody_token=5,
        sequence=5,
        reason="claimed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    assert (
        await coord.handle_custody_confirmed(
            live_confirmed,
            verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
            host_connection_class="connected",
        )
        == "confirmed"
    )
    assert confirmed_callbacks == ["t-live-277"]

    # Move the live confirmed task as reassigned: forwards release_reason="reassigned".
    live_moved = DecodedCustodyMoved(
        task_id="t-live-277",
        custody_token=5,
        sequence=6,
        reason=CUSTODY_MOVED_REASSIGNED,
    )
    assert await coord.handle_custody_moved(live_moved) == "dropped"
    assert released_callbacks == [("t-live-277", CUSTODY_MOVED_REASSIGNED)]

    # Force-archive the awaiting-custody terminal task via direct finish_task_terminalization.
    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        res = mgr.finish_task_terminalization(
            "t-term-c17",
            timestamp=_utc(idx * int(MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            defer_archive_until_notified=True,
        )
        assert res is not None and res.archived is False
    res_final = mgr.finish_task_terminalization(
        "t-term-c17",
        timestamp=_utc(int(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10)),
        spaced_pass=True,
        defer_archive_until_notified=True,
    )
    assert res_final is not None and res_final.archived is True

    # Late custody.confirmed for the archived terminal task emits exactly one closing result
    # without firing #277's confirm callback or leaving anything buffered.
    late_confirmed = DecodedCustodyConfirmed(
        task_id="t-term-c17",
        custody_token=9,
        sequence=10,
        reason="takeover_confirmed",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        authority_token=None,
        authority_token_record=None,
        authority_person_ref=None,
        authority_root_task_id=None,
        access_list=None,
    )
    assert (
        await coord.handle_custody_confirmed(
            late_confirmed,
            verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
            host_connection_class="connected",
        )
        == "stale"
    )
    assert late_results == [("t-term-c17", "c17 timeout", 9)]
    assert confirmed_callbacks == ["t-live-277"]
    assert coord.buffered_event_count == 0
    # A duplicate late confirmation emits nothing more.
    assert (
        await coord.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id="t-term-c17",
                custody_token=10,
                sequence=11,
                reason="takeover_confirmed",
                custody_window={"renewed_by": "host_record", "seconds": 300},
                authority_token=None,
                authority_token_record=None,
                authority_person_ref=None,
                authority_root_task_id=None,
                access_list=None,
            ),
            verified=SimpleNamespace(authority=None),  # type: ignore[arg-type]
            host_connection_class="connected",
        )
        == "stale"
    )
    assert late_results == [("t-term-c17", "c17 timeout", 9)]
