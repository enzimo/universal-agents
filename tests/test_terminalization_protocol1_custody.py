"""Protocol 1 custody guard, takeover, awaiting_custody, and idempotent reply tests (C01, C02, C03)."""

from __future__ import annotations

import json
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest

from custom_agents import runtime_recovery, task_terminalization_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
)
from custom_agents.protocol1_custody_runtime import (
    CONFIRMATION_TIMEOUT_REASON,
    Protocol1CustodyCoordinator,
)
from custom_agents.protocol1_delegation import DecodedCustodyMoved
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskRequest,
)
from custom_agents.runtime_snapshot_codec import (
    ALREADY_FINISHED,
    HELD_BY_ANOTHER_AGENT,
    SnapshotSource,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_terminalization import (
    MAX_SPACED_TERMINALIZATION_ATTEMPTS,
    MIN_FORCE_ARCHIVE_AGE_SECONDS,
    MIN_SPACED_RETRY_INTERVAL_SECONDS,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.protocol1_durable_types import DurableDelivery
from storage.config import (
    PostgresStorageSettings,
    SqliteStorageSettings,
    StorageSettings,
)
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_custody import RuntimeRecoveryConflict
from storage.runtime_state_repository import TaskRuntimeSnapshotRow
from storage.team_custody_fsm import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_HANDED_BACK,
    STATE_WITHDRAWN,
)
from storage.team_custody_repository import TeamCustodyRepository
from tests.test_gateway_protocol1_work import _setup_gateway_stack
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
)


def _utc(offset_seconds: float = 0.0) -> str:
    base = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_seconds)).isoformat()


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{name}.db")))


def _postgres_settings_or_skip() -> StorageSettings:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    return StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))


def _manager_with_settings(
    settings: StorageSettings,
    *,
    owner_id: str,
    team_id: str = TEAM,
    named_agent_type: str = "TeamArchitect",
) -> TaskManager:
    mgr = TaskManager(storage_settings=settings)
    mgr.set_owner_identity(owner_id, owner_id, team_id, named_agent_type)
    return mgr


def _add_task(
    mgr: TaskManager,
    task_id: str,
    *,
    response_requested: bool = True,
    custody_token: int | None = 1,
    protocol1_custody: bool = True,
    awaiting_custody: bool = False,
    awaiting_custody_since: str | None = None,
) -> Any:
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Goal {task_id}"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id=f"conv-{task_id}",
            is_response_requested=response_requested,
        ),
        owner_person_id=None,
    )
    info = mgr.get_task_info(task_id)
    assert info is not None
    info.protocol1_custody = protocol1_custody
    info.awaiting_custody = awaiting_custody
    info.awaiting_custody_since = awaiting_custody_since
    if custody_token is not None:
        info.custody_token = custody_token
    mgr.runtime_snapshot_coordinator._persist_runtime_state()
    return info


def _seed_custody_row(
    custody_repo: TeamCustodyRepository,
    *,
    team_id: str,
    task_id: str,
    state: str,
    holder_agent_id: Optional[str],
    prior_holder_agent_id: Optional[str] = None,
    stop_requested: bool = False,
    custody_token: int = 1,
) -> None:
    now = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    stop_at = now if stop_requested else None
    p = custody_repo.dialect.bind
    with custody_repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            f"""INSERT INTO team_services_task_custody (
                    team_id, task_id, root_task_id, request_id, origin,
                    requester_target, requester_id, target_kind, target_id,
                    dispatch_message_id, state, progress_state,
                    holder_agent_id, holder_agent_type,
                    prior_holder_agent_id, custody_token, custody_sequence,
                    stop_requested_at, created_at, updated_at
                ) VALUES (
                    {p}, {p}, {p}, {p}, 'user_request',
                    'edge', 'web', 'agent', {p},
                    {p}, {p}, {p},
                    {p}, 'TeamArchitect',
                    {p}, {p}, 1,
                    {p}, {p}, {p}
                )""",
            (
                team_id,
                task_id,
                task_id,
                f"req-{task_id}",
                holder_agent_id or prior_holder_agent_id or "agent-a",
                f"dispatch-{task_id}",
                state,
                state,
                holder_agent_id,
                prior_holder_agent_id,
                custody_token,
                stop_at,
                now,
                now,
            ),
        )
        conn.commit()


def _fake_agent(
    mgr: TaskManager,
    *,
    agent_id: str,
    team_id: str = TEAM,
    custody_repo: TeamCustodyRepository | None = None,
    bridge: Any = None,
) -> Any:
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id=team_id,
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        task_manager=mgr,
        deferred_inbox=SimpleNamespace(
            restore=AsyncMock(return_value=0),
            clear=AsyncMock(),
            stored_team_id=AsyncMock(return_value=None),
            messages=[],
        ),
        same_role_runtime_takeover_enabled=True,
        main_lane_busy=False,
        is_executing=False,
        logger=logging.getLogger(f"test.{agent_id}"),
        finalize_conversation_turn=AsyncMock(),
        notify_context_after_turn=AsyncMock(),
        send_task_error_response=AsyncMock(),
        schedule_after_action_report_batch_review=AsyncMock(),
        pending_work=AgentPendingWorkState(task=None),
        continue_pending_work=AsyncMock(),
        recovery_retry_deadline_seconds=lambda: None,
        should_exit=SimpleNamespace(is_set=lambda: False),
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
            schedule_store=SimpleNamespace(worker_records=None, get_earliest_fire_time=lambda **_kw: None),
            team_custody_repository=custody_repo,
        ),
    )


# ---------------------------------------------------------------------------
# C01: Shared narrowed custody guard predicate (SQLite + PostgreSQL)
# ---------------------------------------------------------------------------


def _exercise_c01_same_owner_consistent_terminal_allowed(settings: StorageSettings, suffix: str) -> None:
    team_id = f"team_c01_ok_{suffix}"
    owner_a = f"agent_a_{suffix}"
    task_id = f"task_c01_ok_{suffix}"
    custody_repo = TeamCustodyRepository(settings)

    mgr_a = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    _add_task(mgr_a, task_id, response_requested=True, custody_token=1)
    assert mgr_a.fail_task(task_id, "boom", _utc(0), defer_archive_until_notified=True) is True
    assert task_id in mgr_a.execution_state.terminalization_records

    # Simulate task.result(failed) already recorded on team_services before A crashed.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_id,
        state=STATE_FAILED,
        holder_agent_id=owner_a,
    )

    mgr_restart = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    restored = mgr_restart.runtime_snapshot_coordinator.restore_runtime_state()
    assert restored is not None
    assert mgr_restart.get_task_info(task_id) is not None
    assert task_id in mgr_restart.execution_state.terminalization_records


def _exercise_c01_c_completed_and_c_failed_refused(settings: StorageSettings, suffix: str) -> None:
    """C01 Scenario 1: A saved FAILED, C took over and completed (or failed) it -> BOTH guards refuse A."""
    team_id = f"team_c01_c_{suffix}"
    owner_a = f"agent_a_{suffix}"
    owner_c = f"agent_c_{suffix}"
    task_completed = f"task_c_done_{suffix}"
    task_failed_by_c = f"task_c_fail_{suffix}"
    custody_repo = TeamCustodyRepository(settings)

    mgr_a = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    _add_task(mgr_a, task_completed, response_requested=True, custody_token=1)
    _add_task(mgr_a, task_failed_by_c, response_requested=True, custody_token=1)
    assert mgr_a.fail_task(task_completed, "stale A err", _utc(0), defer_archive_until_notified=True) is True
    assert mgr_a.fail_task(task_failed_by_c, "stale A err 2", _utc(0), defer_archive_until_notified=True) is True

    # C claimed and completed task_completed (prior_holder=A, holder=C), not yet in completed_tasks.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_completed,
        state=STATE_COMPLETED,
        holder_agent_id=owner_c,
        prior_holder_agent_id=owner_a,
        custody_token=2,
    )
    # C claimed and failed task_failed_by_c (prior_holder=A, holder=C).
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_failed_by_c,
        state=STATE_FAILED,
        holder_agent_id=owner_c,
        prior_holder_agent_id=owner_a,
        custody_token=2,
    )

    # Guard 1: _taken_by_other_agents drops BOTH stale tasks.
    mgr_restart = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    rows = mgr_restart.runtime_state_store.load_task_runtime_by_owner(owner_a)
    assert len(rows) == 1
    source = SnapshotSource(rows[0].owner_agent_id, rows[0].updated_at, decode_runtime_snapshot(rows[0].runtime_state_json))
    taken = mgr_restart.runtime_snapshot_coordinator._taken_by_other_agents([source], {owner_a})
    assert taken[task_completed] == ALREADY_FINISHED
    assert taken[task_failed_by_c] == ALREADY_FINISHED

    # Guard 2: direct commit_task_runtime_recovery (_transfer_task_custody) raises RuntimeRecoveryConflict.
    with pytest.raises(RuntimeRecoveryConflict, match="no longer claimable in team custody"):
        mgr_restart.runtime_state_store.commit_task_runtime_recovery(
            sources=rows,
            replacement=TaskRuntimeSnapshotRow(
                owner_agent_id=owner_a,
                owner_agent_name=owner_a,
                team_id=team_id,
                owner_named_agent_type="TeamArchitect",
                runtime_state_json=rows[0].runtime_state_json,
                updated_at=None,
            ),
        )

    # Full restore_runtime_state filters both out cleanly without restoring stale FAILED copies.
    restored = mgr_restart.runtime_snapshot_coordinator.restore_runtime_state()
    assert restored is not None
    assert mgr_restart.get_task_info(task_completed) is None
    assert mgr_restart.get_task_info(task_failed_by_c) is None


def _exercise_c01_stop_requested_by_person(settings: StorageSettings, suffix: str) -> None:
    """C01/C13 Scenario 2: terminal stop mismatches and other-holder closures stay refused; open claimed+stop_requested held by self is allowed."""
    team_id = f"team_c01_stop_{suffix}"
    owner_a = f"agent_a_{suffix}"
    owner_c = f"agent_c_{suffix}"
    task_other_closed = f"task_stop_other_{suffix}"
    task_cancelled_vs_failed = f"task_stop_cancelled_vs_fail_{suffix}"
    task_claimed_stop_failed = f"task_stop_claimed_fail_{suffix}"
    task_own_cancel = f"task_stop_own_{suffix}"
    custody_repo = TeamCustodyRepository(settings)

    mgr_a = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    _add_task(mgr_a, task_other_closed, response_requested=True, custody_token=1)
    _add_task(mgr_a, task_cancelled_vs_failed, response_requested=True, custody_token=1)
    _add_task(mgr_a, task_claimed_stop_failed, response_requested=True, custody_token=1)
    _add_task(mgr_a, task_own_cancel, response_requested=True, custody_token=1)

    # Keep all four unarchived in memory with matching terminalization records.
    orig_archive = mgr_a.task_archive_repository.save_completed_task

    def _fail_archive(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("transient archive failure")

    mgr_a.task_archive_repository.save_completed_task = _fail_archive  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        mgr_a.cancel_task(task_other_closed, "stopped", _utc(0))
    with pytest.raises(RuntimeError):
        mgr_a.cancel_task(task_own_cancel, "stopped", _utc(0))
    mgr_a.task_archive_repository.save_completed_task = orig_archive  # type: ignore[method-assign]
    assert mgr_a.fail_task(task_cancelled_vs_failed, "err before cancel", _utc(0), defer_archive_until_notified=True) is True
    assert mgr_a.fail_task(task_claimed_stop_failed, "err before stop", _utc(0), defer_archive_until_notified=True) is True

    # 1. Another holder C closed the stopped task -> refused for A.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_other_closed,
        state=STATE_CANCELLED,
        holder_agent_id=owner_c,
        prior_holder_agent_id=owner_a,
        stop_requested=True,
    )
    # 2. F1 (FAO-01): Custody closed as terminal STATE_CANCELLED while this lineage (A) was
    # holder and A had FAILED -> allowed so restart keeps the task and finishes archiving without reply.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_cancelled_vs_failed,
        state=STATE_CANCELLED,
        holder_agent_id=owner_a,
        stop_requested=True,
    )
    # 3. C13: Open STATE_CLAIMED + stop_requested still held by A with FAILED record -> allowed so restart answers and closes the row.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_claimed_stop_failed,
        state=STATE_CLAIMED,
        holder_agent_id=owner_a,
        stop_requested=True,
    )
    # 4. Person stopped the task and A already cancelled it locally (withdrawn with prior_holder=A) -> allowed.
    _seed_custody_row(
        custody_repo,
        team_id=team_id,
        task_id=task_own_cancel,
        state=STATE_WITHDRAWN,
        holder_agent_id=None,
        prior_holder_agent_id=owner_a,
        stop_requested=True,
    )

    mgr_restart = _manager_with_settings(settings, owner_id=owner_a, team_id=team_id)
    rows = mgr_restart.runtime_state_store.load_task_runtime_by_owner(owner_a)
    source = SnapshotSource(rows[0].owner_agent_id, rows[0].updated_at, decode_runtime_snapshot(rows[0].runtime_state_json))
    taken = mgr_restart.runtime_snapshot_coordinator._taken_by_other_agents([source], {owner_a})
    assert taken[task_other_closed] == ALREADY_FINISHED
    assert task_cancelled_vs_failed not in taken
    assert task_claimed_stop_failed not in taken
    assert task_own_cancel not in taken

    # Direct commit of the unfiltered snapshot is rejected by _transfer_task_custody (because of task_other_closed).
    with pytest.raises(RuntimeRecoveryConflict, match="no longer claimable in team custody"):
        mgr_restart.runtime_state_store.commit_task_runtime_recovery(
            sources=rows,
            replacement=TaskRuntimeSnapshotRow(
                owner_agent_id=owner_a,
                owner_agent_name=owner_a,
                team_id=team_id,
                owner_named_agent_type="TeamArchitect",
                runtime_state_json=rows[0].runtime_state_json,
                updated_at=None,
            ),
        )

    # Full restore keeps this lineage's tasks (including task_cancelled_vs_failed) while filtering out task_other_closed.
    restored = mgr_restart.runtime_snapshot_coordinator.restore_runtime_state()
    assert restored is not None
    assert mgr_restart.get_task_info(task_other_closed) is None
    assert mgr_restart.get_task_info(task_cancelled_vs_failed) is not None
    assert mgr_restart.get_task_info(task_cancelled_vs_failed).state == ProgressState.FAILED
    assert mgr_restart.get_task_info(task_claimed_stop_failed) is not None
    assert mgr_restart.get_task_info(task_claimed_stop_failed).state == ProgressState.FAILED
    assert mgr_restart.get_task_info(task_own_cancel) is not None
    assert mgr_restart.get_task_info(task_own_cancel).state == ProgressState.CANCELLED


def test_c01_custody_guard_sqlite_allows_consistent_and_refuses_c_completed_and_stop_requested(
    tmp_path: Path,
) -> None:
    _exercise_c01_same_owner_consistent_terminal_allowed(_sqlite_settings(tmp_path, "c01_ok"), "sq1")
    _exercise_c01_c_completed_and_c_failed_refused(_sqlite_settings(tmp_path, "c01_c"), "sq2")
    _exercise_c01_stop_requested_by_person(_sqlite_settings(tmp_path, "c01_stop"), "sq3")


@pytest.mark.live
@pytest.mark.postgres
def test_c01_custody_guard_postgres_allows_consistent_and_refuses_c_completed_and_stop_requested() -> None:
    settings = _postgres_settings_or_skip()
    suffix = secrets.token_hex(4)
    _exercise_c01_same_owner_consistent_terminal_allowed(settings, f"pg1_{suffix}")
    _exercise_c01_c_completed_and_c_failed_refused(settings, f"pg2_{suffix}")
    _exercise_c01_stop_requested_by_person(settings, f"pg3_{suffix}")


def test_c01_refuses_handed_back_custody_even_with_terminalization_record(tmp_path: Path) -> None:
    settings = _sqlite_settings(tmp_path, "c01_hb")
    custody_repo = TeamCustodyRepository(settings)
    mgr_a = _manager_with_settings(settings, owner_id="agent-a")
    _add_task(mgr_a, "t-hb", response_requested=True, custody_token=1)
    assert mgr_a.fail_task("t-hb", "boom", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-hb",
        state=STATE_HANDED_BACK,
        holder_agent_id=None,
        prior_holder_agent_id="agent-a",
    )

    mgr_restart = _manager_with_settings(settings, owner_id="agent-a")
    rows = mgr_restart.runtime_state_store.load_task_runtime_by_owner("agent-a")
    source = SnapshotSource(rows[0].owner_agent_id, rows[0].updated_at, decode_runtime_snapshot(rows[0].runtime_state_json))
    taken = mgr_restart.runtime_snapshot_coordinator._taken_by_other_agents([source], {"agent-a"})
    assert taken["t-hb"] == HELD_BY_ANOTHER_AGENT
    with pytest.raises(RuntimeRecoveryConflict, match="no longer claimable in team custody"):
        mgr_restart.runtime_state_store.commit_task_runtime_recovery(
            sources=rows,
            replacement=TaskRuntimeSnapshotRow(
                owner_agent_id="agent-a",
                owner_agent_name="agent-a",
                team_id=TEAM,
                owner_named_agent_type="TeamArchitect",
                runtime_state_json=rows[0].runtime_state_json,
                updated_at=None,
            ),
        )


# ---------------------------------------------------------------------------
# C02: Protocol 1 takeover inclusion, awaiting_custody bound, and all outcomes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c02_pre_adoption_takeover_queues_unnotified_failed_and_confirmed_notifies_and_archives(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02: unnotified FAILED task queues custody.decide, defers while awaiting_custody, then notifies+archives on confirmed."""
    settings = _sqlite_settings(tmp_path, "c02_confirmed")
    custody_repo = TeamCustodyRepository(settings)

    # Gone agent A failed t-p1-fail and crashed before notifying requester.
    mgr_a = _manager_with_settings(settings, owner_id="agent-a")
    _add_task(mgr_a, "t-p1-fail", response_requested=True, custody_token=1)
    assert mgr_a.fail_task("t-p1-fail", "upstream down", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-p1-fail",
        state=STATE_CLAIMED,
        holder_agent_id="agent-a",
        custody_token=1,
    )

    # Replacement agent B checks pre-adoption takeovers -> queues custody.decide, leaves A's row intact.
    mgr_b = _manager_with_settings(settings, owner_id="agent-b")
    registered_takeovers: list[tuple[str, str, int, str]] = []
    fake_coord = SimpleNamespace(
        register_pending_takeover=lambda tid, *, from_holder_agent_id, seen_custody_token, source_owner_agent_id: registered_takeovers.append(
            (tid, from_holder_agent_id, seen_custody_token, source_owner_agent_id)
        )
    )
    fake_bridge = SimpleNamespace(custody_coordinator=fake_coord)
    agent_b = _fake_agent(mgr_b, agent_id="agent-b", custody_repo=custody_repo, bridge=fake_bridge)

    candidates = mgr_b.runtime_state_store.peek_task_runtime_by_role(TEAM, "TeamArchitect")
    immediate = await runtime_recovery._queue_protocol1_pre_adoption_takeovers(
        agent_b, candidates, ["agent-a"]
    )
    assert immediate == []
    assert registered_takeovers == [("t-p1-fail", "agent-a", 1, "agent-a")]

    # team_services approves custody.decide -> moves custody to agent-b with custody_token=2.
    p = custody_repo.dialect.bind
    with custody_repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            f"UPDATE team_services_task_custody SET holder_agent_id = {p}, prior_holder_agent_id = {p}, custody_token = 2 WHERE team_id = {p} AND task_id = {p}",
            ("agent-b", "agent-a", TEAM, "t-p1-fail"),
        )
        conn.commit()

    adopted = mgr_b.runtime_snapshot_coordinator.adopt_tasks_from_owner(
        "agent-a",
        ["t-p1-fail"],
        protocol1_awaiting_custody=True,
        awaiting_custody_since=_utc(5),
        custody_token=2,
        takeover_from_agent_id="agent-a",
    )
    assert adopted is not None
    info = mgr_b.get_task_info("t-p1-fail")
    assert info is not None
    assert info.awaiting_custody is True
    assert info.custody_token == 2

    # While awaiting_custody=True, a sweep must NOT send any failure reply or archive early.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent_b, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent_b.send_task_error_response.await_count == 0
    assert mgr_b.get_task_info("t-p1-fail") is not None

    # Now custody.confirmed arrives -> clears awaiting_custody and runs finish_terminal_task_after_custody_confirmed.
    info.awaiting_custody = False
    info.awaiting_custody_since = None
    mgr_b.runtime_snapshot_coordinator._persist_runtime_state(task_id="t-p1-fail")

    with caplog.at_level(logging.INFO):
        handled = await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(
            agent_b, "t-p1-fail"
        )
    assert handled is True
    assert agent_b.send_task_error_response.await_count == 1
    assert agent_b.send_task_error_response.await_args.kwargs.get("custody_token") == 2
    assert mgr_b.get_task_info("t-p1-fail") is None
    assert mgr_b.get_task_from_db("t-p1-fail")["status"] == ProgressState.FAILED
    assert any(
        "event=protocol1_terminal_custody_outcome" in rec.getMessage() and "outcome=confirmed" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome_case",
    [
        "refused",
        "moved_handed_back",
        "confirmation_timeout_held_by_other",
        "confirmation_timeout_terminal",
        "closed_on_prepare_takeover",
    ],
)
async def test_c02_non_confirmed_custody_outcomes_finish_local_effects_and_archive_without_reply(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    outcome_case: str,
) -> None:
    """C02/C12: refused, moved/handed back, timeout when another agent or terminal row owns custody, or closed-on-takeover finish and archive with 0 replies."""
    settings = _sqlite_settings(tmp_path, f"c02_{outcome_case}")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-out",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert mgr.fail_task("t-out", "failed before crash", _utc(0), defer_archive_until_notified=True) is True
    # Confirm still unarchived and awaiting_custody.
    info = mgr.get_task_info("t-out")
    assert info is not None and info.awaiting_custody is True

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)
    timeout_handbacks: list[str] = []

    async def _on_timeout_handback(tid: str, _rt: str, _ri: str) -> None:
        timeout_handbacks.append(tid)

    async def _on_terminal_lost(tid: str, outcome: str) -> bool:
        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, tid, outcome=outcome
        )

    async def _on_confirmed(tid: str) -> None:
        await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(agent, tid)

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_on_timeout_handback,
        on_confirmed=_on_confirmed,
        on_terminal_custody_lost=_on_terminal_lost,
        custody_row_lookup=lambda tid: custody_repo.get(TEAM, tid),
        ack_wait_seconds=60.0,
    )
    agent.protocol1.work_bridge = SimpleNamespace(custody_coordinator=coord)

    with caplog.at_level(logging.INFO):
        if outcome_case == "refused":
            dropped = await coord._drop_adopted_task("t-out", reason="request_closed")
            assert dropped is True
            expected_outcome = "request_closed"
        elif outcome_case == "moved_handed_back":
            res = await coord.handle_custody_moved(
                DecodedCustodyMoved(
                    task_id="t-out",
                    custody_token=2,
                    sequence=3,
                    reason="handed_back",
                )
            )
            assert res == "dropped"
            expected_outcome = "custody_moved:handed_back"
        elif outcome_case == "confirmation_timeout_held_by_other":
            _seed_custody_row(
                custody_repo,
                team_id=TEAM,
                task_id="t-out",
                state=STATE_CLAIMED,
                holder_agent_id="agent-c",
                prior_holder_agent_id="agent-a",
                custody_token=3,
            )
            timed_out = await coord._on_confirmation_timeout("t-out")
            assert timed_out is True
            # Must NOT send a not_started handback that could re-queue an already-failed task.
            assert timeout_handbacks == []
            expected_outcome = CONFIRMATION_TIMEOUT_REASON
        elif outcome_case == "confirmation_timeout_terminal":
            _seed_custody_row(
                custody_repo,
                team_id=TEAM,
                task_id="t-out",
                state=STATE_FAILED,
                holder_agent_id="agent-a",
                custody_token=1,
            )
            timed_out = await coord._on_confirmation_timeout("t-out")
            assert timed_out is True
            assert timeout_handbacks == []
            expected_outcome = CONFIRMATION_TIMEOUT_REASON
        else:
            _seed_custody_row(
                custody_repo,
                team_id=TEAM,
                task_id="t-out",
                state=STATE_HANDED_BACK,
                holder_agent_id=None,
                prior_holder_agent_id="agent-a",
            )
            await runtime_recovery.prepare_protocol1_takeover_tasks(agent, {"t-out": "agent-a"})
            expected_outcome = f"custody_{STATE_HANDED_BACK}"

    assert agent.send_task_error_response.await_count == 0
    assert mgr.get_task_info("t-out") is None
    assert "t-out" not in mgr.execution_state.terminalization_records
    archived = mgr.get_task_from_db("t-out")
    assert archived is not None
    assert archived["status"] == ProgressState.FAILED
    assert any(
        "event=protocol1_terminal_custody_outcome" in rec.getMessage()
        and "task_id=t-out" in rec.getMessage()
        and f"outcome={expected_outcome}" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_c12_confirmation_timeout_claimed_by_self_confirms_sends_reply_with_token_and_archives(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C12: confirmation timeout when team_services_task_custody is claimed by this agent treats it as confirmed and replies with row token."""
    settings = _sqlite_settings(tmp_path, "c12_claimed_self")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-timeout-self",
        response_requested=True,
        custody_token=1,  # stale local token; custody row holds token 2
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert mgr.fail_task("t-timeout-self", "failed before crash", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-timeout-self",
        state=STATE_CLAIMED,
        holder_agent_id="agent-b",
        prior_holder_agent_id="agent-a",
        custody_token=2,
    )

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)
    timeout_handbacks: list[str] = []

    async def _on_timeout_handback(tid: str, _rt: str, _ri: str) -> None:
        timeout_handbacks.append(tid)

    async def _on_confirmed(tid: str) -> None:
        await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(agent, tid)

    async def _on_terminal_lost(tid: str, outcome: str) -> bool:
        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, tid, outcome=outcome
        )

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_on_timeout_handback,
        on_confirmed=_on_confirmed,
        on_terminal_custody_lost=_on_terminal_lost,
        custody_row_lookup=lambda tid: custody_repo.get(TEAM, tid),
        ack_wait_seconds=60.0,
    )
    try:
        with caplog.at_level(logging.INFO):
            resolved = await coord._on_confirmation_timeout("t-timeout-self")
        assert resolved is True
        assert timeout_handbacks == []
        assert agent.send_task_error_response.await_count == 1
        assert agent.send_task_error_response.await_args.kwargs.get("custody_token") == 2
        assert mgr.get_task_info("t-timeout-self") is None
        assert "t-timeout-self" not in mgr.execution_state.terminalization_records
        assert mgr.get_task_from_db("t-timeout-self")["status"] == ProgressState.FAILED
        assert any(
            "event=protocol1_terminal_custody_confirmed_from_row" in rec.getMessage()
            and "task_id=t-timeout-self" in rec.getMessage()
            and "custody_token=2" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        await coord.close()


@pytest.mark.asyncio
async def test_c12_confirmation_timeout_still_on_former_holder_rearms_timer_and_waits(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C12: confirmation timeout when custody is still on the gone former holder re-arms wait timer under awaiting_custody_since bound."""
    settings = _sqlite_settings(tmp_path, "c12_former_holder")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-timeout-former",
        response_requested=True,
        custody_token=1,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    info = mgr.get_task_info("t-timeout-former")
    assert info is not None
    info.takeover_from_agent_id = "agent-a"
    mgr.runtime_snapshot_coordinator._persist_runtime_state(task_id="t-timeout-former")
    assert mgr.fail_task("t-timeout-former", "failed before crash", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-timeout-former",
        state=STATE_CLAIMED,
        holder_agent_id="agent-a",
        custody_token=1,
    )

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)
    timeout_handbacks: list[str] = []

    async def _on_timeout_handback(tid: str, _rt: str, _ri: str) -> None:
        timeout_handbacks.append(tid)

    async def _on_confirmed(tid: str) -> None:
        await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(agent, tid)

    async def _on_terminal_lost(tid: str, outcome: str) -> bool:
        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, tid, outcome=outcome
        )

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=_on_timeout_handback,
        on_confirmed=_on_confirmed,
        on_terminal_custody_lost=_on_terminal_lost,
        custody_row_lookup=lambda tid: custody_repo.get(TEAM, tid),
        ack_wait_seconds=60.0,
    )
    try:
        with caplog.at_level(logging.INFO):
            resolved = await coord._on_confirmation_timeout("t-timeout-former")
        assert resolved is False
        assert coord.active_timer_count == 1
        assert timeout_handbacks == []
        assert agent.send_task_error_response.await_count == 0
        assert mgr.get_task_info("t-timeout-former") is not None
        assert "t-timeout-former" in mgr.execution_state.terminalization_records
        assert any(
            "event=protocol1_terminal_custody_timeout_still_on_former_holder" in rec.getMessage()
            and "task_id=t-timeout-former" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        await coord.close()


@pytest.mark.asyncio
async def test_c02_awaiting_custody_forced_archive_clock_starts_from_awaiting_custody_since(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02: awaiting_custody deferral is bounded from awaiting_custody_since even if no callback fires."""
    settings = _sqlite_settings(tmp_path, "c02_bound")
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-bound",
        response_requested=True,
        custody_token=2,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    assert mgr.fail_task("t-bound", "waiting for custody", _utc(10), defer_archive_until_notified=True) is True
    agent = _fake_agent(mgr, agent_id="agent-b")

    # First 4 spaced passes (30s apart, < 300s elapsed) keep it deferred without sending any reply.
    for idx in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(idx * (MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)),
            spaced_pass=True,
            notify_failed_requesters=True,
        )
        assert mgr.get_task_info("t-bound") is not None
        assert agent.send_task_error_response.await_count == 0

    rec = mgr.execution_state.terminalization_records["t-bound"]
    assert rec.awaiting_custody_attempts == MAX_SPACED_TERMINALIZATION_ATTEMPTS - 1
    assert rec.first_failed_at is None

    # 5th spaced pass at >= 300s elapsed from awaiting_custody_since forces archive without replying.
    with caplog.at_level(logging.WARNING):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(MIN_FORCE_ARCHIVE_AGE_SECONDS + 5),
            spaced_pass=True,
            notify_failed_requesters=True,
        )
    assert agent.send_task_error_response.await_count == 0
    assert mgr.get_task_info("t-bound") is None
    assert mgr.get_task_from_db("t-bound")["status"] == ProgressState.FAILED
    assert any(
        "event=protocol1_terminal_custody_outcome" in rec.getMessage()
        and "outcome=awaiting_custody_timeout" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# C03: End-to-end idempotent terminal reply + task_closed refusal handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c03_crash_between_outbox_send_and_custody_update_never_sends_second_frame(
    tmp_path: Path,
) -> None:
    """C03: crash after send_task_result (published OR unsent) before custody update & requester_notified sends once."""
    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    dref = env["delivery_refs"].ref("web:alice:c03")

    settings = _sqlite_settings(tmp_path, "c03_idempotent")
    custody_repo = TeamCustodyRepository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()

    def _build_bridge() -> AgentProtocol1WorkBridge:
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            js,
            owner_scope=f"host:{TEAM}:lead_rt",
            identity_provider=lambda: env["lead_id"],
            clock=clock,
            partitions=8,
        )

        async def _noop(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
            _ = (decoded, admission)
            return ReplayStatus.NEW

        return AgentProtocol1WorkBridge(
            team_id=TEAM,
            agent_id="lead",
            agent_role="lead",
            outbox=outbox,
            replay_ledger=replay_ledger,
            identity_provider=lambda: env["lead_id"],
            on_task_request=_noop,
            clock=clock,
        )

    # 1. Agent fails t-c03, enqueues+publishes task.result(failed, custody_token=3), then crashes
    # BEFORE marking requester_notified AND BEFORE team_services updates custody (still STATE_CLAIMED).
    mgr1 = _manager_with_settings(settings, owner_id="lead")
    _add_task(mgr1, "t-c03", response_requested=True, custody_token=3)
    assert mgr1.fail_task("t-c03", "crash window", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-c03",
        state=STATE_CLAIMED,
        holder_agent_id="lead",
        custody_token=3,
    )

    bridge1 = _build_bridge()
    failed_task = Task(
        task_id="t-c03",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Goal t-c03",
        errors=["crash window"],
        task_state=[(ProgressState.FAILED, _utc(0))],
    )
    first_pub = await bridge1.send_task_result(
        task=failed_task,
        reply_edge="web",
        delivery_ref=dref,
        conversation_id="conv-t-c03",
        custody_version=3,
    )
    assert first_pub.published is True
    assert len(js.published) == 2  # 1 copy on work.team + 1 primary on work.edge.web
    first_msg_id = first_pub.entry.message_id

    # 2. Agent restarts; custody is STILL claimed and requester_notified is STILL False.
    mgr2 = _manager_with_settings(settings, owner_id="lead")
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert mgr2.execution_state.terminalization_records["t-c03"].requester_notified is False
    bridge2 = _build_bridge()
    agent2 = _fake_agent(mgr2, agent_id="lead", custody_repo=custody_repo, bridge=bridge2)

    async def _send_via_bridge(
        task_req: Task,
        _hdr: MessageHeader,
        _meta: MessageMeta,
        reason: str,
        *,
        custody_token: int | None = None,
    ) -> None:
        resp = Task(
            task_id=task_req.task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement=task_req.problem_statement,
            errors=[reason],
            task_state=[(ProgressState.FAILED, _utc(10))],
        )
        res = await bridge2.send_task_result(
            task=resp,
            reply_edge="web",
            delivery_ref=dref,
            conversation_id="conv-t-c03",
            custody_version=custody_token or 1,
        )
        assert res.entry.message_id == first_msg_id

    agent2.send_task_error_response = AsyncMock(side_effect=_send_via_bridge)

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )

    # Zero duplicate frames published to work.team or work.edge!
    assert agent2.send_task_error_response.await_count == 1
    assert len(js.published) == 2
    assert mgr2.get_task_info("t-c03") is None
    assert mgr2.get_task_from_db("t-c03")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c03_crash_with_unsent_outbox_entry_reuses_exact_message_id_on_restart(
    tmp_path: Path,
) -> None:
    """C03: if crash happens while the first task.result is unsent in outbox, restart reuses the exact message_id."""
    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    dref = env["delivery_refs"].ref("web:alice:c03_unsent")

    settings = _sqlite_settings(tmp_path, "c03_unsent")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")

    class _FlakyJetStream(_BindOnlyFakeJetStream):
        def __init__(self) -> None:
            super().__init__()
            self.fail_publish = True

        async def publish(self, subject: str, payload: bytes = b"", headers: Any = None, **kwargs: Any) -> Any:
            if self.fail_publish:
                raise RuntimeError("transient NATS outage before publish")
            return await super().publish(subject, payload, headers=headers, **kwargs)

    js = _FlakyJetStream()

    def _build_bridge() -> AgentProtocol1WorkBridge:
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            js,
            owner_scope=f"host:{TEAM}:lead_rt",
            identity_provider=lambda: env["lead_id"],
            clock=clock,
            partitions=8,
        )

        async def _noop(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
            _ = (decoded, admission)
            return ReplayStatus.NEW

        return AgentProtocol1WorkBridge(
            team_id=TEAM,
            agent_id="lead",
            agent_role="lead",
            outbox=outbox,
            replay_ledger=replay_ledger,
            identity_provider=lambda: env["lead_id"],
            on_task_request=_noop,
            clock=clock,
        )

    failed_task = Task(
        task_id="t-c03-unsent",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Goal",
        errors=["boom"],
        task_state=[(ProgressState.FAILED, _utc(0))],
    )
    bridge1 = _build_bridge()
    first = await bridge1.send_task_result(
        task=failed_task,
        reply_edge="web",
        delivery_ref=dref,
        conversation_id="conv-unsent",
        custody_version=2,
    )
    assert first.published is False
    assert len(js.published) == 0

    # Advance clock past outbox backoff and recover NATS on restart -> must reuse exact same message_id.
    clock.advance(10.0)
    js.fail_publish = False
    bridge2 = _build_bridge()
    second = await bridge2.send_task_result(
        task=failed_task,
        reply_edge="web",
        delivery_ref=dref,
        conversation_id="conv-unsent",
        custody_version=2,
    )
    assert second.published is True
    assert second.entry.message_id == first.entry.message_id
    assert second.entry.primary_idempotency_key == first.entry.primary_idempotency_key
    assert len(js.published) == 2  # exactly one work.team copy + one work.edge.web primary


@pytest.mark.asyncio
async def test_c03_custody_already_closed_skips_second_send_and_archives(tmp_path: Path) -> None:
    """C03: when team_services_task_custody is already terminal, startup sweep marks notified without resending."""
    settings = _sqlite_settings(tmp_path, "c03_closed_custody")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="lead")
    _add_task(mgr, "t-closed", response_requested=True, custody_token=1)
    assert mgr.fail_task("t-closed", "boom", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-closed",
        state=STATE_FAILED,
        holder_agent_id="lead",
        custody_token=1,
    )
    agent = _fake_agent(mgr, agent_id="lead", custody_repo=custody_repo)

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent.send_task_error_response.await_count == 0
    assert mgr.get_task_info("t-closed") is None
    assert mgr.get_task_from_db("t-closed")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c03_delivery_refused_task_closed_marks_notified_and_archives_without_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C03: delivery.refused(refused_kind='task.result', reason='task_closed') confirms notification and archives."""
    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    settings = _sqlite_settings(tmp_path, "c03_task_closed")
    mgr = _manager_with_settings(settings, owner_id="lead")
    _add_task(mgr, "t-refused", response_requested=True, custody_token=1)
    assert mgr.fail_task("t-refused", "boom", _utc(0), defer_archive_until_notified=True) is True
    assert mgr.execution_state.terminalization_records["t-refused"].requester_notified is False

    agent = _fake_agent(mgr, agent_id="lead")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        _BindOnlyFakeJetStream(),
        owner_scope=f"host:{TEAM}:lead_rt",
        identity_provider=lambda: env["lead_id"],
        clock=clock,
        partitions=8,
    )

    async def _noop(decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        _ = (decoded, admission)
        return ReplayStatus.NEW

    async def _on_task_closed(tid: str, refused_msg_id: Optional[str]) -> bool:
        return await task_terminalization_runtime.handle_terminal_reply_task_closed(
            agent, tid, refused_message_id=refused_msg_id
        )

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        agent_role="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: env["lead_id"],
        on_task_request=_noop,
        on_terminal_result_task_closed=_on_task_closed,
        clock=clock,
    )

    refused_signed = sign_durable_frame(
        identity=env["gw_id"],
        kind="delivery.refused",
        team=TEAM,
        body={
            "refused_message_id": "0194d5a0-1234-7000-8000-000000000001",
            "refused_kind": "task.result",
            "reason": "task_closed",
            "task_id": "t-refused",
        },
        audience={
            "installation": INSTALLATION,
            "team": TEAM,
            "target": "agent",
            "id": "lead",
        },
        issued_at=clock.now,
    )
    from tests.team_services_support import make_test_verified_frame

    raw_frame = json.loads(refused_signed.frame_text)
    verified = make_test_verified_frame(
        "delivery.refused",
        raw_frame["body"],
        raw=raw_frame,
        frame=SimpleNamespace(
            kind="delivery.refused",
            message_id=refused_signed.message_id,
            idempotency_key=refused_signed.idempotency_key,
        ),
    )
    admission = ReplayAdmission(
        receiver_scope=f"lead:{TEAM}",
        installation=INSTALLATION,
        runtime="gw-1",
        membership_epoch=1,
        message_id=refused_signed.message_id,
        kind="delivery.refused",
        frame_digest="digest_refused_1",
        idempotency_key=refused_signed.idempotency_key,
        admitted_at_utc=clock.now,
        keep_until_utc=clock.now + timedelta(days=7),
    )
    delivery = DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=None,
        stored_at=clock.now,
        arrived_on="control",
    )

    with caplog.at_level(logging.INFO):
        status = await bridge.handle_control_delivery(delivery)
    assert status is ReplayStatus.NEW
    assert mgr.get_task_info("t-refused") is None
    assert "t-refused" not in mgr.execution_state.terminalization_records
    assert mgr.get_task_from_db("t-refused")["status"] == ProgressState.FAILED
    assert any(
        "event=terminal_reply_confirmed_by_task_closed" in rec.getMessage()
        and "task_id=t-refused" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# C13: Claimed + stop_requested held by this agent still expects the result
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c13_sweep_claimed_stop_requested_held_by_self_sends_reply_and_closes_custody(
    tmp_path: Path,
) -> None:
    """C13: startup sweep sends FAILED reply for a claimed + stop_requested row held by this agent, closing the row."""
    settings = _sqlite_settings(tmp_path, "c13_stop_self")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="lead")
    _add_task(mgr, "t-stop-self", response_requested=True, custody_token=3)
    assert mgr.fail_task("t-stop-self", "failed before stop", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-stop-self",
        state=STATE_CLAIMED,
        holder_agent_id="lead",
        custody_token=3,
        stop_requested=True,
    )

    # Restart restores the FAILED task even though stop_requested is set on lead's claimed row.
    mgr_restart = _manager_with_settings(settings, owner_id="lead")
    assert mgr_restart.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert mgr_restart.get_task_info("t-stop-self") is not None

    agent = _fake_agent(mgr_restart, agent_id="lead", custody_repo=custody_repo)

    async def _send_and_record_copy(
        task_req: Task,
        _hdr: MessageHeader,
        _meta: MessageMeta,
        _reason: str,
        *,
        custody_token: int | None = None,
    ) -> None:
        transition = custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id=task_req.task_id,
            sender_agent_id="lead",
            sender_is_team_services=False,
            outcome_state="failed",
            outcome_custody_token=custody_token,
            now=datetime(2026, 12, 5, 18, 0, 10, tzinfo=timezone.utc),
        )
        assert transition.refusal_code is None
        assert transition.applied is True
        assert transition.record is not None
        assert transition.record.state == STATE_FAILED

    agent.send_task_error_response = AsyncMock(side_effect=_send_and_record_copy)

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )

    assert agent.send_task_error_response.await_count == 1
    assert agent.send_task_error_response.await_args.kwargs.get("custody_token") == 3
    assert mgr_restart.get_task_info("t-stop-self") is None
    assert mgr_restart.get_task_from_db("t-stop-self")["status"] == ProgressState.FAILED
    closed_row = custody_repo.get(TEAM, "t-stop-self")
    assert closed_row is not None and closed_row.state == STATE_FAILED


@pytest.mark.asyncio
async def test_c13_sweep_claimed_by_other_agent_skips_reply_and_archives(tmp_path: Path) -> None:
    """C13: a row claimed by another agent suppresses the stale agent's reply and archives locally."""
    settings = _sqlite_settings(tmp_path, "c13_other_holder")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-a")
    _add_task(mgr, "t-other-holder", response_requested=True, custody_token=1)
    assert mgr.fail_task("t-other-holder", "stale err", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-other-holder",
        state=STATE_CLAIMED,
        holder_agent_id="agent-c",
        prior_holder_agent_id="agent-a",
        custody_token=2,
    )
    agent = _fake_agent(mgr, agent_id="agent-a", custody_repo=custody_repo)

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )

    assert agent.send_task_error_response.await_count == 0
    assert mgr.get_task_info("t-other-holder") is None
    assert mgr.get_task_from_db("t-other-holder")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c13_prepare_takeover_stop_requested_gone_holder_vs_held_by_self(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C13: prepare_protocol1_takeover_tasks skips reply when stop_requested is on the gone holder, but answers when held by self."""
    settings = _sqlite_settings(tmp_path, "c13_prepare")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(mgr, "t-gone-stop", response_requested=True, custody_token=1, protocol1_custody=True)
    _add_task(mgr, "t-self-stop", response_requested=True, custody_token=1, protocol1_custody=True)
    assert mgr.fail_task("t-gone-stop", "gone err", _utc(0), defer_archive_until_notified=True) is True
    assert mgr.fail_task("t-self-stop", "self err", _utc(0), defer_archive_until_notified=True) is True

    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-gone-stop",
        state=STATE_CLAIMED,
        holder_agent_id="agent-a",
        custody_token=1,
        stop_requested=True,
    )
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-self-stop",
        state=STATE_CLAIMED,
        holder_agent_id="agent-b",
        prior_holder_agent_id="agent-a",
        custody_token=2,
        stop_requested=True,
    )

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)
    agent.protocol1.work_bridge = SimpleNamespace(custody_coordinator=None)

    with caplog.at_level(logging.INFO):
        await runtime_recovery.prepare_protocol1_takeover_tasks(
            agent,
            {"t-gone-stop": "agent-a", "t-self-stop": "agent-a"},
        )

    # t-gone-stop was archived without reply (dead-holder sweep owns it).
    assert mgr.get_task_info("t-gone-stop") is None
    assert mgr.get_task_from_db("t-gone-stop")["status"] == ProgressState.FAILED
    assert any(
        "event=protocol1_terminal_custody_outcome" in rec.getMessage()
        and "task_id=t-gone-stop" in rec.getMessage()
        and "outcome=custody_stop_requested" in rec.getMessage()
        for rec in caplog.records
    )

    # t-self-stop is ready (not awaiting_custody) with custody_token=2 so the sweep replies once and archives.
    self_info = mgr.get_task_info("t-self-stop")
    assert self_info is not None
    assert self_info.awaiting_custody is False
    assert self_info.custody_token == 2

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(10), spaced_pass=False, notify_failed_requesters=True
    )
    assert agent.send_task_error_response.await_count == 1
    assert agent.send_task_error_response.await_args.kwargs.get("custody_token") == 2
    assert mgr.get_task_info("t-self-stop") is None
    assert mgr.get_task_from_db("t-self-stop")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c13_rearm_awaiting_stop_requested_held_by_self_confirms_and_sends_reply(
    tmp_path: Path,
) -> None:
    """C13: rearm_awaiting_tasks_on_startup confirms a stop_requested row already held by self instead of dropping it."""
    settings = _sqlite_settings(tmp_path, "c13_rearm")
    custody_repo = TeamCustodyRepository(settings)
    mgr = _manager_with_settings(settings, owner_id="agent-b")
    _add_task(
        mgr,
        "t-rearm-stop",
        response_requested=True,
        custody_token=1,
        protocol1_custody=True,
        awaiting_custody=True,
        awaiting_custody_since=_utc(0),
    )
    info = mgr.get_task_info("t-rearm-stop")
    assert info is not None
    info.takeover_from_agent_id = "agent-a"
    mgr.runtime_snapshot_coordinator._persist_runtime_state(task_id="t-rearm-stop")
    assert mgr.fail_task("t-rearm-stop", "failed before stop", _utc(0), defer_archive_until_notified=True) is True
    _seed_custody_row(
        custody_repo,
        team_id=TEAM,
        task_id="t-rearm-stop",
        state=STATE_CLAIMED,
        holder_agent_id="agent-b",
        prior_holder_agent_id="agent-a",
        custody_token=2,
        stop_requested=True,
    )

    agent = _fake_agent(mgr, agent_id="agent-b", custody_repo=custody_repo)
    claims_sent: list[str] = []

    async def _send_claim(tid: str, _rt: str, _ri: str, _parent: Optional[str]) -> None:
        claims_sent.append(tid)

    async def _send_decide(_body: dict[str, Any]) -> dict[str, Any]:
        return {"outcome": "ok"}

    async def _on_confirmed(tid: str) -> None:
        await task_terminalization_runtime.finish_terminal_task_after_custody_confirmed(agent, tid)

    async def _on_terminal_lost(tid: str, outcome: str) -> bool:
        return await task_terminalization_runtime.finish_terminal_task_without_reply(
            agent, tid, outcome=outcome
        )

    coord = Protocol1CustodyCoordinator(
        agent_id="agent-b",
        task_manager=mgr,
        on_timeout_handback=AsyncMock(),
        on_confirmed=_on_confirmed,
        on_terminal_custody_lost=_on_terminal_lost,
        custody_row_lookup=lambda tid: custody_repo.get(TEAM, tid),
        ack_wait_seconds=60.0,
    )
    try:
        await coord.rearm_awaiting_tasks_on_startup(
            send_recovered_claim=_send_claim,
            send_custody_decide=_send_decide,
        )
        assert claims_sent == []
        assert agent.send_task_error_response.await_count == 1
        assert agent.send_task_error_response.await_args.kwargs.get("custody_token") == 2
        assert mgr.get_task_info("t-rearm-stop") is None
        assert mgr.get_task_from_db("t-rearm-stop")["status"] == ProgressState.FAILED
    finally:
        await coord.close()
