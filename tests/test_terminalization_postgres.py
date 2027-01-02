"""PostgreSQL coverage for task terminalization archival, archive_id lookup, and fault recovery (F13 / EA-3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import secrets
from typing import Any

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from storage.config import PostgresStorageSettings, StorageSettings

_BASE_UTC = datetime(2026, 12, 5, 19, 0, 0, tzinfo=timezone.utc)
pytestmark = [pytest.mark.live, pytest.mark.postgres]


def _utc(offset_seconds: int = 0) -> str:
    return (_BASE_UTC + timedelta(seconds=offset_seconds)).isoformat()


def _postgres_settings_or_skip() -> StorageSettings:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN not set")
    return StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))


def _pg_manager(settings: StorageSettings, *, owner_id: str, team_id: str) -> TaskManager:
    mgr = TaskManager(storage_settings=settings)
    mgr.set_owner_identity(owner_id, owner_id, team_id, TEAM_ARCHITECT_AGENT_TYPE)
    return mgr


def _add_root(mgr: TaskManager, task_id: str) -> None:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=f"pg work for {task_id}",
    )
    header = MessageHeader(
        from_agent_id="gateway_1",
        to_routing_path=mgr.identity.owner_agent_id or "agent-pg",
        response_routing_key="gateway_1",
    )
    meta = MessageMeta(
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        conversation_id=f"conv_{task_id}",
    )
    assert mgr.add_task(task, header, meta, owner_person_id="person_pg") is True


@pytest.mark.postgres
@pytest.mark.parametrize("fault_site", ["history", "archive"])
def test_postgres_a1_single_fault_archives_and_clears_memory(
    fault_site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13: A1 single fault at history or archive recovers and archives cleanly on PostgreSQL."""
    settings = _postgres_settings_or_skip()
    suffix = secrets.token_hex(4)
    team_id = f"team_pg_a1_{suffix}"
    owner_id = f"agent_pg_a1_{suffix}"
    task_id = f"task_pg_a1_{fault_site}_{suffix}"

    mgr = _pg_manager(settings, owner_id=owner_id, team_id=team_id)
    _add_root(mgr, task_id)

    fired = {"once": False}
    if fault_site == "history":
        orig = mgr.append_history_entry

        def _fail_once(*args: Any, **kwargs: Any) -> Any:
            if not fired["once"] and str(args[1] if len(args) > 1 else "").startswith("Task failed:"):
                fired["once"] = True
                raise RuntimeError("injected pg history fault")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr, "append_history_entry", _fail_once)
    else:
        orig = mgr.task_archive_repository.save_completed_task

        def _fail_once(*args: Any, **kwargs: Any) -> Any:
            if not fired["once"]:
                fired["once"] = True
                raise RuntimeError("injected pg archive fault")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", _fail_once)

    with pytest.raises(RuntimeError, match="injected pg"):
        mgr.fail_task(task_id, "pg boom", _utc(0))

    assert fired["once"] is True
    assert mgr.get_task_info(task_id) is not None
    assert task_id in mgr.execution_state.terminalization_records

    # Restart on PostgreSQL and finish pending terminalizations.
    mgr2 = _pg_manager(settings, owner_id=owner_id, team_id=team_id)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    results = mgr2.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=False)
    assert any(r.task_id == task_id and r.archived for r in results)
    assert mgr2.get_task_info(task_id) is None
    assert task_id not in mgr2.execution_state.terminalization_records

    archive_id = f"{owner_id}::{task_id}"
    row = mgr2.task_archive_repository.get_archived_task_by_archive_id(archive_id)
    assert row is not None
    assert row.status == ProgressState.FAILED


@pytest.mark.postgres
def test_postgres_restart_after_archive_before_remove_skips_duplicate_insert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F13: Crash between PostgreSQL completed_tasks insert and remove_task reuses archive_id lookup on restart."""
    settings = _postgres_settings_or_skip()
    suffix = secrets.token_hex(4)
    team_id = f"team_pg_dup_{suffix}"
    owner_id = f"agent_pg_dup_{suffix}"
    task_id = f"task_pg_dup_{suffix}"

    mgr1 = _pg_manager(settings, owner_id=owner_id, team_id=team_id)
    _add_root(mgr1, task_id)

    class _CrashAfterArchive(BaseException):
        pass

    monkeypatch.setattr(
        mgr1,
        "remove_task",
        lambda _tid: (_ for _ in ()).throw(_CrashAfterArchive("crash after archive")),
    )
    with pytest.raises(_CrashAfterArchive):
        mgr1.fail_task(task_id, "pg boom", _utc(0))

    mgr2 = _pg_manager(settings, owner_id=owner_id, team_id=team_id)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    # Note: because completed_tasks already has the row, restore excludes it cleanly as ALREADY_FINISHED,
    # and get_archived_task_by_archive_id confirms the single persisted row on PostgreSQL.
    archive_id = f"{owner_id}::{task_id}"
    row = mgr2.task_archive_repository.get_archived_task_by_archive_id(archive_id)
    assert row is not None
    assert row.status == ProgressState.FAILED
    assert mgr2.get_task_info(task_id) is None


@pytest.mark.postgres
def test_postgres_c07_c10_lineage_archive_id_write_order_and_two_agents_distinct_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F13: PostgreSQL archive_id write-order across takeover and distinct archive rows for two agents."""
    settings = _postgres_settings_or_skip()
    suffix = secrets.token_hex(4)
    team_id = f"team_pg_c10_{suffix}"
    owner1 = f"agent1_pg_{suffix}"
    owner2 = f"agent2_pg_{suffix}"
    owner3 = f"agent3_pg_{suffix}"
    task_id = f"task_pg_3hop_{suffix}"

    mgr1 = _pg_manager(settings, owner_id=owner1, team_id=team_id)
    _add_root(mgr1, task_id)
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    with pytest.raises(RuntimeError, match="archive offline"):
        mgr1.fail_task(task_id, "pg boom", _utc(0))

    # owner2 adopts owner1's snapshot, updates archive_id to owner2::task_id, writes completed_tasks, crashes before remove_task.
    mgr2 = _pg_manager(settings, owner_id=owner2, team_id=team_id)
    rows1 = mgr1.runtime_state_store.load_task_runtime_by_owner(owner1)
    assert len(rows1) == 1
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_snapshot_rows(rows1) is not None

    class _CrashBeforeRemove(BaseException):
        pass

    monkeypatch.setattr(
        mgr2,
        "remove_task",
        lambda _tid: (_ for _ in ()).throw(_CrashBeforeRemove("owner2 crashed")),
    )
    with pytest.raises(_CrashBeforeRemove):
        mgr2.finish_pending_terminalizations(now_ts=_utc(5), spaced_pass=False)

    # Verify owner2 persisted its updated archive_id before inserting into completed_tasks.
    rows2 = mgr2.runtime_state_store.load_task_runtime_by_owner(owner2)
    assert len(rows2) == 1
    snap2 = RuntimeSnapshotV3.model_validate_json(rows2[0].runtime_state_json)
    assert snap2.terminalization_records[task_id].archive_id == f"{owner2}::{task_id}"
    assert (
        mgr2.task_archive_repository.get_archived_task_by_archive_id(f"{owner2}::{task_id}")
        is not None
    )

    # Two distinct agents archiving the same task_id get two distinct archive_id rows on PostgreSQL.
    shared_tid = f"task_pg_shared_{suffix}"
    mgr_lead = _pg_manager(settings, owner_id=owner1, team_id=team_id)
    mgr_worker = _pg_manager(settings, owner_id=owner3, team_id=team_id)
    _add_root(mgr_lead, shared_tid)
    _add_root(mgr_worker, shared_tid)
    assert mgr_lead.cancel_task(shared_tid, "stop", _utc(10), review_objective=False) is True
    assert mgr_worker.cancel_task(shared_tid, "stop", _utc(11), review_objective=False) is True
    assert (
        mgr_lead.task_archive_repository.get_archived_task_by_archive_id(f"{owner1}::{shared_tid}")
        is not None
    )
    assert (
        mgr_worker.task_archive_repository.get_archived_task_by_archive_id(f"{owner3}::{shared_tid}")
        is not None
    )
