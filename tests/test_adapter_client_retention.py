"""Tests for adapter client ledger 7-day retention (D5 adapter client)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from assistant_gateway.adapter_host.client_state import AdapterHostClientStateStore
from assistant_gateway.adapter_host.runtime import AdapterHostRuntime, AdapterHostSettings
from storage.sqlite_connection import connect_sqlite

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _iso(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def test_adapter_client_ledger_prunes_completed_acknowledged_rows_over_7d_only(tmp_path: Path) -> None:
    db_path = tmp_path / "adapter_client.db"
    store = AdapterHostClientStateStore(db_path)

    with connect_sqlite(str(db_path)) as conn:
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_adapter_host_client_inbox_retention" in indexes
        assert "idx_adapter_host_client_deliveries_retention" in indexes

        # Inbox: accepted >7d pruned; pending >7d & recent accepted kept.
        conn.execute(
            "INSERT INTO adapter_host_client_inbox("
            "request_id, idempotency_key, plugin_id, adapter_instance_id, stream_position, "
            "payload_json, status, created_at_utc, updated_at_utc"
            ") VALUES "
            "('in_old_acc', 'k1', 'p1', 'a1', 1, '{}', 'accepted', ?, ?), "
            "('in_old_pend', 'k2', 'p1', 'a1', 2, '{}', 'pending', ?, ?), "
            "('in_new_acc', 'k3', 'p1', 'a1', 3, '{}', 'accepted', ?, ?)",
            (_iso(10), _iso(10), _iso(10), _iso(10), _iso(2), _iso(2)),
        )

        # Deliveries: terminal (delivered/failed/outcome_unknown) + completion_acknowledged=1 >7d pruned;
        # received, delivering, unacknowledged (completion_acknowledged=0), and recent kept.
        conn.execute(
            "INSERT INTO adapter_host_client_deliveries("
            "event_id, plugin_id, adapter_instance_id, stream_position, payload_json, status, outcome, "
            "receipt_acknowledged, completion_acknowledged, created_at_utc, updated_at_utc"
            ") VALUES "
            "('d_old_deliv_ack', 'p1', 'a1', 1, '{}', 'delivered', 'delivered', 1, 1, ?, ?), "
            "('d_old_fail_ack', 'p1', 'a1', 2, '{}', 'failed', 'failed', 1, 1, ?, ?), "
            "('d_old_unk_ack', 'p1', 'a1', 3, '{}', 'outcome_unknown', 'outcome_unknown', 1, 1, ?, ?), "
            "('d_old_unack', 'p1', 'a1', 4, '{}', 'delivered', 'delivered', 1, 0, ?, ?), "
            "('d_old_recv', 'p1', 'a1', 5, '{}', 'received', NULL, 1, 0, ?, ?), "
            "('d_old_delivg', 'p1', 'a1', 6, '{}', 'delivering', NULL, 1, 0, ?, ?), "
            "('d_new_ack', 'p1', 'a1', 7, '{}', 'delivered', 'delivered', 1, 1, ?, ?)",
            (
                _iso(10), _iso(10),
                _iso(10), _iso(10),
                _iso(10), _iso(10),
                _iso(10), _iso(10),
                _iso(10), _iso(10),
                _iso(10), _iso(10),
                _iso(2), _iso(2),
            ),
        )
        conn.commit()

    inbox_deleted, deliveries_deleted = store.prune_completed(now=NOW)
    assert (inbox_deleted, deliveries_deleted) == (1, 3)

    with connect_sqlite(str(db_path)) as conn:
        assert {r[0] for r in conn.execute("SELECT request_id FROM adapter_host_client_inbox").fetchall()} == {
            "in_old_pend",
            "in_new_acc",
        }
        assert {r[0] for r in conn.execute("SELECT event_id FROM adapter_host_client_deliveries").fetchall()} == {
            "d_old_unack",
            "d_old_recv",
            "d_old_delivg",
            "d_new_ack",
        }


@pytest.mark.asyncio
async def test_adapter_host_runtime_prunes_ledger_on_start_and_cancels_daily_task_on_stop(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "adapter_runtime.db"
    store = AdapterHostClientStateStore(db_path)
    ancient = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO adapter_host_client_inbox("
            "request_id, idempotency_key, plugin_id, adapter_instance_id, stream_position, "
            "payload_json, status, created_at_utc, updated_at_utc"
            ") VALUES ('in_ancient', 'k1', 'p1', 'a1', 1, '{}', 'accepted', ?, ?)",
            (ancient, ancient),
        )
        conn.commit()

    fake_client = AsyncMock()
    runtime = AdapterHostRuntime(
        client=fake_client,
        state=store,
        settings=AdapterHostSettings(),
        adapters=(),
    )
    await runtime.start()
    try:
        assert runtime._retention_task is not None and not runtime._retention_task.done()
        with connect_sqlite(str(db_path)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM adapter_host_client_inbox").fetchone()[0] == 0
    finally:
        await runtime.stop()
    assert runtime._retention_task is None
