"""Tests for gateway database row retention (D3 gateway + D5 gateway).

Covers all 9 gateway retention rules, C05 held-guidance active request guard,
preservation of gateway_transcript_messages / gateway_requests / active tokens /
unsent tool setups, UploadRetention integration, and read-only cross-process grace.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from assistant_gateway.upload_retention import GatewayRowRetentionConfig, UploadRetention
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_retention import build_gateway_retention_handlers
from storage.gateway_state_repository import create_gateway_state_repository
from storage.retention_rules import RetentionProcess, RetentionSettingGroup, rules_for_owner
from storage.retention_runner import (
    ROW_RETENTION_GRACE_DAYS,
    read_row_retention_run_record,
    run_retention_pass,
)
from storage.sqlite_connection import connect_sqlite

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _iso(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def _future_iso(days_ahead: int) -> str:
    return (NOW + timedelta(days=days_ahead)).isoformat()


def _seed_gateway_db(db_path: Path) -> StorageSettings:
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    create_gateway_state_repository(settings)

    with connect_sqlite(str(db_path)) as conn:
        # Verify new retention indexes exist.
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_gateway_user_events_created" in indexes
        assert "idx_gateway_deliveries_status_delivered" in indexes
        assert "idx_gateway_questions_status_closed" in indexes
        assert "idx_gateway_user_web_tokens_status_exp" in indexes

        # Human transcripts & requests (NEVER pruned!).
        conn.execute(
            "INSERT INTO gateway_transcript_messages("
            "schema_version, message_id, session_key, owner_canonical_user_id, channel_name, chat_id, "
            "session_sequence, event_sequence, role, content, message_type, message_level, "
            "source_kind, source_id, idempotency_key, delivery_status, created_at_utc"
            ") VALUES (1, 'msg_ancient', 'sess_1', 'u1', 'web', 'chat_1', 1, 1, 'user', "
            "'hello from last year', 'chat', 'info', 'user', 'src_1', 'idem_1', 'delivered', ?)",
            (_iso(400),),
        )
        conn.execute(
            "INSERT INTO gateway_requests("
            "correlation_id, session_key, request_kind, request_text, created_at, status, run_state"
            ") VALUES "
            "('req_running', 'sess_1', 'interactive', 'active', ?, 'accepted', 'running'), "
            "('req_legacy_wait', 'sess_1', 'interactive', 'legacy', ?, 'waiting_for_credential', NULL), "
            "('req_finished', 'sess_1', 'interactive', 'done', ?, 'completed', 'finished')",
            (_iso(120), _iso(120), _iso(120)),
        )

        # 1. gateway_user_events (90d)
        conn.execute(
            "INSERT INTO gateway_user_events(event_id, event_type, canonical_user_id, created_at_utc) "
            "VALUES ('ue_old', 'login', 'u1', ?), ('ue_new', 'login', 'u1', ?)",
            (_iso(120), _iso(10)),
        )

        # 2. gateway_deliveries (delivered >30d pruned; pending & recent delivered kept)
        conn.execute(
            "INSERT INTO gateway_deliveries("
            "delivery_id, session_key, origin_kind, payload_json, rendered_text, available_after, "
            "status, created_at, delivered_at"
            ") VALUES "
            "('del_old_done', 's1', 'reply', '{}', 'ok', ?, 'delivered', ?, ?), "
            "('del_old_pend', 's1', 'reply', '{}', 'ok', ?, 'pending', ?, NULL), "
            "('del_new_done', 's1', 'reply', '{}', 'ok', ?, 'delivered', ?, ?)",
            (_iso(45), _iso(45), _iso(45), _iso(45), _iso(45), _iso(5), _iso(5), _iso(5)),
        )

        # 3. gateway_questions (closed >90d pruned; open & recent closed kept)
        conn.execute(
            "INSERT INTO gateway_questions("
            "task_query_id, session_key, correlation_id, query_text, created_at, queued_at, status, closed_at"
            ") VALUES "
            "('q_old_closed', 's1', 'c1', '?', ?, ?, 'answered', ?), "
            "('q_old_open', 's1', 'c2', '?', ?, ?, 'open', NULL), "
            "('q_new_closed', 's1', 'c3', '?', ?, ?, 'answered', ?)",
            (_iso(100), _iso(100), _iso(95), _iso(100), _iso(100), _iso(10), _iso(10), _iso(5)),
        )

        # 4. gateway_held_guidance (C05: guard run_state='running' AND legacy active statuses)
        conn.execute(
            "INSERT INTO gateway_held_guidance("
            "correlation_id, target_correlation_id, session_key, steering_json, created_at"
            ") VALUES "
            "('hg_old_done', 'req_finished', 'sess_1', '{}', ?), "
            "('hg_old_orphan', 'req_missing', 'sess_1', '{}', ?), "
            "('hg_old_running', 'req_running', 'sess_1', '{}', ?), "
            "('hg_old_legacy', 'req_legacy_wait', 'sess_1', '{}', ?), "
            "('hg_recent', 'req_finished', 'sess_1', '{}', ?)",
            (_iso(100), _iso(100), _iso(100), _iso(100), _iso(10)),
        )

        # 5. gateway_tool_setups (keep waiting and result_state='unsent')
        conn.execute(
            "INSERT INTO gateway_tool_setups("
            "setup_request_id, parent_task_id, person_id, tool_id, kind, owner_kind, session_key, "
            "correlation_id, status, created_at, finished_at, result_state"
            ") VALUES "
            "('ts_old_sent', 'p1', 'u1', 'cli:g', 'sign_in', 'person', 's1', 'c1', 'completed', ?, ?, 'sent'), "
            "('ts_old_unsent', 'p2', 'u1', 'cli:g', 'sign_in', 'person', 's1', 'c2', 'completed', ?, ?, 'unsent'), "
            "('ts_old_wait', 'p3', 'u1', 'cli:g', 'sign_in', 'person', 's1', 'c3', 'waiting', ?, NULL, NULL)",
            (_iso(120), _iso(110), _iso(120), _iso(110), _iso(120)),
        )

        # 6. gateway_credential_collections (expired >90d pruned)
        conn.execute(
            "INSERT INTO gateway_credential_collections("
            "credential_request_id, broker_session_id, person_id, session_key, correlation_id, "
            "service_name, credential_key, flow, continue_task, expires_at_utc"
            ") VALUES "
            "('cc_old', 'bs1', 'u1', 's1', 'c1', 'svc', 'k', 'api', 1, ?), "
            "('cc_new', 'bs2', 'u1', 's1', 'c2', 'svc', 'k', 'api', 1, ?)",
            (_iso(100), _iso(5)),
        )

        # 7. gateway_user_link_codes (used/expired >30d pruned; unexpired unused kept)
        conn.execute(
            "INSERT INTO gateway_user_link_codes("
            "link_code_hash, canonical_user_id, expires_at_utc, consumed_at_utc, created_at_utc"
            ") VALUES "
            "('lc_old_exp', 'u1', ?, NULL, ?), "
            "('lc_old_used', 'u1', ?, ?, ?), "
            "('lc_future', 'u1', ?, NULL, ?)",
            (_iso(40), _iso(41), _future_iso(10), _iso(40), _iso(41), _future_iso(10), _iso(1)),
        )

        # 8. gateway_user_web_invites (used/expired >30d pruned; unexpired unused kept)
        conn.execute(
            "INSERT INTO gateway_user_web_invites("
            "invite_id, invite_hash, canonical_user_id, created_at_utc, expires_at_utc, consumed_at_utc, created_by_canonical_user_id"
            ") VALUES "
            "('inv_old_exp', 'h1', 'u1', ?, ?, NULL, 'admin'), "
            "('inv_old_used', 'h2', 'u1', ?, ?, ?, 'admin'), "
            "('inv_future', 'h3', 'u1', ?, ?, NULL, 'admin')",
            (_iso(41), _iso(40), _iso(41), _future_iso(10), _iso(40), _iso(1), _future_iso(10)),
        )

        # 9. gateway_user_web_tokens (revoked/expired >90d pruned; active unexpired & active no-expiry kept)
        conn.execute(
            "INSERT INTO gateway_user_web_tokens("
            "token_id, token_hash, canonical_user_id, status, created_at_utc, last_used_at_utc, expires_at_utc"
            ") VALUES "
            "('tok_old_revoked', 'th1', 'u1', 'revoked', ?, ?, NULL), "
            "('tok_old_expired', 'th2', 'u1', 'active', ?, ?, ?), "
            "('tok_active_never_exp', 'th3', 'u1', 'active', ?, ?, NULL), "
            "('tok_active_future', 'th4', 'u1', 'active', ?, ?, ?)",
            (
                _iso(200), _iso(120),
                _iso(200), _iso(120), _iso(100),
                _iso(300), _iso(200),
                _iso(200), _iso(10), _future_iso(30),
            ),
        )
        conn.commit()
    return settings


def test_gateway_retention_rules_prune_expected_rows_and_preserve_transcripts_and_active_state(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gateway.db"
    settings = _seed_gateway_db(db_path)

    res = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=rules_for_owner(RetentionProcess.GATEWAY),
        handlers=build_gateway_retention_handlers(settings),
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=tmp_path / "state" / "retention_run_gateway.json",
        dry_run_override=False,
        sqlite_db_path=str(db_path),
        now=NOW,
    )
    assert res.succeeded is True
    by_id = {o.rule_id: o.rows for o in res.outcomes}
    assert by_id == {
        "gateway_user_events": 1,
        "gateway_deliveries_delivered": 1,
        "gateway_questions_closed": 1,
        "gateway_held_guidance_stale": 2,
        "gateway_tool_setups_finished": 1,
        "gateway_credential_collections_expired": 1,
        "gateway_user_link_codes_expired": 2,
        "gateway_user_web_invites_expired": 2,
        "gateway_user_web_tokens_inactive": 2,
    }

    with connect_sqlite(str(db_path)) as conn:
        # Transcripts and requests are NEVER touched.
        assert conn.execute("SELECT COUNT(*) FROM gateway_transcript_messages").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM gateway_requests").fetchone()[0] == 3
        assert {r[0] for r in conn.execute("SELECT event_id FROM gateway_user_events").fetchall()} == {"ue_new"}
        assert {r[0] for r in conn.execute("SELECT delivery_id FROM gateway_deliveries").fetchall()} == {
            "del_old_pend",
            "del_new_done",
        }
        assert {r[0] for r in conn.execute("SELECT task_query_id FROM gateway_questions").fetchall()} == {
            "q_old_open",
            "q_new_closed",
        }
        assert {r[0] for r in conn.execute("SELECT correlation_id FROM gateway_held_guidance").fetchall()} == {
            "hg_old_running",
            "hg_old_legacy",
            "hg_recent",
        }
        assert {r[0] for r in conn.execute("SELECT setup_request_id FROM gateway_tool_setups").fetchall()} == {
            "ts_old_unsent",
            "ts_old_wait",
        }
        assert {r[0] for r in conn.execute("SELECT credential_request_id FROM gateway_credential_collections").fetchall()} == {
            "cc_new"
        }
        assert {r[0] for r in conn.execute("SELECT link_code_hash FROM gateway_user_link_codes").fetchall()} == {
            "lc_future"
        }
        assert {r[0] for r in conn.execute("SELECT invite_id FROM gateway_user_web_invites").fetchall()} == {
            "inv_future"
        }
        assert {r[0] for r in conn.execute("SELECT token_id FROM gateway_user_web_tokens").fetchall()} == {
            "tok_active_never_exp",
            "tok_active_future",
        }


@pytest.mark.asyncio
async def test_upload_retention_runs_gateway_db_retention_with_readonly_manager_grace(tmp_path: Path) -> None:
    db_path = tmp_path / "gateway.db"
    settings = _seed_gateway_db(db_path)
    state_dir = tmp_path / "state"
    gw_record = state_dir / "retention_run_gateway.json"
    mgr_record = state_dir / "retention_run_manager.json"

    class _NoUploads:
        def delete_uploads_created_before(self, cutoff: str, *, uploads_dir: str, limit: int) -> tuple[str, ...]:
            return ()

    retention = UploadRetention(
        records=_NoUploads(),
        uploads_dir=tmp_path / "uploads",
        retention_days=0,
        row_retention=GatewayRowRetentionConfig(
            storage_settings=settings,
            record_path=gw_record,
            grace_state_path=mgr_record,
            audit_history_days=90,
        ),
    )

    # Before manager has written its grace anchor, gateway stays in count-only dry run.
    retention.ensure_row_retention_record(now=NOW)
    assert gw_record.is_file()
    first = await retention.run_gateway_row_retention(now=NOW)
    assert first is not None and first.dry_run is True
    assert not mgr_record.exists()

    # Anchor manager at NOW; after 3 full days gateway prunes expired rows.
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(),
        handlers={},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=mgr_record,
        notify_grace=lambda _r: None,
        now=NOW,
    )
    after_grace = await retention.run_gateway_row_retention(
        now=NOW + timedelta(days=ROW_RETENTION_GRACE_DAYS, seconds=5)
    )
    assert after_grace is not None and after_grace.dry_run is False and after_grace.total_rows == 13
    saved = read_row_retention_run_record(gw_record)
    assert saved["last_success_at"] is not None


def test_f14_audit_history_days_zero_keeps_gateway_user_events_forever(tmp_path: Path) -> None:
    """F14: audit_history_days=0 skips gateway_user_events and leaves old rows untouched."""
    db_path = tmp_path / "gw_zero.db"
    settings = _seed_gateway_db(db_path)
    rules = [r for r in rules_for_owner(RetentionProcess.GATEWAY) if r.rule_id == "gateway_user_events"]
    res = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=rules,
        handlers=build_gateway_retention_handlers(settings),
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 0},
        dry_run_override=False,
        now=NOW,
    )
    assert res.succeeded is True
    assert len(res.outcomes) == 1
    assert res.outcomes[0].skipped is True
    assert res.outcomes[0].rows == 0
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM gateway_user_events").fetchone()[0] == 2
