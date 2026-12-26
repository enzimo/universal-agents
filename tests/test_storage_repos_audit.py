"""Targeted regression tests for storage repository audit findings.

Covers:
1. Cross-tenant scoping in ``AccessRepository.forget_person_records`` (request, claim,
   decision recovery, notice, and multi-team notice-read isolation).
2. PostgreSQL ``FOR UPDATE`` conversation-thread locking in
   ``HistoryCleanupRepository.delete_manager_records`` (fixing dead
   ``dialect.name == "postgres"`` check and batching lock queries).
3. Single-transaction atomic read-modify-write in ``AfterActionReportRepository``
   and ``WorkerPoolRepository.record_incident``.
4. Corrupt JSON and zero-matching-column handling in ``PersonDepartureRepository``
   (``restore_person_records``, ``_restore_row``, and ``held_artifact_paths``).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestKind,
    AccessRequestV1,
    GrantLifetime,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.enums import (
    AfterActionReportReviewBatchStatus,
    AfterActionReportReviewStatus,
)
from custom_messages.records.reviews import (
    AfterActionReportReviewBatchRecord,
    AfterActionReportReviewRecord,
)
from storage import resolve_storage_settings
from storage.access_repository import AccessRepository
from storage.after_action_report_repository import SqliteAfterActionReportRepository
from storage.conversation_repository import SqliteConversationRepository
from storage.history_cleanup_repository import (
    ConversationSelectionV1,
    HistoryCleanupPlanV1,
    HistoryCleanupRepository,
    OrderStatus,
)
from storage.person_departure_repository import PersonDepartureRepository
from storage.sql_dialect import POSTGRES
from storage.worker_pool_repository import INCIDENT_CAPACITY, WorkerPoolRepository

NOW = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)


def _sqlite_settings(tmp_path: Path, name: str = "audit.db"):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


# ---------------------------------------------------------------------------
# 1. AccessRepository.forget_person_records cross-tenant isolation
# ---------------------------------------------------------------------------


def _make_access_request(team_id: str, request_id: str, person_id: str) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=team_id,
        kind=AccessRequestKind.ACCESS,
        requester_agent_id=f"agent_{team_id}",
        requester_agent_type="ResearchWorker",
        person_id=person_id,
        subject=SubjectRefV1(kind=SubjectKind.USER, id=person_id),
        target=TargetRefV1(kind=TargetKind.TOOL, id="web_search"),
        level=AccessLevel.READ,
        lifetime=GrantLifetime.TASK,
        reason="audit test",
        task_id=f"task_{request_id}",
        created_at_utc=NOW,
    )


def _make_notice(
    team_id: str,
    notice_id: str,
    *,
    recipient_person_id: str | None = None,
    recipient_roles: tuple[str, ...] = (),
) -> AccessNoticeV1:
    return AccessNoticeV1(
        notice_id=notice_id,
        team_id=team_id,
        kind=AccessNoticeKind.SHARED,
        recipient_person_id=recipient_person_id,
        recipient_roles=recipient_roles,
        title=f"Notice {notice_id}",
        summary=f"Summary {notice_id}",
        created_at_utc=NOW,
    )


def test_access_forget_person_records_does_not_leak_across_teams(tmp_path: Path) -> None:
    settings = _sqlite_settings(tmp_path, "access.db")
    repo = AccessRepository(settings)
    person_id = "usr_shared"

    req_a = _make_access_request("team_a", "req_a", person_id)
    req_b = _make_access_request("team_b", "req_b", person_id)
    repo.create_request(req_a)
    repo.create_request(req_b)

    # Seed active claims and decision recovery rows for both teams.
    with sqlite3.connect(str(tmp_path / "access.db")) as raw:
        for team_id, req_id, claim_id in (
            ("team_a", "req_a", "claim_a"),
            ("team_b", "req_b", "claim_b"),
        ):
            raw.execute(
                "INSERT INTO access_request_claims(request_id, team_id, claim_id, claimed_at, claimed_until) "
                "VALUES (?, ?, ?, ?, ?)",
                (req_id, team_id, claim_id, NOW.isoformat(), (NOW + timedelta(minutes=5)).isoformat()),
            )
            raw.execute(
                "INSERT INTO access_decision_recoveries(claim_id, request_id, team_id, finished_json, effects_json, recover_after) "
                "VALUES (?, ?, ?, '{}', '{}', ?)",
                (claim_id, req_id, team_id, (NOW + timedelta(minutes=5)).isoformat()),
            )
        raw.commit()

    # Personal and role-visible notices in both teams, all marked read by person_id.
    repo.create_notice(_make_notice("team_a", "notice_a_personal", recipient_person_id=person_id))
    repo.create_notice(_make_notice("team_a", "notice_a_role", recipient_roles=("admin",)))
    repo.create_notice(_make_notice("team_b", "notice_b_personal", recipient_person_id=person_id))
    repo.create_notice(_make_notice("team_b", "notice_b_role", recipient_roles=("admin",)))
    assert repo.mark_notices_read("team_a", person_id=person_id, roles=("admin",), notice_ids=None, at=NOW) == 2
    assert repo.mark_notices_read("team_b", person_id=person_id, roles=("admin",), notice_ids=None, at=NOW) == 2

    # Deliberately pass both req_a and req_b while forgetting person_id from team_a only.
    deleted_requests, deleted_notices, _ = repo.forget_person_records(
        "team_a", person_id, request_ids=["req_a", "req_b"]
    )
    assert deleted_requests == 1
    assert deleted_notices == 1

    # team_a request, claim, recovery, personal notice, and role-notice read receipt are gone.
    assert repo.get_request("req_a") is None
    with sqlite3.connect(str(tmp_path / "access.db")) as raw:
        assert raw.execute("SELECT COUNT(*) FROM access_request_claims WHERE request_id='req_a'").fetchone()[0] == 0
        assert (
            raw.execute("SELECT COUNT(*) FROM access_decision_recoveries WHERE request_id='req_a'").fetchone()[0] == 0
        )
        assert (
            raw.execute(
                "SELECT COUNT(*) FROM access_notice_reads WHERE person_id=? AND notice_id='notice_a_role'",
                (person_id,),
            ).fetchone()[0]
            == 0
        )
        # team_b claim and recovery remain untouched.
        assert raw.execute("SELECT COUNT(*) FROM access_request_claims WHERE request_id='req_b'").fetchone()[0] == 1
        assert (
            raw.execute("SELECT COUNT(*) FROM access_decision_recoveries WHERE request_id='req_b'").fetchone()[0] == 1
        )

    assert repo.get_request("req_b") is not None
    # team_b notices and person_id's read receipts for team_b remain intact (both still read).
    team_b_notices = repo.notices_for("team_b", person_id=person_id, roles=("admin",))
    assert {notice.notice_id: read for notice, read in team_b_notices} == {
        "notice_b_personal": True,
        "notice_b_role": True,
    }


# ---------------------------------------------------------------------------
# 2. HistoryCleanupRepository PostgreSQL FOR UPDATE locking
# ---------------------------------------------------------------------------


class _RecordingResult:
    def __init__(self, rows: list[Any], rowcount: int = 0) -> None:
        self._rows = rows
        self.rowcount = rowcount

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _RecordingPostgresConn:
    """Minimal Postgres-like connection recording SQL statements and parameters."""

    def __init__(self, order_row: dict[str, Any]) -> None:
        self.dialect = POSTGRES
        self.order_row = order_row
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self.began_write = False
        self.committed = False

    def __enter__(self) -> "_RecordingPostgresConn":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def begin_write(self) -> None:
        self.began_write = True

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        return None

    def execute(self, sql: str, params: Any = ()) -> _RecordingResult:
        param_tuple = tuple(params) if params is not None else ()
        self.queries.append((sql, param_tuple))
        if "FROM pg_catalog.pg_class" in sql:
            table_name = param_tuple[0]
            if table_name in {"conversation_threads", "conversation_task_links"}:
                return _RecordingResult([(1,)])
            return _RecordingResult([])
        if "FROM history_cleanup_orders WHERE order_id=" in sql:
            return _RecordingResult([self.order_row])
        if "FROM conversation_threads WHERE conversation_id IN" in sql:
            return _RecordingResult([(cid,) for cid in param_tuple])
        return _RecordingResult([])


def test_history_cleanup_postgres_locks_conversation_threads_for_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = object.__new__(HistoryCleanupRepository)
    repo.dialect = POSTGRES
    fake_conn = _RecordingPostgresConn(
        {"status": OrderStatus.DELETING.value, "manager_result_json": "{}"}
    )
    monkeypatch.setattr(repo, "_connect", lambda: fake_conn)
    monkeypatch.setattr("storage.history_cleanup_repository._BATCH", 2)

    plan = HistoryCleanupPlanV1(
        order_id="ord_pg_lock",
        team_id="team_a",
        person_id="usr_1",
        actor_agent_id="lead_1",
        actor_agent_type="TeamLead",
        source_task_id="task_root",
        authority_mode="person_approval",
        what="conversations",
        created_at=NOW.isoformat(),
        expires_at=(NOW + timedelta(hours=1)).isoformat(),
        selected_at=NOW.isoformat(),
        conversations=(
            ConversationSelectionV1(
                conversation_id="conv_c",
                through_turn_index=1,
                whole=True,
                turns=1,
                first_at=NOW.isoformat(),
                last_at=NOW.isoformat(),
            ),
            ConversationSelectionV1(
                conversation_id="conv_a",
                through_turn_index=1,
                whole=True,
                turns=1,
                first_at=NOW.isoformat(),
                last_at=NOW.isoformat(),
            ),
            ConversationSelectionV1(
                conversation_id="conv_b",
                through_turn_index=1,
                whole=True,
                turns=1,
                first_at=NOW.isoformat(),
                last_at=NOW.isoformat(),
            ),
        ),
    )

    repo.delete_manager_records(plan, task_ids=[], turn_task_ids=[])

    lock_queries = [
        (sql, params)
        for sql, params in fake_conn.queries
        if "SELECT conversation_id FROM conversation_threads" in sql
        and "ORDER BY conversation_id ASC FOR UPDATE" in sql
    ]
    # Must execute batched ascending FOR UPDATE locks (previously skipped because POSTGRES.name == "Postgres").
    assert len(lock_queries) == 2
    assert lock_queries[0][1] == ("conv_a", "conv_b")
    assert lock_queries[1][1] == ("conv_c",)
    assert fake_conn.began_write
    assert fake_conn.committed


# ---------------------------------------------------------------------------
# 3. AfterActionReportRepository & WorkerPoolRepository atomic transactions
# ---------------------------------------------------------------------------


def _make_aar_batch(
    batch_id: str = "batch_1",
    status: AfterActionReportReviewBatchStatus = AfterActionReportReviewBatchStatus.OPEN,
) -> AfterActionReportReviewBatchRecord:
    return AfterActionReportReviewBatchRecord(
        batch_id=batch_id,
        owner_agent_id="mgr_1",
        owner_agent_name="Lead",
        team_id="team_a",
        owner_named_agent_type="TeamLead",
        parent_task_id="task_parent",
        person_id="usr_1",
        identity_verified=True,
        status=status,
        opened_at=NOW.isoformat(),
        accept_until=(NOW + timedelta(minutes=10)).isoformat(),
        scheduled_review_at=(NOW + timedelta(minutes=15)).isoformat(),
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )


def _make_aar_review(
    review_id: str,
    report_id: str,
    *,
    batch_id: str = "batch_1",
    person_id: str | None = "usr_1",
    identity_verified: bool = True,
) -> AfterActionReportReviewRecord:
    return AfterActionReportReviewRecord(
        review_id=review_id,
        report_id=report_id,
        batch_id=batch_id,
        owner_agent_id="mgr_1",
        owner_agent_name="Lead",
        team_id="team_a",
        owner_named_agent_type="TeamLead",
        source_task_id=f"src_{review_id}",
        parent_task_id="task_parent",
        source_agent_id="worker_1",
        source_agent_name="Worker",
        source_named_agent_type="ResearchWorker",
        person_id=person_id,
        identity_verified=identity_verified,
        summary="summary",
        status=AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        created_at=NOW.isoformat(),
        updated_at=NOW.isoformat(),
    )


def test_aar_repository_mutations_use_single_write_transaction_and_rollback_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = SqliteAfterActionReportRepository(str(tmp_path / "aar.db"))
    repo.upsert_batch(_make_aar_batch())
    repo.upsert_review(_make_aar_review("rev_1", "rep_1", identity_verified=True))
    repo.upsert_review(_make_aar_review("rev_u1", "rep_u1", person_id=None, identity_verified=False))
    repo.upsert_review(_make_aar_review("rev_u2", "rep_u2", person_id=None, identity_verified=False))

    connect_calls = 0
    real_connect = repo._connect

    def counting_connect() -> Any:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect()

    monkeypatch.setattr(repo, "_connect", counting_connect)

    # Each read-modify-write method must open exactly one connection.
    for action in (
        lambda: repo.mark_batch_scheduled(
            "batch_1",
            owner_agent_id="mgr_1",
            scheduled_message_id="sched_1",
            scheduled_review_task_id="task_rev",
            updated_at=NOW.isoformat(),
        ),
        lambda: repo.claim_batch_for_finalizing("batch_1", owner_agent_id="mgr_1", updated_at=NOW.isoformat()),
        lambda: repo.close_batch(
            "batch_1",
            owner_agent_id="mgr_1",
            final_history_entry_id="hist_1",
            report_count=1,
            stale_report_count=0,
            closed_at=NOW.isoformat(),
        ),
        lambda: repo.claim_batch_for_finalizing("batch_1", owner_agent_id="mgr_1", updated_at=NOW.isoformat()),
        lambda: repo.resolve_review(
            "rev_1",
            owner_agent_id="mgr_1",
            person_id="usr_1",
            status=AfterActionReportReviewStatus.KEPT_IN_TASK_HISTORY,
            decision_summary="ok",
            review_rationale="looks good",
            resolution_history_entry_id="hist_2",
            reviewed_at=NOW.isoformat(),
        ),
        lambda: repo.upsert_review(_make_aar_review("rev_1_dup", "rep_1", identity_verified=True)),
    ):
        connect_calls = 0
        action()
        assert connect_calls == 1

    # Closed batch stays CLOSED after claim_batch_for_finalizing.
    batch = repo.get_batch("batch_1", owner_agent_id="mgr_1")
    assert batch is not None
    assert batch.status == AfterActionReportReviewBatchStatus.CLOSED

    # Verify ignore_unverified_pending_reviews is atomic: failure on the second write rolls back the first.
    writes_seen = 0
    real_write_in = repo._write_review_state_in

    def failing_on_second(conn: Any, record: AfterActionReportReviewRecord) -> None:
        nonlocal writes_seen
        writes_seen += 1
        if writes_seen == 2:
            raise RuntimeError("simulated mid-batch failure")
        real_write_in(conn, record)

    monkeypatch.setattr(repo, "_write_review_state_in", failing_on_second)
    with pytest.raises(RuntimeError, match="simulated mid-batch failure"):
        repo.ignore_unverified_pending_reviews(
            "batch_1",
            owner_agent_id="mgr_1",
            stale_reason="unverified",
            decision_summary="ignored",
            reviewed_at=NOW.isoformat(),
        )

    # Both unverified reviews must still be PENDING because the transaction rolled back.
    statuses = {
        r.review_id: r.status
        for r in repo.list_reviews_for_batch("batch_1", owner_agent_id="mgr_1")
        if not r.identity_verified
    }
    assert statuses == {
        "rev_u1": AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
        "rev_u2": AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW,
    }


def test_worker_pool_record_incident_is_single_transaction_and_locks_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = WorkerPoolRepository(_sqlite_settings(tmp_path, "pool.db"))
    connect_calls = 0
    real_connect = repo._connect

    def counting_connect() -> Any:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect()

    monkeypatch.setattr(repo, "_connect", counting_connect)

    first, created_1 = repo.record_incident(
        team_id="team_a",
        agent_type="ResearchWorker",
        kind=INCIDENT_CAPACITY,
        details={"count": 1},
        now=NOW,
    )
    assert created_1 is True
    assert connect_calls == 1

    connect_calls = 0
    second, created_2 = repo.record_incident(
        team_id="team_a",
        agent_type="ResearchWorker",
        kind=INCIDENT_CAPACITY,
        details={"count": 2},
        now=NOW + timedelta(seconds=5),
    )
    assert created_2 is False
    assert second.incident_id == first.incident_id
    assert connect_calls == 1
    assert len(repo.list_open_incidents("team_a")) == 1

    # Verify PostgreSQL path acquires transaction advisory lock and reads FOR UPDATE inside one tx.
    pg_repo = object.__new__(WorkerPoolRepository)
    pg_repo.dialect = POSTGRES
    recorded_sql: list[tuple[str, tuple[Any, ...]]] = []

    class _FakePgConn:
        dialect = POSTGRES

        def __enter__(self) -> "_FakePgConn":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def begin_write(self) -> None:
            return None

        def commit(self) -> None:
            return None

        def execute(self, sql: str, params: Any = ()) -> _RecordingResult:
            recorded_sql.append((sql, tuple(params) if params is not None else ()))
            return _RecordingResult([])

    monkeypatch.setattr(pg_repo, "_connect", lambda: _FakePgConn())
    pg_repo.record_incident(
        team_id="team_a",
        agent_type="ResearchWorker",
        kind=INCIDENT_CAPACITY,
        details={"count": 1},
        now=NOW,
    )
    assert any("pg_advisory_xact_lock" in sql for sql, _ in recorded_sql)
    assert any("FROM worker_pool_incidents" in sql and "FOR UPDATE" in sql for sql, _ in recorded_sql)


# ---------------------------------------------------------------------------
# 4. PersonDepartureRepository corrupt JSON and empty-column handling
# ---------------------------------------------------------------------------


def test_person_departure_survives_corrupt_json_and_zero_matching_columns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _sqlite_settings(tmp_path, "departure.db")
    conv_repo = SqliteConversationRepository(
        str(tmp_path / "departure.db"), artifacts_dir=str(tmp_path / "artifacts")
    )
    conv_repo.ensure_thread(
        conversation_id="conv_valid",
        team_id="team_a",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="task_1",
        subject_preview="hello",
        owner_canonical_user_id="usr_alice",
    )

    dep_repo = PersonDepartureRepository(settings)
    moved = dep_repo.hold_person_records("team_a", "usr_alice", at=NOW)
    assert moved >= 1

    # Inject corrupt JSON, non-dict JSON, a zero-matching-column dict, and corrupt artifact rows.
    with sqlite3.connect(str(tmp_path / "departure.db")) as raw:
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("held_corrupt_json", "team_a", "usr_alice", 100, "conversation_threads", "{not valid json", NOW.isoformat()),
        )
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("held_non_dict", "team_a", "usr_alice", 101, "conversation_threads", "[1, 2, 3]", NOW.isoformat()),
        )
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held_no_known_cols",
                "team_a",
                "usr_alice",
                102,
                "conversation_threads",
                json.dumps({"totally_obsolete_column": "old_value"}),
                NOW.isoformat(),
            ),
        )
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held_art_valid",
                "team_a",
                "usr_alice",
                103,
                "conversation_artifacts",
                json.dumps({"storage_path": "/tmp/valid_artifact.txt"}),
                NOW.isoformat(),
            ),
        )
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held_art_corrupt",
                "team_a",
                "usr_alice",
                104,
                "conversation_artifacts",
                "{broken",
                NOW.isoformat(),
            ),
        )
        raw.execute(
            "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "held_art_list",
                "team_a",
                "usr_alice",
                105,
                "conversation_artifacts",
                "[]",
                NOW.isoformat(),
            ),
        )
        raw.commit()

    caplog.set_level(logging.WARNING)
    paths = dep_repo.held_artifact_paths("team_a", "usr_alice")
    assert paths == ["/tmp/valid_artifact.txt"]
    assert "person_held_artifact_row_unreadable" in caplog.text

    caplog.clear()
    restored = dep_repo.restore_person_records("team_a", "usr_alice")
    assert restored >= 1
    assert conv_repo.get_thread("conv_valid") is not None
    assert "person_held_row_unreadable" in caplog.text
    assert "person_held_row_no_known_columns" in caplog.text

    # Corrupt/non-dict held rows are preserved (not silently dropped), while valid rows were consumed.
    with sqlite3.connect(str(tmp_path / "departure.db")) as raw:
        remaining = {
            row[0]
            for row in raw.execute(
                "SELECT held_row_id FROM person_held_rows WHERE team_id='team_a' AND person_id='usr_alice'"
            ).fetchall()
        }
    assert {"held_corrupt_json", "held_non_dict", "held_art_corrupt", "held_art_list"} <= remaining
    assert "held_no_known_cols" not in remaining
