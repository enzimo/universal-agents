"""Phase 4 Step 8 CP1 tests: coordination storage, in-place upgrade, indexes, and scale.

Runs deterministic checks on SQLite (verifying ``synchronous=FULL``) and against
a real PostgreSQL 19 server when ``LIVE_TEST_POSTGRES_DSN`` is set.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from custom_messages.enums import ChangeRecordKind, ChangeRefusal, ObjectiveStatus
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger_schema import (
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TABLE,
    CHANGE_REQUESTS_TITLE_COLUMN,
    RequestState,
    ensure_ledger_tables,
)
from storage.change_ledger import (
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    update_request_registry_metadata,
    work_writer,
)
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.coordination_repository import (
    ClaimState,
    COORDINATION_LOCKS_TABLE,
    CoordinationRepository,
    NoteState,
    PENDING_WAIT_ENDS_TABLE,
    RESOURCE_KEY_MAX_LEN,
    RESOURCE_KEY_PATTERN,
    RESOURCE_NOTES_TABLE,
    RequestKind,
    WORK_CLAIMS_TABLE,
    WORK_CLAIM_RESOURCES_TABLE,
    WORK_WAITS_TABLE,
    WaitState,
    ancestor_keys,
    check_live_claim_conflict,
    count_person_work,
    create_coordination_repository,
    find_overlapping_claims,
    find_overlapping_waits,
    format_storage_utc,
    insert_claim_tx,
    insert_wait_tx,
    is_file_key,
    is_folder_key,
    is_person_space_key,
    list_pending_wait_ends,
    list_resource_notes,
    lock_team_coordination,
    next_wait_seq,
    on_record_removed,
    person_scope_for_key,
    prefix_upper_bound,
    record_ref_to_resource_key,
    resource_relation,
    validate_resource_key,
)
from storage.postgres_connection import KNOWLEDGE_WRITE_LOCK_KEY, PINNED_MEMORY_WRITE_LOCK_KEY, connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import table_column_names

TEAM = "team_coord_cp1"
ALICE = "person_alice"
BOB = "person_bob"
NOW = datetime(2026, 12, 7, 18, 0, 0, tzinfo=timezone.utc)


def _sqlite_settings(tmp_path: Path, filename: str = "manager.db") -> StorageSettings:
    return StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / filename)),
    )


def _postgres_settings(dsn: str) -> StorageSettings:
    return StorageSettings(
        backend=STORAGE_BACKEND_POSTGRES,
        postgres=PostgresStorageSettings(dsn=dsn),
    )


def _sqlite_repo(tmp_path: Path) -> CoordinationRepository:
    return create_coordination_repository(_sqlite_settings(tmp_path))


def _insert_claim(
    conn: Any,
    dialect: Any,
    *,
    team_id: str,
    claim_id: str,
    request_id: str,
    root_task_id: str,
    person_id: str,
    resources: list[str],
    ends_at: datetime,
    reason: str = "editing",
    agent_id: str = "agent_1",
    task_id: str = "task_1",
    state: str = ClaimState.ACTIVE.value,
    created_at: datetime = NOW,
) -> None:
    p = dialect.bind
    conn.execute(
        f"""
        INSERT INTO {WORK_CLAIMS_TABLE} (
            team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
            reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, 0, {p}, '')
        """,
        (
            team_id,
            claim_id,
            request_id,
            root_task_id,
            person_id,
            agent_id,
            task_id,
            reason,
            json.dumps(resources),
            created_at.isoformat(),
            ends_at.isoformat(),
            state,
        ),
    )
    for key in resources:
        scope = person_scope_for_key(key, person_id) if is_person_space_key(key) else ""
        conn.execute(
            f"""
            INSERT INTO {WORK_CLAIM_RESOURCES_TABLE} (
                team_id, claim_id, resource_key, person_scope, request_id, state, ends_at_utc
            ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
            """,
            (team_id, claim_id, key, scope, request_id, state, ends_at.isoformat()),
        )


def _insert_note(
    conn: Any,
    dialect: Any,
    *,
    team_id: str,
    note_id: str,
    resource_key: str,
    request_id: str,
    root_task_id: str,
    person_id: str,
    text: str,
    written_at: datetime,
    expires_at: datetime | None = None,
    state: str = NoteState.ACTIVE.value,
) -> None:
    p = dialect.bind
    scope = person_scope_for_key(resource_key, person_id) if is_person_space_key(resource_key) else ""
    conn.execute(
        f"""
        INSERT INTO {RESOURCE_NOTES_TABLE} (
            team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
            agent_id, task_id, text, written_at_utc, expires_at_utc, state
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, 'agent_1', 'task_1', {p}, {p}, {p}, {p})
        """,
        (
            team_id,
            note_id,
            resource_key,
            scope,
            request_id,
            root_task_id,
            person_id,
            text,
            written_at.isoformat(),
            expires_at.isoformat() if expires_at is not None else "",
            state,
        ),
    )


def _insert_wait(
    conn: Any,
    dialect: Any,
    *,
    team_id: str,
    wait_id: str,
    seq: int,
    request_id: str,
    root_task_id: str,
    task_id: str,
    person_id: str,
    resource_key: str,
    ends_by: datetime,
    state: str = WaitState.WAITING.value,
) -> None:
    p = dialect.bind
    scope = person_scope_for_key(resource_key, person_id) if is_person_space_key(resource_key) else ""
    conn.execute(
        f"""
        INSERT INTO {WORK_WAITS_TABLE} (
            team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
            target_type, resource_key, person_scope, target_root_task_id, target_request_id,
            reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, 'agent_1', 'resource', {p}, {p}, '', '', 'waiting', {p}, {p}, {p}, '', '', '')
        """,
        (
            team_id,
            wait_id,
            seq,
            request_id,
            root_task_id,
            task_id,
            person_id,
            resource_key,
            scope,
            NOW.isoformat(),
            ends_by.isoformat(),
            state,
        ),
    )


def test_resource_key_grammar_relations_and_person_scope() -> None:
    assert is_folder_key(validate_resource_key("file:team/"))
    assert is_folder_key(validate_resource_key("file:team/reports/"))
    assert is_file_key(validate_resource_key("file:team/reports/q3.md"))
    assert ancestor_keys("file:team/reports/q3.md") == ("file:team/reports/", "file:team/")
    assert ancestor_keys("file:users/alice/docs/plan.md") == ("file:users/alice/docs/", "file:users/alice/")
    assert ancestor_keys("file:data/sales/2026/q1.csv") == ("file:data/sales/2026/", "file:data/sales/")
    assert ancestor_keys("file:team/") == ()
    assert ancestor_keys("record:schedule:sched_1") == ()

    upper = prefix_upper_bound("file:team/reports/")
    assert "file:team/reports/" < "file:team/reports/a.md" < upper
    assert not ("file:team/reports/" < "file:team/reports-2/a.md" < upper)
    assert not ("file:team/reports/" < "file:team/reports_2/a.md" < upper)
    assert not ("file:team/reports/" < "file:team/reports.txt" < upper)

    assert resource_relation("file:team/reports/q3.md", "file:team/reports/q3.md") == "exact"
    assert resource_relation("file:team/reports/q3.md", "file:team/reports/") == "above"
    assert resource_relation("file:team/reports/", "file:team/reports/q3.md") == "below"
    assert resource_relation("file:team/reports/", "file:team/other/q3.md") is None

    assert is_person_space_key("record:knowledge_page:personal:trip")
    assert is_person_space_key("record:memory_fact:usermem:42")
    assert is_person_space_key("account:mcp:gmail:person")
    assert not is_person_space_key("record:knowledge_page:team:handbook")
    assert not is_person_space_key("file:team/reports/")
    assert person_scope_for_key("record:knowledge_page:personal:trip", ALICE) == ALICE
    assert person_scope_for_key("record:knowledge_page:team:handbook", ALICE) == ""
    with pytest.raises(ValueError, match="private space"):
        person_scope_for_key("record:memory_fact:usermem:1", "")
    with pytest.raises(ValueError):
        validate_resource_key("file:team/../secret")
    with pytest.raises(ValueError):
        validate_resource_key("file:users/")

    # C14: pattern and max_length loaded verbatim from frozen v1 common.schema.json.
    schema_doc = json.loads(
        (Path(__file__).resolve().parents[1] / "contracts/messages/v1/schemas/common.schema.json").read_text(encoding="utf-8")
    )
    assert RESOURCE_KEY_PATTERN == schema_doc["$defs"]["resource_key"]["pattern"]
    assert RESOURCE_KEY_MAX_LEN == schema_doc["$defs"]["resource_key"]["maxLength"]

    # C11: fallback mapper covers straightforward kinds and returns None (never raises) for knowledge/memory/invalid.
    assert record_ref_to_resource_key(ChangeRecordKind.FILE, "team/a.md") == ("file:team/a.md", "")
    assert record_ref_to_resource_key(ChangeRecordKind.SCHEDULE, "sched_1") == ("record:schedule:sched_1", "")
    assert record_ref_to_resource_key(ChangeRecordKind.OBJECTIVE, "obj_1") == ("record:objective:obj_1", "")
    assert record_ref_to_resource_key(ChangeRecordKind.HEARTBEAT_ITEM, "hb_1") == ("record:heartbeat_item:hb_1", "")
    assert record_ref_to_resource_key(ChangeRecordKind.KNOWLEDGE_PAGE, "kb_page_0a1b2c3d4e5f") is None
    assert record_ref_to_resource_key(ChangeRecordKind.MEMORY_FACT, "01950000-0000-7000-8000-000000000001") is None
    assert record_ref_to_resource_key(ChangeRecordKind.FILE, "team/../escape") is None


def test_sqlite_synchronous_full_and_in_place_change_requests_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from storage import sqlite_connection as _sqlite_conn

    monkeypatch.setattr(_sqlite_conn, "SQLITE_SYNCHRONOUS", "FULL")
    db_path = tmp_path / "upgrade.db"
    # Pre-Step-8 database containing only change_ledger tables and an existing open request.
    with connect_sqlite(str(db_path)) as conn:
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_legacy", person_id=ALICE, now=NOW, root_task_id="root_1")
        conn.commit()
        pre_cols = table_column_names(conn, CHANGE_REQUESTS_TABLE)
        assert CHANGE_REQUESTS_KIND_COLUMN not in pre_cols

    repo = create_coordination_repository(
        StorageSettings(backend=STORAGE_BACKEND_SQLITE, sqlite=SqliteStorageSettings(path=str(db_path)))
    )
    with repo.connect() as conn:
        # CoordinationRepository opens without defer_flush, so production synchronous=FULL (PRAGMA 2) applies.
        sync_level = int(conn.execute("PRAGMA synchronous").fetchone()[0])
        assert sync_level == 2
        cols = table_column_names(conn, CHANGE_REQUESTS_TABLE)
        for col in (
            CHANGE_REQUESTS_KIND_COLUMN,
            CHANGE_REQUESTS_TITLE_COLUMN,
            CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
            CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
        ):
            assert col in cols
        row = conn.execute(
            f"SELECT state, kind, title, last_activity, last_activity_at FROM {CHANGE_REQUESTS_TABLE} WHERE request_id = ?",
            ("req_legacy",),
        ).fetchone()
        assert row is not None
        assert tuple(row) == (RequestState.OPEN.value, "chat", "", "", "")

    with repo.connect() as conn:
        conn.begin_write()
        update_request_registry_metadata(
            conn,
            repo.dialect,
            team_id=TEAM,
            request_id="req_legacy",
            kind=RequestKind.PARALLEL_THREAD.value,
            title="Q3 report draft",
            last_activity="Drafting summary",
            last_activity_at=NOW + timedelta(seconds=10),
        )
        conn.commit()
    with repo.connect() as conn:
        row = conn.execute(
            f"SELECT kind, title, last_activity FROM {CHANGE_REQUESTS_TABLE} WHERE request_id = ?",
            ("req_legacy",),
        ).fetchone()
        assert tuple(row) == ("parallel_thread", "Q3 report draft", "Drafting summary")


def test_indexed_lookups_person_isolation_and_system_writer_conflict(tmp_path: Path) -> None:
    repo = _sqlite_repo(tmp_path)
    with repo.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a1", person_id=ALICE, now=NOW, root_task_id="root_a1")
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a2", person_id=ALICE, now=NOW, root_task_id="root_a2")
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b1", person_id=BOB, now=NOW, root_task_id="root_b1")
        conn.execute(
            f"UPDATE {CHANGE_REQUESTS_TABLE} SET kind = ? WHERE team_id = ? AND request_id = ?",
            (RequestKind.SCHEDULED_RUN.value, TEAM, "req_a2"),
        )
        # Claims: Alice claims team/reports/, Bob claims his own personal page, team maintenance claims schedule.
        _insert_claim(
            conn, SQLITE, team_id=TEAM, claim_id="clm_folder", request_id="req_a2", root_task_id="root_a2",
            person_id=ALICE, resources=["file:team/reports/"], ends_at=NOW + timedelta(minutes=15),
        )
        _insert_claim(
            conn, SQLITE, team_id=TEAM, claim_id="clm_expired", request_id="req_a2", root_task_id="root_a2",
            person_id=ALICE, resources=["file:team/old.md"], ends_at=NOW - timedelta(seconds=1),
        )
        _insert_claim(
            conn, SQLITE, team_id=TEAM, claim_id="clm_bob_priv", request_id="req_b1", root_task_id="root_b1",
            person_id=BOB, resources=["record:knowledge_page:personal:notes"], ends_at=NOW + timedelta(minutes=15),
        )
        _insert_claim(
            conn, SQLITE, team_id=TEAM, claim_id="clm_sys", request_id="sys_root_1", root_task_id="sys_root_1",
            person_id="", resources=["record:schedule:sched_9"], ends_at=NOW + timedelta(minutes=15),
        )
        _insert_note(
            conn, SQLITE, team_id=TEAM, note_id="note_1", resource_key="file:team/reports/",
            request_id="req_a2", root_task_id="root_a2", person_id=ALICE, text="Moved Q1",
            written_at=NOW - timedelta(minutes=2),
        )
        _insert_note(
            conn, SQLITE, team_id=TEAM, note_id="note_2", resource_key="file:team/reports/",
            request_id="req_a2", root_task_id="root_a2", person_id=ALICE, text="Working Q3",
            written_at=NOW - timedelta(minutes=1),
        )
        _insert_note(
            conn, SQLITE, team_id=TEAM, note_id="note_exp", resource_key="file:team/reports/",
            request_id="req_a2", root_task_id="root_a2", person_id=ALICE, text="Expired",
            written_at=NOW - timedelta(days=2), expires_at=NOW - timedelta(seconds=5),
        )
        seq1 = next_wait_seq(conn, SQLITE, TEAM)
        seq2 = next_wait_seq(conn, SQLITE, TEAM)
        assert seq2 == seq1 + 1
        _insert_wait(
            conn, SQLITE, team_id=TEAM, wait_id="wait_1", seq=seq1, request_id="req_a1",
            root_task_id="root_a1", task_id="task_w1", person_id=ALICE,
            resource_key="file:team/reports/q3.md", ends_by=NOW + timedelta(minutes=30),
        )
        _insert_wait(
            conn, SQLITE, team_id=TEAM, wait_id="wait_2", seq=seq2, request_id="req_b1",
            root_task_id="root_b1", task_id="task_w2", person_id=BOB,
            resource_key="file:team/", ends_by=NOW + timedelta(minutes=30),
        )
        conn.commit()

        # Count is person-scoped, excludes own request, and counts held-up tasks in this request.
        alice_count = count_person_work(conn, SQLITE, team_id=TEAM, person_id=ALICE, exclude_request_id="req_a1", now=NOW)
        assert (alice_count.other_requests, alice_count.scheduled_runs, alice_count.holding_claims, alice_count.waiting_in_this_request) == (1, 1, 1, 1)
        bob_count = count_person_work(conn, SQLITE, team_id=TEAM, person_id=BOB, exclude_request_id="req_b1", now=NOW)
        assert (bob_count.other_requests, bob_count.scheduled_runs, bob_count.holding_claims, bob_count.waiting_in_this_request) == (0, 0, 0, 1)
        sys_count = count_person_work(conn, SQLITE, team_id=TEAM, person_id="", exclude_request_id="sys_root_1", now=NOW)
        assert (sys_count.other_requests, sys_count.scheduled_runs, sys_count.holding_claims, sys_count.waiting_in_this_request) == (0, 0, 0, 0)

        # Folder claim matches descendant file ('above'); expired claim ignored.
        overlaps = find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/q3.md", person_scope="", now=NOW)
        assert [(o.claim.claim_id, o.relation) for o in overlaps] == [("clm_folder", "above")]
        assert find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="file:team/old.md", person_scope="", now=NOW) == []

        # Person-space isolation: Alice sees zero claims on her personal:notes despite Bob's claim.
        assert find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="record:knowledge_page:personal:notes", person_scope=ALICE, now=NOW) == []
        bob_overlaps = find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="record:knowledge_page:personal:notes", person_scope=BOB, now=NOW)
        assert [o.claim.claim_id for o in bob_overlaps] == ["clm_bob_priv"]

        # Notes newest-first, expired excluded.
        notes, total = list_resource_notes(conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/", person_scope="", now=NOW)
        assert total == 2
        assert [n.note_id for n in notes] == ["note_2", "note_1"]

        # Overlapping waits ordered by FIFO seq.
        waits = find_overlapping_waits(conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/", person_scope="", now=NOW)
        assert [w.wait_id for w in waits] == ["wait_1", "wait_2"]

        # C01: empty writer_request_id never exempts a writer from another claim; distinct system runs conflict.
        busy_same = check_live_claim_conflict(
            conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/q3.md", person_scope="",
            writer_request_id="req_a1", writer_person_id=ALICE, now=NOW,
        )
        assert busy_same is not None and busy_same.whose == "same_person" and busy_same.notes_total == 2
        assert (
            check_live_claim_conflict(
                conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/q3.md", person_scope="",
                writer_request_id="req_a2", writer_person_id=ALICE, now=NOW,
            )
            is None
        )
        busy_sys_on_person = check_live_claim_conflict(
            conn, SQLITE, team_id=TEAM, resource_key="file:team/reports/q3.md", person_scope="",
            writer_request_id="", writer_person_id="", now=NOW,
        )
        assert busy_sys_on_person is not None and busy_sys_on_person.whose == "another_member"
        busy_sys_on_sys = check_live_claim_conflict(
            conn, SQLITE, team_id=TEAM, resource_key="record:schedule:sched_9", person_scope="",
            writer_request_id="sys_root_2", writer_person_id="", now=NOW,
        )
        assert busy_sys_on_sys is not None and busy_sys_on_sys.whose == "team_maintenance"

    # C05: OutcomeStore integration for CommandOnce persists and replays final refusals.
    from storage.operation_outcomes import CommandOutcome

    outcome = CommandOutcome(
        team_id=TEAM,
        retry_key="shared_work.claim:req_1",
        person_id=ALICE,
        kind="shared_work.claim",
        body_digest="sha256:abc",
        now=NOW,
        reply_for=lambda reply: reply,
    )
    assert repo.stored_command_outcome(outcome) is None
    saved = repo.save_command_refusal(outcome, {"outcome": "claimed", "conflicts": []})
    assert saved is not None and saved.reply == {"outcome": "claimed", "conflicts": []}
    replayed = repo.stored_command_outcome(outcome)
    assert replayed is not None and replayed.reply == {"outcome": "claimed", "conflicts": []}


def _seed_1000_rows(conn: Any, dialect: Any, team_id: str) -> None:
    p = dialect.bind
    ends_at = (NOW + timedelta(minutes=15)).isoformat()
    req_rows = []
    claim_rows = []
    res_rows = []
    note_rows = []
    wait_rows = []
    for i in range(1000):
        person = f"person_{i % 50:02d}"
        req_id = f"req_{i:04d}"
        root_id = f"root_{i:04d}"
        kind = RequestKind.SCHEDULED_RUN.value if i % 5 == 0 else RequestKind.PARALLEL_THREAD.value
        req_rows.append((team_id, req_id, person, i + 1, RequestState.OPEN.value, NOW.isoformat(), "", "", root_id, kind, f"Task {i}", "working", NOW.isoformat()))
        res_key = f"file:team/dept_{i % 20:02d}/doc_{i:04d}.md"
        claim_id = f"clm_{i:04d}"
        claim_rows.append((team_id, claim_id, req_id, root_id, person, f"agent_{i % 10}", f"task_{i:04d}", "editing", json.dumps([res_key]), NOW.isoformat(), ends_at, 0, ClaimState.ACTIVE.value, ""))
        res_rows.append((team_id, claim_id, res_key, "", req_id, ClaimState.ACTIVE.value, ends_at))
        note_rows.append((team_id, f"note_{i:04d}", res_key, "", req_id, root_id, person, "agent_0", f"task_{i:04d}", f"Note {i}", NOW.isoformat(), "", NoteState.ACTIVE.value))
        wait_rows.append((team_id, f"wait_{i:04d}", i + 1, req_id, root_id, f"task_{i:04d}", person, "agent_0", "resource", res_key, "", "", "", "waiting", NOW.isoformat(), ends_at, WaitState.WAITING.value, "", "", ""))

    def _exec_many(sql: str, rows: list[tuple[Any, ...]]) -> None:
        for row in rows:
            conn.execute(sql, row)

    _exec_many(
        f"""
        INSERT INTO {CHANGE_REQUESTS_TABLE} (
            team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc,
            token_digest, root_task_id, kind, title, last_activity, last_activity_at
        ) VALUES ({', '.join([p] * 13)})
        """,
        req_rows,
    )
    _exec_many(
        f"""
        INSERT INTO {WORK_CLAIMS_TABLE} (
            team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
            reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
        ) VALUES ({', '.join([p] * 14)})
        """,
        claim_rows,
    )
    _exec_many(
        f"""
        INSERT INTO {WORK_CLAIM_RESOURCES_TABLE} (
            team_id, claim_id, resource_key, person_scope, request_id, state, ends_at_utc
        ) VALUES ({', '.join([p] * 7)})
        """,
        res_rows,
    )
    _exec_many(
        f"""
        INSERT INTO {RESOURCE_NOTES_TABLE} (
            team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id,
            agent_id, task_id, text, written_at_utc, expires_at_utc, state
        ) VALUES ({', '.join([p] * 13)})
        """,
        note_rows,
    )
    _exec_many(
        f"""
        INSERT INTO {WORK_WAITS_TABLE} (
            team_id, wait_id, seq, request_id, root_task_id, task_id, person_id, agent_id,
            target_type, resource_key, person_scope, target_root_task_id, target_request_id,
            reason, created_at_utc, ends_by_utc, state, ended_why, granted_claim_id, ended_at_utc
        ) VALUES ({', '.join([p] * 20)})
        """,
        wait_rows,
    )


def test_sqlite_1000_row_index_lookup_scale(tmp_path: Path) -> None:
    repo = _sqlite_repo(tmp_path)
    with repo.connect() as conn:
        conn.begin_write()
        _seed_1000_rows(conn, SQLITE, TEAM)
        conn.commit()
        conn.execute("ANALYZE")

        queries = [
            (
                f"SELECT request_id, kind FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = ? AND person_id = ? AND state = ?",
                (TEAM, "person_05", RequestState.OPEN.value),
            ),
            (
                f"SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = ? AND person_scope = ? AND state = ? AND resource_key IN (?, ?, ?)",
                (TEAM, "", ClaimState.ACTIVE.value, "file:team/dept_05/doc_0005.md", "file:team/dept_05/", "file:team/"),
            ),
            (
                f"SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = ? AND person_scope = ? AND state = ? AND resource_key > ? AND resource_key < ?",
                (TEAM, "", ClaimState.ACTIVE.value, "file:team/dept_05/", prefix_upper_bound("file:team/dept_05/")),
            ),
            (
                f"SELECT note_id FROM {RESOURCE_NOTES_TABLE} WHERE team_id = ? AND person_scope = ? AND state = ? AND resource_key = ? ORDER BY written_at_utc DESC LIMIT 8",
                (TEAM, "", NoteState.ACTIVE.value, "file:team/dept_05/doc_0005.md"),
            ),
            (
                f"SELECT wait_id FROM {WORK_WAITS_TABLE} WHERE team_id = ? AND person_scope = ? AND state = ? AND resource_key > ? AND resource_key < ?",
                (TEAM, "", WaitState.WAITING.value, "file:team/dept_05/", prefix_upper_bound("file:team/dept_05/")),
            ),
        ]
        for sql, params in queries:
            plan = [str(r[3]) for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()]
            assert any("USING INDEX" in line or "USING COVERING INDEX" in line for line in plan), (sql, plan)
            assert not any(line.startswith("SCAN ") for line in plan), (sql, plan)

        t0 = time.perf_counter()
        cnt = count_person_work(conn, SQLITE, team_id=TEAM, person_id="person_05", exclude_request_id="req_0005", now=NOW)
        claims = find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="file:team/dept_05/", person_scope="", now=NOW)
        notes, total = list_resource_notes(conn, SQLITE, team_id=TEAM, resource_key="file:team/dept_05/doc_0005.md", person_scope="", now=NOW)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert cnt.other_requests == 19
        assert len(claims) == 50
        assert total == 1 and len(notes) == 1
        assert elapsed_ms < 500.0


def _pg_collect_node_types(node: dict[str, Any]) -> list[str]:
    types = [str(node.get("Node Type") or "")]
    for child in node.get("Plans") or ():
        types.extend(_pg_collect_node_types(child))
    return types


@pytest.mark.live
@pytest.mark.postgres
def test_postgres_upgrade_scale_index_lookup_and_lock_order() -> None:
    dsn = (os.environ.get("LIVE_TEST_POSTGRES_DSN") or "").strip()
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run PostgreSQL 19 coordination store verification.")

    pg_team = f"team_pg_{uuid4().hex[:10]}"
    # 1. Verify in-place upgrade from pre-Step-8 change_requests + schema setup on PG 19.
    with connect_postgres(dsn) as conn:
        ensure_ledger_tables(conn, POSTGRES)
        open_request(conn, POSTGRES, team_id=pg_team, request_id="req_pg_legacy", person_id=ALICE, now=NOW, root_task_id="root_pg")
        conn.commit()

    repo = create_coordination_repository(
        StorageSettings(backend=STORAGE_BACKEND_POSTGRES, postgres=PostgresStorageSettings(dsn=dsn))
    )

    # 2. Seed 1,000 rows and verify EXPLAIN (FORMAT JSON) uses index scans (no Seq Scan).
    with repo.connect() as conn:
        conn.begin_write()
        _seed_1000_rows(conn, POSTGRES, pg_team)
        conn.commit()
        conn.execute(f"ANALYZE {CHANGE_REQUESTS_TABLE}")
        conn.execute(f"ANALYZE {WORK_CLAIMS_TABLE}")
        conn.execute(f"ANALYZE {WORK_CLAIM_RESOURCES_TABLE}")
        conn.execute(f"ANALYZE {RESOURCE_NOTES_TABLE}")
        conn.execute(f"ANALYZE {WORK_WAITS_TABLE}")
        conn.commit()

        pg_queries = [
            (
                f"SELECT request_id, kind FROM {CHANGE_REQUESTS_TABLE} WHERE team_id = %s AND person_id = %s AND state = %s",
                (pg_team, "person_05", RequestState.OPEN.value),
            ),
            (
                f"SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = %s AND person_scope = %s AND state = %s AND resource_key IN (%s, %s, %s)",
                (pg_team, "", ClaimState.ACTIVE.value, "file:team/dept_05/doc_0005.md", "file:team/dept_05/", "file:team/"),
            ),
            (
                f"SELECT claim_id, resource_key FROM {WORK_CLAIM_RESOURCES_TABLE} WHERE team_id = %s AND person_scope = %s AND state = %s AND resource_key > %s AND resource_key < %s",
                (pg_team, "", ClaimState.ACTIVE.value, "file:team/dept_05/", prefix_upper_bound("file:team/dept_05/")),
            ),
            (
                f"SELECT note_id FROM {RESOURCE_NOTES_TABLE} WHERE team_id = %s AND person_scope = %s AND state = %s AND resource_key = %s ORDER BY written_at_utc DESC LIMIT 8",
                (pg_team, "", NoteState.ACTIVE.value, "file:team/dept_05/doc_0005.md"),
            ),
            (
                f"SELECT wait_id FROM {WORK_WAITS_TABLE} WHERE team_id = %s AND person_scope = %s AND state = %s AND resource_key > %s AND resource_key < %s",
                (pg_team, "", WaitState.WAITING.value, "file:team/dept_05/", prefix_upper_bound("file:team/dept_05/")),
            ),
        ]
        for sql, params in pg_queries:
            raw_plan = conn.execute(f"EXPLAIN (FORMAT JSON) {sql}", params).fetchone()[0]
            plan_doc = json.loads(raw_plan) if isinstance(raw_plan, str) else raw_plan
            node_types = _pg_collect_node_types(plan_doc[0]["Plan"])
            assert any("Index" in nt for nt in node_types), (sql, node_types)
            assert "Seq Scan" not in node_types, (sql, node_types)

        cnt = count_person_work(conn, POSTGRES, team_id=pg_team, person_id="person_05", exclude_request_id="req_0005", now=NOW)
        claims = find_overlapping_claims(conn, POSTGRES, team_id=pg_team, resource_key="file:team/dept_05/", person_scope="", now=NOW)
        assert cnt.other_requests == 19
        assert len(claims) == 50

    # 3. Concurrent FIFO wait_seq allocation on PostgreSQL 19 (C12).
    def _seq_worker(with_store_lock: bool) -> int:
        with repo.connect() as c:
            c.begin_write()
            if with_store_lock:
                c.execute("SELECT pg_advisory_xact_lock(%s)", (KNOWLEDGE_WRITE_LOCK_KEY,))
            seq = next_wait_seq(c, POSTGRES, pg_team)
            c.commit()
            return seq

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_seq_worker, i % 2 == 0) for i in range(16)]
        seqs = sorted(f.result(timeout=15) for f in futs)
    assert seqs == list(range(1, 17))

    # 4. Real C10/C12 PostgreSQL 19 barrier race: record delete under store lock + on_record_removed
    #    racing a claim and a wait on the same record.
    import threading

    race_team = f"team_pg_race_{uuid4().hex[:10]}"
    race_key = "record:memory_fact:coremem:909"
    # Pre-seed an initial claim and wait so on_record_removed has live rows to end even if it runs first.
    with repo.connect() as c:
        c.begin_write()
        lock_team_coordination(c, POSTGRES, race_team)
        insert_claim_tx(
            c, POSTGRES, team_id=race_team, claim_id="clm_pre", request_id="req_pre",
            root_task_id="root_pre", person_id=ALICE, agent_id="agent_pre", task_id="task_pre",
            reason="editing", resources=[race_key], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            c, POSTGRES, team_id=race_team, wait_id="wait_pre", request_id="req_wpre",
            root_task_id="root_wpre", task_id="task_wpre", person_id=BOB, agent_id="agent_wpre",
            target_type="resource", resource_key=race_key, reason="waiting",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        c.commit()

    barrier = threading.Barrier(3)

    def _delete_with_store_lock() -> int:
        with repo.connect() as c:
            c.begin_write()
            c.execute("SELECT pg_advisory_xact_lock(%s)", (PINNED_MEMORY_WRITE_LOCK_KEY,))
            barrier.wait(timeout=10)
            staged = on_record_removed(c, POSTGRES, team_id=race_team, resource_key=race_key, person_scope="", now=NOW + timedelta(seconds=1))
            c.commit()
            return len(staged)

    def _claim_record() -> str:
        with repo.connect() as c:
            c.begin_write()
            barrier.wait(timeout=10)
            lock_team_coordination(c, POSTGRES, race_team)
            existing = find_overlapping_claims(c, POSTGRES, team_id=race_team, resource_key=race_key, person_scope="", now=NOW + timedelta(seconds=1))
            if existing:
                c.rollback()
                return "refused"
            insert_claim_tx(
                c, POSTGRES, team_id=race_team, claim_id="clm_race", request_id="req_race",
                root_task_id="root_race", person_id=ALICE, agent_id="agent_r", task_id="task_r",
                reason="race claim", resources=[race_key], created_at=NOW + timedelta(seconds=1),
                ends_at=NOW + timedelta(minutes=16),
            )
            c.commit()
            return "claimed"

    def _wait_record() -> str:
        with repo.connect() as c:
            c.begin_write()
            barrier.wait(timeout=10)
            lock_team_coordination(c, POSTGRES, race_team)
            insert_wait_tx(
                c, POSTGRES, team_id=race_team, wait_id="wait_race", request_id="req_wrace",
                root_task_id="root_wrace", task_id="task_wrace", person_id=BOB, agent_id="agent_wr",
                target_type="resource", resource_key=race_key, reason="race wait",
                created_at=NOW + timedelta(seconds=1), ends_by=NOW + timedelta(minutes=31),
            )
            c.commit()
            return "waited"

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_del = pool.submit(_delete_with_store_lock)
        f_clm = pool.submit(_claim_record)
        f_wt = pool.submit(_wait_record)
        staged_count = f_del.result(timeout=15)
        claim_outcome = f_clm.result(timeout=15)
        wait_outcome = f_wt.result(timeout=15)

    assert staged_count >= 1
    assert claim_outcome in {"refused", "claimed"}
    assert wait_outcome == "waited"
    with repo.connect() as c:
        pending = list_pending_wait_ends(c, POSTGRES, team_id=race_team)
        assert any(p.wait_id == "wait_pre" and p.ended == {"why": "record_removed"} for p in pending)


def test_fixed_width_utc_z_suffix_expiry_within_same_second(tmp_path: Path) -> None:
    """C13: A 'Z'-suffixed ends_at normalizes to fixed-width UTC microseconds and expires cleanly inside the same second."""

    repo = _sqlite_repo(tmp_path)
    with repo.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        rec = insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_z", request_id="req_z", root_task_id="root_z",
            person_id=ALICE, agent_id="agent_z", task_id="task_z", reason="z test",
            resources=["file:team/z.md"],
            created_at="2026-12-07T17:45:00Z",
            ends_at="2026-12-07T18:00:00Z",
        )
        conn.commit()
        assert rec.ends_at_utc == format_storage_utc("2026-12-07T18:00:00Z")
        assert rec.ends_at_utc.endswith(".000000+00:00")
        # 500ms BEFORE ends_at -> live; 500ms AFTER ends_at (same second!) -> expired.
        before = datetime(2026, 12, 7, 17, 59, 59, 500000, tzinfo=timezone.utc)
        after_same_second = datetime(2026, 12, 7, 18, 0, 0, 500000, tzinfo=timezone.utc)
        assert len(find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="file:team/z.md", person_scope="", now=before)) == 1
        assert find_overlapping_claims(conn, SQLITE, team_id=TEAM, resource_key="file:team/z.md", person_scope="", now=after_same_second) == []


def test_c01_system_and_unchecked_writers_enforced_in_check_change(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """C01 + C11: SYSTEM writers, unchecked writers, and unmappable keys in check_change."""

    repo = _sqlite_repo(tmp_path)
    with repo.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_person", person_id=ALICE, now=NOW, root_task_id="root_p")
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_p", request_id="req_person", root_task_id="root_p",
            person_id=ALICE, agent_id="agent_a", task_id="task_a", reason="person editing schedule",
            resources=["record:schedule:sched_42"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_sys1", request_id="sys_root_1", root_task_id="sys_root_1",
            person_id="", agent_id="agent_sys", task_id="sys_root_1", reason="team maintenance",
            resources=["record:schedule:sched_99"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

        planned_42 = PlannedChange(
            RecordRef(ChangeRecordKind.SCHEDULE, "sched_42"),
            ChangeType.CHANGE,
            fields=frozenset({"instruction"}),
            coordination_key=("record:schedule:sched_42", ""),
        )
        planned_99 = PlannedChange(
            RecordRef(ChangeRecordKind.SCHEDULE, "sched_99"),
            ChangeType.CHANGE,
            fields=frozenset({"instruction"}),
            coordination_key=("record:schedule:sched_99", ""),
        )
        # 1. SYSTEM writer (even with empty coordination_request_id) is refused by a person's claim.
        with pytest.raises(ChangeRefused) as exc1:
            check_change(conn, SQLITE, team_id=TEAM, writer=ChangeWriter(ChangeWriterKind.SYSTEM), change=planned_42, now=NOW)
        assert exc1.value.reason is ChangeRefusal.RECORD_BUSY
        assert exc1.value.details["claim"]["claim_id"] == "clm_p"

        # 2. Unchecked request writer (checked=False) is STILL refused by a live claim.
        unchecked = work_writer(person_id=BOB, request_id="req_bob_unchecked", checked=False)
        with pytest.raises(ChangeRefused) as exc2:
            check_change(conn, SQLITE, team_id=TEAM, writer=unchecked, change=planned_42, now=NOW)
        assert exc2.value.reason is ChangeRefusal.RECORD_BUSY

        # 3. One SYSTEM run is refused by another SYSTEM run's claim, while the holder SYSTEM run succeeds.
        sys_other = work_writer(person_id="", request_id="", checked=True, coordination_request_id="sys_root_2")
        sys_owner = work_writer(person_id="", request_id="", checked=True, coordination_request_id="sys_root_1")
        with pytest.raises(ChangeRefused) as exc3:
            check_change(conn, SQLITE, team_id=TEAM, writer=sys_other, change=planned_99, now=NOW)
        assert exc3.value.reason is ChangeRefusal.RECORD_BUSY
        assert exc3.value.details["claim"]["whose"] == "team_maintenance"
        check_change(conn, SQLITE, team_id=TEAM, writer=sys_owner, change=planned_99, now=NOW)

        # 4. C11: unmappable coordination key never raises; logs shared_work_key_unmappable and skips claim check.
        bad_planned = PlannedChange(
            RecordRef(ChangeRecordKind.FILE, "not valid/../path"),
            ChangeType.CREATE,
            coordination_key=("file:team/../bad", ""),
        )
        caplog.clear()
        check_change(conn, SQLITE, team_id=TEAM, writer=ChangeWriter(ChangeWriterKind.SYSTEM), change=bad_planned, now=NOW)
        assert "shared_work_key_unmappable" in caplog.text


def test_c11_real_store_planners_record_busy_and_record_removed(tmp_path: Path) -> None:
    """C11: Real knowledge, pinned-memory, schedule, objective, and heartbeat stores enforce claims and trigger record_removed."""

    from custom_messages.records.objectives import ObjectiveRecord
    from custom_messages.records.knowledge import (
        KnowledgeActor,
        KnowledgeError,
        PageChange,
        PageDraft,
        PageKey,
        PageMerge,
    )
    from ua_kernel.knowledge.vocabulary import ActorKind, ChangeKind, KnowledgeSpace, PageStatus
    from storage.heartbeat_changes import HeartbeatWriter
    from storage.heartbeat_repository import create_heartbeat_repository
    from storage.knowledge_repository import create_knowledge_repository
    from storage.objective_changes import ObjectiveWriter
    from storage.objective_repository import create_objective_repository
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from storage.schedule_changes import ScheduleWriter
    from storage.schedule_repository import RowWrite, create_schedule_repository

    def _pc(
        key: PageKey,
        actor: KnowledgeActor,
        page_draft: PageDraft,
        *,
        base_revision: int = 0,
        status: PageStatus = PageStatus.ACTIVE,
        kind: ChangeKind | None = None,
    ) -> PageChange:
        return PageChange(
            key=key,
            base_revision=base_revision,
            draft=page_draft,
            status=status,
            change_kind=kind or (ChangeKind.CREATE if base_revision == 0 else ChangeKind.EDIT),
            change_summary="test",
            actor=actor,
            link_targets=(),
            fingerprint=f"fp_{key.slug}_{base_revision}",
        )

    db_path = str(tmp_path / "stores.db")
    settings = StorageSettings(backend=STORAGE_BACKEND_SQLITE, sqlite=SqliteStorageSettings(path=db_path))
    coord = create_coordination_repository(settings)
    kb = create_knowledge_repository(settings)
    mem = create_pinned_memory_repository(settings)
    sched = create_schedule_repository(settings)
    obj_repo = create_objective_repository(settings)
    hb_repo = create_heartbeat_repository(settings)

    # 1. Knowledge: team & personal create/change/append refused when claimed; merge triggers record_removed on source slug.
    actor_a = KnowledgeActor(kind=ActorKind.AGENT, actor_id="ag_a", team_id=TEAM, work_person_id=ALICE, request_id="req_a", work_id="req_a")
    actor_b = KnowledgeActor(kind=ActorKind.AGENT, actor_id="ag_b", team_id=TEAM, work_person_id=ALICE, request_id="req_b", work_id="req_b")
    team_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, slug="handbook", owner_person_id="")
    personal_key = PageKey(team_id=TEAM, space=KnowledgeSpace.PERSONAL, slug="trip", owner_person_id=ALICE)
    source_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, slug="old-guide", owner_person_id="")
    draft = PageDraft(title="Handbook", page_type="guide", summary="s", tags=(), body="content", topic_path="")

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW, root_task_id="root_a")
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW, root_task_id="root_b")
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_kb_team", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="editing team page",
            resources=["record:knowledge_page:team:handbook"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_kb_pers", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="editing personal page",
            resources=["record:knowledge_page:personal:trip"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    # Actor B refused on team create AND personal create (even though ledger key is 'team/handbook' / 'personal/trip'!).
    with pytest.raises(KnowledgeError) as kb_err1:
        kb.apply_page_change(_pc(team_key, actor_b, draft), limits=None, now=NOW)
    assert kb_err1.value.code == ChangeRefusal.RECORD_BUSY.value
    with pytest.raises(KnowledgeError) as kb_err2:
        kb.apply_page_change(_pc(personal_key, actor_b, draft), limits=None, now=NOW)
    assert kb_err2.value.code == ChangeRefusal.RECORD_BUSY.value

    # Actor A succeeds creating both pages, then Actor B is refused on update (ledger key is kb_page_<hex>!) AND note append.
    team_page = kb.apply_page_change(_pc(team_key, actor_a, draft), limits=None, now=NOW)
    pers_page = kb.apply_page_change(_pc(personal_key, actor_a, draft), limits=None, now=NOW)
    with pytest.raises(KnowledgeError) as kb_err3:
        kb.apply_page_change(
            _pc(team_key, actor_b, PageDraft(title="Handbook 2", page_type="guide", summary="s", tags=(), body="new", topic_path=""), base_revision=team_page.revision),
            limits=None,
            now=NOW,
        )
    assert kb_err3.value.code == ChangeRefusal.RECORD_BUSY.value
    with pytest.raises(KnowledgeError) as kb_err4:
        kb.add_note(pers_page, body="note", actor=actor_b, limits=None, now=NOW)
    assert kb_err4.value.code == ChangeRefusal.RECORD_BUSY.value
    assert pers_page.page_id.startswith("kb_page_")

    # Merging old-guide into handbook ends waits on record:knowledge_page:team:old-guide with record_removed.
    src_page = kb.apply_page_change(_pc(source_key, actor_a, draft), limits=None, now=NOW)
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_kb_src", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key="record:knowledge_page:team:old-guide", reason="waiting on old-guide",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        conn.commit()
    kb.merge_pages(
        PageMerge(
            source=_pc(source_key, actor_a, draft, base_revision=src_page.revision, status=PageStatus.ARCHIVED, kind=ChangeKind.MERGE),
            target=_pc(team_key, actor_a, draft, base_revision=team_page.revision, kind=ChangeKind.MERGE),
            refuse_frozen=False,
        ),
        now=NOW,
    )
    with coord.connect() as conn:
        pending = list_pending_wait_ends(conn, SQLITE, team_id=TEAM)
        assert any(p.wait_id == "wait_kb_src" and p.ended == {"why": "record_removed"} for p in pending)

    # 2. Pinned memory: coremem & usermem enforced via real PlannedChange, and delete/expire stages record_removed.
    live_now = datetime.now(timezone.utc)
    mw_a = MemoryWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    mw_b = MemoryWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_b", checked=True))
    core_res = mem.create_coremem(team_id=TEAM, fact_text="Team fact", capacity=100, writer=mw_a)
    user_res = mem.create_usermem(
        canonical_user_id=ALICE,
        fact_text="Expiring user fact",
        capacity=100,
        invalid_after_utc=(live_now - timedelta(minutes=1)).isoformat(),
        writer=mw_a,
    )
    core_key = f"record:memory_fact:coremem:{core_res.fact.memory_id}"
    user_key = f"record:memory_fact:usermem:{user_res.fact.memory_id}"
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_mem_core", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="editing coremem",
            resources=[core_key], created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_mem_core", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key=core_key, reason="waiting coremem", created_at=live_now, ends_by=live_now + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_mem_user", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key=user_key, reason="waiting usermem", created_at=live_now, ends_by=live_now + timedelta(minutes=30),
        )
        conn.commit()
    with pytest.raises(ChangeRefused) as mem_err:
        mem.replace_coremem(team_id=TEAM, memory_id=core_res.fact.memory_id, fact_text="Conflict", writer=mw_b)
    assert mem_err.value.reason is ChangeRefusal.RECORD_BUSY
    mem.delete_coremem(team_id=TEAM, memory_id=core_res.fact.memory_id, writer=mw_a)
    mem.prune_expired(now_utc=live_now.isoformat())
    with coord.connect() as conn:
        pending_ids = {p.wait_id for p in list_pending_wait_ends(conn, SQLITE, team_id=TEAM) if p.ended == {"why": "record_removed"}}
        assert {"wait_mem_core", "wait_mem_user"} <= pending_ids

    # 3. Schedule, Objective, and Heartbeat remove/delete hooks trigger record_removed.
    sw_a = ScheduleWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    sw_b = ScheduleWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_b", checked=True))
    sched.write_locked(
        "sched_del_1",
        lambda _row: RowWrite(
            insert=True,
            columns={
                "claim_team_id": TEAM,
                "owner_canonical_user_id": ALICE,
                "enabled": 1,
                "next_fire_at": (live_now + timedelta(hours=1)).isoformat(),
                "created_at": live_now.isoformat(),
                "payload_json": json.dumps({"schedule_id": "sched_del_1", "payload": {"problem_statement": "hi"}}),
                "schedule_json": json.dumps({"schedule_id": "sched_del_1", "payload": {"problem_statement": "hi"}}),
            },
        ),
        change_writer=sw_a,
    )
    obj = ObjectiveRecord(
        objective_id="obj_del_1",
        owner_agent_id="lead_1",
        title="Obj 1",
        desired_outcome="Done",
        why="test",
        horizon="finite",
        created_at=live_now.isoformat(),
        updated_at=live_now.isoformat(),
    )
    ow_a = ObjectiveWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    obj_repo.insert_objective(obj, writer=ow_a)
    hw_a = HeartbeatWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    hb_repo.upsert_source(
        source_id="src_1",
        title="Heartbeat",
        enabled=True,
        created_at=live_now.isoformat(),
        updated_at=live_now.isoformat(),
    )
    hb_repo.add_item(
        heartbeat_item_id="hb_del_1",
        source_id="src_1",
        title="Check inbox",
        instruction="check",
        conversation_id="conv_hb_1",
        target_agent_type=None,
        objective_id=None,
        enabled=True,
        created_at=live_now.isoformat(),
        updated_at=live_now.isoformat(),
        writer=hw_a,
    )
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_sched_del", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="editing schedule",
            resources=["record:schedule:sched_del_1"], created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        for wid, rkey in (
            ("wait_sched_del", "record:schedule:sched_del_1"),
            ("wait_obj_del", "record:objective:obj_del_1"),
            ("wait_hb_del", "record:heartbeat_item:hb_del_1"),
        ):
            insert_wait_tx(
                conn, SQLITE, team_id=TEAM, wait_id=wid, request_id="req_b", root_task_id="root_b",
                task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
                resource_key=rkey, reason="waiting", created_at=live_now, ends_by=live_now + timedelta(minutes=30),
            )
        conn.commit()
    with pytest.raises(ChangeRefused) as sched_err:
        sched.write_locked("sched_del_1", lambda _row: RowWrite(columns={"schedule_name": "renamed"}), change_writer=sw_b)
    assert sched_err.value.reason is ChangeRefusal.RECORD_BUSY
    sched.write_locked("sched_del_1", lambda _row: RowWrite(delete=True), change_writer=sw_a)
    def _mark_deleted(o: ObjectiveRecord) -> bool:
        o.status = ObjectiveStatus.DELETED
        o.deleted_at = live_now.isoformat()
        o.updated_at = (live_now + timedelta(seconds=1)).isoformat()
        return True
    obj_repo.change_objective("obj_del_1", change=_mark_deleted, owner_agent_id="lead_1", writer=ow_a)
    hb_repo.remove_item("hb_del_1", writer=hw_a)
    with coord.connect() as conn:
        pending_ids = {p.wait_id for p in list_pending_wait_ends(conn, SQLITE, team_id=TEAM) if p.ended == {"why": "record_removed"}}
        assert {"wait_sched_del", "wait_obj_del", "wait_hb_del"} <= pending_ids


def test_c17_record_task_request_state_populates_kind_title_and_last_activity_for_all_four_kinds(
    tmp_path: Path,
) -> None:
    """C17: record_task_request_state derives kind, title (from owning manager-DB tables), and last_activity."""

    from custom_messages.contracts.access_v2 import SCHEDULE_RUN_ID_PREFIX, ScheduleRunIdentityV1
    from custom_messages.records.objectives import ObjectiveRecord
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.runtime_snapshot_v3 import TaskSnapshotRecord
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage.change_ledger import record_task_request_state
    from storage.conversation_repository import create_conversation_repository
    from storage.objective_repository import create_objective_repository
    from storage.schedule_repository import RowWrite, create_schedule_repository
    from tests.broker_access_support import (
        signed_schedule_permit,
        signed_task_token,
        use_broker_authority_verifier,
    )

    settings = _sqlite_settings(tmp_path, "c17_meta.db")
    coord = create_coordination_repository(settings)
    conv_repo = create_conversation_repository(settings, artifacts_dir=tmp_path / "artifacts")
    sched_repo = create_schedule_repository(settings)
    obj_repo = create_objective_repository(settings)

    # Seed owning tables for conversation subject_preview, schedule_name, and objective title.
    conv_repo.ensure_thread(
        conversation_id="conv_chat_1",
        team_id=TEAM,
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        requester_name="Alice",
        requester_id=ALICE,
        owner_canonical_user_id=ALICE,
        root_task_id="task_chat_1",
        subject_preview="Q4 travel planning",
    )
    sched_repo.write_locked(
        "sched_meta_1",
        lambda _row: RowWrite(
            insert=True,
            columns={
                "claim_team_id": TEAM,
                "owner_canonical_user_id": ALICE,
                "schedule_name": "Weekly status digest",
                "enabled": 1,
                "next_fire_at": (NOW + timedelta(hours=1)).isoformat(),
                "created_at": NOW.isoformat(),
                "payload_json": json.dumps({"schedule_id": "sched_meta_1", "payload": {"problem_statement": "Run digest"}}),
                "schedule_json": json.dumps({"schedule_id": "sched_meta_1", "payload": {"problem_statement": "Run digest"}}),
            },
        ),
    )
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_meta_1",
            owner_agent_id="lead_1",
            title="Ship release 0.10",
            desired_outcome="Released cleanly",
            why="Q4 milestone",
            horizon="finite",
            created_at=NOW.isoformat(),
            updated_at=NOW.isoformat(),
        )
    )

    live_now = datetime.now(timezone.utc)
    hist_ts = (live_now + timedelta(seconds=15)).isoformat()
    state_ts = (live_now + timedelta(seconds=25)).isoformat()

    verifier = use_broker_authority_verifier()
    # 1. chat -> title from conversation_threads.subject_preview, last_activity from execution_history
    chat_token = signed_task_token(
        person_id=ALICE,
        team_id=TEAM,
        root_task_id="task_chat_1",
        request_id="req_chat_1",
    )
    chat_snap = TaskSnapshotRecord(
        task_id="task_chat_1",
        state=ProgressState.IN_PROGRESS,
        task=Task(
            task_id="task_chat_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Fallback problem line",
            execution_history=[
                TaskHistoryEntry(timestamp=live_now.isoformat(), summary="Started request"),
                TaskHistoryEntry(timestamp=hist_ts, summary="Comparing hotel options"),
            ],
        ),
        header=MessageHeader(message_id="msg_chat_1", timestamp=live_now.isoformat()),
        meta=MessageMeta(
            conversation_id="conv_chat_1",
            # C21: real gateway requests always set heartbeat_source_id; must never classify as scheduled_run.
            gateway_context=GatewayContext(
                task_context=chat_token,
                heartbeat_source_id="heartbeat_inst_main",
            ),
        ),
        owner_person_id=ALICE,
    )

    # 2. parallel_thread -> no conversation row -> fallback to first line of problem_statement; activity from task_state
    par_token = signed_task_token(
        person_id=ALICE,
        team_id=TEAM,
        root_task_id="task_par_1",
        request_id="req_par_1",
    )
    par_snap = TaskSnapshotRecord(
        task_id="task_par_1",
        state=ProgressState.IN_PROGRESS,
        task=Task(
            task_id="task_par_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="\n  Draft competitor summary  \nSecond line ignored",
            task_state=[(ProgressState.ACCEPTED, live_now.isoformat()), (ProgressState.IN_PROGRESS, state_ts)],
        ),
        header=MessageHeader(message_id="msg_par_1", timestamp=live_now.isoformat()),
        meta=MessageMeta(
            gateway_context=GatewayContext(
                task_context=par_token,
                parallel_thread=True,
                heartbeat_source_id="heartbeat_inst_main",
            ),
        ),
        owner_person_id=ALICE,
    )

    # 3. scheduled_run -> title from scheduled_messages.schedule_name; activity fallback from task.state
    permit = signed_schedule_permit("sched_meta_1", person_id=ALICE, team_id=TEAM)
    srun_id = f"{SCHEDULE_RUN_ID_PREFIX}_meta_1"
    sched_snap = TaskSnapshotRecord(
        task_id="task_sched_1",
        state=ProgressState.IN_PROGRESS,
        task=Task(
            task_id="task_sched_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Instruction text that should not override schedule_name",
        ),
        header=MessageHeader(message_id="msg_sched_1", timestamp=live_now.isoformat()),
        meta=MessageMeta(
            gateway_context=GatewayContext(
                scheduled_job_id="sched_meta_1",
                schedule_run=ScheduleRunIdentityV1(permit=permit, context_id=srun_id, started_at_utc=live_now),
            ),
        ),
        owner_person_id=ALICE,
    )

    # 4. objective_work -> title from objectives.title; activity from execution_history
    obj_token = signed_task_token(
        person_id=ALICE,
        team_id=TEAM,
        root_task_id="task_obj_1",
        request_id="req_obj_1",
    )
    obj_snap = TaskSnapshotRecord(
        task_id="task_obj_1",
        state=ProgressState.IN_PROGRESS,
        task=Task(
            task_id="task_obj_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Work on objective milestone",
            execution_history=[TaskHistoryEntry(timestamp=hist_ts, summary="Reviewing release checklist")],
        ),
        header=MessageHeader(message_id="msg_obj_1", timestamp=live_now.isoformat()),
        meta=MessageMeta(
            objective_id="obj_meta_1",
            gateway_context=GatewayContext(task_context=obj_token),
        ),
        owner_person_id=ALICE,
    )

    with coord.connect() as conn:
        conn.begin_write()
        for snap in (chat_snap, par_snap, sched_snap, obj_snap):
            record_task_request_state(
                conn,
                SQLITE,
                team_id=TEAM,
                task=snap,
                now=live_now,
                verifier=verifier,
            )
        conn.commit()

        rows = {
            str(r[0]): (str(r[1]), str(r[2]), str(r[3]), str(r[4]))
            for r in conn.execute(
                "SELECT request_id, kind, title, last_activity, last_activity_at FROM change_requests WHERE team_id = ?",
                (TEAM,),
            ).fetchall()
        }

    assert rows["req_chat_1"][:3] == ("chat", "Q4 travel planning", "Comparing hotel options")
    assert rows["req_chat_1"][3] == format_storage_utc(hist_ts)
    assert rows["req_par_1"][:3] == ("parallel_thread", "Draft competitor summary", "Task state changed to in_progress.")
    assert rows["req_par_1"][3] == format_storage_utc(state_ts)
    assert rows[srun_id][:3] == ("scheduled_run", "Weekly status digest", "Task state is in progress.")
    assert rows[srun_id][3] == format_storage_utc(live_now)
    assert rows["req_obj_1"][:3] == ("objective_work", "Ship release 0.10", "Reviewing release checklist")
    assert rows["req_obj_1"][3] == format_storage_utc(hist_ts)


def test_c18_no_context_system_agent_and_scheduler_maintenance_claim_and_write_via_verified_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C18: verified_work/agent_change_writer produce the same coordination_identity that claims store."""

    from types import SimpleNamespace

    from custom_agents import access_runtime
    from custom_agents.change_writers import agent_change_writer, coordination_identity, verified_work
    from custom_tools.providers.knowledge import knowledge_actor
    from custom_tools.runtime_context import task_work
    from custom_messages.records.knowledge import KnowledgeError, PageChange, PageDraft, PageKey
    from ua_kernel.knowledge.vocabulary import ChangeKind, KnowledgeSpace, PageStatus
    from storage.change_ledger import ChangeRefused
    from storage.knowledge_repository import create_knowledge_repository
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository

    settings = _sqlite_settings(tmp_path, "c18_identity.db")
    coord = create_coordination_repository(settings)
    kb = create_knowledge_repository(settings)
    mem = create_pinned_memory_repository(settings)
    live_now = datetime.now(timezone.utc)

    monkeypatch.setattr(access_runtime, "verified_task_context", lambda ag: ag.ctx)

    # 1. No-context system agent (delegated child resolves root task id via task_manager).
    task_mgr = SimpleNamespace(
        get_task_info=lambda tid: {
            "task_sys_root_a": SimpleNamespace(protocol1_root_task_id=None, task=SimpleNamespace(parent_task_id=None), meta=None),
            "task_sys_child_a": SimpleNamespace(
                protocol1_root_task_id="task_sys_root_a",
                task=SimpleNamespace(parent_task_id="task_sys_root_a"),
                meta=None,
            ),
            "task_sys_root_b": SimpleNamespace(protocol1_root_task_id=None, task=SimpleNamespace(parent_task_id=None), meta=None),
        }.get(tid)
    )
    sys_agent_a = SimpleNamespace(
        id="ag_sys_a", team_id=TEAM, named_agent_type="SystemMaintenance", name="SysA",
        _request_conflict_checks=True, ctx=None, task_manager=task_mgr,
    )
    sys_agent_b = SimpleNamespace(
        id="ag_sys_b", team_id=TEAM, named_agent_type="SystemMaintenance", name="SysB",
        _request_conflict_checks=True, ctx=None, task_manager=task_mgr,
    )

    with task_work("task_sys_child_a"):
        work_a = verified_work(sys_agent_a)
        writer_a = agent_change_writer(sys_agent_a)
        kb_actor_a = knowledge_actor(sys_agent_a)
    assert work_a.coordination_id == coordination_identity(None, "task_sys_root_a") == "task_sys_root_a"
    assert writer_a.effective_coordination_id == "task_sys_root_a"
    assert kb_actor_a.work_id == "task_sys_root_a"

    with task_work("task_sys_root_b"):
        writer_b = agent_change_writer(sys_agent_b)
        kb_actor_b = knowledge_actor(sys_agent_b)
    assert writer_b.effective_coordination_id == "task_sys_root_b"
    assert kb_actor_b.work_id == "task_sys_root_b"

    # Seed page + coremem fact and claim under the exact identity returned by coordination_identity().
    sys_page_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, owner_person_id="", slug="sys-page")
    draft1 = PageDraft(title="Sys Page", page_type="note", summary="v1", tags=(), body="v1", topic_path="")
    draft2 = PageDraft(title="Sys Page", page_type="note", summary="v2", tags=(), body="v2", topic_path="")
    kb.apply_page_change(
        PageChange(
            key=sys_page_key, base_revision=0, draft=draft1, status=PageStatus.ACTIVE,
            change_kind=ChangeKind.CREATE, change_summary="create", actor=kb_actor_a,
            link_targets=(), fingerprint="fp_sys_0",
        ),
        limits=None,
        now=live_now,
    )
    core_a = mem.create_coremem(team_id=TEAM, fact_text="Sys fact v1", capacity=100, writer=MemoryWriter(TEAM, writer_a))
    core_a_key = f"record:memory_fact:coremem:{core_a.fact.memory_id}"

    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            claim_id="clm_sys_nocontext",
            request_id=work_a.coordination_id,
            root_task_id="task_sys_root_a",
            person_id="",
            agent_id="ag_sys_a",
            task_id="task_sys_child_a",
            reason="maintenance edit",
            resources=["record:knowledge_page:team:sys-page", core_a_key],
            created_at=live_now,
            ends_at=live_now + timedelta(minutes=15),
        )
        conn.commit()

    # Same no-context run writes freely via BOTH knowledge_actor and agent_change_writer; another run is refused.
    kb.apply_page_change(
        PageChange(
            key=sys_page_key, base_revision=1, draft=draft2, status=PageStatus.ACTIVE,
            change_kind=ChangeKind.EDIT, change_summary="edit", actor=kb_actor_a,
            link_targets=(), fingerprint="fp_sys_1",
        ),
        limits=None,
        now=live_now,
    )
    mem.replace_coremem(team_id=TEAM, memory_id=core_a.fact.memory_id, fact_text="Sys fact v2", writer=MemoryWriter(TEAM, writer_a))
    with pytest.raises(KnowledgeError) as kb_err_b:
        kb.apply_page_change(
            PageChange(
                key=sys_page_key, base_revision=2, draft=draft1, status=PageStatus.ACTIVE,
                change_kind=ChangeKind.EDIT, change_summary="conflict", actor=kb_actor_b,
                link_targets=(), fingerprint="fp_sys_2",
            ),
            limits=None,
            now=live_now,
        )
    assert kb_err_b.value.code == ChangeRefusal.RECORD_BUSY.value
    with pytest.raises(ChangeRefused) as err_b:
        mem.replace_coremem(team_id=TEAM, memory_id=core_a.fact.memory_id, fact_text="Conflict", writer=MemoryWriter(TEAM, writer_b))
    assert err_b.value.reason is ChangeRefusal.RECORD_BUSY

    # 2. Scheduler-signed team maintenance run (no person, has context_id).
    maint_ctx_a = SimpleNamespace(
        issuer="scheduler", issuer_roles=("scheduler",), schedule_id="sched_maint", person_id="", context_id="srun_maint_a"
    )
    maint_ctx_b = SimpleNamespace(
        issuer="scheduler", issuer_roles=("scheduler",), schedule_id="sched_maint", person_id="", context_id="srun_maint_b"
    )
    maint_agent_a = SimpleNamespace(
        id="ag_maint_a", team_id=TEAM, named_agent_type="SystemMaintenance", name="MaintA",
        _request_conflict_checks=True, ctx=maint_ctx_a,
    )
    maint_agent_b = SimpleNamespace(
        id="ag_maint_b", team_id=TEAM, named_agent_type="SystemMaintenance", name="MaintB",
        _request_conflict_checks=True, ctx=maint_ctx_b,
    )
    maint_work_a = verified_work(maint_agent_a)
    maint_writer_a = agent_change_writer(maint_agent_a)
    maint_writer_b = agent_change_writer(maint_agent_b)
    assert maint_work_a.coordination_id == coordination_identity(maint_ctx_a, "task_ignored") == "srun_maint_a"
    assert maint_writer_a.effective_coordination_id == "srun_maint_a"
    assert maint_writer_b.effective_coordination_id == "srun_maint_b"

    core_m = mem.create_coremem(team_id=TEAM, fact_text="Maint fact v1", capacity=100, writer=MemoryWriter(TEAM, maint_writer_a))
    core_m_key = f"record:memory_fact:coremem:{core_m.fact.memory_id}"
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            claim_id="clm_sched_maint",
            request_id=maint_work_a.coordination_id,
            root_task_id="task_maint_a",
            person_id="",
            agent_id="ag_maint_a",
            task_id="task_maint_a",
            reason="scheduled maintenance",
            resources=[core_m_key],
            created_at=live_now,
            ends_at=live_now + timedelta(minutes=15),
        )
        conn.commit()

    mem.replace_coremem(team_id=TEAM, memory_id=core_m.fact.memory_id, fact_text="Maint fact v2", writer=MemoryWriter(TEAM, maint_writer_a))
    with pytest.raises(ChangeRefused) as err_mb:
        mem.replace_coremem(team_id=TEAM, memory_id=core_m.fact.memory_id, fact_text="Conflict", writer=MemoryWriter(TEAM, maint_writer_b))
    assert err_mb.value.reason is ChangeRefusal.RECORD_BUSY


def test_c20_pinned_memory_expiry_records_prune_timestamp_on_removed_claims(tmp_path: Path) -> None:
    """C20: expiry-driven pinned memory removal passes the prune's now_utc into on_record_removed."""

    from storage.change_ledger import work_writer
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository

    settings = _sqlite_settings(tmp_path, "c20_mem_ts.db")
    coord = create_coordination_repository(settings)
    mem = create_pinned_memory_repository(settings)
    mw = MemoryWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        conn.commit()
    res = mem.create_usermem(
        canonical_user_id=ALICE,
        fact_text="Expires soon",
        capacity=100,
        invalid_after_utc=(NOW + timedelta(minutes=5)).isoformat(),
        writer=mw,
    )
    key = f"record:memory_fact:usermem:{res.fact.memory_id}"
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            claim_id="clm_exp_ts",
            request_id="req_a",
            root_task_id="root_a",
            person_id=ALICE,
            agent_id="ag_a",
            task_id="task_a",
            reason="editing",
            resources=[key],
            created_at=NOW,
            ends_at=NOW + timedelta(minutes=30),
        )
        conn.commit()

    prune_at = NOW + timedelta(minutes=10)
    mem.prune_expired(now_utc=prune_at.isoformat())
    with coord.connect() as conn:
        row = conn.execute(
            "SELECT state, ended_at_utc FROM work_claims WHERE team_id = ? AND claim_id = ?",
            (TEAM, "clm_exp_ts"),
        ).fetchone()
    assert row is not None
    assert str(row[0]) == ClaimState.ENDED.value
    assert str(row[1]) == format_storage_utc(prune_at)


def _seed_departure_and_verify(settings: StorageSettings, dialect: SqlDialect) -> None:
    from storage.person_departure_repository import PersonDepartureRepository

    coord = create_coordination_repository(settings)
    dep = PersonDepartureRepository(settings)
    p = dialect.bind
    live_now = datetime.now(timezone.utc)

    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, dialect, TEAM)
        # Alice: personal claim, team claim, wait + pending wait-end, personal note.
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_alice_personal", request_id="req_a1", root_task_id="root_a1",
            person_id=ALICE, agent_id="ag_a", task_id="task_a1", reason="alice personal",
            resources=["record:knowledge_page:personal:diary"], created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_alice_team", request_id="req_a2", root_task_id="root_a2",
            person_id=ALICE, agent_id="ag_a", task_id="task_a2", reason="alice team",
            resources=["record:knowledge_page:team:roadmap"], created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, dialect, team_id=TEAM, wait_id="wait_alice_1", request_id="req_a3", root_task_id="root_a3",
            task_id="task_a3", person_id=ALICE, agent_id="ag_a", target_type="resource",
            resource_key="record:knowledge_page:team:spec", reason="alice waiting", created_at=live_now,
            ends_by=live_now + timedelta(minutes=30),
        )
        conn.execute(
            f"INSERT INTO {PENDING_WAIT_ENDS_TABLE} "
            "(team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc) "
            f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})",
            (TEAM, "wait_alice_1", "root_a3", "task_a3", "ag_a", '{"why":"expired"}', format_storage_utc(live_now), ""),
        )
        conn.execute(
            f"INSERT INTO {RESOURCE_NOTES_TABLE} "
            "(team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id, "
            "agent_id, task_id, text, written_at_utc, expires_at_utc, state) "
            f"VALUES ({', '.join([p] * 13)})",
            (
                TEAM, "note_alice_1", "record:knowledge_page:personal:diary", ALICE, "req_a1", "root_a1", ALICE,
                "ag_a", "task_a1", "Alice note", format_storage_utc(live_now), "", NoteState.ACTIVE.value,
            ),
        )
        # Bob: personal claim, queued wait on shared team resource Alice held (C22 -> granted at departure!),
        # wait targeting Alice's request (C22 -> request_ended!), and team note.
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_bob_personal", request_id="req_b1", root_task_id="root_b1",
            person_id=BOB, agent_id="ag_b", task_id="task_b1", reason="bob personal",
            resources=["record:knowledge_page:personal:diary"], created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, dialect, team_id=TEAM, wait_id="wait_bob_team", request_id="req_b2", root_task_id="root_b2",
            task_id="task_b2", person_id=BOB, agent_id="ag_b", target_type="resource",
            resource_key="record:knowledge_page:team:roadmap", reason="bob waiting for team roadmap", created_at=live_now,
            ends_by=live_now + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, dialect, team_id=TEAM, wait_id="wait_bob_on_alice_req", request_id="req_b3", root_task_id="root_b3",
            task_id="task_b3", person_id=BOB, agent_id="ag_b", target_type="request",
            target_root_task_id="root_a1", target_request_id="req_a1", reason="waiting on alice request",
            created_at=live_now, ends_by=live_now + timedelta(minutes=30),
        )
        conn.execute(
            f"INSERT INTO {RESOURCE_NOTES_TABLE} "
            "(team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id, "
            "agent_id, task_id, text, written_at_utc, expires_at_utc, state) "
            f"VALUES ({', '.join([p] * 13)})",
            (
                TEAM, "note_bob_1", "record:knowledge_page:team:roadmap", "", "req_b1", "root_b1", BOB,
                "ag_b", "task_b1", "Bob note", format_storage_utc(live_now), "", NoteState.ACTIVE.value,
            ),
        )
        conn.commit()

    deleted = dep.delete_person_records(ALICE)
    assert deleted[WORK_CLAIMS_TABLE] == 2
    assert deleted[WORK_CLAIM_RESOURCES_TABLE] == 2
    assert deleted[WORK_WAITS_TABLE] == 1
    assert deleted[PENDING_WAIT_ENDS_TABLE] == 1
    assert deleted[RESOURCE_NOTES_TABLE] == 1

    with coord.connect() as conn:
        claims_left = {
            str(r[0]): (str(r[1]), str(r[2]))
            for r in conn.execute(f"SELECT claim_id, person_id, state FROM {WORK_CLAIMS_TABLE}").fetchall()
        }
        waits_left = {
            str(r[0]): (str(r[1]), str(r[2]), str(r[3]))
            for r in conn.execute(
                f"SELECT wait_id, state, ended_why, granted_claim_id FROM {WORK_WAITS_TABLE}"
            ).fetchall()
        }
        pwe_left = {
            str(r[0]): json.loads(str(r[1]))
            for r in conn.execute(f"SELECT wait_id, ended_json FROM {PENDING_WAIT_ENDS_TABLE}").fetchall()
        }
        notes_left = [str(r[0]) for r in conn.execute(f"SELECT note_id FROM {RESOURCE_NOTES_TABLE}").fetchall()]

    # C22: Bob's queued wait_bob_team is granted in the same transaction with wait.ended(claim_granted) staged!
    assert waits_left["wait_bob_team"][:2] == (WaitState.GRANTED.value, "claim_granted")
    granted_id = waits_left["wait_bob_team"][2]
    assert granted_id and granted_id in claims_left
    assert set(claims_left) == {"clm_bob_personal", granted_id}
    assert claims_left[granted_id] == (BOB, ClaimState.ACTIVE.value)
    assert pwe_left["wait_bob_team"]["why"] == "claim_granted"
    assert pwe_left["wait_bob_team"]["claim"]["claim_id"] == granted_id
    assert pwe_left["wait_bob_team"]["claim"]["resources"] == ["record:knowledge_page:team:roadmap"]
    assert pwe_left["wait_bob_team"]["notes_total"] == 1
    # C22: wait targeting Alice's request ends with request_ended and stages wait.ended.
    assert waits_left["wait_bob_on_alice_req"][:2] == (WaitState.ENDED.value, "request_ended")
    assert pwe_left["wait_bob_on_alice_req"] == {"why": "request_ended", "other_root_task_id": "root_a1"}
    assert notes_left == ["note_bob_1"]


def test_cp3_person_departure_cleanup_sqlite(tmp_path: Path) -> None:
    _seed_departure_and_verify(_sqlite_settings(tmp_path, "cp3_departure.db"), SQLITE)


def _seed_retention_and_verify(settings: StorageSettings, dialect: SqlDialect) -> None:
    from storage.change_ledger import prune as prune_ledger
    from storage.manager_retention import build_manager_retention_handlers
    from storage.retention_rules import RetentionProcess, rules_for_owner
    from storage.retention_runner import run_retention_pass

    coord = create_coordination_repository(settings)
    p = dialect.bind
    old = NOW - timedelta(days=10)
    recent = NOW - timedelta(days=2)

    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, dialect, TEAM)
        # Claims: 1 old ended (prune), 1 stale active whose ends_at passed >7d ago (prune, C23),
        # 1 recent ended (keep), 1 live active with future ends_at (keep).
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_old_ended", request_id="r1", root_task_id="rt1",
            person_id=ALICE, agent_id="ag1", task_id="t1", reason="old",
            resources=["record:knowledge_page:team:old"], created_at=old, ends_at=old + timedelta(minutes=15),
        )
        conn.execute(
            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} WHERE team_id = {p} AND claim_id = {p}",
            (ClaimState.ENDED.value, format_storage_utc(old), TEAM, "clm_old_ended"),
        )
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_stale_active", request_id="r1b", root_task_id="rt1b",
            person_id=ALICE, agent_id="ag1", task_id="t1b", reason="stale active",
            resources=["record:knowledge_page:team:stale-active"], created_at=old, ends_at=old + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_recent_ended", request_id="r2", root_task_id="rt2",
            person_id=ALICE, agent_id="ag1", task_id="t2", reason="recent",
            resources=["record:knowledge_page:team:recent"], created_at=recent, ends_at=recent + timedelta(minutes=15),
        )
        conn.execute(
            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} WHERE team_id = {p} AND claim_id = {p}",
            (ClaimState.RELEASED.value, format_storage_utc(recent), TEAM, "clm_recent_ended"),
        )
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_active_old", request_id="r3", root_task_id="rt3",
            person_id=ALICE, agent_id="ag1", task_id="t3", reason="active",
            resources=["record:knowledge_page:team:active"], created_at=old, ends_at=NOW + timedelta(minutes=15),
        )

        # Waits:
        # - wait_old_pub: old ended + published outbox -> PRUNE both wait and pending row.
        # - wait_old_unpub: old ended + UNPUBLISHED outbox -> KEEP both!
        # - wait_recent: recent ended -> KEEP.
        # - wait_active: active -> KEEP.
        for wid, ts, state, pub in (
            ("wait_old_pub", old, WaitState.ENDED.value, format_storage_utc(old)),
            ("wait_old_unpub", old, WaitState.ENDED.value, ""),
            ("wait_recent", recent, WaitState.ENDED.value, format_storage_utc(recent)),
            ("wait_active", old, WaitState.WAITING.value, None),
        ):
            insert_wait_tx(
                conn, dialect, team_id=TEAM, wait_id=wid, request_id="rw", root_task_id="rtw",
                task_id="tw", person_id=ALICE, agent_id="ag1", target_type="resource",
                resource_key=f"record:knowledge_page:team:{wid.replace('_', '-')}", reason="w", created_at=ts,
                ends_by=NOW + timedelta(minutes=30) if state == WaitState.WAITING.value else ts + timedelta(minutes=10),
            )
            if state != WaitState.WAITING.value:
                conn.execute(
                    f"UPDATE {WORK_WAITS_TABLE} SET state = {p}, ended_why = 'expired', ended_at_utc = {p} "
                    f"WHERE team_id = {p} AND wait_id = {p}",
                    (state, format_storage_utc(ts), TEAM, wid),
                )
            if pub is not None:
                conn.execute(
                    f"INSERT INTO {PENDING_WAIT_ENDS_TABLE} "
                    "(team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc) "
                    f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})",
                    (TEAM, wid, "rtw", "tw", "ag1", '{"why":"expired"}', format_storage_utc(ts), pub),
                )

        # Standalone old published outbox row -> PRUNE.
        conn.execute(
            f"INSERT INTO {PENDING_WAIT_ENDS_TABLE} "
            "(team_id, wait_id, root_task_id, task_id, agent_id, ended_json, created_at_utc, published_at_utc) "
            f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})",
            (TEAM, "wait_orphan_pub", "rtw", "tw", "ag1", '{"why":"expired"}', format_storage_utc(old), format_storage_utc(old)),
        )

        # Notes: old expired (prune), old non-active (prune), active no-expiry (keep), recent expired (keep).
        for nid, written, expires, st in (
            ("note_old_exp", old, format_storage_utc(old), NoteState.ACTIVE.value),
            ("note_old_removed", old, "", NoteState.REMOVED.value),
            ("note_active_open", old, "", NoteState.ACTIVE.value),
            ("note_recent_exp", recent, format_storage_utc(recent), NoteState.ACTIVE.value),
        ):
            conn.execute(
                f"INSERT INTO {RESOURCE_NOTES_TABLE} "
                "(team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id, "
                "agent_id, task_id, text, written_at_utc, expires_at_utc, state) "
                f"VALUES ({', '.join([p] * 13)})",
                (
                    TEAM, nid, "record:knowledge_page:team:notes", "", "rn", "rtn", ALICE,
                    "ag1", "tn", nid, format_storage_utc(written), expires, st,
                ),
            )
        conn.commit()

    rule = next(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id == "shared_work_coordination")
    handlers = build_manager_retention_handlers(settings)

    # 1. Dry-run counts eligible rows without deleting anything.
    dry_res = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers=handlers,
        group_days={},
        dry_run_override=True,
        now=NOW,
    )
    assert dry_res.succeeded is True
    dry_out = dry_res.outcomes[0]
    assert dry_out.rows == 2
    assert dry_out.related_rows == {
        WORK_CLAIM_RESOURCES_TABLE: 2,
        WORK_WAITS_TABLE: 1,
        PENDING_WAIT_ENDS_TABLE: 2,
        RESOURCE_NOTES_TABLE: 2,
    }

    # 2. Live pass deletes only eligible rows and keeps all protected/active/recent rows.
    live_res = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers=handlers,
        group_days={},
        dry_run_override=False,
        now=NOW,
    )
    assert live_res.succeeded is True
    live_out = live_res.outcomes[0]
    assert live_out.rows == 2
    assert live_out.related_rows == {
        WORK_CLAIM_RESOURCES_TABLE: 2,
        WORK_WAITS_TABLE: 1,
        PENDING_WAIT_ENDS_TABLE: 2,
        RESOURCE_NOTES_TABLE: 2,
    }

    with coord.connect() as conn:
        claims_left = {str(r[0]) for r in conn.execute(f"SELECT claim_id FROM {WORK_CLAIMS_TABLE}").fetchall()}
        waits_left = {str(r[0]) for r in conn.execute(f"SELECT wait_id FROM {WORK_WAITS_TABLE}").fetchall()}
        pwe_left = {str(r[0]) for r in conn.execute(f"SELECT wait_id FROM {PENDING_WAIT_ENDS_TABLE}").fetchall()}
        notes_left = {str(r[0]) for r in conn.execute(f"SELECT note_id FROM {RESOURCE_NOTES_TABLE}").fetchall()}

    assert claims_left == {"clm_recent_ended", "clm_active_old"}
    assert waits_left == {"wait_old_unpub", "wait_recent", "wait_active"}
    assert pwe_left == {"wait_old_unpub", "wait_recent"}
    assert notes_left == {"note_active_open", "note_recent_exp"}

    # 3. C23: change_ledger.prune() leaves coordination pruning to the batched retention rule (no per-close scan).
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, dialect, TEAM)
        insert_claim_tx(
            conn, dialect, team_id=TEAM, claim_id="clm_not_touched_by_close", request_id="r_lp", root_task_id="rt_lp",
            person_id=ALICE, agent_id="ag1", task_id="t_lp", reason="old",
            resources=["record:knowledge_page:team:lp"], created_at=old, ends_at=old + timedelta(minutes=15),
        )
        conn.execute(
            f"UPDATE {WORK_CLAIMS_TABLE} SET state = {p}, ended_at_utc = {p} WHERE team_id = {p} AND claim_id = {p}",
            (ClaimState.ENDED.value, format_storage_utc(old), TEAM, "clm_not_touched_by_close"),
        )
        prune_ledger(conn, dialect, team_id=TEAM, before=NOW - timedelta(days=7))
        conn.commit()
        rem = {str(r[0]) for r in conn.execute(f"SELECT claim_id FROM {WORK_CLAIMS_TABLE}").fetchall()}
    assert "clm_not_touched_by_close" in rem


def test_cp3_retention_pruning_sqlite(tmp_path: Path) -> None:
    _seed_retention_and_verify(_sqlite_settings(tmp_path, "cp3_retention.db"), SQLITE)


@pytest.mark.live
@pytest.mark.postgres
def test_cp3_person_departure_and_retention_postgres() -> None:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    settings = _postgres_settings(dsn)
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        for tbl in (
            PENDING_WAIT_ENDS_TABLE,
            WORK_WAITS_TABLE,
            RESOURCE_NOTES_TABLE,
            WORK_CLAIM_RESOURCES_TABLE,
            WORK_CLAIMS_TABLE,
            COORDINATION_LOCKS_TABLE,
            "change_requests",
            "change_ledger",
            "change_reviews",
            "change_cases",
            "change_ledger_positions",
            "operation_outcomes",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        conn.commit()
    _seed_departure_and_verify(settings, POSTGRES)
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        for tbl in (
            PENDING_WAIT_ENDS_TABLE,
            WORK_WAITS_TABLE,
            RESOURCE_NOTES_TABLE,
            WORK_CLAIM_RESOURCES_TABLE,
            WORK_CLAIMS_TABLE,
            COORDINATION_LOCKS_TABLE,
        ):
            conn.execute(f"TRUNCATE TABLE {tbl}")
        conn.commit()
    _seed_retention_and_verify(settings, POSTGRES)


def test_pr298_f1_f2_f3_f6_f7_storage_regressions(tmp_path: Path) -> None:
    """PR #298 regressions: F1 (from_slug), F2 (PERSON writer exempt from record_busy),
    F3 (deleted objectives excluded), F6 (multi-resource resources_json), F7 (archive knowledge page)."""

    from custom_messages.records.objectives import ObjectiveRecord
    from custom_messages.records.knowledge import (
        KnowledgeActor,
        PageChange,
        PageDraft,
        PageKey,
        PageMerge,
    )
    from ua_kernel.knowledge.vocabulary import ActorKind, ChangeKind, KnowledgeSpace, PageStatus
    from storage.coordination_repository import (
        claim_record_from_row,
        grant_eligible_waits_tx,
        record_exists_readonly,
    )
    from storage.knowledge_repository import create_knowledge_repository
    from storage.objective_changes import ObjectiveWriter
    from storage.objective_repository import create_objective_repository

    def _pc(
        key: PageKey,
        actor: KnowledgeActor,
        page_draft: PageDraft,
        *,
        base_revision: int = 0,
        status: PageStatus = PageStatus.ACTIVE,
        kind: ChangeKind | None = None,
    ) -> PageChange:
        return PageChange(
            key=key,
            base_revision=base_revision,
            draft=page_draft,
            status=status,
            change_kind=kind or (ChangeKind.CREATE if base_revision == 0 else ChangeKind.EDIT),
            change_summary="test",
            actor=actor,
            link_targets=(),
            fingerprint=f"fp_{key.slug}_{base_revision}_{status.value}",
        )

    settings = _sqlite_settings(tmp_path / "pr298_store.db")
    coord = create_coordination_repository(settings)
    kb = create_knowledge_repository(settings)
    objs = create_objective_repository(settings)

    actor_a = KnowledgeActor(
        kind=ActorKind.AGENT,
        actor_id="ag_a",
        team_id=TEAM,
        work_person_id=ALICE,
        request_id="req_a",
        work_id="req_a",
    )
    draft = PageDraft(title="Guide", page_type="guide", summary="s", tags=("t",), body="Hello world", topic_path="")
    src_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, slug="old-slug", owner_person_id="")
    dst_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, slug="new-slug", owner_person_id="")
    arch_key = PageKey(team_id=TEAM, space=KnowledgeSpace.TEAM, slug="arch-slug", owner_person_id="")

    src_page = kb.apply_page_change(_pc(src_key, actor_a, draft), limits=None, now=NOW)
    dst_page = kb.apply_page_change(_pc(dst_key, actor_a, draft), limits=None, now=NOW)
    arch_page = kb.apply_page_change(_pc(arch_key, actor_a, draft), limits=None, now=NOW)
    kb.merge_pages(
        PageMerge(
            source=_pc(src_key, actor_a, draft, base_revision=src_page.revision, status=PageStatus.ARCHIVED, kind=ChangeKind.MERGE),
            target=_pc(dst_key, actor_a, draft, base_revision=dst_page.revision, kind=ChangeKind.MERGE),
            refuse_frozen=False,
        ),
        now=NOW,
    )

    # F1: knowledge_redirects uses from_slug (not old_slug): brand-new slug returns True, merged slug returns False.
    with coord.connect() as conn:
        assert (
            record_exists_readonly(
                conn, SQLITE, team_id=TEAM, resource_key="record:knowledge_page:team:brand-new", person_scope="", now=NOW
            )
            is True
        )
        assert (
            record_exists_readonly(
                conn, SQLITE, team_id=TEAM, resource_key="record:knowledge_page:team:old-slug", person_scope="", now=NOW
            )
            is False
        )

    # F7: archiving a knowledge page calls on_record_removed, ending active claims and waits immediately.
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_arch", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="editing arch",
            resources=["record:knowledge_page:team:arch-slug"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_arch", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key="record:knowledge_page:team:arch-slug", reason="waiting arch",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        conn.commit()
    kb.apply_page_change(
        _pc(arch_key, actor_a, draft, base_revision=arch_page.revision, status=PageStatus.ARCHIVED),
        limits=None,
        now=NOW,
    )
    with coord.connect() as conn:
        assert (
            record_exists_readonly(
                conn, SQLITE, team_id=TEAM, resource_key="record:knowledge_page:team:arch-slug", person_scope="", now=NOW
            )
            is False
        )
        clm_state = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?", (TEAM, "clm_arch")
        ).fetchone()
        assert clm_state is not None and str(clm_state[0]) == "ended"
        pending = list_pending_wait_ends(conn, SQLITE, team_id=TEAM)
        assert any(p.wait_id == "wait_arch" and p.ended == {"why": "record_removed"} for p in pending)

    # F2 + F3: Person can pause and delete an Objective claimed by an agent; deleted Objective is not live.
    live_now = datetime.now(timezone.utc)
    obj_rec = ObjectiveRecord(
        objective_id="obj_f2_f3",
        owner_agent_id="lead_1",
        title="Quarterly plan",
        desired_outcome="Ship Q1",
        why="test",
        horizon="finite",
        created_at=live_now.isoformat(),
        updated_at=live_now.isoformat(),
    )
    ow_a = ObjectiveWriter(team_id=TEAM, writer=work_writer(person_id=ALICE, request_id="req_a", checked=True))
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=live_now, root_task_id="root_a")
        conn.commit()
    objs.insert_objective(obj_rec, writer=ow_a)
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_obj_f2", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="updating objective",
            resources=["record:objective:obj_f2_f3"],
            created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        conn.commit()
    # F2: ChangeWriterKind.PERSON succeeds even while agent holds live claim!
    person_writer = ObjectiveWriter.person(TEAM, ALICE)

    def _pause_obj(o: ObjectiveRecord) -> bool:
        o.status = ObjectiveStatus.PAUSED
        o.updated_at = (live_now + timedelta(seconds=1)).isoformat()
        return True

    def _delete_obj(o: ObjectiveRecord) -> bool:
        o.status = ObjectiveStatus.DELETED
        o.deleted_at = (live_now + timedelta(seconds=2)).isoformat()
        o.updated_at = (live_now + timedelta(seconds=2)).isoformat()
        return True

    paused = objs.change_objective("obj_f2_f3", change=_pause_obj, owner_agent_id="lead_1", writer=person_writer)
    assert paused is not None and paused.status is ObjectiveStatus.PAUSED
    deleted = objs.change_objective("obj_f2_f3", change=_delete_obj, owner_agent_id="lead_1", writer=person_writer)
    assert deleted is not None and deleted.status is ObjectiveStatus.DELETED

    # F3 + F8 (C75): record_exists_readonly returns False for status='deleted' Objectives,
    # AND grant_eligible_waits_tx ends BOTH a shadowing unexpired live claim AND pending waits
    # with record_removed (never granting a claim on a removed record).
    with coord.connect() as conn:
        assert (
            record_exists_readonly(
                conn, SQLITE, team_id=TEAM, resource_key="record:objective:obj_f2_f3", person_scope="", now=live_now
            )
            is False
        )
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        # Re-seed a shadowing unexpired live claim + wait on the already-deleted Objective (F8 scenario)!
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_shadow_del_obj", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="stale unexpired shadow claim",
            resources=["record:objective:obj_f2_f3"],
            created_at=live_now, ends_at=live_now + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_del_obj", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key="record:objective:obj_f2_f3", reason="waiting deleted obj",
            created_at=live_now, ends_by=live_now + timedelta(minutes=30),
        )
        grants = grant_eligible_waits_tx(
            conn, SQLITE, team_id=TEAM, freed_resources=[("record:objective:obj_f2_f3", "")], now=live_now
        )
        conn.commit()
        assert grants == []
        shadow_state = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?", (TEAM, "clm_shadow_del_obj")
        ).fetchone()
        assert shadow_state is not None and str(shadow_state[0]) == "ended"
        pending = list_pending_wait_ends(conn, SQLITE, team_id=TEAM)
        assert any(p.wait_id == "wait_del_obj" and p.ended == {"why": "record_removed"} for p in pending)

    # F6: partial on_record_removed on multi-resource claim updates work_claims.resources_json!
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_multi_f6", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="two schedules",
            resources=["record:schedule:s1", "record:schedule:s2"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        on_record_removed(conn, SQLITE, team_id=TEAM, resource_key="record:schedule:s1", person_scope="", now=NOW)
        row = conn.execute(
            f"""
            SELECT team_id, claim_id, request_id, root_task_id, person_id, agent_id, task_id,
                   reason, resources_json, created_at_utc, ends_at_utc, extensions_used, state, ended_at_utc
            FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?
            """,
            (TEAM, "clm_multi_f6"),
        ).fetchone()
        conn.commit()
    assert row is not None
    updated_claim = claim_record_from_row(row)
    assert updated_claim.state is ClaimState.ACTIVE
    assert updated_claim.resources == ("record:schedule:s2",)



