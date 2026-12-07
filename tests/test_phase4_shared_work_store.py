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

from custom_messages.enums import ChangeRecordKind
from storage.backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import (
    CHANGE_REQUESTS_TABLE,
    RequestState,
    ensure_ledger_tables,
    open_request,
)
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.coordination_repository import (
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TITLE_COLUMN,
    ClaimState,
    CoordinationRepository,
    NoteState,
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
    is_file_key,
    is_folder_key,
    is_person_space_key,
    list_resource_notes,
    next_wait_seq,
    person_scope_for_key,
    prefix_upper_bound,
    record_ref_to_resource_key,
    resource_relation,
    validate_resource_key,
)
from storage.postgres_connection import KNOWLEDGE_WRITE_LOCK_KEY, connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import table_column_names

TEAM = "team_coord_cp1"
ALICE = "person_alice"
BOB = "person_bob"
NOW = datetime(2026, 12, 7, 18, 0, 0, tzinfo=timezone.utc)


def _sqlite_repo(tmp_path: Path) -> CoordinationRepository:
    settings = StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / "manager.db")),
    )
    return create_coordination_repository(settings)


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

    assert record_ref_to_resource_key(ChangeRecordKind.FILE, "team/a.md") == ("file:team/a.md", "")
    assert record_ref_to_resource_key(ChangeRecordKind.KNOWLEDGE_PAGE, "personal:alice:trip", person_id=ALICE) == (
        "record:knowledge_page:personal:trip",
        "alice",
    )
    assert record_ref_to_resource_key(ChangeRecordKind.MEMORY_FACT, "usermem:7", person_id=ALICE) == (
        "record:memory_fact:usermem:7",
        ALICE,
    )
    assert record_ref_to_resource_key(ChangeRecordKind.MEMORY_FACT, "coremem:9") == (
        "record:memory_fact:coremem:9",
        "",
    )
    assert record_ref_to_resource_key(ChangeRecordKind.SCHEDULE, "sched_1") == ("record:schedule:sched_1", "")
    assert record_ref_to_resource_key(ChangeRecordKind.OBJECTIVE, "obj_1") == ("record:objective:obj_1", "")
    assert record_ref_to_resource_key(ChangeRecordKind.HEARTBEAT_ITEM, "hb_1") == ("record:heartbeat_item:hb_1", "")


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

    repo.update_request_metadata(
        team_id=TEAM,
        request_id="req_legacy",
        kind=RequestKind.PARALLEL_THREAD.value,
        title="Q3 report draft",
        last_activity="Drafting summary",
        last_activity_at=NOW + timedelta(seconds=10),
    )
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

    # 3. C10 canonical lock order concurrency check on real PG 19:
    #    store advisory lock -> lock_team_coordination racing pure lock_team_coordination workers.
    def _worker(with_store_lock: bool) -> int:
        with repo.connect() as c:
            c.begin_write()
            if with_store_lock:
                c.execute("SELECT pg_advisory_xact_lock(%s)", (KNOWLEDGE_WRITE_LOCK_KEY,))
            seq = next_wait_seq(c, POSTGRES, pg_team)
            c.commit()
            return seq

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i % 2 == 0) for i in range(16)]
        seqs = sorted(f.result(timeout=15) for f in futs)
    assert seqs == list(range(1, 17))
