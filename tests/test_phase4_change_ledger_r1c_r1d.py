"""Phase 4 Step 7 — Change ledger R2/R1d schema, single-use Use-this-change, escalation, and ChangeCaseStore tests.

Covers CP1 ledger core guarantees (A1, C02, C03, C04, C07) on SQLite (and PostgreSQL
when ``LIVE_TEST_POSTGRES_DSN`` is set). R1c store/file and R1d context tests append in CP2.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from custom_messages.enums import ChangeRecordKind, ChangeRefusal
from custom_messages.records.knowledge import KnowledgeError
from knowledge_base.service import DraftInput, KnowledgeService
from runtime_settings.knowledge import KnowledgeSettings
from storage.change_cases import ChangeCaseStore
from storage.change_ledger import (
    BRIEF_VALUE_LIMIT,
    ESCALATION_WINDOW,
    LEDGER_RETENTION,
    CaseState,
    ChangeRefused,
    ChangeRequestStore,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    advance_noticed_positions,
    check_change,
    open_request,
    planned_values_digest,
    prune,
    record_change,
    save_review,
    unnoticed_changes,
)
from storage.change_ledger_schema import (
    CHANGE_CASES_TABLE,
    CHANGE_LEDGER_TABLE,
    CHANGE_REQUESTS_TABLE,
    CHANGE_REVIEWS_TABLE,
    RequestState,
)
from storage.config import StorageSettings, resolve_storage_settings
from storage.knowledge_repository import create_knowledge_repository
from storage.person_departure_repository import PersonDepartureRepository
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import create_pinned_memory_repository, pinned_memory_record_digest
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from tests.knowledge_support import NOW, TEAM, agent, person

ALICE = "alice"
BOB = "bob"
PAGE = "personal/trip"


def _sqlite_settings(tmp_path: Path, name: str = "ledger.db") -> StorageSettings:
    return resolve_storage_settings(None, sqlite_fallback_path=str(tmp_path / name))


def _knowledge_service(settings: StorageSettings, *, now: datetime = NOW) -> KnowledgeService:
    limits = {"page_edits_per_agent": 100, "edit_war_edits": 100, "recent_revisions_compared": 1}
    return KnowledgeService(
        create_knowledge_repository(settings),
        settings=KnowledgeSettings(limits=limits),
        clock=lambda: now,
    )


def _req_actor(request_id: str, actor_id: str = "agent_1", who: str = ALICE):
    return agent(actor_id, person=who, work_id=request_id, request_id=request_id, conflict_checks=True)


def _req_writer(request_id: str, person_id: str = ALICE) -> ChangeWriter:
    return ChangeWriter(ChangeWriterKind.REQUEST, request_id=request_id, person_id=person_id, checked=True)


def test_in_place_upgrade_from_r1b_adds_columns_drops_legacy_unique_and_keeps_rows(tmp_path: Path) -> None:
    """An R1b database with the legacy 5-column UNIQUE constraint upgrades in place without losing rows."""

    settings = _sqlite_settings(tmp_path, "legacy_r1b.db")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        conn.execute(
            """
            CREATE TABLE change_ledger_positions (team_id TEXT PRIMARY KEY, position INTEGER NOT NULL)
            """
        )
        conn.execute(
            """
            CREATE TABLE change_ledger (
                team_id TEXT NOT NULL, position INTEGER NOT NULL,
                record_kind TEXT NOT NULL, record_key TEXT NOT NULL,
                change_type TEXT NOT NULL, writer_kind TEXT NOT NULL,
                request_id TEXT NOT NULL DEFAULT '', person_id TEXT NOT NULL DEFAULT '',
                version TEXT NOT NULL DEFAULT '', checked INTEGER NOT NULL DEFAULT 1,
                changed_at_utc TEXT NOT NULL, changed_fields TEXT NOT NULL,
                PRIMARY KEY (team_id, position)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_requests (
                team_id TEXT NOT NULL, request_id TEXT NOT NULL,
                person_id TEXT NOT NULL DEFAULT '', start_position INTEGER NOT NULL,
                state TEXT NOT NULL, opened_at_utc TEXT NOT NULL,
                closed_at_utc TEXT NOT NULL DEFAULT '', token_digest TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (team_id, request_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_reviews (
                team_id TEXT NOT NULL, request_id TEXT NOT NULL,
                record_kind TEXT NOT NULL, record_key TEXT NOT NULL,
                person_id TEXT NOT NULL DEFAULT '', reviewed_position INTEGER NOT NULL,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (team_id, request_id, record_kind, record_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_cases (
                team_id TEXT NOT NULL, request_id TEXT NOT NULL,
                record_kind TEXT NOT NULL, record_key TEXT NOT NULL,
                case_id TEXT NOT NULL, shown_position INTEGER NOT NULL,
                person_id TEXT NOT NULL DEFAULT '', state TEXT NOT NULL,
                opened_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (team_id, case_id),
                UNIQUE (team_id, request_id, record_kind, record_key, shown_position)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO change_cases (
                team_id, request_id, record_kind, record_key, case_id, shown_position,
                person_id, state, opened_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (TEAM, "req_1", "memory_fact", "fact_1", "case_old", 5, ALICE, "kept", NOW.isoformat(), NOW.isoformat()),
        )
        conn.commit()

    # Upgrading in place adds all new columns and drops the legacy 5-column UNIQUE constraint.
    cases = ChangeCaseStore(settings)
    preserved = cases.get_case(TEAM, "case_old")
    assert preserved is not None
    assert preserved.state is CaseState.KEPT
    assert preserved.opened_by == "conflict"

    # A second case at the same shown_position=5 succeeds after upgrade (C03).
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        conn.execute(
            """
            INSERT INTO change_cases (
                team_id, request_id, record_kind, record_key, case_id, shown_position,
                person_id, state, opened_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (TEAM, "req_1", "memory_fact", "fact_1", "case_new", 5, ALICE, "open", NOW.isoformat(), NOW.isoformat()),
        )
        conn.commit()
        review_cols = {row[1] for row in conn.execute("PRAGMA table_info(change_reviews)").fetchall()}
        assert "noticed_position" in review_cols
        case_cols = {row[1] for row in conn.execute("PRAGMA table_info(change_cases)").fetchall()}
        for expected in ("version_shown", "planned_fields", "planned_digest", "decision", "decided_by", "decided_at_utc"):
            assert expected in case_cols


def test_use_this_change_is_single_use_exact_version_and_digest_on_knowledge_pages(tmp_path: Path) -> None:
    """C02: Knowledge pages supply real version_shown; Use this change works once at exact version & values."""

    settings = _sqlite_settings(tmp_path, "kb_use_change.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)

    # B changes body -> rev 2.
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)

    # A tries to change body to Tuesday -> refused with brief & case_id.
    with pytest.raises(KnowledgeError) as err:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    assert err.value.code == ChangeRefusal.CHANGE_CONFLICT
    case_id = err.value.details["case_id"]
    stored = cases.get_case(TEAM, case_id)
    assert stored is not None
    assert stored.version_shown == planned_values_digest(["body"], {"body": "Wednesday"})
    assert stored.planned_fields == ("body",)
    assert stored.planned_digest != ""

    # Open review and approve Use this change.
    opened, transitioned = cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_kb_1",
        question="Keep Tuesday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    assert transitioned and opened is not None
    decided, won = cases.record_decision(
        team_id=TEAM,
        review_request_id="cr_kb_1",
        choice="use_change",
        decided_by=ALICE,
        note="Use Tuesday",
        now=NOW + timedelta(seconds=5),
    )
    assert won and decided is not None and decided.state is CaseState.USED

    # Wrong planned value does NOT match digest and leaves approval unused!
    with pytest.raises(KnowledgeError) as mismatch:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Thursday"), base_revision=2)
    assert mismatch.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    still_unused = cases.get_case(TEAM, case_id)
    assert still_unused is not None and still_unused.used_at_utc == ""

    # Exact planned value at exact version 2 succeeds once!
    saved = svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    assert saved.page is not None and saved.page.body == "Tuesday" and saved.page.revision == 3
    consumed = cases.get_case(TEAM, case_id)
    assert consumed is not None and consumed.used_at_utc != ""

    # Repeating an overlapping write after consumption is refused (single-use exhausted!).
    with pytest.raises(KnowledgeError) as second:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday again"), base_revision=3)
    assert second.value.code == ChangeRefusal.NEEDS_PERSON_DECISION


def test_use_this_change_rejects_uncounted_version_drift_on_memory_fact(tmp_path: Path) -> None:
    """C02: An uncounted (system) write between decision and re-send invalidates Use this change on memory facts."""

    settings = _sqlite_settings(tmp_path, "mem_use_change.db")
    repo = create_pinned_memory_repository(settings)
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    t0 = datetime.now(timezone.utc)
    created = repo.create_usermem(
        canonical_user_id=ALICE,
        fact_text="Depart Monday",
        capacity=100,
        writer=MemoryWriter(TEAM, ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE)),
    )
    mem_id = int(created.fact.memory_id)
    digest_v1 = pinned_memory_record_digest(created.fact)

    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=t0)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=t0)

    # B updates fact -> v2.
    updated_b = repo.replace_usermem(
        canonical_user_id=ALICE,
        memory_id=mem_id,
        fact_text="Depart Wednesday",
        expected_record_digest=digest_v1,
        writer=MemoryWriter(TEAM, _req_writer("req_b")),
    )
    assert updated_b is not None
    digest_v2 = pinned_memory_record_digest(updated_b.fact)

    # A tries to write Tuesday at v2 -> refused with brief storing version_shown == digest_v2.
    with pytest.raises(ChangeRefused) as err:
        repo.replace_usermem(
            canonical_user_id=ALICE,
            memory_id=mem_id,
            fact_text="Depart Tuesday",
            expected_record_digest=digest_v2,
            writer=MemoryWriter(TEAM, _req_writer("req_a")),
        )
    assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
    case_id = str(err.value.details["case_id"])
    stored = cases.get_case(TEAM, case_id)
    assert stored is not None
    assert stored.version_shown == planned_values_digest(["fact_text"], {"fact_text": "Depart Wednesday"})
    assert stored.planned_fields == ("fact_text",)

    # Person approves Use this change.
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_mem_1",
        question="Use Tuesday?",
        expires_at=t0 + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=t0,
    )
    cases.record_decision(
        team_id=TEAM,
        review_request_id="cr_mem_1",
        choice="use_change",
        decided_by=ALICE,
        note="",
        now=t0,
    )

    # Uncounted system upkeep edits the fact -> v3 (no counted ledger change!).
    sys_upd = repo.replace_usermem(
        canonical_user_id=ALICE,
        memory_id=mem_id,
        fact_text="Depart Friday (system normalized)",
        expected_record_digest=digest_v2,
        writer=MemoryWriter.system(TEAM),
    )
    assert sys_upd is not None
    digest_v3 = pinned_memory_record_digest(sys_upd.fact)
    assert digest_v3 != digest_v2

    # A re-sends against v3: Use-this-change MUST fail version check and remain unused!
    with pytest.raises(ChangeRefused) as drift:
        repo.replace_usermem(
            canonical_user_id=ALICE,
            memory_id=mem_id,
            fact_text="Depart Tuesday",
            expected_record_digest=digest_v3,
            writer=MemoryWriter(TEAM, _req_writer("req_a")),
        )
    assert drift.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    still_unused = cases.get_case(TEAM, case_id)
    assert still_unused is not None and still_unused.used_at_utc == ""


def test_empty_version_cannot_consume_use_this_change(tmp_path: Path) -> None:
    """C02: Empty version_shown or current_version refuses Use-this-change exemption."""

    settings = _sqlite_settings(tmp_path, "empty_ver.db")
    ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    rec = RecordRef(ChangeRecordKind.SCHEDULE, "sched_1")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_b"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning", fields=frozenset({"message"})),
            version="v2",
            now=NOW,
        )
        conn.commit()
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        with pytest.raises(ChangeRefused) as err:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=_req_writer("req_a"),
                change=PlannedChange(
                    rec,
                    ChangeType.CHANGE,
                    label="Morning",
                    fields=frozenset({"message"}),
                    current={"message": "B"},
                    planned={"message": "A"},
                    current_version="",
                ),
                now=NOW,
            )
        review = err.value.review
        conn.rollback()
    assert review is not None
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        save_review(conn, SQLITE, review)
        conn.commit()
    cases.open_review(
        team_id=TEAM,
        case_id=review.case_id,
        review_request_id="cr_empty",
        question="Use A?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_empty", choice="use_change", decided_by=ALICE, note="", now=NOW
    )
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        with pytest.raises(ChangeRefused) as refused:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=_req_writer("req_a"),
                change=PlannedChange(
                    rec,
                    ChangeType.CHANGE,
                    label="Morning",
                    fields=frozenset({"message"}),
                    current={"message": "B"},
                    planned={"message": "A"},
                    current_version="",
                ),
                now=NOW,
            )
        assert refused.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        conn.rollback()


def test_c03_post_decision_overlap_opens_new_case_and_pre_ask_revision_refreshes_open_case(tmp_path: Path) -> None:
    """C03: Revising values before asking refreshes open case; keep_current -> overlapping retry opens new askable case."""

    settings = _sqlite_settings(tmp_path, "c03_cases.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)

    # First refusal opens case with P1 ("Tuesday").
    with pytest.raises(KnowledgeError) as first:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    case_1_id = first.value.details["case_id"]
    c1 = cases.get_case(TEAM, case_1_id)
    assert c1 is not None
    assert c1.brief_dict()["you_planned"] == {"body": "Tuesday"}
    p1_digest = c1.planned_digest

    # Agent revises plan to P2 ("Thursday") before asking -> same open case refreshes digest & brief!
    with pytest.raises(KnowledgeError) as revised:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Thursday"), base_revision=2)
    assert revised.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    assert revised.value.details["case_id"] == case_1_id
    c1_refreshed = cases.get_case(TEAM, case_1_id)
    assert c1_refreshed is not None
    assert c1_refreshed.planned_digest != p1_digest
    assert c1_refreshed.brief_dict()["you_planned"] == {"body": "Thursday"}

    # Person picks keep_current -> case_1 closes (kept).
    cases.open_review(
        team_id=TEAM,
        case_id=case_1_id,
        review_request_id="cr_c03_1",
        question="Use Thursday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c03_1", choice="keep_current", decided_by=ALICE, note="", now=NOW
    )

    # Later overlapping write gets a NEW non-empty askable case_id (not '' and not closed case_1_id).
    with pytest.raises(KnowledgeError) as follow_up:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Friday"), base_revision=2)
    assert follow_up.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    case_2_id = follow_up.value.details["case_id"]
    assert case_2_id and case_2_id != case_1_id
    c2 = cases.get_case(TEAM, case_2_id)
    assert c2 is not None and c2.state is CaseState.OPEN
    assert c2.brief_dict()["you_planned"] == {"body": "Friday"}


def test_c04_escalation_excludes_escalation_retries_and_lifts_only_on_person_decision(tmp_path: Path) -> None:
    """C04: Escalation retries do not extend the 1h window; only kept/used/stopped lifts escalation early."""

    settings = _sqlite_settings(tmp_path, "c04_escalation.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    for rid in ("req_d", "req_1", "req_2", "req_3", "req_4", "req_5"):
        reqs.open(team_id=TEAM, request_id=rid, person_id=ALICE, now=NOW)
    svc.write(_req_actor("req_d", "agent_d"), PAGE, DraftInput(body="Wednesday"), base_revision=1)

    # 3 real conflict cases open at NOW.
    case_ids = []
    for rid in ("req_1", "req_2", "req_3"):
        with pytest.raises(KnowledgeError) as err:
            svc.write(_req_actor(rid, f"agent_{rid}"), PAGE, DraftInput(title=rid), base_revision=2)
        assert err.value.code == ChangeRefusal.CHANGE_CONFLICT
        case_ids.append(err.value.details["case_id"])

    # 30 minutes later, req_4 and req_5 hit escalation and open escalation cases.
    mid_svc = _knowledge_service(settings, now=NOW + timedelta(minutes=30))
    for rid in ("req_4", "req_5"):
        with pytest.raises(KnowledgeError) as esc:
            mid_svc.write(_req_actor(rid, f"agent_{rid}"), PAGE, DraftInput(title=rid), base_revision=2)
        assert esc.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
        assert esc.value.details["escalated_until"] == (NOW + ESCALATION_WINDOW).isoformat()
        assert esc.value.details["case_id"]

    # Expiring or withdrawing a case does NOT lift escalation.
    cases.open_review(
        team_id=TEAM,
        case_id=case_ids[0],
        review_request_id="cr_esc_exp",
        question="Check?",
        expires_at=NOW + timedelta(minutes=10),
        task_id="t1",
        requester_agent_id="a1",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM,
        review_request_id="cr_esc_exp",
        choice="expired",
        decided_by="",
        note="",
        now=NOW + timedelta(minutes=31),
    )
    with pytest.raises(KnowledgeError) as still_esc:
        mid_svc.write(_req_actor("req_1", "agent_req_1"), PAGE, DraftInput(title="Still esc"), base_revision=2)
    assert still_esc.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    assert "escalated_until" in still_esc.value.details

    # After 1 hour + 1s from the 3rd real case (only 30m after req_4/req_5 retries!), escalation ends!
    after_hour = _knowledge_service(settings, now=NOW + ESCALATION_WINDOW + timedelta(seconds=1))
    saved = after_hour.write(_req_actor("req_1", "agent_req_1"), PAGE, DraftInput(title="Cleared by hour"), base_revision=2)
    assert saved.page is not None and saved.page.title == "Cleared by hour"

    # Now trigger 3 more conflicts and verify a real person decision (keep_current) lifts escalation immediately.
    t_next = NOW + timedelta(hours=2)
    svc2 = _knowledge_service(settings, now=t_next)
    for rid in ("req_x1", "req_x2", "req_x3", "req_xw"):
        reqs.open(team_id=TEAM, request_id=rid, person_id=ALICE, now=t_next)
    svc2.write(_req_actor("req_xw", "agent_xw"), PAGE, DraftInput(body="Updated"), base_revision=3)
    new_case_ids = []
    for rid in ("req_x1", "req_x2", "req_x3"):
        with pytest.raises(KnowledgeError) as err:
            svc2.write(_req_actor(rid, f"agent_{rid}"), PAGE, DraftInput(title=rid), base_revision=4)
        new_case_ids.append(err.value.details["case_id"])
    # Escalated right now.
    with pytest.raises(KnowledgeError) as esc_now:
        svc2.write(_req_actor("req_x1", "agent_req_x1"), PAGE, DraftInput(title="Blocked"), base_revision=4)
    assert "escalated_until" in esc_now.value.details

    # Person decides one case (keep_current) -> escalation lifts immediately!
    cases.open_review(
        team_id=TEAM,
        case_id=new_case_ids[1],
        review_request_id="cr_esc_lift",
        question="Keep?",
        expires_at=t_next + timedelta(days=2),
        task_id="tx2",
        requester_agent_id="ax2",
        requester_agent_type="TeamArchitect",
        now=t_next,
    )
    cases.record_decision(
        team_id=TEAM,
        review_request_id="cr_esc_lift",
        choice="keep_current",
        decided_by=ALICE,
        note="",
        now=t_next + timedelta(seconds=5),
    )
    svc3 = _knowledge_service(settings, now=t_next + timedelta(seconds=10))
    ok = svc3.write(_req_actor("req_x1", "agent_req_x1"), PAGE, DraftInput(title="Lifted by decision"), base_revision=4)
    assert ok.page is not None and ok.page.title == "Lifted by decision"


def test_brief_redaction_and_1000_char_cap(tmp_path: Path) -> None:
    """Sensitive values are redacted and long values are capped at BRIEF_VALUE_LIMIT (1000 chars)."""

    settings = _sqlite_settings(tmp_path, "redact.db")
    ChangeRequestStore(settings)
    rec = RecordRef(ChangeRecordKind.FILE, "users/alice/notes.md")
    long_body = "x" * (BRIEF_VALUE_LIMIT + 350)
    secret_plan = "api_key=sk-1234567890abcdef1234567890abcdef"
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_b"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="notes.md", fields=frozenset({"content"})),
            version="sha_v2",
            now=NOW,
        )
        conn.commit()
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        with pytest.raises(ChangeRefused) as err:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=_req_writer("req_a"),
                change=PlannedChange(
                    rec,
                    ChangeType.CHANGE,
                    label="notes.md",
                    fields=frozenset({"content"}),
                    current={"content": long_body},
                    planned={"content": secret_plan},
                    current_version="sha_v2",
                ),
                now=NOW,
            )
        brief = err.value.details["brief"]
        conn.rollback()
    assert "sk-1234567890" not in json.dumps(brief)
    assert "hidden" in brief["you_planned"]["content"].lower()
    assert len(brief["now"]["content"]) < BRIEF_VALUE_LIMIT + 80
    assert brief["now"]["content"].startswith("x" * BRIEF_VALUE_LIMIT)
    assert "shortened" in brief["now"]["content"]


def test_r1d_unnoticed_changes_query_uses_request_index_and_advances_once(tmp_path: Path) -> None:
    """C07 + R1d: unnoticed_changes uses idx_change_ledger_request and advancing noticed_position hides shown items."""

    settings = _sqlite_settings(tmp_path, "r1d_idx.db")
    ChangeRequestStore(settings)
    rec = RecordRef(ChangeRecordKind.SCHEDULE, "sched_morning")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
        # Request A writes the record first.
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_a"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning brief", fields=frozenset({"message"})),
            version="v1",
            now=NOW,
        )
        # Request B then modifies it.
        pos_b = record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_b"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning brief", fields=frozenset({"cron_expression"})),
            version="v2",
            now=NOW + timedelta(seconds=15),
        )
        conn.commit()

        # Verify SQLite uses idx_change_ledger_request (C07).
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN SELECT record_kind, record_key FROM change_ledger WHERE team_id=? AND request_id=?",
            (TEAM, "req_a"),
        ).fetchall()
        plan_text = " ".join(str(row) for row in plan_rows)
        assert "idx_change_ledger_request" in plan_text

        found = unnoticed_changes(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE)
        assert len(found) == 1
        assert found[0].record == rec
        assert found[0].record_label == "Morning brief"
        assert found[0].latest_position == pos_b
        assert found[0].writer_label == "another of your requests"

        # Advance noticed_position -> second query returns empty until a newer change arrives.
        conn.begin_write()
        advance_noticed_positions(
            conn,
            SQLITE,
            team_id=TEAM,
            request_id="req_a",
            person_id=ALICE,
            positions={rec: pos_b},
            now=NOW + timedelta(seconds=20),
        )
        conn.commit()
        assert unnoticed_changes(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE) == []

        # System upkeep does NOT trigger R1d; gateway person edit DOES.
        conn.begin_write()
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.SYSTEM),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning brief", fields=frozenset({"enabled"})),
            version="v3",
            now=NOW + timedelta(seconds=25),
        )
        conn.commit()
        assert unnoticed_changes(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE) == []

        conn.begin_write()
        pos_person = record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning brief", fields=frozenset({"message"})),
            version="v4",
            now=NOW + timedelta(seconds=30),
        )
        conn.commit()
        found2 = unnoticed_changes(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE)
        assert len(found2) == 1
        assert found2[0].latest_position == pos_person
        assert found2[0].writer_label == "you (in the app)"


def test_change_case_store_concurrent_decision_single_winner(tmp_path: Path) -> None:
    """Two concurrent decision attempts on the same asked review yield strictly one winner."""

    settings = _sqlite_settings(tmp_path, "concurrent_decide.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)
    with pytest.raises(KnowledgeError) as err:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    case_id = err.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_race",
        question="Which?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )

    barrier = threading.Barrier(2)

    def _attempt(choice: str) -> bool:
        barrier.wait()
        _rec, won = cases.record_decision(
            team_id=TEAM,
            review_request_id="cr_race",
            choice=choice,
            decided_by=ALICE,
            note="",
            now=NOW + timedelta(seconds=5),
        )
        return won

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_attempt, "keep_current")
        f2 = pool.submit(_attempt, "use_change")
        outcomes = [f1.result(), f2.result()]
    assert sorted(outcomes) == [False, True]


def test_retention_pruning_and_person_departure_cleanup(tmp_path: Path) -> None:
    """7-day pruning removes stale rows; person departure deletes all of the departed person's ledger/case rows."""

    settings = _sqlite_settings(tmp_path, "prune_depart.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_bob", person_id=BOB, now=NOW)
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)
    with pytest.raises(KnowledgeError):
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)

    # Departure of Alice deletes Alice's rows in all 4 ledger tables while keeping Bob's request row.
    departure = PersonDepartureRepository(settings)
    deleted = departure.delete_person_records(ALICE, include_objectives=False)
    assert deleted.get(CHANGE_CASES_TABLE, 0) >= 1
    assert deleted.get(CHANGE_REVIEWS_TABLE, 0) >= 1
    assert deleted.get(CHANGE_REQUESTS_TABLE, 0) >= 1
    assert deleted.get(CHANGE_LEDGER_TABLE, 0) >= 1

    with connect_sqlite(str(settings.sqlite_path)) as conn:
        for table in (CHANGE_CASES_TABLE, CHANGE_REVIEWS_TABLE, CHANGE_REQUESTS_TABLE, CHANGE_LEDGER_TABLE):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE person_id=?", (ALICE,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM change_requests WHERE person_id=?", (BOB,)).fetchone()[0] == 1

    # 7-day retention pruning deletes closed Bob request older than LEDGER_RETENTION.
    reqs.close(team_id=TEAM, request_id="req_bob", person_id=BOB, state=RequestState.ENDED, now=NOW)
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        prune(conn, SQLITE, team_id=TEAM, before=NOW + LEDGER_RETENTION + timedelta(seconds=1))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM change_requests WHERE request_id='req_bob'").fetchone()[0] == 0


def test_planned_values_digest_is_order_independent() -> None:
    """Canonical digest ignores dict key order and field list order, and changes on value changes."""

    d1 = planned_values_digest(["body", "title"], {"title": "Trip", "body": "Tuesday"})
    d2 = planned_values_digest(["title", "body"], {"body": "Tuesday", "title": "Trip"})
    d3 = planned_values_digest(["title", "body"], {"body": "Wednesday", "title": "Trip"})
    assert d1 == d2
    assert d1 != d3


def test_c09_asked_case_blocks_sibling_newer_keep_current_supersedes_and_ids_never_collide(tmp_path: Path) -> None:
    """C09: active 'asked' case refuses without sibling; newer keep_current supersedes older use_change; case ids stay unique."""

    settings = _sqlite_settings(tmp_path, "c09.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)

    # First overlap opens case 1; asking moves it to 'asked'.
    with pytest.raises(KnowledgeError) as first:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    case_1_id = first.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=case_1_id,
        review_request_id="cr_c09_1",
        question="Use Tuesday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )

    # While case 1 is 'asked', retrying with different text returns case 1 without opening a sibling or refreshing it.
    with pytest.raises(KnowledgeError) as while_asked:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Different"), base_revision=2)
    assert while_asked.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    assert while_asked.value.details["case_id"] == case_1_id
    c1_still = cases.get_case(TEAM, case_1_id)
    assert c1_still is not None
    assert c1_still.state == CaseState.ASKED.value
    assert c1_still.brief_dict()["you_planned"] == {"body": "Tuesday"}
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM change_cases WHERE request_id='req_a'").fetchone()[0] == 1

    # Person approves case 1 (use_change) for "Tuesday" at rev 2, then a newer change arrives and person chooses keep_current.
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c09_1", choice="use_change", decided_by=ALICE, note="", now=NOW + timedelta(seconds=1)
    )
    # Without consuming case 1, req_b makes a new change (rev 3) and req_a retries -> opens case 2.
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Friday"), base_revision=2)
    with pytest.raises(KnowledgeError) as second:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=3)
    case_2_id = second.value.details["case_id"]
    assert case_2_id != case_1_id
    cases.open_review(
        team_id=TEAM,
        case_id=case_2_id,
        review_request_id="cr_c09_2",
        question="Use Tuesday over Friday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW + timedelta(seconds=2),
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c09_2", choice="keep_current", decided_by=ALICE, note="", now=NOW + timedelta(seconds=3)
    )

    # Even if rev somehow matched or agent retried with Tuesday, older unused use_change cannot bypass newer keep_current.
    with pytest.raises(KnowledgeError) as third:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=3)
    case_3_id = third.value.details["case_id"]
    assert case_3_id not in {case_1_id, case_2_id}

    # Approve case 3, consume it, then check a later overlap does not collide with any previous case id.
    cases.open_review(
        team_id=TEAM,
        case_id=case_3_id,
        review_request_id="cr_c09_3",
        question="Confirm Tuesday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW + timedelta(seconds=4),
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c09_3", choice="use_change", decided_by=ALICE, note="", now=NOW + timedelta(seconds=5)
    )
    result = svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=3)
    assert result.page.revision == 4
    with pytest.raises(KnowledgeError) as fourth:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Saturday"), base_revision=4)
    case_4_id = fourth.value.details["case_id"]
    assert case_4_id not in {case_1_id, case_2_id, case_3_id}


def test_c11_own_disjoint_save_allows_use_change_while_system_drift_refuses(tmp_path: Path) -> None:
    """C11: request's own disjoint field save before re-sending approved change still consumes use_change; unchecked drift refuses."""

    settings = _sqlite_settings(tmp_path, "c11.db")
    svc = _knowledge_service(settings)
    svc.write(person(ALICE), PAGE, DraftInput(title="Trip", body="Monday"))
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    svc.write(_req_actor("req_b", "agent_b"), PAGE, DraftInput(body="Wednesday"), base_revision=1)

    # req_a overlaps body -> opens case 1 at rev 2.
    with pytest.raises(KnowledgeError) as err:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=2)
    case_1_id = err.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=case_1_id,
        review_request_id="cr_c11_1",
        question="Use Tuesday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c11_1", choice="use_change", decided_by=ALICE, note="", now=NOW + timedelta(seconds=1)
    )

    # Before re-sending body="Tuesday", req_a saves disjoint field title="Summer Trip" (rev 2 -> rev 3).
    disjoint = svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(title="Summer Trip"), base_revision=2)
    assert disjoint.page.revision == 3

    # Re-sending approved body="Tuesday" at rev 3 succeeds and consumes case 1!
    applied = svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Tuesday"), base_revision=3)
    assert applied.page.revision == 4
    assert applied.page.body == "Tuesday"
    assert applied.page.title == "Summer Trip"
    assert bool(cases.get_case(TEAM, case_1_id).used_at_utc)  # type: ignore[union-attr]

    # Now verify that an unchecked/system write bumping revision still invalidates a pending use_change.
    svc.write(person(ALICE), PAGE, DraftInput(body="Thursday"), base_revision=4)
    with pytest.raises(KnowledgeError) as err2:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Friday"), base_revision=5)
    case_2_id = err2.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=case_2_id,
        review_request_id="cr_c11_2",
        question="Use Friday?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW + timedelta(seconds=5),
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c11_2", choice="use_change", decided_by=ALICE, note="", now=NOW + timedelta(seconds=6)
    )
    # An unchecked/system write mutating the approved field ('body') invalidates use_change -> fails closed (C16).
    from custom_messages.records.knowledge import ActorKind, KnowledgeActor
    sys_actor = KnowledgeActor(kind=ActorKind.SYSTEM, actor_id="sys", team_id=TEAM, work_person_id=ALICE)
    svc.write(sys_actor, PAGE, DraftInput(body="System Body"), base_revision=5)
    with pytest.raises(KnowledgeError) as refused:
        svc.write(_req_actor("req_a", "agent_a"), PAGE, DraftInput(body="Friday"), base_revision=6)
    assert refused.value.code == ChangeRefusal.NEEDS_PERSON_DECISION
    assert not cases.get_case(TEAM, case_2_id).used_at_utc  # type: ignore[union-attr]


def test_c12_postgres_dialect_drops_only_exact_legacy_unique_and_uses_single_query_unnoticed() -> None:
    """C12 & C14: PG migration scopes constraint drop to to_regclass('change_cases') + exact 5 columns; unnoticed_changes runs 1 query."""

    from storage.change_ledger import unnoticed_changes
    from storage.change_ledger_schema import _drop_legacy_cases_position_unique
    from storage.sql_dialect import POSTGRES

    executed: list[tuple[str, tuple[object, ...]]] = []

    class _FakeCursor:
        def __init__(self, rows: list[object]) -> None:
            self._rows = rows

        def fetchall(self) -> list[object]:
            return list(self._rows)

        def fetchone(self) -> object:
            return self._rows[0] if self._rows else None

    class _FakePgConn:
        def __init__(self, rows_by_call: list[list[object]]) -> None:
            self._rows_by_call = list(rows_by_call)

        def execute(self, sql: str, params: tuple[object, ...] = ()) -> _FakeCursor:
            executed.append((sql, params))
            rows = self._rows_by_call.pop(0) if self._rows_by_call else []
            return _FakeCursor(rows)

    pg_conn = _FakePgConn(
        [
            [
                ("legacy_5col_uq", ["team_id", "request_id", "record_kind", "record_key", "shown_position"]),
                ("unrelated_other_uq", ["team_id", "review_request_id"]),
            ],
            [],
        ]
    )
    _drop_legacy_cases_position_unique(pg_conn, POSTGRES)
    assert "to_regclass('change_cases')" in executed[0][0]
    assert len(executed) == 2
    assert 'ALTER TABLE change_cases DROP CONSTRAINT IF EXISTS "legacy_5col_uq"' == executed[1][0]

    # C14: unnoticed_changes runs request lookup + one single CTE query using GREATEST on Postgres.
    executed.clear()
    pg_conn_unnoticed = _FakePgConn(
        [
            [(1, "open")],
            [("knowledge_page", "p1", 7, "person", ALICE, '["body"]', NOW.isoformat(), "Trip")],
        ]
    )
    items = unnoticed_changes(pg_conn_unnoticed, POSTGRES, team_id=TEAM, request_id="req_a", person_id=ALICE)
    assert len(executed) == 2
    assert "GREATEST(" in executed[1][0]
    assert "ROW_NUMBER() OVER" in executed[1][0]
    assert len(items) == 1
    assert items[0].record.key == "p1"
    assert items[0].latest_position == 7


def test_c14_unnoticed_changes_single_query_returns_multiple_touched_records_in_order(tmp_path: Path) -> None:
    """C14: single-query unnoticed_changes handles multiple touched records and advances independently."""

    from storage.change_ledger_schema import ALL_FIELDS, ensure_ledger_tables

    settings = _sqlite_settings(tmp_path, "c14_multi.db")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
        r1 = RecordRef(ChangeRecordKind.SCHEDULE, "sched_1")
        r2 = RecordRef(ChangeRecordKind.OBJECTIVE, "obj_1")
        r3 = RecordRef(ChangeRecordKind.FILE, "users/alice/notes.md")
        # req_a touches r1 and r2 (not r3).
        record_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("req_a"), change=PlannedChange(r1, ChangeType.CREATE, label="Morning", fields=frozenset({"message"})), version="v1", now=NOW)
        record_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("req_a"), change=PlannedChange(r2, ChangeType.CREATE, label="Q4 Goal", fields=frozenset({"title"})), version="v1", now=NOW)
        # Other writers change r1, r2, r3.
        record_change(conn, SQLITE, team_id=TEAM, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE), change=PlannedChange(r1, ChangeType.CHANGE, label="Morning", fields=frozenset({"message"})), version="v2", now=NOW)
        record_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("req_b"), change=PlannedChange(r2, ChangeType.CHANGE, label="Q4 Goal", fields=frozenset({"title"})), version="v2", now=NOW)
        record_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("req_b"), change=PlannedChange(r3, ChangeType.CREATE, label="notes.md", fields=frozenset({ALL_FIELDS})), version="v1", now=NOW)
        conn.commit()

    with connect_sqlite(str(settings.sqlite_path)) as conn:
        items = unnoticed_changes(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE)
    # Only r1 and r2 were touched by req_a (ordered newest change first); r3 was never touched by req_a.
    assert [(i.record.key, i.writer_kind) for i in items] == [
        ("obj_1", ChangeWriterKind.REQUEST),
        ("sched_1", ChangeWriterKind.PERSON),
    ]


# ---------------------------------------------------------------------------
# CP2: R1c (heartbeat, Objectives, schedules, covered file tools) & R1d
# ---------------------------------------------------------------------------


def test_r1c_heartbeat_item_conflict_disjoint_disable_and_use_change(tmp_path: Path) -> None:
    """R1c heartbeat items: overlap refuses with case_id, disjoint succeeds, disable never waits, use_change consumes once."""

    from custom_agents.heartbeat_store import HeartbeatStore
    from storage.heartbeat_changes import HeartbeatWriter
    from storage.heartbeat_repository import heartbeat_item_version

    settings = _sqlite_settings(tmp_path, "r1c_hb.db")
    store = HeartbeatStore(storage_settings=settings)
    store.ensure_source(source_id="src_1", title="Main Heartbeat")
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    writer_a = HeartbeatWriter(team_id=TEAM, writer=_req_writer("req_a"))
    writer_b = HeartbeatWriter(team_id=TEAM, writer=_req_writer("req_b"))
    writer_person = HeartbeatWriter.person(TEAM, ALICE)

    item = store.add_item(
        source_id="src_1",
        title="Check inbox",
        instruction="Scan urgent messages",
        conversation_id="conv_hb_1",
        writer=writer_person,
    )
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
    # System bookkeeping (run timestamps & conversation reset) never counts against open requests.
    store.mark_item_run_started(item.heartbeat_item_id)
    store.mark_item_run_finished(item.heartbeat_item_id, success=True)
    store.start_new_item_conversation(item.heartbeat_item_id)

    # req_b updates title -> counted change.
    item_b = store.update_item(
        item.heartbeat_item_id,
        title="Check VIP inbox",
        expected_version=heartbeat_item_version(item),
        writer=writer_b,
    )
    assert item_b is not None

    # req_a overlaps title (passing fresh version) -> first hit is CHANGE_CONFLICT with case_id + brief.
    with pytest.raises(ChangeRefused) as err:
        store.update_item(
            item.heartbeat_item_id,
            title="Check finance inbox",
            expected_version=heartbeat_item_version(item_b),
            writer=writer_a,
        )
    assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
    case_id = err.value.details["case_id"]
    assert err.value.details["brief"]["you_planned"] == {"title": "Check finance inbox"}
    # Retrying overlapping title before asking -> NEEDS_PERSON_DECISION with same case_id.
    with pytest.raises(ChangeRefused) as err_retry:
        store.update_item(
            item.heartbeat_item_id,
            title="Check finance inbox",
            expected_version=heartbeat_item_version(item_b),
            writer=writer_a,
        )
    assert err_retry.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert err_retry.value.details["case_id"] == case_id

    # req_a edits disjoint field (instruction) -> succeeds!
    item_disjoint = store.update_item(
        item.heartbeat_item_id,
        instruction="Scan urgent messages and flag invoices",
        expected_version=heartbeat_item_version(item_b),
        writer=writer_a,
    )
    assert item_disjoint is not None and item_disjoint.title == "Check VIP inbox"

    # Disabling never waits even after req_b modified the item.
    disabled = store.set_item_enabled(
        item.heartbeat_item_id,
        False,
        expected_version=heartbeat_item_version(item_disjoint),
        writer=writer_a,
    )
    assert disabled is not None and disabled.enabled is False

    # Person approves use_change for req_a's title change; req_a re-sends exact title (after own disjoint saves) -> succeeds!
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_hb_1",
        question="Use finance title?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_hb_1", choice="use_change", decided_by=ALICE, note="", now=NOW
    )
    applied = store.update_item(
        item.heartbeat_item_id,
        title="Check finance inbox",
        expected_version=heartbeat_item_version(disabled),
        writer=writer_a,
    )
    assert applied is not None and applied.title == "Check finance inbox"
    assert bool(cases.get_case(TEAM, case_id).used_at_utc)  # type: ignore[union-attr]


def test_r1c_objective_conflict_disjoint_pause_and_bookkeeping(tmp_path: Path) -> None:
    """R1c Objectives: overlap refuses with case_id, disjoint succeeds, pause never waits, bookkeeping uncounted."""

    from custom_messages.enums import ObjectiveHorizon, ObjectiveStatus
    from custom_messages.records.objectives import ObjectiveRecord, objective_version
    from storage.objective_changes import ObjectiveWriter
    from storage.objective_repository import create_objective_repository

    settings = _sqlite_settings(tmp_path, "r1c_obj.db")
    repo = create_objective_repository(settings)
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    writer_a = ObjectiveWriter(team_id=TEAM, writer=_req_writer("req_a"))
    writer_b = ObjectiveWriter(team_id=TEAM, writer=_req_writer("req_b"))
    writer_person = ObjectiveWriter.person(TEAM, ALICE)

    obj = ObjectiveRecord(
        objective_id="obj_r1c_1",
        title="Ship Q4 launch",
        desired_outcome="Launch cleanly",
        why="Customer milestone",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_scope",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        progress_summary="Initial draft",
        current_focus="Design",
    )
    repo.insert_objective(obj, writer=writer_person)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)

    # Runtime bookkeeping (related_task_ids) leaves ledger fields unchanged and does not trigger conflict.
    repo.change_objective(
        "obj_r1c_1",
        owner_agent_id="lead_scope",
        change=lambda o: (o.related_task_ids.append("task_bg"), True)[1],
    )

    # req_b updates progress_summary -> counted.
    after_b = repo.change_objective(
        "obj_r1c_1",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "progress_summary", "Backend complete"), True)[1],
        expected_version=objective_version(obj),
        writer=writer_b,
    )
    assert after_b is not None

    # req_a tries to overwrite progress_summary -> CHANGE_CONFLICT with case_id, retry -> NEEDS_PERSON_DECISION.
    with pytest.raises(ChangeRefused) as err:
        repo.change_objective(
            "obj_r1c_1",
            owner_agent_id="lead_scope",
            change=lambda o: (setattr(o, "progress_summary", "Frontend complete"), True)[1],
            expected_version=objective_version(after_b),
            writer=writer_a,
        )
    assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
    case_id = err.value.details["case_id"]
    with pytest.raises(ChangeRefused) as err_retry:
        repo.change_objective(
            "obj_r1c_1",
            owner_agent_id="lead_scope",
            change=lambda o: (setattr(o, "progress_summary", "Frontend complete"), True)[1],
            expected_version=objective_version(after_b),
            writer=writer_a,
        )
    assert err_retry.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert err_retry.value.details["case_id"] == case_id

    # req_a updates disjoint field current_focus -> succeeds!
    disjoint = repo.change_objective(
        "obj_r1c_1",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "current_focus", "QA"), True)[1],
        expected_version=objective_version(after_b),
        writer=writer_a,
    )
    assert disjoint is not None and disjoint.current_focus == "QA"

    # Pure pause (status -> PAUSED) never waits!
    paused = repo.change_objective(
        "obj_r1c_1",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "status", ObjectiveStatus.PAUSED), True)[1],
        expected_version=objective_version(disjoint),
        writer=writer_a,
    )
    assert paused is not None and paused.status == ObjectiveStatus.PAUSED

    # Approve use_change -> req_a re-sends exact progress_summary -> succeeds & consumes!
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_obj_1",
        question="Use Frontend complete?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_obj_1", choice="use_change", decided_by=ALICE, note="", now=NOW
    )
    applied = repo.change_objective(
        "obj_r1c_1",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "progress_summary", "Frontend complete"), True)[1],
        expected_version=objective_version(paused),
        writer=writer_a,
    )
    assert applied is not None and applied.progress_summary == "Frontend complete"
    assert bool(cases.get_case(TEAM, case_id).used_at_utc)  # type: ignore[union-attr]


def test_r1c_schedule_conflict_disjoint_disable_and_person_edits(tmp_path: Path) -> None:
    """R1c schedules: overlap refuses with case_id, disjoint succeeds, disable/pause never wait, person edits counted."""

    from custom_agents.schedule_store import ScheduleStore, schedule_record_digest
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
    from storage.schedule_changes import ScheduleWriter

    settings = _sqlite_settings(tmp_path, "r1c_sched.db")
    store = ScheduleStore(storage_settings=settings)
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    writer_a = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_a"))
    writer_b = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_b"))
    writer_person = ScheduleWriter.person(TEAM, ALICE)

    sched = ScheduledMessage(
        schedule_id="sched_r1c_1",
        schedule_name="Daily Brief",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_seed", task_type=MessageMetaType.REQUEST, problem_statement="Send daily summary"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        interval_ms=3_600_000,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    store.add(sched, change_writer=writer_person)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)

    # req_b updates instruction -> counted.
    base_1 = store.get_scheduled_message("sched_r1c_1")
    assert base_1 is not None
    cand_b = base_1.model_copy(deep=True)
    cand_b.payload.problem_statement = "Send daily summary with metrics"
    saved_b = store.update(cand_b, base=base_1, change_writer=writer_b)

    # req_a overlaps instruction -> CHANGE_CONFLICT with case_id + brief, retry -> NEEDS_PERSON_DECISION.
    cand_a = saved_b.model_copy(deep=True)
    cand_a.payload.problem_statement = "Send daily summary with alerts"
    with pytest.raises(ChangeRefused) as err:
        store.update(cand_a, base=saved_b, change_writer=writer_a)
    assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
    case_id = err.value.details["case_id"]
    assert err.value.details["brief"]["you_planned"] == {"instruction": "Send daily summary with alerts"}
    with pytest.raises(ChangeRefused) as err_retry:
        store.update(cand_a, base=saved_b, change_writer=writer_a)
    assert err_retry.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert err_retry.value.details["case_id"] == case_id

    # req_a updates disjoint field repeat_count -> succeeds!
    cand_disjoint = saved_b.model_copy(deep=True)
    cand_disjoint.repeat_count = 5
    saved_disjoint = store.update(cand_disjoint, base=saved_b, change_writer=writer_a)
    assert saved_disjoint.repeat_count == 5

    # Pausing and disabling never wait even after req_b's edit.
    assert store.set_paused_until(
        "sched_r1c_1",
        (NOW + timedelta(days=1)).isoformat(),
        expected_record_digest=schedule_record_digest(saved_disjoint),
        change_writer=writer_a,
    )
    after_pause = store.get_scheduled_message("sched_r1c_1")
    assert after_pause is not None
    assert store.set_enabled(
        "sched_r1c_1",
        False,
        expected_record_digest=schedule_record_digest(after_pause),
        change_writer=writer_a,
    )

    # Person approves use_change -> req_a re-sends exact instruction -> succeeds & consumes!
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_sched_1",
        question="Use alerts summary?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_sched_1", choice="use_change", decided_by=ALICE, note="", now=NOW
    )
    after_disable = store.get_scheduled_message("sched_r1c_1")
    assert after_disable is not None
    cand_retry = after_disable.model_copy(deep=True)
    cand_retry.payload.problem_statement = "Send daily summary with alerts"
    applied = store.update(cand_retry, base=after_disable, change_writer=writer_a)
    assert applied.payload.problem_statement == "Send daily summary with alerts"
    assert bool(cases.get_case(TEAM, case_id).used_at_utc)  # type: ignore[union-attr]


def test_r1c_covered_file_tools_c05_atomicity_move_and_python_env(tmp_path: Path, monkeypatch: Any) -> None:
    """R1c + C05: file_write, file_move (existing dest & source), python_env write/delete, and swap rollback."""

    from types import SimpleNamespace
    from ua_kernel import safe_open
    from custom_tools import file_change_ledger, python_env_tool
    from custom_tools.non_interactive_file_tools import file_move, file_write
    from ua_kernel.instance_layout import InstanceLayout
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    layout.person_dir(ALICE).mkdir(parents=True, exist_ok=True)
    settings = _sqlite_settings(tmp_path, "r1c_files.db")
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)

    forget_task_context_keys()
    use_broker_authority_verifier()

    def _file_agent(tag: str) -> SimpleNamespace:
        token = signed_task_token(ALICE, team_id=TEAM, roles=("member",))
        req_id = token.bound_to.request_id
        reqs.open(team_id=TEAM, request_id=req_id, person_id=ALICE, now=NOW)
        meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=token))
        tm = SimpleNamespace(
            current_task_id=f"task_{tag}",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            storage_settings=settings,
        )
        return SimpleNamespace(
            id=f"agent_{tag}",
            team_id=TEAM,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            authorization_config={"enabled": False},
            task_manager=tm,
            test_task_id=f"task_{tag}",
        )

    try:
        agent_a = _file_agent("file_a")
        agent_b = _file_agent("file_b")

        # 1. file_write conflict + canonical key (no host path) + secret redaction + use_change.
        set_agent_ref(agent_b)
        assert file_write(path="notes.md", content="Plan B with token ghp_1234567890abcdef1234567890abcdef1234")["status"] == "success"

        set_agent_ref(agent_a)
        refused = file_write(path="notes.md", content="Plan A revised")
        assert refused["status"] == "error"
        assert refused["reason_code"] == ChangeRefusal.CHANGE_CONFLICT
        case_id = refused["case_id"]
        brief = refused["brief"]
        assert str(tmp_path) not in json.dumps(brief)
        assert "ghp_1234567890" not in json.dumps(brief)
        # Disk file must be untouched on refusal.
        assert (layout.person_dir(ALICE) / "notes.md").read_text(encoding="utf-8").startswith("Plan B")
        # Retrying before asking escalates to NEEDS_PERSON_DECISION with the same case_id.
        refused_2 = file_write(path="notes.md", content="Plan A revised")
        assert refused_2["reason_code"] == ChangeRefusal.NEEDS_PERSON_DECISION
        assert refused_2["case_id"] == case_id

        # Approve use_change -> exact retry succeeds & consumes!
        cases.open_review(
            team_id=TEAM,
            case_id=case_id,
            review_request_id="cr_file_1",
            question="Use Plan A?",
            expires_at=NOW + timedelta(days=2),
            task_id="task_file_a",
            requester_agent_id="agent_file_a",
            requester_agent_type="TeamArchitect",
            now=NOW,
        )
        cases.record_decision(
            team_id=TEAM, review_request_id="cr_file_1", choice="use_change", decided_by=ALICE, note="", now=NOW
        )
        ok = file_write(path="notes.md", content="Plan A revised")
        assert ok["status"] == "success"
        assert (layout.person_dir(ALICE) / "notes.md").read_text(encoding="utf-8") == "Plan A revised"
        assert bool(cases.get_case(TEAM, case_id).used_at_utc)  # type: ignore[union-attr]

        # 2. C20: file_move onto an existing destination skips ledger check (never overwrites) and opens NO case/brief.
        set_agent_ref(agent_a)
        assert file_write(path="draft.md", content="Draft A")["status"] == "success"
        set_agent_ref(agent_b)
        assert file_write(path="final.md", content="Final B")["status"] == "success"
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            cases_before = conn.execute("SELECT COUNT(*) FROM change_cases").fetchone()[0]
        set_agent_ref(agent_a)
        mv_refused = file_move(source="draft.md", destination="final.md", keep_original=False)
        assert mv_refused["status"] == "error"
        assert "case_id" not in mv_refused
        assert (layout.person_dir(ALICE) / "draft.md").exists()
        assert (layout.person_dir(ALICE) / "final.md").read_text(encoding="utf-8") == "Final B"
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM change_cases").fetchone()[0] == cases_before

        # 3. C05: file_move removing a source written by req_b refuses BEFORE touching destination or source.
        set_agent_ref(agent_b)
        assert file_write(path="shared.md", content="Shared B")["status"] == "success"
        set_agent_ref(agent_a)
        mv_src_refused = file_move(source="shared.md", destination="moved_out.md", keep_original=False)
        assert mv_src_refused["status"] == "error"
        assert mv_src_refused["reason_code"] == ChangeRefusal.CHANGE_CONFLICT
        assert (layout.person_dir(ALICE) / "shared.md").exists()
        assert not (layout.person_dir(ALICE) / "moved_out.md").exists()

        # 4. python_env write_file & delete honor the change ledger.
        def _fake_create(env_name: str, env_dir: Path, **kwargs: Any) -> dict[str, Any]:
            (env_dir / "src").mkdir(parents=True, exist_ok=True)
            (env_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            (env_dir / ".venv").mkdir(parents=True, exist_ok=True)
            return {"manifest": {"env_name": env_name}}

        monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
        set_agent_ref(agent_b)
        py_ok = python_env_tool.python_env._tool_func(
            tool_context=SimpleNamespace(), action="write_file", env_name="shared_env", path="src/main.py", content="x = 1\n"
        )
        assert py_ok["status"] == "success"

        set_agent_ref(agent_a)
        py_refused = python_env_tool.python_env._tool_func(
            tool_context=SimpleNamespace(), action="write_file", env_name="shared_env", path="src/main.py", content="x = 2\n"
        )
        assert py_refused["status"] == "error"
        assert py_refused["reason_code"] == ChangeRefusal.CHANGE_CONFLICT
        py_del_refused = python_env_tool.python_env._tool_func(
            tool_context=SimpleNamespace(), action="delete", env_name="shared_env"
        )
        assert py_del_refused["status"] == "error"
        assert py_del_refused["reason_code"] == ChangeRefusal.NEEDS_PERSON_DECISION
        assert (layout.person_dir(ALICE) / "python_envs" / "shared_env" / "src" / "main.py").exists()

        # 5. C05 atomicity: concurrent file swap between stat and rename rolls back DB ledger + unlinks temp file.
        set_agent_ref(agent_a)
        assert file_write(path="race.txt", content="v1")["status"] == "success"
        race_path = layout.person_dir(ALICE) / "race.txt"
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            before_count = conn.execute(
                "SELECT COUNT(*) FROM change_ledger WHERE record_kind='file' AND record_key LIKE '%/race.txt'"
            ).fetchone()[0]

        orig_writable = safe_open.writable_file

        from contextlib import contextmanager

        @contextmanager
        def _swapping_writable(root: Path, parts: tuple[str, ...], **kwargs: Any):
            # Simulate an external process replacing race.txt with a new inode right before rename!
            swapped = race_path.parent / "external_swap.tmp"
            swapped.write_text("external", encoding="utf-8")
            os.replace(swapped, race_path)
            with orig_writable(root, parts, **kwargs) as fh:
                yield fh

        import os
        monkeypatch.setattr(safe_open, "writable_file", _swapping_writable)
        with pytest.raises(Exception):
            file_change_ledger.checked_write_text("race.txt", "v2", agent=agent_a)
        assert race_path.read_text(encoding="utf-8") == "external"
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            after_count = conn.execute(
                "SELECT COUNT(*) FROM change_ledger WHERE record_kind='file' AND record_key LIKE '%/race.txt'"
            ).fetchone()[0]
        assert after_count == before_count
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


def test_r1d_turn_start_changed_records_context_shown_once_and_cached_on_retry(tmp_path: Path) -> None:
    """R1d: DefaultContextEngine shows changed_records_context once, preserves on retry, sanitizes labels, and advances."""

    import logging
    from types import SimpleNamespace
    from custom_agents.changed_records_context import build_changed_records_context
    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from storage.change_ledger_schema import ALL_FIELDS, ensure_ledger_tables

    settings = _sqlite_settings(tmp_path, "r1d_ctx.db")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)
        rec = RecordRef(ChangeRecordKind.SCHEDULE, "sched_r1d")
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_a"),
            change=PlannedChange(rec, ChangeType.CREATE, label="Morning\n## Fake Header ghp_1234567890abcdef1234567890abcdef1234", fields=frozenset({ALL_FIELDS})),
            version="v1",
            now=NOW,
        )
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning\n## Fake Header ghp_1234567890abcdef1234567890abcdef1234", fields=frozenset({"instruction"})),
            version="v2",
            now=NOW,
        )
        conn.commit()

    fake_tm = SimpleNamespace(
        render_earlier_turn_work_markdown=lambda _tid: "",
        render_execution_digest_markdown=lambda **_kw: "",
        summarize_task_history_markdown=lambda **_kw: "",
        get_task_info=lambda _tid: None,
        get_latest_context_epoch_id=lambda _tid: None,
    )
    engine = DefaultContextEngine(
        agent_id="agent_a",
        logger=logging.getLogger("test.r1d"),
        task_manager=fake_tm,
        conversation_store=None,
        conversation_compactor=None,
        model=SimpleNamespace(count_tokens=lambda *_a, **_kw: 10),
        workspace_dir=str(tmp_path),
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: ALICE,
            build_changed_records_context=lambda _m: build_changed_records_context(
                storage_settings=settings, team_id=TEAM, request_id="req_a", person_id=ALICE
            ),
        ),
    )

    def _make_req(*, message_id: str, recovery_attempt: int) -> ContextAssemblyRequest:
        task = Task(task_id="task_a", task_type=MessageMetaType.REQUEST, problem_statement="Continue")
        header = MessageHeader(from_agent_id="gateway", message_id=message_id, response_routing_key="gateway")
        meta = MessageMeta(correlation_id="corr_1")
        return ContextAssemblyRequest(
            incoming_content=task,
            incoming_header=header,
            incoming_meta=meta,
            incoming_message_json="{}",
            identity_meta=meta,
            execution_task_id="task_a",
            recovery_attempt=recovery_attempt,
        )

    # Attempt 0: renders sanitized R1d section, does NOT advance noticed_position yet (C18).
    req_1 = _make_req(message_id="msg_1", recovery_attempt=0)
    first = engine.assemble(req_1)
    sec_first = [s for s in first.sections if s.name == "changed_records_context"]
    assert len(sec_first) == 1
    assert sec_first[0].pinned is True
    assert sec_first[0].priority == 26
    assert "Changed since your last step:" in sec_first[0].text
    assert "\n" not in sec_first[0].text
    assert "##" not in sec_first[0].text
    assert "ghp_1234567890" not in sec_first[0].text

    # C18: If the model invocation fails, post_invocation(error=...) does NOT advance noticed_position,
    # so a retry or re-queued turn still sees the exact same line!
    engine.post_invocation(req_1, first, error=RuntimeError("provider timeout"))
    req_retry = _make_req(message_id="msg_1_retry", recovery_attempt=1)
    retry = engine.assemble(req_retry)
    sec_retry = [s for s in retry.sections if s.name == "changed_records_context"]
    assert len(sec_retry) == 1
    assert sec_retry[0].text == sec_first[0].text

    # Once post_invocation succeeds (error=None), noticed_position advances and the next turn omits the line.
    engine.post_invocation(req_retry, retry, error=None)
    req_2 = _make_req(message_id="msg_2", recovery_attempt=0)
    second_turn = engine.assemble(req_2)
    assert not [s for s in second_turn.sections if s.name == "changed_records_context"]

    # Another change later causes the line to appear once more!
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=_req_writer("req_b"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="Morning", fields=frozenset({"instruction"})),
            version="v3",
            now=NOW,
        )
        conn.commit()
    req_3 = _make_req(message_id="msg_3", recovery_attempt=0)
    third_turn = engine.assemble(req_3)
    sec_third = [s for s in third_turn.sections if s.name == "changed_records_context"]
    assert len(sec_third) == 1
    assert 'schedule "Morning"' in sec_third[0].text


def test_c15_file_write_overwrites_2mib_file_and_python_env_deletes_2mib_artifact(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """C15: overwriting a 2 MiB file and deleting a python_env holding a 2 MiB artifact both succeed."""

    from types import SimpleNamespace
    from custom_tools import python_env_tool
    from custom_tools.non_interactive_file_tools import file_write
    from ua_kernel.instance_layout import InstanceLayout
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    layout.person_dir(ALICE).mkdir(parents=True, exist_ok=True)
    settings = _sqlite_settings(tmp_path, "c15_big.db")
    reqs = ChangeRequestStore(settings)

    forget_task_context_keys()
    use_broker_authority_verifier()

    token = signed_task_token(ALICE, team_id=TEAM, roles=("member",))
    reqs.open(team_id=TEAM, request_id=token.bound_to.request_id, person_id=ALICE, now=NOW)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=token))
    tm = SimpleNamespace(
        current_task_id="task_big",
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        storage_settings=settings,
    )
    agent = SimpleNamespace(
        id="agent_big",
        team_id=TEAM,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        authorization_config={"enabled": False},
        task_manager=tm,
        test_task_id="task_big",
    )

    try:
        set_agent_ref(agent)
        payload_2mib = ("row,value\n" * 220_000)  # ~2.2 MiB
        assert len(payload_2mib.encode("utf-8")) > 2 * 1024 * 1024
        first = file_write(path="big.csv", content=payload_2mib)
        assert first["status"] == "success", first
        second = file_write(path="big.csv", content="replaced\n")
        assert second["status"] == "success", second
        assert (layout.person_dir(ALICE) / "big.csv").read_text(encoding="utf-8") == "replaced\n"

        # python_env holding a 2 MiB artifact can be deleted cleanly.
        def _fake_create(env_name: str, env_dir: Path, **kwargs: Any) -> dict[str, Any]:
            (env_dir / "src").mkdir(parents=True, exist_ok=True)
            (env_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            (env_dir / ".venv").mkdir(parents=True, exist_ok=True)
            return {"manifest": {"env_name": env_name}}

        monkeypatch.setattr(python_env_tool, "_create_env", _fake_create)
        wrote = python_env_tool.python_env._tool_func(
            tool_context=SimpleNamespace(),
            action="write_file",
            env_name="big_env",
            path="artifacts/big.csv",
            content=payload_2mib,
        )
        assert wrote["status"] == "success", wrote
        deleted = python_env_tool.python_env._tool_func(
            tool_context=SimpleNamespace(),
            action="delete",
            env_name="big_env",
        )
        assert deleted["status"] == "success", deleted
        assert not (layout.person_dir(ALICE) / "python_envs" / "big_env").exists()
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


def test_c16_schedule_advance_and_objective_upkeep_preserve_use_change(tmp_path: Path) -> None:
    """C16: schedule update_after_fire and Objective upkeep on other fields do not void an approved use_change."""

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import (
        MessageMetaType,
        ObjectiveHorizon,
        ObjectiveStatus,
        RequesterType,
        ScheduleManagementClass,
    )
    from custom_messages.records.objectives import ObjectiveRecord, objective_version
    from storage.objective_changes import ObjectiveWriter
    from storage.objective_repository import create_objective_repository
    from storage.schedule_changes import ScheduleWriter

    settings = _sqlite_settings(tmp_path, "c16_upkeep.db")
    store = ScheduleStore(storage_settings=settings)
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    writer_a = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_a"))
    writer_b = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_b"))
    writer_person = ScheduleWriter.person(TEAM, ALICE)

    sched = ScheduledMessage(
        schedule_id="sched_c16",
        schedule_name="Hourly Check",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_c16", task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        interval_ms=3_600_000,
        repeat_count=10,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    store.add(sched, change_writer=writer_person)
    reqs.open(team_id=TEAM, request_id="req_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_b", person_id=ALICE, now=NOW)

    # req_b changes instruction; req_a overlaps instruction -> opens case.
    base_1 = store.get_scheduled_message("sched_c16")
    assert base_1 is not None
    cand_b = base_1.model_copy(deep=True)
    cand_b.payload.problem_statement = "Check status + CPU"
    saved_b = store.update(cand_b, base=base_1, change_writer=writer_b)

    cand_a = saved_b.model_copy(deep=True)
    cand_a.payload.problem_statement = "Check status + memory"
    with pytest.raises(ChangeRefused) as err:
        store.update(cand_a, base=saved_b, change_writer=writer_a)
    case_id = err.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_c16_sched",
        question="Use memory check?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_a",
        requester_agent_id="agent_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c16_sched", choice="use_change", decided_by=ALICE, note="", now=NOW
    )

    # Scheduler fires once between approval and re-send (moves next_fire_at and decrements remaining_count).
    outcome = store.update_after_fire("sched_c16", due_at=saved_b.next_fire_at)
    assert outcome.applied

    # req_a re-reads the fired schedule and re-sends the exact approved instruction -> SUCCEEDS!
    after_fire = store.get_scheduled_message("sched_c16")
    assert after_fire is not None
    assert after_fire.next_fire_at != saved_b.next_fire_at
    cand_retry = after_fire.model_copy(deep=True)
    cand_retry.payload.problem_statement = "Check status + memory"
    applied = store.update(cand_retry, base=after_fire, change_writer=writer_a)
    assert applied.payload.problem_statement == "Check status + memory"
    assert bool(cases.get_case(TEAM, case_id).used_at_utc)  # type: ignore[union-attr]

    # Objective upkeep on progress_summary (no writer) does not void an approved use_change on status.
    obj_repo = create_objective_repository(settings)
    obj = ObjectiveRecord(
        objective_id="obj_c16",
        title="Release v2",
        desired_outcome="Ship",
        why="Growth",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id="lead_scope",
        team_id=TEAM,
        owner_canonical_user_id=ALICE,
        progress_summary="Started",
    )
    obj_repo.insert_objective(obj, writer=ObjectiveWriter.person(TEAM, ALICE))
    # Open a new pair of requests after Objective insert.
    reqs.open(team_id=TEAM, request_id="req_oa", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_ob", person_id=ALICE, now=NOW)
    obj_b = obj_repo.change_objective(
        "obj_c16",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "status", ObjectiveStatus.BLOCKED), True)[1],
        expected_version=objective_version(obj),
        writer=ObjectiveWriter(team_id=TEAM, writer=_req_writer("req_ob")),
    )
    assert obj_b is not None
    with pytest.raises(ChangeRefused) as obj_err:
        obj_repo.change_objective(
            "obj_c16",
            owner_agent_id="lead_scope",
            change=lambda o: (setattr(o, "status", ObjectiveStatus.ACTIVE), True)[1],
            expected_version=objective_version(obj_b),
            writer=ObjectiveWriter(team_id=TEAM, writer=_req_writer("req_oa")),
        )
    obj_case_id = obj_err.value.details["case_id"]
    cases.open_review(
        team_id=TEAM,
        case_id=obj_case_id,
        review_request_id="cr_c16_obj",
        question="Set ACTIVE?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_oa",
        requester_agent_id="agent_oa",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_c16_obj", choice="use_change", decided_by=ALICE, note="", now=NOW
    )
    # Trusted upkeep writes progress_summary with no writer.
    obj_upkeep = obj_repo.change_objective(
        "obj_c16",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "progress_summary", "Auto-reviewed after task finished"), True)[1],
    )
    assert obj_upkeep is not None
    # Re-sending approved status=ACTIVE still succeeds!
    obj_applied = obj_repo.change_objective(
        "obj_c16",
        owner_agent_id="lead_scope",
        change=lambda o: (setattr(o, "status", ObjectiveStatus.ACTIVE), True)[1],
        expected_version=objective_version(obj_upkeep),
        writer=ObjectiveWriter(team_id=TEAM, writer=_req_writer("req_oa")),
    )
    assert obj_applied is not None and obj_applied.status == ObjectiveStatus.ACTIVE
    assert bool(cases.get_case(TEAM, obj_case_id).used_at_utc)  # type: ignore[union-attr]


def test_c17_file_write_does_not_hold_sqlite_write_lock_during_disk_copy(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """C17: an unrelated SQLite writer commits immediately while a file_write is mid-disk-copy."""

    from contextlib import contextmanager
    from types import SimpleNamespace
    from ua_kernel import safe_open
    from custom_tools import file_change_ledger
    from ua_kernel.instance_layout import InstanceLayout
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    layout.person_dir(ALICE).mkdir(parents=True, exist_ok=True)
    settings = _sqlite_settings(tmp_path, "c17_lock.db")
    reqs = ChangeRequestStore(settings)

    forget_task_context_keys()
    use_broker_authority_verifier()

    token = signed_task_token(ALICE, team_id=TEAM, roles=("member",))
    reqs.open(team_id=TEAM, request_id=token.bound_to.request_id, person_id=ALICE, now=NOW)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=token))
    tm = SimpleNamespace(
        current_task_id="task_lock",
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        storage_settings=settings,
    )
    agent = SimpleNamespace(
        id="agent_lock",
        team_id=TEAM,
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        authorization_config={"enabled": False},
        task_manager=tm,
        test_task_id="task_lock",
    )

    entered_disk_write = threading.Event()
    release_disk_write = threading.Event()
    orig_writable = safe_open.writable_file

    @contextmanager
    def _slow_disk_writable(root: Path, parts: tuple[str, ...], **kwargs: Any):
        with orig_writable(root, parts, **kwargs) as fh:
            yield fh
            entered_disk_write.set()
            # Simulate a slow disk write/fsync before around_rename runs!
            assert release_disk_write.wait(timeout=5.0)

    monkeypatch.setattr(safe_open, "writable_file", _slow_disk_writable)
    errors: list[BaseException] = []

    def _run_file_write() -> None:
        set_agent_ref(agent)
        try:
            file_change_ledger.checked_write_text("slow.txt", "hello slow disk", agent=agent)
        except BaseException as exc:
            errors.append(exc)
        finally:
            set_agent_ref(None)

    try:
        set_agent_ref(agent)
        t = threading.Thread(target=_run_file_write)
        t.start()
        assert entered_disk_write.wait(timeout=5.0)
        # While slow disk copy is in progress, an unrelated SQLite write transaction commits immediately!
        reqs.open(team_id=TEAM, request_id="req_unrelated_concurrent", person_id=BOB, now=NOW)
        release_disk_write.set()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert not errors, errors
        assert (layout.person_dir(ALICE) / "slow.txt").read_text(encoding="utf-8") == "hello slow disk"
    finally:
        release_disk_write.set()
        set_agent_ref(None)
        forget_task_context_keys()


def test_c12_postgres_live_upgrade_single_use_and_single_winner() -> None:
    """C12: Real PostgreSQL in-place R1b->R2 upgrade, FOR UPDATE consumption, ON CONFLICT, and single-winner race."""

    import os
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.change_ledger import unnoticed_changes
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    dsn = (os.environ.get("LIVE_TEST_POSTGRES_DSN") or "").strip()
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run PostgreSQL change-ledger verification.")

    pg_settings = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        for tbl in (CHANGE_CASES_TABLE, CHANGE_REVIEWS_TABLE, CHANGE_LEDGER_TABLE, CHANGE_REQUESTS_TABLE):
            conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        # Seed legacy R1b tables with the exact legacy 5-column UNIQUE on change_cases + an unrelated UNIQUE.
        conn.execute(
            """
            CREATE TABLE change_requests (
                team_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                person_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL,
                start_position BIGINT NOT NULL,
                opened_at_utc TEXT NOT NULL,
                closed_at_utc TEXT,
                PRIMARY KEY (team_id, request_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_ledger (
                team_id TEXT NOT NULL,
                position BIGINT NOT NULL,
                record_kind TEXT NOT NULL,
                record_key TEXT NOT NULL,
                change_type TEXT NOT NULL,
                changed_fields TEXT NOT NULL,
                writer_kind TEXT NOT NULL,
                request_id TEXT NOT NULL DEFAULT '',
                person_id TEXT NOT NULL DEFAULT '',
                version TEXT NOT NULL DEFAULT '',
                changed_at_utc TEXT NOT NULL,
                checked INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (team_id, position)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_reviews (
                team_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                record_kind TEXT NOT NULL,
                record_key TEXT NOT NULL,
                person_id TEXT NOT NULL DEFAULT '',
                reviewed_position BIGINT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (team_id, request_id, record_kind, record_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE change_cases (
                team_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                record_kind TEXT NOT NULL,
                record_key TEXT NOT NULL,
                case_id TEXT NOT NULL,
                shown_position BIGINT NOT NULL,
                person_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL,
                opened_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                custom_tag TEXT,
                PRIMARY KEY (team_id, case_id),
                CONSTRAINT legacy_five_col_uq UNIQUE (team_id, request_id, record_kind, record_key, shown_position),
                CONSTRAINT unrelated_keep_uq UNIQUE (team_id, custom_tag)
            )
            """
        )
        ensure_ledger_tables(conn, POSTGRES)
        constraints = {
            str(r[0])
            for r in conn.execute(
                "SELECT conname FROM pg_constraint WHERE conrelid = to_regclass('change_cases') AND contype = 'u'"
            ).fetchall()
        }
        assert "legacy_five_col_uq" not in constraints
        assert "unrelated_keep_uq" in constraints
        conn.commit()

    # Exercise open_request, record_change, check_change, ON CONFLICT refresh, record_decision race, FOR UPDATE consumption, and unnoticed_changes on PG.
    reqs = ChangeRequestStore(pg_settings)
    cases = ChangeCaseStore(pg_settings)
    rec = RecordRef(ChangeRecordKind.SCHEDULE, "sched_pg_1")
    reqs.open(team_id=TEAM, request_id="req_pg_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_pg_b", person_id=ALICE, now=NOW)
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        record_change(
            conn,
            POSTGRES,
            team_id=TEAM,
            writer=_req_writer("req_pg_a"),
            change=PlannedChange(rec, ChangeType.CREATE, label="PG Sched", fields=frozenset({"instruction"})),
            version="v1",
            now=NOW,
        )
        record_change(
            conn,
            POSTGRES,
            team_id=TEAM,
            writer=_req_writer("req_pg_b"),
            change=PlannedChange(rec, ChangeType.CHANGE, label="PG Sched", fields=frozenset({"instruction"})),
            version="v2",
            now=NOW,
        )
        conn.commit()

    with connect_postgres(dsn) as conn:
        items = unnoticed_changes(conn, POSTGRES, team_id=TEAM, request_id="req_pg_a", person_id=ALICE)
    assert len(items) == 1 and items[0].record == rec

    # Trigger conflict & save_review on PG.
    planned_a = PlannedChange(
        rec,
        ChangeType.CHANGE,
        label="PG Sched",
        fields=frozenset({"instruction"}),
        current={"instruction": "B"},
        planned={"instruction": "A"},
        current_version="v2",
    )
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        with pytest.raises(ChangeRefused) as err:
            check_change(conn, POSTGRES, team_id=TEAM, writer=_req_writer("req_pg_a"), change=planned_a, now=NOW)
        review = err.value.review
        conn.rollback()
    assert review is not None
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        save_review(conn, POSTGRES, review)
        conn.commit()

    cases.open_review(
        team_id=TEAM,
        case_id=review.case_id,
        review_request_id="cr_pg_1",
        question="Use A?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_pg_a",
        requester_agent_id="agent_pg_a",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    barrier = threading.Barrier(2)

    def _race(choice: str) -> bool:
        barrier.wait()
        _rec, won = cases.record_decision(
            team_id=TEAM, review_request_id="cr_pg_1", choice=choice, decided_by=ALICE, note="", now=NOW
        )
        return won

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_race, "use_change")
        f2 = pool.submit(_race, "keep_current")
        assert sorted([f1.result(), f2.result()]) == [False, True]

    # Force a clean approved case for FOR UPDATE single-use consumption on PG.
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        conn.execute(
            "UPDATE change_cases SET state='used', decision='use_change', used_at_utc='' WHERE team_id=%s AND case_id=%s",
            (TEAM, review.case_id),
        )
        conn.commit()
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        check_change(conn, POSTGRES, team_id=TEAM, writer=_req_writer("req_pg_a"), change=planned_a, now=NOW)
        conn.commit()
    assert bool(cases.get_case(TEAM, review.case_id).used_at_utc)  # type: ignore[union-attr]


def test_c21_schedule_retime_checked_and_approved_interval_edit_survives_later_resend(tmp_path: Path) -> None:
    """C21: Explicit next_fire_at re-timing is conflict-checked; approved interval edit saves even when re-sent later."""

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduleManagementClass, ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType
    from storage.schedule_changes import ScheduleWriter

    settings = _sqlite_settings(tmp_path)
    store = ScheduleStore(storage_settings=settings)
    cases = ChangeCaseStore(settings)
    reqs = ChangeRequestStore(settings)

    # Part 1: Two requests re-time the same one-time reminder (explicit next_fire_at).
    reminder = ScheduledMessage(
        schedule_id="sched_retime_1",
        schedule_name="Dentist reminder",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_rt_1", task_type=MessageMetaType.REQUEST, problem_statement="Remind me"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        next_fire_at=(NOW + timedelta(days=1)).isoformat(),
        repeat_count=1,
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    reqs.open(team_id=TEAM, request_id="req_init_rt", person_id=ALICE, now=NOW)
    store.add(reminder, change_writer=ScheduleWriter(TEAM, _req_writer("req_init_rt")))
    reqs.open(team_id=TEAM, request_id="req_rt_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_rt_b", person_id=ALICE, now=NOW)

    # req_b moves next_fire_at to +1d2h -> succeeds and records ['next_fire_at'] in change_ledger.
    base_rt = store.get_scheduled_message("sched_retime_1")
    assert base_rt is not None
    reminder_b = base_rt.model_copy(update={"next_fire_at": (NOW + timedelta(days=1, hours=2)).isoformat()})
    saved_rt_b = store.update(reminder_b, base=base_rt, change_writer=ScheduleWriter(TEAM, _req_writer("req_rt_b")))
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        rows = conn.execute(
            "SELECT changed_fields FROM change_ledger WHERE team_id=? AND record_key=? ORDER BY position",
            (TEAM, "sched_retime_1"),
        ).fetchall()
    assert json.loads(str(rows[-1][0])) == ["next_fire_at"]

    # req_a tries to move next_fire_at to +1d5h -> MUST be refused with change_conflict!
    reminder_a = saved_rt_b.model_copy(update={"next_fire_at": (NOW + timedelta(days=1, hours=5)).isoformat()})
    with pytest.raises(ChangeRefused) as rt_err:
        store.update(reminder_a, base=saved_rt_b, change_writer=ScheduleWriter(TEAM, _req_writer("req_rt_a")))
    assert rt_err.value.reason is ChangeRefusal.CHANGE_CONFLICT

    # Part 2: Approved interval_ms edit saves when re-sent later even though next_fire_at is recomputed from wall time!
    recurring = ScheduledMessage(
        schedule_id="sched_interval_1",
        schedule_name="Hourly check",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_iv_1", task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        interval_ms=3_600_000,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    store.add(recurring, change_writer=ScheduleWriter(TEAM, _req_writer("req_init_rt")))
    reqs.open(team_id=TEAM, request_id="req_iv_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_iv_b", person_id=ALICE, now=NOW)

    # req_b changes interval_ms to 2 hours.
    base_iv = store.get_scheduled_message("sched_interval_1")
    assert base_iv is not None
    rec_b = base_iv.model_copy(
        update={"interval_ms": 7_200_000, "next_fire_at": (NOW + timedelta(hours=2)).isoformat()}
    )
    saved_iv_b = store.update(rec_b, base=base_iv, change_writer=ScheduleWriter(TEAM, _req_writer("req_iv_b")))

    # req_a tries to change interval_ms to 30 min -> refused, opens case.
    rec_a_first = saved_iv_b.model_copy(
        update={"interval_ms": 1_800_000, "next_fire_at": (NOW + timedelta(minutes=30)).isoformat()}
    )
    with pytest.raises(ChangeRefused) as iv_err:
        store.update(rec_a_first, base=saved_iv_b, change_writer=ScheduleWriter(TEAM, _req_writer("req_iv_a")))
    case_id = str(iv_err.value.details["case_id"])

    cases.open_review(
        team_id=TEAM,
        case_id=case_id,
        review_request_id="cr_iv_1",
        question="Switch interval to 30 min?",
        expires_at=NOW + timedelta(days=2),
        task_id="task_iv_a",
        requester_agent_id="lead",
        requester_agent_type="TeamArchitect",
        now=NOW,
    )
    cases.record_decision(
        team_id=TEAM,
        review_request_id="cr_iv_1",
        choice="use_change",
        decided_by=ALICE,
        note="",
        now=NOW + timedelta(minutes=10),
    )

    # Later re-send of the exact same interval_ms=1_800_000 has a DIFFERENT wall-clock next_fire_at (+45m)!
    # Because derived next_fire_at is excluded from planned_fields when interval_ms changes, it MUST succeed!
    rec_a_resend = saved_iv_b.model_copy(
        update={"interval_ms": 1_800_000, "next_fire_at": (NOW + timedelta(minutes=45)).isoformat()}
    )
    store.update(rec_a_resend, base=saved_iv_b, change_writer=ScheduleWriter(TEAM, _req_writer("req_iv_a")))
    loaded = store.get_scheduled_message("sched_interval_1")
    assert loaded is not None and loaded.interval_ms == 1_800_000


def test_c23_safe_open_exclusive_link_fallback_when_hard_links_unsupported(
    tmp_path: Path, monkeypatch: Any, caplog: Any
) -> None:
    """C23: When os.link fails with EOPNOTSUPP, exclusive around_rename falls back to O_EXCL copy and still refuses overwrites."""

    import errno
    import logging
    import os
    from ua_kernel import safe_open
    from ua_kernel.safe_open import UnsafePath

    root = tmp_path / "mount"
    root.mkdir()

    def _no_hard_links(*_args: Any, **_kwargs: Any) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", _no_hard_links)
    lock_ran = []

    def _around(finalize: Any) -> None:
        lock_ran.append(True)
        finalize()

    with caplog.at_level(logging.WARNING, logger="ua_kernel.safe_open"):
        with safe_open.writable_file(root, ("dest.txt",), exclusive=True, around_rename=_around) as writer:
            writer.write(b"payload-from-fallback")

    assert lock_ran == [True]
    assert (root / "dest.txt").read_bytes() == b"payload-from-fallback"
    assert "event=safe_open_exclusive_link_fallback" in caplog.text

    # Existing destination is still refused exclusively without overwriting!
    with pytest.raises(UnsafePath, match="Already exists"):
        with safe_open.writable_file(root, ("dest.txt",), exclusive=True, around_rename=_around) as writer:
            writer.write(b"must-not-overwrite")
    assert (root / "dest.txt").read_bytes() == b"payload-from-fallback"


def test_f1_file_write_planned_digest_binds_full_sha256_past_4k_and_binary(tmp_path: Path) -> None:
    """F1: file_write planned_digest hashes full SHA-256 so >4 KiB tail edits and equal-size binary swaps are rejected."""

    from types import SimpleNamespace
    from custom_tools import file_change_ledger
    from ua_kernel.instance_layout import InstanceLayout
    from tests.broker_access_support import forget_task_context_keys, signed_task_token, use_broker_authority_verifier
    from tests.task_work_support import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "inst_f1")
    layout.ensure_directories()
    layout.person_dir(ALICE).mkdir(parents=True, exist_ok=True)
    settings = _sqlite_settings(tmp_path, "f1_files.db")
    reqs = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    forget_task_context_keys()
    use_broker_authority_verifier()

    def _agent(tag: str) -> SimpleNamespace:
        tok = signed_task_token(
            ALICE, team_id=TEAM, roles=("member",), root_task_id=f"task_{tag}", request_id=f"req_{tag}"
        )
        reqs.open(team_id=TEAM, request_id=f"req_{tag}", person_id=ALICE, now=NOW)
        meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=tok))
        tm = SimpleNamespace(
            current_task_id=f"task_{tag}",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            storage_settings=settings,
        )
        return SimpleNamespace(
            id=f"agent_{tag}",
            team_id=TEAM,
            instance_root=str(layout.root),
            workspace_dir=str(layout.workspaces_dir),
            authorization_config={"enabled": False},
            task_manager=tm,
            test_task_id=f"task_{tag}",
        )

    try:
        agent_a = _agent("f1_a")
        agent_b = _agent("f1_b")
        # 1. >4 KiB UTF-8 payload altered past byte 4096 (same length & preview)
        set_agent_ref(agent_b)
        loc_text = file_change_ledger.checked_write_bytes("report.txt", b"initial-from-b", agent=agent_b)
        safe_payload = b"H" * 4096 + b"SAFE_TAIL_1234"
        evil_payload = b"H" * 4096 + b"EVIL_TAIL_9999"
        set_agent_ref(agent_a)
        with pytest.raises(ChangeRefused) as err:
            file_change_ledger.checked_write_bytes("report.txt", safe_payload, agent=agent_a)
        assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
        case_id = str(err.value.details["case_id"])
        cases.open_review(
            team_id=TEAM, case_id=case_id, review_request_id="cr_f1_text", question="Use safe?",
            expires_at=NOW + timedelta(days=2), task_id="task_f1_a",
            requester_agent_id="agent_f1_a", requester_agent_type="TeamLead", now=NOW,
        )
        cases.record_decision(
            team_id=TEAM, review_request_id="cr_f1_text", choice="use_change", decided_by=ALICE, note="", now=NOW,
        )
        with pytest.raises(ChangeRefused) as evil_err:
            file_change_ledger.checked_write_bytes("report.txt", evil_payload, agent=agent_a)
        assert evil_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        assert cases.get_case(TEAM, case_id).used_at_utc == ""  # type: ignore[union-attr]
        file_change_ledger.checked_write_bytes("report.txt", safe_payload, agent=agent_a)
        assert loc_text.path.read_bytes() == safe_payload

        # 2. Equal-size binary payloads with different bytes
        set_agent_ref(agent_b)
        loc_bin = file_change_ledger.checked_write_bytes("blob.bin", b"\xff\xfe0000", agent=agent_b)
        set_agent_ref(agent_a)
        with pytest.raises(ChangeRefused) as bin_err:
            file_change_ledger.checked_write_bytes("blob.bin", b"\xff\xfeAAAA", agent=agent_a)
        bin_case_id = str(bin_err.value.details["case_id"])
        cases.open_review(
            team_id=TEAM, case_id=bin_case_id, review_request_id="cr_f1_bin", question="Use binary?",
            expires_at=NOW + timedelta(days=2), task_id="task_f1_a",
            requester_agent_id="agent_f1_a", requester_agent_type="TeamLead", now=NOW,
        )
        cases.record_decision(
            team_id=TEAM, review_request_id="cr_f1_bin", choice="use_change", decided_by=ALICE, note="", now=NOW,
        )
        with pytest.raises(ChangeRefused) as bad_bin:
            file_change_ledger.checked_write_bytes("blob.bin", b"\xff\xfeZZZZ", agent=agent_a)
        assert bad_bin.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        assert cases.get_case(TEAM, bin_case_id).used_at_utc == ""  # type: ignore[union-attr]
        file_change_ledger.checked_write_bytes("blob.bin", b"\xff\xfeAAAA", agent=agent_a)
        assert loc_bin.path.read_bytes() == b"\xff\xfeAAAA"
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


def test_f7_checked_write_bytes_rejects_concurrent_replacement_before_check_change(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """F7: If another writer commits between pre-lock snapshot and ledger lock, checked_write_bytes aborts without corrupting brief/review."""

    from contextlib import contextmanager
    from types import SimpleNamespace
    from ua_kernel import safe_open
    from custom_tools import file_change_ledger
    from custom_tools.path_rules import PathPolicyError
    from ua_kernel.instance_layout import InstanceLayout
    from tests.broker_access_support import forget_task_context_keys, signed_task_token, use_broker_authority_verifier
    from tests.task_work_support import set_agent_ref

    layout = InstanceLayout.at(tmp_path / "inst_f7")
    layout.ensure_directories()
    layout.person_dir(ALICE).mkdir(parents=True, exist_ok=True)
    settings = _sqlite_settings(tmp_path, "f7_race.db")
    reqs = ChangeRequestStore(settings)
    forget_task_context_keys()
    use_broker_authority_verifier()

    def _agent(tag: str) -> tuple[SimpleNamespace, str]:
        tok = signed_task_token(
            ALICE, team_id=TEAM, roles=("member",), root_task_id=f"task_{tag}", request_id=f"req_{tag}"
        )
        rid = f"req_{tag}"
        meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=tok))
        tm = SimpleNamespace(
            current_task_id=f"task_{tag}",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            storage_settings=settings,
        )
        return (
            SimpleNamespace(
                id=f"agent_{tag}",
                team_id=TEAM,
                instance_root=str(layout.root),
                workspace_dir=str(layout.workspaces_dir),
                authorization_config={"enabled": False},
                task_manager=tm,
                test_task_id=f"task_{tag}",
            ),
            rid,
        )

    try:
        agent_a, req_a = _agent("f7_a")
        agent_b, req_b = _agent("f7_b")
        # Seed initial file before opening req_a and req_b so req_b's interleaved write commits cleanly.
        (layout.person_dir(ALICE) / "race_f7.txt").write_bytes(b"v1-original")
        reqs.open(team_id=TEAM, request_id=req_a, person_id=ALICE, now=NOW)
        reqs.open(team_id=TEAM, request_id=req_b, person_id=ALICE, now=NOW)
        set_agent_ref(agent_a)
        loc_f7_path = layout.person_dir(ALICE) / "race_f7.txt"

        orig_writable = safe_open.writable_file
        interleaved = [False]

        @contextmanager
        def _interleave(root: Path, parts: tuple[str, ...], **kwargs: Any):
            if not interleaved[0] and parts[-1] == "race_f7.txt":
                interleaved[0] = True
                # Request B commits while Request A holds a stale pre-lock snapshot!
                set_agent_ref(agent_b)
                file_change_ledger.checked_write_bytes("race_f7.txt", b"v2-from-B", agent=agent_b)
                set_agent_ref(agent_a)
            with orig_writable(root, parts, **kwargs) as fh:
                yield fh

        monkeypatch.setattr(safe_open, "writable_file", _interleave)
        with pytest.raises(PathPolicyError):
            file_change_ledger.checked_write_bytes("race_f7.txt", b"vA-from-A", agent=agent_a)

        # No stale review/case should have been saved for req_a!
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            rev_count = conn.execute(
                "SELECT COUNT(*) FROM change_reviews WHERE request_id = ?", (req_a,)
            ).fetchone()[0]
            case_count = conn.execute(
                "SELECT COUNT(*) FROM change_cases WHERE request_id = ?", (req_a,)
            ).fetchone()[0]
        assert rev_count == 0 and case_count == 0
        assert loc_f7_path.read_bytes() == b"v2-from-B"
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


def test_f2_schedule_row_values_tracks_nested_memory_and_policy_fields(tmp_path: Path) -> None:
    """F2: schedule_kind, notify, evidence_required, and notify_on_failure are read from schedule_memory / policy and enforced."""

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import (
        ScheduleMemoryPolicy,
        ScheduleTaskMemory,
        ScheduledMessage,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
    from storage.schedule_changes import ScheduleWriter, schedule_row_values

    settings = _sqlite_settings(tmp_path, "f2_sched.db")
    store = ScheduleStore(storage_settings=settings)
    reqs = ChangeRequestStore(settings)
    writer_a = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_f2_a"))
    writer_b = ScheduleWriter(team_id=TEAM, writer=_req_writer("req_f2_b"))

    sched = ScheduledMessage(
        schedule_id="sched_f2_1",
        schedule_name="Price Watch",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_f2", task_type=MessageMetaType.REQUEST, problem_statement="Check prices"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        interval_ms=3_600_000,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
        schedule_memory=ScheduleTaskMemory(
            schedule_kind="price_watch",
            policy=ScheduleMemoryPolicy(
                notify="on_change",
                notify_on_failure=False,
                evidence_required="fresh_source",
            ),
        ),
    )
    store.add(sched, change_writer=ScheduleWriter.person(TEAM, ALICE))
    row = store.get_row("sched_f2_1")
    assert row is not None
    vals = schedule_row_values(row)
    assert vals["schedule_kind"] == "price_watch"
    assert vals["notify"] == "on_change"
    assert vals["evidence_required"] == "fresh_source"
    assert vals["notify_on_failure"] == "no"

    reqs.open(team_id=TEAM, request_id="req_f2_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_f2_b", person_id=ALICE, now=NOW)

    # Request B updates all 4 nested fields -> recorded in change_ledger!
    base = store.get_scheduled_message("sched_f2_1")
    assert base is not None
    cand_b = base.model_copy(deep=True)
    cand_b.schedule_memory = ScheduleTaskMemory(
        schedule_kind="monitor",
        policy=ScheduleMemoryPolicy(
            notify="always",
            notify_on_failure=True,
            evidence_required="any_source",
        ),
    )
    saved_b = store.update(cand_b, base=base, change_writer=writer_b)

    # Request A tries to overwrite notify -> CHANGE_CONFLICT with real brief values, then NEEDS_PERSON_DECISION!
    cand_a = saved_b.model_copy(deep=True)
    cand_a.schedule_memory = ScheduleTaskMemory(
        schedule_kind="monitor",
        policy=ScheduleMemoryPolicy(
            notify="never",
            notify_on_failure=True,
            evidence_required="any_source",
        ),
    )
    with pytest.raises(ChangeRefused) as err:
        store.update(cand_a, base=saved_b, change_writer=writer_a)
    assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
    assert err.value.details["brief"]["now"] == {
        "evidence_required": "any_source",
        "notify": "always",
        "notify_on_failure": "yes",
        "schedule_kind": "monitor",
    }
    assert err.value.details["brief"]["you_planned"] == {"notify": "never"}
    with pytest.raises(ChangeRefused) as overlap:
        store.update(cand_a, base=saved_b, change_writer=writer_a)
    assert overlap.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION


def test_f3_save_review_refreshes_shown_position_on_escalated_open_case(tmp_path: Path) -> None:
    """F3: Refreshing an escalated OPEN case advances shown_position so approved use_change succeeds."""

    settings = _sqlite_settings(tmp_path, "f3_esc.db")
    cases = ChangeCaseStore(settings)
    ref = RecordRef(kind=ChangeRecordKind.FILE, key="users/alice/escalated.md")
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        for rid in ("esc_r1", "esc_r2", "esc_r3"):
            open_request(conn, SQLITE, team_id=TEAM, request_id=rid, person_id=ALICE, now=NOW)
        # Position 1 change by person
        record_change(
            conn, SQLITE, team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE),
            change=PlannedChange(
                record=ref, change_type=ChangeType.CHANGE, label="escalated.md",
                fields=frozenset({"content"}), current={"content": "v0"}, planned={"content": "v1"},
                current_version="v0",
            ),
            version="v1", now=NOW + timedelta(seconds=1),
        )
        # 3 requests hit conflict -> record is now escalated; esc_r3 opens case at shown_position=1
        r3_case_id = ""
        for rid in ("esc_r1", "esc_r2", "esc_r3"):
            with pytest.raises(ChangeRefused) as err:
                check_change(
                    conn, SQLITE, team_id=TEAM, writer=_req_writer(rid),
                    change=PlannedChange(
                        record=ref, change_type=ChangeType.CHANGE, label="escalated.md",
                        fields=frozenset({"content"}), current={"content": "v1"}, planned={"content": f"plan_{rid}"},
                        current_version="v1",
                    ),
                    now=NOW + timedelta(seconds=2),
                )
            assert err.value.review is not None
            save_review(conn, SQLITE, err.value.review)
            if rid == "esc_r3":
                r3_case_id = err.value.review.case_id

        # Position 2 change by person
        record_change(
            conn, SQLITE, team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE),
            change=PlannedChange(
                record=ref, change_type=ChangeType.CHANGE, label="escalated.md",
                fields=frozenset({"content"}), current={"content": "v1"}, planned={"content": "v2"},
                current_version="v1",
            ),
            version="v2", now=NOW + timedelta(seconds=3),
        )
        # esc_r3 retries against v2 while escalated -> reuses r3_case_id and MUST refresh shown_position to 2!
        planned_v2 = PlannedChange(
            record=ref, change_type=ChangeType.CHANGE, label="escalated.md",
            fields=frozenset({"content"}), current={"content": "v2"}, planned={"content": "plan_esc_r3"},
            current_version="v2",
        )
        with pytest.raises(ChangeRefused) as esc_err:
            check_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("esc_r3"), change=planned_v2, now=NOW + timedelta(seconds=4))
        assert esc_err.value.review is not None
        assert esc_err.value.review.case_id == r3_case_id
        save_review(conn, SQLITE, esc_err.value.review)
        conn.commit()

    refreshed = cases.get_case(TEAM, r3_case_id)
    assert refreshed is not None and refreshed.shown_position == 2 and refreshed.version_shown != ""

    # Person approves use_change -> immediate retry against v2 succeeds and consumes once!
    cases.open_review(
        team_id=TEAM, case_id=r3_case_id, review_request_id="cr_f3_1", question="Use v2 plan?",
        expires_at=NOW + timedelta(days=2), task_id="task_f3",
        requester_agent_id="lead", requester_agent_type="TeamLead", now=NOW + timedelta(seconds=5),
    )
    cases.record_decision(
        team_id=TEAM, review_request_id="cr_f3_1", choice="use_change", decided_by=ALICE, note="", now=NOW + timedelta(seconds=6),
    )
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        check_change(conn, SQLITE, team_id=TEAM, writer=_req_writer("esc_r3"), change=planned_v2, now=NOW + timedelta(seconds=7))
        conn.commit()
    consumed = cases.get_case(TEAM, r3_case_id)
    assert consumed is not None and consumed.used_at_utc != ""


def test_f8_change_case_store_withdraw_and_rebind_return_updated_rows_atomically(tmp_path: Path) -> None:
    """F8: withdraw_reviews_for_task returns updated WITHDRAWN rows (not stale ASKED rows) and rebind_reviews_for_task is atomic."""

    from storage.change_ledger import PendingReview

    settings = _sqlite_settings(tmp_path, "f8_cases.db")
    cases = ChangeCaseStore(settings)
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.begin_write()
        save_review(
            conn,
            SQLITE,
            PendingReview(
                team_id=TEAM,
                request_id="req_f8",
                record=RecordRef(kind=ChangeRecordKind.FILE, key="users/alice/f8.md"),
                person_id=ALICE,
                shown_position=1,
                case_id="case_f8_1",
                at=NOW,
                version_shown="v1",
                planned_fields=("content",),
                planned_digest="dig_f8",
                record_label="f8.md",
                brief_json="{}",
            ),
        )
        conn.commit()
    cases.open_review(
        team_id=TEAM, case_id="case_f8_1", review_request_id="cr_f8_1", question="Q?",
        expires_at=NOW + timedelta(days=2), task_id="task_f8",
        requester_agent_id="agent-old", requester_agent_type="TeamLead", now=NOW,
    )
    rebound = cases.rebind_reviews_for_task(TEAM, "task_f8", "agent-new", now=NOW + timedelta(seconds=1))
    assert rebound == ["cr_f8_1"]
    assert cases.rebind_reviews_for_task(TEAM, "task_f8", "agent-new", now=NOW + timedelta(seconds=2)) == []

    withdrawn = cases.withdraw_reviews_for_task(
        TEAM, "task_f8", now=NOW + timedelta(seconds=3), expected_requester_agent_id="agent-new", by="task_ended"
    )
    assert len(withdrawn) == 1
    assert withdrawn[0].state is CaseState.WITHDRAWN
    assert withdrawn[0].decision == "withdrawn"
    assert withdrawn[0].decided_by == "task_ended"
    assert withdrawn[0].decided_at_utc != ""
    # Second withdrawal returns empty list (no stale rows)
    assert cases.withdraw_reviews_for_task(TEAM, "task_f8", now=NOW + timedelta(seconds=4)) == []


def test_f9_noop_heartbeat_updates_do_not_write_empty_ledger_rows(tmp_path: Path) -> None:
    """F9: No-op heartbeat set_item_enabled / update_item write zero ledger rows and never trigger spurious conflicts."""

    from custom_agents.heartbeat_store import HeartbeatStore
    from storage.heartbeat_changes import HeartbeatWriter

    settings = _sqlite_settings(tmp_path, "f9_hb.db")
    store = HeartbeatStore(storage_settings=settings)
    store.ensure_source(source_id="src_f9", title="Team Heartbeat")
    reqs = ChangeRequestStore(settings)
    wa = HeartbeatWriter(team_id=TEAM, writer=_req_writer("req_hb_a"))
    wb = HeartbeatWriter(team_id=TEAM, writer=_req_writer("req_hb_b"))

    item = store.add_item(
        source_id="src_f9", title="Check inbox", instruction="Scan unread mail",
        conversation_id="conv_f9", enabled=True, writer=HeartbeatWriter.person(TEAM, ALICE),
    )
    reqs.open(team_id=TEAM, request_id="req_hb_a", person_id=ALICE, now=NOW)
    reqs.open(team_id=TEAM, request_id="req_hb_b", person_id=ALICE, now=NOW)

    # No-op set_item_enabled(True) and no-op update_item(same title) must NOT insert empty CHANGE rows!
    store.set_item_enabled(item.heartbeat_item_id, True, writer=wb)
    store.update_item(item.heartbeat_item_id, title="Check inbox", writer=wb)
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        change_rows = conn.execute(
            "SELECT change_type, changed_fields FROM change_ledger WHERE record_kind='heartbeat_item' AND record_key=?",
            (item.heartbeat_item_id,),
        ).fetchall()
    assert [(str(r[0]), str(r[1])) for r in change_rows] == [("create", '["*"]')]

    # Request A updating title succeeds with zero spurious conflict!
    updated = store.update_item(item.heartbeat_item_id, title="Check urgent inbox", writer=wa)
    assert updated is not None and updated.title == "Check urgent inbox"


@pytest.mark.asyncio
async def test_f10_agent_schedules_install_and_objective_link_switch_record_in_ledger(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """F10: Agent schedules.install records CREATE & refuses closed requests; _AgentLinkSwitch records link toggles."""

    from types import SimpleNamespace
    from custom_agents.heartbeat_store import HeartbeatStore
    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
    from custom_tools.providers.objectives import _AgentLinkSwitch
    from custom_transport.protocol1.authority_tokens import root_task_token
    from storage.heartbeat_changes import HeartbeatWriter
    from storage.schedule_changes import ScheduleWriter
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_people_store,
        broker_person_ref,
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.scheduled_run_support import _verified_team_frame, bind_test_scheduler, seed_test_task_custody

    forget_task_context_keys()
    try:
        people_store = broker_people_store()
        people_store.register(TEAM, ALICE, roles=("member",))
        settings = _sqlite_settings(tmp_path, "f10_sched.db")
        sched_store = ScheduleStore(storage_settings=settings)
        hb_store = HeartbeatStore(storage_settings=settings)
        hb_store.ensure_source(source_id="src_f10", title="HB")
        bound = bind_test_scheduler(monkeypatch, store=sched_store, team_id=TEAM, people_store=people_store)

        now_live = datetime.now(timezone.utc)
        gw_id = broker_gateway_identity(TEAM)
        open_tok = root_task_token(
            gw_id, team=TEAM, root_task_id="task_f10_open", request_id="req_f10_open",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        seed_test_task_custody(
            bound.schedule_ops._custody_repository,
            team_id=TEAM, task_id="task_f10_open", holder_agent_id="lead_1",
            person_ref=broker_person_ref(ALICE), request_id="req_f10_open",
        )
        create_body = {
            "request_id": "cmd_f10_1",
            "schedule_id": "sched_f10_created",
            "mode": "create",
            "management_class": "user",
            "name": "Created via install",
            "timing": {"kind": "interval", "interval_ms": 600_000},
            "repeat_count": 0,
            "enabled": True,
            "action": {"type": "task", "instruction": {"type": "inline", "text": "Run check."}},
        }
        frame_open = _verified_team_frame("schedules.install", create_body, sender_agent="lead_1", authority=open_tok, team=TEAM)
        reply_open = await bound.schedule_ops.handle(frame_open)
        assert reply_open["outcome"] == "ok"

        # Verify CREATE row was recorded under req_f10_open in change_ledger!
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            rows = conn.execute(
                "SELECT change_type, writer_kind, request_id FROM change_ledger WHERE record_kind='schedule' AND record_key='sched_f10_created'"
            ).fetchall()
        assert [(str(r[0]), str(r[1]), str(r[2])) for r in rows] == [("create", "request", "req_f10_open")]

        # A second open request edits the schedule via replace -> overlapping replace from req_f10_open
        # returns change_conflict with a blob-backed brief owned by BlobOwner(request_id, person_ref)!
        from custom_transport.protocol1.blobs import BlobOwner

        stored_blobs: list[tuple[bytes, Any]] = []

        class _FakeBlobs:
            async def put_and_register(
                self, data: bytes, owner: Any, *, media_type: str = "", name: str = ""
            ) -> dict[str, Any]:
                stored_blobs.append((data, owner))
                return {"sha256": "abc123", "size": len(data), "media_type": media_type, "name": name}

        bound.schedule_ops._blobs = _FakeBlobs()
        other_tok = root_task_token(
            gw_id, team=TEAM, root_task_id="task_f10_other", request_id="req_f10_other",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        seed_test_task_custody(
            bound.schedule_ops._custody_repository,
            team_id=TEAM, task_id="task_f10_other", holder_agent_id="lead_1",
            person_ref=broker_person_ref(ALICE), request_id="req_f10_other",
        )
        from custom_agents.schedule_store import schedule_record_digest

        cur_after_create = sched_store.get_scheduled_message("sched_f10_created")
        assert cur_after_create is not None
        replace_other = {
            **create_body,
            "request_id": "cmd_f10_other",
            "mode": "replace",
            "seen_version": schedule_record_digest(cur_after_create),
            "action": {"type": "task", "instruction": {"type": "inline", "text": "Other request edit."}},
        }
        reply_other = await bound.schedule_ops.handle(
            _verified_team_frame("schedules.install", replace_other, sender_agent="lead_1", authority=other_tok, team=TEAM)
        )
        assert reply_other["outcome"] == "ok"

        cur_after_other = sched_store.get_scheduled_message("sched_f10_created")
        assert cur_after_other is not None
        replace_conflict = {
            **create_body,
            "request_id": "cmd_f10_conflict",
            "mode": "replace",
            "seen_version": schedule_record_digest(cur_after_other),
            "action": {"type": "task", "instruction": {"type": "inline", "text": "Conflicting edit."}},
        }
        reply_conflict = await bound.schedule_ops.handle(
            _verified_team_frame("schedules.install", replace_conflict, sender_agent="lead_1", authority=open_tok, team=TEAM)
        )
        assert reply_conflict["outcome"] == "change_conflict"
        assert reply_conflict["case_id"]
        assert reply_conflict["brief"]["name"] == "change-brief.json"
        assert len(stored_blobs) == 1
        assert isinstance(stored_blobs[0][1], BlobOwner)
        assert stored_blobs[0][1].request_id == "req_f10_open"
        assert stored_blobs[0][1].person_ref == broker_person_ref(ALICE)

        # Closing the request refuses a subsequent schedules.install with request_closed!
        ChangeRequestStore(settings).close(
            team_id=TEAM, request_id="req_f10_open", person_id=ALICE, now=NOW, state=RequestState.ENDED
        )
        closed_body = {**create_body, "request_id": "cmd_f10_2", "schedule_id": "sched_f10_after_close"}
        frame_closed = _verified_team_frame("schedules.install", closed_body, sender_agent="lead_1", authority=open_tok, team=TEAM)
        reply_closed = await bound.schedule_ops.handle(frame_closed)
        assert reply_closed["outcome"] == "request_closed"

        # _AgentLinkSwitch records schedule and heartbeat link switches in change_ledger!
        use_broker_authority_verifier()
        link_tok = signed_task_token(ALICE, team_id=TEAM, roles=("member",))
        link_req_id = link_tok.bound_to.request_id
        ChangeRequestStore(settings).open(team_id=TEAM, request_id=link_req_id, person_id=ALICE, now=NOW)
        meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=link_tok))
        fake_agent = SimpleNamespace(
            id="lead_1",
            team_id=TEAM,
            authorization_config={"enabled": False},
            _schedule_store=sched_store,
            _heartbeat_store=hb_store,
            task_manager=SimpleNamespace(
                current_task_id="task_f10_link",
                get_task_info=lambda _tid: SimpleNamespace(meta=meta),
                storage_settings=settings,
            ),
            test_task_id="task_f10_link",
        )
        hb_item = hb_store.add_item(
            source_id="src_f10", title="Link HB", instruction="Check link",
            conversation_id="conv_f10", enabled=True,
            writer=HeartbeatWriter.person(TEAM, ALICE),
        )
        sched_link_item = ScheduledMessage(
            schedule_id="sched_f10_link",
            schedule_name="Link Sched",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id="t_l", task_type=MessageMetaType.REQUEST, problem_statement="Run"),
            payload_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            interval_ms=3_600_000,
            next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
            created_at=NOW.isoformat(),
            claim_team_id=TEAM,
            enabled=True,
        )
        sched_store.add(sched_link_item, change_writer=ScheduleWriter.person(TEAM, ALICE))
        from tests.task_work_support import set_agent_ref

        switcher = _AgentLinkSwitch(agent=fake_agent, _heartbeats=hb_store)
        set_agent_ref(fake_agent)
        try:
            switcher.switch_schedule(
                "obj_f10",
                SimpleNamespace(schedule_id="sched_f10_link"),  # type: ignore[arg-type]
                False,
            )
            switcher.switch_heartbeat(
                "obj_f10",
                SimpleNamespace(heartbeat_item_id=hb_item.heartbeat_item_id),  # type: ignore[arg-type]
                False,
            )
        finally:
            set_agent_ref(None)
        with connect_sqlite(str(settings.sqlite_path)) as conn:
            switched = conn.execute(
                "SELECT record_kind, record_key, request_id FROM change_ledger WHERE request_id = ? ORDER BY position",
                (link_req_id,),
            ).fetchall()
        assert [(str(r[0]), str(r[1]), str(r[2])) for r in switched] == [
            ("schedule", "sched_f10_link", link_req_id),
            ("heartbeat_item", hb_item.heartbeat_item_id, link_req_id),
        ]
    finally:
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_c35_c39_permit_backed_schedule_install_real_occurrence_local_run_and_checks_off(
    tmp_path: Path, monkeypatch: Any, caplog: Any
) -> None:
    """C35 + C39: Locally claimed permit-backed runs (no custody row) resolve context_id from worker_records occurrence or local runtime state via ChangeCaseStore, refuse unresolved when checks are on, and succeed unchecked when checks are off."""

    import logging
    from custom_agents.schedule_store import ScheduleStore, schedule_record_digest
    from custom_transport.protocol1.authority_tokens import root_task_token, schedule_permit_token
    from custom_transport.protocol1.blobs import BlobOwner
    from storage.schedule_changes import ScheduleWriter
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_people_store,
        broker_person_ref,
        broker_scheduler_identity,
        forget_task_context_keys,
    )
    from tests.scheduled_run_support import (
        _verified_team_frame,
        bind_test_scheduler,
        seed_test_permit_run,
        seed_test_task_custody,
    )

    forget_task_context_keys()
    try:
        people_store = broker_people_store()
        people_store.register(TEAM, ALICE, roles=("member",))
        settings = _sqlite_settings(tmp_path, "c35_c39_permit.db")
        sched_store = ScheduleStore(storage_settings=settings)
        bound = bind_test_scheduler(monkeypatch, store=sched_store, team_id=TEAM, people_store=people_store)

        stored_blobs: list[tuple[bytes, Any]] = []

        class _FakeBlobs:
            async def put_and_register(
                self, data: bytes, owner: Any, *, media_type: str = "", name: str = ""
            ) -> dict[str, Any]:
                stored_blobs.append((data, owner))
                return {"sha256": "c39sha", "size": len(data), "media_type": media_type, "name": name}

        bound.schedule_ops._blobs = _FakeBlobs()
        now_live = datetime.now(timezone.utc)
        gw_id = broker_gateway_identity(TEAM)
        sched_id = broker_scheduler_identity(TEAM)

        # 1. Create source schedule via gateway-signed root token.
        gw_tok = root_task_token(
            gw_id, team=TEAM, root_task_id="task_c39_gw", request_id="req_c39_gw",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        seed_test_task_custody(
            bound.schedule_ops._custody_repository,
            team_id=TEAM, task_id="task_c39_gw", holder_agent_id="lead_1",
            person_ref=broker_person_ref(ALICE), request_id="req_c39_gw",
        )
        base_body = {
            "request_id": "cmd_c39_src",
            "schedule_id": "sched_c39_src",
            "mode": "create",
            "management_class": "user",
            "name": "Source",
            "timing": {"kind": "interval", "interval_ms": 600_000},
            "repeat_count": 0,
            "enabled": True,
            "action": {"type": "task", "instruction": {"type": "inline", "text": "Initial."}},
        }
        assert (
            await bound.schedule_ops.handle(
                _verified_team_frame("schedules.install", base_body, sender_agent="lead_1", authority=gw_tok, team=TEAM)
            )
        )["outcome"] == "ok"

        # 2. Seed a locally claimed worker occurrence + change_requests row (context_id, root_task_id=occ.task_id)
        #    with NO team_services_task_custody row (matching real production local claims!).
        seed_test_permit_run(
            sched_store,
            team_id=TEAM,
            schedule_id="sched_c39_src",
            task_id="task_occ_c39_1",
            request_id="ctx_c39_run_1",
            agent_id="worker_c39",
            person_id=ALICE,
            now=now_live,
        )
        assert (
            bound.schedule_ops._custody_repository.open_schedule_tasks(
                TEAM, "worker_c39", "sched_c39_src", person_ref=broker_person_ref(ALICE)
            )
            == []
        )

        # Also save a REAL RuntimeSnapshotV3 for an in-process lead local scheduled run (NO custody row, NO occurrence)
        # BEFORE the person's edit so save_task_runtime -> record_task_request_state admits schedule_run_c39_lead for real!
        from custom_messages.contracts.access_v2 import ScheduleRunIdentityV1
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
        from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
        from custom_messages.contracts.task_v1 import Task
        from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
        from tests.broker_access_support import use_broker_authority_verifier

        permit = schedule_permit_token(
            sched_id, team=TEAM, schedule_id="sched_c39_src",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        use_broker_authority_verifier()
        lead_snapshot = RuntimeSnapshotV3(
            schema_version=3,
            tasks=[
                TaskSnapshotRecord(
                    task_id="task_lead_local_c39",
                    state=ProgressState.IN_PROGRESS,
                    task=Task(
                        task_id="task_lead_local_c39",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="Local lead scheduled run.",
                    ),
                    header=MessageHeader(from_agent_id="scheduler"),
                    meta=MessageMeta(
                        requester_type=RequesterType.TIMER_REQUESTER,
                        gateway_context=GatewayContext(
                            canonical_user_id=ALICE,
                            scheduled_job_id="sched_c39_src",
                            schedule_run=ScheduleRunIdentityV1(
                                permit=permit,
                                context_id="schedule_run_c39_lead",
                                started_at_utc=now_live,
                            ),
                        ),
                    ),
                    owner_person_id=ALICE,
                )
            ]
        )
        bound.schedule_ops._runtime_state_repository.save_task_runtime(
            owner_agent_id="lead_local_c39",
            owner_agent_name="TeamLead",
            team_id=TEAM,
            owner_named_agent_type="TeamArchitect",
            expect_existing=False,
            runtime_state_json=lead_snapshot.model_dump_json(),
        )

        # Person edits sched_c39_src AFTER both scheduled runs started!
        cur_before_person = sched_store.get_scheduled_message("sched_c39_src")
        assert cur_before_person is not None
        cand_person = cur_before_person.model_copy(deep=True)
        cand_person.payload.problem_statement = "Person updated instruction"
        sched_store.update(
            cand_person, base=cur_before_person, change_writer=ScheduleWriter.person(TEAM, ALICE)
        )
        cur_after_person = sched_store.get_scheduled_message("sched_c39_src")
        assert cur_after_person is not None

        # 3. Locally claimed permit run tries to replace sched_c39_src -> MUST hit change_conflict
        #    with BlobOwner.request_id == ctx_c39_run_1 (NOT overwrite person's edit)!
        replace_body = {
            **base_body,
            "request_id": "cmd_c39_permit_replace",
            "mode": "replace",
            "seen_version": schedule_record_digest(cur_after_person),
            "action": {"type": "task", "instruction": {"type": "inline", "text": "Permit wants to overwrite."}},
        }
        conflict_reply = await bound.schedule_ops.handle(
            _verified_team_frame(
                "schedules.install", replace_body, sender_agent="worker_c39", authority=permit, team=TEAM
            )
        )
        assert conflict_reply["outcome"] == "change_conflict"
        assert conflict_reply["case_id"]
        assert len(stored_blobs) == 1
        assert isinstance(stored_blobs[0][1], BlobOwner)
        assert stored_blobs[0][1].request_id == "ctx_c39_run_1"
        still = sched_store.get_scheduled_message("sched_c39_src")
        assert still is not None and still.payload.problem_statement == "Person updated instruction"

        # 4. In-process lead local scheduled run (saved via real RuntimeSnapshotV3, NO custody row, NO occurrence)
        #    also resolves schedule_run_c39_lead (admitted by record_task_request_state) and hits change_conflict!
        lead_conflict = await bound.schedule_ops.handle(
            _verified_team_frame(
                "schedules.install",
                {**replace_body, "request_id": "cmd_c39_lead_replace"},
                sender_agent="lead_local_c39",
                authority=permit,
                team=TEAM,
            )
        )
        assert lead_conflict["outcome"] == "change_conflict"
        assert len(stored_blobs) == 2
        assert stored_blobs[1][1].request_id == "schedule_run_c39_lead"

        # 5. Unresolved permit run (active occurrence with NO admitted change_requests row):
        #    - When request_conflict_checks is True -> refuses request_closed + logs event=team_schedule_install_permit_run_unresolved
        #    - When request_conflict_checks is False -> falls back to unchecked scheduled writer + logs event=team_schedule_install_permit_checks_disabled and SUCCEEDS!
        from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
        from storage.schedule_worker_repository import occurrence_index_columns

        occ_unadmitted = ScheduleOccurrenceV1(
            occurrence_id="occ_unadmitted_c39",
            schedule_id="sched_c39_src",
            due_at=now_live.isoformat(),
            task_id="task_unadmitted_c39",
            team_id=TEAM,
            owner_canonical_user_id=ALICE,
            named_agent_type="TeamArchitect",
            execution_digest="test-digest",
            agent_id="worker_unadmitted",
            claim_token="claim_unadmitted",
            state="admitted",
            created_at_utc=now_live,
            admitted_at_utc=now_live,
        )
        st, da, aa, fa = occurrence_index_columns(occ_unadmitted)
        with sched_store.worker_records._connect() as conn:
            conn.execute(
                "INSERT INTO schedule_occurrences("
                "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
                "state,due_at,admitted_at,finished_at,payload_json"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    occ_unadmitted.occurrence_id, occ_unadmitted.schedule_id, occ_unadmitted.task_id,
                    occ_unadmitted.team_id, occ_unadmitted.owner_canonical_user_id, occ_unadmitted.agent_id,
                    st, da, aa, fa, occ_unadmitted.model_dump_json(),
                ),
            )
            conn.commit()
        unadmitted_body = {
            **base_body,
            "request_id": "cmd_c39_unadmitted_on",
            "schedule_id": "sched_c39_unadmitted_on",
            "mode": "create",
        }
        with caplog.at_level(logging.WARNING):
            refused_on = await bound.schedule_ops.handle(
                _verified_team_frame(
                    "schedules.install", unadmitted_body, sender_agent="worker_unadmitted", authority=permit, team=TEAM
                )
            )
        assert refused_on["outcome"] == "request_closed"
        assert "event=team_schedule_install_permit_run_unresolved" in caplog.text

        # Now operator turns off agent.request_conflict_checks -> same permit run SUCCEEDS!
        bound.schedule_ops._request_conflict_checks = False
        unadmitted_off_body = {
            **base_body,
            "request_id": "cmd_c39_unadmitted_off",
            "schedule_id": "sched_c39_unadmitted_off",
            "mode": "create",
        }
        with caplog.at_level(logging.INFO):
            ok_off = await bound.schedule_ops.handle(
                _verified_team_frame(
                    "schedules.install",
                    unadmitted_off_body,
                    sender_agent="worker_unadmitted",
                    authority=permit,
                    team=TEAM,
                )
            )
        assert ok_off["outcome"] == "ok"
        assert "event=team_schedule_install_permit_checks_disabled" in caplog.text
    finally:
        forget_task_context_keys()


def test_c36_schedule_install_client_surfaces_change_conflict_brief_and_refusals(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """C36: install_schedule_via_team_services_sync maps change_conflict (fetching brief from UA1_BLOBS), needs_person_decision, and request_closed to typed ChangeRefused."""

    from types import SimpleNamespace
    from custom_agents.schedule_install_client import install_schedule_via_team_services_sync
    from custom_agents.schedule_store import ScheduleStore, schedule_record_digest
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
    from custom_transport.protocol1.authority_tokens import root_task_token
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_people_store,
        broker_person_ref,
        forget_task_context_keys,
    )
    from tests.scheduled_run_support import bind_test_scheduler, seed_test_task_custody
    from tests.task_work_support import set_agent_ref

    forget_task_context_keys()
    try:
        people_store = broker_people_store()
        people_store.register(TEAM, ALICE, roles=("member",))
        settings = _sqlite_settings(tmp_path, "c36_client.db")
        sched_store = ScheduleStore(storage_settings=settings)
        bound = bind_test_scheduler(monkeypatch, store=sched_store, team_id=TEAM, people_store=people_store)

        now_live = datetime.now(timezone.utc)
        gw_id = broker_gateway_identity(TEAM)
        tok_a = root_task_token(
            gw_id, team=TEAM, root_task_id="task_c36_a", request_id="req_c36_a",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        tok_b = root_task_token(
            gw_id, team=TEAM, root_task_id="task_c36_b", request_id="req_c36_b",
            person_ref=broker_person_ref(ALICE), issued=now_live,
        )
        seed_test_task_custody(
            bound.schedule_ops._custody_repository,
            team_id=TEAM, task_id="task_c36_a", holder_agent_id="lead_1",
            person_ref=broker_person_ref(ALICE), request_id="req_c36_a",
        )
        agent = SimpleNamespace(
            id="lead_1", agent_id="lead_1", team_id=TEAM, is_team_lead=True, named_agent_type="TeamArchitect",
            _schedule_store=sched_store, _process_host=bound.host,
        )

        def _sched(instruction: str) -> ScheduledMessage:
            return ScheduledMessage(
                schedule_id="sched_c36_1",
                schedule_name="Client test",
                management_class=ScheduleManagementClass.USER,
                payload=Task(task_id="t", task_type=MessageMetaType.REQUEST, problem_statement=instruction),
                payload_meta=MessageMeta(
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(canonical_user_id=ALICE),
                ),
                interval_ms=600_000,
                enabled=True,
                claim_team_id=TEAM,
            )

        set_agent_ref(agent)
        try:
            # Create under req_c36_a, then start req_c36_b and update under req_c36_b, then conflict under req_c36_a!
            install_schedule_via_team_services_sync(agent, _sched("v1"), mode="create", authority_token=tok_a)
            seed_test_task_custody(
                bound.schedule_ops._custody_repository,
                team_id=TEAM, task_id="task_c36_b", holder_agent_id="lead_1",
                person_ref=broker_person_ref(ALICE), request_id="req_c36_b",
            )
            s1 = sched_store.get_scheduled_message("sched_c36_1")
            assert s1 is not None
            install_schedule_via_team_services_sync(
                agent, _sched("v2 from B"), mode="replace", authority_token=tok_b,
                seen_version=schedule_record_digest(s1),
            )
            s2 = sched_store.get_scheduled_message("sched_c36_1")
            assert s2 is not None
            with pytest.raises(ChangeRefused) as err_conflict:
                install_schedule_via_team_services_sync(
                    agent, _sched("v3 from A"), mode="replace", authority_token=tok_a,
                    seen_version=schedule_record_digest(s2),
                )
            assert err_conflict.value.reason is ChangeRefusal.CHANGE_CONFLICT
            case_id = err_conflict.value.details["case_id"]
            assert case_id
            # Brief was fetched from UA1_BLOBS and decoded into a structured dict!
            assert isinstance(err_conflict.value.details["brief"], dict)
            assert err_conflict.value.details["brief"]["you_planned"]["instruction"] == "v3 from A"

            # Retrying the same conflicting replace raises typed NEEDS_PERSON_DECISION with case_id!
            with pytest.raises(ChangeRefused) as err_npd:
                install_schedule_via_team_services_sync(
                    agent, _sched("v3 from A"), mode="replace", authority_token=tok_a,
                    seen_version=schedule_record_digest(s2),
                )
            assert err_npd.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
            assert err_npd.value.details["case_id"] == case_id

            # Closing req_c36_a raises typed REQUEST_CLOSED!
            ChangeRequestStore(settings).close(
                team_id=TEAM, request_id="req_c36_a", person_id=ALICE, now=NOW, state=RequestState.ENDED
            )
            with pytest.raises(ChangeRefused) as err_closed:
                install_schedule_via_team_services_sync(
                    agent, _sched("v4 after close"), mode="replace", authority_token=tok_a,
                    seen_version=schedule_record_digest(s2),
                )
            assert err_closed.value.reason is ChangeRefusal.REQUEST_CLOSED
        finally:
            set_agent_ref(None)
    finally:
        forget_task_context_keys()


def test_c38_objective_resume_surfaces_case_id_when_person_paused_linked_schedule(tmp_path: Path) -> None:
    """C38: When a person pauses a linked schedule and the lead resumes the Objective, _switch_links reports case_id in incomplete and leaves the person's pause alone."""

    from types import SimpleNamespace
    from custom_agents.objective_lifecycle import _switch_links
    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
    from custom_messages.records.objectives import ObjectiveRecord, ObjectiveScheduleLink
    from custom_tools.providers.objectives import _AgentLinkSwitch
    from storage.schedule_changes import ScheduleWriter
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref

    forget_task_context_keys()
    use_broker_authority_verifier()
    try:
        settings = _sqlite_settings(tmp_path, "c38_obj.db")
        sched_store = ScheduleStore(storage_settings=settings)
        tok = signed_task_token(ALICE, team_id=TEAM, roles=("member",))
        req_id = tok.bound_to.request_id
        ChangeRequestStore(settings).open(team_id=TEAM, request_id=req_id, person_id=ALICE, now=NOW)

        # Schedule created, then paused by the person AFTER req_id opened!
        sched = ScheduledMessage(
            schedule_id="sched_c38_1",
            schedule_name="Managed sched",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id="t_c38", task_type=MessageMetaType.REQUEST, problem_statement="Run"),
            payload_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE),
            ),
            interval_ms=3_600_000,
            next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
            created_at=NOW.isoformat(),
            claim_team_id=TEAM,
            enabled=True,
        )
        sched_store.add(sched, change_writer=ScheduleWriter.person(TEAM, ALICE))
        sched_store.set_enabled("sched_c38_1", False, change_writer=ScheduleWriter.person(TEAM, ALICE))

        meta = SimpleNamespace(gateway_context=SimpleNamespace(canonical_user_id=ALICE, task_context=tok))
        fake_agent = SimpleNamespace(
            id="lead_1",
            team_id=TEAM,
            authorization_config={"enabled": False},
            _schedule_store=sched_store,
            task_manager=SimpleNamespace(
                current_task_id="task_c38",
                get_task_info=lambda _tid: SimpleNamespace(meta=meta),
                storage_settings=settings,
            ),
            test_task_id="task_c38",
        )
        objective = ObjectiveRecord(
            objective_id="obj_c38",
            title="Test Obj",
            desired_outcome="Ship cleanly",
            why="Keep linked schedule in sync",
            horizon="finite",
            owner_canonical_user_id=ALICE,
            schedule_links=[
                ObjectiveScheduleLink(
                    schedule_id="sched_c38_1",
                    managed_by_objective=True,
                    disabled_by_objective_pause=True,
                )
            ],
        )
        switcher = _AgentLinkSwitch(agent=fake_agent)
        set_agent_ref(fake_agent)
        try:
            switched, failures, skipped = _switch_links(
                objective, switcher, enabled=True, tolerate_missing=False
            )
        finally:
            set_agent_ref(None)

        assert switched == {}
        assert skipped == []
        assert len(failures) == 1
        assert failures[0].startswith("schedule:sched_c38_1 refused: change_conflict case_id=")
        # Person's pause is preserved!
        still = sched_store.get_scheduled_message("sched_c38_1")
        assert still is not None and still.enabled is False
    finally:
        forget_task_context_keys()
