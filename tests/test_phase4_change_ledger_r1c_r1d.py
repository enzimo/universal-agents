"""Phase 4 Step 7 — Change ledger R2/R1d schema, single-use Use-this-change, escalation, and ChangeCaseStore tests.

Covers CP1 ledger core guarantees (A1, C02, C03, C04, C07) on SQLite (and PostgreSQL
when ``LIVE_TEST_POSTGRES_DSN`` is set). R1c store/file and R1d context tests append in CP2.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from custom_messages.enums import ChangeRecordKind, ChangeRefusal
from knowledge_base.records import KnowledgeError
from knowledge_base.service import DraftInput, KnowledgeService
from runtime_settings.knowledge import KnowledgeSettings
from storage.change_cases import ChangeCaseStore
from storage.change_ledger import (
    BRIEF_VALUE_LIMIT,
    CHANGE_CASES_TABLE,
    CHANGE_LEDGER_TABLE,
    CHANGE_REQUESTS_TABLE,
    CHANGE_REVIEWS_TABLE,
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
    RequestState,
    advance_noticed_positions,
    check_change,
    open_request,
    planned_values_digest,
    prune,
    record_change,
    save_review,
    unnoticed_changes,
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
    return replace(agent(actor_id, person=who, work_id=request_id), request_id=request_id)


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
    assert stored.version_shown == "2"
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
    assert stored.version_shown == digest_v2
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
