"""Tests for Phase 4 Step 7 A4 (R3 scheduled runs on Protocol 1).

Covers:
- Admission & closure of ``change_requests`` rows for BOTH scheduler-signed
  ``task_context`` (with ``schedule_id`` + ``person``) AND permit-backed
  ``ScheduleRunIdentityV1`` (with ``person``), including durable ``token_digest``
  reuse across restarts and ``require_same_request_identity`` tamper protection.
- System schedules (without a person) never open a ``change_requests`` row and
  write as ``ChangeWriterKind.SYSTEM`` (never checked, never counted).
- ``verified_work`` / ``agent_change_writer`` producing ``ChangeWriterKind.SCHEDULED``
  carrying the verified ``work_id`` as ``request_id``; rule (b) conflict checks
  enforced on checked scheduled runs (and C01 fail-closed refusal when a checked
  ``SCHEDULED`` writer lacks a ``request_id``).
- Schedule-aware expiry in ``TeamChangeReviewService`` capped at
  ``min(now + 2d, schedule.next_fire_at)``.
- Gateway R3 announcement routing: scheduled run WITH ``delivery_ref`` routes to
  that delivery chat (only when owned by ``case.person_id``); scheduled run
  WITHOUT ``delivery_ref`` stays strictly Inbox-only even when a proactive
  session exists for the person.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_control.authority_verifier import IdentityRejected
from assistant_gateway.access_inbox import GatewayAccessInbox, GatewayAccessInboxSettings
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.application.access_reviews import CHANGE_REVIEW_CHOICES
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from ua_kernel.gateway_domain.message_types import ACCESS_REVIEW_MESSAGE_TYPE
from custom_agents import access_runtime
from custom_agents.change_writers import agent_change_writer, verified_work
from custom_messages.contracts.access_v2 import SCHEDULE_RUN_ID_PREFIX, ScheduleRunIdentityV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ChangeRecordKind, ChangeRefusal, MessageMetaType, ProgressState
from storage.access_repository import AccessRepository
from storage.change_cases import ChangeCaseStore
from storage.change_ledger import (
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    record_change,
    save_review,
)
from storage.change_ledger_schema import ensure_ledger_tables
from storage.config import resolve_storage_settings
from storage.runtime_state_repository import create_runtime_state_repository
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from storage.team_custody_repository import NewTaskCustodyRequest
from team_services.change_reviews import CHANGE_REVIEW_EXPIRY
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_schedule_permit,
    signed_scheduler_token,
    use_broker_authority_verifier,
)
from tests.test_phase4_change_reviews_r2 import (
    DELIVERY_REF,
    TEAM,
    _StubIdentity,
    _build_team_services_stack,
    _make_agent_authority,
    _make_delivery,
    _seed_conflict_case,
    _uuid7_like,
)

NOW = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _broker_verifier():
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


def _save_snapshot(repo: Any, task: TaskSnapshotRecord, *, agent_id: str = "agent-sched", existing: bool = False) -> None:
    snap = RuntimeSnapshotV3(schema_version=3, tasks=[task], task_queue=[task.task_id])
    repo.save_task_runtime(
        owner_agent_id=agent_id,
        owner_agent_name="SchedWorker",
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=snap.model_dump_json(),
        expect_existing=existing,
    )


def _request_rows(storage: Any) -> dict[str, tuple[str, str]]:
    with connect_sqlite(storage.sqlite_path) as conn:
        rows = conn.execute("SELECT request_id, state, root_task_id FROM change_requests").fetchall()
    return {str(r[0]): (str(r[1]), str(r[2])) for r in rows}


def test_r3_scheduler_signed_and_permit_backed_runs_admit_and_close_while_system_schedule_skips(
    tmp_path: Path,
) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "r3.db")}})
    repo = create_runtime_state_repository(storage)

    # 1. Scheduler-signed task_context for Alice opens change_requests with root_task_id and closes on terminal
    sched_tok = signed_scheduler_token(
        "alice", team_id=TEAM, roles=("member",), root_task_id="task-sched-tok", schedule_id="sched_1"
    )
    tok_task = TaskSnapshotRecord(
        task_id="task-sched-tok",
        state=ProgressState.ACCEPTED,
        task=Task(task_id="task-sched-tok", task_type=MessageMetaType.REQUEST, problem_statement="Daily report"),
        header=MessageHeader(message_id="msg-tok", timestamp=NOW.isoformat()),
        meta=MessageMeta(gateway_context=GatewayContext(source="scheduler", task_context=sched_tok)),
        owner_person_id="alice",
    )
    _save_snapshot(repo, tok_task, agent_id="agent-tok")
    assert _request_rows(storage)[sched_tok.bound_to.request_id] == ("open", "task-sched-tok")

    # Tampering with admitted scheduled run identity is rejected by require_same_request_identity
    stripped = tok_task.model_copy(
        update={"meta": MessageMeta(gateway_context=GatewayContext(source="scheduler")), "state": ProgressState.COMPLETED}
    )
    with pytest.raises(IdentityRejected):
        _save_snapshot(repo, stripped, agent_id="agent-tok", existing=True)

    # Normal terminal save closes it cleanly (reusing durable token_digest proof!)
    _save_snapshot(repo, tok_task.model_copy(update={"state": ProgressState.COMPLETED}), agent_id="agent-tok", existing=True)
    assert _request_rows(storage)[sched_tok.bound_to.request_id] == ("ended", "task-sched-tok")

    # 2. Permit-backed ScheduleRunIdentityV1 for Alice opens & closes change_requests and rejects tampering
    permit = signed_schedule_permit("sched_2", person_id="alice", team_id=TEAM, roles=("member",))
    run_id = f"{SCHEDULE_RUN_ID_PREFIX}_run_42"
    schedule_run = ScheduleRunIdentityV1(permit=permit, context_id=run_id, started_at_utc=NOW)
    permit_task = TaskSnapshotRecord(
        task_id="task-sched-permit",
        state=ProgressState.ACCEPTED,
        task=Task(task_id="task-sched-permit", task_type=MessageMetaType.REQUEST, problem_statement="Hourly check"),
        header=MessageHeader(message_id="msg-permit", timestamp=NOW.isoformat()),
        meta=MessageMeta(gateway_context=GatewayContext(source="scheduler", schedule_run=schedule_run)),
        owner_person_id="alice",
    )
    _save_snapshot(repo, permit_task, agent_id="agent-permit")
    assert _request_rows(storage)[run_id] == ("open", "task-sched-permit")

    tampered_permit = permit_task.model_copy(update={"owner_person_id": "bob", "state": ProgressState.COMPLETED})
    with pytest.raises(IdentityRejected):
        _save_snapshot(repo, tampered_permit, agent_id="agent-permit", existing=True)

    _save_snapshot(
        repo, permit_task.model_copy(update={"state": ProgressState.CANCELLED}), agent_id="agent-permit", existing=True
    )
    assert _request_rows(storage)[run_id] == ("stopped", "task-sched-permit")

    # 3. System schedule (no person) opens NO change_requests row
    sys_tok = signed_scheduler_token(None, team_id=TEAM, root_task_id="task-sys-sched", schedule_id="sched_sys")
    sys_task = TaskSnapshotRecord(
        task_id="task-sys-sched",
        state=ProgressState.ACCEPTED,
        task=Task(task_id="task-sys-sched", task_type=MessageMetaType.REQUEST, problem_statement="System cleanup"),
        header=MessageHeader(message_id="msg-sys", timestamp=NOW.isoformat()),
        meta=MessageMeta(gateway_context=GatewayContext(source="scheduler", task_context=sys_tok)),
        owner_person_id=None,
    )
    _save_snapshot(repo, sys_task, agent_id="agent-sys")
    assert set(_request_rows(storage)) == {sched_tok.bound_to.request_id, run_id}


def test_r3_scheduled_writer_enforces_rule_b_and_c01_missing_work_id_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "r3_ruleb.db")}})
    ref = RecordRef(kind=ChangeRecordKind.FILE, key="users/alice/metrics.md")

    # Verify verified_work + agent_change_writer for person scheduled run vs system schedule
    person_ctx = SimpleNamespace(
        issuer="scheduler", issuer_roles=("scheduler",), schedule_id="sched_1", person_id="alice", context_id="srun_1"
    )
    sys_ctx = SimpleNamespace(
        issuer="scheduler", issuer_roles=("scheduler",), schedule_id="sched_sys", person_id="", context_id="srun_sys"
    )
    monkeypatch.setattr(access_runtime, "verified_task_context", lambda ag: ag.ctx)
    p_agent = SimpleNamespace(_request_conflict_checks=True, ctx=person_ctx)
    s_agent = SimpleNamespace(_request_conflict_checks=True, ctx=sys_ctx)

    work = verified_work(p_agent)
    assert work.is_scheduled is True and work.request_id == "srun_1"
    sched_writer = agent_change_writer(p_agent)
    assert sched_writer == ChangeWriter(ChangeWriterKind.SCHEDULED, request_id="srun_1", person_id="alice", checked=True)
    assert agent_change_writer(s_agent) == ChangeWriter(
        ChangeWriterKind.SYSTEM, coordination_request_id="srun_sys"
    )

    # Open scheduled run, record a concurrent person edit, then verify rule (b) refuses the scheduled run!
    with connect_sqlite(storage.sqlite_path) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id="srun_1", person_id="alice", root_task_id="t-srun-1", now=NOW)
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id="alice"),
            change=PlannedChange(
                record=ref,
                change_type=ChangeType.CHANGE,
                label="metrics.md",
                fields=frozenset({"content"}),
                current={"content": "v1"},
                planned={"content": "v2"},
                current_version="v1",
            ),
            version="v2",
            now=NOW + timedelta(seconds=5),
        )
        with pytest.raises(ChangeRefused) as err:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=sched_writer,
                change=PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label="metrics.md",
                    fields=frozenset({"content"}),
                    current={"content": "v2"},
                    planned={"content": "sched-v3"},
                    current_version="v2",
                ),
                now=NOW + timedelta(seconds=10),
            )
        assert err.value.reason is ChangeRefusal.CHANGE_CONFLICT
        assert err.value.review is not None
        save_review(conn, SQLITE, err.value.review)

        # C01: A checked SCHEDULED writer without a verified work_id fails closed (REQUEST_CLOSED)
        with pytest.raises(ChangeRefused) as missing_err:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=ChangeWriter(ChangeWriterKind.SCHEDULED, request_id="", person_id="alice", checked=True),
                change=PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label="metrics.md",
                    fields=frozenset({"content"}),
                    current={"content": "v2"},
                    planned={"content": "bad"},
                    current_version="v2",
                ),
                now=NOW + timedelta(seconds=15),
            )
        assert missing_err.value.reason is ChangeRefusal.REQUEST_CLOSED
        conn.commit()


@pytest.mark.asyncio
async def test_r3_schedule_aware_expiry_caps_at_next_fire_at_or_two_days(tmp_path: Path) -> None:
    env = _build_team_services_stack(tmp_path, authorization_enabled=False, now=NOW)
    next_fires: dict[str, datetime] = {
        "sched_short": NOW + timedelta(hours=6),
        "sched_long": NOW + timedelta(days=5),
    }

    def _expiry(_case: Any, schedule_id: str | None, now: datetime) -> datetime:
        default_deadline = now + CHANGE_REVIEW_EXPIRY
        if schedule_id and schedule_id in next_fires:
            nf = next_fires[schedule_id]
            if now < nf < default_deadline:
                return nf
        return default_deadline

    env["change_reviews"]._expiry_for_case = _expiry

    async def _seed_and_open(task_id: str, req_id: str, schedule_id: str, key: str, dref: str | None) -> Any:
        env["custody_repo"].record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task_id,
                root_task_id=task_id,
                parent_task_id=None,
                request_id=f"work-{task_id}",
                task_number=1,
                origin="scheduled",
                requester_id="edge_main",
                requester_target="edge",
                target_kind="agent",
                target_id="lead-1",
                dispatch_message_id=_uuid7_like(),
                authority_token=None,
                person_ref="pref_alice",
                schedule_id=schedule_id,
                objective_id=None,
                delivery_ref=dref,
                conversation_id=None,
                copy_expires_at=NOW + timedelta(days=7),
                now=NOW,
            )
        )
        env["custody_repo"].process_claim(
            team_id=TEAM,
            task_id=task_id,
            claimant_agent_id="lead-1",
            claimant_runtime_id="rt_lead",
            claimant_agent_type="TeamLead",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset({"TeamLead"}),
            claimant_session_role="lead",
            claimant_session_id="sess_lead",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=NOW,
        )
        c = _seed_conflict_case(
            env["storage"],
            request_id=f"work-{task_id}",
            root_task_id=task_id,
            person_id="user-alice",
            record_key=key,
            record_label=key.rsplit("/", 1)[-1],
            now=NOW,
        )
        await env["access_requests"].handle_access_request(
            _make_delivery(
                kind="access.request",
                body={
                    "request_id": req_id,
                    "task_id": task_id,
                    "what": {"type": "change_review", "case_id": c.case_id, "question": "Scheduled conflict?"},
                },
                now=NOW,
                issuer_runtime="rt_lead",
                issuer_agent="lead-1",
                cert_roles=("lead_host",),
                session=SimpleNamespace(role="lead", agent_type="TeamLead"),
                authority=_make_agent_authority(root_task_id=task_id, person_ref="pref_alice"),
            )
        )
        return env["case_store"].get_case(TEAM, c.case_id)

    # 1. 6-hour schedule -> expires at now + 6h (NOT 2d!)
    short_case = await _seed_and_open("root-short", "cr_short", "sched_short", "users/alice/short.md", DELIVERY_REF)
    assert datetime.fromisoformat(short_case.expires_at_utc) == NOW + timedelta(hours=6)

    # 2. 5-day schedule without delivery_ref -> capped at 2d, stays Inbox-only (no access.review(open) emitted!)
    env["js"].published.clear()
    long_case = await _seed_and_open("root-long", "cr_long", "sched_long", "users/alice/long.md", None)
    assert datetime.fromisoformat(long_case.expires_at_utc) == NOW + timedelta(days=2)
    frames = [json.loads(raw.decode("utf-8")) for _subj, raw in env["js"].published]
    assert [f["kind"] for f in frames] == ["access.decision"]
    assert frames[0]["body"]["status"] == {"state": "waiting", "decider": "person"}


@pytest.mark.asyncio
async def test_r3_gateway_routes_scheduled_review_to_delivery_chat_or_inbox_only(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "r3_gw.db")}})
    AccessRepository(storage)
    case_store = ChangeCaseStore(storage)

    # Open two scheduled change reviews for Alice: one with delivery_ref, one without!
    c_chat = _seed_conflict_case(
        storage, request_id="work-s1", root_task_id="root-s1", person_id="user-alice",
        record_key="users/alice/s_chat.md", record_label="s_chat.md", now=NOW,
    )
    opened_chat, ok1 = case_store.open_review(
        team_id=TEAM,
        case_id=c_chat.case_id,
        review_request_id="cr_sched_chat",
        question="Scheduled job with delivery chat?",
        expires_at=NOW + timedelta(hours=6),
        task_id="root-s1",
        requester_agent_id="lead-1",
        requester_agent_type="TeamLead",
        schedule_id="sched_chat",
        conversation_id="",
        delivery_ref=DELIVERY_REF,
        now=NOW,
    )
    assert ok1 and opened_chat is not None

    c_inbox_only = _seed_conflict_case(
        storage, request_id="work-s2", root_task_id="root-s2", person_id="user-alice",
        record_key="users/alice/s_inbox.md", record_label="s_inbox.md", now=NOW,
    )
    opened_inbox, ok2 = case_store.open_review(
        team_id=TEAM,
        case_id=c_inbox_only.case_id,
        review_request_id="cr_sched_inbox_only",
        question="Inbox-only scheduled job?",
        expires_at=NOW + timedelta(hours=6),
        task_id="root-s2",
        requester_agent_id="lead-1",
        requester_agent_type="TeamLead",
        schedule_id="sched_inbox_only",
        conversation_id="",
        delivery_ref="",
        now=NOW,
    )
    assert ok2 and opened_inbox is not None

    delivery_session = SimpleNamespace(
        session_key="telegram:alice:delivery",
        channel_name="telegram",
        user_id="111",
        chat_id="chat-delivery",
        thread_id=None,
        conversation_id="conv-delivery",
        owner_canonical_user_id="user-alice",
        status="active",
    )
    proactive_session = SimpleNamespace(
        session_key="web:alice:proactive",
        channel_name="web",
        user_id="alice-web",
        chat_id="chat-proactive",
        thread_id=None,
        conversation_id="conv-proactive",
        owner_canonical_user_id="user-alice",
        status="active",
    )
    emitted: list[GatewayDeliveryEvent] = []

    async def _emit(ev: GatewayDeliveryEvent) -> None:
        emitted.append(ev)

    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="inst-r3",
            lead_agent_type="TeamLead",
            inbox_url="http://localhost:8080/webchat",
            instance_root=tmp_path,
            storage_settings=storage,
            cedar_binary=None,
            authorization_enabled=False,
        ),
        memberships=MembershipRoles(_StubIdentity()),
        session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _cid: None),
        proactive_session=lambda: proactive_session,  # MUST NOT be used for Inbox-only scheduled runs!
        emit_delivery_event=_emit,
        protocol1_work=None,
        person_ref_resolver=lambda pid: f"pref_{pid}",
        session_by_delivery_ref=lambda ref: delivery_session if ref == DELIVERY_REF else None,
    )

    # run_once() claims both: delivery_ref review announces in delivery_session; Inbox-only emits NO chat message!
    await inbox.run_once()
    assert len(emitted) == 1
    assert emitted[0].access_request_id == "cr_sched_chat"
    assert emitted[0].session_key == "telegram:alice:delivery"
    assert emitted[0].scheduled_job_id == "sched_chat"
    assert emitted[0].message_type == ACCESS_REVIEW_MESSAGE_TYPE
    assert emitted[0].review_choices == CHANGE_REVIEW_CHOICES
    # F12: Scheduled-run announcements omit "or reply in this thread" since replies cannot steer scheduled runs.
    assert "reply in this thread" not in emitted[0].text.lower()
    assert "review it in the inbox" in emitted[0].text.lower()

    # Both reviews appear in Alice's Inbox (and neither appears in admin's Inbox)!
    alice_reviews = (await inbox.inbox("user-alice"))["reviews"]
    assert {r["request_id"] for r in alice_reviews} == {"cr_sched_chat", "cr_sched_inbox_only"}
    assert (await inbox.inbox("user-admin"))["reviews"] == []


def test_c30_child_owner_permit_review_task_admits_row_and_updates_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C30: A lead child review task carrying a fresh owner-permit ScheduleRunIdentityV1 admits its row and saves changes."""

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import RequesterType, ScheduleManagementClass
    from storage.schedule_changes import ScheduleWriter

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c30.db")}})
    rt_repo = create_runtime_state_repository(storage)
    sched_store = ScheduleStore(storage_settings=storage)

    # Create a real user schedule owned by admin
    sched = ScheduledMessage(
        schedule_id="sched_repair_1",
        schedule_name="Repairable check",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t_payload", task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="admin-1"),
        ),
        interval_ms=3_600_000,
        next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    sched_store.add(sched)

    # 1. A child review task (parent_task_id set, fresh ScheduleRunIdentityV1 via owner permit) admits its own row!
    owner_permit = signed_schedule_permit(
        "sched_maint", person_id="admin-1", team_id=TEAM, roles=("admin",), owner_permit=True
    )
    fresh_run_id = f"{SCHEDULE_RUN_ID_PREFIX}_maint_review_1"
    review_run = ScheduleRunIdentityV1(permit=owner_permit, context_id=fresh_run_id, started_at_utc=NOW)
    child_review_task = TaskSnapshotRecord(
        task_id="task_review_child_1",
        state=ProgressState.ACCEPTED,
        task=Task(
            task_id="task_review_child_1",
            parent_task_id="task_ownerless_worker_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Review stuck ownerless worker and repair schedule",
        ),
        header=MessageHeader(message_id="msg-c30", timestamp=NOW.isoformat()),
        meta=MessageMeta(gateway_context=GatewayContext(source="scheduler", schedule_run=review_run)),
        owner_person_id="admin-1",
    )
    _save_snapshot(rt_repo, child_review_task, agent_id="agent-lead-c30")
    assert _request_rows(storage)[fresh_run_id] == ("open", "task_review_child_1")

    # 2. The lead review task updates the schedule using its verified_work() writer -> succeeds and records in ledger!
    review_ctx = SimpleNamespace(
        issuer="scheduler",
        issuer_roles=("scheduler",),
        schedule_id="sched_maint",
        person_id="admin-1",
        context_id=fresh_run_id,
    )
    monkeypatch.setattr(access_runtime, "verified_task_context", lambda _ag: review_ctx)
    writer = agent_change_writer(SimpleNamespace(_request_conflict_checks=True))
    assert writer == ChangeWriter(ChangeWriterKind.SCHEDULED, request_id=fresh_run_id, person_id="admin-1", checked=True)

    updated = sched.model_copy(
        deep=True, update={"interval_ms": 7_200_000, "next_fire_at": (NOW + timedelta(hours=2)).isoformat()}
    )
    sched_store.update(updated, base=sched, change_writer=ScheduleWriter(TEAM, writer))
    row_after = sched_store.get_row("sched_repair_1")
    assert row_after is not None and row_after["interval_ms"] == 7_200_000

    # Verify the change was recorded in change_ledger under fresh_run_id
    with connect_sqlite(storage.sqlite_path) as conn:
        led_rows = conn.execute(
            "SELECT writer_kind, request_id, person_id FROM change_ledger WHERE record_key = ?",
            ("sched_repair_1",),
        ).fetchall()
    assert ("scheduled", fresh_run_id, "admin-1") in [(str(r[0]), str(r[1]), str(r[2])) for r in led_rows]

    # 3. Completing a normal delegated child sharing an already-admitted root's schedule_run does NOT close root's row!
    delegated_child = TaskSnapshotRecord(
        task_id="task_delegated_sub_1",
        state=ProgressState.COMPLETED,
        task=Task(
            task_id="task_delegated_sub_1",
            parent_task_id="task_review_child_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Subtask",
        ),
        header=MessageHeader(message_id="msg-sub", timestamp=NOW.isoformat()),
        meta=MessageMeta(gateway_context=GatewayContext(source="scheduler", schedule_run=review_run)),
        owner_person_id="admin-1",
    )
    _save_snapshot(rt_repo, delegated_child, agent_id="agent-sub-c30")
    assert _request_rows(storage)[fresh_run_id] == ("open", "task_review_child_1")

    # 4. Completing task_review_child_1 itself closes its row cleanly.
    _save_snapshot(
        rt_repo, child_review_task.model_copy(update={"state": ProgressState.COMPLETED}), agent_id="agent-lead-c30", existing=True
    )
    assert _request_rows(storage)[fresh_run_id] == ("ended", "task_review_child_1")


def test_c31_production_schedule_aware_expiry_uses_real_schedule_store_and_logs_fallbacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C31: Production schedule_aware_expiry(schedule_store) handles interval, cron, missing, and logged errors."""

    import logging

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import RequesterType, ScheduleManagementClass
    from team_services.change_reviews import schedule_aware_expiry

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c31.db")}})
    sched_store = ScheduleStore(storage_settings=storage)

    # 1. Interval schedule firing in 6 hours (< 2 days)
    interval_sched = ScheduledMessage(
        schedule_id="sched_interval_6h",
        schedule_name="Six-hour job",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t1", task_type=MessageMetaType.REQUEST, problem_statement="Run 6h"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="alice"),
        ),
        interval_ms=6 * 3_600_000,
        next_fire_at=(NOW + timedelta(hours=6)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    sched_store.add(interval_sched)

    # 2. Cron schedule firing in 5 days (> 2 days -> capped at 2 days)
    cron_sched = ScheduledMessage(
        schedule_id="sched_cron_5d",
        schedule_name="Weekly cron",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_id="t2", task_type=MessageMetaType.REQUEST, problem_statement="Run weekly"),
        payload_meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="alice"),
        ),
        cron_expression="0 9 * * 1",
        cron_timezone="UTC",
        next_fire_at=(NOW + timedelta(days=5)).isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    sched_store.add(cron_sched)

    expiry_fn = schedule_aware_expiry(sched_store)
    dummy_case: Any = SimpleNamespace(case_id="case_c31")

    assert expiry_fn(dummy_case, "sched_interval_6h", NOW) == NOW + timedelta(hours=6)
    assert expiry_fn(dummy_case, "sched_cron_5d", NOW) == NOW + CHANGE_REVIEW_EXPIRY
    assert expiry_fn(dummy_case, "sched_missing", NOW) == NOW + CHANGE_REVIEW_EXPIRY
    assert expiry_fn(dummy_case, None, NOW) == NOW + CHANGE_REVIEW_EXPIRY

    # 3. Storage error falls back to 2 days AND emits structured warning log
    class _BrokenStore:
        def get_row(self, _sid: str) -> Any:
            raise RuntimeError("sqlite locked")

    broken_fn = schedule_aware_expiry(_BrokenStore())
    with caplog.at_level(logging.WARNING, logger="team_services.change_reviews"):
        assert broken_fn(dummy_case, "sched_broken", NOW) == NOW + CHANGE_REVIEW_EXPIRY
    assert "event=change_review_expiry_schedule_lookup_failed" in caplog.text
    assert "schedule_id=sched_broken" in caplog.text

    # 4. Unparseable next_fire_at falls back to 2 days AND logs structured warning
    caplog.clear()
    bad_fn = schedule_aware_expiry(SimpleNamespace(get_row=lambda _sid: {"next_fire_at": "not-a-timestamp"}))
    with caplog.at_level(logging.WARNING, logger="team_services.change_reviews"):
        assert bad_fn(dummy_case, "sched_bad_ts", NOW) == NOW + CHANGE_REVIEW_EXPIRY
    assert "event=change_review_expiry_schedule_lookup_failed" in caplog.text
    assert "schedule_id=sched_bad_ts" in caplog.text
