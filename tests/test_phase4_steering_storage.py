"""Unit tests for Phase 4 Step 5 steering-hold and request-intent SQL storage (CP2)."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import pytest

from storage.config import SqliteStorageSettings, StorageSettings, resolve_storage_settings
from storage.operation_outcomes import CommandOutcome
from storage.protocol1_durable_repository import NewDurableOutboxEntry, Protocol1DurableOutboxRepository
from storage.sql_dialect import POSTGRES, SQLITE
from storage.team_custody_fsm import STATE_COMPLETED
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    PERSON_STEER_RETENTION,
    TeamCustodyRepository,
)
from storage.team_steering_sql import (
    INTENT_TEXT_MAX_CHARS,
    IntentSetRefused,
    STEERING_STATE_COLLECTING,
    STEERING_STATE_DECIDED,
    STEERING_STATE_PASSED_ON,
    STEERING_STATE_TIMED_OUT,
    STEERING_STATE_WITH_LEAD,
    SteeringDecisionDispatch,
    SteeringDecisionRefused,
    SteeringSessionPlan,
    SteeringTargetInsert,
    TARGET_MODE_HELD,
    TARGET_MODE_UNREACHABLE,
    _lock_clause,
    normalize_intent_text,
)

BACKENDS = [
    "sqlite",
    pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
]

TEAM = "team_steer"
OWNER_SCOPE = f"team_services:{TEAM}"
T0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


@contextmanager
def _steering_storage(backend: str, tmp_path: Path) -> Iterator[StorageSettings]:
    if backend == "sqlite":
        yield StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team.db")))
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL steering storage tests")
    schema = f"test_steer_{uuid4().hex[:12]}"
    admin = connect_postgres(dsn)
    try:
        admin.execute(f'CREATE SCHEMA "{schema}"')
        admin.commit()
    finally:
        admin.close()
    scoped_dsn = make_conninfo(dsn, options=f"-c search_path={schema},public")
    try:
        yield resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": scoped_dsn}})
    finally:
        cleanup = connect_postgres(dsn)
        try:
            cleanup.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            cleanup.commit()
        finally:
            cleanup.close()


def _make_outbox_entry(
    message_id: str,
    *,
    kind: str = "task.steer",
    task_id: str = "task_1",
    subject: str = "work.control.agent_1",
    idempotency_key: str | None = None,
) -> NewDurableOutboxEntry:
    return NewDurableOutboxEntry(
        message_id=message_id,
        owner_scope=f"team_services:{TEAM}",
        team_id=TEAM,
        kind=kind,
        primary_subject=subject,
        primary_headers={"Nats-Msg-Id": idempotency_key or message_id},
        primary_frame_text=f'{{"message_id":"{message_id}","kind":"{kind}"}}',
        primary_idempotency_key=idempotency_key or message_id,
        created_at_utc=T0,
        expires_at_utc=T0 + timedelta(hours=1),
        effective_expires_at_utc=T0 + timedelta(hours=1),
        task_id=task_id,
    )


def _make_replay_admission(
    key: str,
    *,
    now: datetime,
    kind: str = "task.account",
    runtime: str = "rt_worker_1",
) -> Any:
    from storage.protocol1_replay_ledger import ReplayAdmission

    return ReplayAdmission(
        receiver_scope=OWNER_SCOPE,
        installation="inst_steer",
        runtime=runtime,
        membership_epoch=1,
        message_id=f"msg_{uuid4().hex[:12]}",
        kind=kind,
        frame_digest=f"sha256:{key}",
        idempotency_key=key,
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(days=7),
    )


def _setup_repo(tmp_path: Path) -> tuple[StorageSettings, TeamCustodyRepository, Protocol1DurableOutboxRepository]:
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "team.db")))
    repo = TeamCustodyRepository(settings)
    outbox = Protocol1DurableOutboxRepository(settings)
    return settings, repo, outbox


def _seed_claimed_task(
    repo: TeamCustodyRepository,
    *,
    task_id: str,
    root_task_id: str,
    parent_task_id: str | None,
    holder_agent_id: str,
    person_ref: str = "person_alice",
    request_id: str = "req_1",
    agent_type: str = "Worker",
) -> None:
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_task_id,
            parent_task_id=parent_task_id,
            request_id=request_id,
            task_number=1,
            origin="person_request" if parent_task_id is None else "delegation",
            target_kind="agent",
            target_id=holder_agent_id,
            requester_target="edge" if parent_task_id is None else "agent",
            requester_id="edge_1" if parent_task_id is None else "lead_1",
            dispatch_message_id=f"disp_req_{task_id}",
            authority_token=None,
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            conversation_id="conv_1",
            delivery_ref="deliv_1",
            copy_expires_at=T0 + timedelta(days=1),
            now=T0,
        ),
    )
    repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=f"rt_{holder_agent_id}",
        claimant_agent_type=agent_type,
        claimant_roles=frozenset({"lead_host" if parent_task_id is None else "worker_host"}),
        claimant_agent_types=frozenset({agent_type}),
        claimant_session_role="lead" if parent_task_id is None else "worker",
        custody_window={"kind": "always_on", "seconds": 300},
        now=T0,
        build_confirmed_outbox=lambda rec: _make_outbox_entry(
            f"confirmed_{rec.task_id}", kind="custody.confirmed", task_id=rec.task_id
        ),
    )


def _outcome(key: str, *, actor: str = "person_alice", kind: str = "tasks.steer") -> CommandOutcome:
    return CommandOutcome(
        team_id=TEAM,
        retry_key=key,
        person_id=actor,
        kind=kind,
        body_digest=f"fp_{key}",
        now=T0,
        reply_for=lambda payload: (
            {"outcome": "ok", "state": "accepted", "holds_sent": int(payload[1]), "duplicate": False}
            if isinstance(payload, tuple)
            else dict(payload)
        ),
    )


def test_accept_steering_session_direct_subtasks_only_and_restart_persistence(tmp_path: Path) -> None:
    """C08 + B4: Only open claimed direct subtasks of root are passed; sibling requests and grandchildren excluded."""

    settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_1")
    _seed_claimed_task(repo, task_id="sub_2", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_2")
    # Grandchild (parent is sub_1, not root_1): must NOT be held directly by lead (C08).
    _seed_claimed_task(
        repo, task_id="grand_1", root_task_id="root_1", parent_task_id="sub_1", holder_agent_id="worker_3"
    )
    # Sibling request subtask: must NEVER be touched.
    _seed_claimed_task(
        repo, task_id="root_2", root_task_id="root_2", parent_task_id=None, holder_agent_id="lead_1", request_id="req_2"
    )
    _seed_claimed_task(
        repo,
        task_id="sib_1",
        root_task_id="root_2",
        parent_task_id="root_2",
        holder_agent_id="worker_4",
        request_id="req_2",
    )

    seen_subtasks: list[str] = []

    def _plan(root_row: Any, direct: Any) -> SteeringSessionPlan:
        seen_subtasks.extend(r.task_id for r in direct)
        targets = tuple(
            SteeringTargetInsert(
                task_id=r.task_id,
                holder_agent_id=r.holder_agent_id,
                delivery_mode=TARGET_MODE_HELD,
                reachable=True,
                hold_steer_id=f"hold_{r.task_id}",
                hold_outbox=_make_outbox_entry(f"msg_hold_{r.task_id}", task_id=r.task_id),
            )
            for r in direct
        )
        return SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_COLLECTING,
            holds_sent=len(targets),
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=15),
            hold_until=T0 + timedelta(seconds=300),
            lead_outbox=None,
            targets=targets,
        )

    reply, entries, req_id = repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_1",
        steer_id="ps_1",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Change focus to EU",
        text_excerpt="Change focus to EU",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_1"),
        now=T0,
        plan_builder=_plan,
    )
    assert seen_subtasks == ["sub_1", "sub_2"]
    assert reply == {"outcome": "ok", "state": "accepted", "holds_sent": 2, "duplicate": False}
    assert len(entries) == 2
    assert req_id == "req_1"
    repo.close()

    # Reopen from disk to prove B4 durability.
    reopened = TeamCustodyRepository(settings)
    session = reopened.get_steering_session(TEAM, "ps_1")
    assert session is not None
    assert session.state == STEERING_STATE_COLLECTING
    assert session.holds_sent == 2
    assert session.text == "Change focus to EU"
    assert reopened.active_steering_hold_roots(TEAM) == frozenset({"root_1"})
    targets = reopened.list_steering_targets(TEAM, "ps_1")
    assert [t.task_id for t in targets] == ["sub_1", "sub_2"]
    assert targets[0].hold_steer_ids == ("hold_sub_1",)


def test_account_collection_early_wake_and_pre_extension_id_matching(tmp_path: Path) -> None:
    """C04 + A1: Account matching works across pre- and post-extension steer_ids and wakes lead once reachable targets report."""

    _settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_1")
    _seed_claimed_task(repo, task_id="sub_2", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_2")

    def _plan(_root: Any, _direct: Any) -> SteeringSessionPlan:
        return SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_COLLECTING,
            holds_sent=1,
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=15),
            hold_until=T0 + timedelta(seconds=300),
            lead_outbox=None,
            targets=(
                SteeringTargetInsert(
                    task_id="sub_1",
                    holder_agent_id="worker_1",
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id="hold_1_orig",
                    hold_outbox=_make_outbox_entry("msg_h1", task_id="sub_1"),
                ),
                SteeringTargetInsert(
                    task_id="sub_2",
                    holder_agent_id="worker_2",
                    delivery_mode=TARGET_MODE_UNREACHABLE,
                    reachable=False,
                ),
            ),
        )

    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_1",
        steer_id="ps_acc",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Switch to plan B",
        text_excerpt="Switch to plan B",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_acc"),
        now=T0,
        plan_builder=_plan,
    )

    # Extend hold early -> appends new hold_steer_id while keeping hold_1_orig (C03 + C04).
    t_ext = T0 + timedelta(seconds=5)
    ext_reply, ext_entries, _ = repo.extend_steering_hold(
        team_id=TEAM,
        person_steering_id="ps_acc",
        root_task_id="root_1",
        requested_until=t_ext + timedelta(seconds=900),
        max_hold_until=t_ext + timedelta(seconds=300),
        now=t_ext,
        command_outcome=_outcome("req_ext_1", actor="lead_1", kind="steering.decide"),
        is_agent_reachable=lambda aid: aid == "worker_1",
        build_refresh_hold_outbox=lambda _s, t, h, _u: (
            "hold_1_ext",
            _make_outbox_entry("msg_h1_ext", task_id=t.task_id, subject=f"work.control.{h}"),
        ),
    )
    assert ext_reply["outcome"] == "ok"
    assert ext_reply["state"] == "hold_extended"
    # C03: Clamped to t_ext + 300s (not t_ext + 900s), formatted as contract wire timestamp (.mmmZ).
    assert ext_reply["hold_until"] == "2026-12-06T12:05:05.000Z"
    assert len(ext_entries) == 1
    assert ext_reply["unreachable"] == ["sub_2"]

    # Second extension refused with extension_used.
    with pytest.raises(SteeringDecisionRefused) as exc_info:
        repo.extend_steering_hold(
            team_id=TEAM,
            person_steering_id="ps_acc",
            root_task_id="root_1",
            requested_until=t_ext + timedelta(seconds=100),
            max_hold_until=t_ext + timedelta(seconds=300),
            now=t_ext + timedelta(seconds=1),
            command_outcome=_outcome("req_ext_2", actor="lead_1", kind="steering.decide"),
            is_agent_reachable=lambda _aid: True,
            build_refresh_hold_outbox=lambda _s, t, h, _u: (
                "hold_1_ext2",
                _make_outbox_entry("msg_h1_ext2", task_id=t.task_id),
            ),
        )
    assert exc_info.value.outcome == "extension_used"

    # Late safe_point account carrying the PRE-extension hold_1_orig still matches via production path and wakes lead!
    acct_res = repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="sub_1",
        sender_agent_id="worker_1",
        custody_token=None,
        progress_state="paused",
        now=t_ext + timedelta(seconds=2),
        replay_admission=_make_replay_admission(
            "task.account:sub_1:hold_1_orig:safe_point",
            now=t_ext + timedelta(seconds=2),
        ),
        account_steer_id="hold_1_orig",
        account_stage_type="safe_point",
        account_body={"task_id": "sub_1", "steer_id": "hold_1_orig", "sequence": 1, "stage": {"type": "safe_point", "note": "60% done"}},
        build_lead_steer_outbox=lambda s: _make_outbox_entry(
            f"lead_wake_{s.person_steering_id}", task_id=s.root_task_id, subject=f"work.control.{s.lead_agent_id}"
        ),
    )
    assert acct_res.applied is True
    assert acct_res.steering_account_result is not None
    assert acct_res.steering_account_result.matched is True
    assert acct_res.steering_account_result.lead_triggered is True
    assert acct_res.steering_account_result.lead_outbox_entry is not None
    session = repo.get_steering_session(TEAM, "ps_acc")
    assert session is not None
    assert session.state == STEERING_STATE_WITH_LEAD
    assert session.lead_message_id == "lead_wake_ps_acc"


def test_account_wait_expiry_hold_expiry_decide_coverage_and_steering_seen(tmp_path: Path) -> None:
    """A1/A2/C07: Account-wait scanner, hold-expiry scanner, decide coverage enforcement, and steering_seen."""

    _settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_1")
    _seed_claimed_task(repo, task_id="sub_2", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_2")

    def _plan(_root: Any, direct: Any) -> SteeringSessionPlan:
        return SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_COLLECTING,
            holds_sent=len(direct),
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=15),
            hold_until=T0 + timedelta(seconds=60),
            lead_outbox=None,
            targets=tuple(
                SteeringTargetInsert(
                    task_id=r.task_id,
                    holder_agent_id=r.holder_agent_id,
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id=f"hold_{r.task_id}",
                    hold_outbox=_make_outbox_entry(f"msg_hold_{r.task_id}", task_id=r.task_id),
                )
                for r in direct
            ),
        )

    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_1",
        steer_id="ps_dec",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Adjust S1 only",
        text_excerpt="Adjust S1 only",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_dec"),
        now=T0,
        plan_builder=_plan,
    )

    # Account wait timer wakes lead at T0 + 15s.
    woke = repo.trigger_due_steering_account_waits(
        team_id=TEAM,
        now=T0 + timedelta(seconds=15),
        build_lead_steer_outbox=lambda s: _make_outbox_entry(f"lead_due_{s.person_steering_id}", task_id=s.root_task_id),
    )
    assert len(woke) == 1

    # Missing sub_2 triggers tasks_not_covered.
    with pytest.raises(SteeringDecisionRefused) as cov_err:
        repo.decide_steering_session(
            team_id=TEAM,
            person_steering_id="ps_dec",
            root_task_id="root_1",
            actions=[{"task_id": "sub_1", "action": {"type": "release"}}],
            note=None,
            now=T0 + timedelta(seconds=20),
            command_outcome=_outcome("dec_partial", actor="lead_1", kind="steering.decide"),
            validate_and_build_dispatch=lambda rec, _s, _item: SteeringDecisionDispatch(
                task_id=rec.task_id,
                action_type="release",
                holder_agent_id=rec.holder_agent_id,
                reachable=True,
                dispatch_steer_id=f"rel_{rec.task_id}",
                outbox_entry=_make_outbox_entry(f"msg_rel_{rec.task_id}", task_id=rec.task_id),
            ),
        )
    assert cov_err.value.outcome == "tasks_not_covered"
    assert cov_err.value.task_ids == ("sub_2",)

    # Covering both sub_1 (guidance) and sub_2 (release) succeeds.
    dec_reply, dec_entries, _ = repo.decide_steering_session(
        team_id=TEAM,
        person_steering_id="ps_dec",
        root_task_id="root_1",
        actions=[
            {"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Focus EU"}},
            {"task_id": "sub_2", "action": {"type": "release"}},
        ],
        note="Steered S1, released S2",
        now=T0 + timedelta(seconds=25),
        command_outcome=_outcome("dec_full", actor="lead_1", kind="steering.decide"),
        validate_and_build_dispatch=lambda rec, _s, item: SteeringDecisionDispatch(
            task_id=rec.task_id,
            action_type=str(item["action"]["type"]),
            holder_agent_id=rec.holder_agent_id,
            reachable=True,
            dispatch_steer_id=f"disp_{rec.task_id}",
            outbox_entry=_make_outbox_entry(f"msg_disp_{rec.task_id}", task_id=rec.task_id),
        ),
    )
    assert dec_reply["outcome"] == "ok"
    assert dec_reply["state"] == STEERING_STATE_DECIDED
    assert len(dec_entries) == 2

    # Worker confirms steering_seen via task.progress -> marks target + commits ledger.fact(steering_seen).
    seen_res = repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="sub_1",
        sender_agent_id="worker_1",
        custody_token=1,
        progress_state="working",
        now=T0 + timedelta(seconds=26),
        require_custody_token=True,
        steering_seen="disp_sub_1",
        build_steering_seen_fact=lambda sub, root, sid, holder: _make_outbox_entry(
            f"fact_seen_{sid}", kind="ledger.fact", task_id=root.task_id, subject=f"work.control.{root.holder_agent_id}"
        ),
    )
    assert seen_res.applied is True
    assert len(seen_res.extra_outbox_entries) == 1
    targets = {t.task_id: t for t in repo.list_steering_targets(TEAM, "ps_dec")}
    assert targets["sub_1"].steering_seen_at is not None
    assert targets["sub_2"].steering_seen_at is None

    # Second session expires at T0 + 100s -> person_after_timeout + hold_timed_out fact.
    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_1",
        steer_id="ps_timeout",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Timeout test",
        text_excerpt="Timeout test",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_timeout"),
        now=T0 + timedelta(seconds=40),
        plan_builder=lambda _r, direct: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_COLLECTING,
            holds_sent=1,
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=55),
            hold_until=T0 + timedelta(seconds=100),
            lead_outbox=None,
            targets=(
                SteeringTargetInsert(
                    task_id="sub_1",
                    holder_agent_id="worker_1",
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id="hold_to_sub_1",
                    hold_outbox=_make_outbox_entry("msg_hold_to_sub_1", task_id="sub_1"),
                ),
            ),
        ),
    )
    batch = repo.expire_due_steering_holds(
        team_id=TEAM,
        now=T0 + timedelta(seconds=100),
        build_timeout_release_outbox=lambda s, t, h: (
            f"to_{t.task_id}",
            _make_outbox_entry(f"msg_to_{t.task_id}", task_id=t.task_id, subject=f"work.control.{h}"),
        ),
        build_hold_timed_out_fact=lambda s: _make_outbox_entry(
            f"fact_to_{s.person_steering_id}", kind="ledger.fact", task_id=s.root_task_id
        ),
    )
    assert len(batch.expired_sessions) == 1
    assert batch.expired_sessions[0].state == STEERING_STATE_TIMED_OUT
    assert len(batch.outbox_entries) == 2


def test_zero_hold_session_closes_on_root_steering_seen_and_intent_v0_and_departure(tmp_path: Path) -> None:
    """C06 + C07 + departure: 0-hold session moves with_lead->passed_on, intent v0/optimistic lock/2000-cap, departure purge."""

    _settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_1", root_task_id="root_1", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_1")
    _seed_claimed_task(
        repo,
        task_id="root_bob",
        root_task_id="root_bob",
        parent_task_id=None,
        holder_agent_id="lead_1",
        person_ref="person_bob",
        request_id="req_bob",
    )

    # Zero-hold session on root_1 -> with_lead, then root task.progress(steering_seen) transitions to passed_on (C07).
    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_1",
        steer_id="ps_zero",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Add summary",
        text_excerpt="Add summary",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_zero"),
        now=T0,
        plan_builder=lambda _r, _d: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_WITH_LEAD,
            holds_sent=0,
            direct_forwarded_count=0,
            account_wait_until=None,
            hold_until=None,
            lead_outbox=_make_outbox_entry("msg_lead_zero", task_id="root_1"),
            targets=(),
        ),
    )
    repo.record_task_progress_or_account_copy(
        team_id=TEAM,
        task_id="root_1",
        sender_agent_id="lead_1",
        custody_token=1,
        progress_state="working",
        now=T0 + timedelta(seconds=1),
        require_custody_token=True,
        steering_seen="ps_zero",
    )
    sess = repo.get_steering_session(TEAM, "ps_zero")
    assert sess is not None and sess.state == STEERING_STATE_PASSED_ON

    # C06: Missing intent row = implicit version 0; not_found only when root custody row missing.
    assert repo.get_request_intent(TEAM, "root_1") is None
    with pytest.raises(IntentSetRefused) as nf_err:
        repo.set_request_intent(
            team_id=TEAM,
            root_task_id="nonexistent_root",
            seen_version=0,
            text="Intent",
            updated_by_agent_id="lead_1",
            now=T0,
            command_outcome=_outcome("int_nf", actor="lead_1", kind="intent.set"),
            build_intent_fact_outbox=lambda r, t, v, txt: None,
        )
    assert nf_err.value.outcome == "not_found"

    # First intent.set with seen_version=0 succeeds, caps >2000 chars, broadcasts to lead + sub_1 holder.
    long_text = "x" * 2500
    assert len(normalize_intent_text(long_text)) == INTENT_TEXT_MAX_CHARS
    fact_recipients: list[tuple[str, str]] = []
    def _build_intent_fact(recipient: str, tid: str, ver: int, _txt: str) -> NewDurableOutboxEntry:
        fact_recipients.append((recipient, tid))
        return _make_outbox_entry(f"fact_int_{recipient}_{tid}_{ver}", kind="ledger.fact", task_id=tid)

    int_reply, int_entries, _ = repo.set_request_intent(
        team_id=TEAM,
        root_task_id="root_1",
        seen_version=0,
        text=long_text,
        updated_by_agent_id="lead_1",
        now=T0,
        command_outcome=_outcome("int_1", actor="lead_1", kind="intent.set"),
        build_intent_fact_outbox=_build_intent_fact,
    )
    assert int_reply == {"outcome": "ok", "version": 1}
    assert len(int_entries) == 2
    assert fact_recipients == [("lead_1", "root_1"), ("worker_1", "sub_1")]
    stored_intent = repo.get_request_intent(TEAM, "root_1")
    assert stored_intent is not None
    assert stored_intent.version == 1
    assert len(stored_intent.text) == INTENT_TEXT_MAX_CHARS
    assert repo.list_request_intent_versions(TEAM) == {"root_1": 1}

    # Stale seen_version=0 -> changed_since_read with current_version=1.
    with pytest.raises(IntentSetRefused) as conflict_err:
        repo.set_request_intent(
            team_id=TEAM,
            root_task_id="root_1",
            seen_version=0,
            text="Stale update",
            updated_by_agent_id="lead_1",
            now=T0 + timedelta(seconds=2),
            command_outcome=_outcome("int_stale", actor="lead_1", kind="intent.set"),
            build_intent_fact_outbox=lambda r, t, v, txt: None,
        )
    assert conflict_err.value.outcome == "changed_since_read"
    assert conflict_err.value.current_version == 1

    # Bob's intent stays intact when Alice departs.
    repo.set_request_intent(
        team_id=TEAM,
        root_task_id="root_bob",
        seen_version=0,
        text="Bob intent",
        updated_by_agent_id="lead_1",
        now=T0,
        command_outcome=_outcome("int_bob", actor="lead_1", kind="intent.set"),
        build_intent_fact_outbox=lambda r, t, v, txt: None,
    )
    repo.depart_person_tasks(team_id=TEAM, person_ref="person_alice", now=T0 + timedelta(seconds=10))
    assert repo.get_steering_session(TEAM, "ps_zero") is None
    assert repo.get_request_intent(TEAM, "root_1") is None
    assert repo.get_request_intent(TEAM, "root_bob") is not None

    # Closed root rejects intent.set with request_closed.
    repo.record_task_result_copy(
        team_id=TEAM,
        task_id="root_bob",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state=STATE_COMPLETED,
        outcome_custody_token=1,
        now=T0 + timedelta(seconds=20),
    )
    with pytest.raises(IntentSetRefused) as closed_err:
        repo.set_request_intent(
            team_id=TEAM,
            root_task_id="root_bob",
            seen_version=1,
            text="After close",
            updated_by_agent_id="lead_1",
            now=T0 + timedelta(seconds=21),
            command_outcome=_outcome("int_closed", actor="lead_1", kind="intent.set"),
            build_intent_fact_outbox=lambda r, t, v, txt: None,
        )
    assert closed_err.value.outcome == "request_closed"


def test_postgres_lock_clause_and_retention_purge(tmp_path: Path) -> None:
    """C14 + C15: _lock_clause uses dialect == POSTGRES and retention purges old terminal state only."""

    assert _lock_clause(POSTGRES) == " FOR UPDATE"
    assert _lock_clause(SQLITE) == ""

    _settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_done", root_task_id="root_done", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_done", root_task_id="root_done", parent_task_id="root_done", holder_agent_id="worker_1")
    _seed_claimed_task(repo, task_id="root_open", root_task_id="root_open", parent_task_id=None, holder_agent_id="lead_1", request_id="req_open")
    _seed_claimed_task(repo, task_id="sub_open", root_task_id="root_open", parent_task_id="root_open", holder_agent_id="worker_2", request_id="req_open")

    # Terminal session + terminal root intent at T0.
    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_done",
        steer_id="ps_old_terminal",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Old secret steering text",
        text_excerpt="Old secret steering text",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_old_terminal"),
        now=T0,
        plan_builder=lambda _r, _d: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_DECIDED,
            holds_sent=1,
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=15),
            hold_until=T0 + timedelta(seconds=60),
            lead_outbox=None,
            targets=(
                SteeringTargetInsert(
                    task_id="sub_done",
                    holder_agent_id="worker_1",
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id="h_old",
                    hold_outbox=_make_outbox_entry("msg_h_old", task_id="sub_done"),
                ),
            ),
        ),
    )
    repo.set_request_intent(
        team_id=TEAM,
        root_task_id="root_done",
        seen_version=0,
        text="Old terminal intent",
        updated_by_agent_id="lead_1",
        now=T0,
        command_outcome=_outcome("int_old", actor="lead_1", kind="intent.set"),
        build_intent_fact_outbox=lambda r, t, v, txt: None,
    )
    repo.record_task_result_copy(
        team_id=TEAM,
        task_id="root_done",
        sender_agent_id="lead_1",
        sender_is_team_services=False,
        outcome_state=STATE_COMPLETED,
        outcome_custody_token=1,
        now=T0 + timedelta(seconds=5),
    )

    # Open session + open root intent at T0 (must NOT be purged even after retention window).
    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_open",
        steer_id="ps_old_open",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Still open",
        text_excerpt="Still open",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_old_open"),
        now=T0,
        plan_builder=lambda _r, _d: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_WITH_LEAD,
            holds_sent=1,
            direct_forwarded_count=0,
            account_wait_until=T0 + timedelta(seconds=15),
            hold_until=T0 + timedelta(days=30),
            lead_outbox=None,
            targets=(
                SteeringTargetInsert(
                    task_id="sub_open",
                    holder_agent_id="worker_2",
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id="h_open",
                    hold_outbox=_make_outbox_entry("msg_h_open", task_id="sub_open"),
                ),
            ),
        ),
    )
    repo.set_request_intent(
        team_id=TEAM,
        root_task_id="root_open",
        seen_version=0,
        text="Still open intent",
        updated_by_agent_id="lead_1",
        now=T0,
        command_outcome=_outcome("int_open", actor="lead_1", kind="intent.set"),
        build_intent_fact_outbox=lambda r, t, v, txt: None,
    )

    purged_sessions, purged_intents = repo.purge_expired_steering_state(
        team_id=TEAM,
        now=T0 + PERSON_STEER_RETENTION + timedelta(seconds=1),
    )
    assert purged_sessions == 1
    assert purged_intents == 1
    assert repo.get_steering_session(TEAM, "ps_old_terminal") is None
    assert repo.list_steering_targets(TEAM, "ps_old_terminal") == []
    assert repo.get_request_intent(TEAM, "root_done") is None
    # Open session and open root intent remain intact.
    assert repo.get_steering_session(TEAM, "ps_old_open") is not None
    assert len(repo.list_steering_targets(TEAM, "ps_old_open")) == 1
    assert repo.get_request_intent(TEAM, "root_open") is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_decide_vs_account_and_expiry_no_deadlock_single_dispatch(
    backend: str,
    tmp_path: Path,
) -> None:
    """C14: Concurrent decide vs late account and expiry vs decide never deadlock and never double-dispatch."""

    with _steering_storage(backend, tmp_path) as settings:
        repo_a = TeamCustodyRepository(settings)
        repo_b = TeamCustodyRepository(settings)
        _seed_claimed_task(repo_a, task_id="root_1", root_task_id="root_1", parent_task_id=None, holder_agent_id="lead_1")
        _seed_claimed_task(repo_a, task_id="sub_1", root_task_id="root_1", parent_task_id="root_1", holder_agent_id="worker_1")

        # Race 1: decide_steering_session vs late safe_point task.account
        repo_a.accept_person_steering_session(
            team_id=TEAM,
            task_id="root_1",
            steer_id="ps_race_1",
            expected_holder_agent_id="lead_1",
            person_ref="person_alice",
            text="Race 1",
            text_excerpt="Race 1",
            attachments=(),
            replied_message=None,
            command_outcome=_outcome("ps_race_1"),
            now=T0,
            plan_builder=lambda _r, _d: SteeringSessionPlan(
                create_session=True,
                state=STEERING_STATE_COLLECTING,
                holds_sent=1,
                direct_forwarded_count=0,
                account_wait_until=T0 + timedelta(seconds=15),
                hold_until=T0 + timedelta(seconds=300),
                lead_outbox=None,
                targets=(
                    SteeringTargetInsert(
                        task_id="sub_1",
                        holder_agent_id="worker_1",
                        delivery_mode=TARGET_MODE_HELD,
                        reachable=True,
                        hold_steer_id="hold_r1",
                        hold_outbox=_make_outbox_entry("msg_hold_r1", task_id="sub_1"),
                    ),
                ),
            ),
        )

        barrier1 = threading.Barrier(2)
        errors1: list[BaseException] = []
        race1_outcomes: dict[str, Any] = {}

        def _run_decide() -> None:
            try:
                barrier1.wait(timeout=5.0)
                reply, entries, _ = repo_a.decide_steering_session(
                    team_id=TEAM,
                    person_steering_id="ps_race_1",
                    root_task_id="root_1",
                    actions=[{"task_id": "sub_1", "action": {"type": "release"}}],
                    note=None,
                    now=T0 + timedelta(seconds=5),
                    command_outcome=_outcome("dec_r1", actor="lead_1", kind="steering.decide"),
                    validate_and_build_dispatch=lambda rec, _s, _item: SteeringDecisionDispatch(
                        task_id=rec.task_id,
                        action_type="release",
                        holder_agent_id=rec.holder_agent_id,
                        reachable=True,
                        dispatch_steer_id="rel_r1",
                        outbox_entry=_make_outbox_entry("msg_rel_r1", task_id=rec.task_id),
                    ),
                )
                race1_outcomes["decide"] = (reply["outcome"], len(entries))
            except BaseException as exc:
                errors1.append(exc)

        def _run_account() -> None:
            try:
                barrier1.wait(timeout=5.0)
                res = repo_b.record_task_progress_or_account_copy(
                    team_id=TEAM,
                    task_id="sub_1",
                    sender_agent_id="worker_1",
                    custody_token=None,
                    progress_state="paused",
                    now=T0 + timedelta(seconds=5),
                    replay_admission=_make_replay_admission(
                        "task.account:sub_1:hold_r1:safe_point",
                        now=T0 + timedelta(seconds=5),
                    ),
                    account_steer_id="hold_r1",
                    account_stage_type="safe_point",
                    account_body={"task_id": "sub_1", "steer_id": "hold_r1", "sequence": 1, "stage": {"type": "safe_point", "note": "late"}},
                    build_lead_steer_outbox=lambda s: _make_outbox_entry("msg_lead_r1", task_id=s.root_task_id),
                )
                race1_outcomes["account"] = (
                    res.steering_account_result.lead_triggered
                    if res.steering_account_result is not None
                    else False
                )
            except BaseException as exc:
                errors1.append(exc)

        t1 = threading.Thread(target=_run_decide)
        t2 = threading.Thread(target=_run_account)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not errors1, f"Unexpected race1 errors: {errors1!r}"
        s1 = repo_a.get_steering_session(TEAM, "ps_race_1")
        assert s1 is not None and s1.state == STEERING_STATE_DECIDED

        # Race 2: expire_due_steering_holds vs decide_steering_session at hold boundary
        repo_a.accept_person_steering_session(
            team_id=TEAM,
            task_id="root_1",
            steer_id="ps_race_2",
            expected_holder_agent_id="lead_1",
            person_ref="person_alice",
            text="Race 2",
            text_excerpt="Race 2",
            attachments=(),
            replied_message=None,
            command_outcome=_outcome("ps_race_2"),
            now=T0,
            plan_builder=lambda _r, _d: SteeringSessionPlan(
                create_session=True,
                state=STEERING_STATE_WITH_LEAD,
                holds_sent=1,
                direct_forwarded_count=0,
                account_wait_until=T0 + timedelta(seconds=5),
                hold_until=T0 + timedelta(seconds=10),
                lead_outbox=_make_outbox_entry("msg_lead_r2", task_id="root_1"),
                targets=(
                    SteeringTargetInsert(
                        task_id="sub_1",
                        holder_agent_id="worker_1",
                        delivery_mode=TARGET_MODE_HELD,
                        reachable=True,
                        hold_steer_id="hold_r2",
                        hold_outbox=_make_outbox_entry("msg_hold_r2", task_id="sub_1"),
                    ),
                ),
            ),
        )

        barrier2 = threading.Barrier(2)
        errors2: list[BaseException] = []
        dispatches: list[str] = []

        def _run_decide2() -> None:
            try:
                barrier2.wait(timeout=5.0)
                repo_a.decide_steering_session(
                    team_id=TEAM,
                    person_steering_id="ps_race_2",
                    root_task_id="root_1",
                    actions=[{"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Go"}}],
                    note=None,
                    now=T0 + timedelta(seconds=9),
                    command_outcome=_outcome("dec_r2", actor="lead_1", kind="steering.decide"),
                    validate_and_build_dispatch=lambda rec, _s, _item: SteeringDecisionDispatch(
                        task_id=rec.task_id,
                        action_type="guidance",
                        holder_agent_id=rec.holder_agent_id,
                        reachable=True,
                        dispatch_steer_id="guid_r2",
                        outbox_entry=_make_outbox_entry("msg_guid_r2", task_id=rec.task_id),
                    ),
                )
                dispatches.append("decided")
            except SteeringDecisionRefused as exc:
                assert exc.outcome == "hold_expired"
            except BaseException as exc:
                errors2.append(exc)

        def _run_expire2() -> None:
            try:
                barrier2.wait(timeout=5.0)
                batch = repo_b.expire_due_steering_holds(
                    team_id=TEAM,
                    now=T0 + timedelta(seconds=10),
                    build_timeout_release_outbox=lambda s, t, h: (
                        "to_r2",
                        _make_outbox_entry("msg_to_r2", task_id=t.task_id),
                    ),
                    build_hold_timed_out_fact=lambda s: _make_outbox_entry("fact_to_r2", kind="ledger.fact", task_id=s.root_task_id),
                )
                if batch.expired_sessions:
                    dispatches.append("timed_out")
            except BaseException as exc:
                errors2.append(exc)

        t3 = threading.Thread(target=_run_decide2)
        t4 = threading.Thread(target=_run_expire2)
        t3.start()
        t4.start()
        t3.join(timeout=10.0)
        t4.join(timeout=10.0)
        assert not errors2, f"Unexpected race2 errors: {errors2!r}"
        # Exactly one winner: either decided OR timed_out, never both!
        assert len(dispatches) == 1
        s2 = repo_a.get_steering_session(TEAM, "ps_race_2")
        assert s2 is not None and s2.state == dispatches[0]
        repo_a.close()
        repo_b.close()


def test_f3_fixed_width_iso_utc_whole_second_vs_microsecond_expiry(tmp_path: Path) -> None:
    """F3: _iso_utc emits fixed-width microseconds so whole-second hold_until compares strictly < +500ms in SQL."""

    from storage.team_steering_sql import _iso_utc

    whole = datetime(2026, 10, 22, 4, 30, 0, 0, tzinfo=timezone.utc)
    half_later = datetime(2026, 10, 22, 4, 30, 0, 500_000, tzinfo=timezone.utc)
    assert _iso_utc(whole) == "2026-10-22T04:30:00.000000Z"
    assert _iso_utc(half_later) == "2026-10-22T04:30:00.500000Z"
    assert _iso_utc(whole) < _iso_utc(half_later)

    _settings, repo, _outbox = _setup_repo(tmp_path)
    _seed_claimed_task(repo, task_id="root_f3", root_task_id="root_f3", parent_task_id=None, holder_agent_id="lead_1")
    _seed_claimed_task(repo, task_id="sub_f3", root_task_id="root_f3", parent_task_id="root_f3", holder_agent_id="worker_1")

    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_f3",
        steer_id="ps_f3",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Microsecond expiry check",
        text_excerpt="Microsecond expiry check",
        attachments=(),
        replied_message=None,
        command_outcome=_outcome("ps_f3"),
        now=whole - timedelta(seconds=10),
        plan_builder=lambda _r, _d: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_COLLECTING,
            holds_sent=1,
            direct_forwarded_count=0,
            account_wait_until=whole,
            hold_until=whole,
            lead_outbox=None,
            targets=(
                SteeringTargetInsert(
                    task_id="sub_f3",
                    holder_agent_id="worker_1",
                    delivery_mode=TARGET_MODE_HELD,
                    reachable=True,
                    hold_steer_id="hold_f3",
                    hold_outbox=_make_outbox_entry("msg_hold_f3", task_id="sub_f3"),
                ),
            ),
        ),
    )

    # At half_later (whole + 500ms), whole-second hold_until MUST be expired (previously 'Z' > '.' broke SQL <=)!
    batch = repo.expire_due_steering_holds(
        team_id=TEAM,
        now=half_later,
        build_timeout_release_outbox=lambda _s, t, _h: (
            "to_f3",
            _make_outbox_entry("msg_to_f3", task_id=t.task_id),
        ),
        build_hold_timed_out_fact=lambda s: _make_outbox_entry("fact_to_f3", kind="ledger.fact", task_id=s.root_task_id),
    )
    assert len(batch.expired_sessions) == 1
    assert batch.expired_sessions[0].person_steering_id == "ps_f3"


def test_f5_delete_person_steering_state_pg_canonical_lock_order() -> None:
    """F5: delete_person_steering_state_in_tx locks sessions ASC FOR UPDATE before deleting targets/sessions/intents."""

    from storage.team_steering_sql import delete_person_steering_state_in_tx

    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._rows)

    class _FakePgConn:
        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            _ = params
            executed_sql.append(" ".join(sql.split()))
            if "SELECT person_steering_id FROM team_services_steering_sessions" in sql:
                return _FakeCursor([("ps_1",), ("ps_2",)])
            return _FakeCursor([])

    delete_person_steering_state_in_tx(
        _FakePgConn(),
        POSTGRES,
        team_id=TEAM,
        person_ref="person_departed",
    )
    assert len(executed_sql) == 5
    # 1. Lock sessions in canonical ASC order FIRST.
    assert executed_sql[0].startswith("SELECT person_steering_id FROM team_services_steering_sessions")
    assert "ORDER BY person_steering_id ASC FOR UPDATE" in executed_sql[0]
    # 2. Delete targets per locked session next.
    assert executed_sql[1].startswith("DELETE FROM team_services_steering_targets")
    assert executed_sql[2].startswith("DELETE FROM team_services_steering_targets")
    # 3. Delete sessions, then intents.
    assert executed_sql[3].startswith("DELETE FROM team_services_steering_sessions")
    assert executed_sql[4].startswith("DELETE FROM team_services_request_intents")


@pytest.mark.own_database
def test_steering_sessions_upgrade_from_v010_sqlite_adds_knowledge_view_column(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Opening TeamCustodyRepository on a v0.10 table adds knowledge_view_json, logs it, and preserves old rows."""

    import logging
    import sqlite3

    from storage.team_steering_sql import TEAM_STEERING_SESSIONS_TABLE
    from tests.upgrade_schemas import read_schema_statements

    db_path = tmp_path / "team_v010.db"
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "upgrade" / "0.10-sqlite.sql"
    statements = read_schema_statements(fixture_path)
    steering_stmts = [s for s in statements if TEAM_STEERING_SESSIONS_TABLE in s]
    assert steering_stmts, "0.10-sqlite.sql must contain team_services_steering_sessions"

    raw_conn = sqlite3.connect(str(db_path))
    try:
        with raw_conn:
            for stmt in steering_stmts:
                raw_conn.execute(stmt)
            cols_before = {
                str(row[1]) for row in raw_conn.execute(f"PRAGMA table_info({TEAM_STEERING_SESSIONS_TABLE})")
            }
            assert "knowledge_view_json" not in cols_before
            assert "referenced_conversations_json" not in cols_before
            raw_conn.execute(
                f"""INSERT INTO {TEAM_STEERING_SESSIONS_TABLE} (
                        team_id, person_steering_id, root_task_id, request_id, lead_agent_id,
                        person_ref, text, attachments_json, replied_message_json, state,
                        holds_sent, direct_forwarded_count, account_wait_until, hold_until,
                        extension_used, lead_notified_at, lead_message_id, decided_at,
                        decided_note, timed_out_at, created_at, updated_at
                    ) VALUES (
                        ?, 'ps_old', 'root_old', 'req_old', 'lead_1',
                        'person_alice', 'Old steering text', NULL, NULL, 'with_lead',
                        0, 0, NULL, NULL,
                        0, '2026-12-06T12:00:00.000000Z', 'msg_old', NULL,
                        NULL, NULL, '2026-12-06T12:00:00.000000Z', '2026-12-06T12:00:00.000000Z'
                    )""",
                (TEAM,),
            )
    finally:
        raw_conn.close()

    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    with caplog.at_level(logging.INFO):
        repo = TeamCustodyRepository(settings)

    assert any(
        "event=storage_column_added" in rec.getMessage()
        and TEAM_STEERING_SESSIONS_TABLE in rec.getMessage()
        and "knowledge_view_json" in rec.getMessage()
        for rec in caplog.records
    )
    assert any(
        "event=storage_column_added" in rec.getMessage()
        and TEAM_STEERING_SESSIONS_TABLE in rec.getMessage()
        and "referenced_conversations_json" in rec.getMessage()
        for rec in caplog.records
    )

    with repo._connect() as conn:
        cols_after = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({TEAM_STEERING_SESSIONS_TABLE})")}
    assert "knowledge_view_json" in cols_after
    assert "referenced_conversations_json" in cols_after

    old_session = repo.get_steering_session(TEAM, "ps_old")
    assert old_session is not None
    assert old_session.text == "Old steering text"
    assert old_session.knowledge_view is None
    assert old_session.knowledge_view_json is None
    assert old_session.referenced_conversations == ()
    assert old_session.referenced_conversations_json is None

    # A new session written after upgrade persists and reads back knowledge_view and referenced_conversations cleanly.
    _seed_claimed_task(repo, task_id="root_new", root_task_id="root_new", parent_task_id=None, holder_agent_id="lead_1")
    view_payload = {
        "page": "team/runbook",
        "revision": 4,
        "title": "Runbook",
        "section_heading": "Rollback",
        "section_slug": "rollback",
    }
    refs_payload = [{"conversation_id": "conv_prior_1"}, {"conversation_id": "conv_prior_2"}]
    repo.accept_person_steering_session(
        team_id=TEAM,
        task_id="root_new",
        steer_id="ps_new",
        expected_holder_agent_id="lead_1",
        person_ref="person_alice",
        text="Check rollback",
        text_excerpt="Check rollback",
        attachments=(),
        replied_message=None,
        knowledge_view=view_payload,
        referenced_conversations=refs_payload,
        command_outcome=_outcome("ps_new"),
        now=T0,
        plan_builder=lambda _root, _subs: SteeringSessionPlan(
            create_session=True,
            state=STEERING_STATE_WITH_LEAD,
            holds_sent=0,
            direct_forwarded_count=0,
            account_wait_until=None,
            hold_until=None,
            lead_outbox=_make_outbox_entry("msg_new_kv", task_id="root_new"),
            targets=(),
        ),
    )
    new_session = repo.get_steering_session(TEAM, "ps_new")
    assert new_session is not None
    assert new_session.knowledge_view == view_payload
    assert new_session.referenced_conversations == tuple(refs_payload)


def test_ensure_team_steering_schema_postgres_adds_knowledge_view_before_indexes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """PostgreSQL ensure_team_steering_schema adds knowledge_view_json before creating indexes and logs it."""

    import logging

    from storage.team_steering_sql import TEAM_STEERING_SESSIONS_TABLE, ensure_team_steering_schema

    existing_cols = [
        ("team_id",),
        ("person_steering_id",),
        ("root_task_id",),
        ("updated_at",),
    ]
    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self._rows = rows

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._rows)

    class _FakePgConn:
        dialect = POSTGRES

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            _ = params
            normalized = " ".join(sql.split())
            executed_sql.append(normalized)
            if "SELECT attname FROM pg_attribute" in normalized:
                return _FakeCursor(existing_cols)
            if "ALTER TABLE team_services_steering_sessions ADD COLUMN IF NOT EXISTS knowledge_view_json" in normalized:
                existing_cols.append(("knowledge_view_json",))
            if (
                "ALTER TABLE team_services_steering_sessions ADD COLUMN IF NOT EXISTS referenced_conversations_json"
                in normalized
            ):
                existing_cols.append(("referenced_conversations_json",))
            return _FakeCursor([])

    conn = _FakePgConn()
    with caplog.at_level(logging.INFO):
        ensure_team_steering_schema(conn, POSTGRES)

    alter_idx = next(
        i
        for i, sql in enumerate(executed_sql)
        if sql == f"ALTER TABLE {TEAM_STEERING_SESSIONS_TABLE} ADD COLUMN IF NOT EXISTS knowledge_view_json TEXT"
    )
    alter_refs_idx = next(
        i
        for i, sql in enumerate(executed_sql)
        if sql
        == f"ALTER TABLE {TEAM_STEERING_SESSIONS_TABLE} ADD COLUMN IF NOT EXISTS referenced_conversations_json TEXT"
    )
    first_index_idx = next(
        i
        for i, sql in enumerate(executed_sql)
        if sql.startswith(f"CREATE INDEX IF NOT EXISTS idx_{TEAM_STEERING_SESSIONS_TABLE}_")
    )
    assert alter_idx < first_index_idx
    assert alter_refs_idx < first_index_idx
    assert any(
        "event=storage_column_added" in rec.getMessage()
        and TEAM_STEERING_SESSIONS_TABLE in rec.getMessage()
        and "knowledge_view_json" in rec.getMessage()
        for rec in caplog.records
    )
    assert any(
        "event=storage_column_added" in rec.getMessage()
        and TEAM_STEERING_SESSIONS_TABLE in rec.getMessage()
        and "referenced_conversations_json" in rec.getMessage()
        for rec in caplog.records
    )

    # Opening a second time when the column already exists runs no ALTER TABLE.
    executed_sql.clear()
    ensure_team_steering_schema(conn, POSTGRES)
    assert not any(sql.startswith("ALTER TABLE") for sql in executed_sql)
