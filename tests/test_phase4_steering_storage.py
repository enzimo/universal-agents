"""Unit tests for Phase 4 Step 5 steering-hold and request-intent SQL storage (CP2)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from storage.config import SqliteStorageSettings, StorageSettings
from storage.operation_outcomes import CommandOutcome
from storage.protocol1_durable_repository import NewDurableOutboxEntry, Protocol1DurableOutboxRepository
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    STATE_COMPLETED,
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
    normalize_intent_text,
)

TEAM = "team_steer"
T0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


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
    # C03: Clamped to t_ext + 300s (not t_ext + 900s).
    assert ext_reply["hold_until"] == "2026-12-06T12:05:05Z"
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

    # Late safe_point account carrying the PRE-extension hold_1_orig still matches and wakes lead immediately!
    res = repo.record_task_account_for_steering(
        team_id=TEAM,
        task_id="sub_1",
        steer_id="hold_1_orig",
        stage_type="safe_point",
        account_body={"task_id": "sub_1", "steer_id": "hold_1_orig", "stage": {"type": "safe_point", "note": "60% done"}},
        now=t_ext + timedelta(seconds=2),
        build_lead_steer_outbox=lambda s: _make_outbox_entry(
            f"lead_wake_{s.person_steering_id}", task_id=s.root_task_id, subject=f"work.control.{s.lead_agent_id}"
        ),
    )
    assert res.matched is True
    assert res.lead_triggered is True
    assert res.lead_outbox_entry is not None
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
