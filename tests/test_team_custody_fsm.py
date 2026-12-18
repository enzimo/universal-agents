"""Characterization and exhaustive transition-table tests for team custody transitions (Phase 3C A1, C03).

These tests pin the exact stored-row, replay-ledger, durable-outbox, former-holder,
and pending-access-withdrawal semantics of ``TeamCustodyRepository.process_claim``,
``record_task_handback_copy``, and ``decide_custody_reassign`` across all 10 custody
states, claimant rules, fencing tokens, stop flags, expiry windows, and idempotency paths.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pytest

from storage.config import SqliteStorageSettings, StorageSettings
from storage.operation_outcomes import CommandOutcome, OutcomeAlreadyStored
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import (
    EDGE_TERMINAL_VIEW_TTL_SECONDS,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_COMPLETED,
    STATE_EXPIRED_UNSENT,
    STATE_FAILED,
    STATE_HANDED_BACK,
    STATE_PARTIAL,
    STATE_QUEUED,
    STATE_REJECTED,
    STATE_WITHDRAWN,
    TEAM_CUSTODY_TABLE,
    CustodyDecideRefused,
    CustodySequenceChanged,
    NewTaskCustodyRequest,
    ScheduleOccurrenceHandbackSeed,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)

TEAM_ID = "team_fsm"
NOW = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
DEFAULT_WINDOW = {
    "issued_at": "2026-12-18T12:00:00Z",
    "expires_at": "2026-12-18T13:00:00Z",
}


def _make_repo(tmp_path: Path, name: str = "custody.sqlite") -> tuple[TeamCustodyRepository, Path]:
    db_path = tmp_path / name
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path))
    return TeamCustodyRepository(settings), db_path


def _replay_rows(db_path: Path) -> list[tuple[str, str, str]]:
    with sqlite3.connect(str(db_path)) as conn:
        return [
            (str(r[0]), str(r[1]), str(r[2]))
            for r in conn.execute(
                "SELECT receiver_scope, message_id, frame_digest "
                "FROM protocol1_replay_ledger ORDER BY receiver_scope, message_id"
            ).fetchall()
        ]


def _outbox_rows(db_path: Path) -> list[tuple[str, str, str]]:
    with sqlite3.connect(str(db_path)) as conn:
        return [
            (str(r[0]), str(r[1]), str(r[2]))
            for r in conn.execute(
                "SELECT message_id, kind, primary_subject "
                "FROM protocol1_durable_outbox ORDER BY message_id"
            ).fetchall()
        ]


def _pending_withdrawals(db_path: Path, task_id: str) -> list[str]:
    with sqlite3.connect(str(db_path)) as conn:
        return [
            str(r[0])
            for r in conn.execute(
                "SELECT access_request_id FROM team_services_pending_access_withdrawals "
                "WHERE team_id = ? AND task_id = ? ORDER BY access_request_id",
                (TEAM_ID, task_id),
            ).fetchall()
        ]


def _outbox_spec(
    message_id: str,
    kind: str,
    *,
    subject: str = "ua.test.outbox",
    task_id: str = "task_1",
) -> NewDurableOutboxEntry:
    return NewDurableOutboxEntry(
        message_id=message_id,
        owner_scope=f"team_services:{TEAM_ID}",
        team_id=TEAM_ID,
        kind=kind,
        primary_subject=subject,
        primary_headers={"X-Kind": kind},
        primary_frame_text=json.dumps({"message_id": message_id, "kind": kind}),
        primary_idempotency_key=f"idem:{message_id}",
        created_at_utc=NOW,
        expires_at_utc=NOW + timedelta(hours=1),
        effective_expires_at_utc=NOW + timedelta(hours=1),
        task_id=task_id,
        root_task_id=task_id,
    )


def _replay(key: str, digest: str = "digest_a", kind: str = "task.claimed") -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope=f"team_services:{TEAM_ID}",
        installation="inst_1",
        runtime="rt_1",
        membership_epoch=1,
        message_id=key,
        kind=kind,
        frame_digest=digest,
        idempotency_key=f"idem:{key}",
        admitted_at_utc=NOW,
        keep_until_utc=NOW + timedelta(hours=1),
    )


def _seed_task_row(
    repo: TeamCustodyRepository,
    db_path: Path,
    *,
    task_id: str = "task_1",
    state: str = STATE_QUEUED,
    progress_state: str = "not_started",
    target_kind: str = "pool",
    target_id: str = "coder",
    requester_target: str = "agent",
    parent_task_id: Optional[str] = "root_1",
    holder_agent_id: Optional[str] = None,
    holder_runtime_id: Optional[str] = None,
    holder_agent_type: Optional[str] = None,
    holder_session_id: Optional[str] = None,
    prior_holder_agent_id: Optional[str] = None,
    last_handback_id: Optional[str] = None,
    custody_token: int = 0,
    custody_sequence: int = 1,
    access_list_sequence: int = 0,
    team_view_sequence: int = 1,
    stop_requested_at: Optional[datetime] = None,
    copy_expires_at: Optional[datetime] = None,
    custody_window: Optional[dict[str, Any]] = None,
    authority_token: Optional[dict[str, Any]] = None,
    from_checkpoint: Optional[dict[str, Any]] = None,
    pending_withdrawal_ids: tuple[str, ...] = (),
) -> TeamTaskCustodyRecord:
    req = NewTaskCustodyRequest(
        team_id=TEAM_ID,
        task_id=task_id,
        root_task_id=task_id if parent_task_id is None else parent_task_id,
        parent_task_id=parent_task_id,
        request_id="req_1",
        task_number=1,
        origin="delegated" if parent_task_id else "person_request",
        requester_id="lead_1",
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=f"msg_{task_id}",
        authority_token=authority_token if authority_token is not None else {"token_id": "tok_1"},
        person_ref=None,
        schedule_id=None,
        objective_id=None,
        copy_expires_at=copy_expires_at,
        now=NOW - timedelta(minutes=5),
    )
    repo.record_task_request_copy(req)
    window_json = json.dumps(custody_window, sort_keys=True, separators=(",", ":")) if custody_window else None
    cp_json = json.dumps(from_checkpoint, sort_keys=True, separators=(",", ":")) if from_checkpoint else None
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            f"""UPDATE {TEAM_CUSTODY_TABLE}
                SET state = ?,
                    progress_state = ?,
                    holder_agent_id = ?,
                    holder_runtime_id = ?,
                    holder_agent_type = ?,
                    holder_session_id = ?,
                    prior_holder_agent_id = ?,
                    last_handback_id = ?,
                    custody_token = ?,
                    custody_sequence = ?,
                    access_list_sequence = ?,
                    team_view_sequence = ?,
                    team_view_dirty = 0,
                    stop_requested_at = ?,
                    copy_expires_at = ?,
                    custody_window_json = ?,
                    from_checkpoint_json = ?
                WHERE team_id = ? AND task_id = ?""",
            (
                state,
                progress_state,
                holder_agent_id,
                holder_runtime_id,
                holder_agent_type,
                holder_session_id,
                prior_holder_agent_id,
                last_handback_id,
                custody_token,
                custody_sequence,
                access_list_sequence,
                team_view_sequence,
                stop_requested_at.isoformat() if stop_requested_at else None,
                copy_expires_at.isoformat() if copy_expires_at else None,
                window_json,
                cp_json,
                TEAM_ID,
                task_id,
            ),
        )
        for req_id in pending_withdrawal_ids:
            conn.execute(
                """INSERT INTO team_services_pending_access_withdrawals
                   (team_id, access_request_id, task_id, lead_agent_id, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (TEAM_ID, req_id, task_id, "lead_1", NOW.isoformat()),
            )
        conn.commit()
    row = repo.get(TEAM_ID, task_id)
    assert row is not None
    return row


def _command_outcome(retry_key: str = "retry_1") -> CommandOutcome:
    return CommandOutcome(
        team_id=TEAM_ID,
        retry_key=retry_key,
        person_id="person_1",
        kind="custody.decide",
        body_digest="body_digest_1",
        now=NOW,
        reply_for=lambda payload: dict(payload),
    )


# ---------------------------------------------------------------------------
# 1. process_claim characterization matrix
# ---------------------------------------------------------------------------


def test_claim_missing_and_invalid_claimant_do_not_record_replay(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # Missing row
    missing = repo.process_claim(
        team_id=TEAM_ID,
        task_id="missing_task",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_missing"),
        build_confirmed_outbox=lambda r: _outbox_spec("o_should_not_exist", "custody.confirmed"),
    )
    assert missing.decision == "missing"
    assert missing.record is None
    assert missing.outbox_entry is None
    assert missing.replay_status is ReplayStatus.NEW
    assert missing.reason == "task_request_copy_not_recorded"
    assert _replay_rows(db_path) == []
    assert _outbox_rows(db_path) == []

    # Wrong pool claimant
    _seed_task_row(repo, db_path, task_id="task_pool", target_kind="pool", target_id="coder")
    invalid = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_pool",
        claimant_agent_id="worker_other",
        claimant_runtime_id="rt_2",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_invalid"),
        build_confirmed_outbox=lambda r: _outbox_spec("o_should_not_exist_2", "custody.confirmed"),
    )
    assert invalid.decision == "invalid_claimant"
    assert invalid.outbox_entry is None
    assert invalid.replay_status is ReplayStatus.NEW
    assert _replay_rows(db_path) == []
    assert _outbox_rows(db_path) == []


def test_claim_gone_lead_takeover_and_replay_duplicate_conflict(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_root",
        target_kind="agent",
        target_id="lead_old",
        requester_target="edge",
        parent_task_id=None,
    )

    confirmed = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_lead_1", "dig_1"),
        build_confirmed_outbox=lambda r: _outbox_spec(f"conf_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id),
    )
    assert confirmed.decision == "confirmed"
    assert confirmed.record is not None
    assert confirmed.record.state == STATE_CLAIMED
    assert confirmed.record.holder_agent_id == "lead_new"
    assert confirmed.record.custody_token == 1
    assert confirmed.record.custody_sequence == 2
    assert confirmed.record.access_list_sequence == 1
    assert confirmed.record.team_view_sequence == 2
    assert confirmed.record.team_view_dirty is True
    assert confirmed.outbox_entry is not None
    assert confirmed.outbox_entry.message_id == "conf_2"
    assert len(_replay_rows(db_path)) == 1

    # Duplicate replay
    dup = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_lead_1", "dig_1"),
        build_confirmed_outbox=lambda r: _outbox_spec("conf_dup", "custody.confirmed"),
    )
    assert dup.decision == "duplicate"
    assert dup.replay_status is ReplayStatus.DUPLICATE
    assert dup.outbox_entry is None
    assert dup.record is not None and dup.record.custody_sequence == 2

    # Conflict replay (different digest)
    conflict = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_lead_1", "dig_DIFFERENT"),
        build_confirmed_outbox=lambda r: _outbox_spec("conf_conflict", "custody.confirmed"),
    )
    assert conflict.decision == "conflict"
    assert conflict.replay_status is ReplayStatus.CONFLICT
    assert conflict.outbox_entry is None


def test_claim_copy_expired_queued_and_already_expired_unsent(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # Case A: STATE_QUEUED past copy_expires_at + skew -> STATE_EXPIRED_UNSENT
    _seed_task_row(
        repo,
        db_path,
        task_id="task_exp_q",
        state=STATE_QUEUED,
        copy_expires_at=NOW - timedelta(seconds=31),
        pending_withdrawal_ids=("aw_1", "aw_2"),
    )
    res_q = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_exp_q",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        clock_skew_seconds=30,
        replay_admission=_replay("k_exp_q"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{r.task_id}_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res_q.decision == "withdrawn"
    assert res_q.reason == "copy_expired_unsent"
    assert res_q.record is not None
    assert res_q.record.state == STATE_EXPIRED_UNSENT
    assert res_q.record.progress_state == "abandoned"
    assert res_q.record.authority_token_json is None
    assert res_q.record.custody_sequence == 2
    assert res_q.record.access_list_sequence == 0
    assert res_q.record.team_view_sequence == 2
    assert res_q.record.team_view_dirty is True
    assert res_q.record.ended_at == NOW
    assert res_q.record.team_view_delete_after == NOW
    assert _pending_withdrawals(db_path, "task_exp_q") == []
    assert res_q.outbox_entry is not None
    assert res_q.outbox_entry.message_id == "moved_task_exp_q_withdrawn_2"

    # Case B: Already STATE_EXPIRED_UNSENT -> bumps custody_sequence AND access_list_sequence
    res_again = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_exp_q",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_exp_again"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{r.task_id}_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res_again.decision == "withdrawn"
    assert res_again.reason == "copy_expired_unsent"
    assert res_again.record is not None
    assert res_again.record.custody_sequence == 3
    assert res_again.record.access_list_sequence == 1
    assert res_again.record.team_view_sequence == 2
    assert res_again.outbox_entry is not None
    assert res_again.outbox_entry.message_id == "moved_task_exp_q_withdrawn_3"

    # Case C: Exact boundary (copy_expires_at + skew == now) is NOT expired -> confirms cleanly
    _seed_task_row(
        repo,
        db_path,
        task_id="task_exp_edge",
        state=STATE_QUEUED,
        copy_expires_at=NOW - timedelta(seconds=30),
    )
    res_edge = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_exp_edge",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        clock_skew_seconds=30,
        replay_admission=_replay("k_exp_edge"),
    )
    assert res_edge.decision == "confirmed"
    assert res_edge.record is not None and res_edge.record.state == STATE_CLAIMED


@pytest.mark.parametrize(
    ("terminal_state", "expected_decision", "expected_move_reason", "expected_detail"),
    [
        (STATE_WITHDRAWN, "withdrawn", "withdrawn", "task_withdrawn"),
        (STATE_CANCELLED, "claimed_elsewhere", "cancelled", STATE_CANCELLED),
        (STATE_COMPLETED, "claimed_elsewhere", "claimed_elsewhere", STATE_COMPLETED),
        (STATE_PARTIAL, "claimed_elsewhere", "claimed_elsewhere", STATE_PARTIAL),
        (STATE_FAILED, "claimed_elsewhere", "claimed_elsewhere", STATE_FAILED),
        (STATE_REJECTED, "claimed_elsewhere", "claimed_elsewhere", STATE_REJECTED),
    ],
)
def test_claim_on_terminal_states(
    tmp_path: Path,
    terminal_state: str,
    expected_decision: str,
    expected_move_reason: str,
    expected_detail: str,
) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(repo, db_path, task_id="task_term", state=terminal_state, custody_sequence=4)

    res = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_term",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(f"k_term_{terminal_state}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res.decision == expected_decision
    assert res.reason == expected_detail
    assert res.record is not None
    assert res.record.state == terminal_state
    assert res.record.custody_sequence == 5
    assert res.outbox_entry is not None
    assert res.outbox_entry.message_id == f"moved_{expected_move_reason}_5"
    assert len(_replay_rows(db_path)) == 1


@pytest.mark.parametrize("initial_state", [STATE_QUEUED, STATE_HANDED_BACK])
def test_claim_stop_requested_unclaimed_transitions_to_withdrawn(
    tmp_path: Path, initial_state: str
) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_stop_unclaimed",
        state=initial_state,
        stop_requested_at=NOW - timedelta(seconds=10),
        pending_withdrawal_ids=("aw_stop_1",),
    )

    res = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_stop_unclaimed",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(f"k_stop_{initial_state}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res.decision == "withdrawn"
    assert res.reason == "stop_requested"
    assert res.record is not None
    assert res.record.state == STATE_WITHDRAWN
    assert res.record.progress_state == "cancelled"
    assert res.record.holder_agent_id is None
    assert res.record.authority_token_json is None
    assert res.record.team_view_delete_after == NOW
    assert res.record.ended_at == NOW
    assert res.record.custody_sequence == 2
    assert res.record.team_view_sequence == 2
    assert _pending_withdrawals(db_path, "task_stop_unclaimed") == []
    assert res.outbox_entry is not None
    assert res.outbox_entry.message_id == "moved_withdrawn_2"


@pytest.mark.parametrize(
    ("requester_target", "expected_ttl_seconds"),
    [("edge", EDGE_TERMINAL_VIEW_TTL_SECONDS), ("agent", 0)],
)
def test_claim_stop_requested_claimed_holder_retry_cancels_and_records_former_holder(
    tmp_path: Path, requester_target: str, expected_ttl_seconds: int
) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_stop_holder",
        state=STATE_CLAIMED,
        requester_target=requester_target,
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        custody_token=3,
        custody_sequence=7,
        stop_requested_at=NOW - timedelta(seconds=5),
    )

    res = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_stop_holder",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(f"k_stop_holder_{requester_target}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res.decision == "claimed_elsewhere"
    assert res.reason == "holder_claim_retry_cancelled"
    assert res.record is not None
    assert res.record.state == STATE_CANCELLED
    assert res.record.progress_state == "cancelled"
    assert res.record.prior_holder_agent_id == "worker_1"
    assert res.record.holder_agent_id is None
    assert res.record.custody_token == 3
    assert res.record.custody_sequence == 8
    assert res.record.team_view_delete_after == NOW + timedelta(seconds=expected_ttl_seconds)
    assert res.record.ended_at == NOW
    assert res.outbox_entry is not None
    assert res.outbox_entry.message_id == "moved_cancelled_8"
    assert repo.former_holder_lost_reason(TEAM_ID, "task_stop_holder", "worker_1", outcome_custody_token=3) == "cancelled"


def test_claim_stop_requested_claimed_racing_claimant_preserves_active_holder(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_stop_racer",
        state=STATE_CLAIMED,
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        custody_token=2,
        custody_sequence=5,
        stop_requested_at=NOW - timedelta(seconds=5),
    )

    res = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_stop_racer",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_stop_racer"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert res.decision == "claimed_elsewhere"
    assert res.reason == "stop_requested"
    assert res.record is not None
    assert res.record.state == STATE_CLAIMED
    assert res.record.holder_agent_id == "worker_1"
    assert res.record.custody_token == 2
    assert res.record.custody_sequence == 6
    assert res.outbox_entry is not None
    assert res.outbox_entry.message_id == "moved_cancelled_6"


def test_claim_handed_back_prior_holder_rejected_and_replacement_confirmed_with_pending_withdrawals(
    tmp_path: Path,
) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_hb_claim",
        state=STATE_HANDED_BACK,
        prior_holder_agent_id="worker_1",
        custody_token=1,
        custody_sequence=3,
        pending_withdrawal_ids=("aw_b", "aw_a"),
    )

    # Prior holder delayed claim rejected
    rejected = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_hb_claim",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_hb_prior"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert rejected.decision == "claimed_elsewhere"
    assert rejected.reason == "handed_back_by_claimant"
    assert rejected.record is not None
    assert rejected.record.state == STATE_HANDED_BACK
    assert rejected.record.custody_sequence == 4
    assert _pending_withdrawals(db_path, "task_hb_claim") == ["aw_a", "aw_b"]

    # Replacement worker claims -> records former holder, bumps token, drains pending withdrawals + extra outbox
    confirmed = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_hb_claim",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_hb_repl"),
        build_confirmed_outbox=lambda r: _outbox_spec(f"conf_{r.custody_token}_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id),
        build_confirmed_extra_outbox=lambda r: [_outbox_spec(f"extra_{r.custody_token}", "extra.msg", task_id=r.task_id)],
        build_pending_withdrawal_outbox=lambda r, ids: [
            _outbox_spec(f"pw_{req_id}", "access.withdraw", task_id=r.task_id) for req_id in ids
        ],
    )
    assert confirmed.decision == "confirmed"
    assert confirmed.record is not None
    assert confirmed.record.state == STATE_CLAIMED
    assert confirmed.record.progress_state == "accepted"
    assert confirmed.record.holder_agent_id == "worker_2"
    assert confirmed.record.custody_token == 2
    assert confirmed.record.custody_sequence == 5
    assert confirmed.record.access_list_sequence == 1
    assert confirmed.record.team_view_sequence == 2
    assert confirmed.outbox_entry is not None
    assert confirmed.outbox_entry.message_id == "conf_2_5"
    assert [e.message_id for e in confirmed.extra_outbox_entries] == ["extra_2", "pw_aw_a", "pw_aw_b"]
    assert _pending_withdrawals(db_path, "task_hb_claim") == []
    assert repo.former_holder_lost_reason(TEAM_ID, "task_hb_claim", "worker_1", outcome_custody_token=1) == "handed_back"


def test_claim_already_holder_view_unchanged_vs_changed_and_racing_loser(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_claimed",
        state=STATE_CLAIMED,
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        holder_session_id="sess_1",
        custody_token=2,
        custody_sequence=5,
        access_list_sequence=2,
        team_view_sequence=3,
        custody_window=DEFAULT_WINDOW,
    )

    # Same holder, unchanged metadata -> team_view_sequence unchanged
    same_unchanged = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_claimed",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_session_id="sess_1",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_same_1"),
        build_confirmed_outbox=lambda r: _outbox_spec(f"conf_same_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id),
    )
    assert same_unchanged.decision == "already_holder"
    assert same_unchanged.record is not None
    assert same_unchanged.record.custody_token == 2
    assert same_unchanged.record.custody_sequence == 6
    assert same_unchanged.record.access_list_sequence == 3
    assert same_unchanged.record.team_view_sequence == 3
    assert same_unchanged.record.team_view_dirty is False

    # Same holder, changed session -> team_view_sequence incremented and dirty
    same_changed = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_claimed",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_session_id="sess_2",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_same_2"),
        build_confirmed_outbox=lambda r: _outbox_spec(f"conf_same_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id),
    )
    assert same_changed.decision == "already_holder"
    assert same_changed.record is not None
    assert same_changed.record.holder_session_id == "sess_2"
    assert same_changed.record.custody_token == 2
    assert same_changed.record.custody_sequence == 7
    assert same_changed.record.access_list_sequence == 4
    assert same_changed.record.team_view_sequence == 4
    assert same_changed.record.team_view_dirty is True

    # Racing loser -> winner kept, custody_sequence incremented, moved("claimed_elsewhere")
    loser = repo.process_claim(
        team_id=TEAM_ID,
        task_id="task_claimed",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay("k_loser"),
        build_moved_outbox=lambda r, reason: _outbox_spec(f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id),
    )
    assert loser.decision == "claimed_elsewhere"
    assert loser.record is not None
    assert loser.record.holder_agent_id == "worker_1"
    assert loser.record.custody_token == 2
    assert loser.record.custody_sequence == 8
    assert loser.outbox_entry is not None
    assert loser.outbox_entry.message_id == "moved_claimed_elsewhere_8"


# ---------------------------------------------------------------------------
# 2. record_task_handback_copy characterization matrix
# ---------------------------------------------------------------------------


def test_handback_missing_and_scheduled_occurrence_seed_and_idempotent_duplicate(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # Missing without seed -> task_unknown, no replay recorded
    missing = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="missing_hb",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay("k_hb_missing"),
    )
    assert missing.applied is False
    assert missing.refusal_code == "task_unknown"
    assert _replay_rows(db_path) == []

    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_1",
        target_id="coder",
        origin="schedule_run",
        person_ref="pref_1",
        created_at=NOW - timedelta(minutes=1),
    )
    # Seed with invalid token != 1 -> stale_custody, no replay recorded
    bad_seed = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=2,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay("k_hb_bad_seed"),
    )
    assert bad_seed.applied is False
    assert bad_seed.refusal_code == "stale_custody"
    assert _replay_rows(db_path) == []

    # Valid seed -> creates STATE_HANDED_BACK with custody_token=1 and records replay
    ok_seed = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay("k_hb_seed_1"),
    )
    assert ok_seed.applied is True
    assert ok_seed.record is not None
    assert ok_seed.record.state == STATE_HANDED_BACK
    assert ok_seed.record.prior_holder_agent_id == "worker_1"
    assert ok_seed.record.last_handback_id == "hb_1"
    assert ok_seed.record.custody_token == 1
    assert ok_seed.replay_status is ReplayStatus.NEW

    # Retried handback with a NEW replay key but matching prior_holder + handback_id + token
    # -> idempotent duplicate: records replay AND forces ReplayStatus.DUPLICATE
    dup_hb = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay("k_hb_seed_2"),
    )
    assert dup_hb.applied is False
    assert dup_hb.refusal_code is None
    assert dup_hb.replay_status is ReplayStatus.DUPLICATE
    assert len(_replay_rows(db_path)) == 2

    # Pre-lock _existing_replay_status DUPLICATE and CONFLICT
    pre_dup = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay("k_hb_seed_1", "digest_a"),
    )
    assert pre_dup.applied is False
    assert pre_dup.replay_status is ReplayStatus.DUPLICATE

    pre_conflict = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay("k_hb_seed_1", "digest_CONFLICT"),
    )
    assert pre_conflict.applied is False
    assert pre_conflict.replay_status is ReplayStatus.CONFLICT


@pytest.mark.parametrize("terminal_state", [STATE_CANCELLED, STATE_WITHDRAWN])
def test_handback_compensating_not_started_on_cancelled_or_withdrawn_records_replay(
    tmp_path: Path, terminal_state: str
) -> None:
    repo, db_path = _make_repo(tmp_path)
    _seed_task_row(
        repo,
        db_path,
        task_id="task_comp_hb",
        state=terminal_state,
        prior_holder_agent_id="worker_1",
        custody_token=2,
    )

    res = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_comp_hb",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=2,
        now=NOW,
        replay_admission=_replay(f"k_comp_{terminal_state}"),
    )
    assert res.applied is False
    assert res.refusal_code is None
    assert res.replay_status is ReplayStatus.NEW
    assert len(_replay_rows(db_path)) == 1


def test_handback_terminal_refusal_fencing_and_early_queued_c43(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # Completed task rejects handback with task_closed and no replay recorded
    _seed_task_row(repo, db_path, task_id="task_done", state=STATE_COMPLETED, prior_holder_agent_id="worker_1", custody_token=1)
    closed = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_done",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay("k_closed"),
    )
    assert closed.applied is False
    assert closed.refusal_code == "task_closed"
    assert _replay_rows(db_path) == []

    # Early queued handback (F12 + C43): eligible claimant advances token + 1 and preserves checkpoint
    _seed_task_row(
        repo,
        db_path,
        task_id="task_early_q",
        state=STATE_QUEUED,
        target_kind="pool",
        target_id="coder",
        custody_token=0,
        from_checkpoint={"step": 2},
    )
    # Ineligible role rejected
    bad_early = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_early_q",
        sender_agent_id="worker_wrong",
        disposition="not_started",
        handback_custody_token=None,
        sender_roles=frozenset({"worker_host"}),
        sender_agent_type="researcher",
        sender_agent_types=frozenset({"researcher"}),
        now=NOW,
        replay_admission=_replay("k_early_bad"),
    )
    assert bad_early.applied is False
    assert bad_early.refusal_code == "not_holder"
    assert _replay_rows(db_path) == []

    ok_early = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_early_q",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        handback_id="hb_early",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_type="coder",
        sender_agent_types=frozenset({"coder"}),
        now=NOW,
        replay_admission=_replay("k_early_ok"),
    )
    assert ok_early.applied is True
    assert ok_early.record is not None
    assert ok_early.record.state == STATE_HANDED_BACK
    assert ok_early.record.custody_token == 1
    assert ok_early.record.prior_holder_agent_id == "worker_1"
    assert ok_early.record.from_checkpoint == {"step": 2}
    assert len(_replay_rows(db_path)) == 1


def test_handback_claimed_fencing_stop_edge_timeout_and_checkpoint_clearing(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # 1. Omitted token rejected when progress_state == 'in_progress'
    _seed_task_row(
        repo,
        db_path,
        task_id="task_fence",
        state=STATE_CLAIMED,
        progress_state="in_progress",
        holder_agent_id="worker_1",
        custody_token=2,
        from_checkpoint={"step": 3},
    )
    omitted_refused = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_fence",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay("k_omitted"),
    )
    assert omitted_refused.applied is False
    assert omitted_refused.refusal_code == "stale_custody"
    assert _replay_rows(db_path) == []

    # Wrong token rejected
    wrong_tok = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_fence",
        sender_agent_id="worker_1",
        disposition="partial",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay("k_wrong_tok"),
    )
    assert wrong_tok.applied is False
    assert wrong_tok.refusal_code == "stale_custody"
    assert _replay_rows(db_path) == []

    # Matching token with disposition='partial' transitions to HANDED_BACK and clears from_checkpoint_json (C42)
    partial_ok = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_fence",
        sender_agent_id="worker_1",
        disposition="partial",
        handback_custody_token=2,
        handback_id="hb_partial",
        reason="lease_lost",
        now=NOW,
        replay_admission=_replay("k_partial_ok"),
    )
    assert partial_ok.applied is True
    assert partial_ok.record is not None
    assert partial_ok.record.state == STATE_HANDED_BACK
    assert partial_ok.record.custody_token == 2
    assert partial_ok.record.from_checkpoint_json is None
    assert repo.former_holder_lost_reason(TEAM_ID, "task_fence", "worker_1", outcome_custody_token=2) == "lease_lost"

    # 2. stop_requested on STATE_CLAIMED -> STATE_WITHDRAWN + deletes pending withdrawals
    _seed_task_row(
        repo,
        db_path,
        task_id="task_hb_stop",
        state=STATE_CLAIMED,
        holder_agent_id="worker_1",
        custody_token=1,
        stop_requested_at=NOW - timedelta(seconds=5),
        pending_withdrawal_ids=("aw_hb_1",),
    )
    stopped_hb = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_hb_stop",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay("k_hb_stop"),
    )
    assert stopped_hb.applied is True
    assert stopped_hb.record is not None
    assert stopped_hb.record.state == STATE_WITHDRAWN
    assert stopped_hb.record.progress_state == "cancelled"
    assert stopped_hb.record.ended_at == NOW
    assert _pending_withdrawals(db_path, "task_hb_stop") == []

    # 3. Edge-bound named-agent confirmation timeout -> STATE_FAILED + edge failure outbox
    _seed_task_row(
        repo,
        db_path,
        task_id="task_edge_to",
        state=STATE_CLAIMED,
        requester_target="edge",
        target_kind="agent",
        target_id="lead_1",
        parent_task_id=None,
        holder_agent_id="lead_1",
        custody_token=1,
    )
    edge_fail = repo.record_task_handback_copy(
        team_id=TEAM_ID,
        task_id="task_edge_to",
        sender_agent_id="lead_1",
        disposition="not_started",
        handback_custody_token=None,
        reason="custody_confirmation_timeout",
        now=NOW,
        replay_admission=_replay("k_edge_to"),
        build_edge_failure_outbox=lambda r: _outbox_spec(f"edge_fail_{r.task_id}", "task.result", task_id=r.task_id),
    )
    assert edge_fail.applied is True
    assert edge_fail.record is not None
    assert edge_fail.record.state == STATE_FAILED
    assert edge_fail.record.progress_state == "failed"
    assert edge_fail.record.authority_token_json is None
    assert edge_fail.outbox_entry is not None
    assert edge_fail.outbox_entry.message_id == "edge_fail_task_edge_to"


# ---------------------------------------------------------------------------
# 3. decide_custody_reassign characterization matrix
# ---------------------------------------------------------------------------


def test_reassign_refusal_guards_and_agent_and_pool_transitions(tmp_path: Path) -> None:
    repo, db_path = _make_repo(tmp_path)

    # Not found
    with pytest.raises(CustodyDecideRefused) as exc_nf:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="no_such_task",
            seen_custody_token=1,
            target_kind="pool",
            target_id="coder",
            new_holder_runtime_id=None,
            new_holder_agent_type=None,
            new_holder_session_id=None,
            new_custody_window=None,
            now=NOW,
            command_outcome=_command_outcome("rk_nf"),
        )
    assert exc_nf.value.outcome == "not_found"

    # Unclaimed (custody_token == 0)
    _seed_task_row(repo, db_path, task_id="task_unclaimed", state=STATE_QUEUED, custody_token=0)
    with pytest.raises(CustodyDecideRefused) as exc_unclaimed:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_unclaimed",
            seen_custody_token=0,
            target_kind="pool",
            target_id="coder",
            new_holder_runtime_id=None,
            new_holder_agent_type=None,
            new_holder_session_id=None,
            new_custody_window=None,
            now=NOW,
            command_outcome=_command_outcome("rk_unclaimed"),
        )
    assert exc_unclaimed.value.outcome == "not_allowed"

    # Claimed task: test stale_custody, CustodySequenceChanged, expected_holder_agent_type, require_claimed_state
    _seed_task_row(
        repo,
        db_path,
        task_id="task_re",
        state=STATE_CLAIMED,
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        custody_token=2,
        custody_sequence=10,
    )
    with pytest.raises(CustodyDecideRefused) as exc_stale:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re",
            seen_custody_token=1,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="rt_2",
            new_holder_agent_type="coder",
            new_holder_session_id="sess_2",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome("rk_stale"),
        )
    assert exc_stale.value.outcome == "stale_custody"
    assert exc_stale.value.current_custody_token == 2

    with pytest.raises(CustodySequenceChanged) as exc_seq:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re",
            seen_custody_token=2,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="rt_2",
            new_holder_agent_type="coder",
            new_holder_session_id="sess_2",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome("rk_seq"),
            expected_custody_sequence=9,
        )
    assert exc_seq.value.current_custody_sequence == 10

    with pytest.raises(CustodyDecideRefused) as exc_type:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re",
            seen_custody_token=2,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="rt_2",
            new_holder_agent_type="researcher",
            new_holder_session_id="sess_2",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome("rk_type"),
            expected_holder_agent_type="researcher",
        )
    assert exc_type.value.outcome == "not_allowed"

    # Agent reassignment to a DIFFERENT holder with checkpoint -> moved + confirmed + checkpoint_steer
    moved_calls: list[tuple[str, int, int]] = []
    res_agent = repo.decide_custody_reassign(
        team_id=TEAM_ID,
        task_id="task_re",
        seen_custody_token=2,
        target_kind="agent",
        target_id="worker_2",
        new_holder_runtime_id="rt_2",
        new_holder_agent_type="coder",
        new_holder_session_id="sess_2",
        new_custody_window=DEFAULT_WINDOW,
        now=NOW,
        command_outcome=_command_outcome("rk_agent_ok"),
        from_checkpoint={"checkpoint_id": "cp_1"},
        expected_custody_sequence=10,
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: (
            moved_calls.append((old_holder, old_tok, mseq))
            or _outbox_spec(f"re_moved_{mseq}", "custody.moved", task_id=old_row.task_id)
        ),
        build_confirmed_outbox=lambda upd: _outbox_spec(f"re_conf_{upd.custody_sequence}", "custody.confirmed", task_id=upd.task_id),
        build_checkpoint_steer_outbox=lambda upd: _outbox_spec(f"re_cp_{upd.custody_token}", "task.steer", task_id=upd.task_id),
    )
    assert res_agent.reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_2"}
    assert res_agent.record.state == STATE_CLAIMED
    assert res_agent.record.holder_agent_id == "worker_2"
    assert res_agent.record.prior_holder_agent_id == "worker_1"
    assert res_agent.record.custody_token == 3
    assert res_agent.record.custody_sequence == 12
    assert res_agent.record.access_list_sequence == 1
    assert res_agent.record.from_checkpoint == {"checkpoint_id": "cp_1"}
    assert moved_calls == [("worker_1", 2, 11)]
    assert [e.message_id for e in res_agent.outbox_entries] == ["re_moved_11", "re_conf_12", "re_cp_3"]
    assert repo.former_holder_lost_reason(TEAM_ID, "task_re", "worker_1", outcome_custody_token=2) == "reassigned"

    # Retry with same CommandOutcome retry key returns stored reply idempotently
    with pytest.raises(OutcomeAlreadyStored) as exc_stored:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re",
            seen_custody_token=2,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="rt_2",
            new_holder_agent_type="coder",
            new_holder_session_id="sess_2",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome("rk_agent_ok"),
        )
    assert exc_stored.value.reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_2"}

    # Reassign same holder (worker_2 -> worker_2): no moved outbox, confirmed_seq = seq + 1
    same_moved: list[Any] = []
    res_same = repo.decide_custody_reassign(
        team_id=TEAM_ID,
        task_id="task_re",
        seen_custody_token=3,
        target_kind="agent",
        target_id="worker_2",
        new_holder_runtime_id="rt_2b",
        new_holder_agent_type="coder",
        new_holder_session_id="sess_2b",
        new_custody_window=DEFAULT_WINDOW,
        now=NOW,
        command_outcome=_command_outcome("rk_same_holder"),
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: (
            same_moved.append(mseq) or _outbox_spec("should_not_emit", "custody.moved")
        ),
        build_confirmed_outbox=lambda upd: _outbox_spec(f"re_same_conf_{upd.custody_sequence}", "custody.confirmed", task_id=upd.task_id),
    )
    assert same_moved == []
    assert res_same.record.custody_token == 4
    assert res_same.record.custody_sequence == 13
    assert [e.message_id for e in res_same.outbox_entries] == ["re_same_conf_13"]

    # Pool reassignment -> STATE_HANDED_BACK, clears holder, records former holder, emits moved
    res_pool = repo.decide_custody_reassign(
        team_id=TEAM_ID,
        task_id="task_re",
        seen_custody_token=4,
        target_kind="pool",
        target_id="coder",
        new_holder_runtime_id=None,
        new_holder_agent_type=None,
        new_holder_session_id=None,
        new_custody_window=None,
        now=NOW,
        command_outcome=_command_outcome("rk_pool_ok"),
        from_checkpoint={"checkpoint_id": "cp_pool"},
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: _outbox_spec(
            f"re_pool_moved_{mseq}", "custody.moved", task_id=old_row.task_id
        ),
    )
    assert res_pool.reply == {"outcome": "ok", "custody_token": 5}
    assert res_pool.record.state == STATE_HANDED_BACK
    assert res_pool.record.progress_state == "not_started"
    assert res_pool.record.target_kind == "pool"
    assert res_pool.record.target_id == "coder"
    assert res_pool.record.holder_agent_id is None
    assert res_pool.record.prior_holder_agent_id == "worker_2"
    assert res_pool.record.last_handback_id is None
    assert res_pool.record.custody_token == 5
    assert res_pool.record.custody_sequence == 14
    assert res_pool.record.from_checkpoint == {"checkpoint_id": "cp_pool"}
    assert [e.message_id for e in res_pool.outbox_entries] == ["re_pool_moved_14"]
    assert repo.former_holder_lost_reason(TEAM_ID, "task_re", "worker_2", outcome_custody_token=4) == "reassigned"

    # require_claimed_state on now-HANDED_BACK task -> not_allowed
    with pytest.raises(CustodyDecideRefused) as exc_req_claimed:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re",
            seen_custody_token=5,
            target_kind="agent",
            target_id="worker_3",
            new_holder_runtime_id="rt_3",
            new_holder_agent_type="coder",
            new_holder_session_id="sess_3",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome("rk_req_claimed"),
            require_claimed_state=True,
        )
    assert exc_req_claimed.value.outcome == "not_allowed"

    # Terminal and stop_requested -> request_closed
    _seed_task_row(repo, db_path, task_id="task_re_done", state=STATE_COMPLETED, custody_token=1)
    with pytest.raises(CustodyDecideRefused) as exc_done:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re_done",
            seen_custody_token=1,
            target_kind="pool",
            target_id="coder",
            new_holder_runtime_id=None,
            new_holder_agent_type=None,
            new_holder_session_id=None,
            new_custody_window=None,
            now=NOW,
            command_outcome=_command_outcome("rk_re_done"),
        )
    assert exc_done.value.outcome == "request_closed"

    _seed_task_row(
        repo,
        db_path,
        task_id="task_re_stopping",
        state=STATE_CLAIMED,
        holder_agent_id="worker_1",
        custody_token=1,
        stop_requested_at=NOW - timedelta(seconds=5),
    )
    with pytest.raises(CustodyDecideRefused) as exc_stop:
        repo.decide_custody_reassign(
            team_id=TEAM_ID,
            task_id="task_re_stopping",
            seen_custody_token=1,
            target_kind="pool",
            target_id="coder",
            new_holder_runtime_id=None,
            new_holder_agent_type=None,
            new_holder_session_id=None,
            new_custody_window=None,
            now=NOW,
            command_outcome=_command_outcome("rk_re_stop"),
        )
    assert exc_stop.value.outcome == "request_closed"
