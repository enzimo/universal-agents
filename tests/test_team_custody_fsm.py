"""Characterization and exhaustive transition-table tests for team custody transitions.

These tests pin the exact full-row column deltas and every side table
(``protocol1_replay_ledger``, ``protocol1_durable_outbox``, ``team_services_former_holders``,
``team_services_pending_access_withdrawals``) of ``TeamCustodyRepository.process_claim``,
``record_task_handback_copy``, and ``decide_custody_reassign`` across all 10 custody states,
claimant rules, fencing tokens, stop flags, expiry windows, races, guard precedence, and
idempotency paths on SQLite (and PostgreSQL when ``LIVE_TEST_POSTGRES_DSN`` is set).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Generator, Optional
from uuid import uuid4

import pytest

from storage.config import StorageSettings, resolve_storage_settings
from storage.operation_outcomes import CommandOutcome, OutcomeAlreadyStored
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus, record_replay
from storage.team_late_work_sql import TEAM_FORMER_HOLDERS_TABLE
from storage.team_custody_fsm import (
    EDGE_TERMINAL_VIEW_TTL_SECONDS,
    SCHEDULE_OCCURRENCE_REQUESTER,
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
)
from storage.team_custody_repository import (
    TEAM_CUSTODY_TABLE,
    CustodyDecideRefused,
    CustodySequenceChanged,
    NewTaskCustodyRequest,
    ScheduleOccurrenceHandbackSeed,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)

def _fmt_utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


NOW = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
NOW_ISO = _fmt_utc(NOW)
DEFAULT_WINDOW = {
    "issued_at": "2026-12-18T12:00:00Z",
    "expires_at": "2026-12-18T13:00:00Z",
}
DEFAULT_WINDOW_JSON = json.dumps(DEFAULT_WINDOW, sort_keys=True, separators=(",", ":"))
DEFAULT_AUTH_JSON = json.dumps({"token_id": "tok_1"}, sort_keys=True, separators=(",", ":"))

_SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "team_id",
    "task_id",
    "root_task_id",
    "parent_task_id",
    "request_id",
    "task_number",
    "origin",
    "requester_id",
    "requester_target",
    "target_kind",
    "target_id",
    "dispatch_message_id",
    "state",
    "progress_state",
    "holder_agent_id",
    "holder_runtime_id",
    "holder_agent_type",
    "holder_session_id",
    "prior_holder_agent_id",
    "last_handback_id",
    "stop_requested_at",
    "stopped_by_stop_id",
    "custody_token",
    "custody_sequence",
    "custody_window_json",
    "authority_token_json",
    "person_ref",
    "schedule_id",
    "objective_id",
    "delivery_ref",
    "conversation_id",
    "team_view_sequence",
    "team_view_dirty",
    "team_view_delete_after",
    "copy_expires_at",
    "created_at",
    "claimed_at",
    "ended_at",
    "request_paused",
    "request_paused_at",
    "request_pause_reason",
    "decisions_ahead_json",
    "decision_ahead_forwarded_at",
    "from_checkpoint_json",
    "access_list_sequence",
    "last_access_list_digest",
)


@dataclass(frozen=True)
class CustodyEnv:
    repo: TeamCustodyRepository
    settings: StorageSettings
    team_id: str
    backend: str


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def custody_env(request: pytest.FixtureRequest, tmp_path: Path) -> Generator[CustodyEnv, None, None]:
    if request.param == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL custody tests")
        config: dict[str, Any] = {"backend": "postgres", "postgres": {"dsn": dsn}}
    else:
        config = {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "custody.sqlite")}}
    settings = resolve_storage_settings(config)
    repo = TeamCustodyRepository(settings)
    team_id = f"tfsm_{uuid4().hex[:8]}"
    env = CustodyEnv(repo=repo, settings=settings, team_id=team_id, backend=str(request.param))
    yield env
    if env.backend == "postgres":
        p = repo.dialect.bind
        with repo._connect() as conn:
            conn.begin_write()
            for table, col in (
                ("team_services_pending_access_withdrawals", "team_id"),
                (TEAM_FORMER_HOLDERS_TABLE, "team_id"),
                ("protocol1_durable_outbox", "team_id"),
                ("protocol1_operation_outcomes", "team_id"),
                (TEAM_CUSTODY_TABLE, "team_id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {col} = {p}", (team_id,))
            conn.execute(
                f"DELETE FROM protocol1_replay_ledger WHERE receiver_scope = {p}",
                (f"team_services:{team_id}",),
            )
            conn.commit()


def _row_snapshot(env: CustodyEnv, task_id: str) -> Optional[dict[str, Any]]:
    p = env.repo.dialect.bind
    cols_sql = ", ".join(_SNAPSHOT_COLUMNS)
    with env.repo._connect() as conn:
        row = conn.execute(
            f"SELECT {cols_sql} FROM {TEAM_CUSTODY_TABLE} WHERE team_id = {p} AND task_id = {p}",
            (env.team_id, task_id),
        ).fetchone()
    if row is None:
        return None
    return {col: row[idx] for idx, col in enumerate(_SNAPSHOT_COLUMNS)}


def _side_tables(env: CustodyEnv, task_id: str) -> dict[str, list[Any]]:
    p = env.repo.dialect.bind
    scope = f"team_services:{env.team_id}"
    with env.repo._connect() as conn:
        replays = [
            (str(r[0]), str(r[1]), str(r[2]))
            for r in conn.execute(
                f"SELECT receiver_scope, message_id, frame_digest FROM protocol1_replay_ledger "
                f"WHERE receiver_scope = {p} ORDER BY receiver_scope, message_id",
                (scope,),
            ).fetchall()
        ]
        outbox = [
            (str(r[0]), str(r[1]))
            for r in conn.execute(
                f"SELECT message_id, kind FROM protocol1_durable_outbox "
                f"WHERE team_id = {p} ORDER BY message_id",
                (env.team_id,),
            ).fetchall()
        ]
        former = [
            (str(r[0]), int(r[1]), str(r[2]))
            for r in conn.execute(
                f"SELECT holder_agent_id, custody_token, lost_reason FROM {TEAM_FORMER_HOLDERS_TABLE} "
                f"WHERE team_id = {p} AND task_id = {p} ORDER BY holder_agent_id, custody_token",
                (env.team_id, task_id),
            ).fetchall()
        ]
        pending = [
            str(r[0])
            for r in conn.execute(
                f"SELECT access_request_id FROM team_services_pending_access_withdrawals "
                f"WHERE team_id = {p} AND task_id = {p} ORDER BY access_request_id",
                (env.team_id, task_id),
            ).fetchall()
        ]
    return {
        "replay": replays,
        "outbox": outbox,
        "former_holders": former,
        "pending_withdrawals": pending,
    }


def _assert_delta(
    before_row: Optional[dict[str, Any]],
    after_row: Optional[dict[str, Any]],
    expected_row_changes: dict[str, Any],
    before_side: dict[str, list[Any]],
    after_side: dict[str, list[Any]],
    *,
    added_replays: list[tuple[str, str, str]] = (),
    added_outbox: list[tuple[str, str]] = (),
    added_former_holders: list[tuple[str, int, str]] = (),
    pending_withdrawals_after: Optional[list[str]] = None,
) -> None:
    if before_row is None:
        assert after_row is None
        assert expected_row_changes == {}
    else:
        assert after_row is not None
        actual_changes = {
            k: after_row[k] for k in _SNAPSHOT_COLUMNS if before_row[k] != after_row[k]
        }
        assert actual_changes == expected_row_changes
    assert after_side["replay"] == sorted([*before_side["replay"], *added_replays])
    assert after_side["outbox"] == sorted([*before_side["outbox"], *added_outbox])
    assert after_side["former_holders"] == sorted(
        [*before_side["former_holders"], *added_former_holders]
    )
    expected_pending = (
        before_side["pending_withdrawals"]
        if pending_withdrawals_after is None
        else pending_withdrawals_after
    )
    assert after_side["pending_withdrawals"] == expected_pending


def _outbox_spec(
    env: CustodyEnv,
    message_id: str,
    kind: str,
    *,
    subject: str = "ua.test.outbox",
    task_id: str = "task_1",
) -> NewDurableOutboxEntry:
    return NewDurableOutboxEntry(
        message_id=message_id,
        owner_scope=f"team_services:{env.team_id}",
        team_id=env.team_id,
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


def _replay(
    env: CustodyEnv,
    key: str,
    digest: str = "digest_a",
    kind: str = "task.claimed",
) -> ReplayAdmission:
    return ReplayAdmission(
        receiver_scope=f"team_services:{env.team_id}",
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


def _replay_tuple(env: CustodyEnv, key: str, digest: str = "digest_a") -> tuple[str, str, str]:
    return (f"team_services:{env.team_id}", key, digest)


def _seed_task_row(
    env: CustodyEnv,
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
        team_id=env.team_id,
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
    env.repo.record_task_request_copy(req)
    window_json = json.dumps(custody_window, sort_keys=True, separators=(",", ":")) if custody_window else None
    cp_json = json.dumps(from_checkpoint, sort_keys=True, separators=(",", ":")) if from_checkpoint else None
    p = env.repo.dialect.bind
    with env.repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            f"""UPDATE {TEAM_CUSTODY_TABLE}
                SET state = {p},
                    progress_state = {p},
                    holder_agent_id = {p},
                    holder_runtime_id = {p},
                    holder_agent_type = {p},
                    holder_session_id = {p},
                    prior_holder_agent_id = {p},
                    last_handback_id = {p},
                    custody_token = {p},
                    custody_sequence = {p},
                    access_list_sequence = {p},
                    team_view_sequence = {p},
                    team_view_dirty = 0,
                    stop_requested_at = {p},
                    copy_expires_at = {p},
                    custody_window_json = {p},
                    from_checkpoint_json = {p}
                WHERE team_id = {p} AND task_id = {p}""",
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
                env.team_id,
                task_id,
            ),
        )
        for req_id in pending_withdrawal_ids:
            conn.execute(
                f"""INSERT INTO team_services_pending_access_withdrawals
                   (team_id, access_request_id, task_id, lead_agent_id, created_at)
                   VALUES ({p}, {p}, {p}, {p}, {p})""",
                (env.team_id, req_id, task_id, "lead_1", NOW_ISO),
            )
        conn.commit()
    row = env.repo.get(env.team_id, task_id)
    assert row is not None
    return row


def _command_outcome(env: CustodyEnv, retry_key: str = "retry_1") -> CommandOutcome:
    return CommandOutcome(
        team_id=env.team_id,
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


def test_claim_missing_and_invalid_claimant_do_not_record_replay(custody_env: CustodyEnv) -> None:
    env = custody_env

    # Missing row
    b_row, b_side = _row_snapshot(env, "missing_task"), _side_tables(env, "missing_task")
    missing = env.repo.process_claim(
        team_id=env.team_id,
        task_id="missing_task",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_missing"),
        build_confirmed_outbox=lambda r: _outbox_spec(env, "o_should_not_exist", "custody.confirmed"),
    )
    assert missing.decision == "missing"
    assert missing.record is None
    assert missing.outbox_entry is None
    assert missing.replay_status is ReplayStatus.NEW
    assert missing.reason == "task_request_copy_not_recorded"
    _assert_delta(b_row, _row_snapshot(env, "missing_task"), {}, b_side, _side_tables(env, "missing_task"))

    # Wrong pool claimant -> invalid_claimant, zero row or side-table mutation
    _seed_task_row(env, task_id="task_pool", target_kind="pool", target_id="coder")
    b_row, b_side = _row_snapshot(env, "task_pool"), _side_tables(env, "task_pool")
    invalid = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_pool",
        claimant_agent_id="worker_other",
        claimant_runtime_id="rt_2",
        claimant_agent_type="researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"researcher"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_invalid"),
        build_confirmed_outbox=lambda r: _outbox_spec(env, "o_should_not_exist_2", "custody.confirmed"),
    )
    assert invalid.decision == "invalid_claimant"
    assert invalid.outbox_entry is None
    assert invalid.replay_status is ReplayStatus.NEW
    _assert_delta(b_row, _row_snapshot(env, "task_pool"), {}, b_side, _side_tables(env, "task_pool"))


def test_claim_gone_lead_takeover_and_replay_duplicate_conflict(custody_env: CustodyEnv) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_root",
        target_kind="agent",
        target_id="lead_old",
        requester_target="edge",
        parent_task_id=None,
    )

    b_row, b_side = _row_snapshot(env, "task_root"), _side_tables(env, "task_root")
    confirmed = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_lead_1", "dig_1"),
        build_confirmed_outbox=lambda r: _outbox_spec(
            env, f"conf_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id
        ),
    )
    assert confirmed.decision == "confirmed"
    assert confirmed.outbox_entry is not None and confirmed.outbox_entry.message_id == "conf_2"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_root"),
        {
            "state": STATE_CLAIMED,
            "progress_state": "accepted",
            "holder_agent_id": "lead_new",
            "holder_runtime_id": "rt_lead_new",
            "holder_agent_type": "team_architect",
            "custody_token": 1,
            "custody_sequence": 2,
            "access_list_sequence": 1,
            "custody_window_json": DEFAULT_WINDOW_JSON,
            "claimed_at": NOW_ISO,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_root"),
        added_replays=[_replay_tuple(env, "k_lead_1", "dig_1")],
        added_outbox=[("conf_2", "custody.confirmed")],
    )

    # Duplicate replay -> zero row/side-table change
    b_row, b_side = _row_snapshot(env, "task_root"), _side_tables(env, "task_root")
    dup = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_lead_1", "dig_1"),
        build_confirmed_outbox=lambda r: _outbox_spec(env, "conf_dup", "custody.confirmed"),
    )
    assert dup.decision == "duplicate"
    assert dup.replay_status is ReplayStatus.DUPLICATE
    assert dup.outbox_entry is None
    _assert_delta(b_row, _row_snapshot(env, "task_root"), {}, b_side, _side_tables(env, "task_root"))

    # Conflict replay -> zero row/side-table change
    conflict = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_root",
        claimant_agent_id="lead_new",
        claimant_runtime_id="rt_lead_new",
        claimant_agent_type="team_architect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset(),
        claimant_session_role="lead",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_lead_1", "dig_DIFFERENT"),
        build_confirmed_outbox=lambda r: _outbox_spec(env, "conf_conflict", "custody.confirmed"),
    )
    assert conflict.decision == "conflict"
    assert conflict.replay_status is ReplayStatus.CONFLICT
    assert conflict.outbox_entry is None
    _assert_delta(b_row, _row_snapshot(env, "task_root"), {}, b_side, _side_tables(env, "task_root"))


def test_claim_copy_expired_queued_vs_already_expired_unsent_and_exact_boundary(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env

    # Case A: STATE_QUEUED past copy_expires_at + skew -> STATE_EXPIRED_UNSENT, deletes pending withdrawals
    _seed_task_row(
        env,
        task_id="task_exp_q",
        state=STATE_QUEUED,
        copy_expires_at=NOW - timedelta(seconds=31),
        pending_withdrawal_ids=("aw_1", "aw_2"),
    )
    b_row, b_side = _row_snapshot(env, "task_exp_q"), _side_tables(env, "task_exp_q")
    res_q = env.repo.process_claim(
        team_id=env.team_id,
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
        replay_admission=_replay(env, "k_exp_q"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{r.task_id}_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res_q.decision == "withdrawn"
    assert res_q.reason == "copy_expired_unsent"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_exp_q"),
        {
            "state": STATE_EXPIRED_UNSENT,
            "progress_state": "abandoned",
            "authority_token_json": None,
            "custody_sequence": 2,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
            "team_view_delete_after": NOW_ISO,
            "ended_at": NOW_ISO,
        },
        b_side,
        _side_tables(env, "task_exp_q"),
        added_replays=[_replay_tuple(env, "k_exp_q")],
        added_outbox=[("moved_task_exp_q_withdrawn_2", "custody.moved")],
        pending_withdrawals_after=[],
    )

    # Case B: Already STATE_EXPIRED_UNSENT -> bumps custody_sequence + access_list_sequence, KEEPS pending withdrawals (C07)
    _seed_task_row(
        env,
        task_id="task_exp_already",
        state=STATE_EXPIRED_UNSENT,
        progress_state="abandoned",
        custody_sequence=2,
        pending_withdrawal_ids=("aw_kept",),
    )
    b_row, b_side = _row_snapshot(env, "task_exp_already"), _side_tables(env, "task_exp_already")
    res_again = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_exp_already",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_exp_again"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{r.task_id}_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res_again.decision == "withdrawn"
    assert res_again.reason == "copy_expired_unsent"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_exp_already"),
        {
            "custody_sequence": 3,
            "access_list_sequence": 1,
        },
        b_side,
        _side_tables(env, "task_exp_already"),
        added_replays=[_replay_tuple(env, "k_exp_again")],
        added_outbox=[("moved_task_exp_already_withdrawn_3", "custody.moved")],
        pending_withdrawals_after=["aw_kept"],
    )

    # Case C: Exact boundary (copy_expires_at + skew == now) is NOT expired -> confirms cleanly
    _seed_task_row(
        env,
        task_id="task_exp_edge",
        state=STATE_QUEUED,
        copy_expires_at=NOW - timedelta(seconds=30),
    )
    b_row, b_side = _row_snapshot(env, "task_exp_edge"), _side_tables(env, "task_exp_edge")
    res_edge = env.repo.process_claim(
        team_id=env.team_id,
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
        replay_admission=_replay(env, "k_exp_edge"),
    )
    assert res_edge.decision == "confirmed"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_exp_edge"),
        {
            "state": STATE_CLAIMED,
            "progress_state": "accepted",
            "holder_agent_id": "worker_1",
            "holder_runtime_id": "rt_1",
            "holder_agent_type": "coder",
            "custody_token": 1,
            "custody_sequence": 2,
            "access_list_sequence": 1,
            "custody_window_json": DEFAULT_WINDOW_JSON,
            "claimed_at": NOW_ISO,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_exp_edge"),
        added_replays=[_replay_tuple(env, "k_exp_edge")],
    )


@pytest.mark.parametrize(
    ("terminal_state", "expected_decision", "expected_move_reason", "expected_reason"),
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
    custody_env: CustodyEnv,
    terminal_state: str,
    expected_decision: str,
    expected_move_reason: str,
    expected_reason: str,
) -> None:
    env = custody_env
    _seed_task_row(env, task_id="task_term", state=terminal_state, custody_sequence=4)
    b_row, b_side = _row_snapshot(env, "task_term"), _side_tables(env, "task_term")

    res = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_term",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, f"k_term_{terminal_state}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res.decision == expected_decision
    assert res.reason == expected_reason
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_term"),
        {"custody_sequence": 5},
        b_side,
        _side_tables(env, "task_term"),
        added_replays=[_replay_tuple(env, f"k_term_{terminal_state}")],
        added_outbox=[(f"moved_{expected_move_reason}_5", "custody.moved")],
    )


@pytest.mark.parametrize("initial_state", [STATE_QUEUED, STATE_HANDED_BACK])
def test_claim_stop_requested_unclaimed_transitions_to_withdrawn(
    custody_env: CustodyEnv, initial_state: str
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_stop_unclaimed",
        state=initial_state,
        stop_requested_at=NOW - timedelta(seconds=10),
        pending_withdrawal_ids=("aw_stop_1",),
    )
    b_row, b_side = _row_snapshot(env, "task_stop_unclaimed"), _side_tables(env, "task_stop_unclaimed")

    res = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_stop_unclaimed",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, f"k_stop_{initial_state}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res.decision == "withdrawn"
    assert res.reason == "stop_requested"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_stop_unclaimed"),
        {
            "state": STATE_WITHDRAWN,
            "progress_state": "cancelled",
            "authority_token_json": None,
            "custody_sequence": 2,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
            "team_view_delete_after": NOW_ISO,
            "ended_at": NOW_ISO,
        },
        b_side,
        _side_tables(env, "task_stop_unclaimed"),
        added_replays=[_replay_tuple(env, f"k_stop_{initial_state}")],
        added_outbox=[("moved_withdrawn_2", "custody.moved")],
        pending_withdrawals_after=[],
    )


@pytest.mark.parametrize(
    ("requester_target", "expected_ttl_seconds"),
    [("edge", EDGE_TERMINAL_VIEW_TTL_SECONDS), ("agent", 0)],
)
def test_claim_stop_requested_claimed_holder_retry_cancels_all_holder_columns_and_records_former_holder(
    custody_env: CustodyEnv, requester_target: str, expected_ttl_seconds: int
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_stop_holder",
        state=STATE_CLAIMED,
        progress_state="accepted",
        requester_target=requester_target,
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        holder_session_id="sess_1",
        custody_window=DEFAULT_WINDOW,
        custody_token=3,
        custody_sequence=7,
        stop_requested_at=NOW - timedelta(seconds=5),
    )
    b_row, b_side = _row_snapshot(env, "task_stop_holder"), _side_tables(env, "task_stop_holder")

    res = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_stop_holder",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, f"k_stop_holder_{requester_target}"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res.decision == "claimed_elsewhere"
    assert res.reason == "holder_claim_retry_cancelled"
    expected_delete_after = _fmt_utc(NOW + timedelta(seconds=expected_ttl_seconds))
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_stop_holder"),
        {
            "state": STATE_CANCELLED,
            "progress_state": "cancelled",
            "prior_holder_agent_id": "worker_1",
            "holder_agent_id": None,
            "holder_runtime_id": None,
            "holder_agent_type": None,
            "holder_session_id": None,
            "custody_window_json": None,
            "authority_token_json": None,
            "custody_sequence": 8,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
            "team_view_delete_after": expected_delete_after,
            "ended_at": NOW_ISO,
        },
        b_side,
        _side_tables(env, "task_stop_holder"),
        added_replays=[_replay_tuple(env, f"k_stop_holder_{requester_target}")],
        added_outbox=[("moved_cancelled_8", "custody.moved")],
        added_former_holders=[("worker_1", 3, "cancelled")],
    )


def test_claim_stop_requested_claimed_racing_claimant_preserves_active_holder(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_stop_racer",
        state=STATE_CLAIMED,
        progress_state="accepted",
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        custody_window=DEFAULT_WINDOW,
        custody_token=2,
        custody_sequence=5,
        stop_requested_at=NOW - timedelta(seconds=5),
    )
    b_row, b_side = _row_snapshot(env, "task_stop_racer"), _side_tables(env, "task_stop_racer")

    res = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_stop_racer",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_stop_racer"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert res.decision == "claimed_elsewhere"
    assert res.reason == "stop_requested"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_stop_racer"),
        {"custody_sequence": 6},
        b_side,
        _side_tables(env, "task_stop_racer"),
        added_replays=[_replay_tuple(env, "k_stop_racer")],
        added_outbox=[("moved_cancelled_6", "custody.moved")],
    )


def test_claim_handed_back_prior_holder_rejected_and_replacement_confirmed_with_pending_withdrawals(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_hb_claim",
        state=STATE_HANDED_BACK,
        prior_holder_agent_id="worker_1",
        custody_token=1,
        custody_sequence=3,
        pending_withdrawal_ids=("aw_b", "aw_a"),
    )

    # Prior holder delayed claim rejected -> only custody_sequence changes, withdrawals untouched
    b_row, b_side = _row_snapshot(env, "task_hb_claim"), _side_tables(env, "task_hb_claim")
    rejected = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_hb_claim",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_hb_prior"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert rejected.decision == "claimed_elsewhere"
    assert rejected.reason == "handed_back_by_claimant"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_hb_claim"),
        {"custody_sequence": 4},
        b_side,
        _side_tables(env, "task_hb_claim"),
        added_replays=[_replay_tuple(env, "k_hb_prior")],
        added_outbox=[("moved_claimed_elsewhere_4", "custody.moved")],
    )

    # Replacement worker claims -> records former holder, bumps token, drains pending withdrawals + extra outbox
    b_row, b_side = _row_snapshot(env, "task_hb_claim"), _side_tables(env, "task_hb_claim")
    confirmed = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_hb_claim",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_hb_repl"),
        build_confirmed_outbox=lambda r: _outbox_spec(
            env, f"conf_{r.custody_token}_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id
        ),
        build_confirmed_extra_outbox=lambda r: [
            _outbox_spec(env, f"extra_{r.custody_token}", "extra.msg", task_id=r.task_id)
        ],
        build_pending_withdrawal_outbox=lambda r, ids: [
            _outbox_spec(env, f"pw_{req_id}", "access.withdraw", task_id=r.task_id) for req_id in ids
        ],
    )
    assert confirmed.decision == "confirmed"
    assert [e.message_id for e in confirmed.extra_outbox_entries] == ["extra_2", "pw_aw_a", "pw_aw_b"]
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_hb_claim"),
        {
            "state": STATE_CLAIMED,
            "progress_state": "accepted",
            "holder_agent_id": "worker_2",
            "holder_runtime_id": "rt_2",
            "holder_agent_type": "coder",
            "custody_token": 2,
            "custody_sequence": 5,
            "access_list_sequence": 1,
            "custody_window_json": DEFAULT_WINDOW_JSON,
            "claimed_at": NOW_ISO,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_hb_claim"),
        added_replays=[_replay_tuple(env, "k_hb_repl")],
        added_outbox=[
            ("conf_2_5", "custody.confirmed"),
            ("extra_2", "extra.msg"),
            ("pw_aw_a", "access.withdraw"),
            ("pw_aw_b", "access.withdraw"),
        ],
        added_former_holders=[("worker_1", 1, "handed_back")],
        pending_withdrawals_after=[],
    )

    # Handed-back claim when custody_token == 0 -> NO former_holder row recorded (C07)
    _seed_task_row(
        env,
        task_id="task_hb_tok0",
        state=STATE_HANDED_BACK,
        prior_holder_agent_id="worker_1",
        custody_token=0,
        custody_sequence=2,
    )
    b_row, b_side = _row_snapshot(env, "task_hb_tok0"), _side_tables(env, "task_hb_tok0")
    res_tok0 = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_hb_tok0",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_hb_tok0"),
    )
    assert res_tok0.decision == "confirmed"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_hb_tok0"),
        {
            "state": STATE_CLAIMED,
            "progress_state": "accepted",
            "holder_agent_id": "worker_2",
            "holder_runtime_id": "rt_2",
            "holder_agent_type": "coder",
            "custody_token": 1,
            "custody_sequence": 3,
            "access_list_sequence": 1,
            "custody_window_json": DEFAULT_WINDOW_JSON,
            "claimed_at": NOW_ISO,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_hb_tok0"),
        added_replays=[_replay_tuple(env, "k_hb_tok0")],
        added_former_holders=[],
    )


def test_claim_already_holder_view_unchanged_changed_target_bypass_and_racing_loser(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_claimed",
        state=STATE_CLAIMED,
        progress_state="accepted",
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

    # Same holder, unchanged metadata -> only custody_sequence + access_list_sequence change
    b_row, b_side = _row_snapshot(env, "task_claimed"), _side_tables(env, "task_claimed")
    same_unchanged = env.repo.process_claim(
        team_id=env.team_id,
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
        replay_admission=_replay(env, "k_same_1"),
        build_confirmed_outbox=lambda r: _outbox_spec(
            env, f"conf_same_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id
        ),
    )
    assert same_unchanged.decision == "already_holder"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_claimed"),
        {"custody_sequence": 6, "access_list_sequence": 3},
        b_side,
        _side_tables(env, "task_claimed"),
        added_replays=[_replay_tuple(env, "k_same_1")],
        added_outbox=[("conf_same_6", "custody.confirmed")],
    )

    # C08(c): Current holder whose agent type no longer matches target STILL bypasses _claimant_matches_target
    b_row, b_side = _row_snapshot(env, "task_claimed"), _side_tables(env, "task_claimed")
    bypass = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_claimed",
        claimant_agent_id="worker_1",
        claimant_runtime_id="rt_1",
        claimant_agent_type="different_type",
        claimant_session_id="sess_2",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"different_type"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_same_bypass"),
        build_confirmed_outbox=lambda r: _outbox_spec(
            env, f"conf_same_{r.custody_sequence}", "custody.confirmed", task_id=r.task_id
        ),
    )
    assert bypass.decision == "already_holder"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_claimed"),
        {
            "holder_agent_type": "different_type",
            "holder_session_id": "sess_2",
            "custody_sequence": 7,
            "access_list_sequence": 4,
            "team_view_sequence": 4,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_claimed"),
        added_replays=[_replay_tuple(env, "k_same_bypass")],
        added_outbox=[("conf_same_7", "custody.confirmed")],
    )

    # Racing loser -> ONLY custody_sequence changes, zero former holders
    b_row, b_side = _row_snapshot(env, "task_claimed"), _side_tables(env, "task_claimed")
    loser = env.repo.process_claim(
        team_id=env.team_id,
        task_id="task_claimed",
        claimant_agent_id="worker_2",
        claimant_runtime_id="rt_2",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        custody_window=DEFAULT_WINDOW,
        now=NOW,
        replay_admission=_replay(env, "k_loser"),
        build_moved_outbox=lambda r, reason: _outbox_spec(
            env, f"moved_{reason}_{r.custody_sequence}", "custody.moved", task_id=r.task_id
        ),
    )
    assert loser.decision == "claimed_elsewhere"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_claimed"),
        {"custody_sequence": 8},
        b_side,
        _side_tables(env, "task_claimed"),
        added_replays=[_replay_tuple(env, "k_loser")],
        added_outbox=[("moved_claimed_elsewhere_8", "custody.moved")],
    )


# ---------------------------------------------------------------------------
# 2. record_task_handback_copy characterization matrix
# ---------------------------------------------------------------------------


def test_handback_missing_seed_idempotent_duplicate_and_prelock_replay(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env

    # Missing without seed -> task_unknown, zero changes
    b_side = _side_tables(env, "missing_hb")
    missing = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="missing_hb",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay(env, "k_hb_missing", kind="task.handback"),
    )
    assert missing.applied is False
    assert missing.refusal_code == "task_unknown"
    _assert_delta(None, _row_snapshot(env, "missing_hb"), {}, b_side, _side_tables(env, "missing_hb"))

    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_1",
        target_id="coder",
        origin="schedule_run",
        person_ref="pref_1",
        created_at=NOW - timedelta(minutes=1),
    )
    # Seed with invalid token != 1 -> stale_custody, zero changes
    bad_seed = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=2,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay(env, "k_hb_bad_seed", kind="task.handback"),
    )
    assert bad_seed.applied is False
    assert bad_seed.refusal_code == "stale_custody"
    _assert_delta(None, _row_snapshot(env, "sched_task_1"), {}, b_side, _side_tables(env, "sched_task_1"))

    # Valid seed -> inserts STATE_HANDED_BACK row and records replay
    ok_seed = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay(env, "k_hb_seed_1", kind="task.handback"),
    )
    assert ok_seed.applied is True
    assert ok_seed.replay_status is ReplayStatus.NEW
    seeded_snap = _row_snapshot(env, "sched_task_1")
    assert seeded_snap is not None
    assert seeded_snap["state"] == STATE_HANDED_BACK
    assert seeded_snap["requester_id"] == SCHEDULE_OCCURRENCE_REQUESTER
    assert seeded_snap["prior_holder_agent_id"] == "worker_1"
    assert seeded_snap["last_handback_id"] == "hb_1"
    assert seeded_snap["custody_token"] == 1
    assert seeded_snap["custody_sequence"] == 1
    assert seeded_snap["team_view_sequence"] == 1
    assert seeded_snap["team_view_dirty"] == 1
    assert _side_tables(env, "sched_task_1")["replay"] == [_replay_tuple(env, "k_hb_seed_1")]

    # Retried handback with NEW replay key -> idempotent duplicate (records replay, forces DUPLICATE, no row change)
    b_row, b_side = _row_snapshot(env, "sched_task_1"), _side_tables(env, "sched_task_1")
    dup_hb = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_1",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay(env, "k_hb_seed_2", kind="task.handback"),
    )
    assert dup_hb.applied is False
    assert dup_hb.refusal_code is None
    assert dup_hb.replay_status is ReplayStatus.DUPLICATE
    _assert_delta(
        b_row,
        _row_snapshot(env, "sched_task_1"),
        {},
        b_side,
        _side_tables(env, "sched_task_1"),
        added_replays=[_replay_tuple(env, "k_hb_seed_2")],
    )

    # Pre-lock _existing_replay_status DUPLICATE and CONFLICT -> zero row/side-table change
    b_row, b_side = _row_snapshot(env, "sched_task_1"), _side_tables(env, "sched_task_1")
    pre_dup = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay(env, "k_hb_seed_1", "digest_a", kind="task.handback"),
    )
    assert pre_dup.applied is False and pre_dup.replay_status is ReplayStatus.DUPLICATE
    _assert_delta(b_row, _row_snapshot(env, "sched_task_1"), {}, b_side, _side_tables(env, "sched_task_1"))

    pre_conflict = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_task_1",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay(env, "k_hb_seed_1", "digest_CONFLICT", kind="task.handback"),
    )
    assert pre_conflict.applied is False and pre_conflict.replay_status is ReplayStatus.CONFLICT
    _assert_delta(b_row, _row_snapshot(env, "sched_task_1"), {}, b_side, _side_tables(env, "sched_task_1"))


def test_handback_seed_race_on_conflict_re_locks_and_returns_idempotent_duplicate(
    custody_env: CustodyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C08(a) / C03: ON CONFLICT DO NOTHING (rowcount 0) re-locks and re-evaluates to C59(4) duplicate."""
    env = custody_env
    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_race",
        target_id="coder",
        origin="schedule_run",
        person_ref="pref_1",
        created_at=NOW - timedelta(minutes=1),
    )
    orig_select_one = env.repo._select_one
    calls = {"count": 0}
    p = env.repo.dialect.bind

    def _racing_select_one(
        conn: Any, team_id: str, task_id: str, *, for_update: bool = False
    ) -> Optional[TeamTaskCustodyRecord]:
        if for_update and task_id == "sched_race_task" and calls["count"] == 0:
            calls["count"] += 1
            # Simulate a competing writer committing the seeded row before our INSERT ... ON CONFLICT
            seeded_created = seed.created_at.isoformat()
            conn.execute(
                f"""INSERT INTO {TEAM_CUSTODY_TABLE} (
                        team_id, task_id, root_task_id, parent_task_id, request_id, task_number,
                        origin, requester_id, requester_target, target_kind, target_id,
                        dispatch_message_id, state, progress_state,
                        holder_agent_id, holder_runtime_id, holder_agent_type, holder_session_id,
                        prior_holder_agent_id, last_handback_id, stop_requested_at,
                        custody_token, custody_sequence, custody_window_json, authority_token_json,
                        person_ref, schedule_id, objective_id, delivery_ref, conversation_id,
                        team_view_sequence, team_view_dirty, team_view_delete_after,
                        copy_expires_at, created_at, claimed_at, updated_at, ended_at
                    ) VALUES ({", ".join([p] * 38)})""",
                (
                    env.team_id, "sched_race_task", "sched_race_task", None, "sched_race_task", 1,
                    seed.origin, SCHEDULE_OCCURRENCE_REQUESTER, "edge", "pool", seed.target_id,
                    "sched_handback_sched_race_task", STATE_HANDED_BACK, "not_started",
                    None, None, None, None,
                    "worker_1", "hb_race", None,
                    1, 1, None, None,
                    seed.person_ref, seed.schedule_id, None, None, None,
                    1, 1, None, None, seeded_created, seeded_created, NOW_ISO, None,
                ),
            )
            return None
        return orig_select_one(conn, team_id, task_id, for_update=for_update)

    monkeypatch.setattr(env.repo, "_select_one", _racing_select_one)
    res = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_race_task",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_race",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay(env, "k_seed_race", kind="task.handback"),
    )
    assert calls["count"] == 1
    assert res.applied is False
    assert res.refusal_code is None
    assert res.replay_status is ReplayStatus.DUPLICATE
    assert res.record is not None and res.record.state == STATE_HANDED_BACK
    assert _side_tables(env, "sched_race_task")["replay"] == [_replay_tuple(env, "k_seed_race")]


@pytest.mark.parametrize(
    ("existing_digest", "expected_status"),
    [("digest_a", ReplayStatus.DUPLICATE), ("digest_OTHER", ReplayStatus.CONFLICT)],
)
def test_handback_post_lock_record_replay_duplicate_and_conflict_commit_without_mutation(
    custody_env: CustodyEnv,
    monkeypatch: pytest.MonkeyPatch,
    existing_digest: str,
    expected_status: ReplayStatus,
) -> None:
    """C08(d): Post-lock record_replay returning DUPLICATE/CONFLICT after validation commits with zero row change."""
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_post_replay",
        state=STATE_CLAIMED,
        progress_state="accepted",
        holder_agent_id="worker_1",
        custody_token=1,
    )
    b_row, b_side = _row_snapshot(env, "task_post_replay"), _side_tables(env, "task_post_replay")
    orig_select_one = env.repo._select_one
    competing = _replay(env, "k_post_race", existing_digest, kind="task.handback")
    injected = {"done": False}

    def _inject_replay_on_lock(
        conn: Any, team_id: str, task_id: str, *, for_update: bool = False
    ) -> Optional[TeamTaskCustodyRecord]:
        row = orig_select_one(conn, team_id, task_id, for_update=for_update)
        if for_update and not injected["done"]:
            injected["done"] = True
            record_replay(conn, env.repo.dialect, competing)
        return row

    monkeypatch.setattr(env.repo, "_select_one", _inject_replay_on_lock)
    res = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_post_replay",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay(env, "k_post_race", "digest_a", kind="task.handback"),
    )
    assert res.applied is False
    assert res.refusal_code is None
    assert res.replay_status is expected_status
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_post_replay"),
        {},
        b_side,
        _side_tables(env, "task_post_replay"),
        added_replays=[_replay_tuple(env, "k_post_race", existing_digest)],
    )


@pytest.mark.parametrize(
    ("terminal_state", "row_token", "hb_token", "expect_refusal"),
    [
        (STATE_CANCELLED, 2, 2, None),
        (STATE_WITHDRAWN, 2, 2, None),
        (STATE_CANCELLED, 0, 99, None),  # C08(f): custody_token == 0 bypass
        (STATE_CANCELLED, 2, 1, "task_closed"),  # C08(f): mismatched token -> task_closed
        (STATE_COMPLETED, 2, 2, "task_closed"),
    ],
)
def test_handback_terminal_compensating_and_refusal_cases(
    custody_env: CustodyEnv,
    terminal_state: str,
    row_token: int,
    hb_token: int,
    expect_refusal: Optional[str],
) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_comp_hb",
        state=terminal_state,
        prior_holder_agent_id="worker_1",
        custody_token=row_token,
    )
    b_row, b_side = _row_snapshot(env, "task_comp_hb"), _side_tables(env, "task_comp_hb")
    replay_key = f"k_comp_{terminal_state}_{row_token}_{hb_token}"

    res = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_comp_hb",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=hb_token,
        now=NOW,
        replay_admission=_replay(env, replay_key, kind="task.handback"),
    )
    assert res.applied is False
    assert res.refusal_code == expect_refusal
    expected_replays = [] if expect_refusal is not None else [_replay_tuple(env, replay_key)]
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_comp_hb"),
        {},
        b_side,
        _side_tables(env, "task_comp_hb"),
        added_replays=expected_replays,
    )


def test_handback_early_queued_with_and_without_sender_roles(custody_env: CustodyEnv) -> None:
    env = custody_env

    # With sender_roles: ineligible role rejected, eligible role accepted + C43 token + 1 + checkpoint kept
    _seed_task_row(
        env,
        task_id="task_early_q",
        state=STATE_QUEUED,
        target_kind="pool",
        target_id="coder",
        custody_token=0,
        from_checkpoint={"step": 2},
    )
    b_row, b_side = _row_snapshot(env, "task_early_q"), _side_tables(env, "task_early_q")
    bad_early = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_early_q",
        sender_agent_id="worker_wrong",
        disposition="not_started",
        handback_custody_token=None,
        sender_roles=frozenset({"worker_host"}),
        sender_agent_type="researcher",
        sender_agent_types=frozenset({"researcher"}),
        now=NOW,
        replay_admission=_replay(env, "k_early_bad", kind="task.handback"),
    )
    assert bad_early.applied is False and bad_early.refusal_code == "not_holder"
    _assert_delta(b_row, _row_snapshot(env, "task_early_q"), {}, b_side, _side_tables(env, "task_early_q"))

    ok_early = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_early_q",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=None,
        handback_id="hb_early",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_type="coder",
        sender_agent_types=frozenset({"coder"}),
        now=NOW,
        replay_admission=_replay(env, "k_early_ok", kind="task.handback"),
    )
    assert ok_early.applied is True
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_early_q"),
        {
            "state": STATE_HANDED_BACK,
            "prior_holder_agent_id": "worker_1",
            "last_handback_id": "hb_early",
            "custody_token": 1,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_early_q"),
        added_replays=[_replay_tuple(env, "k_early_ok")],
    )

    # C08(b): Empty sender_roles fallback: agent target must match sender; pool target accepts any sender
    _seed_task_row(env, task_id="task_early_agent", state=STATE_QUEUED, target_kind="agent", target_id="worker_a")
    b_row, b_side = _row_snapshot(env, "task_early_agent"), _side_tables(env, "task_early_agent")
    wrong_agent = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_early_agent",
        sender_agent_id="worker_b",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay(env, "k_early_agent_wrong", kind="task.handback"),
    )
    assert wrong_agent.applied is False and wrong_agent.refusal_code == "not_holder"
    _assert_delta(b_row, _row_snapshot(env, "task_early_agent"), {}, b_side, _side_tables(env, "task_early_agent"))

    right_agent = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_early_agent",
        sender_agent_id="worker_a",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay(env, "k_early_agent_ok", kind="task.handback"),
    )
    assert right_agent.applied is True
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_early_agent"),
        {
            "state": STATE_HANDED_BACK,
            "prior_holder_agent_id": "worker_a",
            "custody_token": 1,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_early_agent"),
        added_replays=[_replay_tuple(env, "k_early_agent_ok")],
    )

    _seed_task_row(env, task_id="task_early_pool_noroles", state=STATE_QUEUED, target_kind="pool", target_id="coder")
    b_row, b_side = _row_snapshot(env, "task_early_pool_noroles"), _side_tables(env, "task_early_pool_noroles")
    any_pool = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_early_pool_noroles",
        sender_agent_id="worker_any",
        disposition="not_started",
        handback_custody_token=None,
        now=NOW,
        replay_admission=_replay(env, "k_early_pool_noroles", kind="task.handback"),
    )
    assert any_pool.applied is True
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_early_pool_noroles"),
        {
            "state": STATE_HANDED_BACK,
            "prior_holder_agent_id": "worker_any",
            "custody_token": 1,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_early_pool_noroles"),
        added_replays=[_replay_tuple(env, "k_early_pool_noroles")],
    )


def test_handback_claimed_fencing_stop_edge_timeout_and_exact_column_deltas(
    custody_env: CustodyEnv,
) -> None:
    env = custody_env

    # 1. Fencing checks + partial handback clears holder/window/checkpoint, KEEPS authority_token_json (C07)
    _seed_task_row(
        env,
        task_id="task_fence",
        state=STATE_CLAIMED,
        progress_state="in_progress",
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        holder_session_id="sess_1",
        custody_window=DEFAULT_WINDOW,
        custody_token=2,
        from_checkpoint={"step": 3},
    )
    b_row, b_side = _row_snapshot(env, "task_fence"), _side_tables(env, "task_fence")
    for key, disp, tok in (
        ("k_omitted", "not_started", None),
        ("k_wrong_tok", "partial", 1),
    ):
        refused = env.repo.record_task_handback_copy(
            team_id=env.team_id,
            task_id="task_fence",
            sender_agent_id="worker_1",
            disposition=disp,
            handback_custody_token=tok,
            now=NOW,
            replay_admission=_replay(env, key, kind="task.handback"),
        )
        assert refused.applied is False and refused.refusal_code == "stale_custody"
        _assert_delta(b_row, _row_snapshot(env, "task_fence"), {}, b_side, _side_tables(env, "task_fence"))

    partial_ok = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_fence",
        sender_agent_id="worker_1",
        disposition="partial",
        handback_custody_token=2,
        handback_id="hb_partial",
        reason="lease_lost",
        now=NOW,
        replay_admission=_replay(env, "k_partial_ok", kind="task.handback"),
    )
    assert partial_ok.applied is True
    after_partial = _row_snapshot(env, "task_fence")
    assert after_partial is not None and after_partial["authority_token_json"] == DEFAULT_AUTH_JSON
    assert after_partial["team_view_delete_after"] is None
    _assert_delta(
        b_row,
        after_partial,
        {
            "state": STATE_HANDED_BACK,
            "progress_state": "not_started",
            "prior_holder_agent_id": "worker_1",
            "last_handback_id": "hb_partial",
            "holder_agent_id": None,
            "holder_runtime_id": None,
            "holder_agent_type": None,
            "holder_session_id": None,
            "custody_window_json": None,
            "from_checkpoint_json": None,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_fence"),
        added_replays=[_replay_tuple(env, "k_partial_ok")],
        added_former_holders=[("worker_1", 2, "lease_lost")],
    )

    # 2. stop_requested on STATE_CLAIMED -> STATE_WITHDRAWN, clears authority_token_json + deletes pending withdrawals
    _seed_task_row(
        env,
        task_id="task_hb_stop",
        state=STATE_CLAIMED,
        progress_state="accepted",
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        holder_session_id="sess_1",
        custody_window=DEFAULT_WINDOW,
        custody_token=1,
        stop_requested_at=NOW - timedelta(seconds=5),
        pending_withdrawal_ids=("aw_hb_1",),
    )
    b_row, b_side = _row_snapshot(env, "task_hb_stop"), _side_tables(env, "task_hb_stop")
    stopped_hb = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_hb_stop",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        now=NOW,
        replay_admission=_replay(env, "k_hb_stop", kind="task.handback"),
    )
    assert stopped_hb.applied is True
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_hb_stop"),
        {
            "state": STATE_WITHDRAWN,
            "progress_state": "cancelled",
            "prior_holder_agent_id": "worker_1",
            "holder_agent_id": None,
            "holder_runtime_id": None,
            "holder_agent_type": None,
            "holder_session_id": None,
            "custody_window_json": None,
            "authority_token_json": None,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
            "team_view_delete_after": NOW_ISO,
            "ended_at": NOW_ISO,
        },
        b_side,
        _side_tables(env, "task_hb_stop"),
        added_replays=[_replay_tuple(env, "k_hb_stop")],
        added_former_holders=[("worker_1", 1, "handback")],
        pending_withdrawals_after=[],
    )

    # 3. Edge-bound named-agent confirmation timeout -> STATE_FAILED, team_view_delete_after == NOW (not 7d TTL), outbox emitted
    _seed_task_row(
        env,
        task_id="task_edge_to",
        state=STATE_CLAIMED,
        progress_state="accepted",
        requester_target="edge",
        target_kind="agent",
        target_id="lead_1",
        parent_task_id=None,
        holder_agent_id="lead_1",
        holder_runtime_id="rt_lead",
        holder_agent_type="team_architect",
        holder_session_id="sess_lead",
        custody_window=DEFAULT_WINDOW,
        custody_token=1,
    )
    b_row, b_side = _row_snapshot(env, "task_edge_to"), _side_tables(env, "task_edge_to")
    edge_fail = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="task_edge_to",
        sender_agent_id="lead_1",
        disposition="not_started",
        handback_custody_token=None,
        reason="custody_confirmation_timeout",
        now=NOW,
        replay_admission=_replay(env, "k_edge_to", kind="task.handback"),
        build_edge_failure_outbox=lambda r: _outbox_spec(
            env, f"edge_fail_{r.task_id}", "task.result", task_id=r.task_id
        ),
    )
    assert edge_fail.applied is True
    assert edge_fail.outbox_entry is not None and edge_fail.outbox_entry.message_id == "edge_fail_task_edge_to"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_edge_to"),
        {
            "state": STATE_FAILED,
            "progress_state": "failed",
            "prior_holder_agent_id": "lead_1",
            "holder_agent_id": None,
            "holder_runtime_id": None,
            "holder_agent_type": None,
            "holder_session_id": None,
            "custody_window_json": None,
            "authority_token_json": None,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
            "team_view_delete_after": NOW_ISO,
            "ended_at": NOW_ISO,
        },
        b_side,
        _side_tables(env, "task_edge_to"),
        added_replays=[_replay_tuple(env, "k_edge_to")],
        added_outbox=[("edge_fail_task_edge_to", "task.result")],
        added_former_holders=[("lead_1", 1, "custody_confirmation_timeout")],
    )


# ---------------------------------------------------------------------------
# 3. decide_custody_reassign characterization matrix & guard precedence
# ---------------------------------------------------------------------------


def test_reassign_agent_same_holder_pool_and_no_holder_edge_cases(custody_env: CustodyEnv) -> None:
    env = custody_env
    _seed_task_row(
        env,
        task_id="task_re",
        state=STATE_CLAIMED,
        progress_state="in_progress",
        holder_agent_id="worker_1",
        holder_runtime_id="rt_1",
        holder_agent_type="coder",
        holder_session_id="sess_1",
        custody_window=DEFAULT_WINDOW,
        custody_token=2,
        custody_sequence=10,
    )

    # 1. Agent reassignment to DIFFERENT holder with checkpoint: build_moved_outbox receives PRE-UPDATE row (C08e)
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    moved_seen: list[tuple[str, str, int, int]] = []

    def _build_moved(old_row: TeamTaskCustodyRecord, old_holder: str, old_tok: int, mseq: int) -> NewDurableOutboxEntry:
        assert old_row.state == STATE_CLAIMED
        assert old_row.custody_token == old_tok == 2
        assert old_row.holder_agent_id == old_holder == "worker_1"
        moved_seen.append((old_row.state, old_holder, old_tok, mseq))
        return _outbox_spec(env, f"re_moved_{mseq}", "custody.moved", task_id=old_row.task_id)

    res_agent = env.repo.decide_custody_reassign(
        team_id=env.team_id,
        task_id="task_re",
        seen_custody_token=2,
        target_kind="agent",
        target_id="worker_2",
        new_holder_runtime_id="rt_2",
        new_holder_agent_type="coder",
        new_holder_session_id="sess_2",
        new_custody_window=DEFAULT_WINDOW,
        now=NOW,
        command_outcome=_command_outcome(env, "rk_agent_ok"),
        from_checkpoint={"checkpoint_id": "cp_1"},
        expected_custody_sequence=10,
        build_moved_outbox=_build_moved,
        build_confirmed_outbox=lambda upd: _outbox_spec(
            env, f"re_conf_{upd.custody_sequence}", "custody.confirmed", task_id=upd.task_id
        ),
        build_checkpoint_steer_outbox=lambda upd: _outbox_spec(
            env, f"re_cp_{upd.custody_token}", "task.steer", task_id=upd.task_id
        ),
    )
    assert res_agent.reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_2"}
    assert moved_seen == [(STATE_CLAIMED, "worker_1", 2, 11)]
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_re"),
        {
            "progress_state": "accepted",
            "target_kind": "agent",
            "target_id": "worker_2",
            "prior_holder_agent_id": "worker_1",
            "holder_agent_id": "worker_2",
            "holder_runtime_id": "rt_2",
            "holder_session_id": "sess_2",
            "custody_token": 3,
            "custody_sequence": 12,
            "access_list_sequence": 1,
            "from_checkpoint_json": '{"checkpoint_id":"cp_1"}',
            "claimed_at": NOW_ISO,
            "team_view_sequence": 2,
            "team_view_dirty": 1,
        },
        b_side,
        _side_tables(env, "task_re"),
        added_outbox=[
            ("re_conf_12", "custody.confirmed"),
            ("re_cp_3", "task.steer"),
            ("re_moved_11", "custody.moved"),
        ],
        added_former_holders=[("worker_1", 2, "reassigned")],
    )

    # Idempotent CommandOutcome replay -> raises OutcomeAlreadyStored with zero mutation
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    with pytest.raises(OutcomeAlreadyStored) as exc_stored:
        env.repo.decide_custody_reassign(
            team_id=env.team_id,
            task_id="task_re",
            seen_custody_token=2,
            target_kind="agent",
            target_id="worker_2",
            new_holder_runtime_id="rt_2",
            new_holder_agent_type="coder",
            new_holder_session_id="sess_2",
            new_custody_window=DEFAULT_WINDOW,
            now=NOW,
            command_outcome=_command_outcome(env, "rk_agent_ok"),
        )
    assert exc_stored.value.reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_2"}
    _assert_delta(b_row, _row_snapshot(env, "task_re"), {}, b_side, _side_tables(env, "task_re"))

    # 2. Same holder + from_checkpoint=None clears from_checkpoint_json, no moved outbox, no former holder (C07, C08e)
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    res_same = env.repo.decide_custody_reassign(
        team_id=env.team_id,
        task_id="task_re",
        seen_custody_token=3,
        target_kind="agent",
        target_id="worker_2",
        new_holder_runtime_id="rt_2b",
        new_holder_agent_type="coder",
        new_holder_session_id="sess_2b",
        new_custody_window=DEFAULT_WINDOW,
        now=NOW,
        command_outcome=_command_outcome(env, "rk_same_holder"),
        from_checkpoint=None,
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: _outbox_spec(
            env, "should_not_emit", "custody.moved"
        ),
        build_confirmed_outbox=lambda upd: _outbox_spec(
            env, f"re_same_conf_{upd.custody_sequence}", "custody.confirmed", task_id=upd.task_id
        ),
    )
    assert res_same.reply == {"outcome": "ok", "custody_token": 4, "holder": "worker_2"}
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_re"),
        {
            "prior_holder_agent_id": "worker_2",
            "holder_runtime_id": "rt_2b",
            "holder_session_id": "sess_2b",
            "custody_token": 4,
            "custody_sequence": 13,
            "access_list_sequence": 2,
            "from_checkpoint_json": None,
            "team_view_sequence": 3,
        },
        b_side,
        _side_tables(env, "task_re"),
        added_outbox=[("re_same_conf_13", "custody.confirmed")],
        added_former_holders=[],
    )

    # 3. Pool reassignment from claimed -> STATE_HANDED_BACK, former holder recorded, moved outbox emitted
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    res_pool = env.repo.decide_custody_reassign(
        team_id=env.team_id,
        task_id="task_re",
        seen_custody_token=4,
        target_kind="pool",
        target_id="coder",
        new_holder_runtime_id=None,
        new_holder_agent_type=None,
        new_holder_session_id=None,
        new_custody_window=None,
        now=NOW,
        command_outcome=_command_outcome(env, "rk_pool_ok"),
        from_checkpoint={"checkpoint_id": "cp_pool"},
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: _outbox_spec(
            env, f"re_pool_moved_{mseq}", "custody.moved", task_id=old_row.task_id
        ),
    )
    assert res_pool.reply == {"outcome": "ok", "custody_token": 5}
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_re"),
        {
            "state": STATE_HANDED_BACK,
            "progress_state": "not_started",
            "target_kind": "pool",
            "target_id": "coder",
            "holder_agent_id": None,
            "holder_runtime_id": None,
            "holder_agent_type": None,
            "holder_session_id": None,
            "custody_token": 5,
            "custody_sequence": 14,
            "custody_window_json": None,
            "from_checkpoint_json": '{"checkpoint_id":"cp_pool"}',
            "team_view_sequence": 4,
        },
        b_side,
        _side_tables(env, "task_re"),
        added_outbox=[("re_pool_moved_14", "custody.moved")],
        added_former_holders=[("worker_2", 4, "reassigned")],
    )

    # 4. C08(e): Pool reassignment of HANDED_BACK row with NO old holder -> no moved outbox, no former holder, COALESCE keeps prior_holder
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    res_pool_no_holder = env.repo.decide_custody_reassign(
        team_id=env.team_id,
        task_id="task_re",
        seen_custody_token=5,
        target_kind="pool",
        target_id="reviewer",
        new_holder_runtime_id=None,
        new_holder_agent_type=None,
        new_holder_session_id=None,
        new_custody_window=None,
        now=NOW,
        command_outcome=_command_outcome(env, "rk_pool_no_holder"),
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: _outbox_spec(
            env, "should_not_emit_pool", "custody.moved"
        ),
    )
    assert res_pool_no_holder.reply == {"outcome": "ok", "custody_token": 6}
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_re"),
        {
            "target_id": "reviewer",
            "custody_token": 6,
            "custody_sequence": 15,
            "from_checkpoint_json": None,
            "team_view_sequence": 5,
        },
        b_side,
        _side_tables(env, "task_re"),
        added_outbox=[],
        added_former_holders=[],
    )

    # 5. C08(e): Agent reassignment of HANDED_BACK row with NO holder -> needs_moved=False, COALESCE keeps prior_holder_agent_id, no moved outbox
    b_row, b_side = _row_snapshot(env, "task_re"), _side_tables(env, "task_re")
    res_agent_from_hb = env.repo.decide_custody_reassign(
        team_id=env.team_id,
        task_id="task_re",
        seen_custody_token=6,
        target_kind="agent",
        target_id="worker_3",
        new_holder_runtime_id="rt_3",
        new_holder_agent_type="reviewer",
        new_holder_session_id="sess_3",
        new_custody_window=DEFAULT_WINDOW,
        now=NOW,
        command_outcome=_command_outcome(env, "rk_agent_from_hb"),
        build_moved_outbox=lambda old_row, old_holder, old_tok, mseq: _outbox_spec(
            env, "should_not_emit_hb_agent", "custody.moved"
        ),
        build_confirmed_outbox=lambda upd: _outbox_spec(
            env, f"re_hb_conf_{upd.custody_sequence}", "custody.confirmed", task_id=upd.task_id
        ),
    )
    assert res_agent_from_hb.reply == {"outcome": "ok", "custody_token": 7, "holder": "worker_3"}
    assert res_agent_from_hb.record.prior_holder_agent_id == "worker_2"
    _assert_delta(
        b_row,
        _row_snapshot(env, "task_re"),
        {
            "state": STATE_CLAIMED,
            "progress_state": "accepted",
            "target_kind": "agent",
            "target_id": "worker_3",
            "holder_agent_id": "worker_3",
            "holder_runtime_id": "rt_3",
            "holder_agent_type": "reviewer",
            "holder_session_id": "sess_3",
            "custody_token": 7,
            "custody_sequence": 16,
            "access_list_sequence": 3,
            "custody_window_json": DEFAULT_WINDOW_JSON,
            "team_view_sequence": 6,
        },
        b_side,
        _side_tables(env, "task_re"),
        added_outbox=[("re_hb_conf_16", "custody.confirmed")],
        added_former_holders=[],
    )


@pytest.mark.parametrize(
    ("case_id", "seed_kwargs", "call_kwargs", "expected_exc_type", "expected_outcome", "msg_substr"),
    [
        (
            "missing_beats_everything",
            None,
            {"seen_custody_token": 0, "require_claimed_state": True},
            CustodyDecideRefused,
            "not_found",
            "was not found",
        ),
        (
            "terminal_beats_unclaimed_token0",
            {"state": STATE_COMPLETED, "custody_token": 0},
            {"seen_custody_token": 99, "require_claimed_state": True},
            CustodyDecideRefused,
            "request_closed",
            "already closed",
        ),
        (
            "stop_requested_beats_stale_token_and_seq",
            {
                "state": STATE_CLAIMED,
                "holder_agent_id": "worker_1",
                "custody_token": 2,
                "custody_sequence": 10,
                "stop_requested_at": NOW - timedelta(seconds=5),
            },
            {"seen_custody_token": 1, "expected_custody_sequence": 9},
            CustodyDecideRefused,
            "request_closed",
            "already closed or stopping",
        ),
        (
            "unclaimed_token0_beats_require_claimed_and_stale",
            {"state": STATE_QUEUED, "custody_token": 0},
            {"seen_custody_token": 5, "require_claimed_state": True, "expected_holder_agent_type": "coder"},
            CustodyDecideRefused,
            "not_allowed",
            "has not been claimed",
        ),
        (
            "require_claimed_beats_type_mismatch_and_stale",
            {"state": STATE_HANDED_BACK, "custody_token": 2, "holder_agent_type": None},
            {"seen_custody_token": 1, "require_claimed_state": True, "expected_holder_agent_type": "coder"},
            CustodyDecideRefused,
            "not_allowed",
            "Self-takeover requires an active claimed task",
        ),
        (
            "type_mismatch_beats_stale_token",
            {"state": STATE_CLAIMED, "holder_agent_id": "worker_1", "holder_agent_type": "coder", "custody_token": 2},
            {"seen_custody_token": 1, "expected_holder_agent_type": "researcher", "expected_custody_sequence": 99},
            CustodyDecideRefused,
            "not_allowed",
            "matching agent type",
        ),
        (
            "stale_token_beats_changed_sequence",
            {"state": STATE_CLAIMED, "holder_agent_id": "worker_1", "custody_token": 2, "custody_sequence": 10},
            {"seen_custody_token": 1, "expected_custody_sequence": 9},
            CustodyDecideRefused,
            "stale_custody",
            "does not match current 2",
        ),
        (
            "changed_sequence_raises_custody_sequence_changed",
            {"state": STATE_CLAIMED, "holder_agent_id": "worker_1", "custody_token": 2, "custody_sequence": 10},
            {"seen_custody_token": 2, "expected_custody_sequence": 9},
            CustodySequenceChanged,
            None,
            "10",
        ),
    ],
)
def test_reassign_guard_precedence(
    custody_env: CustodyEnv,
    case_id: str,
    seed_kwargs: Optional[dict[str, Any]],
    call_kwargs: dict[str, Any],
    expected_exc_type: type[Exception],
    expected_outcome: Optional[str],
    msg_substr: str,
) -> None:
    """C08(f): Pin exact guard evaluation precedence when multiple refusal conditions hold at once."""
    env = custody_env
    task_id = f"task_prec_{case_id}"
    if seed_kwargs is not None:
        _seed_task_row(env, task_id=task_id, **seed_kwargs)
    b_row, b_side = _row_snapshot(env, task_id), _side_tables(env, task_id)

    with pytest.raises(expected_exc_type) as exc_info:
        env.repo.decide_custody_reassign(
            team_id=env.team_id,
            task_id=task_id,
            target_kind="pool",
            target_id="coder",
            new_holder_runtime_id=None,
            new_holder_agent_type=None,
            new_holder_session_id=None,
            new_custody_window=None,
            now=NOW,
            command_outcome=_command_outcome(env, f"rk_prec_{case_id}"),
            **call_kwargs,
        )
    assert msg_substr in str(exc_info.value)
    if expected_outcome is not None:
        assert isinstance(exc_info.value, CustodyDecideRefused)
        assert exc_info.value.outcome == expected_outcome
    _assert_delta(b_row, _row_snapshot(env, task_id), {}, b_side, _side_tables(env, task_id))


def test_handback_seed_conflict_reselect_none_rolls_back_task_unknown(
    custody_env: CustodyEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: If ON CONFLICT DO NOTHING yields rowcount 0 and the re-lock returns None, refuse with task_unknown."""
    env = custody_env
    seed = ScheduleOccurrenceHandbackSeed(
        schedule_id="sched_vanish",
        target_id="coder",
        origin="schedule_run",
        person_ref="pref_1",
        created_at=NOW - timedelta(minutes=1),
    )
    orig_select_one = env.repo._select_one
    calls = {"for_update": 0}
    p = env.repo.dialect.bind

    def _vanishing_select_one(
        conn: Any, team_id: str, task_id: str, *, for_update: bool = False
    ) -> Optional[TeamTaskCustodyRecord]:
        if for_update and task_id == "sched_vanish_task":
            calls["for_update"] += 1
            if calls["for_update"] == 1:
                seeded_created = seed.created_at.isoformat()
                conn.execute(
                    f"""INSERT INTO {TEAM_CUSTODY_TABLE} (
                            team_id, task_id, root_task_id, parent_task_id, request_id, task_number,
                            origin, requester_id, requester_target, target_kind, target_id,
                            dispatch_message_id, state, progress_state,
                            holder_agent_id, holder_runtime_id, holder_agent_type, holder_session_id,
                            prior_holder_agent_id, last_handback_id, stop_requested_at,
                            custody_token, custody_sequence, custody_window_json, authority_token_json,
                            person_ref, schedule_id, objective_id, delivery_ref, conversation_id,
                            team_view_sequence, team_view_dirty, team_view_delete_after,
                            copy_expires_at, created_at, claimed_at, updated_at, ended_at
                        ) VALUES ({", ".join([p] * 38)})""",
                    (
                        env.team_id, "sched_vanish_task", "sched_vanish_task", None, "sched_vanish_task", 1,
                        seed.origin, SCHEDULE_OCCURRENCE_REQUESTER, "edge", "pool", seed.target_id,
                        "sched_handback_sched_vanish_task", STATE_HANDED_BACK, "not_started",
                        None, None, None, None,
                        "worker_1", "hb_vanish", None,
                        1, 1, None, None,
                        seed.person_ref, seed.schedule_id, None, None, None,
                        1, 1, None, None, seeded_created, seeded_created, NOW_ISO, None,
                    ),
                )
                return None
            # Simulate row gone on second for_update lookup
            return None
        return orig_select_one(conn, team_id, task_id, for_update=for_update)

    monkeypatch.setattr(env.repo, "_select_one", _vanishing_select_one)
    res = env.repo.record_task_handback_copy(
        team_id=env.team_id,
        task_id="sched_vanish_task",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        handback_id="hb_vanish",
        schedule_occurrence_seed=seed,
        now=NOW,
        replay_admission=_replay(env, "k_seed_vanish", kind="task.handback"),
    )
    assert calls["for_update"] == 2
    assert res.applied is False
    assert res.refusal_code == "task_unknown"
    assert res.record is None
    assert _side_tables(env, "sched_vanish_task")["replay"] == []


# ---------------------------------------------------------------------------
# 4. Pure state-machine exact transition-table tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeCustodyRow:
    """Minimal immutable row implementing ``CustodyRowView`` for pure FSM tests."""

    task_id: str = "task_pure"
    parent_task_id: Optional[str] = "root_1"
    requester_id: str = "lead_1"
    requester_target: str = "agent"
    target_kind: str = "pool"
    target_id: str = "coder"
    state: str = STATE_QUEUED
    progress_state: str = "not_started"
    holder_agent_id: Optional[str] = None
    holder_runtime_id: Optional[str] = None
    holder_agent_type: Optional[str] = None
    holder_session_id: Optional[str] = None
    prior_holder_agent_id: Optional[str] = None
    last_handback_id: Optional[str] = None
    custody_token: int = 0
    custody_sequence: int = 1
    custody_window_json: Optional[str] = None
    copy_expires_at: Optional[datetime] = None
    from_checkpoint_json: Optional[str] = None
    stop_requested: bool = False

    @property
    def is_terminal(self) -> bool:
        from storage.team_custody_fsm import TERMINAL_CUSTODY_STATES

        return self.state in TERMINAL_CUSTODY_STATES


def test_pure_fsm_claim_exact_transition_table() -> None:
    """C11: Pin exact claim transition outputs for all 10 states x stop x relation x expiry + window/token/edge variants."""
    from storage.team_custody_fsm import (
        ALL_CUSTODY_STATES,
        ClaimInput,
        FormerHolderDirective,
        decide_claim_transition,
    )

    def _expected_cell(
        state: str, stop_requested: bool, relation: str, expired: bool
    ) -> tuple[str, str, str, str, Optional[str], Optional[tuple[str, int, str]], int, bool, bool]:
        """Exact expected (decision, reason, update_kind, next_state, moved_reason, former_holder, token_delta, del_pw, deliver_pw)."""
        if state == STATE_EXPIRED_UNSENT:
            return ("withdrawn", "copy_expired_unsent", "bump_expired_unsent", STATE_EXPIRED_UNSENT, "withdrawn", None, 0, False, False)
        if state == STATE_QUEUED and expired:
            return ("withdrawn", "copy_expired_unsent", "expire_queued", STATE_EXPIRED_UNSENT, "withdrawn", None, 0, True, False)
        if state == STATE_WITHDRAWN:
            return ("withdrawn", "task_withdrawn", "bump_sequence_only", STATE_WITHDRAWN, "withdrawn", None, 0, False, False)
        if state == STATE_CANCELLED:
            return ("claimed_elsewhere", STATE_CANCELLED, "bump_sequence_only", STATE_CANCELLED, "cancelled", None, 0, False, False)
        if state in {STATE_COMPLETED, STATE_PARTIAL, STATE_FAILED, STATE_REJECTED}:
            return ("claimed_elsewhere", state, "bump_sequence_only", state, "claimed_elsewhere", None, 0, False, False)
        if stop_requested:
            if state in {STATE_QUEUED, STATE_HANDED_BACK}:
                return ("withdrawn", "stop_requested", "stop_withdraw_unclaimed", STATE_WITHDRAWN, "withdrawn", None, 0, True, False)
            if relation == "holder":
                return ("claimed_elsewhere", "holder_claim_retry_cancelled", "stop_cancel_holder_retry", STATE_CANCELLED, "cancelled", ("worker_a", 2, "cancelled"), 0, False, False)
            return ("claimed_elsewhere", "stop_requested", "bump_sequence_only", STATE_CLAIMED, "cancelled", None, 0, False, False)
        if state == STATE_HANDED_BACK:
            if relation == "prior_holder":
                return ("claimed_elsewhere", "handed_back_by_claimant", "bump_sequence_only", STATE_HANDED_BACK, "claimed_elsewhere", None, 0, False, False)
            return ("confirmed", "", "confirm_new_holder", STATE_CLAIMED, None, ("worker_b", 2, "handed_back"), 1, False, True)
        if state == STATE_QUEUED:
            return ("confirmed", "", "confirm_new_holder", STATE_CLAIMED, None, None, 1, False, True)
        # STATE_CLAIMED
        if relation == "holder":
            return ("already_holder", "", "refresh_holder_view", STATE_CLAIMED, None, None, 0, False, False)
        return ("claimed_elsewhere", "", "bump_sequence_only", STATE_CLAIMED, "claimed_elsewhere", None, 0, False, False)

    checked = 0
    for state in sorted(ALL_CUSTODY_STATES):
        for stop_requested in (False, True):
            for relation in ("holder", "prior_holder", "other"):
                for expired in (False, True):
                    if expired and state != STATE_QUEUED:
                        continue
                    holder = "worker_a" if state == STATE_CLAIMED else None
                    prior = "worker_b" if state in {STATE_HANDED_BACK, STATE_CANCELLED} else None
                    claimant = {"holder": "worker_a", "prior_holder": "worker_b", "other": "worker_c"}[relation]
                    row = _FakeCustodyRow(
                        state=state,
                        progress_state="accepted" if state == STATE_CLAIMED else "not_started",
                        holder_agent_id=holder,
                        holder_runtime_id="rt_a" if holder else None,
                        holder_agent_type="coder" if holder else None,
                        prior_holder_agent_id=prior,
                        custody_token=2 if state != STATE_QUEUED else 0,
                        custody_sequence=5,
                        custody_window_json=DEFAULT_WINDOW_JSON if holder else None,
                        copy_expires_at=(NOW - timedelta(seconds=60)) if expired else (NOW + timedelta(minutes=5)),
                        stop_requested=stop_requested,
                    )
                    inp = ClaimInput(
                        claimant_agent_id=claimant,
                        claimant_runtime_id="rt_c",
                        claimant_agent_type="coder",
                        claimant_roles=frozenset({"worker_host"}),
                        claimant_agent_types=frozenset({"coder"}),
                        claimant_session_role="worker",
                        claimant_session_id="sess_c",
                        custody_window_json=DEFAULT_WINDOW_JSON,
                        now_utc=NOW,
                    )
                    plan = decide_claim_transition(row, inp)
                    assert plan == decide_claim_transition(row, inp)  # determinism
                    exp = _expected_cell(state, stop_requested, relation, expired)
                    actual_former = (
                        (plan.former_holder.holder_agent_id, plan.former_holder.custody_token, plan.former_holder.lost_reason)
                        if isinstance(plan.former_holder, FormerHolderDirective)
                        else None
                    )
                    actual = (
                        plan.decision,
                        plan.reason,
                        plan.update_kind,
                        plan.next_state,
                        plan.moved_reason,
                        actual_former,
                        plan.next_custody_token - row.custody_token,
                        plan.delete_pending_access_withdrawals,
                        plan.deliver_pending_access_withdrawals,
                    )
                    assert actual == exp, f"Mismatch for {(state, stop_requested, relation, expired)}"
                    assert plan.next_custody_sequence == 6
                    assert plan.tx == "commit"
                    checked += 1
    assert checked == 66

    # C11 extra axes: refresh_holder_noop vs refresh_holder_view
    claimed_row = _FakeCustodyRow(
        state=STATE_CLAIMED,
        progress_state="accepted",
        holder_agent_id="worker_a",
        holder_runtime_id="rt_a",
        holder_agent_type="coder",
        holder_session_id="sess_a",
        custody_token=2,
        custody_sequence=5,
        custody_window_json=DEFAULT_WINDOW_JSON,
    )
    noop_plan = decide_claim_transition(
        claimed_row,
        ClaimInput(
            claimant_agent_id="worker_a",
            claimant_runtime_id="rt_a",
            claimant_agent_type="coder",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"coder"}),
            claimant_session_role="worker",
            claimant_session_id="sess_a",
            custody_window_json=DEFAULT_WINDOW_JSON,
            now_utc=NOW,
        ),
    )
    assert noop_plan.decision == "already_holder"
    assert noop_plan.update_kind == "refresh_holder_noop"
    assert noop_plan.outbox_kind == "confirmed"

    # C11 extra axes: handed_back with custody_token == 0 records NO former holder
    hb_tok0 = _FakeCustodyRow(state=STATE_HANDED_BACK, prior_holder_agent_id="worker_b", custody_token=0, custody_sequence=2)
    tok0_plan = decide_claim_transition(
        hb_tok0,
        ClaimInput(
            claimant_agent_id="worker_c",
            claimant_runtime_id="rt_c",
            claimant_agent_type="coder",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"coder"}),
            claimant_session_role="worker",
            claimant_session_id=None,
            custody_window_json=DEFAULT_WINDOW_JSON,
            now_utc=NOW,
        ),
    )
    assert tok0_plan.decision == "confirmed"
    assert tok0_plan.former_holder is None
    assert tok0_plan.next_custody_token == 1

    # C11 extra axes: stop_requested holder retry with requester_target == "edge" gets 7-day delete_after vs 0 for "agent"
    for req_target, exp_ttl in (("edge", EDGE_TERMINAL_VIEW_TTL_SECONDS), ("agent", 0)):
        stop_row = _FakeCustodyRow(
            state=STATE_CLAIMED,
            requester_target=req_target,
            holder_agent_id="worker_a",
            custody_token=3,
            custody_sequence=7,
            stop_requested=True,
        )
        stop_plan = decide_claim_transition(
            stop_row,
            ClaimInput(
                claimant_agent_id="worker_a",
                claimant_runtime_id="rt_a",
                claimant_agent_type="coder",
                claimant_roles=frozenset({"worker_host"}),
                claimant_agent_types=frozenset({"coder"}),
                claimant_session_role="worker",
                claimant_session_id=None,
                custody_window_json=DEFAULT_WINDOW_JSON,
                now_utc=NOW,
            ),
        )
        assert stop_plan.update_kind == "stop_cancel_holder_retry"
        assert stop_plan.team_view_delete_after == NOW + timedelta(seconds=exp_ttl)
        assert stop_plan.former_holder == FormerHolderDirective("worker_a", 3, "cancelled")


@pytest.mark.parametrize(
    ("row", "inp_overrides", "expected_decision"),
    [
        (None, {}, "missing"),
        (
            _FakeCustodyRow(target_kind="agent", target_id="lead_old", parent_task_id=None, requester_target="edge"),
            {"claimant_agent_id": "lead_new", "claimant_roles": frozenset({"lead_host"}), "claimant_session_role": "lead"},
            None,
        ),
        (
            _FakeCustodyRow(target_kind="agent", target_id="lead_old", parent_task_id="root_1", requester_target="edge"),
            {"claimant_agent_id": "lead_new", "claimant_roles": frozenset({"lead_host"}), "claimant_session_role": "lead"},
            "invalid_claimant",
        ),
        (
            _FakeCustodyRow(target_kind="agent", target_id="lead_old", parent_task_id=None, requester_target="agent"),
            {"claimant_agent_id": "lead_new", "claimant_roles": frozenset({"lead_host"}), "claimant_session_role": "lead"},
            "invalid_claimant",
        ),
        (
            _FakeCustodyRow(target_kind="pool", target_id="coder"),
            {"claimant_agent_type": "coder", "claimant_agent_types": frozenset({"coder"})},
            None,
        ),
        (
            _FakeCustodyRow(target_kind="pool", target_id="coder"),
            {"claimant_agent_type": "coder", "claimant_agent_types": frozenset()},
            "invalid_claimant",
        ),
        (
            _FakeCustodyRow(target_kind="unknown", target_id="x"),
            {"claimant_agent_id": "x"},
            "invalid_claimant",
        ),
        (
            _FakeCustodyRow(state=STATE_CLAIMED, holder_agent_id="worker_1", target_kind="pool", target_id="coder"),
            {"claimant_agent_id": "worker_1", "claimant_agent_type": "other", "claimant_agent_types": frozenset()},
            None,
        ),
    ],
)
def test_pure_fsm_validate_claim_admission_table(
    row: Optional[_FakeCustodyRow],
    inp_overrides: dict[str, Any],
    expected_decision: Optional[str],
) -> None:
    from storage.team_custody_fsm import ClaimInput, validate_claim_admission

    base: dict[str, Any] = {
        "claimant_agent_id": "worker_1",
        "claimant_runtime_id": "rt_1",
        "claimant_agent_type": "coder",
        "claimant_roles": frozenset({"worker_host"}),
        "claimant_agent_types": frozenset({"coder"}),
        "claimant_session_role": "worker",
        "claimant_session_id": None,
        "custody_window_json": DEFAULT_WINDOW_JSON,
        "now_utc": NOW,
    }
    base.update(inp_overrides)
    res = validate_claim_admission(row, ClaimInput(**base))
    if expected_decision is None:
        assert res is None
    else:
        assert res is not None
        assert res.decision == expected_decision
        assert res.tx == "rollback"
        assert res.replay == "none"


def test_pure_fsm_handback_exact_transition_table() -> None:
    """C11: Pin exact handback transition outputs across all 10 states x stop x sender relation x handback_id x disposition x token + seed/edge cases."""
    from storage.team_custody_fsm import (
        ALL_CUSTODY_STATES,
        FormerHolderDirective,
        HandbackInput,
        decide_handback_transition,
    )

    def _expected_hb(
        state: str,
        stop_requested: bool,
        sender_rel: str,
        hb_id_matches: bool,
        disposition: str,
        token_mode: str,
    ) -> tuple[str, bool, str, str, Optional[str], Optional[str], Optional[tuple[str, int, str]], Optional[str]]:
        """Exact (action, applied, tx, replay, refusal_code, next_state, former_holder, next_cp)."""
        if state == STATE_HANDED_BACK and sender_rel == "prior" and hb_id_matches and token_mode != "stale":
            return ("idempotent_duplicate", False, "commit", "record_force_duplicate", None, None, None, None)
        if state in {STATE_COMPLETED, STATE_PARTIAL, STATE_FAILED, STATE_CANCELLED, STATE_REJECTED, STATE_EXPIRED_UNSENT, STATE_WITHDRAWN}:
            if (
                state in {STATE_CANCELLED, STATE_WITHDRAWN}
                and disposition == "not_started"
                and sender_rel == "prior"
                and token_mode != "stale"
            ):
                return ("compensating_terminal_noop", False, "commit", "record", None, None, None, None)
            return ("refuse", False, "rollback", "none", "task_closed", None, None, None)
        early_queued = state == STATE_QUEUED and disposition == "not_started" and token_mode == "none"
        if not early_queued and (state != STATE_CLAIMED or sender_rel != "holder"):
            return ("refuse", False, "rollback", "none", "not_holder", None, None, None)
        if token_mode == "none" and disposition != "not_started":
            return ("refuse", False, "rollback", "none", "stale_custody", None, None, None)
        if token_mode == "stale":
            return ("refuse", False, "rollback", "none", "stale_custody", None, None, None)
        former = ("worker_h", 2, "lease_lost") if state == STATE_CLAIMED else None
        if stop_requested:
            return ("transition_withdrawn", True, "commit", "record", None, STATE_WITHDRAWN, former, None)
        next_cp = '{"step":1}' if disposition == "not_started" else None
        return ("transition_handed_back", True, "commit", "record", None, STATE_HANDED_BACK, former, next_cp)

    checked = 0
    for state in sorted(ALL_CUSTODY_STATES):
        for stop_requested in (False, True):
            for sender_rel in ("holder", "prior", "other"):
                for hb_id_matches in (False, True):
                    for disposition in ("not_started", "partial"):
                        for token_mode in ("none", "match", "stale"):
                            row_token = 2 if state != STATE_QUEUED else 0
                            hb_token = None if token_mode == "none" else (row_token if token_mode == "match" else row_token + 5)
                            sender = {"holder": "worker_h", "prior": "worker_p", "other": "worker_x"}[sender_rel]
                            row = _FakeCustodyRow(
                                state=state,
                                progress_state="accepted" if state == STATE_CLAIMED else "not_started",
                                holder_agent_id="worker_h" if state == STATE_CLAIMED else None,
                                prior_holder_agent_id="worker_p" if state in {STATE_HANDED_BACK, STATE_CANCELLED, STATE_WITHDRAWN} else None,
                                last_handback_id="hb_prev" if state == STATE_HANDED_BACK else None,
                                custody_token=row_token,
                                from_checkpoint_json='{"step":1}',
                                stop_requested=stop_requested,
                            )
                            inp = HandbackInput(
                                task_id="task_pure",
                                sender_agent_id=sender,
                                disposition=disposition,
                                handback_custody_token=hb_token,
                                reason="lease_lost",
                                normalized_handback_id="hb_prev" if hb_id_matches else "hb_new",
                                sender_roles=frozenset({"worker_host"}),
                                sender_agent_types=frozenset({"coder"}),
                                sender_agent_type="coder",
                                sender_session_role="worker",
                                has_schedule_occurrence_seed=False,
                                now_utc=NOW,
                            )
                            plan = decide_handback_transition(row, inp)
                            assert plan == decide_handback_transition(row, inp)
                            actual_former = (
                                (plan.former_holder.holder_agent_id, plan.former_holder.custody_token, plan.former_holder.lost_reason)
                                if isinstance(plan.former_holder, FormerHolderDirective)
                                else None
                            )
                            actual = (
                                plan.action,
                                plan.applied,
                                plan.tx,
                                plan.replay,
                                plan.refusal_code,
                                plan.next_state,
                                actual_former,
                                plan.next_from_checkpoint_json,
                            )
                            exp = _expected_hb(state, stop_requested, sender_rel, hb_id_matches, disposition, token_mode)
                            assert actual == exp, f"Mismatch for {(state, stop_requested, sender_rel, hb_id_matches, disposition, token_mode)}"
                            checked += 1
    assert checked == 720

    # C11 extra axes: None row + seed + seed_conflict + edge timeout failure
    base_hb = HandbackInput(
        task_id="task_seed",
        sender_agent_id="worker_1",
        disposition="not_started",
        handback_custody_token=1,
        reason="lease_lost",
        normalized_handback_id="hb_1",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"coder"}),
        sender_agent_type="coder",
        sender_session_role="worker",
        has_schedule_occurrence_seed=True,
        now_utc=NOW,
    )
    seed_plan = decide_handback_transition(None, base_hb)
    assert (seed_plan.action, seed_plan.applied, seed_plan.tx, seed_plan.replay, seed_plan.reevaluate_on_seed_conflict) == (
        "seed_schedule_occurrence", True, "commit", "record", True
    )
    conflict_none_plan = decide_handback_transition(None, replace(base_hb, seed_conflict=True))
    assert (conflict_none_plan.action, conflict_none_plan.applied, conflict_none_plan.tx, conflict_none_plan.replay, conflict_none_plan.refusal_code) == (
        "refuse", False, "rollback", "none", "task_unknown"
    )
    bad_tok_seed = decide_handback_transition(None, replace(base_hb, handback_custody_token=2))
    assert (bad_tok_seed.action, bad_tok_seed.tx, bad_tok_seed.replay, bad_tok_seed.refusal_code) == (
        "refuse", "rollback", "none", "stale_custody"
    )
    edge_row = _FakeCustodyRow(
        state=STATE_CLAIMED,
        progress_state="accepted",
        requester_target="edge",
        target_kind="agent",
        target_id="lead_1",
        holder_agent_id="lead_1",
        custody_token=1,
    )
    edge_plan = decide_handback_transition(
        edge_row,
        HandbackInput(
            task_id="task_edge",
            sender_agent_id="lead_1",
            disposition="not_started",
            handback_custody_token=None,
            reason="custody_confirmation_timeout",
            normalized_handback_id=None,
            sender_roles=frozenset({"lead_host"}),
            sender_agent_types=frozenset(),
            sender_agent_type="team_architect",
            sender_session_role="lead",
            has_schedule_occurrence_seed=False,
            now_utc=NOW,
        ),
    )
    assert (edge_plan.action, edge_plan.applied, edge_plan.next_state, edge_plan.emit_edge_failure_outbox, edge_plan.former_holder) == (
        "transition_edge_failed", True, STATE_FAILED, True, FormerHolderDirective("lead_1", 1, "custody_confirmation_timeout")
    )


def test_pure_fsm_reassign_exact_transition_table() -> None:
    """C11: Pin exact reassign transition outputs across all 10 states x stop x target_kind x token + require_claimed/type/sequence."""
    from storage.team_custody_fsm import (
        ALL_CUSTODY_STATES,
        FormerHolderDirective,
        ReassignInput,
        decide_reassign_transition,
    )

    checked = 0
    for state in sorted(ALL_CUSTODY_STATES):
        for stop_requested in (False, True):
            for target_kind in ("agent", "pool"):
                for token_case in ("zero", "match", "stale"):
                    row_token = 0 if token_case == "zero" else 3
                    seen_token = row_token if token_case != "stale" else row_token - 1
                    row = _FakeCustodyRow(
                        state=state,
                        holder_agent_id="worker_1" if state == STATE_CLAIMED else None,
                        holder_agent_type="coder" if state == STATE_CLAIMED else None,
                        custody_token=row_token,
                        custody_sequence=10,
                        stop_requested=stop_requested,
                    )
                    inp = ReassignInput(
                        task_id="task_pure",
                        seen_custody_token=seen_token,
                        target_kind=target_kind,
                        target_id="worker_2" if target_kind == "agent" else "coder",
                        from_checkpoint_provided=True,
                    )
                    plan = decide_reassign_transition(row, inp)
                    assert plan == decide_reassign_transition(row, inp)
                    actual_former = (
                        (plan.former_holder.holder_agent_id, plan.former_holder.custody_token, plan.former_holder.lost_reason)
                        if isinstance(plan.former_holder, FormerHolderDirective)
                        else None
                    )
                    actual = (
                        plan.action,
                        plan.tx,
                        plan.refusal_outcome,
                        plan.next_state,
                        plan.next_custody_token,
                        plan.final_custody_sequence,
                        plan.emit_moved_outbox,
                        plan.emit_confirmed_outbox,
                        plan.emit_checkpoint_steer_outbox,
                        actual_former,
                    )
                    if row.is_terminal or stop_requested:
                        exp = ("refuse", "rollback", "request_closed", None, None, None, False, False, False, None)
                    elif row_token < 1:
                        exp = ("refuse", "rollback", "not_allowed", None, None, None, False, False, False, None)
                    elif token_case == "stale":
                        exp = ("refuse", "rollback", "stale_custody", None, None, None, False, False, False, None)
                    elif target_kind == "agent":
                        has_old = state == STATE_CLAIMED
                        exp = (
                            "reassign_agent",
                            "commit",
                            None,
                            STATE_CLAIMED,
                            4,
                            12 if has_old else 11,
                            has_old,
                            True,
                            True,
                            ("worker_1", 3, "reassigned") if has_old else None,
                        )
                    else:
                        has_old = state == STATE_CLAIMED
                        exp = (
                            "reassign_pool",
                            "commit",
                            None,
                            STATE_HANDED_BACK,
                            4,
                            11,
                            has_old,
                            False,
                            False,
                            ("worker_1", 3, "reassigned") if has_old else None,
                        )
                    assert actual == exp, f"Mismatch for {(state, stop_requested, target_kind, token_case)}"
                    checked += 1
    assert checked == 120

    # C11 extra axes: None row, require_claimed_state, expected_holder_agent_type, expected_custody_sequence
    assert decide_reassign_transition(
        None, ReassignInput("t", 1, "pool", "coder", False)
    ).refusal_outcome == "not_found"
    hb_row = _FakeCustodyRow(state=STATE_HANDED_BACK, custody_token=2, custody_sequence=5)
    assert decide_reassign_transition(
        hb_row, ReassignInput("t", 2, "agent", "w2", False, require_claimed_state=True)
    ).refusal_outcome == "not_allowed"
    claimed_row = _FakeCustodyRow(state=STATE_CLAIMED, holder_agent_id="w1", holder_agent_type="coder", custody_token=2, custody_sequence=5)
    assert decide_reassign_transition(
        claimed_row, ReassignInput("t", 2, "agent", "w2", False, expected_holder_agent_type="researcher")
    ).refusal_outcome == "not_allowed"
    seq_plan = decide_reassign_transition(
        claimed_row, ReassignInput("t", 2, "agent", "w2", False, expected_custody_sequence=4)
    )
    assert (seq_plan.action, seq_plan.tx, seq_plan.current_custody_sequence) == ("sequence_changed", "rollback", 5)


def test_pure_fsm_module_has_no_io_clock_calls_or_mutable_globals() -> None:
    """Enforce purity of storage/team_custody_fsm.py: stdlib value types only, zero clock/I/O calls, zero mutable globals."""
    import ast
    from pathlib import Path

    fsm_path = Path(__file__).resolve().parents[1] / "storage" / "team_custody_fsm.py"
    tree = ast.parse(fsm_path.read_text(encoding="utf-8"), filename=str(fsm_path))

    allowed_imports = {"__future__", "dataclasses", "datetime", "typing"}
    forbidden_calls = {"now", "utcnow", "today", "time", "monotonic", "perf_counter", "open", "print"}
    mutable_ctors = {"dict", "list", "set", "defaultdict", "deque", "WeakKeyDictionary"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root in allowed_imports, f"Disallowed import in team_custody_fsm.py:{node.lineno}: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            assert node.level == 0 and root in allowed_imports, (
                f"Disallowed from-import in team_custody_fsm.py:{node.lineno}: {node.module}"
            )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_calls, (
                    f"Disallowed clock/I/O call .{node.func.attr}() at team_custody_fsm.py:{node.lineno}"
                )
            elif isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"Disallowed call {node.func.id}() at team_custody_fsm.py:{node.lineno}"
                )

    for stmt in tree.body:
        value: Optional[ast.expr] = None
        target_name: Optional[str] = None
        if isinstance(stmt, ast.Assign):
            value = stmt.value
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target_name = stmt.targets[0].id
        elif isinstance(stmt, ast.AnnAssign):
            value = stmt.value
            if isinstance(stmt.target, ast.Name):
                target_name = stmt.target.id
        if value is None:
            continue
        if target_name == "__all__" and isinstance(value, (ast.List, ast.Tuple)):
            assert all(isinstance(el, ast.Constant) and isinstance(el.value, str) for el in value.elts)
            continue
        assert not isinstance(value, (ast.Dict, ast.List, ast.Set)), (
            f"Mutable module-level container literal at team_custody_fsm.py:{stmt.lineno}"
        )
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in mutable_ctors, (
                f"Mutable module-level container call {value.func.id}() at team_custody_fsm.py:{stmt.lineno}"
            )


def test_claim_plan_sql_dispatch_rejects_unknown_update_kind(tmp_path: Path) -> None:
    """Verify _apply_claim_plan_sql raises AssertionError on an unhandled update_kind rather than falling through."""
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.team_custody_fsm import ClaimInput, ClaimTransitionPlan
    from storage.team_custody_repository import TeamCustodyRepository

    repo = TeamCustodyRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "exhaust.db")))
    )
    bogus_plan = ClaimTransitionPlan(
        decision="confirmed",
        reason="",
        update_kind="unexpected_kind",  # type: ignore[arg-type]
        next_state=STATE_CLAIMED,
        next_progress_state="running",
        next_custody_token=1,
        next_custody_sequence=1,
        team_view_delete_after=None,
        ended_at=None,
        delete_pending_access_withdrawals=False,
        deliver_pending_access_withdrawals=False,
        former_holder=None,
        outbox_kind="confirmed",
        moved_reason=None,
    )
    claim_input = ClaimInput(
        claimant_agent_id="worker_1",
        claimant_runtime_id="host_1",
        claimant_agent_type="coder",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"coder"}),
        claimant_session_role="worker",
        claimant_session_id="sess_1",
        custody_window_json=None,
        now_utc=NOW,
    )
    with pytest.raises(AssertionError, match="Unhandled custody claim update_kind"):
        repo._apply_claim_plan_sql(
            None,
            team_id="team_a",
            task_id="task_1",
            row=_FakeCustodyRow(),  # type: ignore[arg-type]
            claim_input=claim_input,
            plan=bogus_plan,
            now_text=NOW.isoformat(),
        )
