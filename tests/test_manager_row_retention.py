"""Tests for manager database row retention (#1, #2, and internal bookkeeping).

Covers:
- D2: quiet scheduled runs (#1) pruning + cascade + timer-only thread cleanup + snapshot cap,
  while preserving human chats, delivered/visible/pending scheduled runs, and in-progress turns.
- D3 (manager): stopping ALLOWED access decision DB writes (keeping structured logs),
  pruning historical ALLOWED rows + expired access/audit trails, guarding unresolved
  access_decision_recoveries, and cascading access_change_plans and access_request_claims.
- D5 (manager): all 12 internal bookkeeping rules (delegated tasks, handbacks including
  redispatched guard, cancellations, task-bound grants vs lasting grants, read-by-all notices
  including disabled direct recipients and non-empty recipient guard, workflows, tool setup runs,
  knowledge write events/contributions/notes while keeping pages/revisions, memory review jobs
  & cleanup events, and legacy context epochs cap).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from access_control.decisions import AccessService, AgentPrincipal, PersonPrincipal
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    ChangeProposalV1,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
    new_person_ref,
)
from storage.access_repository import AccessRepository
from storage.access_workflow_repository import AccessWorkflowRepository
from storage.after_action_report_repository import SqliteAfterActionReportRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.conversation_repository import SqliteConversationRepository
from storage.delegated_task_repository import (
    DELEGATED_FINISHED,
    DELEGATED_RUNNING,
    DelegatedTaskRecordV1,
    DelegatedTaskRepository,
    DelegationWaitV1,
)
from storage.knowledge_repository import SqliteKnowledgeRepository
from storage.manager_retention import build_manager_retention_handlers
from storage.memory_graph_repository import SqliteMemoryGraphRepository
from storage.memory_review_cleanup_repository import MemoryReviewCleanupRepository
from storage.memory_review_repository import SqliteMemoryReviewRepository
from storage.retention_rules import (
    RetentionProcess,
    RetentionSettingGroup,
    rules_for_owner,
)
from storage.retention_runner import run_retention_pass
from storage.runtime_state_repository import SqliteRuntimeStateRepository
from storage.sqlite_connection import connect_sqlite
from storage.task_archive_repository import SqliteTaskArchiveRepository
from storage.tool_setup_run_repository import ToolSetupRunRepository
from storage.worker_handback_repository import (
    HANDBACK_STATUS_CLOSED_FINISHED,
    HANDBACK_STATUS_RECEIVED,
    HANDBACK_STATUS_REDISPATCHED,
    WorkerHandbackRepository,
)

TEAM_ID = "team_retention"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _settings(tmp_path: Path, name: str = "manager.db") -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _iso(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def _run_manager_rules(
    settings: StorageSettings,
    rule_ids: set[str],
    *,
    tmp_path: Path,
    dry_run: bool,
    group_days: dict[str, int] | None = None,
):
    rules = tuple(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id in rule_ids)
    handlers = build_manager_retention_handlers(settings)
    return run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=rules,
        handlers=handlers,
        group_days=group_days
        or {
            RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: 14,
            RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90,
            RetentionSettingGroup.EXECUTION_RECORDS.value: 60,
        },
        record_path=tmp_path / "state" / "retention_run_manager.json",
        dry_run_override=dry_run,
        now=NOW,
    )


def test_quiet_scheduled_runs_and_snapshot_cap_preserve_human_and_visible_runs(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "quiet.db")
    db_path = str(settings.sqlite_path)
    SqliteConversationRepository(db_path, artifacts_dir=str(tmp_path / "artifacts"))
    SqliteTaskArchiveRepository(db_path)
    SqliteMemoryGraphRepository(db_path)

    with connect_sqlite(db_path) as conn:
        # Verify the quiet timer retention index exists.
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='conversation_task_links'"
            ).fetchall()
        }
        assert "idx_conversation_task_links_timer_quiet" in indexes

        # Threads:
        # 1) conv_timer_only: only quiet finished timer runs -> thread + tags deleted once emptied.
        # 2) conv_timer_artifact: quiet timer turn + conversation_artifacts row -> turn deleted, thread kept.
        # 3) conv_mixed: 1 human turn + 1 old quiet timer turn -> timer turn deleted, human turn & thread kept.
        # 4) conv_human: human-only thread -> untouched.
        for cid in ("conv_timer_only", "conv_timer_artifact", "conv_mixed", "conv_human"):
            conn.execute(
                "INSERT INTO conversation_threads(conversation_id, team_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, TEAM_ID, _iso(40), _iso(40)),
            )
            conn.execute(
                "INSERT INTO conversation_thread_tags(conversation_id, tag, team_id, created_at, updated_at) "
                "VALUES (?, 'tag_a', ?, ?, ?)",
                (cid, TEAM_ID, _iso(40), _iso(40)),
            )
        conn.execute(
            "INSERT INTO conversation_artifacts(artifact_id, conversation_id, task_id, artifact_type, created_at) "
            "VALUES ('art_1', 'conv_timer_artifact', 't_quiet_art', 'report', ?)",
            (_iso(30),),
        )

        turns = [
            # Eligible quiet finished timer runs (older than 14d):
            ("conv_timer_only", "t_quiet_1", 1, "timer_req", "suppressed", "completed", _iso(20)),
            ("conv_timer_only", "t_quiet_2", 2, "timer_req", "not_applicable", "failed", _iso(25)),
            ("conv_timer_artifact", "t_quiet_art", 1, "timer_req", "suppressed", "cancelled", _iso(30)),
            ("conv_mixed", "t_mixed_quiet", 2, "timer_req", "suppressed", "abandoned", _iso(20)),
            # Must STAY: delivered, notification_queued, pending_gateway, in_progress, recent, human
            ("conv_mixed", "t_human_1", 1, "user_req", "delivered", "completed", _iso(30)),
            ("conv_human", "t_human_2", 1, "user_req", "not_applicable", "completed", _iso(60)),
            ("conv_human", "t_timer_delivered", 2, "timer_req", "delivered", "completed", _iso(30)),
            ("conv_human", "t_timer_queued", 3, "timer_req", "notification_queued", "completed", _iso(30)),
            ("conv_human", "t_timer_pending", 4, "timer_req", "pending_gateway", "completed", _iso(30)),
            ("conv_human", "t_timer_running", 5, "timer_req", "suppressed", "in_progress", _iso(30)),
            ("conv_human", "t_timer_waiting", 6, "timer_req", "not_applicable", "waiting", _iso(30)),
            ("conv_human", "t_timer_recent", 7, "timer_req", "suppressed", "completed", _iso(5)),
        ]
        for cid, tid, idx, req_type, deliv, status, ts in turns:
            conn.execute(
                "INSERT INTO conversation_task_links("
                "conversation_id, task_id, turn_index, requester_type, delivery_state, task_status, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, tid, idx, req_type, deliv, status, ts, ts),
            )
            conn.execute(
                "INSERT INTO completed_tasks(archive_id, task_id, team_id, status, timestamp) VALUES (?, ?, ?, ?, ?)",
                (f"arch_{tid}", tid, TEAM_ID, status, ts),
            )
            conn.execute(
                "INSERT INTO conversation_turn_tags(conversation_id, turn_index, tag, team_id, created_at, updated_at) "
                "VALUES (?, ?, 't_tag', ?, ?, ?)",
                (cid, idx, TEAM_ID, ts, ts),
            )
            conn.execute(
                "INSERT INTO task_turn_deltas(delta_id, task_id, conversation_id, source_kind, turn_kind, extracted_at) "
                "VALUES (?, ?, ?, 'turn', 'summary', ?)",
                (f"delta_{tid}", tid, cid, ts),
            )
            conn.execute(
                "INSERT INTO task_state_snapshots(snapshot_id, task_id, conversation_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                (f"snap_{tid}_1", tid, cid, ts),
            )

        # Add 2 extra snapshots to remaining human task t_human_2 to verify newest-1 cap.
        conn.execute(
            "INSERT INTO task_state_snapshots(snapshot_id, task_id, conversation_id, created_at) "
            "VALUES ('snap_t_human_2_2', 't_human_2', 'conv_human', ?)",
            (_iso(10),),
        )
        conn.execute(
            "INSERT INTO task_state_snapshots(snapshot_id, task_id, conversation_id, created_at) "
            "VALUES ('snap_t_human_2_3', 't_human_2', 'conv_human', ?)",
            (_iso(1),),
        )
        conn.commit()

    # Dry run counts 4 quiet turns and 2 excess snapshots without deleting anything.
    dry = _run_manager_rules(settings, {"quiet_scheduled_runs", "task_state_snapshots_cap"}, tmp_path=tmp_path, dry_run=True)
    dry_by_id = {o.rule_id: o for o in dry.outcomes}
    assert dry_by_id["quiet_scheduled_runs"].rows == 4
    assert dry_by_id["task_state_snapshots_cap"].rows == 2
    with connect_sqlite(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_task_links").fetchone()[0] == 12

    # Live run deletes only the 4 eligible quiet timer turns + paired rows + empty timer-only thread,
    # and trims t_human_2 snapshots down to the single newest snapshot.
    live = _run_manager_rules(settings, {"quiet_scheduled_runs", "task_state_snapshots_cap"}, tmp_path=tmp_path, dry_run=False)
    live_by_id = {o.rule_id: o for o in live.outcomes}
    assert live_by_id["quiet_scheduled_runs"].rows == 4
    assert live_by_id["quiet_scheduled_runs"].related_rows["completed_tasks"] == 4
    assert live_by_id["quiet_scheduled_runs"].related_rows["conversation_threads"] == 1
    assert live_by_id["quiet_scheduled_runs"].related_rows["conversation_thread_tags"] == 1
    assert live_by_id["task_state_snapshots_cap"].rows == 2

    with connect_sqlite(db_path) as conn:
        remaining_tasks = {r[0] for r in conn.execute("SELECT task_id FROM conversation_task_links").fetchall()}
        assert remaining_tasks == {
            "t_human_1",
            "t_human_2",
            "t_timer_delivered",
            "t_timer_queued",
            "t_timer_pending",
            "t_timer_running",
            "t_timer_waiting",
            "t_timer_recent",
        }
        remaining_archived = {r[0] for r in conn.execute("SELECT task_id FROM completed_tasks").fetchall()}
        assert remaining_archived == remaining_tasks
        remaining_threads = {r[0] for r in conn.execute("SELECT conversation_id FROM conversation_threads").fetchall()}
        assert remaining_threads == {"conv_timer_artifact", "conv_mixed", "conv_human"}
        human_snaps = [
            r[0]
            for r in conn.execute(
                "SELECT snapshot_id FROM task_state_snapshots WHERE task_id='t_human_2' ORDER BY created_at"
            ).fetchall()
        ]
        assert human_snaps == ["snap_t_human_2_3"]


def test_access_service_skips_db_write_for_allowed_decisions_while_keeping_logs_and_refusals(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient

    settings = _settings(tmp_path, "access_decisions.db")
    repo = AccessRepository(settings)
    instance_root = tmp_path / "instance"
    (instance_root / "control" / "access" / "tools").mkdir(parents=True)
    catalog = load_catalog(instance_root)
    binary = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    cedar = CedarAccessClient(binary=str(binary))
    try:
        # Seed active grants so the agent+person call is ALLOWED for read, DENIED for write.
        lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM_ID}/TeamArchitect")
        agent_grant = GrantV1(
            grant_id="gr_agent",
            team_id=TEAM_ID,
            kind=GrantKind.ACCESS,
            subject=lead_subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:google"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="usr_admin"),
            created_at_utc=NOW,
            for_person_id="usr_alice",
        )
        person_grant = GrantV1(
            grant_id="gr_person",
            team_id=TEAM_ID,
            kind=GrantKind.ACCESS,
            subject=SubjectRefV1(kind=SubjectKind.USER, id="usr_alice"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:google"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id="usr_admin"),
            created_at_utc=NOW,
        )
        repo.create(agent_grant)
        repo.create(person_grant)

        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEAM_ID, clock=lambda: NOW)
        agent = AgentPrincipal(
            agent_id="ag_1",
            agent_type="TeamArchitect",
            role="team_lead",
            team_id=TEAM_ID,
            work_id="work_1",
        )
        person = PersonPrincipal(person_id="usr_alice", team_id=TEAM_ID, roles=("member",))

        from custom_messages.contracts.access_v2 import OperationResolutionV1

        with caplog.at_level(logging.INFO, logger="access_control.decisions"):
            allowed = service.decide(
                agent=agent,
                person=person,
                resolution=OperationResolutionV1(
                    tool_id="cli:google",
                    operation="gmail.list",
                    level=AccessLevel.READ,
                    source="trusted",
                ),
                task_id="work_1",
            )
            denied = service.decide(
                agent=agent,
                person=person,
                resolution=OperationResolutionV1(
                    tool_id="cli:google",
                    operation="gmail.send",
                    level=AccessLevel.WRITE,
                    source="trusted",
                ),
                task_id="work_1",
            )
    finally:
        cedar.close()

    assert allowed.allowed is True
    assert denied.allowed is False
    assert "event=access_decision allowed=True" in caplog.text
    assert "event=access_decision allowed=False" in caplog.text

    with connect_sqlite(str(settings.sqlite_path)) as conn:
        decision_rows = conn.execute("SELECT payload_json FROM access_events WHERE kind='decision'").fetchall()
    assert len(decision_rows) == 1
    assert json.loads(decision_rows[0][0])["detail"]["allowed"] is False


def test_access_audit_and_aar_retention_rules_and_recovery_guard(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "audit.db")
    db_path = str(settings.sqlite_path)
    repo = AccessRepository(settings)
    SqliteAfterActionReportRepository(db_path)

    # Verify new access indexes exist.
    with connect_sqlite(db_path) as conn:
        grant_indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='access_grants'").fetchall()
        }
        event_indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='access_events'").fetchall()
        }
        assert "access_grants_status" in grant_indexes
        assert "access_events_recorded" in event_indexes

    # Seed historical ALLOWED decisions (old & recent), DENIED decisions (old & recent), and non-decision audit events.
    repo.record_decision(TEAM_ID, {"allowed": True, "tool_id": "fn:a"}, at=NOW - timedelta(days=120))
    repo.record_decision(TEAM_ID, {"allowed": True, "tool_id": "fn:b"}, at=NOW - timedelta(days=2))
    repo.record_decision(TEAM_ID, {"allowed": False, "tool_id": "fn:c"}, at=NOW - timedelta(days=120))
    repo.record_decision(TEAM_ID, {"allowed": False, "tool_id": "fn:d"}, at=NOW - timedelta(days=10))

    # Seed access_requests + access_change_plans + access_request_claims + access_decision_recoveries.
    def _req(req_id: str, *, status: AccessRequestStatus, created_days: int, decided_days: int | None, change_id: str | None = None):
        change = (
            ChangeProposalV1(
                change_id=change_id,
                kind="runtime_settings",
                title="Change",
                summary="Summary",
                effect=("Update one runtime setting.",),
                plan_digest="sha256:" + ("a" * 64),
            )
            if change_id
            else None
        )
        req = AccessRequestV1(
            request_id=req_id,
            team_id=TEAM_ID,
            kind=AccessRequestKind.CHANGE if change else AccessRequestKind.ACCESS,
            change=change,
            requester_agent_id="ag_1",
            requester_agent_type="TeamLead",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamLead"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:workspace_files"),
            level=AccessLevel.READ,
            reason="Need access",
            status=status,
            created_at_utc=NOW - timedelta(days=created_days),
            decided_at_utc=(NOW - timedelta(days=decided_days)) if decided_days is not None else None,
        )
        with connect_sqlite(db_path) as conn:
            conn.execute(
                "INSERT INTO access_requests(request_id, team_id, status, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (req_id, TEAM_ID, status.value, req.model_dump_json(), req.created_at_utc.isoformat()),
            )
            conn.execute(
                "INSERT INTO access_request_claims(request_id, team_id, claim_id, claimed_at, claimed_until) "
                "VALUES (?, ?, ?, ?, ?)",
                (req_id, TEAM_ID, f"cl_{req_id}", req.created_at_utc.isoformat(), req.created_at_utc.isoformat()),
            )
            if change_id:
                conn.execute(
                    "INSERT INTO access_change_plans(change_id, team_id, kind, plan_digest, payload_json, created_at) "
                    "VALUES (?, ?, 'runtime_settings', ?, '{}', ?)",
                    (change_id, TEAM_ID, "sha256:" + ("a" * 64), req.created_at_utc.isoformat()),
                )
            conn.commit()

    _req("req_old_decided", status=AccessRequestStatus.GRANTED, created_days=120, decided_days=110, change_id="chg_old")
    _req("req_old_waiting", status=AccessRequestStatus.WAITING, created_days=120, decided_days=None)
    _req("req_decided_recently", status=AccessRequestStatus.DENIED, created_days=120, decided_days=5)
    _req("req_with_recovery", status=AccessRequestStatus.GRANTED, created_days=120, decided_days=115, change_id="chg_rec")
    with connect_sqlite(db_path) as conn:
        conn.execute(
            "INSERT INTO access_decision_recoveries(claim_id, request_id, team_id, finished_json, effects_json, recover_after) "
            "VALUES ('cl_rec', 'req_with_recovery', ?, '{}', '{}', ?)",
            (TEAM_ID, _iso(1)),
        )
        # Seed AAR reviews and batches.
        conn.execute(
            "INSERT INTO after_action_report_reviews(review_record_id, review_id, report_id, status, created_at, reviewed_at, review_data) "
            "VALUES ('aar_old', 'r1', 'rep1', 'ignored', ?, ?, '{}'), "
            "       ('aar_pending', 'r2', 'rep2', 'pending_manager_review', ?, NULL, '{}'), "
            "       ('aar_recent', 'r3', 'rep3', 'promoted_to_memory', ?, ?, '{}')",
            (_iso(120), _iso(110), _iso(120), _iso(10), _iso(5)),
        )
        conn.execute(
            "INSERT INTO after_action_report_review_batches(batch_record_id, batch_id, parent_task_id, status, created_at, closed_at, batch_data) "
            "VALUES ('bat_old_closed', 'b1', 'p1', 'closed', ?, ?, '{}'), "
            "       ('bat_old_open', 'b2', 'p2', 'open', ?, NULL, '{}'), "
            "       ('bat_recent_closed', 'b3', 'p3', 'closed', ?, ?, '{}')",
            (_iso(120), _iso(100), _iso(120), _iso(10), _iso(5)),
        )
        conn.commit()

    rule_ids = {
        "access_events_allowed",
        "access_events_audit",
        "access_requests_decided",
        "after_action_report_reviews",
        "after_action_report_review_batches",
    }
    res = _run_manager_rules(settings, rule_ids, tmp_path=tmp_path, dry_run=False)
    by_id = {o.rule_id: o for o in res.outcomes}
    assert by_id["access_events_allowed"].rows == 2
    assert by_id["access_events_audit"].rows == 1
    assert by_id["access_requests_decided"].rows == 1
    assert by_id["access_requests_decided"].related_rows == {"access_request_claims": 1, "access_change_plans": 1}
    assert by_id["after_action_report_reviews"].rows == 1
    assert by_id["after_action_report_review_batches"].rows == 1

    with connect_sqlite(db_path) as conn:
        events_left = conn.execute("SELECT payload_json FROM access_events").fetchall()
        assert len(events_left) == 1
        assert json.loads(events_left[0][0])["detail"]["tool_id"] == "fn:d"

        reqs_left = {r[0] for r in conn.execute("SELECT request_id FROM access_requests").fetchall()}
        assert reqs_left == {"req_old_waiting", "req_decided_recently", "req_with_recovery"}
        plans_left = {r[0] for r in conn.execute("SELECT change_id FROM access_change_plans").fetchall()}
        assert plans_left == {"chg_rec"}
        claims_left = {r[0] for r in conn.execute("SELECT request_id FROM access_request_claims").fetchall()}
        assert claims_left == {"req_old_waiting", "req_decided_recently", "req_with_recovery"}

        aars_left = {r[0] for r in conn.execute("SELECT review_record_id FROM after_action_report_reviews").fetchall()}
        assert aars_left == {"aar_pending", "aar_recent"}
        batches_left = {r[0] for r in conn.execute("SELECT batch_record_id FROM after_action_report_review_batches").fetchall()}
        assert batches_left == {"bat_old_open", "bat_recent_closed"}


def test_internal_manager_bookkeeping_rules_and_c05_guards(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "bookkeeping.db")
    db_path = str(settings.sqlite_path)

    # Initialize all owning repositories so real schemas are used.
    delegated_repo = DelegatedTaskRepository(settings)
    WorkerHandbackRepository(settings)
    SqliteRuntimeStateRepository(db_path)
    access_repo = AccessRepository(settings)
    AccessWorkflowRepository(settings)
    ToolSetupRunRepository(settings)
    SqliteKnowledgeRepository(db_path)
    SqliteMemoryReviewRepository(db_path)
    MemoryReviewCleanupRepository(settings)
    SqliteConversationRepository(db_path, artifacts_dir=str(tmp_path / "artifacts"))

    # 1. Delegated tasks & waits
    old_dt = NOW - timedelta(days=20)
    fresh_dt = NOW - timedelta(days=2)
    with connect_sqlite(db_path) as conn:
        for tid, parent, status, dt in (
            ("dt_old_done", "p_done", DELEGATED_FINISHED, old_dt),
            ("dt_old_open", "p_open", DELEGATED_RUNNING, old_dt),
            ("dt_fresh_done", "p_fresh", DELEGATED_FINISHED, fresh_dt),
        ):
            rec = DelegatedTaskRecordV1(
                task_id=tid,
                parent_task_id=parent,
                root_task_id=parent,
                team_id=TEAM_ID,
                requester_agent_id="lead",
                named_agent_type="Researcher",
                status=status,
                published_at_utc=dt,
                updated_at_utc=dt,
            )
            conn.execute(
                "INSERT INTO delegated_tasks(team_id, task_id, parent_task_id, root_task_id, "
                "requester_agent_id, status, updated_at, payload_json) "
                "VALUES (?, ?, ?, ?, 'lead', ?, ?, ?)",
                (TEAM_ID, tid, parent, parent, status, dt.isoformat(), rec.model_dump_json()),
            )
        for parent, dt in (("p_done", old_dt), ("p_open", old_dt), ("p_fresh", fresh_dt)):
            wait = DelegationWaitV1(
                team_id=TEAM_ID,
                parent_task_id=parent,
                requester_agent_id="lead",
                updated_at_utc=dt,
            )
            conn.execute(
                "INSERT INTO delegation_waits(team_id, parent_task_id, requester_agent_id, updated_at, payload_json) "
                "VALUES (?, ?, 'lead', ?, ?)",
                (TEAM_ID, parent, dt.isoformat(), wait.model_dump_json()),
            )

        # 2. Worker handbacks (C05: closed + redispatched-closed pruned; redispatched-open & received kept)
        for hb_id, task_id, status, days in (
            ("hb_closed", "dt_old_done", HANDBACK_STATUS_CLOSED_FINISHED, 40),
            ("hb_redisp_closed", "dt_old_done", HANDBACK_STATUS_REDISPATCHED, 40),
            ("hb_redisp_open", "dt_old_open", HANDBACK_STATUS_REDISPATCHED, 40),
            ("hb_received", "dt_old_done", HANDBACK_STATUS_RECEIVED, 40),
        ):
            ts = _iso(days)
            conn.execute(
                "INSERT INTO worker_task_handbacks(handback_id, team_id, task_id, worker_agent_id, "
                "disposition, status, received_at, updated_at, payload_json) "
                "VALUES (?, ?, ?, 'w1', 'interrupted', ?, ?, ?, '{}')",
                (hb_id, TEAM_ID, task_id, status, ts, ts),
            )

        # 3. Runtime task cancellations
        conn.execute(
            "INSERT INTO runtime_task_cancellations(team_id, task_id, root_task_id, command_id, reason, cancelled_at) "
            "VALUES (?, 'c_old', 'c_old', 'cmd1', 'user', ?), (?, 'c_new', 'c_new', 'cmd2', 'user', ?)",
            (TEAM_ID, _iso(45), TEAM_ID, _iso(5)),
        )

        # 4. Access grants (task-bound ended >90d pruned; lasting revoked & active task kept)
        def _put_grant(gid: str, lifetime: GrantLifetime, status: GrantStatus, days: int):
            g = GrantV1(
                grant_id=gid,
                team_id=TEAM_ID,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamLead"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:workspace_files"),
                level=AccessLevel.READ,
                lifetime=lifetime,
                task_id="work_1" if lifetime in (GrantLifetime.TASK, GrantLifetime.ONE_TIME) else None,
                uses_remaining=0 if lifetime is GrantLifetime.ONE_TIME else None,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="usr_admin"),
                status=status,
                created_at_utc=NOW - timedelta(days=days + 1),
                revoked_at_utc=(NOW - timedelta(days=days)) if status is GrantStatus.REVOKED else None,
            )
            conn.execute(
                "INSERT INTO access_grants(grant_id, team_id, subject_kind, subject_id, status, revoked_at, payload_json, created_at) "
                "VALUES (?, ?, 'agent_type', 'TeamLead', ?, ?, ?, ?)",
                (
                    gid,
                    TEAM_ID,
                    status.value,
                    g.revoked_at_utc.isoformat() if g.revoked_at_utc else None,
                    g.model_dump_json(),
                    g.created_at_utc.isoformat(),
                ),
            )
            conn.execute(
                "INSERT INTO access_grant_uses(grant_id, operation_id, team_id, used_at) VALUES (?, 'op1', ?, ?)",
                (gid, TEAM_ID, _iso(days)),
            )

        _put_grant("g_task_old_revoked", GrantLifetime.TASK, GrantStatus.REVOKED, 100)
        _put_grant("g_onetime_old_denied", GrantLifetime.ONE_TIME, GrantStatus.DENIED, 100)
        _put_grant("g_lasting_old_revoked", GrantLifetime.UNTIL_REVOKED, GrantStatus.REVOKED, 120)
        _put_grant("g_task_active", GrantLifetime.TASK, GrantStatus.ACTIVE, 120)

        # 5. Access notices (C05: synced people, disabled direct recipient guard, non-empty role recipients)
        conn.execute("INSERT INTO access_people_synced(team_id, synced_at) VALUES (?, ?)", (TEAM_ID, _iso(1)))
        for pid, standing, roles in (
            ("usr_admin1", PersonStanding.ACTIVE, ("owner", "admin")),
            ("usr_admin2", PersonStanding.ACTIVE, ("admin",)),
            ("usr_disabled", PersonStanding.DISABLED, ()),
        ):
            person = TeamPersonV1(
                team_id=TEAM_ID,
                person_id=pid,
                person_ref=new_person_ref(),
                standing=standing,
                roles=roles,
                changed_at_utc=NOW,
            )
            conn.execute(
                "INSERT INTO access_people(team_id, person_id, payload_json, changed_at, person_ref) "
                "VALUES (?, ?, ?, ?, ?)",
                (TEAM_ID, pid, person.model_dump_json(), _iso(1), person.person_ref),
            )

        def _put_notice(nid: str, *, team: str = TEAM_ID, person_id: str | None = None, roles: tuple[str, ...] = (), days: int = 200, read_by: tuple[str, ...] = ()):
            n = AccessNoticeV1(
                notice_id=nid,
                team_id=team,
                kind=AccessNoticeKind.DATABASE_ROW_RETENTION,
                recipient_person_id=person_id,
                recipient_roles=roles,
                title="Notice",
                summary="Summary",
                created_at_utc=NOW - timedelta(days=days),
            )
            conn.execute(
                "INSERT INTO access_notices(notice_id, team_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (nid, team, n.model_dump_json(), n.created_at_utc.isoformat()),
            )
            for reader in read_by:
                conn.execute(
                    "INSERT INTO access_notice_reads(notice_id, person_id, read_at) VALUES (?, ?, ?)",
                    (nid, reader, _iso(days - 1)),
                )

        _put_notice("n_direct_read", person_id="usr_admin1", read_by=("usr_admin1",))
        _put_notice("n_disabled_unread", person_id="usr_disabled", read_by=())
        _put_notice("n_disabled_read", person_id="usr_disabled", read_by=("usr_disabled",))
        _put_notice("n_role_all_read", roles=("admin",), read_by=("usr_admin1", "usr_admin2"))
        _put_notice("n_role_partial", roles=("admin",), read_by=("usr_admin1",))
        _put_notice("n_role_empty_recipients", roles=("nonexistent_role",), read_by=("usr_admin1",))
        _put_notice("n_unsynced_team", team="team_unsynced", person_id="usr_admin1", read_by=("usr_admin1",))

        # 6. Access workflows + events
        for wf_id, phase, days in (
            ("wf_old_complete", "complete", 200),
            ("wf_old_waiting", "waiting", 200),
            ("wf_fresh_complete", "complete", 20),
        ):
            conn.execute(
                "INSERT INTO access_workflows_v2(workflow_id, owner_id, team_id, idempotency_key, "
                "proposal_digest, source_task_id, version, record_digest, phase, updated_at, payload_json) "
                "VALUES (?, 'usr_admin1', ?, ?, 'dig', ?, 1, 'rdig', ?, ?, '{}')",
                (wf_id, TEAM_ID, wf_id, f"task_{wf_id}", phase, _iso(days)),
            )
            conn.execute(
                "INSERT INTO access_workflow_events_v2(workflow_id, sequence, event_id, kind, payload_json) "
                "VALUES (?, 1, ?, 'created', '{}')",
                (wf_id, f"ev_{wf_id}"),
            )

        # 7. Tool setup runs
        for run_id, status, days in (
            ("ts_old_done", "finished", 200),
            ("ts_old_wait", "waiting", 200),
            ("ts_fresh_stop", "stopped", 10),
        ):
            conn.execute(
                "INSERT INTO tool_setup_runs(run_id, team_id, task_id, status, version, updated_at, payload_json) "
                "VALUES (?, ?, 't1', ?, 1, ?, '{}')",
                (run_id, TEAM_ID, status, _iso(days)),
            )

        # 8. Knowledge tables (keep pages & revisions!)
        conn.execute(
            "INSERT INTO knowledge_pages(page_id, team_id, space, owner_person_id, slug, title, page_type, summary, "
            "tags_json, body, status, revision, fingerprint, created_at_utc, updated_at_utc, updated_by_kind) "
            "VALUES ('pg_1', ?, 'team', '', 'guide', 'Guide', 'reference', '', '[]', 'body', 'active', 1, 'fp1', ?, ?, 'person')",
            (TEAM_ID, _iso(300), _iso(300)),
        )
        conn.execute(
            "INSERT INTO knowledge_revisions(revision_id, page_id, revision, team_id, space, owner_person_id, "
            "title, page_type, summary, tags_json, body, status, fingerprint, change_kind, change_summary, "
            "actor_kind, created_at_utc) "
            "VALUES ('rev_1', 'pg_1', 1, ?, 'team', '', 'Guide', 'reference', '', '[]', 'body', 'active', 'fp1', "
            "'create', '', 'person', ?)",
            (TEAM_ID, _iso(300)),
        )
        conn.execute(
            "INSERT INTO knowledge_write_events(event_id, team_id, action, outcome, actor_kind, created_at_utc) "
            "VALUES ('ke_old', ?, 'edit', 'ok', 'person', ?), ('ke_new', ?, 'edit', 'ok', 'person', ?)",
            (TEAM_ID, _iso(100), TEAM_ID, _iso(10)),
        )
        conn.execute(
            "INSERT INTO knowledge_contributions(contribution_id, team_id, owner_person_id, kind, slug, status, actor_kind, created_at_utc, decided_at_utc) "
            "VALUES ('kc_old_pub', ?, 'usr_1', 'edit', 'guide', 'published', 'person', ?, ?), "
            "       ('kc_old_pend', ?, 'usr_1', 'edit', 'guide', 'pending', 'person', ?, NULL)",
            (TEAM_ID, _iso(200), _iso(190), TEAM_ID, _iso(200)),
        )
        conn.execute(
            "INSERT INTO knowledge_notes(note_id, page_id, team_id, space, body, status, actor_kind, created_at_utc, resolved_at_utc) "
            "VALUES ('kn_old_res', 'pg_1', ?, 'team', 'fixed', 'resolved', 'person', ?, ?), "
            "       ('kn_old_open', 'pg_1', ?, 'team', 'still open', 'open', 'person', ?, NULL)",
            (TEAM_ID, _iso(200), _iso(190), TEAM_ID, _iso(200)),
        )

        # 9. Memory review jobs & cleanup events
        conn.execute(
            "INSERT INTO memory_review_jobs(review_job_id, owner_team_id, owner_named_agent_type, task_id, "
            "conversation_id, turn_index, status, created_at, updated_at) "
            "VALUES ('mr_old_done', ?, 'TeamLead', 't1', 'c1', 1, 'completed', ?, ?), "
            "       ('mr_old_claimed', ?, 'TeamLead', 't2', 'c1', 2, 'claimed', ?, ?)",
            (TEAM_ID, _iso(100), _iso(100), TEAM_ID, _iso(100), _iso(100)),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memory_review_cleanup_events ("
            "event_id TEXT PRIMARY KEY, review_job_id TEXT NOT NULL, team_id TEXT NOT NULL, "
            "from_status TEXT NOT NULL, to_status TEXT NOT NULL, actor_id TEXT NOT NULL, "
            "reason TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO memory_review_cleanup_events(event_id, review_job_id, team_id, from_status, to_status, actor_id, reason, created_at) "
            "VALUES ('mrc_old', 'mr1', ?, 'claimed', 'retired', 'sys', 'stale', ?), "
            "       ('mrc_new', 'mr2', ?, 'claimed', 'retired', 'sys', 'stale', ?)",
            (TEAM_ID, _iso(100), TEAM_ID, _iso(5)),
        )

        # 10. Legacy conversation_context_epochs (>20 per conversation -> keep newest 20)
        for idx in range(1, 26):
            conn.execute(
                "INSERT INTO conversation_context_epochs(context_epoch_id, conversation_id, epoch_index, "
                "through_turn_index, preserved_suffix_start_turn, created_at) "
                "VALUES (?, 'conv_legacy', ?, ?, ?, ?)",
                (f"ep_{idx:02d}", idx, idx, idx, _iso(30 - idx)),
            )
        conn.commit()

    bookkeeping_rules = {
        "delegated_tasks",
        "worker_task_handbacks",
        "runtime_task_cancellations",
        "access_grants_ended_task",
        "access_notices_read",
        "access_workflows_finished",
        "tool_setup_runs_finished",
        "knowledge_write_events",
        "knowledge_contributions_decided",
        "knowledge_notes_resolved",
        "memory_review_jobs_completed",
        "memory_review_cleanup_events",
        "conversation_context_epochs_legacy",
    }
    res = _run_manager_rules(settings, bookkeeping_rules, tmp_path=tmp_path, dry_run=False)
    assert res.succeeded is True
    by_id = {o.rule_id: o for o in res.outcomes}
    assert by_id["delegated_tasks"].rows == 1
    assert by_id["delegated_tasks"].related_rows == {"delegation_waits": 1}
    assert by_id["worker_task_handbacks"].rows == 2
    assert by_id["runtime_task_cancellations"].rows == 1
    assert by_id["access_grants_ended_task"].rows == 2
    assert by_id["access_grants_ended_task"].related_rows == {"access_grant_uses": 2}
    assert by_id["access_notices_read"].rows == 3
    assert by_id["access_workflows_finished"].rows == 1
    assert by_id["access_workflows_finished"].related_rows == {"access_workflow_events_v2": 1}
    assert by_id["tool_setup_runs_finished"].rows == 1
    assert by_id["knowledge_write_events"].rows == 1
    assert by_id["knowledge_contributions_decided"].rows == 1
    assert by_id["knowledge_notes_resolved"].rows == 1
    assert by_id["memory_review_jobs_completed"].rows == 1
    assert by_id["memory_review_cleanup_events"].rows == 1
    assert by_id["conversation_context_epochs_legacy"].rows == 5

    with connect_sqlite(db_path) as conn:
        assert {r[0] for r in conn.execute("SELECT task_id FROM delegated_tasks").fetchall()} == {
            "dt_old_open",
            "dt_fresh_done",
        }
        assert {r[0] for r in conn.execute("SELECT parent_task_id FROM delegation_waits").fetchall()} == {
            "p_open",
            "p_fresh",
        }
        assert {r[0] for r in conn.execute("SELECT handback_id FROM worker_task_handbacks").fetchall()} == {
            "hb_redisp_open",
            "hb_received",
        }
        assert {r[0] for r in conn.execute("SELECT task_id FROM runtime_task_cancellations").fetchall()} == {"c_new"}
        assert {r[0] for r in conn.execute("SELECT grant_id FROM access_grants").fetchall()} == {
            "g_lasting_old_revoked",
            "g_task_active",
        }
        assert {r[0] for r in conn.execute("SELECT notice_id FROM access_notices").fetchall()} == {
            "n_disabled_unread",
            "n_role_partial",
            "n_role_empty_recipients",
            "n_unsynced_team",
        }
        assert {r[0] for r in conn.execute("SELECT workflow_id FROM access_workflows_v2").fetchall()} == {
            "wf_old_waiting",
            "wf_fresh_complete",
        }
        assert {r[0] for r in conn.execute("SELECT run_id FROM tool_setup_runs").fetchall()} == {
            "ts_old_wait",
            "ts_fresh_stop",
        }
        # Knowledge pages & revisions are NEVER deleted.
        assert conn.execute("SELECT COUNT(*) FROM knowledge_pages").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM knowledge_revisions").fetchone()[0] == 1
        assert {r[0] for r in conn.execute("SELECT event_id FROM knowledge_write_events").fetchall()} == {"ke_new"}
        assert {r[0] for r in conn.execute("SELECT contribution_id FROM knowledge_contributions").fetchall()} == {"kc_old_pend"}
        assert {r[0] for r in conn.execute("SELECT note_id FROM knowledge_notes").fetchall()} == {"kn_old_open"}
        assert {r[0] for r in conn.execute("SELECT review_job_id FROM memory_review_jobs").fetchall()} == {"mr_old_claimed"}
        assert {r[0] for r in conn.execute("SELECT event_id FROM memory_review_cleanup_events").fetchall()} == {"mrc_new"}
        epochs_left = [
            r[0]
            for r in conn.execute(
                "SELECT epoch_index FROM conversation_context_epochs ORDER BY epoch_index ASC"
            ).fetchall()
        ]
        assert epochs_left == list(range(6, 26))

    # Avoid unused warning for repo instances that ensured schema creation.
    assert delegated_repo is not None and access_repo is not None


def test_manager_retention_rules_declare_postgres_advisory_lock_keys_and_pass_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: access, knowledge, and delegated-task rules pass their repository write lock keys."""
    from storage.postgres_connection import (
        ACCESS_STORE_WRITE_LOCK_KEY,
        DELEGATED_TASKS_WRITE_LOCK_KEY,
        KNOWLEDGE_WRITE_LOCK_KEY,
    )
    import storage.manager_retention as manager_retention
    import storage.retention_runner as retention_runner

    rules = {r.rule_id: r for r in rules_for_owner(RetentionProcess.MANAGER)}
    assert rules["access_events_allowed"].postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rules["access_events_audit"].postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rules["access_requests_decided"].postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rules["access_grants_ended_task"].postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rules["access_notices_read"].postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rules["knowledge_write_events"].postgres_write_lock_key == KNOWLEDGE_WRITE_LOCK_KEY
    assert rules["knowledge_contributions_decided"].postgres_write_lock_key == KNOWLEDGE_WRITE_LOCK_KEY
    assert rules["knowledge_notes_resolved"].postgres_write_lock_key == KNOWLEDGE_WRITE_LOCK_KEY
    assert rules["delegated_tasks"].postgres_write_lock_key == DELEGATED_TASKS_WRITE_LOCK_KEY

    settings = _settings(tmp_path, "locks.db")
    AccessRepository(settings)
    SqliteKnowledgeRepository(str(settings.sqlite_path))
    # Seed 1 eligible row in access_events and 1 in knowledge_write_events so F5 opens write
    # transactions only for non-empty deletes and passes the repository write_lock_key (C06).
    with connect_sqlite(str(settings.sqlite_path)) as conn:
        conn.execute(
            "INSERT INTO access_events(event_id, team_id, sequence, kind, payload_json, recorded_at) "
            "VALUES ('ev_lock_allow', ?, 1, 'decision', ?, ?), "
            "       ('ev_lock_deny', ?, 2, 'decision', ?, ?)",
            (
                TEAM_ID,
                json.dumps({"detail": {"allowed": True}}),
                _iso(120),
                TEAM_ID,
                json.dumps({"detail": {"allowed": False}}),
                _iso(120),
            ),
        )
        conn.execute(
            "INSERT INTO knowledge_write_events(event_id, team_id, action, outcome, actor_kind, actor_id, created_at_utc) "
            "VALUES ('kw_lock_old', ?, 'create', 'applied', 'person', 'usr_1', ?)",
            (TEAM_ID, _iso(120)),
        )
        conn.commit()

    seen_keys: list[int | None] = []
    real_connect = retention_runner.connect_for_retention

    def _spy_connect(cfg, *, write_lock_key=None, logger_override=None):
        seen_keys.append(write_lock_key)
        return real_connect(cfg, write_lock_key=write_lock_key, logger_override=logger_override)

    monkeypatch.setattr(retention_runner, "connect_for_retention", _spy_connect)
    monkeypatch.setattr(manager_retention, "connect_for_retention", _spy_connect)

    _run_manager_rules(
        settings,
        {"access_events_allowed", "access_events_audit", "knowledge_write_events"},
        tmp_path=tmp_path,
        dry_run=False,
    )
    assert ACCESS_STORE_WRITE_LOCK_KEY in seen_keys
    assert KNOWLEDGE_WRITE_LOCK_KEY in seen_keys


def test_c13_c14_c15_snapshot_turn_order_owner_effective_roles_and_schedule_occurrence_handback_guard(
    tmp_path: Path,
) -> None:
    """Verify C13 (through_turn_index ranking), C14 (owner->admin effective_roles), and C15 (schedule_occurrences guard)."""
    from storage.schedule_occurrences import ensure_occurrence_schema

    settings = _settings(tmp_path, "c13_14_15.db")
    db_path = str(settings.sqlite_path)
    SqliteMemoryGraphRepository(db_path)
    AccessRepository(settings)
    WorkerHandbackRepository(settings)
    DelegatedTaskRepository(settings)

    with connect_sqlite(db_path) as conn:
        ensure_occurrence_schema(conn)

        # C13: two snapshots with identical created_at but different through_turn_index.
        # UUID 'snap_a_high_turn' sorts alphabetically BEFORE 'snap_z_low_turn', so
        # ordering by snapshot_id alone would wrongly delete the higher-turn snapshot.
        same_ts = _iso(5)
        conn.execute(
            "INSERT INTO task_state_snapshots(snapshot_id, task_id, conversation_id, through_turn_index, created_at) "
            "VALUES ('snap_a_high_turn', 't_tie', 'c1', 9, ?), ('snap_z_low_turn', 't_tie', 'c1', 2, ?)",
            (same_ts, same_ts),
        )

        # C14: active owner has raw roles=['owner'] (without explicit 'admin') and has NOT read
        # an admin-role notice; another admin has read it -> notice MUST stay unread/kept.
        conn.execute("INSERT INTO access_people_synced(team_id, synced_at) VALUES (?, ?)", (TEAM_ID, _iso(1)))
        owner_only = TeamPersonV1(
            team_id=TEAM_ID,
            person_id="usr_owner_only",
            person_ref=new_person_ref(),
            standing=PersonStanding.ACTIVE,
            roles=("owner",),
            changed_at_utc=NOW,
        )
        admin_reader = TeamPersonV1(
            team_id=TEAM_ID,
            person_id="usr_admin_reader",
            person_ref=new_person_ref(),
            standing=PersonStanding.ACTIVE,
            roles=("admin",),
            changed_at_utc=NOW,
        )
        for person in (owner_only, admin_reader):
            conn.execute(
                "INSERT INTO access_people(team_id, person_id, payload_json, changed_at, person_ref) "
                "VALUES (?, ?, ?, ?, ?)",
                (TEAM_ID, person.person_id, person.model_dump_json(), _iso(1), person.person_ref),
            )
        admin_notice = AccessNoticeV1(
            notice_id="n_admin_owner_check",
            team_id=TEAM_ID,
            kind=AccessNoticeKind.DATABASE_ROW_RETENTION,
            recipient_roles=("admin",),
            title="Admin notice",
            summary="Summary",
            created_at_utc=NOW - timedelta(days=200),
        )
        conn.execute(
            "INSERT INTO access_notices(notice_id, team_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (admin_notice.notice_id, TEAM_ID, admin_notice.model_dump_json(), admin_notice.created_at_utc.isoformat()),
        )
        conn.execute(
            "INSERT INTO access_notice_reads(notice_id, person_id, read_at) VALUES (?, 'usr_admin_reader', ?)",
            (admin_notice.notice_id, _iso(199)),
        )

        # C15: redispatched handbacks for scheduled runs (no delegated_tasks row):
        # one has an unfinished schedule_occurrences row (finished_at IS NULL -> MUST STAY),
        # one has a finished schedule_occurrences row (finished_at IS NOT NULL -> PRUNED).
        conn.execute(
            "INSERT INTO schedule_occurrences(occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id, state, due_at, admitted_at, finished_at, payload_json) "
            "VALUES ('occ_open', 'sched_1', 'sched_task_open', ?, 'usr_owner_only', 'w1', 'admitted', ?, ?, NULL, '{}'), "
            "       ('occ_done', 'sched_1', 'sched_task_done', ?, 'usr_owner_only', 'w1', 'finished', ?, ?, ?, '{}')",
            (TEAM_ID, _iso(40), _iso(40), TEAM_ID, _iso(40), _iso(40), _iso(39)),
        )
        for hb_id, task_id in (("hb_sched_open", "sched_task_open"), ("hb_sched_done", "sched_task_done")):
            conn.execute(
                "INSERT INTO worker_task_handbacks(handback_id, team_id, task_id, worker_agent_id, "
                "disposition, status, received_at, updated_at, payload_json) "
                "VALUES (?, ?, ?, 'w1', 'interrupted', ?, ?, ?, '{}')",
                (hb_id, TEAM_ID, task_id, HANDBACK_STATUS_REDISPATCHED, _iso(40), _iso(40)),
            )
        conn.commit()

    res = _run_manager_rules(
        settings,
        {"task_state_snapshots_cap", "access_notices_read", "worker_task_handbacks"},
        tmp_path=tmp_path,
        dry_run=False,
    )
    assert res.succeeded is True

    with connect_sqlite(db_path) as conn:
        # C13: higher through_turn_index (9) kept, lower (2) removed.
        snaps = [r[0] for r in conn.execute("SELECT snapshot_id FROM task_state_snapshots").fetchall()]
        assert snaps == ["snap_a_high_turn"]

        # C14: admin notice kept because owner has not read it yet.
        notices = [r[0] for r in conn.execute("SELECT notice_id FROM access_notices").fetchall()]
        assert notices == ["n_admin_owner_check"]

        # C15: unfinished schedule occurrence handback kept, finished one pruned.
        handbacks = [r[0] for r in conn.execute("SELECT handback_id FROM worker_task_handbacks").fetchall()]
        assert handbacks == ["hb_sched_open"]


def test_f4_f5_f14_quiet_thread_epochs_zero_write_lock_steady_state_and_keep_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4, F5, F14: quiet_scheduled_runs locks + cleans epochs, steady-state takes 0 write locks, 0 keeps forever."""
    from storage.postgres_connection import CONVERSATION_TAG_WRITE_LOCK_KEY
    import storage.manager_retention as manager_retention
    import storage.retention_runner as retention_runner

    settings = _settings(tmp_path, "f4_f5_f14.db")
    db_path = str(settings.sqlite_path)
    SqliteConversationRepository(db_path, artifacts_dir=str(tmp_path / "artifacts"))
    AccessRepository(settings)

    # F4: quiet_scheduled_runs declares CONVERSATION_TAG_WRITE_LOCK_KEY and conversation_context_epochs.
    quiet_rule = next(r for r in rules_for_owner(RetentionProcess.MANAGER) if r.rule_id == "quiet_scheduled_runs")
    assert quiet_rule.postgres_write_lock_key == CONVERSATION_TAG_WRITE_LOCK_KEY
    assert "conversation_context_epochs" in quiet_rule.related_tables

    # F5: access_events_kind_recorded index exists.
    with connect_sqlite(db_path) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'access_events'"
            ).fetchall()
        }
        assert "access_events_kind_recorded" in indexes

        # Seed a quiet timer thread with an attached conversation_context_epochs row and an old ALLOWED event.
        conn.execute(
            "INSERT INTO conversation_threads(conversation_id, team_id, owner_agent_id, created_at, updated_at) "
            "VALUES ('conv_timer_ep', ?, 'agent_lead', ?, ?)",
            (TEAM_ID, _iso(30), _iso(30)),
        )
        conn.execute(
            "INSERT INTO conversation_task_links(conversation_id, task_id, turn_index, owner_agent_id, "
            "requester_type, delivery_state, task_status, created_at, updated_at) "
            "VALUES ('conv_timer_ep', 'task_timer_ep', 1, 'agent_lead', 'timer_req', 'suppressed', 'completed', ?, ?)",
            (_iso(30), _iso(30)),
        )
        conn.execute(
            "INSERT INTO conversation_context_epochs(context_epoch_id, conversation_id, epoch_index, "
            "through_turn_index, preserved_suffix_start_turn, created_at) "
            "VALUES ('ep_orphan', 'conv_timer_ep', 1, 1, 1, ?)",
            (_iso(30),),
        )
        conn.execute(
            "INSERT INTO access_events(event_id, team_id, sequence, kind, payload_json, recorded_at) "
            "VALUES ('ev_allow_zero', ?, 1, 'decision', ?, ?), "
            "       ('ev_deny_zero', ?, 2, 'decision', ?, ?)",
            (
                TEAM_ID,
                json.dumps({"detail": {"allowed": True}}),
                _iso(120),
                TEAM_ID,
                json.dumps({"detail": {"allowed": False}}),
                _iso(120),
            ),
        )
        conn.commit()

    # F14: quiet_scheduled_runs_days=0 and audit_history_days=0 skip rules and leave rows untouched.
    zero_res = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=[
            r
            for r in rules_for_owner(RetentionProcess.MANAGER)
            if r.rule_id in {"quiet_scheduled_runs", "access_events_allowed", "access_events_audit"}
        ],
        handlers=build_manager_retention_handlers(settings),
        group_days={
            RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: 0,
            RetentionSettingGroup.AUDIT_AND_ACCESS.value: 0,
        },
        dry_run_override=False,
        now=NOW,
    )
    by_zero = {o.rule_id: o for o in zero_res.outcomes}
    assert by_zero["quiet_scheduled_runs"].skipped is True
    assert by_zero["access_events_allowed"].skipped is True
    assert by_zero["access_events_audit"].skipped is True
    with connect_sqlite(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_task_links").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM access_events").fetchone()[0] == 2

    # F4: when quiet_scheduled_runs runs, emptied timer thread and its conversation_context_epochs are removed.
    live_res = _run_manager_rules(
        settings,
        {"quiet_scheduled_runs", "access_events_allowed", "access_events_audit"},
        tmp_path=tmp_path,
        dry_run=False,
    )
    by_live = {o.rule_id: o for o in live_res.outcomes}
    assert by_live["quiet_scheduled_runs"].rows == 1
    assert by_live["quiet_scheduled_runs"].related_rows.get("conversation_threads") == 1
    assert by_live["quiet_scheduled_runs"].related_rows.get("conversation_context_epochs") == 1
    with connect_sqlite(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversation_threads").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conversation_context_epochs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM access_events").fetchone()[0] == 0

    # F5: on a steady-state pass with 0 eligible rows, no handler calls conn.begin_write().
    begin_write_calls = 0
    real_connect = retention_runner.connect_for_retention

    class _WriteSpyConn:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

        def begin_write(self):
            nonlocal begin_write_calls
            begin_write_calls += 1
            return self._inner.begin_write()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    def _spy_connect(st, **kwargs):
        return _WriteSpyConn(real_connect(st, **kwargs))

    monkeypatch.setattr(retention_runner, "connect_for_retention", _spy_connect)
    monkeypatch.setattr(manager_retention, "connect_for_retention", _spy_connect)
    steady = _run_manager_rules(
        settings,
        {
            "quiet_scheduled_runs",
            "task_state_snapshots_cap",
            "access_events_allowed",
            "access_events_audit",
            "access_requests_decided",
            "access_grants_ended_task",
            "access_notices_read",
            "conversation_context_epochs_legacy",
        },
        tmp_path=tmp_path,
        dry_run=False,
    )
    assert steady.succeeded is True
    assert begin_write_calls == 0


def test_f2_postgres_dialect_database_row_hermetic_all_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: exercise manager, execution, gateway, and activity retention with POSTGRES dialect + real DatabaseRow."""
    import re
    from storage.activity_collector_repository import (
        SqliteActivityCollectorRepository,
        build_activity_collector_retention_handlers,
    )
    from storage.execution_retention import build_execution_retention_handlers
    from storage.gateway_retention import build_gateway_retention_handlers
    from storage.gateway_state_repository import SqliteGatewayStateRepository
    from storage.postgres_connection import DatabaseRow
    from storage.sql_dialect import POSTGRES
    import storage.activity_collector_repository as act_repo_mod
    import storage.execution_retention as exec_ret_mod
    import storage.gateway_retention as gw_ret_mod
    import storage.manager_retention as mgr_ret_mod
    import storage.retention_runner as runner_mod
    from custom_messages.contracts.activity_v1 import TaskActivityEvent
    from storage.execution_control_repository import SqliteExecutionControlRepository

    artifacts_dir = tmp_path / "pg_artifacts"

    mgr_settings = _settings(tmp_path, "pg_mgr.db")
    gw_settings = _settings(tmp_path, "pg_gw.db")
    act_settings = _settings(tmp_path, "pg_act.db")
    mgr_db = str(mgr_settings.sqlite_path)
    gw_db = str(gw_settings.sqlite_path)
    act_db = str(act_settings.sqlite_path)

    SqliteConversationRepository(mgr_db, artifacts_dir=str(tmp_path / "conv_art"))
    AccessRepository(mgr_settings)
    SqliteExecutionControlRepository(mgr_db)
    SqliteGatewayStateRepository(gw_db)
    act_repo = SqliteActivityCollectorRepository(act_db)

    # Seed rows for all 5 F2 unpacking sites (quiet_scheduled_runs, access_requests_decided,
    # access_grants_ended_task, access_notices_read, execution_run_attempts) + gateway + activity.
    with connect_sqlite(mgr_db) as conn:
        conn.execute(
            "INSERT INTO conversation_threads(conversation_id, team_id, owner_agent_id, created_at, updated_at) "
            "VALUES ('pg_conv', ?, 'agent_lead', ?, ?)",
            (TEAM_ID, _iso(30), _iso(30)),
        )
        conn.execute(
            "INSERT INTO conversation_task_links(conversation_id, task_id, turn_index, owner_agent_id, "
            "requester_type, delivery_state, task_status, created_at, updated_at) "
            "VALUES ('pg_conv', 'pg_task', 7, 'agent_lead', 'timer_req', 'suppressed', 'completed', ?, ?)",
            (_iso(30), _iso(30)),
        )
        conn.execute(
            "INSERT INTO conversation_turn_tags(conversation_id, turn_index, tag, team_id, source, status, created_at, updated_at) "
            "VALUES ('pg_conv', 7, 'quiet', ?, 'agent', 'active', ?, ?)",
            (TEAM_ID, _iso(30), _iso(30)),
        )
        conn.execute(
            "INSERT INTO conversation_context_epochs(context_epoch_id, conversation_id, epoch_index, "
            "through_turn_index, preserved_suffix_start_turn, created_at) "
            "VALUES ('pg_ep', 'pg_conv', 1, 7, 7, ?)",
            (_iso(30),),
        )
        conn.execute(
            "INSERT INTO access_change_plans(change_id, team_id, kind, plan_digest, payload_json, created_at) "
            "VALUES ('pg_plan', ?, 'runtime_settings', 'dig', '{}', ?)",
            (TEAM_ID, _iso(120)),
        )
        conn.execute(
            "INSERT INTO access_requests(request_id, team_id, status, task_id, payload_json, created_at) "
            "VALUES ('pg_req', ?, 'denied', 't1', ?, ?)",
            (TEAM_ID, json.dumps({"decided_at_utc": _iso(120), "change": {"change_id": "pg_plan"}}), _iso(120)),
        )
        conn.execute(
            "INSERT INTO access_grants(grant_id, team_id, subject_kind, subject_id, status, revoked_at, payload_json, created_at) "
            "VALUES ('pg_grant', ?, 'agent', 'w1', 'revoked', ?, ?, ?)",
            (TEAM_ID, _iso(120), json.dumps({"lifetime": GrantLifetime.TASK.value}), _iso(130)),
        )
        conn.execute(
            "INSERT INTO access_people_synced(team_id, synced_at) VALUES (?, ?)",
            (TEAM_ID, _iso(1)),
        )
        person = TeamPersonV1(
            team_id=TEAM_ID,
            person_id="usr_pg",
            person_ref=new_person_ref(),
            roles=("admin",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=NOW,
        )
        conn.execute(
            "INSERT INTO access_people(team_id, person_id, payload_json, changed_at, person_ref) "
            "VALUES (?, ?, ?, ?, ?)",
            (TEAM_ID, person.person_id, person.model_dump_json(), _iso(1), person.person_ref),
        )
        notice = AccessNoticeV1(
            notice_id="pg_notice",
            team_id=TEAM_ID,
            kind=AccessNoticeKind.DATABASE_ROW_RETENTION,
            recipient_roles=("admin",),
            title="Notice",
            summary="Summary",
            created_at_utc=NOW - timedelta(days=200),
        )
        conn.execute(
            "INSERT INTO access_notices(notice_id, team_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (notice.notice_id, TEAM_ID, notice.model_dump_json(), notice.created_at_utc.isoformat()),
        )
        conn.execute(
            "INSERT INTO access_notice_reads(notice_id, person_id, read_at) VALUES ('pg_notice', 'usr_pg', ?)",
            (_iso(199),),
        )
        conn.execute(
            "INSERT INTO execution_run_attempts(run_id, occurrence_id, job_id, team_id, owner_scope_kind, "
            "owner_id, status, fence, lease_owner, lease_token, lease_expires_at_utc, scheduled_for_utc, record_json) "
            "VALUES ('pg_run', 'occ1', 'job1', ?, 'team', ?, 'succeeded', 1, NULL, NULL, NULL, ?, ?)",
            (TEAM_ID, TEAM_ID, _iso(90), json.dumps({"finished_at_utc": _iso(90)})),
        )
        conn.commit()

    with connect_sqlite(gw_db) as conn:
        conn.execute(
            "INSERT INTO gateway_user_events(event_id, event_type, canonical_user_id, payload_json, created_at_utc) "
            "VALUES ('pg_gw_ev', 'login', 'usr_pg', '{}', ?)",
            (_iso(120),),
        )
        conn.commit()

    act_repo.upsert_events(
        [
            TaskActivityEvent(
                activity_event_id="pg_act_old",
                created_at=_iso(60),
                sequence=1,
                team_id=TEAM_ID,
                top_level_task_id="t1",
                task_id="t1",
                agent_id="a1",
                agent_name="Agent",
                activity_type="tool_phase",
                stage="running",
                summary="Old",
                user_visible=True,
                details={"k": 1},
            )
        ]
    )

    for_update_seen: list[str] = []

    class _FakePgCursor:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.rowcount = inner.rowcount
            self._cols = [d[0] for d in (inner.description or ())]

        def fetchone(self):
            row = self._inner.fetchone()
            return DatabaseRow(self._cols, tuple(row)) if row is not None else None

        def fetchall(self):
            return [DatabaseRow(self._cols, tuple(r)) for r in self._inner.fetchall()]

    class _FakePgConn:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

        def begin_write(self):
            return self._inner.begin_write()

        def commit(self):
            return self._inner.commit()

        def execute(self, sql: str, params=()):
            # Emulate PostgreSQL information_schema, %s binds, and FOR UPDATE on top of SQLite.
            if "information_schema.tables" in sql:
                cur = self._inner.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
                    tuple(params),
                )
                return _FakePgCursor(cur)
            if "information_schema.columns" in sql:
                table_name, col_name = params[0], params[1]
                cols = [r[1] for r in self._inner.execute(f"PRAGMA table_info({table_name})").fetchall()]
                cur = self._inner.execute("SELECT 1 WHERE ?", (1 if col_name in cols else 0,))
                return _FakePgCursor(cur)
            translated = sql
            if "FOR UPDATE" in translated:
                for_update_seen.append(translated)
                translated = translated.replace(" FOR UPDATE", "")
            translated = translated.replace("%s", "?")
            translated = re.sub(r"\bANY\(\?\)", "IN (?)", translated)
            cur = self._inner.execute(translated, tuple(params))
            return _FakePgCursor(cur)

    def _fake_pg_connect(st: StorageSettings, **_kwargs):
        return _FakePgConn(connect_sqlite(str(st.sqlite_path)))

    for mod in (runner_mod, mgr_ret_mod, exec_ret_mod, gw_ret_mod, act_repo_mod):
        if hasattr(mod, "storage_dialect"):
            monkeypatch.setattr(mod, "storage_dialect", lambda _st: POSTGRES)
        if hasattr(mod, "connect_for_retention"):
            monkeypatch.setattr(mod, "connect_for_retention", _fake_pg_connect)

    mgr_rules = [
        r
        for r in rules_for_owner(RetentionProcess.MANAGER)
        if r.rule_id
        in {
            "quiet_scheduled_runs",
            "access_requests_decided",
            "access_grants_ended_task",
            "access_notices_read",
            "execution_run_attempts",
        }
    ]
    mgr_handlers = {
        **build_manager_retention_handlers(mgr_settings),
        **build_execution_retention_handlers(mgr_settings, artifacts_dir=artifacts_dir),
    }
    mgr_res = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=mgr_rules,
        handlers=mgr_handlers,
        group_days={
            RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: 14,
            RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90,
            RetentionSettingGroup.EXECUTION_RECORDS.value: 60,
        },
        dry_run_override=False,
        now=NOW,
    )
    assert mgr_res.succeeded is True
    mgr_by_id = {o.rule_id: o for o in mgr_res.outcomes}
    assert mgr_by_id["quiet_scheduled_runs"].rows == 1
    assert mgr_by_id["quiet_scheduled_runs"].related_rows.get("conversation_turn_tags") == 1
    assert mgr_by_id["quiet_scheduled_runs"].related_rows.get("conversation_threads") == 1
    assert mgr_by_id["quiet_scheduled_runs"].related_rows.get("conversation_context_epochs") == 1
    assert mgr_by_id["access_requests_decided"].rows == 1
    assert mgr_by_id["access_requests_decided"].related_rows.get("access_change_plans") == 1
    assert mgr_by_id["access_grants_ended_task"].rows == 1
    assert mgr_by_id["access_notices_read"].rows == 1
    assert mgr_by_id["execution_run_attempts"].rows == 1
    assert any("conversation_threads" in q for q in for_update_seen)

    gw_res = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=rules_for_owner(RetentionProcess.GATEWAY),
        handlers=build_gateway_retention_handlers(gw_settings),
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        dry_run_override=False,
        now=NOW,
    )
    assert gw_res.succeeded is True
    assert next(o for o in gw_res.outcomes if o.rule_id == "gateway_user_events").rows == 1

    act_res = run_retention_pass(
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        rules=rules_for_owner(RetentionProcess.ACTIVITY_COLLECTOR),
        handlers=build_activity_collector_retention_handlers(act_settings),
        group_days={RetentionSettingGroup.ACTIVITY_EVENTS.value: 45},
        dry_run_override=False,
        now=NOW,
    )
    assert act_res.succeeded is True
    assert act_res.outcomes[0].rows == 1


