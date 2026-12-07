"""Phase 4 Step 8 CP4 tests: team_services.shared_work read handlers (count, list, check).

Covers:
- Sender role, session, root_task authority token, schedule-permit rejection, person standing,
  and custody holder verification.
- shared_work.count: same-person filtering, scheduled_runs, holding_claims,
  waiting_in_this_request, and empty count for team maintenance.
- shared_work.list: this_request claims & waits across tasks, pagination (offset/limit/total/
  next_offset omitted on last page), C04 derived states (running, queued, waiting_for_person,
  waiting_for_workers, waiting_for_request without mutating change_requests.state), and empty
  requests list for team maintenance.
- shared_work.check: hierarchy relations (exact, above, below), Revision 5 person-space
  isolation, §7.7 privacy (another_member reveals only whose='another_member'; team_maintenance
  reveals reason/note text), access-first enforcement (personal folders, private objectives/
  schedules, real Cedar AccessService folder/account checks without consuming one-time grants),
  invalid/duplicate keys, and can_wait accuracy including Revision 5 earlier-waiter loop detection.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.folders import person_folder_id
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantKind,
    GrantLifetime,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
    new_person_ref,
)
from custom_messages.contracts.access_v2 import GrantV1
from custom_messages.enums import ObjectiveStatus
from custom_messages.records.objectives import ObjectiveRecord
from hashlib import sha256
import json
from custom_messages.wire.authority_bindings import (
    UNVOUCHED_RUN_CONTEXT_PREFIX,
    schedule_permit_binding_id,
)
from custom_messages.wire.frame import ReplayKey, VerifiedFrame
from custom_messages.wire.refusals import FrameRefused
from storage.access_repository import AccessRepository
from storage.backends import STORAGE_BACKEND_SQLITE
from storage.change_ledger import RequestState, open_request
from storage.config import SqliteStorageSettings, StorageSettings
from storage.coordination_repository import (
    NoteState,
    RESOURCE_NOTES_TABLE,
    RequestKind,
    create_coordination_repository,
    format_storage_utc,
    insert_claim_tx,
    insert_wait_tx,
    lock_team_coordination,
    update_request_registry_metadata,
)
from storage.objective_repository import create_objective_repository
from storage.schedule_repository import RowWrite, create_schedule_repository
from storage.sql_dialect import SQLITE
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.shared_work import SHARED_WORK_KINDS, SharedWorkOperations

TEAM = "team_sw_cp4"
ALICE = "person_alice"
BOB = "person_bob"
ADMIN = "person_admin"
ALICE_REF = new_person_ref()
BOB_REF = new_person_ref()
ADMIN_REF = new_person_ref()
DISABLED_REF = new_person_ref()
NOW = datetime(2026, 12, 7, 19, 0, 0, tzinfo=timezone.utc)


class _FakePeople(PeopleDirectory):
    """Lightweight in-memory PeopleDirectory for unit tests."""

    def __init__(self, team_id: str, records: dict[str, PersonNow]) -> None:
        self.team_id = team_id
        self._records = records

    def person_by_ref(self, ref: str) -> Optional[PersonNow]:
        return self._records.get(ref)


def _people() -> _FakePeople:
    return _FakePeople(
        TEAM,
        {
            ALICE_REF: PersonNow(
                person_id=ALICE,
                person_ref=ALICE_REF,
                roles=("member",),
                standing=PersonStanding.ACTIVE,
            ),
            BOB_REF: PersonNow(
                person_id=BOB,
                person_ref=BOB_REF,
                roles=("member",),
                standing=PersonStanding.ACTIVE,
            ),
            ADMIN_REF: PersonNow(
                person_id=ADMIN,
                person_ref=ADMIN_REF,
                roles=("admin", "member"),
                standing=PersonStanding.ACTIVE,
            ),
            DISABLED_REF: PersonNow(
                person_id="person_disabled",
                person_ref=DISABLED_REF,
                roles=("member",),
                standing=PersonStanding.DISABLED,
            ),
        },
    )


def _make_verified(
    *,
    kind: str,
    body: dict[str, Any],
    agent_id: str = "agent_lead_1",
    agent_type: str = "TeamArchitect",
    cert_roles: tuple[str, ...] = ("lead_host",),
    has_session: bool = True,
    root_task_id: str = "root_a",
    request_id: str = "req_a",
    person_ref: Optional[str] = ALICE_REF,
    schedule_id: Optional[str] = None,
    bound_type: str = "root_task",
    has_authority: bool = True,
) -> VerifiedFrame:
    frame = SimpleNamespace(
        message_id="019a0000-0000-7000-8000-000000000001",
        kind=kind,
        issuer=SimpleNamespace(installation="inst_1", team=TEAM, runtime="rt_1", agent=agent_id, session="sess_1"),
        audience=SimpleNamespace(installation="inst_1", team=TEAM, target="team", id=TEAM),
    )
    cert = SimpleNamespace(roles=cert_roles) if cert_roles else None
    session = SimpleNamespace(agent=agent_id, agent_type=agent_type, agent_role="lead") if has_session else None
    authority = None
    if has_authority:
        authority = SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type=bound_type, id=root_task_id, request_id=request_id),
                person=person_ref,
                schedule_id=schedule_id,
            )
        )
    body_digest = sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    idem_suffix = str(body.get("request_id") or "019a0000-0000-7000-8000-000000000001")
    idem_key = f"{kind}:{idem_suffix}"
    return VerifiedFrame(
        frame=frame,  # type: ignore[arg-type]
        body=body,
        raw={"kind": kind, "body": body, "idempotency_key": idem_key, "body_digest": body_digest},
        replay_key=ReplayKey(
            installation="inst_1",
            runtime="rt_1",
            membership_epoch=1,
            message_id=idem_key,
        ),
        frame_digest="0" * 64,
        certificate=cert,  # type: ignore[arg-type]
        authority=authority,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
    )


def _settings(tmp_path: Path, name: str = "sw_cp4.db") -> StorageSettings:
    return StorageSettings(
        backend=STORAGE_BACKEND_SQLITE,
        sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
    )


def _claim_custody_task(
    custody: TeamCustodyRepository,
    *,
    task_id: str,
    root_task_id: str,
    holder_agent_id: str,
    person_ref: Optional[str] = ALICE_REF,
    parent_task_id: Optional[str] = None,
    progress_state: Optional[str] = None,
    queued_only: bool = False,
) -> None:
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_task_id,
            parent_task_id=parent_task_id,
            request_id=f"req_{root_task_id}",
            task_number=1,
            origin="gateway_chat",
            requester_id="gateway_1",
            requester_target="gateway",
            target_kind="agent",
            target_id=holder_agent_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token=None,
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
    )
    if not queued_only:
        custody.process_claim(
            team_id=TEAM,
            task_id=task_id,
            claimant_agent_id=holder_agent_id,
            claimant_runtime_id="rt_1",
            claimant_agent_type="TeamArchitect",
            claimant_roles=frozenset({"lead_host"}),
            claimant_agent_types=frozenset({"TeamArchitect"}),
            claimant_session_role="lead",
            custody_window={"started_at": NOW.isoformat(), "ends_at": (NOW + timedelta(minutes=10)).isoformat()},
            now=NOW,
        )
    if progress_state is not None:
        with custody._connect() as conn:
            conn.begin_write()
            conn.execute(
                "UPDATE team_services_task_custody SET progress_state = ? WHERE team_id = ? AND task_id = ?",
                (progress_state, TEAM, task_id),
            )
            conn.commit()


def _insert_note(
    conn: Any,
    *,
    note_id: str,
    resource_key: str,
    person_scope: str,
    request_id: str,
    root_task_id: str,
    person_id: str,
    agent_id: str,
    task_id: str,
    text: str,
    written_at: datetime,
    expires_at: str = "",
) -> None:
    conn.execute(
        f"INSERT INTO {RESOURCE_NOTES_TABLE} "
        "(team_id, note_id, resource_key, person_scope, request_id, root_task_id, person_id, "
        "agent_id, task_id, text, written_at_utc, expires_at_utc, state) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            TEAM,
            note_id,
            resource_key,
            person_scope,
            request_id,
            root_task_id,
            person_id,
            agent_id,
            task_id,
            text,
            format_storage_utc(written_at),
            expires_at,
            NoteState.ACTIVE.value,
        ),
    )


def test_cp4_authorization_and_custody_holder_checks(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "auth.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")

    ops = SharedWorkOperations(coord, _people(), custody, clock=lambda: NOW)
    assert set(ops.family().handlers) == set(SHARED_WORK_KINDS)

    # 1. Gateway sender -> FrameRefused('wrong_sender') (C25).
    with pytest.raises(FrameRefused) as err_sender:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, cert_roles=("gateway",)))
    assert err_sender.value.code == "wrong_sender"

    # 2. Missing session, missing authority, or schedule permit -> FrameRefused('bad_authority') (C25).
    with pytest.raises(FrameRefused) as err_sess:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, has_session=False))
    assert err_sess.value.code == "bad_authority"
    with pytest.raises(FrameRefused) as err_auth:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, has_authority=False))
    assert err_auth.value.code == "bad_authority"
    permit_id = schedule_permit_binding_id("sched_1")
    with pytest.raises(FrameRefused) as err_perm:
        ops.answer(
            _make_verified(kind="shared_work.count", body={"task_id": "task_a"}, root_task_id=permit_id, request_id=permit_id)
        )
    assert err_perm.value.code == "bad_authority"

    # 3. Custody holder mismatch, root_task mismatch, person_ref mismatch, and untracked child -> bad_authority (C25).
    with pytest.raises(FrameRefused) as err_holder:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, agent_id="agent_other_2"))
    assert err_holder.value.code == "bad_authority"
    with pytest.raises(FrameRefused) as err_root:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, root_task_id="root_wrong"))
    assert err_root.value.code == "bad_authority"
    with pytest.raises(FrameRefused) as err_person_ref:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}, person_ref=BOB_REF))
    assert err_person_ref.value.code == "bad_authority"
    with pytest.raises(FrameRefused) as err_untracked_child:
        ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "child_untracked"}, root_task_id="root_a"))
    assert err_untracked_child.value.code == "bad_authority"

    # 4. Untracked legacy root where token_root_id == task_id succeeds (sibling C30 rule).
    untracked_root = ops.answer(
        _make_verified(kind="shared_work.count", body={"task_id": "legacy_root_1"}, root_task_id="legacy_root_1")
    )
    assert untracked_root["outcome"] == "ok"

    # 5. Unknown or disabled person -> not_allowed (custody matches person_ref).
    _claim_custody_task(
        custody, task_id="task_unk", root_task_id="root_unk", holder_agent_id="agent_lead_1", person_ref="unknown_ref"
    )
    res = ops.answer(
        _make_verified(kind="shared_work.count", body={"task_id": "task_unk"}, root_task_id="root_unk", person_ref="unknown_ref")
    )
    assert res["outcome"] == "not_allowed"
    _claim_custody_task(
        custody, task_id="task_dis", root_task_id="root_dis", holder_agent_id="agent_lead_1", person_ref=DISABLED_REF
    )
    res = ops.answer(
        _make_verified(kind="shared_work.count", body={"task_id": "task_dis"}, root_task_id="root_dis", person_ref=DISABLED_REF)
    )
    assert res["outcome"] == "not_allowed"

    # 6. Valid holder + authority succeeds.
    res = ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}))
    assert res == {
        "outcome": "ok",
        "other_requests": 0,
        "scheduled_runs": 0,
        "holding_claims": 0,
        "waiting_in_this_request": 0,
    }


def test_cp4_count_and_list_with_derived_states_and_pagination(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "list.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)

    # Active caller task + several other open requests for Alice + one for Bob.
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")
    _claim_custody_task(custody, task_id="root_r1", root_task_id="root_r1", holder_agent_id="agent_lead_1")
    _claim_custody_task(custody, task_id="root_r2", root_task_id="root_r2", holder_agent_id="agent_lead_1", queued_only=True)
    _claim_custody_task(
        custody, task_id="root_r3", root_task_id="root_r3", holder_agent_id="agent_lead_1", progress_state="waiting"
    )
    _claim_custody_task(
        custody,
        task_id="child_r3",
        root_task_id="root_r3",
        parent_task_id="root_r3",
        holder_agent_id="agent_worker_1",
    )
    _claim_custody_task(
        custody, task_id="root_r4", root_task_id="root_r4", holder_agent_id="agent_lead_1", progress_state="waiting"
    )
    _claim_custody_task(custody, task_id="root_maint", root_task_id="root_maint", holder_agent_id="agent_sys_1", person_ref=None)

    with coord.connect() as conn:
        conn.begin_write()
        for req_id, root_id, person, kind, title, act, delta_s in (
            ("req_a", "root_a", ALICE, RequestKind.CHAT.value, "Current chat", "Working", 0),
            ("req_r1", "root_r1", ALICE, RequestKind.PARALLEL_THREAD.value, "Waiting on another request", "Paused", 40),
            ("req_r2", "root_r2", ALICE, RequestKind.SCHEDULED_RUN.value, "Hourly digest", "Queued", 30),
            ("req_r3", "root_r3", ALICE, RequestKind.OBJECTIVE_WORK.value, "Ship 0.10", "Delegating", 20),
            ("req_r4", "root_r4", ALICE, RequestKind.CHAT.value, "Needs approval", "Waiting", 10),
            ("req_bob", "root_bob", BOB, RequestKind.CHAT.value, "Bob secret thread", "Secret", 50),
        ):
            open_request(conn, SQLITE, team_id=TEAM, request_id=req_id, person_id=person, root_task_id=root_id, now=NOW)
            update_request_registry_metadata(
                conn,
                SQLITE,
                team_id=TEAM,
                request_id=req_id,
                kind=kind,
                title=title,
                last_activity=act,
                last_activity_at=NOW + timedelta(seconds=delta_s),
            )
        lock_team_coordination(conn, SQLITE, TEAM)
        # req_a owns 2 claims (from two different tasks of req_a) and 2 waits (one resource, one request).
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_a1", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="agent_lead_1", task_id="task_a", reason="Editing spec",
            resources=["file:team/spec.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_a2", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="agent_worker_1", task_id="task_a_sub", reason="Updating roadmap",
            resources=["record:knowledge_page:team:roadmap"], created_at=NOW + timedelta(seconds=5),
            ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_a_res", request_id="req_a", root_task_id="root_a",
            task_id="task_a_w1", person_id=ALICE, agent_id="agent_worker_2", target_type="resource",
            resource_key="file:team/budget.csv", reason="Need budget", created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_a_req", request_id="req_a", root_task_id="root_a",
            task_id="task_a_w2", person_id=ALICE, agent_id="agent_worker_3", target_type="request",
            target_root_task_id="root_r2", target_request_id="req_r2", reason="After digest",
            created_at=NOW + timedelta(seconds=2), ends_by=NOW + timedelta(minutes=30),
        )
        # req_r1 has an active wait -> C04 derived state must be 'waiting_for_request' while change_requests.state='open'!
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_r1", request_id="req_r1", root_task_id="root_r1",
            task_id="root_r1", person_id=ALICE, agent_id="agent_lead_1", target_type="resource",
            resource_key="file:team/spec.md", reason="Need spec", created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        # req_r2 holds a claim and left a note.
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_r2", request_id="req_r2", root_task_id="root_r2",
            person_id=ALICE, agent_id="agent_lead_1", task_id="root_r2", reason="Digest run",
            resources=["file:team/digest.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        _insert_note(
            conn, note_id="note_r2", resource_key="file:team/digest.md", person_scope="",
            request_id="req_r2", root_task_id="root_r2", person_id=ALICE, agent_id="agent_lead_1",
            task_id="root_r2", text="Halfway through digest", written_at=NOW,
        )
        # Team maintenance owns its own claim.
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_maint", request_id="req_maint", root_task_id="root_maint",
            person_id="", agent_id="agent_sys_1", task_id="root_maint", reason="Upkeep",
            resources=["file:agents/cache.json"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    ops = SharedWorkOperations(coord, _people(), custody=custody, clock=lambda: NOW)

    # 1. shared_work.count for Alice
    count_res = ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}))
    assert count_res == {
        "outcome": "ok",
        "other_requests": 4,
        "scheduled_runs": 1,
        "holding_claims": 1,
        "waiting_in_this_request": 2,
    }

    # 2. shared_work.list page 1 (limit=2) and page 2
    page1 = ops.answer(_make_verified(kind="shared_work.list", body={"task_id": "task_a", "offset": 0, "limit": 2}))
    assert page1["outcome"] == "ok"
    assert page1["total"] == 4
    assert page1["next_offset"] == 2
    assert page1["this_request"]["claims_total"] == 2
    assert [c["claim_id"] for c in page1["this_request"]["claims"]] == ["clm_a2", "clm_a1"]
    assert page1["this_request"]["waits_total"] == 2
    assert page1["this_request"]["waits"][1]["on"] == {
        "type": "request",
        "root_task_id": "root_r2",
        "title": "Hourly digest",
    }
    assert [r["root_task_id"] for r in page1["requests"]] == ["root_r1", "root_r2"]
    assert page1["requests"][0]["state"] == "waiting_for_request"
    assert page1["requests"][1]["state"] == "queued"
    assert page1["requests"][1]["claims_total"] == 1
    assert page1["requests"][1]["notes_total"] == 1

    # Verify C04: change_requests.state stayed 'open' (never overwritten by derived wire state).
    with coord.connect() as conn:
        st = conn.execute("SELECT state FROM change_requests WHERE request_id = ?", ("req_r1",)).fetchone()
    assert st is not None and str(st[0]) == RequestState.OPEN.value

    page2 = ops.answer(_make_verified(kind="shared_work.list", body={"task_id": "task_a", "offset": 2, "limit": 2}))
    assert page2["outcome"] == "ok"
    assert page2["total"] == 4
    assert "next_offset" not in page2
    assert [(r["root_task_id"], r["state"]) for r in page2["requests"]] == [
        ("root_r3", "waiting_for_workers"),
        ("root_r4", "waiting_for_person"),
    ]
    # Bob's request NEVER appears in Alice's list.
    assert all(r["root_task_id"] != "root_bob" for r in page1["requests"] + page2["requests"])

    # 3. Team maintenance: empty count line, own this_request claims, zero other requests (§7.7).
    maint_count = ops.answer(
        _make_verified(
            kind="shared_work.count",
            body={"task_id": "root_maint"},
            agent_id="agent_sys_1",
            root_task_id="root_maint",
            request_id="req_maint",
            person_ref=None,
        )
    )
    assert maint_count == {
        "outcome": "ok",
        "other_requests": 0,
        "scheduled_runs": 0,
        "holding_claims": 0,
        "waiting_in_this_request": 0,
    }
    maint_list = ops.answer(
        _make_verified(
            kind="shared_work.list",
            body={"task_id": "root_maint", "offset": 0, "limit": 10},
            agent_id="agent_sys_1",
            root_task_id="root_maint",
            request_id="req_maint",
            person_ref=None,
        )
    )
    assert maint_list["this_request"]["claims_total"] == 1
    assert maint_list["requests"] == []
    assert maint_list["total"] == 0


def test_cp4_check_privacy_hierarchy_person_space_and_loop_can_wait(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "check.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")
    _claim_custody_task(
        custody, task_id="task_maint", root_task_id="root_maint", holder_agent_id="agent_sys_1", person_ref=None
    )

    with coord.connect() as conn:
        conn.begin_write()
        for req_id, root_id, person, title in (
            ("req_a", "root_a", ALICE, "Alice primary"),
            ("req_a2", "root_a2", ALICE, "Alice report thread"),
            ("req_b", "root_b", BOB, "Bob waiting project"),
            ("req_b_other", "root_b_other", BOB, "Bob confidential project"),
            ("req_c", "root_c", BOB, "Bob second project"),
        ):
            open_request(conn, SQLITE, team_id=TEAM, request_id=req_id, person_id=person, root_task_id=root_id, now=NOW)
            update_request_registry_metadata(conn, SQLITE, team_id=TEAM, request_id=req_id, title=title, last_activity_at=NOW)

        lock_team_coordination(conn, SQLITE, TEAM)
        # Hierarchy: Alice's req_a2 claims folder file:team/reports/ (above q3.md).
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_a2_dir", request_id="req_a2", root_task_id="root_a2",
            person_id=ALICE, agent_id="agent_w1", task_id="task_a2", reason="Reorganizing reports",
            resources=["file:team/reports/"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        # Bob (req_b_other, not waiting on req_a) claims file:team/shared.md + leaves a confidential note.
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_bob_shared", request_id="req_b_other", root_task_id="root_b_other",
            person_id=BOB, agent_id="agent_b1", task_id="task_b_other", reason="Bob private reason",
            resources=["file:team/shared.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        _insert_note(
            conn, note_id="note_bob", resource_key="file:team/shared.md", person_scope="",
            request_id="req_b_other", root_task_id="root_b_other", person_id=BOB, agent_id="agent_b1",
            task_id="task_b_other", text="Bob private note text", written_at=NOW,
        )
        # Team maintenance claims file:team/maint.md + leaves a note (reason & text visible to everyone!).
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_maint_doc", request_id="req_maint", root_task_id="root_maint",
            person_id="", agent_id="agent_sys_1", task_id="task_maint", reason="Nightly index refresh",
            resources=["file:team/maint.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        _insert_note(
            conn, note_id="note_maint", resource_key="file:team/maint.md", person_scope="",
            request_id="req_maint", root_task_id="root_maint", person_id="", agent_id="agent_sys_1",
            task_id="task_maint", text="Rebuilt index v2", written_at=NOW,
        )
        # Person-space isolation: Bob claims personal page 'trip'; Alice checks 'trip' -> sees ZERO claims!
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_bob_trip", request_id="req_b", root_task_id="root_b",
            person_id=BOB, agent_id="agent_b1", task_id="task_b1", reason="Bob vacation",
            resources=["record:knowledge_page:personal:trip"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        # Revision 5 wait loop via earlier-waiter queue edge:
        # req_a holds file:team/r1.md; req_b waits on r1 (seq 1); req_c waits on r1 (seq 2) and holds file:team/r2.md.
        # So req_c -> req_b -> req_a; when req_a checks r2.md, can_wait MUST be False!
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_a_r1", request_id="req_a", root_task_id="root_a",
            person_id=ALICE, agent_id="agent_lead_1", task_id="task_a", reason="Holding r1",
            resources=["file:team/r1.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_b_r1", request_id="req_b", root_task_id="root_b",
            task_id="task_b1", person_id=BOB, agent_id="agent_b1", target_type="resource",
            resource_key="file:team/r1.md", reason="Need r1", created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_c_r1", request_id="req_c", root_task_id="root_c",
            task_id="task_c1", person_id=BOB, agent_id="agent_b2", target_type="resource",
            resource_key="file:team/r1.md", reason="Also need r1", created_at=NOW + timedelta(seconds=1),
            ends_by=NOW + timedelta(minutes=30),
        )
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_c_r2", request_id="req_c", root_task_id="root_c",
            person_id=BOB, agent_id="agent_b2", task_id="task_c1", reason="Holding r2",
            resources=["file:team/r2.md"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    ops = SharedWorkOperations(coord, _people(), custody=custody, clock=lambda: NOW)

    reply = ops.answer(
        _make_verified(
            kind="shared_work.check",
            body={
                "task_id": "task_a",
                "resources": [
                    "file:team/reports/q3.md",
                    "file:team/shared.md",
                    "file:team/maint.md",
                    "record:knowledge_page:personal:trip",
                    "file:team/r1.md",
                    "file:team/r2.md",
                ],
            },
        )
    )
    assert reply["outcome"] == "ok"
    by_res = {item["resource"]: item for item in reply["resources"]}

    # 1. Above-folder claim by same person -> full detail, relation='above', can_wait=True.
    q3 = by_res["file:team/reports/q3.md"]
    assert q3["claims_total"] == 1
    assert q3["claims"][0]["relation"] == "above"
    assert q3["claims"][0]["holder"] == {
        "whose": "same_person",
        "root_task_id": "root_a2",
        "title": "Alice report thread",
        "reason": "Reorganizing reports",
    }
    assert q3["can_wait"] is True

    # 2. Another member's claim & note -> strict §7.7 privacy (zero text/title/reason leak!).
    shared = by_res["file:team/shared.md"]
    assert shared["claims"][0]["holder"] == {"whose": "another_member"}
    assert shared["notes"] == [{"whose": "another_member"}]
    assert shared["notes_total"] == 1
    assert shared["can_wait"] is True

    # 3. Team maintenance claim & note -> reason and text visible to every request.
    maint = by_res["file:team/maint.md"]
    assert maint["claims"][0]["holder"] == {"whose": "team_maintenance", "reason": "Nightly index refresh"}
    assert maint["notes"][0]["whose"] == "team_maintenance"
    assert maint["notes"][0]["text"] == "Rebuilt index v2"
    assert maint["can_wait"] is True

    # 4. Person-space isolation: Bob's personal:trip invisible to Alice; nothing to wait for -> can_wait=False.
    trip = by_res["record:knowledge_page:personal:trip"]
    assert trip["claims"] == []
    assert trip["claims_total"] == 0
    assert trip["can_wait"] is False

    # 5. Own claim on r1.md -> holder='this_request', can_wait=False (holds_claim).
    r1 = by_res["file:team/r1.md"]
    assert r1["claims"][0]["holder"] == {"whose": "this_request", "agent": "agent_lead_1", "reason": "Holding r1"}
    assert r1["can_wait"] is False

    # 6. Transitive loop on r2.md -> can_wait=False.
    r2 = by_res["file:team/r2.md"]
    assert r2["claims_total"] == 1
    assert r2["can_wait"] is False


def test_cp4_check_access_first_and_real_cedar_folder_and_private_record_denials(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "access.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    obj_repo = create_objective_repository(settings)
    sched_repo = create_schedule_repository(settings)
    access_repo = AccessRepository(settings)
    instance_root = tmp_path / "instance"
    (instance_root / "control" / "access" / "tools").mkdir(parents=True)
    catalog = load_catalog(instance_root)
    binary = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    cedar = CedarAccessClient(binary=str(binary))
    try:
        access_service = AccessService(store=access_repo, catalog=catalog, cedar=cedar, team_id=TEAM, clock=lambda: NOW)

        # Register Alice & Bob in access store + give Alice READ-ONLY on data/readonly_reports.
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE,
                person_ref=ALICE_REF,
                display_name="Alice",
                roles=("member",),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=NOW,
            )
        )
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=BOB,
                person_ref=BOB_REF,
                display_name="Bob",
                roles=("member",),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=NOW,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_ro_data_1",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/readonly_reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
                for_person_id=ALICE,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_ro_person_1",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/readonly_reports"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )

        # Seed Bob's private Objective and private Schedule + a claim on data/readonly_reports/q1.csv.
        obj_repo.insert_objective(
            ObjectiveRecord(
                objective_id="obj_bob_priv",
                owner_agent_id="lead_1",
                owner_canonical_user_id=BOB,
                title="Bob private objective",
                desired_outcome="Done",
                why="Private",
                horizon="finite",
                status=ObjectiveStatus.ACTIVE,
                created_at=NOW.isoformat(),
                updated_at=NOW.isoformat(),
            )
        )
        sched_repo.write_locked(
            "sched_bob_priv",
            lambda _row: RowWrite(
                insert=True,
                columns={
                    "claim_team_id": TEAM,
                    "owner_canonical_user_id": BOB,
                    "schedule_name": "Bob private schedule",
                    "enabled": 1,
                    "next_fire_at": (NOW + timedelta(hours=1)).isoformat(),
                    "created_at": NOW.isoformat(),
                    "payload_json": "{}",
                    "schedule_json": "{}",
                },
            ),
        )
        with coord.connect() as conn:
            conn.begin_write()
            lock_team_coordination(conn, SQLITE, TEAM)
            insert_claim_tx(
                conn, SQLITE, team_id=TEAM, claim_id="clm_ro", request_id="req_b", root_task_id="root_b",
                person_id=BOB, agent_id="agent_b1", task_id="task_b1", reason="Bob writing",
                resources=["file:data/readonly_reports/q1.csv"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
            )
            conn.commit()

        _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")
        _claim_custody_task(
            custody, task_id="task_maint", root_task_id="root_maint", holder_agent_id="agent_sys_1", person_ref=None
        )
        ops = SharedWorkOperations(coord, _people(), custody, access_service=access_service, clock=lambda: NOW)

        # 1. Invalid and duplicate resource keys -> invalid_request.
        bad = ops.answer(_make_verified(kind="shared_work.check", body={"task_id": "task_a", "resources": ["bad_key"]}))
        assert bad["outcome"] == "invalid_request"
        dup = ops.answer(
            _make_verified(
                kind="shared_work.check", body={"task_id": "task_a", "resources": ["file:team/a.md", "file:team/a.md"]}
            )
        )
        assert dup["outcome"] == "invalid_request"

        # 2. Team maintenance refused on every person-space key and personal folder (§7.7).
        for priv_key in (
            "record:knowledge_page:personal:notes",
            "record:memory_fact:usermem:1",
            "account:fn:memory:person",
            f"file:{person_folder_id(ALICE)}/plan.md",
        ):
            res = ops.answer(
                _make_verified(
                    kind="shared_work.check",
                    body={"task_id": "task_maint", "resources": [priv_key]},
                    agent_id="agent_sys_1",
                    agent_type="SystemMaintenance",
                    root_task_id="root_maint",
                    request_id="req_maint",
                    person_ref=None,
                )
            )
            assert res["outcome"] == "not_allowed", f"Expected not_allowed for team maintenance on {priv_key}"

        # 3. Alice refused on Bob's folder, Bob's private objective, Bob's private schedule, and unauthorized data folder.
        for denied_key in (
            f"file:{person_folder_id(BOB)}/secret.md",
            "record:objective:obj_bob_priv",
            "record:schedule:sched_bob_priv",
            "file:data/secret_finance/ledger.csv",
        ):
            res = ops.answer(_make_verified(kind="shared_work.check", body={"task_id": "task_a", "resources": [denied_key]}))
            assert res["outcome"] == "not_allowed", f"Expected not_allowed for Alice on {denied_key}"

        # 4. Alice has READ (not WRITE) on data/readonly_reports -> check succeeds, can_wait=False (cannot take a write claim!).
        ro_res = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_a", "resources": ["file:data/readonly_reports/q1.csv"]},
            )
        )
        assert ro_res["outcome"] == "ok"
        assert ro_res["resources"][0]["claims_total"] == 1
        assert ro_res["resources"][0]["can_wait"] is False

        # 5. One-time folder grant is NOT consumed by shared_work.check (consume=False).
        access_repo.create(
            GrantV1(
                grant_id="grant_ot_agent",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT, id="agent_lead_1"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/one_time_dir"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id="req_a",
                uses_remaining=1,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
                for_person_id=ALICE,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_ot_person",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/one_time_dir"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id="req_a",
                uses_remaining=1,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )
        for _ in range(2):
            ot_res = ops.answer(
                _make_verified(
                    kind="shared_work.check",
                    body={"task_id": "task_a", "resources": ["file:data/one_time_dir/doc.md"]},
                )
            )
            assert ot_res["outcome"] == "ok"
        g_agent = access_repo.get("grant_ot_agent")
        g_person = access_repo.get("grant_ot_person")
        assert g_agent is not None and g_agent.uses_remaining == 1
        assert g_person is not None and g_person.uses_remaining == 1

        # 6. Account key access check via real Cedar: unauthorized account denied; READ-only account succeeds with can_wait=False.
        denied_acct = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_a", "resources": ["account:cli:google:person"]},
            )
        )
        assert denied_acct["outcome"] == "not_allowed"
        access_repo.create(
            GrantV1(
                grant_id="grant_acct_ro_agent",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="cli:google"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
                for_person_id=ALICE,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_acct_ro_person",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                target=TargetRefV1(kind=TargetKind.TOOL, id="cli:google"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )
        with coord.connect() as conn:
            conn.begin_write()
            lock_team_coordination(conn, SQLITE, TEAM)
            insert_claim_tx(
                conn, SQLITE, team_id=TEAM, claim_id="clm_acct_ro", request_id="req_a2", root_task_id="root_a2",
                person_id=ALICE, agent_id="agent_w1", task_id="task_a2", reason="Reading mailbox",
                resources=["account:cli:google:person"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
            )
            conn.commit()
        ok_acct = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_a", "resources": ["account:cli:google:person"]},
            )
        )
        assert ok_acct["outcome"] == "ok"
        assert ok_acct["resources"][0]["claims_total"] == 1
        assert ok_acct["resources"][0]["can_wait"] is False

        # 7. C25: Unvouched administrator run gets decision_roles=() -> refused on admin-only folder
        #    that the SAME administrator's vouched run reaches, while shared_work.count still succeeds.
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ADMIN,
                person_ref=ADMIN_REF,
                display_name="Admin",
                roles=("admin", "member"),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=NOW,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_admin_vault_agent",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/admin_vault"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN),
                created_at_utc=NOW,
                for_person_id=ADMIN,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="grant_admin_vault_role",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.ROLE, id=f"{TEAM}/admin"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/admin_vault"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN),
                created_at_utc=NOW,
            )
        )
        _claim_custody_task(
            custody, task_id="task_admin_v", root_task_id="root_admin_v", holder_agent_id="agent_lead_1", person_ref=ADMIN_REF
        )
        _claim_custody_task(
            custody, task_id="task_admin_u", root_task_id="root_admin_u", holder_agent_id="agent_lead_1", person_ref=ADMIN_REF
        )
        vouched_admin = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_admin_v", "resources": ["file:data/admin_vault/keys.md"]},
                root_task_id="root_admin_v",
                request_id="req_admin_vouched",
                person_ref=ADMIN_REF,
            )
        )
        assert vouched_admin["outcome"] == "ok"

        unvouched_req = f"{UNVOUCHED_RUN_CONTEXT_PREFIX}admin_1"
        unvouched_count = ops.answer(
            _make_verified(
                kind="shared_work.count",
                body={"task_id": "task_admin_u"},
                root_task_id="root_admin_u",
                request_id=unvouched_req,
                person_ref=ADMIN_REF,
            )
        )
        assert unvouched_count["outcome"] == "ok"
        unvouched_admin = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_admin_u", "resources": ["file:data/admin_vault/keys.md"]},
                root_task_id="root_admin_u",
                request_id=unvouched_req,
                person_ref=ADMIN_REF,
            )
        )
        assert unvouched_admin["outcome"] == "not_allowed"
    finally:
        cedar.close()


def test_cp5_claim_extend_release_note_rules_and_idempotency(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "cp5_mutations.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_a2", root_task_id="root_a2", holder_agent_id="agent_w1", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a2", person_id=ALICE, root_task_id="root_a2", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        update_request_registry_metadata(conn, SQLITE, team_id=TEAM, request_id="req_a2", title="Second Alice thread", last_activity_at=NOW)
        _insert_note(
            conn, note_id="note_pre_a2", resource_key="file:team/doc.md", person_scope="",
            request_id="req_a2", root_task_id="root_a2", person_id=ALICE, agent_id="agent_w1",
            task_id="task_a2", text="Q1 already updated", written_at=NOW,
        )
        _insert_note(
            conn, note_id="note_pre_bob", resource_key="file:team/doc.md", person_scope="",
            request_id="req_b", root_task_id="root_b", person_id=BOB, agent_id="agent_b1",
            task_id="task_b", text="Bob private note", written_at=NOW + timedelta(seconds=1),
        )
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_bob_q", request_id="req_b", root_task_id="root_b",
            task_id="task_b", person_id=BOB, agent_id="agent_b1", target_type="resource",
            resource_key="file:team/queued/", reason="Waiting for folder", created_at=NOW,
            ends_by=NOW + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_alice_own", request_id="req_a", root_task_id="root_a",
            task_id="task_a_sub", person_id=ALICE, agent_id="agent_w2", target_type="resource",
            resource_key="file:team/own_wait_dir/", reason="Waiting for dir", created_at=NOW,
            ends_by=NOW + timedelta(minutes=30),
        )
        conn.commit()

    released_hooks: list[str] = []
    ops = SharedWorkOperations(
        coord,
        _people(),
        custody,
        on_claim_ended=lambda _c, _d, *, claim, now: released_hooks.append(claim.claim_id),
        clock=lambda: NOW,
    )

    # 1. Sensitive content in claim reason -> sensitive_content (never echoes secret).
    sens_claim = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_sens",
                "task_id": "task_a",
                "resources": ["file:team/doc.md"],
                "reason": "Using api_key=sk_live_SUPERSECRET1234567890 to edit",
            },
        )
    )
    assert sens_claim["outcome"] == "sensitive_content"
    assert "SUPERSECRET" not in sens_claim["message"]

    # 2. Successful multi-resource claim returns 15-min timer, extensions_left=2, and privacy-filtered notes.
    c1 = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_1",
                "task_id": "task_a",
                "resources": ["file:team/doc.md", "file:team/aux.md"],
                "reason": "Updating Q2 report",
            },
        )
    )
    assert c1["outcome"] == "ok"
    claim_id = c1["claim"]["claim_id"]
    assert c1["claim"]["resources"] == ["file:team/doc.md", "file:team/aux.md"]
    assert c1["claim"]["extensions_left"] == 2
    assert c1["claim"]["ends_at"] == "2026-12-07T19:15:00.000Z"
    assert len(c1["notes"]) == 1
    assert c1["notes"][0]["resource"] == "file:team/doc.md"
    assert c1["notes"][0]["notes_total"] == 2
    assert c1["notes"][0]["notes"][0] == {"whose": "another_member"}
    assert c1["notes"][0]["notes"][1]["whose"] == "same_person"
    assert c1["notes"][0]["notes"][1]["text"] == "Q1 already updated"

    # 3. C05 idempotency: retrying cmd_claim_1 returns the EXACT stored reply (never refuses as own conflict).
    c1_retry = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_1",
                "task_id": "task_a",
                "resources": ["file:team/doc.md", "file:team/aux.md"],
                "reason": "Updating Q2 report",
            },
        )
    )
    assert c1_retry == c1

    # Different person reusing cmd_claim_1 -> OutcomeKeyTaken -> not_allowed.
    c1_stolen = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_1",
                "task_id": "task_b",
                "resources": ["file:team/doc.md", "file:team/aux.md"],
                "reason": "Updating Q2 report",
            },
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert c1_stolen["outcome"] == "not_allowed"

    # 4. Revision 5 one-hold-at-a-time: own overlap refuses 'claimed' naming own claim, and all-or-none inserts nothing.
    own_dup = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_own_overlap",
                "task_id": "task_a",
                "resources": ["file:team/free_new.md", "file:team/doc.md"],
                "reason": "Another claim",
            },
        )
    )
    assert own_dup["outcome"] == "claimed"
    assert len(own_dup["conflicts"]) == 1
    assert own_dup["conflicts"][0]["resource"] == "file:team/doc.md"
    assert own_dup["conflicts"][0]["claims"][0]["holder"]["whose"] == "this_request"
    chk_free = ops.answer(_make_verified(kind="shared_work.check", body={"task_id": "task_a", "resources": ["file:team/free_new.md"]}))
    assert chk_free["resources"][0]["claims_total"] == 0

    # 5. Revision 5 waiter-place protection: Bob waits on file:team/queued/ -> Alice claiming file:team/queued/a.md refused!
    waiter_blocked = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_waiter",
                "task_id": "task_a",
                "resources": ["file:team/queued/a.md"],
                "reason": "Trying to jump queue",
            },
        )
    )
    assert waiter_blocked["outcome"] == "claimed"
    assert waiter_blocked["conflicts"][0]["claims"] == []
    assert waiter_blocked["conflicts"][0]["claims_total"] == 0
    assert waiter_blocked["conflicts"][0]["waiting_requests"] == 1

    # 6. 2026-11-06 rule: Alice's OWN wait on file:team/own_wait_dir/ does NOT refuse Alice's own claim inside it!
    own_wait_ok = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_claim_own_wait",
                "task_id": "task_a",
                "resources": ["file:team/own_wait_dir/sub.md"],
                "reason": "Own subtask claiming under own wait",
            },
        )
    )
    assert own_wait_ok["outcome"] == "ok"

    # 7. Extend: 15 -> 25 -> 35m max, retry idempotent, 3rd -> limit_reached, other request -> not_found.
    ext1 = ops.answer(
        _make_verified(kind="shared_work.extend", body={"request_id": "cmd_ext_1", "task_id": "task_a", "claim_id": claim_id})
    )
    assert ext1["outcome"] == "ok"
    assert ext1["claim"]["ends_at"] == "2026-12-07T19:25:00.000Z"
    assert ext1["claim"]["extensions_left"] == 1
    assert (
        ops.answer(
            _make_verified(kind="shared_work.extend", body={"request_id": "cmd_ext_1", "task_id": "task_a", "claim_id": claim_id})
        )
        == ext1
    )

    ext2 = ops.answer(
        _make_verified(kind="shared_work.extend", body={"request_id": "cmd_ext_2", "task_id": "task_a", "claim_id": claim_id})
    )
    assert ext2["outcome"] == "ok"
    assert ext2["claim"]["ends_at"] == "2026-12-07T19:35:00.000Z"
    assert ext2["claim"]["extensions_left"] == 0

    ext3 = ops.answer(
        _make_verified(kind="shared_work.extend", body={"request_id": "cmd_ext_3", "task_id": "task_a", "claim_id": claim_id})
    )
    assert ext3["outcome"] == "limit_reached"

    ext_bob = ops.answer(
        _make_verified(
            kind="shared_work.extend",
            body={"request_id": "cmd_ext_bob", "task_id": "task_b", "claim_id": claim_id},
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert ext_bob["outcome"] == "not_found"

    # 8. Notes: 3 allowed per key per request, retry of 3rd returns stored ok, 4th -> limit_reached, secret -> sensitive_content.
    sens_note = ops.answer(
        _make_verified(
            kind="shared_work.note",
            body={
                "request_id": "cmd_note_sens",
                "task_id": "task_a",
                "resource": "file:team/aux.md",
                "text": "My SSN is 123-45-6789",
            },
        )
    )
    assert sens_note["outcome"] == "sensitive_content"
    assert "123-45-6789" not in sens_note["message"]

    note3_reply = None
    for idx in (1, 2, 3):
        nres = ops.answer(
            _make_verified(
                kind="shared_work.note",
                body={
                    "request_id": f"cmd_note_{idx}",
                    "task_id": "task_a",
                    "resource": "file:team/aux.md",
                    "text": f"Progress step {idx}",
                },
            )
        )
        assert nres["outcome"] == "ok"
        note3_reply = nres
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.note",
                body={
                    "request_id": "cmd_note_3",
                    "task_id": "task_a",
                    "resource": "file:team/aux.md",
                    "text": "Progress step 3",
                },
            )
        )
        == note3_reply
    )
    note4 = ops.answer(
        _make_verified(
            kind="shared_work.note",
            body={
                "request_id": "cmd_note_4",
                "task_id": "task_a",
                "resource": "file:team/aux.md",
                "text": "Fourth note",
            },
        )
    )
    assert note4["outcome"] == "limit_reached"

    # 9. Release: ends claim, fires on_claim_ended hook, idempotent on retry, already-ended
    # claim of this request still answers ok with the time it ended (contract README), while
    # another request's claim id answers not_found.
    rel1 = ops.answer(
        _make_verified(kind="shared_work.release", body={"request_id": "cmd_rel_1", "task_id": "task_a", "claim_id": claim_id})
    )
    assert rel1["outcome"] == "ok"
    assert rel1["claim_id"] == claim_id
    assert released_hooks == [claim_id]
    assert (
        ops.answer(
            _make_verified(kind="shared_work.release", body={"request_id": "cmd_rel_1", "task_id": "task_a", "claim_id": claim_id})
        )
        == rel1
    )
    assert released_hooks == [claim_id]

    rel_again = ops.answer(
        _make_verified(kind="shared_work.release", body={"request_id": "cmd_rel_2", "task_id": "task_a", "claim_id": claim_id})
    )
    assert rel_again == rel1
    assert released_hooks == [claim_id]

    rel_bob = ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "cmd_rel_bob", "task_id": "task_b", "claim_id": claim_id},
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert rel_bob["outcome"] == "not_found"

    bob_claim = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "cmd_bob_claim_doc",
                "task_id": "task_b",
                "resources": ["file:team/doc.md"],
                "reason": "Bob taking over doc",
            },
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert bob_claim["outcome"] == "ok"

    # 10. Closed request refused with request_closed on claim, extend, and note.
    with coord.connect() as conn:
        conn.begin_write()
        conn.execute("UPDATE change_requests SET state = 'ended' WHERE team_id = ? AND request_id = ?", (TEAM, "req_a"))
        conn.commit()
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.claim",
                body={"request_id": "cmd_closed_c", "task_id": "task_a", "resources": ["file:team/z.md"], "reason": "Late"},
            )
        )["outcome"]
        == "request_closed"
    )
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.extend",
                body={"request_id": "cmd_closed_e", "task_id": "task_a", "claim_id": own_wait_ok["claim"]["claim_id"]},
            )
        )["outcome"]
        == "request_closed"
    )
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.note",
                body={"request_id": "cmd_closed_n", "task_id": "task_a", "resource": "file:team/z.md", "text": "Late"},
            )
        )["outcome"]
        == "request_closed"
    )


def test_cp5_extend_checks_live_access_and_release_handles_expired_claim(tmp_path: Path) -> None:
    """Contract README: extend checks live WRITE access (not_allowed if lost); release of expired own claim returns ok at ends_at."""

    settings = _settings(tmp_path, "cp5_extend_access.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")

    access_repo = AccessRepository(_settings(tmp_path, "access_ext.db"))
    instance_root = tmp_path / "inst_ext"
    (instance_root / "control" / "access" / "tools").mkdir(parents=True)
    catalog = load_catalog(instance_root)
    binary = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    cedar = CedarAccessClient(binary=str(binary))
    try:
        access_svc = AccessService(store=access_repo, catalog=catalog, cedar=cedar, team_id=TEAM, clock=lambda: NOW)
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE,
                person_ref=ALICE_REF,
                display_name="Alice",
                roles=("member",),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=NOW,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="gr_ext_person",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/vault_ext"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="gr_ext_agent",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/vault_ext"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                for_person_id=ALICE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )

        clock_now = [NOW]
        released_hooks: list[str] = []
        ops = SharedWorkOperations(
            coord,
            _people(),
            custody,
            access_service=access_svc,
            clock=lambda: clock_now[0],
            on_claim_ended=lambda _c, _d, *, claim, now: released_hooks.append(claim.claim_id),
        )

        clm = ops.answer(
            _make_verified(
                kind="shared_work.claim",
                body={
                    "request_id": "cmd_ext_acc_clm",
                    "task_id": "task_a",
                    "resources": ["file:data/vault_ext/spec.md"],
                    "reason": "Editing vault spec",
                },
            )
        )
        assert clm["outcome"] == "ok"
        cid = clm["claim"]["claim_id"]

        # Revoke the agent's WRITE grant -> extend MUST answer not_allowed (never extend without access).
        access_repo.revoke("gr_ext_agent", actor=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"), at=NOW)
        ext_denied = ops.answer(
            _make_verified(
                kind="shared_work.extend",
                body={"request_id": "cmd_ext_acc_denied", "task_id": "task_a", "claim_id": cid},
            )
        )
        assert ext_denied["outcome"] == "not_allowed"

        # Advance past the 15-minute expiry -> extend answers not_found, release answers ok with original ends_at.
        clock_now[0] = NOW + timedelta(minutes=20)
        ext_expired = ops.answer(
            _make_verified(
                kind="shared_work.extend",
                body={"request_id": "cmd_ext_acc_exp", "task_id": "task_a", "claim_id": cid},
            )
        )
        assert ext_expired["outcome"] == "not_found"

        rel_expired = ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "cmd_rel_acc_exp", "task_id": "task_a", "claim_id": cid},
            )
        )
        assert rel_expired == {
            "outcome": "ok",
            "claim_id": cid,
            "released_at": "2026-12-07T19:15:00.000Z",
        }
        assert released_hooks == [cid]
    finally:
        cedar.close()


def test_cp4_cp5_handlers_on_postgres() -> None:
    import os

    from storage.backends import STORAGE_BACKEND_POSTGRES
    from storage.config import PostgresStorageSettings
    from storage.coordination_repository import (
        COORDINATION_LOCKS_TABLE,
        PENDING_WAIT_ENDS_TABLE,
        WORK_CLAIMS_TABLE,
        WORK_CLAIM_RESOURCES_TABLE,
        WORK_WAITS_TABLE,
    )
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    settings = StorageSettings(backend=STORAGE_BACKEND_POSTGRES, postgres=PostgresStorageSettings(dsn=dsn))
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
            "team_services_task_custody",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
        conn.commit()

    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1")
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, POSTGRES, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, POSTGRES, team_id=TEAM, request_id="req_a2", person_id=ALICE, root_task_id="root_a2", now=NOW)
        update_request_registry_metadata(
            conn, POSTGRES, team_id=TEAM, request_id="req_a2", kind="scheduled_run", title="PG digest", last_activity_at=NOW
        )
        lock_team_coordination(conn, POSTGRES, TEAM)
        insert_claim_tx(
            conn, POSTGRES, team_id=TEAM, claim_id="clm_pg_1", request_id="req_a2", root_task_id="root_a2",
            person_id=ALICE, agent_id="agent_w1", task_id="task_a2", reason="PG edit",
            resources=["file:team/pg/"], created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    ops = SharedWorkOperations(coord, _people(), custody, clock=lambda: NOW)
    cnt = ops.answer(_make_verified(kind="shared_work.count", body={"task_id": "task_a"}))
    assert cnt == {"outcome": "ok", "other_requests": 1, "scheduled_runs": 1, "holding_claims": 1, "waiting_in_this_request": 0}
    lst = ops.answer(_make_verified(kind="shared_work.list", body={"task_id": "task_a", "offset": 0, "limit": 10}))
    assert lst["outcome"] == "ok" and lst["total"] == 1 and lst["requests"][0]["title"] == "PG digest"
    chk = ops.answer(_make_verified(kind="shared_work.check", body={"task_id": "task_a", "resources": ["file:team/pg/a.md"]}))
    assert chk["outcome"] == "ok"
    assert chk["resources"][0]["claims"][0]["relation"] == "above"
    assert chk["resources"][0]["can_wait"] is True

    # CP5 mutations + CommandOnce idempotency on real PostgreSQL 19.
    clm = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "pg_clm_1",
                "task_id": "task_a",
                "resources": ["file:team/pg_owned.md"],
                "reason": "PG write",
            },
        )
    )
    assert clm["outcome"] == "ok"
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.claim",
                body={
                    "request_id": "pg_clm_1",
                    "task_id": "task_a",
                    "resources": ["file:team/pg_owned.md"],
                    "reason": "PG write",
                },
            )
        )
        == clm
    )
    cid = clm["claim"]["claim_id"]
    ext = ops.answer(_make_verified(kind="shared_work.extend", body={"request_id": "pg_ext_1", "task_id": "task_a", "claim_id": cid}))
    assert ext["outcome"] == "ok" and ext["claim"]["extensions_left"] == 1
    note = ops.answer(
        _make_verified(
            kind="shared_work.note",
            body={"request_id": "pg_note_1", "task_id": "task_a", "resource": "file:team/pg_owned.md", "text": "PG note"},
        )
    )
    assert note["outcome"] == "ok"
    rel = ops.answer(_make_verified(kind="shared_work.release", body={"request_id": "pg_rel_1", "task_id": "task_a", "claim_id": cid}))
    assert rel["outcome"] == "ok" and rel["claim_id"] == cid
