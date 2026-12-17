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
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.change_ledger_schema import RequestState
from storage.change_ledger import open_request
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

    def person_ref(self, person_id: str) -> Optional[str]:
        for ref, rec in self._records.items():
            if rec.person_id == person_id:
                return ref
        return None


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
    team_id: str = TEAM,
    validate_body: bool = True,
) -> VerifiedFrame:
    body_digest = sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    idem_suffix = str(body.get("request_id") or "019a0000-0000-7000-8000-000000000001")
    idem_key = f"{kind}:{idem_suffix}"
    frame = SimpleNamespace(
        message_id="019a0000-0000-7000-8000-000000000001",
        idempotency_key=idem_key,
        body_digest=body_digest,
        kind=kind,
        issued_at="2026-12-07T19:00:00.000Z",
        expires_at="2026-12-07T19:05:00.000Z",
        issuer=SimpleNamespace(installation="inst_1", team=team_id, runtime="rt_1", agent=agent_id, session="sess_1"),
        audience=SimpleNamespace(installation="inst_1", team=team_id, target="team", id=team_id),
    )
    cert = SimpleNamespace(roles=cert_roles, agent_types=(agent_type,)) if cert_roles else None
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
    from custom_messages.wire.frame import body_model

    adapter = body_model(kind)[0]
    typed_body = (
        adapter.validate_python(body)
        if validate_body
        else adapter._factory().model_construct(**body)
    )
    return VerifiedFrame(
        frame=frame,  # type: ignore[arg-type]
        body=typed_body,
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
    team_id: str = TEAM,
) -> None:
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=team_id,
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
            team_id=team_id,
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
                (progress_state, team_id, task_id),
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
    # F15: this_request.waits is newest-first (ORDER BY seq DESC).
    assert page1["this_request"]["waits"][0]["on"] == {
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
        bad = ops.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_a", "resources": ["bad_key"]},
                validate_body=False,
            )
        )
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

    # 10. Closing req_a via real close_request ends its claims (C27) and refuses later claim/extend/note/wait with request_closed.
    from storage.change_ledger_schema import RequestState
    from storage.change_ledger import close_request

    with coord.connect() as conn:
        conn.begin_write()
        close_request(
            conn,
            SQLITE,
            team_id=TEAM,
            request_id="req_a",
            person_id=ALICE,
            state=RequestState.ENDED,
            now=NOW + timedelta(minutes=1),
            root_task_id="root_a",
        )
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
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={
                    "request_id": "cmd_closed_w",
                    "task_id": "task_a",
                    "on": {"type": "resource", "resource": "file:team/doc.md", "reason": "Late wait"},
                },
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

    from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES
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


def test_cp6_unknown_person_release_answers_not_found_without_error_c28(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C28: shared_work.release from a person the team no longer knows answers ok/not_found, never runtime_error."""

    settings = _settings(tmp_path, "cp6_c28.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(
        custody,
        task_id="task_ghost",
        root_task_id="root_ghost",
        holder_agent_id="agent_lead_1",
        person_ref="pref_unknown_person",
    )
    ops = SharedWorkOperations(coord, _people(), custody, clock=lambda: NOW)

    caplog.clear()
    res = ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "cmd_ghost_rel", "task_id": "task_ghost", "claim_id": "clm_gone"},
            agent_id="agent_lead_1",
            root_task_id="root_ghost",
            request_id="req_ghost",
            person_ref="pref_unknown_person",
        )
    )
    assert res["outcome"] == "not_found"
    assert not any("team_shared_work_error" in rec.getMessage() for rec in caplog.records)


def _run_c27_close_request_lifecycle(settings: StorageSettings, dialect: Any) -> None:
    """C27: close_request ends active claims, starts 1-day note TTL (+23h visible, +25h gone, +8d pruned), and wakes waiters."""

    from storage.change_ledger_schema import RequestState
    from storage.change_ledger import close_request
    from storage.coordination_repository import (
        RESOURCE_NOTES_TABLE,
        WORK_CLAIMS_TABLE,
        WORK_WAITS_TABLE,
        list_pending_wait_ends,
        prune_coordination_records,
    )

    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_lead_1", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_a2", root_task_id="root_a2", holder_agent_id="agent_lead_2", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, dialect, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, dialect, team_id=TEAM, request_id="req_a2", person_id=ALICE, root_task_id="root_a2", now=NOW)
        open_request(conn, dialect, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        conn.commit()

    clock_now = [NOW]
    ops = SharedWorkOperations(coord, _people(), custody, clock=lambda: clock_now[0])

    # req_a claims file:team/r/ and leaves a note on file:team/r/x.md.
    clm_a = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "c27_clm_a",
                "task_id": "task_a",
                "resources": ["file:team/r/"],
                "reason": "Reorganizing r",
            },
        )
    )
    assert clm_a["outcome"] == "ok"
    note_a = ops.answer(
        _make_verified(
            kind="shared_work.note",
            body={
                "request_id": "c27_note_a",
                "task_id": "task_a",
                "resource": "file:team/r/x.md",
                "text": "Half done migrating x.md",
            },
        )
    )
    assert note_a["outcome"] == "ok"

    # req_a2 waits on req_a (request wait); req_b waits on file:team/r/y.md (resource wait).
    w_req = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c27_wait_req",
                "task_id": "task_a2",
                "on": {"type": "request", "root_task_id": "root_a"},
            },
            agent_id="agent_lead_2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_req["outcome"] == "ok"
    w_res = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c27_wait_res",
                "task_id": "task_b",
                "on": {"type": "resource", "resource": "file:team/r/y.md", "reason": "Edit y.md"},
            },
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert w_res["outcome"] == "ok"

    # Close req_a at minute +1 via real close_request (NOT a raw UPDATE).
    close_at = NOW + timedelta(minutes=1)
    clock_now[0] = close_at
    with coord.connect() as conn:
        conn.begin_write()
        close_request(
            conn,
            dialect,
            team_id=TEAM,
            request_id="req_a",
            person_id=ALICE,
            state=RequestState.ENDED,
            now=close_at,
            root_task_id="root_a",
        )
        conn.commit()

    # At minute +2: req_a's claim is ended, req_b's wait was granted on file:team/r/y.md, req_a2 can claim file:team/r/x.md!
    clock_now[0] = NOW + timedelta(minutes=2)
    clm_a2 = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={
                "request_id": "c27_clm_a2",
                "task_id": "task_a2",
                "resources": ["file:team/r/x.md"],
                "reason": "Finishing x.md",
            },
            agent_id="agent_lead_2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert clm_a2["outcome"] == "ok"
    assert clm_a2["notes"][0]["notes_total"] == 1
    assert clm_a2["notes"][0]["notes"][0]["text"] == "Half done migrating x.md"

    with coord.connect() as conn:
        pwe = {row.wait_id: row.ended for row in list_pending_wait_ends(conn, dialect, team_id=TEAM)}
        claim_state = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = {dialect.bind} AND claim_id = {dialect.bind}",
            (TEAM, clm_a["claim"]["claim_id"]),
        ).fetchone()
        wait_states = {
            str(r[0]): (str(r[1]), str(r[2]))
            for r in conn.execute(
                f"SELECT wait_id, state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = {dialect.bind}",
                (TEAM,),
            ).fetchall()
        }
    assert claim_state is not None and str(claim_state[0]) == "ended"
    assert wait_states[w_req["wait_id"]] == ("ended", "request_ended")
    assert wait_states[w_res["wait_id"]] == ("granted", "claim_granted")
    assert pwe[w_req["wait_id"]] == {"why": "request_ended", "other_root_task_id": "root_a"}
    assert pwe[w_res["wait_id"]]["why"] == "claim_granted"

    # Release req_a2's claim so check on x.md shows 0 claims.
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "c27_rel_a2", "task_id": "task_a2", "claim_id": clm_a2["claim"]["claim_id"]},
                agent_id="agent_lead_2",
                root_task_id="root_a2",
                request_id="req_a2",
                person_ref=ALICE_REF,
            )
        )["outcome"]
        == "ok"
    )

    # Note is visible at +23h and gone at +25h.
    clock_now[0] = close_at + timedelta(hours=23)
    chk_23h = ops.answer(
        _make_verified(
            kind="shared_work.check",
            body={"task_id": "task_a2", "resources": ["file:team/r/x.md"]},
            agent_id="agent_lead_2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert chk_23h["outcome"] == "ok"
    assert chk_23h["resources"][0]["claims_total"] == 0
    assert chk_23h["resources"][0]["notes_total"] == 1

    clock_now[0] = close_at + timedelta(hours=25)
    chk_25h = ops.answer(
        _make_verified(
            kind="shared_work.check",
            body={"task_id": "task_a2", "resources": ["file:team/r/x.md"]},
            agent_id="agent_lead_2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert chk_25h["outcome"] == "ok"
    assert chk_25h["resources"][0]["notes_total"] == 0

    # Retention pass past +8 days (7 days after the 1-day note TTL elapsed) deletes the expired note row.
    with coord.connect() as conn:
        conn.begin_write()
        pruned = prune_coordination_records(
            conn,
            dialect,
            team_id=TEAM,
            before=close_at + timedelta(days=8, seconds=1) - timedelta(days=7),
        )
        conn.commit()
        note_left = conn.execute(
            f"SELECT COUNT(*) FROM {RESOURCE_NOTES_TABLE} WHERE team_id = {dialect.bind} AND note_id = {dialect.bind}",
            (TEAM, note_a["note_id"]),
        ).fetchone()
    assert pruned.get(RESOURCE_NOTES_TABLE, 0) >= 1
    assert note_left is not None and int(note_left[0]) == 0


def test_cp6_close_request_ends_claims_starts_note_ttl_and_wakes_waiters_sqlite(tmp_path: Path) -> None:
    _run_c27_close_request_lifecycle(_settings(tmp_path, "cp6_c27.db"), SQLITE)


class _RecordingOutbox:
    def __init__(self) -> None:
        self.published: list[dict[str, Any]] = []

    async def enqueue_and_publish(self, **kwargs: Any) -> None:
        self.published.append(dict(kwargs))


@pytest.mark.asyncio
async def test_cp6_wait_rules_fifo_holdback_sibling_grant_c02_and_reconciliation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """End-to-end CP6 service verification: wait rules, FIFO, sibling co-grant, 2026-11-06 holdback, C02, expiry, prepare(), run(), C01."""

    import asyncio

    settings = _settings(tmp_path, "cp6_wait_full.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    outbox = _RecordingOutbox()

    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_a1", person_ref=ALICE_REF, progress_state="waiting")
    _claim_custody_task(custody, task_id="task_a2", root_task_id="root_a2", holder_agent_id="agent_a2", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_a2_w", root_task_id="root_a2", holder_agent_id="agent_a2_w", person_ref=ALICE_REF, parent_task_id="task_a2")
    _claim_custody_task(custody, task_id="task_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)
    _claim_custody_task(custody, task_id="task_c", root_task_id="root_c", holder_agent_id="agent_c1", person_ref=BOB_REF)
    _claim_custody_task(custody, task_id="task_maint", root_task_id="root_maint", holder_agent_id="agent_sys_1", person_ref=None)

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a2", person_id=ALICE, root_task_id="root_a2", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_c", person_id=BOB, root_task_id="root_c", now=NOW)
        conn.commit()

    clock_now = [NOW]
    ops = SharedWorkOperations(
        coord,
        _people(),
        custody,
        outbox_fn=lambda: outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: "inst_1",
        poll_interval_seconds=0.2,
        clock=lambda: clock_now[0],
    )

    # 1. Wait refusals: nothing_to_wait_for, sensitive_content, own_request, team_maintenance request wait, other-person request not_found.
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={"request_id": "w_ntwf", "task_id": "task_a", "on": {"type": "resource", "resource": "file:team/free.md", "reason": "Waiting"}},
                agent_id="agent_a1",
            )
        )["outcome"]
        == "nothing_to_wait_for"
    )
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={"request_id": "w_sens", "task_id": "task_a", "on": {"type": "resource", "resource": "file:team/free.md", "reason": "SSN 123-45-6789"}},
                agent_id="agent_a1",
            )
        )["outcome"]
        == "sensitive_content"
    )
    own_req_w = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_self", "task_id": "task_a", "on": {"type": "request", "root_task_id": "root_a"}},
            agent_id="agent_a1",
        )
    )
    assert own_req_w["outcome"] == "would_loop" and own_req_w["reason"] == "own_request"
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={"request_id": "w_maint_req", "task_id": "task_maint", "on": {"type": "request", "root_task_id": "root_a"}},
                agent_id="agent_sys_1",
                agent_type="SystemMaintenance",
                root_task_id="root_maint",
                request_id="req_maint",
                person_ref=None,
            )
        )["outcome"]
        == "not_allowed"
    )
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={"request_id": "w_other_person_req", "task_id": "task_b", "on": {"type": "request", "root_task_id": "root_a"}},
                agent_id="agent_b1",
                root_task_id="root_b",
                request_id="req_b",
                person_ref=BOB_REF,
            )
        )["outcome"]
        == "not_found"
    )

    # 2. req_a claims file:team/dir/. Check holds_claim for req_a itself, holder_waiting_for_person privacy,
    # sibling co-grant (req_a2 waits on file:team/dir/ AND worker task_a2_w waits on file:team/dir/sub.md), and FIFO behind req_a2 (req_b).
    clm_dir = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c_dir", "task_id": "task_a", "resources": ["file:team/dir/"], "reason": "Updating dir"},
            agent_id="agent_a1",
        )
    )
    assert clm_dir["outcome"] == "ok"

    holds = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_holds", "task_id": "task_a", "on": {"type": "resource", "resource": "file:team/dir/sub.md", "reason": "Need sub"}},
            agent_id="agent_a1",
        )
    )
    assert holds["outcome"] == "holds_claim" and holds["claims_total"] == 1
    assert holds["claims"][0]["holder"]["whose"] == "this_request"

    # Same-person waiter sees holder_waiting_for_person=True (task_a progress_state='waiting' with no children).
    w_a2_dir = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_a2_dir", "task_id": "task_a2", "on": {"type": "resource", "resource": "file:team/dir/", "reason": "Take dir"}},
            agent_id="agent_a2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_a2_dir["outcome"] == "ok" and w_a2_dir["holder_waiting_for_person"] is True
    # CommandOnce retry idempotency:
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.wait",
                body={"request_id": "w_a2_dir", "task_id": "task_a2", "on": {"type": "resource", "resource": "file:team/dir/", "reason": "Take dir"}},
                agent_id="agent_a2",
                root_task_id="root_a2",
                request_id="req_a2",
                person_ref=ALICE_REF,
            )
        )
        == w_a2_dir
    )

    # Same request's worker task waits on file:team/dir/sub.md (co-granted with w_a2_dir!).
    w_a2_sub = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_a2_sub", "task_id": "task_a2_w", "on": {"type": "resource", "resource": "file:team/dir/sub.md", "reason": "Take sub"}},
            agent_id="agent_a2_w",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_a2_sub["outcome"] == "ok"

    # Different person (Bob) waits on file:team/dir/other.md -> holder_waiting_for_person MUST BE OMITTED!
    w_b_other = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_b_other", "task_id": "task_b", "on": {"type": "resource", "resource": "file:team/dir/other.md", "reason": "Bob edit"}},
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert w_b_other["outcome"] == "ok"
    assert "holder_waiting_for_person" not in w_b_other

    # Loop detection: req_a2 claims file:team/r2.md, then req_a tries to wait on file:team/r2.md -> would_loop naming file:team/dir/!
    clm_r2 = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c_r2", "task_id": "task_a2", "resources": ["file:team/r2.md"], "reason": "Holding r2"},
            agent_id="agent_a2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert clm_r2["outcome"] == "ok"
    loop_res = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_loop", "task_id": "task_a", "on": {"type": "resource", "resource": "file:team/r2.md", "reason": "Need r2"}},
            agent_id="agent_a1",
        )
    )
    assert loop_res["outcome"] == "would_loop" and loop_res["reason"] == "loop"
    assert loop_res["holding"] == ["file:team/dir/"] and loop_res["holding_total"] == 1

    # Release req_a's claim -> req_a2 gets ONE claim on file:team/dir/, BOTH w_a2_dir and w_a2_sub get wait.ended(claim_granted)
    # with the SAME claim_id, and Bob's w_b_other stays waiting!
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "rel_dir", "task_id": "task_a", "claim_id": clm_dir["claim"]["claim_id"]},
                agent_id="agent_a1",
            )
        )["outcome"]
        == "ok"
    )
    flush1 = await ops.flush_pending_wait_ends()
    assert flush1 == {"published": 2, "released_no_holder": 0}
    by_wid = {p["body"]["wait_id"]: p for p in outbox.published}
    assert set(by_wid) == {w_a2_dir["wait_id"], w_a2_sub["wait_id"]}
    granted_cid = by_wid[w_a2_dir["wait_id"]]["body"]["ended"]["claim"]["claim_id"]
    assert by_wid[w_a2_sub["wait_id"]]["body"]["ended"]["claim"]["claim_id"] == granted_cid
    assert by_wid[w_a2_dir["wait_id"]]["audience"]["id"] == "agent_a2"
    assert by_wid[w_a2_sub["wait_id"]]["audience"]["id"] == "agent_a2_w"

    # 3. C02 no-holder grant release: req_c waits behind req_b on file:team/dir/other.md.
    # req_a2 releases its granted claim -> req_b is granted & staged in pending_wait_ends.
    # Simulate crash window: task_b becomes terminal in custody BEFORE flush runs!
    w_c_other = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_c_other", "task_id": "task_c", "on": {"type": "resource", "resource": "file:team/dir/other.md", "reason": "C edit"}},
            agent_id="agent_c1",
            root_task_id="root_c",
            request_id="req_c",
            person_ref=BOB_REF,
        )
    )
    assert w_c_other["outcome"] == "ok"
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "rel_a2_dir", "task_id": "task_a2", "claim_id": granted_cid},
                agent_id="agent_a2",
                root_task_id="root_a2",
                request_id="req_a2",
                person_ref=ALICE_REF,
            )
        )["outcome"]
        == "ok"
    )
    # Mark task_b cancelled directly in custody table (simulating stop between grant and flush).
    with coord.connect() as conn:
        conn.begin_write()
        conn.execute(
            "UPDATE team_services_task_custody SET state = 'cancelled' WHERE team_id = ? AND task_id = ?",
            (TEAM, "task_b"),
        )
        conn.commit()

    outbox.published.clear()
    caplog.clear()
    caplog.set_level("INFO", logger="team_services.shared_work")
    flush_c02 = await ops.flush_pending_wait_ends()
    assert flush_c02 == {"published": 1, "released_no_holder": 1}
    assert any("shared_work_grant_released_no_holder" in r.getMessage() for r in caplog.records)
    assert len(outbox.published) == 1
    assert outbox.published[0]["body"]["wait_id"] == w_c_other["wait_id"]
    assert outbox.published[0]["body"]["ended"]["why"] == "claim_granted"
    assert outbox.published[0]["audience"]["id"] == "agent_c1"

    # 4. 2026-11-06 claim-under-own-wait holdback:
    # req_a claims file:team/hold/a.md. req_a2 waits on file:team/hold/. req_a2 ALSO claims file:team/hold/b.md (allowed!).
    # req_a releases file:team/hold/a.md -> req_a2's wait is HELD BACK until req_a2 releases file:team/hold/b.md!
    clm_ha = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c_ha", "task_id": "task_a", "resources": ["file:team/hold/a.md"], "reason": "Edit a"},
            agent_id="agent_a1",
        )
    )
    assert clm_ha["outcome"] == "ok"
    w_hold = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_hold", "task_id": "task_a2", "on": {"type": "resource", "resource": "file:team/hold/", "reason": "Take hold/"}},
            agent_id="agent_a2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_hold["outcome"] == "ok"
    clm_hb = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c_hb", "task_id": "task_a2", "resources": ["file:team/hold/b.md"], "reason": "Edit b under own wait"},
            agent_id="agent_a2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert clm_hb["outcome"] == "ok"

    outbox.published.clear()
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "rel_ha", "task_id": "task_a", "claim_id": clm_ha["claim"]["claim_id"]},
                agent_id="agent_a1",
            )
        )["outcome"]
        == "ok"
    )
    assert (await ops.flush_pending_wait_ends())["published"] == 0  # Held back!

    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "rel_hb", "task_id": "task_a2", "claim_id": clm_hb["claim"]["claim_id"]},
                agent_id="agent_a2",
                root_task_id="root_a2",
                request_id="req_a2",
                person_ref=ALICE_REF,
            )
        )["outcome"]
        == "ok"
    )
    assert (await ops.flush_pending_wait_ends())["published"] == 1  # Now granted!
    assert outbox.published[0]["body"]["wait_id"] == w_hold["wait_id"]
    assert outbox.published[0]["body"]["ended"]["why"] == "claim_granted"

    # 5. C01 team-maintenance terminal root cleanup & task handback wait cancellation:
    clm_m = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c_maint", "task_id": "task_maint", "resources": ["file:team/maint.md"], "reason": "Maint"},
            agent_id="agent_sys_1",
            agent_type="SystemMaintenance",
            root_task_id="root_maint",
            request_id="req_maint",
            person_ref=None,
        )
    )
    assert clm_m["outcome"] == "ok"
    w_m1 = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_m1", "task_id": "task_a2_w", "on": {"type": "resource", "resource": "file:team/maint.md", "reason": "W1"}},
            agent_id="agent_a2_w",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_m1["outcome"] == "ok"
    w_m2 = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_m2", "task_id": "task_c", "on": {"type": "resource", "resource": "file:team/maint.md", "reason": "W2"}},
            agent_id="agent_c1",
            root_task_id="root_c",
            request_id="req_c",
            person_ref=BOB_REF,
        )
    )
    assert w_m2["outcome"] == "ok"

    # Handback/move task_a2_w cancels w_m1 silently (no wait.ended), then C01 root_maint ends -> grants w_m2!
    outbox.published.clear()
    cancel_stats = ops.on_task_wait_ended(task_id="task_a2_w")
    assert cancel_stats["waits_cancelled"] == 1
    assert (await ops.flush_pending_wait_ends())["published"] == 0

    end_maint = ops.on_request_ended(root_task_id="root_maint")
    assert end_maint["claims_ended"] == 1 and end_maint["grants_made"] == 1
    assert (await ops.flush_pending_wait_ends())["published"] == 1
    assert outbox.published[0]["body"]["wait_id"] == w_m2["wait_id"]

    # 6. Wait 35-minute limit_reached expiry via background run() wake loop + startup prepare():
    w_req_timeout = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "w_req_to", "task_id": "task_a2", "on": {"type": "request", "root_task_id": "root_a"}},
            agent_id="agent_a2",
            root_task_id="root_a2",
            request_id="req_a2",
            person_ref=ALICE_REF,
        )
    )
    assert w_req_timeout["outcome"] == "ok" and w_req_timeout["holder_waiting_for_person"] is True

    outbox.published.clear()
    clock_now[0] = NOW + timedelta(minutes=36)
    stop = asyncio.Event()
    runner = asyncio.create_task(ops.run(stop))
    await asyncio.sleep(0.15)
    stop.set()
    await runner

    timeout_msgs = [p for p in outbox.published if p["body"]["wait_id"] == w_req_timeout["wait_id"]]
    assert len(timeout_msgs) == 1
    assert timeout_msgs[0]["body"]["ended"] == {"why": "limit_reached", "still": "waiting_for_person"}


def test_cp6_postgres_close_request_and_concurrency_races_c10_c19_c27_c29() -> None:
    """Real PostgreSQL 19: C27 close_request lifecycle + C29 20-iter claim race + C10/C19 20-iter delete vs claim/wait races."""

    import os
    import threading

    from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES
    from storage.config import PostgresStorageSettings
    from storage.coordination_repository import (
        COORDINATION_LOCKS_TABLE,
        PENDING_WAIT_ENDS_TABLE,
        WORK_CLAIMS_TABLE,
        WORK_CLAIM_RESOURCES_TABLE,
        WORK_WAITS_TABLE,
        list_pending_wait_ends,
        resources_overlap,
    )
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")
    settings = StorageSettings(backend=STORAGE_BACKEND_POSTGRES, postgres=PostgresStorageSettings(dsn=dsn))

    def _reset_pg_tables() -> None:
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
                "pinned_memory_facts_active",
                "pinned_memory_fact_events",
            ):
                conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
            conn.commit()

    # Part A: C27 close_request lifecycle on PostgreSQL 19.
    _reset_pg_tables()
    _run_c27_close_request_lifecycle(settings, POSTGRES)

    # Part B: C29 20-iteration Barrier(2) concurrent overlapping claims (file:team/x/ vs file:team/x/a.md).
    _reset_pg_tables()
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    mem_repo = create_pinned_memory_repository(settings)
    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="agent_a1", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)
    _claim_custody_task(custody, task_id="task_c", root_task_id="root_c", holder_agent_id="agent_c1", person_ref=ALICE_REF)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, POSTGRES, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, POSTGRES, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        open_request(conn, POSTGRES, team_id=TEAM, request_id="req_c", person_id=ALICE, root_task_id="root_c", now=NOW)
        conn.commit()

    ops = SharedWorkOperations(coord, _people(), custody, clock=lambda: NOW)

    for i in range(20):
        barrier = threading.Barrier(2)
        results: dict[str, dict[str, Any]] = {}
        errors: list[Exception] = []

        def _claim_worker(label: str, task_id: str, agent_id: str, root_id: str, req_id: str, pref: str, res_key: str) -> None:
            try:
                barrier.wait(timeout=10)
                results[label] = ops.answer(
                    _make_verified(
                        kind="shared_work.claim",
                        body={
                            "request_id": f"c29_{i}_{label}",
                            "task_id": task_id,
                            "resources": [res_key],
                            "reason": f"Concurrent claim {label} {i}",
                        },
                        agent_id=agent_id,
                        root_task_id=root_id,
                        request_id=req_id,
                        person_ref=pref,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(
            target=_claim_worker,
            args=("a", "task_a", "agent_a1", "root_a", "req_a", ALICE_REF, f"file:team/x_{i}/"),
        )
        t2 = threading.Thread(
            target=_claim_worker,
            args=("b", "task_b", "agent_b1", "root_b", "req_b", BOB_REF, f"file:team/x_{i}/a.md"),
        )
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not errors, f"C29 iteration {i} raised: {errors}"
        outcomes = sorted([results["a"]["outcome"], results["b"]["outcome"]])
        assert outcomes == ["claimed", "ok"], f"C29 iteration {i} unexpected outcomes: {results}"

        # Assert active work_claim_resources rows NEVER overlap for this iteration's folder/file.
        with coord.connect() as conn:
            active_keys = [
                str(r[0])
                for r in conn.execute(
                    f"""
                    SELECT resource_key FROM {WORK_CLAIM_RESOURCES_TABLE}
                    WHERE team_id = %s AND state = 'active' AND resource_key LIKE %s
                    """,
                    (TEAM, f"file:team/x_{i}/%"),
                ).fetchall()
            ]
        for idx1 in range(len(active_keys)):
            for idx2 in range(idx1 + 1, len(active_keys)):
                assert not resources_overlap(active_keys[idx1], active_keys[idx2])

    # Part C: C10/C19 20-iteration Barrier(2) races: real PinnedMemoryRepository delete vs shared_work.claim AND shared_work.wait!
    from storage.change_ledger import ChangeWriter, ChangeWriterKind
    from storage.pinned_memory_changes import MemoryWriter

    live_now = datetime.now(timezone.utc)
    ops_live = SharedWorkOperations(coord, _people(), custody, clock=lambda: live_now)
    sys_writer = MemoryWriter(team_id=TEAM, writer=ChangeWriter(ChangeWriterKind.SYSTEM, checked=False))
    alice_writer = MemoryWriter(
        team_id=TEAM,
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_a", person_id=ALICE, checked=False),
    )
    bob_writer = MemoryWriter(
        team_id=TEAM,
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_b", person_id=BOB, checked=False),
    )

    for i in range(20):
        created_claim = mem_repo.create_coremem(
            team_id=TEAM,
            fact_text=f"C19 claim race fact {i}",
            capacity=100,
            writer=sys_writer,
        )
        assert created_claim.fact is not None
        claim_mem_id = created_claim.fact.memory_id
        key_claim = f"record:memory_fact:coremem:{claim_mem_id}"
        b1 = threading.Barrier(2)
        res_claim: dict[str, Any] = {}
        err_claim: list[Exception] = []

        def _del_claim_fact() -> None:
            try:
                b1.wait(timeout=10)
                mem_repo.delete_coremem(
                    team_id=TEAM,
                    memory_id=claim_mem_id,
                    writer=alice_writer,
                )
            except Exception as exc:  # noqa: BLE001
                err_claim.append(exc)

        def _do_claim_fact() -> None:
            try:
                b1.wait(timeout=10)
                res_claim["reply"] = ops_live.answer(
                    _make_verified(
                        kind="shared_work.claim",
                        body={
                            "request_id": f"c19_clm_{i}",
                            "task_id": "task_a",
                            "resources": [key_claim],
                            "reason": f"Claim fact {i}",
                        },
                        agent_id="agent_a1",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                err_claim.append(exc)

        td = threading.Thread(target=_del_claim_fact)
        tc = threading.Thread(target=_do_claim_fact)
        td.start()
        tc.start()
        td.join(timeout=15)
        tc.join(timeout=15)
        assert not err_claim, f"C19 claim race iteration {i} raised: {err_claim}"
        reply_c = res_claim["reply"]
        if reply_c["outcome"] == "ok":
            # Claim committed before delete -> delete MUST have ended the claim!
            with coord.connect() as conn:
                crow = conn.execute(
                    f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = %s AND claim_id = %s",
                    (TEAM, reply_c["claim"]["claim_id"]),
                ).fetchone()
            assert crow is not None and str(crow[0]) == "ended"
        else:
            # Delete committed before claim -> read-only existence check MUST have refused with invalid_request!
            assert reply_c["outcome"] == "invalid_request"

        # Now test delete vs shared_work.wait (with a pre-existing claim on the fact so wait doesn't hit nothing_to_wait_for).
        created_wait = mem_repo.create_coremem(
            team_id=TEAM,
            fact_text=f"C19 wait race fact {i}",
            capacity=100,
            writer=sys_writer,
        )
        assert created_wait.fact is not None
        wait_mem_id = created_wait.fact.memory_id
        key_wait = f"record:memory_fact:coremem:{wait_mem_id}"
        pre_clm = ops_live.answer(
            _make_verified(
                kind="shared_work.claim",
                body={
                    "request_id": f"c19_pre_{i}",
                    "task_id": "task_b",
                    "resources": [key_wait],
                    "reason": f"Pre-claim fact {i}",
                },
                agent_id="agent_b1",
                root_task_id="root_b",
                request_id="req_b",
                person_ref=BOB_REF,
            )
        )
        assert pre_clm["outcome"] == "ok"

        b2 = threading.Barrier(2)
        res_wait: dict[str, Any] = {}
        err_wait: list[Exception] = []

        def _del_wait_fact() -> None:
            try:
                b2.wait(timeout=10)
                mem_repo.delete_coremem(
                    team_id=TEAM,
                    memory_id=wait_mem_id,
                    writer=bob_writer,
                )
            except Exception as exc:  # noqa: BLE001
                err_wait.append(exc)

        def _do_wait_fact() -> None:
            try:
                b2.wait(timeout=10)
                res_wait["reply"] = ops_live.answer(
                    _make_verified(
                        kind="shared_work.wait",
                        body={
                            "request_id": f"c19_wait_{i}",
                            "task_id": "task_c",
                            "on": {"type": "resource", "resource": key_wait, "reason": f"Wait fact {i}"},
                        },
                        agent_id="agent_c1",
                        root_task_id="root_c",
                        request_id="req_c",
                        person_ref=ALICE_REF,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                err_wait.append(exc)

        td2 = threading.Thread(target=_del_wait_fact)
        tw2 = threading.Thread(target=_do_wait_fact)
        td2.start()
        tw2.start()
        td2.join(timeout=15)
        tw2.join(timeout=15)
        assert not err_wait, f"C19 wait race iteration {i} raised: {err_wait}"
        reply_w = res_wait["reply"]
        if reply_w["outcome"] == "ok":
            # Wait committed before delete -> delete MUST have ended it with record_removed staged!
            wid = reply_w["wait_id"]
            with coord.connect() as conn:
                wrow = conn.execute(
                    f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = %s AND wait_id = %s",
                    (TEAM, wid),
                ).fetchone()
                pwe_map = {r.wait_id: r.ended for r in list_pending_wait_ends(conn, POSTGRES, team_id=TEAM)}
            assert wrow is not None and (str(wrow[0]), str(wrow[1])) == ("ended", "record_removed")
            assert pwe_map.get(wid) == {"why": "record_removed"}
        else:
            # Delete committed before wait -> read-only existence check MUST have refused with not_found!
            assert reply_w["outcome"] == "not_found"

    # Part D (C30): usermem deletes (both via delete_usermem with writer.team_id and direct empty team_id='')
    # racing shared_work.claim and shared_work.wait on PostgreSQL 19 -> ZERO phantom live claims or waits!
    from storage.coordination_repository import on_record_removed

    for i in range(20):
        created_um = mem_repo.create_usermem(
            canonical_user_id=ALICE,
            fact_text=f"C30 usermem claim race {i}",
            capacity=100,
            writer=alice_writer,
        )
        assert created_um.fact is not None
        um_id = created_um.fact.memory_id
        um_key = f"record:memory_fact:usermem:{um_id}"
        bu1 = threading.Barrier(2)
        res_um: dict[str, Any] = {}
        err_um: list[Exception] = []

        def _del_um_claim() -> None:
            try:
                bu1.wait(timeout=10)
                if i % 2 == 0:
                    mem_repo.delete_usermem(canonical_user_id=ALICE, memory_id=um_id, writer=alice_writer)
                else:
                    # Also exercise the empty team_id='' branch (e.g. expiry prune / writer-less delete).
                    with connect_postgres(dsn) as dconn:
                        dconn.begin_write()
                        dconn.execute(
                            "DELETE FROM pinned_memory_facts_active "
                            "WHERE bank = 'usermem' AND canonical_user_id = %s AND memory_id = %s",
                            (ALICE, um_id),
                        )
                        on_record_removed(
                            dconn,
                            POSTGRES,
                            team_id="",
                            resource_key=um_key,
                            person_scope=ALICE,
                            now=live_now,
                        )
                        dconn.commit()
            except Exception as exc:  # noqa: BLE001
                err_um.append(exc)

        def _do_um_claim() -> None:
            try:
                bu1.wait(timeout=10)
                res_um["reply"] = ops_live.answer(
                    _make_verified(
                        kind="shared_work.claim",
                        body={
                            "request_id": f"c30_um_clm_{i}",
                            "task_id": "task_a",
                            "resources": [um_key],
                            "reason": f"Claim usermem {i}",
                        },
                        agent_id="agent_a1",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                err_um.append(exc)

        tu1 = threading.Thread(target=_del_um_claim)
        tu2 = threading.Thread(target=_do_um_claim)
        tu1.start()
        tu2.start()
        tu1.join(timeout=15)
        tu2.join(timeout=15)
        assert not err_um, f"C30 usermem claim race iteration {i} raised: {err_um}"
        reply_uc = res_um["reply"]
        if reply_uc["outcome"] == "ok":
            with coord.connect() as conn:
                crow = conn.execute(
                    f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = %s AND claim_id = %s",
                    (TEAM, reply_uc["claim"]["claim_id"]),
                ).fetchone()
            assert crow is not None and str(crow[0]) == "ended"
        else:
            assert reply_uc["outcome"] == "invalid_request"

        # Now usermem delete vs shared_work.wait (pre-claimed by req_a, waited on by req_c of Alice).
        created_umw = mem_repo.create_usermem(
            canonical_user_id=ALICE,
            fact_text=f"C30 usermem wait race {i}",
            capacity=100,
            writer=alice_writer,
        )
        assert created_umw.fact is not None
        umw_id = created_umw.fact.memory_id
        umw_key = f"record:memory_fact:usermem:{umw_id}"
        pre_um = ops_live.answer(
            _make_verified(
                kind="shared_work.claim",
                body={
                    "request_id": f"c30_um_pre_{i}",
                    "task_id": "task_a",
                    "resources": [umw_key],
                    "reason": f"Pre-claim usermem {i}",
                },
                agent_id="agent_a1",
            )
        )
        assert pre_um["outcome"] == "ok"

        bu2 = threading.Barrier(2)
        res_umw: dict[str, Any] = {}
        err_umw: list[Exception] = []

        def _del_um_wait() -> None:
            try:
                bu2.wait(timeout=10)
                mem_repo.delete_usermem(canonical_user_id=ALICE, memory_id=umw_id, writer=alice_writer)
            except Exception as exc:  # noqa: BLE001
                err_umw.append(exc)

        def _do_um_wait() -> None:
            try:
                bu2.wait(timeout=10)
                res_umw["reply"] = ops_live.answer(
                    _make_verified(
                        kind="shared_work.wait",
                        body={
                            "request_id": f"c30_um_wait_{i}",
                            "task_id": "task_c",
                            "on": {"type": "resource", "resource": umw_key, "reason": f"Wait usermem {i}"},
                        },
                        agent_id="agent_c1",
                        root_task_id="root_c",
                        request_id="req_c",
                        person_ref=ALICE_REF,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                err_umw.append(exc)

        tuw1 = threading.Thread(target=_del_um_wait)
        tuw2 = threading.Thread(target=_do_um_wait)
        tuw1.start()
        tuw2.start()
        tuw1.join(timeout=15)
        tuw2.join(timeout=15)
        assert not err_umw, f"C30 usermem wait race iteration {i} raised: {err_umw}"
        reply_uw = res_umw["reply"]
        if reply_uw["outcome"] == "ok":
            wid = reply_uw["wait_id"]
            with coord.connect() as conn:
                wrow = conn.execute(
                    f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = %s AND wait_id = %s",
                    (TEAM, wid),
                ).fetchone()
                pwe_map = {r.wait_id: r.ended for r in list_pending_wait_ends(conn, POSTGRES, team_id=TEAM)}
            assert wrow is not None and (str(wrow[0]), str(wrow[1])) == ("ended", "record_removed")
            assert pwe_map.get(wid) == {"why": "record_removed"}
        else:
            assert reply_uw["outcome"] == "not_found"


@pytest.mark.asyncio
async def test_cp7_custody_service_and_custody_operations_shared_work_hooks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C31: real TeamCustodyService & CustodyOperations drive SharedWorkOperations hooks across all 4 cases."""

    from protocol1_durable.durable_receiver import DurableDelivery
    from storage.coordination_repository import WORK_CLAIMS_TABLE, WORK_WAITS_TABLE
    from storage.protocol1_durable_repository import NewDurableOutboxEntry, Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
    from storage.team_custody_repository import STATE_CLAIMED, TeamCustodyRepository
    from team_services.custody import TeamCustodyService
    from team_services.custody_operations import CustodyOperations

    class _NoopTeamView:
        async def sync_record(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    class _CustodyStubOutbox:
        def prepare_entry(self, **kwargs: Any) -> NewDurableOutboxEntry:
            kind = str(kwargs["kind"])
            body = dict(kwargs["body"])
            mid = f"019a0000-0000-7000-8000-{len(body):012d}"
            return NewDurableOutboxEntry(
                message_id=mid,
                owner_scope=f"team_services:{TEAM}",
                team_id=TEAM,
                kind=kind,
                primary_subject=f"ua.v1.{TEAM}.ts.work.control.{kwargs['audience']['id']}",
                primary_headers={},
                primary_frame_text=json.dumps({"kind": kind, "body": body}),
                primary_idempotency_key=f"{kind}:{mid}",
                created_at_utc=NOW,
                expires_at_utc=NOW + timedelta(days=1),
                effective_expires_at_utc=NOW + timedelta(days=1),
                task_id=str(body.get("task_id") or ""),
                correlation=dict(kwargs.get("correlation") or {}),
            )

        async def publish_entry(self, _entry: Any) -> None:
            return None

    settings = _settings(tmp_path, "cp7_c31_hooks.db")
    coord = create_coordination_repository(settings)
    custody_repo = TeamCustodyRepository(settings)
    Protocol1DurableOutboxRepository(settings)
    Protocol1ReplayLedger(settings, receiver_scope=f"work.team:{TEAM}")
    outbox = _RecordingOutbox()
    custody_outbox = _CustodyStubOutbox()

    # Seed root_a (with worker child task_a_child), root_b, and root_c.
    _claim_custody_task(custody_repo, task_id="root_a", root_task_id="root_a", holder_agent_id="agent_a1", person_ref=ALICE_REF)
    _claim_custody_task(
        custody_repo,
        task_id="task_a_child",
        root_task_id="root_a",
        holder_agent_id="agent_a_w1",
        person_ref=ALICE_REF,
        parent_task_id="root_a",
    )
    _claim_custody_task(custody_repo, task_id="root_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)
    _claim_custody_task(custody_repo, task_id="root_c", root_task_id="root_c", holder_agent_id="agent_c1", person_ref=BOB_REF)

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_c", person_id=BOB, root_task_id="root_c", now=NOW)
        conn.commit()

    ops = SharedWorkOperations(
        coord,
        _people(),
        custody_repo,
        outbox_fn=lambda: outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=_NoopTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: custody_outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW,
    )
    custody_svc.set_shared_work(ops)

    def _delivery(kind: str, body: dict[str, Any], *, agent_id: str, msg_id: str) -> DurableDelivery:
        vf = _make_verified(kind=kind, body=body, agent_id=agent_id, root_task_id=str(body.get("task_id") or "root_a"))
        setattr(vf.frame, "message_id", msg_id)
        setattr(vf.frame, "idempotency_key", f"{kind}:{msg_id}")
        vf = VerifiedFrame(
            frame=vf.frame,
            body=vf.body,
            raw=vf.raw,
            replay_key=ReplayKey(installation="inst_1", runtime="rt_1", membership_epoch=1, message_id=msg_id),
            frame_digest=vf.frame_digest,
            certificate=vf.certificate,
            authority=vf.authority,
            session=vf.session,
        )
        admission = ReplayAdmission.from_verified(f"work.team:{TEAM}", vf, now=NOW)
        return DurableDelivery(
            verified=vf,
            admission=admission,
            message=SimpleNamespace(metadata=SimpleNamespace(sequence=SimpleNamespace(stream=1), num_delivered=1)),
            stored_at=NOW,
            arrived_on=f"ua.v1.{TEAM}.sender.work.team",
        )

    # root_a claims file:team/shared.md; root_b claims file:team/other.md.
    clm_a = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c31_clm_a", "task_id": "root_a", "resources": ["file:team/shared.md"], "reason": "A edit"},
            agent_id="agent_a1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    assert clm_a["outcome"] == "ok"
    clm_b = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c31_clm_b", "task_id": "root_b", "resources": ["file:team/other.md"], "reason": "B edit"},
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert clm_b["outcome"] == "ok"

    # Case 2: Worker subtask task_a_child waits on file:team/other.md, then finishes via real handle_task_result_copy.
    # Must cancel ONLY task_a_child's wait and leave root_a's active claim on file:team/shared.md alive!
    w_child = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c31_w_child",
                "task_id": "task_a_child",
                "on": {"type": "resource", "resource": "file:team/other.md", "reason": "Child needs other"},
            },
            agent_id="agent_a_w1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    assert w_child["outcome"] == "ok"

    child_row = custody_repo.get(TEAM, "task_a_child")
    assert child_row is not None
    await custody_svc.handle_task_result_copy(
        _delivery(
            "task.result",
            {
                "task_id": "task_a_child",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": child_row.custody_token,
                    "answer": {"form": "text", "text": "Child done"},
                },
                "summary": "Child done",
            },
            agent_id="agent_a_w1",
            msg_id="019a0000-0000-7000-8000-00000000c311",
        )
    )
    with coord.connect() as conn:
        cw_state = conn.execute(
            f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = ? AND wait_id = ?",
            (TEAM, w_child["wait_id"]),
        ).fetchone()
        ca_state = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?",
            (TEAM, clm_a["claim"]["claim_id"]),
        ).fetchone()
    assert cw_state is not None and (str(cw_state[0]), str(cw_state[1])) == ("ended", "cancelled")
    assert ca_state is not None and str(ca_state[0]) == "active"

    # Case 3: Handback copy on root_c cancels root_c's pending wait silently (no wait.ended).
    w_c_hb = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c31_w_c_hb",
                "task_id": "root_c",
                "on": {"type": "resource", "resource": "file:team/other.md", "reason": "C waiting"},
            },
            agent_id="agent_c1",
            root_task_id="root_c",
            request_id="req_c",
            person_ref=BOB_REF,
        )
    )
    assert w_c_hb["outcome"] == "ok"
    c_row = custody_repo.get(TEAM, "root_c")
    assert c_row is not None
    outbox.published.clear()
    await custody_svc.handle_task_handback_copy(
        _delivery(
            "task.handback",
            {
                "task_id": "root_c",
                "handback_id": "hb_c31_1",
                "custody_token": c_row.custody_token,
                "disposition": "not_started",
                "launch_id": "launch_c31_1",
                "reason": "Shutting down cleanly",
                "actions": [],
            },
            agent_id="agent_c1",
            msg_id="019a0000-0000-7000-8000-00000000c312",
        )
    )
    with coord.connect() as conn:
        hb_w = conn.execute(
            f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = ? AND wait_id = ?",
            (TEAM, w_c_hb["wait_id"]),
        ).fetchone()
    assert hb_w is not None and (str(hb_w[0]), str(hb_w[1])) == ("ended", "cancelled")
    assert outbox.published == []

    # Re-claim root_c for Cases 1 and 4.
    with coord.connect() as conn:
        conn.begin_write()
        conn.execute(
            "UPDATE team_services_task_custody SET state = ?, holder_agent_id = ? WHERE team_id = ? AND task_id = ?",
            (STATE_CLAIMED, "agent_c1", TEAM, "root_c"),
        )
        conn.commit()

    # Case 1: root_b waits on file:team/shared.md; root_a finishes via real handle_task_result_copy ->
    # ends root_a's claim, grants root_b, and publishes wait.ended(claim_granted) to agent_b1!
    w_b_shared = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c31_w_b_shared",
                "task_id": "root_b",
                "on": {"type": "resource", "resource": "file:team/shared.md", "reason": "B takes shared"},
            },
            agent_id="agent_b1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert w_b_shared["outcome"] == "ok"

    a_row = custody_repo.get(TEAM, "root_a")
    assert a_row is not None
    outbox.published.clear()
    await custody_svc.handle_task_result_copy(
        _delivery(
            "task.result",
            {
                "task_id": "root_a",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": a_row.custody_token,
                    "answer": {"form": "text", "text": "Root A done"},
                },
                "summary": "Root A done",
            },
            agent_id="agent_a1",
            msg_id="019a0000-0000-7000-8000-00000000c313",
        )
    )
    assert len(outbox.published) == 1
    assert outbox.published[0]["body"]["wait_id"] == w_b_shared["wait_id"]
    assert outbox.published[0]["body"]["ended"]["why"] == "claim_granted"
    assert outbox.published[0]["audience"]["id"] == "agent_b1"

    # Case 4: Real CustodyOperations move cancels the moved task's unpublished grant and logs
    # event=shared_work_grant_released_no_holder, immediately granting & publishing to the next waiter!
    _claim_custody_task(custody_repo, task_id="root_d", root_task_id="root_d", holder_agent_id="agent_d1", person_ref=BOB_REF)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_d", person_id=BOB, root_task_id="root_d", now=NOW)
        conn.commit()
    w_c_move = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c31_w_c_move",
                "task_id": "root_c",
                "on": {"type": "resource", "resource": "file:team/other.md", "reason": "C before move"},
            },
            agent_id="agent_c1",
            root_task_id="root_c",
            request_id="req_c",
            person_ref=BOB_REF,
        )
    )
    w_d_next = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={
                "request_id": "c31_w_d_next",
                "task_id": "root_d",
                "on": {"type": "resource", "resource": "file:team/other.md", "reason": "D next"},
            },
            agent_id="agent_d1",
            root_task_id="root_d",
            request_id="req_d",
            person_ref=BOB_REF,
        )
    )
    assert w_c_move["outcome"] == "ok" and w_d_next["outcome"] == "ok"

    # Release root_b's claim via sync ops.answer so root_c's grant is staged in pending_wait_ends (unpublished).
    assert (
        ops.answer(
            _make_verified(
                kind="shared_work.release",
                body={"request_id": "c31_rel_b", "task_id": "root_b", "claim_id": clm_b["claim"]["claim_id"]},
                agent_id="agent_b1",
                root_task_id="root_b",
                request_id="req_b",
                person_ref=BOB_REF,
            )
        )["outcome"]
        == "ok"
    )
    # Drive REAL CustodyOperations.handle(custody.decide) pool reassignment with admin override ->
    # commits decide_custody_reassign, calls custody_service.notify_shared_work_task_moved(root_c),
    # releases root_c's unpublished grant with event=shared_work_grant_released_no_holder, and grants root_d!
    custody_ops = CustodyOperations(
        team_id=TEAM,
        custody_service=custody_svc,
        people=_people(),
        records_fn=lambda: None,
        trust_fn=lambda: None,
        clock=lambda: NOW + timedelta(minutes=6),
    )
    c_row_before_move = custody_repo.get(TEAM, "root_c")
    assert c_row_before_move is not None
    decide_body = {
        "request_id": "cmd_decide_c31",
        "task_id": "root_c",
        "seen_custody_token": c_row_before_move.custody_token,
        "decision": {
            "type": "reassign",
            "to": {"target": "pool", "pool": "Researcher"},
        },
        "override": {"warning_shown": "both_holders_may_act"},
    }
    decide_frame = _make_verified(
        kind="custody.decide",
        body=decide_body,
        agent_id="gateway_1",
        cert_roles=("gateway",),
        has_session=False,
        bound_type="command",
        root_task_id="cmd_decide_c31",
        request_id="cmd_decide_c31",
        person_ref=ADMIN_REF,
    )
    # Match gateway command_person's sender-signed authority check (issuer installation/runtime == certificate).
    setattr(decide_frame.certificate, "installation", "inst_1")
    setattr(decide_frame.certificate, "runtime", "rt_1")
    setattr(decide_frame.authority, "certificate", decide_frame.certificate)

    outbox.published.clear()
    caplog.clear()
    caplog.set_level("INFO", logger="storage.coordination_repository")
    decide_reply = await custody_ops.handle(decide_frame)
    assert decide_reply["outcome"] == "ok", f"Unexpected custody.decide reply: {decide_reply}"
    assert any("shared_work_grant_released_no_holder" in r.getMessage() for r in caplog.records)
    assert len(outbox.published) == 1
    assert outbox.published[0]["body"]["wait_id"] == w_d_next["wait_id"]
    assert outbox.published[0]["body"]["ended"]["why"] == "claim_granted"
    assert outbox.published[0]["audience"]["id"] == "agent_d1"


def test_cp7_repeat_terminal_close_skips_coordination_cleanup_c32(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C32: repeat close_request and repeat terminal team-maintenance saves skip end_request_coordination_tx."""

    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.runtime_snapshot_v3 import TaskSnapshotRecord
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage import coordination_repository as coord_mod
    from storage.change_ledger_schema import RequestState
    from storage.change_ledger import close_request, record_task_request_state

    settings = _settings(tmp_path, "cp7_c32.db")
    coord = create_coordination_repository(settings)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_c32", person_id=ALICE, root_task_id="root_c32", now=NOW)
        conn.commit()

    calls: list[tuple[str, str]] = []
    real_end = coord_mod.end_request_coordination_tx

    def _spy(conn: Any, dialect: Any, *, team_id: str, request_id: str = "", root_task_id: str = "", now: datetime) -> dict[str, int]:
        calls.append((request_id, root_task_id))
        return real_end(conn, dialect, team_id=team_id, request_id=request_id, root_task_id=root_task_id, now=now)

    monkeypatch.setattr(coord_mod, "end_request_coordination_tx", _spy)

    with coord.connect() as conn:
        conn.begin_write()
        close_request(conn, SQLITE, team_id=TEAM, request_id="req_c32", person_id=ALICE, state=RequestState.ENDED, now=NOW, root_task_id="root_c32")
        conn.commit()
    assert len(calls) == 1

    # Second close_request on already-closed request MUST be a no-op (0 additional cleanup calls).
    with coord.connect() as conn:
        conn.begin_write()
        close_request(conn, SQLITE, team_id=TEAM, request_id="req_c32", person_id=ALICE, state=RequestState.ENDED, now=NOW + timedelta(seconds=5), root_task_id="root_c32")
        conn.commit()
    assert len(calls) == 1

    # Ownerless team-maintenance root: runs cleanup on transition into terminal, skips on repeat terminal save.
    maint_snap = TaskSnapshotRecord(
        task_id="root_maint_c32",
        state=ProgressState.COMPLETED,
        task=Task(task_id="root_maint_c32", task_type=MessageMetaType.REQUEST, problem_statement="Maint"),
        header=MessageHeader(message_id="msg_m1", timestamp=NOW.isoformat()),
        meta=MessageMeta(),
        owner_person_id=None,
    )
    with coord.connect() as conn:
        conn.begin_write()
        record_task_request_state(conn, SQLITE, team_id=TEAM, task=maint_snap, now=NOW, previous_state=ProgressState.IN_PROGRESS)
        conn.commit()
    assert len(calls) == 2

    with coord.connect() as conn:
        conn.begin_write()
        record_task_request_state(conn, SQLITE, team_id=TEAM, task=maint_snap, now=NOW + timedelta(seconds=5), previous_state=ProgressState.COMPLETED)
        conn.commit()
    assert len(calls) == 2


def test_cp7_tasks_inventory_claims_and_waiting_for(tmp_path: Path) -> None:
    """A2: tasks.inventory.reply populates newest-first claims (max 8 + total, omitted when 0) and waiting_for."""

    from team_services.people import CommandPerson
    from team_services.tasks import TaskOperations

    settings = _settings(tmp_path, "cp7_inventory.db")
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)

    _claim_custody_task(custody, task_id="root_1", root_task_id="root_1", holder_agent_id="agent_a1", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="root_2", root_task_id="root_2", holder_agent_id="agent_a2", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="root_3", root_task_id="root_3", holder_agent_id="agent_a3", person_ref=ALICE_REF)

    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_1", person_id=ALICE, root_task_id="root_1", now=NOW)
        update_request_registry_metadata(conn, SQLITE, team_id=TEAM, request_id="req_1", title="Q4 roadmap", last_activity_at=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_2", person_id=ALICE, root_task_id="root_2", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_3", person_id=ALICE, root_task_id="root_3", now=NOW)
        lock_team_coordination(conn, SQLITE, TEAM)
        # Seed 9 live claims on root_1 (inventory must show newest 8 and claims_total == 9).
        for idx in range(9):
            insert_claim_tx(
                conn,
                SQLITE,
                team_id=TEAM,
                claim_id=f"clm_inv_{idx:02d}",
                request_id="req_1",
                root_task_id="root_1",
                person_id=ALICE,
                agent_id="agent_a1",
                task_id="root_1",
                reason=f"Claim {idx}",
                resources=[f"file:team/inv_{idx}.md"],
                created_at=NOW + timedelta(seconds=idx),
                ends_at=NOW + timedelta(minutes=15),
            )
        # Seed resource wait on root_2 (0 claims!).
        insert_wait_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            wait_id="wait_inv_res",
            request_id="req_2",
            root_task_id="root_2",
            task_id="root_2",
            person_id=ALICE,
            agent_id="agent_a2",
            target_type="resource",
            resource_key="file:team/inv_0.md",
            reason="Wait for inv_0",
            created_at=NOW,
            ends_by=NOW + timedelta(minutes=35),
        )
        # Seed 1 claim + request wait on root_3 targeting root_1.
        insert_claim_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            claim_id="clm_inv_r3",
            request_id="req_3",
            root_task_id="root_3",
            person_id=ALICE,
            agent_id="agent_a3",
            task_id="root_3",
            reason="Holding r3",
            resources=["file:team/r3.md"],
            created_at=NOW,
            ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn,
            SQLITE,
            team_id=TEAM,
            wait_id="wait_inv_req",
            request_id="req_3",
            root_task_id="root_3",
            task_id="root_3",
            person_id=ALICE,
            agent_id="agent_a3",
            target_type="request",
            target_root_task_id="root_1",
            target_request_id="req_1",
            created_at=NOW,
            ends_by=NOW + timedelta(minutes=35),
        )
        conn.commit()

    task_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=SimpleNamespace(),  # type: ignore[arg-type]
        stopper=SimpleNamespace(),  # type: ignore[arg-type]
        people=_people(),
        coordination_repository=coord,
        clock=lambda: NOW,
    )
    from custom_messages.wire.models import TasksInventoryBody

    reply = task_ops._build_inventory(
        CommandPerson(ALICE, TEAM, ("member",)),
        TasksInventoryBody(request_id="req_inv_1", offset=0, limit=20, child_offset=0, child_limit=20),
    )
    assert reply["outcome"] == "ok"
    by_root = {r["root_task_id"]: r for r in reply["roots"]}

    # root_1: 8 newest claims + claims_total=9, no waiting_for.
    assert by_root["root_1"]["claims_total"] == 9
    assert len(by_root["root_1"]["claims"]) == 8
    assert by_root["root_1"]["claims"][0]["claim_id"] == "clm_inv_08"
    assert "waiting_for" not in by_root["root_1"]

    # root_2: NO claims / claims_total keys (minItems: 1), resource waiting_for present.
    assert "claims" not in by_root["root_2"]
    assert "claims_total" not in by_root["root_2"]
    assert by_root["root_2"]["waiting_for"] == {
        "on": {"type": "resource", "resource": "file:team/inv_0.md"},
        "ends_by": "2026-12-07T19:35:00.000Z",
    }

    # root_3: 1 claim + request waiting_for with title from change_requests.
    assert by_root["root_3"]["claims_total"] == 1
    assert by_root["root_3"]["waiting_for"] == {
        "on": {"type": "request", "root_task_id": "root_1", "title": "Q4 roadmap"},
        "ends_by": "2026-12-07T19:35:00.000Z",
    }


def test_cp7_covered_team_services_record_busy_replies(tmp_path: Path) -> None:
    """A2: memory, schedules, and knowledge team services map ChangeRefusal.RECORD_BUSY to schema-valid record_busy replies."""

    from custom_messages.enums import ChangeRefusal
    from custom_messages.wire.frame import body_model
    from custom_messages.records.knowledge import KnowledgeError
    from storage.change_ledger import ChangeRefused
    from team_services.knowledge import _ledger_refusal_details
    from team_services.memory import MemoryOperations
    from team_services.people import CommandPerson
    from team_services.schedules import ScheduleOperations

    claim_block = {
        "claim_id": "clm_busy_1",
        "resource": "record:memory_fact:coremem:1",
        "ends_at": "2026-12-07T19:15:00.000Z",
        "whose": "same_person",
        "notes_total": 1,
    }
    busy_err = ChangeRefused(
        ChangeRefusal.RECORD_BUSY,
        "Another request holds a live claim on that record.",
        details={"retry_at": "2026-12-07T19:15:00.000Z", "claim": claim_block},
    )
    person = CommandPerson(ALICE, TEAM, ("member",))

    # 1. MemoryOperations._refusal -> schema-valid memory.replace.reply
    mem_ops = object.__new__(MemoryOperations)
    mem_reply = mem_ops._refusal("replace", {"bank": "coremem", "memory_id": 1}, person, busy_err)
    assert mem_reply["outcome"] == "record_busy"
    assert mem_reply["retry_at"] == "2026-12-07T19:15:00.000Z"
    assert mem_reply["claim"] == claim_block
    body_model("memory.replace.reply")[0].validate_python(mem_reply)

    # 2. ScheduleOperations._install_refusal & _refusal -> schema-valid schedules.{install,update}.reply
    sched_claim = {**claim_block, "resource": "record:schedule:sched_1"}
    sched_err = ChangeRefused(
        ChangeRefusal.RECORD_BUSY,
        "Schedule is claimed.",
        details={"retry_at": "2026-12-07T19:15:00.000Z", "claim": sched_claim},
    )
    sched_ops = object.__new__(ScheduleOperations)
    sched_install_reply = sched_ops._install_refusal(person, {"schedule_id": "sched_1"}, sched_err)
    assert sched_install_reply["outcome"] == "record_busy" and sched_install_reply["claim"] == sched_claim
    body_model("schedules.install.reply")[0].validate_python(sched_install_reply)

    sched_update_reply = sched_ops._refusal(person, "update", {"schedule_id": "sched_1"}, sched_err)
    assert sched_update_reply["outcome"] == "record_busy" and sched_update_reply["claim"] == sched_claim
    body_model("schedules.update.reply")[0].validate_python(sched_update_reply)

    # 3. KnowledgeOperations _ledger_refusal_details -> schema-valid knowledge.write.reply
    kb_claim = {**claim_block, "resource": "record:knowledge_page:team:guide"}
    kb_err = KnowledgeError(
        "record_busy",
        "Page is claimed.",
        details={"retry_at": "2026-12-07T19:15:00.000Z", "claim": kb_claim},
    )
    kb_details = _ledger_refusal_details("record_busy", kb_err)
    assert kb_details is not None
    kb_reply = {"outcome": "record_busy", "message": "Page is claimed.", **kb_details}
    body_model("knowledge.write.reply")[0].validate_python(kb_reply)


def test_c33_postgres_first_claim_serializes_with_empty_team_id_delete() -> None:
    """C33: SharedWorkOperations.__init__ pre-seeds the team lock row so even a team's very first claim serializes with empty-team_id deletes."""

    import os
    import threading
    import time

    from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES
    from storage.config import PostgresStorageSettings, StorageSettings
    from storage.coordination_repository import (
        COORDINATION_LOCKS_TABLE,
        PENDING_WAIT_ENDS_TABLE,
        WORK_CLAIMS_TABLE,
        create_coordination_repository,
        on_record_removed,
    )
    from storage.change_ledger import ChangeWriter, ChangeWriterKind
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")

    fresh_team = "team_c33_fresh"
    settings = StorageSettings(backend=STORAGE_BACKEND_POSTGRES, postgres=PostgresStorageSettings(dsn=dsn))
    coord = create_coordination_repository(settings)
    custody = TeamCustodyRepository(settings)
    mem_repo = create_pinned_memory_repository(settings)

    # Clear all coordination rows so fresh_team truly has zero lock rows before SharedWorkOperations starts.
    with connect_postgres(dsn) as conn:
        conn.begin_write()
        conn.execute(
            f"TRUNCATE TABLE {PENDING_WAIT_ENDS_TABLE}, work_waits, resource_notes, work_claim_resources, "
            f"work_claims, {COORDINATION_LOCKS_TABLE}, change_requests, pinned_memory_facts_active CASCADE"
        )
        open_request(
            conn,
            POSTGRES,
            team_id=fresh_team,
            request_id="req_c33",
            person_id=ALICE,
            root_task_id="root_c33",
            now=NOW,
        )
        conn.commit()

    # Create a usermem fact for Alice.
    created = mem_repo.create_usermem(
        canonical_user_id=ALICE,
        fact_text="C33 fresh team first claim race",
        capacity=100,
        writer=MemoryWriter(
            team_id=fresh_team,
            writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_c33", person_id=ALICE, checked=False),
        ),
    )
    assert created.fact is not None
    um_id = created.fact.memory_id
    um_key = f"record:memory_fact:usermem:{um_id}"

    # Verify fresh_team has no lock row yet before SharedWorkOperations.__init__.
    with connect_postgres(dsn) as conn:
        before = conn.execute(
            f"SELECT team_id FROM {COORDINATION_LOCKS_TABLE} WHERE team_id = %s",
            (fresh_team,),
        ).fetchone()
    assert before is None

    _claim_custody_task(
        custody,
        task_id="task_c33",
        root_task_id="root_c33",
        holder_agent_id="agent_a1",
        person_ref=ALICE_REF,
        team_id=fresh_team,
    )
    people_fresh = _FakePeople(fresh_team, dict(_people()._records))
    ops = SharedWorkOperations(
        coord,
        people_fresh,
        custody,
        clock=lambda: NOW,
    )

    # C33 invariant: the team's lock row exists immediately after SharedWorkOperations.__init__.
    with connect_postgres(dsn) as conn:
        after = conn.execute(
            f"SELECT team_id FROM {COORDINATION_LOCKS_TABLE} WHERE team_id = %s",
            (fresh_team,),
        ).fetchone()
    assert after is not None and str(after[0]) == fresh_team

    lock_held = threading.Event()
    commit_time: list[float] = []
    claim_finish_time: list[float] = []
    claim_reply: dict[str, Any] = {}
    errors: list[Exception] = []

    def _delete_with_empty_team_id() -> None:
        try:
            with connect_postgres(dsn) as dconn:
                dconn.begin_write()
                dconn.execute(
                    "DELETE FROM pinned_memory_facts_active "
                    "WHERE bank = 'usermem' AND canonical_user_id = %s AND memory_id = %s",
                    (ALICE, um_id),
                )
                on_record_removed(
                    dconn,
                    POSTGRES,
                    team_id="",
                    resource_key=um_key,
                    person_scope=ALICE,
                    now=NOW,
                )
                lock_held.set()
                time.sleep(0.25)
                commit_time.append(time.monotonic())
                dconn.commit()
        except Exception as exc:  # noqa: BLE001
            lock_held.set()
            errors.append(exc)

    def _first_claim() -> None:
        try:
            assert lock_held.wait(timeout=10)
            reply = ops.answer(
                _make_verified(
                    kind="shared_work.claim",
                    body={
                        "request_id": "c33_first_claim",
                        "task_id": "task_c33",
                        "resources": [um_key],
                        "reason": "First claim ever for fresh_team",
                    },
                    agent_id="agent_a1",
                    root_task_id="root_c33",
                    request_id="req_c33",
                    person_ref=ALICE_REF,
                    team_id=fresh_team,
                )
            )
            claim_finish_time.append(time.monotonic())
            claim_reply["reply"] = reply
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t_del = threading.Thread(target=_delete_with_empty_team_id)
    t_clm = threading.Thread(target=_first_claim)
    t_del.start()
    t_clm.start()
    t_del.join(timeout=15)
    t_clm.join(timeout=15)

    assert not errors, f"C33 serialization test raised: {errors}"
    assert commit_time and claim_finish_time
    # Claim must have waited for the open empty-team_id delete transaction to commit.
    assert claim_finish_time[0] >= commit_time[0]
    assert claim_reply["reply"]["outcome"] == "invalid_request"

    with connect_postgres(dsn) as conn:
        active_count = conn.execute(
            f"SELECT COUNT(*) FROM {WORK_CLAIMS_TABLE} WHERE team_id = %s AND state = 'active'",
            (fresh_team,),
        ).fetchone()
    assert active_count is not None and int(active_count[0]) == 0


@pytest.mark.asyncio
async def test_c43_subtask_completion_keeps_request_claim_and_terminal_holder_can_release_own_grant(
    tmp_path: Path,
) -> None:
    """C43: (a) A subtask that used its wait-granted claim and completed normally keeps the claim
    owned by the request (§7.4, matching direct claims); (b) an ended task's last holder may call
    shared_work.release to release its own unwanted grant (freeing it for the next FIFO waiter),
    but may NOT release another task's claim."""

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from protocol1_durable.durable_receiver import DurableDelivery
    from storage.coordination_repository import (
        WORK_CLAIMS_TABLE,
        WORK_WAITS_TABLE,
    )
    from storage.protocol1_durable_repository import (
        NewDurableOutboxEntry,
        Protocol1DurableOutboxRepository,
    )
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
    from team_services.custody import TeamCustodyService

    class _NoopTeamView:
        async def sync_record(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    class _CustodyStubOutbox:
        def prepare_entry(self, **kwargs: Any) -> NewDurableOutboxEntry:
            kind = str(kwargs["kind"])
            body = dict(kwargs["body"])
            mid = f"019a0000-0000-7000-8000-{len(body):012d}"
            return NewDurableOutboxEntry(
                message_id=mid,
                owner_scope=f"team_services:{TEAM}",
                team_id=TEAM,
                kind=kind,
                primary_subject=f"ua.v1.{TEAM}.ts.work.control.{kwargs['audience']['id']}",
                primary_headers={},
                primary_frame_text=json.dumps({"kind": kind, "body": body}),
                primary_idempotency_key=f"{kind}:{mid}",
                created_at_utc=NOW,
                expires_at_utc=NOW + timedelta(days=1),
                effective_expires_at_utc=NOW + timedelta(days=1),
                task_id=str(body.get("task_id") or ""),
                correlation=dict(kwargs.get("correlation") or {}),
            )

        async def publish_entry(self, _entry: Any) -> None:
            return None

    settings = _settings(tmp_path, "cp11_c43.db")
    coord = create_coordination_repository(settings)
    custody_repo = TeamCustodyRepository(settings)
    Protocol1DurableOutboxRepository(settings)
    Protocol1ReplayLedger(settings, receiver_scope=f"work.team:{TEAM}")
    outbox = _RecordingOutbox()
    custody_outbox = _CustodyStubOutbox()

    _claim_custody_task(custody_repo, task_id="root_a", root_task_id="root_a", holder_agent_id="agent_a1", person_ref=ALICE_REF)
    _claim_custody_task(custody_repo, task_id="root_b", root_task_id="root_b", holder_agent_id="agent_b1", person_ref=BOB_REF)
    _claim_custody_task(
        custody_repo,
        task_id="sub_b1",
        root_task_id="root_b",
        parent_task_id="root_b",
        holder_agent_id="agent_b_w1",
        person_ref=BOB_REF,
    )
    _claim_custody_task(
        custody_repo,
        task_id="sub_b2",
        root_task_id="root_b",
        parent_task_id="root_b",
        holder_agent_id="agent_b_w2",
        person_ref=BOB_REF,
    )
    _claim_custody_task(custody_repo, task_id="root_c", root_task_id="root_c", holder_agent_id="agent_c1", person_ref=ALICE_REF)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_a", person_id=ALICE, root_task_id="root_a", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_b", person_id=BOB, root_task_id="root_b", now=NOW)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_c", person_id=ALICE, root_task_id="root_c", now=NOW)
        conn.commit()

    ops = SharedWorkOperations(
        coord,
        _people(),
        custody_repo,
        outbox_fn=lambda: outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW,
    )
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=_NoopTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: custody_outbox,  # type: ignore[arg-type,return-value]
        installation_fn=lambda: "inst_1",
        clock=lambda: NOW,
    )
    custody_svc.set_shared_work(ops)

    def _result_delivery(task_id: str, agent_id: str, state: str, msg_id: str) -> DurableDelivery:
        row = custody_repo.get(TEAM, task_id)
        assert row is not None
        outcome: dict[str, Any] = {"state": state, "custody_token": row.custody_token}
        if state == "completed":
            outcome["answer"] = {"form": "text", "text": state}
        elif state == "cancelled":
            outcome["reason"] = "stopped"
        body = {"task_id": task_id, "sequence": 1, "outcome": outcome, "summary": state}
        vf = _make_verified(
            kind="task.result", body=body, agent_id=agent_id, root_task_id="root_b", request_id="req_b", person_ref=BOB_REF
        )
        setattr(vf.frame, "message_id", msg_id)
        setattr(vf.frame, "idempotency_key", f"task.result:{msg_id}")
        vf_real = VerifiedFrame(
            frame=vf.frame,
            body=vf.body,
            raw=vf.raw,
            replay_key=ReplayKey(installation="inst_1", runtime="rt_1", membership_epoch=1, message_id=msg_id),
            frame_digest=vf.frame_digest,
            certificate=vf.certificate,
            authority=vf.authority,
            session=vf.session,
        )
        return DurableDelivery(
            verified=vf_real,
            admission=ReplayAdmission.from_verified(f"work.team:{TEAM}", vf_real, now=NOW),
            message=SimpleNamespace(metadata=SimpleNamespace(sequence=SimpleNamespace(stream=1), num_delivered=1)),
            stored_at=NOW,
            arrived_on=f"ua.v1.{TEAM}.sender.work.team",
        )

    # 1. root_a claims file:team/c43_1.md and file:team/c43_2.md.
    clm_a1 = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c43_clm_a1", "task_id": "root_a", "resources": ["file:team/c43_1.md"], "reason": "A1"},
            agent_id="agent_a1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    clm_a2 = ops.answer(
        _make_verified(
            kind="shared_work.claim",
            body={"request_id": "c43_clm_a2", "task_id": "root_a", "resources": ["file:team/c43_2.md"], "reason": "A2"},
            agent_id="agent_a1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    assert clm_a1["outcome"] == "ok" and clm_a2["outcome"] == "ok"

    # sub_b1 waits on c43_1.md; sub_b2 waits on c43_2.md; root_c waits behind sub_b2 on c43_2.md.
    w_b1 = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "c43_wb1", "task_id": "sub_b1", "on": {"type": "resource", "resource": "file:team/c43_1.md", "reason": "B1"}},
            agent_id="agent_b_w1",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    w_b2 = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "c43_wb2", "task_id": "sub_b2", "on": {"type": "resource", "resource": "file:team/c43_2.md", "reason": "B2"}},
            agent_id="agent_b_w2",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    w_c = ops.answer(
        _make_verified(
            kind="shared_work.wait",
            body={"request_id": "c43_wc", "task_id": "root_c", "on": {"type": "resource", "resource": "file:team/c43_2.md", "reason": "C"}},
            agent_id="agent_c1",
            root_task_id="root_c",
            request_id="req_c",
            person_ref=ALICE_REF,
        )
    )
    assert w_b1["outcome"] == "ok" and w_b2["outcome"] == "ok" and w_c["outcome"] == "ok"

    # root_a releases both -> sub_b1 and sub_b2 both receive published wait-granted claims!
    ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "c43_rel_a1", "task_id": "root_a", "claim_id": clm_a1["claim"]["claim_id"]},
            agent_id="agent_a1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "c43_rel_a2", "task_id": "root_a", "claim_id": clm_a2["claim"]["claim_id"]},
            agent_id="agent_a1",
            root_task_id="root_a",
            request_id="req_a",
            person_ref=ALICE_REF,
        )
    )
    await ops.flush_pending_wait_ends()
    by_wait = {p["body"]["wait_id"]: p["body"]["ended"]["claim"]["claim_id"] for p in outbox.published if p.get("kind") == "wait.ended"}
    clm_b1_id = by_wait[w_b1["wait_id"]]
    clm_b2_id = by_wait[w_b2["wait_id"]]

    # 2. C43(a): sub_b1 completes normally -> claim STAYS ACTIVE for req_b (§7.4, consistent with direct claims)!
    await custody_svc.handle_task_result_copy(
        _result_delivery("sub_b1", "agent_b_w1", "completed", "019a0000-0000-7000-8000-00000000c431")
    )
    with coord.connect() as conn:
        b1_state = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?",
            (TEAM, clm_b1_id),
        ).fetchone()
    assert b1_state is not None and str(b1_state[0]) == "active"

    # 3. C43(b): sub_b2 is cancelled in custody; then sub_b2's agent releases its own unwanted late grant!
    await custody_svc.handle_task_result_copy(
        _result_delivery("sub_b2", "agent_b_w2", "cancelled", "019a0000-0000-7000-8000-00000000c432")
    )
    # Terminal sub_b2 CANNOT release sub_b1's claim (different task_id) -> not_found, clm_b1 stays active!
    cross_rel = ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "c43_cross_rel", "task_id": "sub_b2", "claim_id": clm_b1_id},
            agent_id="agent_b_w2",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert cross_rel["outcome"] == "not_found"

    # Terminal sub_b2 CAN release its OWN unwanted grant clm_b2 -> ok, ends clm_b2, grants root_c!
    own_rel = ops.answer(
        _make_verified(
            kind="shared_work.release",
            body={"request_id": "c43_own_rel", "task_id": "sub_b2", "claim_id": clm_b2_id},
            agent_id="agent_b_w2",
            root_task_id="root_b",
            request_id="req_b",
            person_ref=BOB_REF,
        )
    )
    assert own_rel["outcome"] == "ok"

    with coord.connect() as conn:
        b1_after = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?", (TEAM, clm_b1_id)
        ).fetchone()
        b2_after = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?", (TEAM, clm_b2_id)
        ).fetchone()
        c_wait = conn.execute(
            f"SELECT state, ended_why, granted_claim_id FROM {WORK_WAITS_TABLE} WHERE team_id = ? AND wait_id = ?",
            (TEAM, w_c["wait_id"]),
        ).fetchone()
    assert b1_after is not None and str(b1_after[0]) == "active"
    assert b2_after is not None and str(b2_after[0]) == "released"
    assert c_wait is not None and str(c_wait[0]) == "granted" and str(c_wait[1]) == "claim_granted"
    assert str(c_wait[2]) != ""


def test_pr298_f6_f8_f9_f12_f15_service_regressions(tmp_path: Path) -> None:
    """PR #298 regressions: F6 (detect_wait_loop ignores ended resource), F8 (startup reconciliation),
    F9 (shared_work.note refuses removed record), F12 (may_hand_on_for_task for workers),
    F15 (reply trimming + newest-first this_request.waits)."""

    from custom_messages.enums import ObjectiveStatus
    from custom_messages.records.objectives import ObjectiveRecord
    from storage.change_ledger_schema import RequestState
    from storage.change_ledger import close_request, open_request
    from storage.coordination_repository import (
        WORK_CLAIMS_TABLE,
        WORK_WAITS_TABLE,
        insert_claim_tx,
        insert_wait_tx,
        lock_team_coordination,
        on_record_removed,
    )
    from storage.objective_changes import ObjectiveWriter
    from storage.objective_repository import create_objective_repository
    from team_services.people import RootTaskCaller
    from team_services.shared_work import _trim_coordination_reply_to_budget, detect_wait_loop

    st = _settings(tmp_path, "pr298_svc.db")
    coord = create_coordination_repository(st)
    custody = TeamCustodyRepository(st)
    people = _people()
    objs = create_objective_repository(st)

    def clock() -> datetime:
        return NOW

    ops = SharedWorkOperations(coord, people, custody, clock=clock)

    _claim_custody_task(custody, task_id="task_a", root_task_id="root_a", holder_agent_id="ag_a", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_b", root_task_id="root_b", holder_agent_id="ag_b", person_ref=ALICE_REF)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="root_a", person_id=ALICE, now=clock())
        open_request(conn, SQLITE, team_id=TEAM, request_id="root_b", person_id=ALICE, now=clock())
        conn.commit()

    # F6: partial on_record_removed on multi-resource claim must NOT cause phantom detect_wait_loop!
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_f6_a", request_id="root_a", root_task_id="root_a",
            person_id=ALICE, agent_id="ag_a", task_id="task_a", reason="two",
            resources=["record:schedule:f6_s1", "record:schedule:f6_s2"],
            created_at=clock(), ends_at=clock() + timedelta(minutes=15),
        )
        on_record_removed(conn, SQLITE, team_id=TEAM, resource_key="record:schedule:f6_s1", person_scope="", now=clock())
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_f6_b", request_id="root_b", root_task_id="root_b",
            person_id=ALICE, agent_id="ag_b", task_id="task_b", reason="s3",
            resources=["record:schedule:f6_s3"],
            created_at=clock(), ends_at=clock() + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_f6_b", request_id="root_b", root_task_id="root_b",
            task_id="task_b", person_id=ALICE, agent_id="ag_b", target_type="resource",
            resource_key="record:schedule:f6_s1", reason="waiting s1",
            created_at=clock(), ends_by=clock() + timedelta(minutes=30),
        )
        would_loop, held = detect_wait_loop(
            conn, SQLITE, team_id=TEAM, waiting_request_id="root_a", blockers={"root_b"}, now=clock()
        )
        conn.commit()
    assert would_loop is False and held == []

    # F9: shared_work.note refuses a deleted Objective with invalid_request!
    objs.insert_objective(
        ObjectiveRecord(
            objective_id="obj_f9",
            owner_agent_id="lead_1",
            title="F9 Obj",
            desired_outcome="Goal",
            why="test",
            horizon="finite",
            created_at=clock().isoformat(),
            updated_at=clock().isoformat(),
        ),
        writer=ObjectiveWriter.person(TEAM, ALICE),
    )

    def _del_f9(o: ObjectiveRecord) -> bool:
        o.status = ObjectiveStatus.DELETED
        o.deleted_at = clock().isoformat()
        o.updated_at = (clock() + timedelta(seconds=1)).isoformat()
        return True

    objs.change_objective("obj_f9", change=_del_f9, owner_agent_id="lead_1", writer=ObjectiveWriter.person(TEAM, ALICE))
    note_refused = ops.answer(
        _make_verified(
            kind="shared_work.note",
            body={
                "request_id": "cmd_note_f9",
                "task_id": "task_a",
                "resource": "record:objective:obj_f9",
                "text": "Should be refused",
            },
            agent_id="ag_a",
            root_task_id="root_a",
            request_id="root_a",
            person_ref=ALICE_REF,
        )
    )
    assert note_refused["outcome"] == "invalid_request"

    # F15: this_request.waits is newest-first (ORDER BY seq DESC) & reply budget trimmer trims notes then claims.
    with coord.connect() as conn:
        conn.begin_write()
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_f15_old", request_id="root_a", root_task_id="root_a",
            task_id="task_a", person_id=ALICE, agent_id="ag_a", target_type="resource",
            resource_key="file:team/a1/", reason="older",
            created_at=clock(), ends_by=clock() + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_f15_new", request_id="root_a", root_task_id="root_a",
            task_id="task_a", person_id=ALICE, agent_id="ag_a", target_type="resource",
            resource_key="file:team/a2/", reason="newer",
            created_at=clock() + timedelta(seconds=5), ends_by=clock() + timedelta(minutes=30),
        )
        conn.commit()
    lst = ops.answer(
        _make_verified(
            kind="shared_work.list",
            body={"task_id": "task_a", "offset": 0, "limit": 50},
            agent_id="ag_a",
            root_task_id="root_a",
            request_id="root_a",
            person_ref=ALICE_REF,
        )
    )
    assert lst["outcome"] == "ok"
    assert [w["wait_id"] for w in lst["this_request"]["waits"][:2]] == ["wait_f15_new", "wait_f15_old"]

    big_reply: dict[str, Any] = {
        "outcome": "ok",
        "resources": [
            {
                "resource": "file:team/big/",
                "claims": [
                    {"claim_id": "c_late", "ends_at": "2026-12-08T12:30:00.000Z"},
                    {"claim_id": "c_soon", "ends_at": "2026-12-08T12:05:00.000Z"},
                ],
                "claims_total": 2,
                "notes": [
                    {"note_id": "n_new", "written_at": "2026-12-08T12:02:00.000Z", "text": "x" * 200},
                    {"note_id": "n_old", "written_at": "2026-12-08T12:01:00.000Z", "text": "y" * 200},
                ],
                "notes_total": 2,
                "can_wait": True,
            }
        ],
    }
    _trim_coordination_reply_to_budget(big_reply, max_bytes=420)
    res_list = big_reply["resources"]
    assert len(res_list) == 1  # Never drops requested resource!
    assert res_list[0]["notes_total"] == 2
    assert res_list[0]["claims_total"] == 2
    assert len(res_list[0]["notes"]) < 2  # Oldest note dropped first!

    # F8: startup reconciliation ends orphaned claims of closed change_requests and cancels waits of closed requests!
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_closed_f8", person_id=ALICE, now=clock())
        close_request(conn, SQLITE, team_id=TEAM, request_id="req_closed_f8", person_id=ALICE, state=RequestState.ENDED, now=clock())
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_orphan_f8", request_id="req_closed_f8",
            root_task_id="req_closed_f8", person_id=ALICE, agent_id="ag_dead", task_id="task_dead",
            reason="orphaned", resources=["file:team/orphan/"],
            created_at=clock(), ends_at=clock() + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_orphan_f8", request_id="req_closed_f8",
            root_task_id="req_closed_f8", task_id="task_dead", person_id=ALICE, agent_id="ag_dead",
            target_type="resource", resource_key="file:team/other/", reason="orphaned wait",
            created_at=clock(), ends_by=clock() + timedelta(minutes=30),
        )
        conn.commit()
    ops._sweep_due_sync(reconcile_on_startup=True)
    with coord.connect() as conn:
        clm_row = conn.execute(
            f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE team_id = ? AND claim_id = ?", (TEAM, "clm_orphan_f8")
        ).fetchone()
        wait_row = conn.execute(
            f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE team_id = ? AND wait_id = ?", (TEAM, "wait_orphan_f8")
        ).fetchone()
    assert clm_row is not None and str(clm_row[0]) == "ended"
    assert wait_row is not None and str(wait_row[0]) == "ended" and str(wait_row[1]) == "cancelled"

    # F12: delegated worker with lead-delegable access passes _check_folder_key_access and _check_account_key_access
    # via read-only may_hand_on_for_task before its first real tool call!
    from custom_messages.contracts.access_v2 import AccessDecisionV1, AccessLevel, TargetKind

    hand_on_calls: list[tuple[TargetKind, str, AccessLevel]] = []

    class _FakeAccessService:
        def agent_role_of(self, _agent_type: str) -> str:
            return "worker"

        def decide_folder(self, *, target_id: str, is_file: bool, level: AccessLevel, **_kw: Any) -> AccessDecisionV1:
            return AccessDecisionV1(
                allowed=False,
                tool_id="fn:files",
                operation=f"{'file' if is_file else 'folder'}.{level.value}",
                level=level,
                folder_id=target_id,
                reason="no task grant yet",
            )

        def decide(self, *, resolution: Any, **_kw: Any) -> AccessDecisionV1:
            return AccessDecisionV1(
                allowed=False,
                tool_id=resolution.tool_id,
                operation=resolution.operation,
                level=resolution.level,
                reason="no task grant yet",
            )

        def may_hand_on_for_task(
            self, _agent: Any, _person: Any, target: Any, level: AccessLevel, _task_id: Any
        ) -> bool:
            hand_on_calls.append((target.kind, target.id, level))
            return True

    ops_f12 = SharedWorkOperations(
        coord, people, custody, access_service_fn=lambda: _FakeAccessService(), clock=clock  # type: ignore[arg-type,return-value]
    )
    worker_caller = RootTaskCaller(
        agent_id="ag_b",
        agent_type="ResearchWorker",
        task_id="task_b",
        root_task_id="root_b",
        request_id="root_b",
        person_id=ALICE,
        person_ref=ALICE_REF,
        schedule_id=None,
        person=None,
        decision_roles=("member",),
    )
    assert ops_f12._check_folder_key_access(worker_caller, "file:data/finance/", level=AccessLevel.WRITE) is None
    assert ops_f12._check_account_key_access(worker_caller, "account:http:gmail:team", level=AccessLevel.WRITE) is None
    assert (TargetKind.FOLDER, "data/finance", AccessLevel.WRITE) in hand_on_calls
    assert (TargetKind.TOOL, "http:gmail", AccessLevel.WRITE) in hand_on_calls


@pytest.mark.asyncio
async def test_c75_f8_startup_custody_sweeps_and_real_cedar_f12_hand_on(tmp_path: Path) -> None:
    """C75: Full coverage for F8 startup paths (3a terminal custody with open change_request,
    3b task_lost_holder vs same-holder preserved, 3c missing/deleted schedule with active claim+wait),
    both custody sweeps (sweep_dead_holder_stop_requested + close_finished_legacy_migrated_rows),
    and real-Cedar F12 may_hand_on_for_task (worker allowed without writing grants; job-run worker refused)."""

    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        DelegationMode,
        GrantKind,
        GrantLifetime,
        GrantV1,
        PersonStanding,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
        TeamPersonV1,
    )
    from storage.access_repository import AccessRepository
    from storage.change_ledger import open_request
    from storage.coordination_repository import (
        WORK_CLAIMS_TABLE,
        WORK_WAITS_TABLE,
        insert_claim_tx,
        insert_wait_tx,
        list_pending_wait_ends,
        lock_team_coordination,
    )
    from storage.schedule_repository import create_schedule_repository
    from storage.team_custody_repository import LEGACY_MIGRATION_REQUESTER, TEAM_CUSTODY_TABLE
    from team_services.custody import TeamCustodyService
    from team_services.people import RootTaskCaller

    st = _settings(tmp_path, "c75_f8_f12.db")
    coord = create_coordination_repository(st)
    custody = TeamCustodyRepository(st)
    create_schedule_repository(st)  # Ensure scheduled_messages table exists for 3c!
    people = _people()

    def clock() -> datetime:
        return NOW

    class _NoopTeamView:
        async def sync_record(self, *_a: Any, **_k: Any) -> None:
            return None

    ops = SharedWorkOperations(coord, people, custody, clock=clock)
    custody_svc = TeamCustodyService(
        team_id=TEAM,
        repository=custody,
        team_view=_NoopTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: "inst_1",
        clock=clock,
    )
    custody_svc.set_shared_work(ops)

    # 1. Startup 3a: open change_request whose root custody is terminal -> active claim ended!
    _claim_custody_task(custody, task_id="root_term_3a", root_task_id="root_term_3a", holder_agent_id="ag_3a", person_ref=ALICE_REF)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="root_term_3a", person_id=ALICE, now=NOW)
        conn.execute(
            f"UPDATE {TEAM_CUSTODY_TABLE} SET state = 'completed' WHERE team_id = ? AND task_id = ?",
            (TEAM, "root_term_3a"),
        )
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_term_3a", request_id="root_term_3a",
            root_task_id="root_term_3a", person_id=ALICE, agent_id="ag_3a", task_id="root_term_3a",
            reason="terminal root custody", resources=["file:team/term3a/"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    # 2. Startup 3b: task_lost_holder (different holder + queued) cancelled, while same-holder stays WAITING!
    _claim_custody_task(custody, task_id="task_same_3b", root_task_id="root_3b", holder_agent_id="ag_same", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_moved_3b", root_task_id="root_3b", holder_agent_id="ag_new_holder", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="task_queued_3b", root_task_id="root_3b", holder_agent_id="ag_q", person_ref=ALICE_REF, queued_only=True)
    with coord.connect() as conn:
        conn.begin_write()
        open_request(conn, SQLITE, team_id=TEAM, request_id="root_3b", person_id=ALICE, now=NOW)
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_blocker_3b", request_id="root_other_3b",
            root_task_id="root_other_3b", person_id=ALICE, agent_id="ag_blk", task_id="root_other_3b",
            reason="holds folder", resources=["file:team/busy3b/"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_same_3b", request_id="root_3b", root_task_id="root_3b",
            task_id="task_same_3b", person_id=ALICE, agent_id="ag_same", target_type="resource",
            resource_key="file:team/busy3b/", reason="same holder",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_moved_3b", request_id="root_3b", root_task_id="root_3b",
            task_id="task_moved_3b", person_id=ALICE, agent_id="ag_old_holder", target_type="resource",
            resource_key="file:team/busy3b/", reason="different holder",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_queued_3b", request_id="root_3b", root_task_id="root_3b",
            task_id="task_queued_3b", person_id=ALICE, agent_id="ag_q", target_type="resource",
            resource_key="file:team/busy3b/", reason="queued not claimed",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        # 3. Startup 3c: missing/deleted schedule record holding BOTH an active claim AND a wait at startup!
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_sched_3c", request_id="root_3b", root_task_id="root_3b",
            person_id=ALICE, agent_id="ag_same", task_id="task_same_3b", reason="deleted sched",
            resources=["record:schedule:sched_gone_3c"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_wait_tx(
            conn, SQLITE, team_id=TEAM, wait_id="wait_sched_3c", request_id="root_other_3b", root_task_id="root_other_3b",
            task_id="root_other_3b", person_id=ALICE, agent_id="ag_blk", target_type="resource",
            resource_key="record:schedule:sched_gone_3c", reason="waiting deleted sched",
            created_at=NOW, ends_by=NOW + timedelta(minutes=30),
        )
        conn.commit()

    ops._sweep_due_sync(reconcile_on_startup=True)
    with coord.connect() as conn:
        assert conn.execute(f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE claim_id = 'clm_term_3a'").fetchone()[0] == "ended"
        assert conn.execute(f"SELECT state FROM {WORK_WAITS_TABLE} WHERE wait_id = 'wait_same_3b'").fetchone()[0] == "waiting"
        assert tuple(conn.execute(f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE wait_id = 'wait_moved_3b'").fetchone()) == ("ended", "cancelled")
        assert tuple(conn.execute(f"SELECT state, ended_why FROM {WORK_WAITS_TABLE} WHERE wait_id = 'wait_queued_3b'").fetchone()) == ("ended", "cancelled")
        assert conn.execute(f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE claim_id = 'clm_sched_3c'").fetchone()[0] == "ended"
        pending_3c = list_pending_wait_ends(conn, SQLITE, team_id=TEAM)
        assert any(p.wait_id == "wait_sched_3c" and p.ended == {"why": "record_removed"} for p in pending_3c)

    # 4. Custody sweeps: sweep_dead_holder_stop_requested AND close_finished_legacy_migrated_rows run shared-work cleanup!
    _claim_custody_task(custody, task_id="root_dead_sw", root_task_id="root_dead_sw", holder_agent_id="ag_dead_sw", person_ref=ALICE_REF)
    _claim_custody_task(custody, task_id="root_leg_sw", root_task_id="root_leg_sw", holder_agent_id="ag_leg_sw", person_ref=ALICE_REF)
    with coord.connect() as conn:
        conn.begin_write()
        conn.execute(
            f"UPDATE {TEAM_CUSTODY_TABLE} SET stop_requested_at = ? WHERE team_id = ? AND task_id = ?",
            ((NOW - timedelta(minutes=5)).isoformat(), TEAM, "root_dead_sw"),
        )
        conn.execute(
            f"""
            UPDATE {TEAM_CUSTODY_TABLE}
            SET requester_id = ?, custody_token = 1, holder_runtime_id = NULL, holder_session_id = NULL
            WHERE team_id = ? AND task_id = ?
            """,
            (LEGACY_MIGRATION_REQUESTER, TEAM, "root_leg_sw"),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS completed_tasks (team_id TEXT, task_id TEXT PRIMARY KEY, status TEXT)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO completed_tasks (team_id, task_id, status) VALUES (?, ?, ?)",
            (TEAM, "root_leg_sw", "completed"),
        )
        lock_team_coordination(conn, SQLITE, TEAM)
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_dead_sw", request_id="req_root_dead_sw",
            root_task_id="root_dead_sw", person_id=ALICE, agent_id="ag_dead_sw", task_id="root_dead_sw",
            reason="dead stop", resources=["file:team/deadsw/"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        insert_claim_tx(
            conn, SQLITE, team_id=TEAM, claim_id="clm_leg_sw", request_id="req_root_leg_sw",
            root_task_id="root_leg_sw", person_id=ALICE, agent_id="ag_leg_sw", task_id="root_leg_sw",
            reason="legacy done", resources=["file:team/legsw/"],
            created_at=NOW, ends_at=NOW + timedelta(minutes=15),
        )
        conn.commit()

    async def _window_closed(*_a: Any, **_k: Any) -> None:
        return None

    custody_svc._holder_custody_window_open_until = _window_closed  # type: ignore[method-assign]
    closed_dead = await custody_svc.sweep_dead_holder_stop_requested(now=NOW)
    assert any(r.task_id == "root_dead_sw" for r in closed_dead)
    closed_legacy = await custody_svc.close_finished_legacy_migrated_rows(now=NOW)
    assert any(r.task_id == "root_leg_sw" for r in closed_legacy)
    with coord.connect() as conn:
        assert conn.execute(f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE claim_id = 'clm_dead_sw'").fetchone()[0] == "ended"
        assert conn.execute(f"SELECT state FROM {WORK_CLAIMS_TABLE} WHERE claim_id = 'clm_leg_sw'").fetchone()[0] == "ended"

    # 5. Real-Cedar F12 test: TeamLead holds an automatic delegable data/finance grant for Alice;
    #    delegated worker's shared_work.check passes without persisting grants, while job-run worker is refused!
    cedar_bin = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    if not cedar_bin.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")
    access_repo = AccessRepository(st)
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
    catalog = load_catalog()
    cedar = CedarAccessClient(binary=str(cedar_bin))
    try:
        service = AccessService(
            store=access_repo,
            catalog=catalog,
            cedar=cedar,
            team_id=TEAM,
            clock=clock,
        )
        # Give Alice and TeamLead (delegation_depth=1, AUTOMATIC) WRITE access on data/finance.
        access_repo.create(
            GrantV1(
                grant_id="gr_f12_person",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/finance"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id="admin_1"),
                created_at_utc=NOW,
            )
        )
        access_repo.create(
            GrantV1(
                grant_id="gr_f12_lead",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.FOLDER, id="data/finance"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                delegation_depth=1,
                delegation_mode=DelegationMode.AUTOMATIC,
                for_person_id=ALICE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE),
                created_at_utc=NOW,
            )
        )

        task_grants_before = len(access_repo.task_grants(TEAM))
        ops_cedar = SharedWorkOperations(coord, people, custody, access_service_fn=lambda: service, clock=clock)
        _claim_custody_task(custody, task_id="task_w_f12", root_task_id="root_w_f12", holder_agent_id="worker_f12", person_ref=ALICE_REF)
        _claim_custody_task(custody, task_id="task_job_f12", root_task_id="root_job_f12", holder_agent_id="worker_job_f12", person_ref=ALICE_REF)

        delegated_ok = ops_cedar.answer(
            _make_verified(
                kind="shared_work.check",
                body={"task_id": "task_w_f12", "resources": ["file:data/finance/"]},
                agent_id="worker_f12",
                agent_type="ResearchWorker",
                root_task_id="root_w_f12",
                request_id="root_w_f12",
                person_ref=ALICE_REF,
            )
        )
        assert delegated_ok["outcome"] == "ok"
        # Read-only may_hand_on_for_task MUST NOT persist any task grant!
        assert len(access_repo.task_grants(TEAM)) == task_grants_before

        # C77: Job-run worker (schedule_id set, real CommandPerson) does NOT inherit TeamLead
        # hand-on -> refused not_allowed for data/finance, while the paired control with
        # schedule_id=None passes via read-only TeamLead hand-on.
        from dataclasses import replace as dc_replace
        from team_services.people import CommandPerson

        job_caller = RootTaskCaller(
            agent_id="worker_job_f12",
            agent_type="ResearchWorker",
            task_id="task_job_f12",
            root_task_id="root_job_f12",
            request_id="root_job_f12",
            person_id=ALICE,
            person_ref=ALICE_REF,
            schedule_id="sched_job_1",
            person=CommandPerson(person_id=ALICE, team_id=TEAM, roles=("member",)),
            decision_roles=("member",),
        )
        job_refusal = ops_cedar._check_folder_key_access(job_caller, "file:data/finance/", level=AccessLevel.READ)
        assert job_refusal is not None and job_refusal["outcome"] == "not_allowed"
        assert "data/finance" in str(job_refusal.get("message") or "")
        # Paired control: identical caller without schedule_id passes via TeamLead hand-on!
        non_job_caller = dc_replace(job_caller, schedule_id=None)
        assert ops_cedar._check_folder_key_access(non_job_caller, "file:data/finance/", level=AccessLevel.READ) is None
        assert len(access_repo.task_grants(TEAM)) == task_grants_before
    finally:
        cedar.close()




