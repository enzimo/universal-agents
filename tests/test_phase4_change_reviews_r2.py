"""Deterministic tests for Phase 4 Step 7 A3 (R2 Protocol 1 change reviews).

Covers:
- ``team_services`` ``access.request(what.type='change_review')`` working with both
  ``authorization_enabled=False`` and ``authorization_enabled=True``, brief blob storage,
  ``access.review(open)`` with strict ``decider.type='person'`` and 3 choices (no ``reason``),
  and ``not_own_case`` refusal for foreign cases.
- ``team_services`` ``access.resolved`` enforcing strict person-only authority (administrators
  refused with ``not_the_decider``), choice validation (``choice_not_offered``), single-winner
  (``request_closed``), ``keep_current``, ``use_change`` (with ``seen_version`` + ``note``),
  ``stop_request`` (triggering ``TeamTaskStopper.stop_root_tree``), and ``withdrawn_by_message``.
- C24 ``access.withdraw`` for change reviews (``not_own_request`` vs own lead withdrawal),
  expiry sweep (``change_not_decided`` + ``access.review(closed, expired)``), and terminal-task
  sweep (``access.review(closed, task_ended)``).
- Gateway Inbox, Web Chat review card, Telegram/Discord ``GatewayAccessReviewControls`` buttons
  (``k``/``u``/``s``) with ``authorization_enabled=False``, strict person-only visibility,
  atomic C08 announcement deduplication across wire ``access.review(open)`` + ``run_once()``,
  and C06 thread-guidance withdrawal-before-steer ordering + single-resolution race guard.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from access_control.decisions import HandDownRefused
from assistant_gateway.access_inbox import GatewayAccessInbox, GatewayAccessInboxSettings
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.application.access_review_service import GatewayAccessReviewControls
from assistant_gateway.application.access_reviews import (
    CHANGE_REVIEW_CHOICES,
    AccessReviewDecisionRequestV1,
    AccessReviewOutcome,
    decode_review_control,
    encode_review_control,
)
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestContextSettings,
)
from assistant_gateway.application.thread_guidance import (
    GatewayThreadGuidance,
    GatewayThreadGuidanceSettings,
)
from assistant_gateway.domain.message_types import ACCESS_REVIEW_MESSAGE_TYPE
from assistant_gateway.domain.protocol1_ports import GatewayAccessResolvedDispatch
from assistant_gateway.domain.request_state import RUN_STATE_RUNNING
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import ChangeRecordKind, TaskSteeringType
from custom_messages.wire.encoding import format_timestamp
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.durable_receiver import DurableDelivery
from storage.access_repository import AccessRepository
from storage.change_cases import ChangeCaseRecord, ChangeCaseStore
from storage.change_ledger import (
    CaseState,
    ChangeRefused,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    check_change,
    ensure_ledger_tables,
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.config import resolve_storage_settings
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.access_requests import TeamAccessRequestService
from team_services.change_reviews import TeamChangeReviewService
from tests.test_protocol1_trust_kernel import example_identity

TEAM = "team_example"
INSTALLATION = "install_example"
DELIVERY_REF = "dr_0123456789abcdef"


def _uuid7_like() -> str:
    return str(uuid.uuid7())


class _StubPeopleDirectory:
    def __init__(self, people: dict[str, Any]) -> None:
        self._by_ref = people

    def person_by_ref(self, ref: str) -> Any | None:
        return self._by_ref.get(ref)


class _StubJetStream:
    def __init__(self) -> None:
        self.published: list[tuple[str, bytes]] = []

    async def publish(self, subject: str, payload: bytes, **_kwargs: object) -> SimpleNamespace:
        self.published.append((subject, payload))
        return SimpleNamespace(stream="TEST", seq=len(self.published))

    def decoded_frames(self) -> list[dict[str, Any]]:
        return [json.loads(raw.decode("utf-8")) for _subj, raw in self.published]


class _StubBlobService:
    def __init__(self) -> None:
        self.stored: list[tuple[bytes, Any, str, str]] = []

    async def put_and_register(
        self,
        data: bytes,
        owner: Any,
        *,
        media_type: str = "application/octet-stream",
        name: str = "",
    ) -> dict[str, Any]:
        from custom_transport.protocol1.blobs import sha256_unpadded

        self.stored.append((data, owner, media_type, name))
        return {
            "sha256": sha256_unpadded(data),
            "size": len(data),
            "media_type": media_type,
            "name": name or "blob.json",
        }


class _StubStopper:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def stop_root_tree(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


def _make_delivery(
    *,
    kind: str,
    body: dict[str, Any],
    now: datetime,
    issuer_runtime: str,
    issuer_agent: str | None = None,
    cert_roles: tuple[str, ...] = ("worker_host",),
    session: Any = None,
    authority: Any = None,
    receiver_scope: str = "team_services:work.team",
) -> DurableDelivery:
    msg_id = _uuid7_like()
    frame = SimpleNamespace(
        message_id=msg_id,
        kind=kind,
        issuer=SimpleNamespace(
            installation=INSTALLATION,
            team=TEAM,
            runtime=issuer_runtime,
            agent=issuer_agent,
            session="sess_1" if issuer_agent else None,
        ),
        audience=SimpleNamespace(installation=INSTALLATION, team=TEAM, target="team", id=TEAM),
        causation_id=None,
        idempotency_key=f"{kind}:{msg_id}",
        issued_at=format_timestamp(now),
        expires_at=format_timestamp(now + timedelta(hours=1)),
    )
    verified = SimpleNamespace(
        frame=frame,
        raw={"body": body, "kind": kind, "message_id": msg_id},
        certificate=SimpleNamespace(installation=INSTALLATION, runtime=issuer_runtime, roles=cert_roles),
        session=session,
        authority=authority,
    )
    admission = ReplayAdmission(
        receiver_scope=receiver_scope,
        installation=INSTALLATION,
        runtime=issuer_runtime,
        membership_epoch=1,
        message_id=msg_id,
        kind=kind,
        frame_digest="0" * 64,
        idempotency_key=f"{kind}:{msg_id}",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(hours=1),
    )
    return DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=None,
        stored_at=now,
        arrived_on=f"work.team.{TEAM}",
    )


def _make_agent_authority(*, root_task_id: str, person_ref: str) -> Any:
    return SimpleNamespace(
        token=SimpleNamespace(
            purpose="task_run",
            bound_to=SimpleNamespace(type="root_task", id=root_task_id),
            person=person_ref,
        )
    )


def _make_gateway_authority(*, request_id: str, person_ref: str, runtime: str = "edge_main") -> Any:
    return SimpleNamespace(
        certificate=SimpleNamespace(installation=INSTALLATION, runtime=runtime, roles=("gateway",)),
        token=SimpleNamespace(
            purpose="access_request",
            bound_to=SimpleNamespace(type="access_request", id=request_id),
            person=person_ref,
            schedule_id=None,
        ),
    )


def _seed_conflict_case(
    storage: Any,
    *,
    request_id: str,
    root_task_id: str,
    person_id: str,
    record_key: str = "users/alice/report.md",
    record_label: str = "report.md",
    now: datetime,
) -> ChangeCaseRecord:
    ref = RecordRef(kind=ChangeRecordKind.FILE, key=record_key)
    with connect_sqlite(storage.sqlite_path) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(
            conn,
            SQLITE,
            team_id=TEAM,
            request_id=request_id,
            person_id=person_id,
            root_task_id=root_task_id,
            now=now,
        )
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(kind=ChangeWriterKind.PERSON, person_id=person_id),
            change=PlannedChange(
                record=ref,
                change_type=ChangeType.CHANGE,
                label=record_label,
                fields=frozenset({"content"}),
                current={"content": "old Q4 total"},
                planned={"content": "new Q4 total"},
                current_version="v1",
            ),
            version="v2",
            now=now + timedelta(seconds=5),
        )
        review = None
        try:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=work_writer(person_id=person_id, request_id=request_id, checked=True),
                change=PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label=record_label,
                    fields=frozenset({"content"}),
                    current={"content": "new Q4 total"},
                    planned={"content": "agent Q4 total"},
                    current_version="v2",
                ),
                now=now + timedelta(seconds=10),
            )
        except ChangeRefused as exc:
            review = exc.review
        assert review is not None
        save_review(conn, SQLITE, review)
        conn.commit()
    case = ChangeCaseStore(storage).get_case(TEAM, review.case_id)
    assert case is not None
    return case


def _build_team_services_stack(
    tmp_path: Path,
    *,
    authorization_enabled: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    moment = now or datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    clock_box = [moment]
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "team.db")}})
    access_repo = AccessRepository(storage)
    custody_repo = TeamCustodyRepository(storage)
    case_store = ChangeCaseStore(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope="team_services:work.team")
    js = _StubJetStream()
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_identity,
        clock=lambda: clock_box[0],
    )
    alice = SimpleNamespace(
        person_id="user-alice",
        person_ref="pref_alice",
        roles=("member",),
        active=True,
    )
    admin = SimpleNamespace(
        person_id="user-admin",
        person_ref="pref_admin",
        roles=("owner", "admin"),
        active=True,
    )
    people = _StubPeopleDirectory({"pref_alice": alice, "pref_admin": admin})
    blobs = _StubBlobService()
    stopper = _StubStopper()

    # Seed root task (lead-1) and delegated subtask (worker-1) for Alice
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="root-1",
            root_task_id="root-1",
            parent_task_id=None,
            request_id="work-req-1",
            task_number=1,
            origin="person_request",
            requester_id="edge_main",
            requester_target="edge",
            target_kind="agent",
            target_id="lead-1",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id=None,
            objective_id=None,
            delivery_ref=DELIVERY_REF,
            conversation_id="conv-alice-1",
            copy_expires_at=moment + timedelta(days=7),
            now=moment,
        )
    )
    custody_repo.process_claim(
        team_id=TEAM,
        task_id="root-1",
        claimant_agent_id="lead-1",
        claimant_runtime_id="rt_lead",
        claimant_agent_type="TeamLead",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamLead"}),
        claimant_session_role="lead",
        claimant_session_id="sess_lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=moment,
    )

    change_reviews = TeamChangeReviewService(
        team_id=TEAM,
        cases=case_store,
        people=people,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        replay_ledger=replay_ledger,
        blobs=blobs,  # type: ignore[arg-type]
        stopper=stopper,
        edges_fn=lambda: ("edge_main",),
        clock=lambda: clock_box[0],
    )
    access_requests = TeamAccessRequestService(
        team_id=TEAM,
        requests_fn=lambda: (_ for _ in ()).throw(AssertionError("Cedar must not be touched for change_review")),
        people=people,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        replay_ledger=replay_ledger,
        authorization_enabled_fn=lambda: authorization_enabled,
        change_reviews=change_reviews,
        clock=lambda: clock_box[0],
    )
    access_decisions = TeamAccessDecisionService(
        team_id=TEAM,
        access_repository=access_repo,
        people=people,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        replay_ledger=replay_ledger,
        change_reviews=change_reviews,
        clock=lambda: clock_box[0],
    )
    return {
        "storage": storage,
        "clock_box": clock_box,
        "case_store": case_store,
        "custody_repo": custody_repo,
        "js": js,
        "blobs": blobs,
        "stopper": stopper,
        "alice": alice,
        "admin": admin,
        "change_reviews": change_reviews,
        "access_requests": access_requests,
        "access_decisions": access_decisions,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization_enabled", [False, True])
async def test_r2_team_services_change_review_open_works_in_both_auth_modes_and_refuses_foreign_case(
    tmp_path: Path,
    authorization_enabled: bool,
) -> None:
    env = _build_team_services_stack(tmp_path, authorization_enabled=authorization_enabled)
    now = env["clock_box"][0]
    own_case = _seed_conflict_case(
        env["storage"],
        request_id="work-req-1",
        root_task_id="root-1",
        person_id="user-alice",
        now=now,
    )
    foreign_case = _seed_conflict_case(
        env["storage"],
        request_id="work-req-foreign",
        root_task_id="root-foreign",
        person_id="user-admin",
        record_key="users/admin/secret.md",
        record_label="secret.md",
        now=now,
    )

    lead_session = SimpleNamespace(role="lead", agent_type="TeamLead")
    lead_auth = _make_agent_authority(root_task_id="root-1", person_ref="pref_alice")

    # 1. Own case opens cleanly even with authorization_enabled=False (and without calling Cedar)
    open_delivery = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_open_1",
            "task_id": "root-1",
            "what": {
                "type": "change_review",
                "case_id": own_case.case_id,
                "question": "report.md changed outside this request. Keep earlier content or use the new content?",
            },
        },
        now=now,
        issuer_runtime="rt_lead",
        issuer_agent="lead-1",
        cert_roles=("lead_host",),
        session=lead_session,
        authority=lead_auth,
    )
    status = await env["access_requests"].handle_access_request(open_delivery)
    assert status is ReplayStatus.NEW

    # Brief blob stored with BlobOwner(request_id, person_ref)
    assert len(env["blobs"].stored) == 1
    brief_bytes, owner, media_type, name = env["blobs"].stored[0]
    assert media_type == "application/json"
    assert owner.request_id == "work-req-1"
    assert owner.person_ref == "pref_alice"
    brief_doc = json.loads(brief_bytes.decode("utf-8"))
    assert brief_doc["case_id"] == own_case.case_id

    # Case transitioned to ASKED with 2-day expiry
    stored = env["case_store"].get_case(TEAM, own_case.case_id)
    assert stored is not None
    assert stored.state is CaseState.ASKED
    assert stored.review_request_id == "cr_open_1"
    assert stored.conversation_id == "conv-alice-1"
    assert stored.delivery_ref == DELIVERY_REF
    assert datetime.fromisoformat(stored.expires_at_utc) == now + timedelta(days=2)

    # Wire frames: access.decision(waiting, decider=person) + access.review(open, decider=person, no reason)
    frames = env["js"].decoded_frames()
    by_kind = {f["kind"]: f for f in frames}
    assert set(by_kind) == {"access.decision", "access.review"}
    assert by_kind["access.decision"]["body"] == {
        "request_id": "cr_open_1",
        "task_id": "root-1",
        "status": {"state": "waiting", "decider": "person"},
    }
    rev_state = by_kind["access.review"]["body"]["state"]
    assert rev_state["type"] == "open"
    assert rev_state["decider"] == {"type": "person", "delivery_ref": DELIVERY_REF}
    assert rev_state["what"]["type"] == "change_review"
    assert rev_state["what"]["case_id"] == own_case.case_id
    assert rev_state["choices"] == list(CHANGE_REVIEW_CHOICES)
    assert "reason" not in rev_state
    assert "brief" in rev_state

    # 2. Foreign case refused with not_own_case, leaving foreign case untouched
    env["js"].published.clear()
    foreign_delivery = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_foreign_1",
            "task_id": "root-1",
            "what": {
                "type": "change_review",
                "case_id": foreign_case.case_id,
                "question": "Attempt foreign case access",
            },
        },
        now=now,
        issuer_runtime="rt_lead",
        issuer_agent="lead-1",
        cert_roles=("lead_host",),
        session=lead_session,
        authority=lead_auth,
    )
    f_status = await env["access_requests"].handle_access_request(foreign_delivery)
    assert f_status is ReplayStatus.NEW
    f_frames = env["js"].decoded_frames()
    assert len(f_frames) == 1
    assert f_frames[0]["kind"] == "access.decision"
    assert f_frames[0]["body"]["status"]["state"] == "refused"
    assert f_frames[0]["body"]["status"]["code"] == "not_own_case"
    still_open = env["case_store"].get_case(TEAM, foreign_case.case_id)
    assert still_open is not None and still_open.state is CaseState.OPEN


@pytest.mark.asyncio
async def test_r2_team_services_access_resolved_strict_person_decider_and_choices(tmp_path: Path) -> None:
    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now
    )

    # Open the review first
    open_delivery = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_decide_1",
            "task_id": "root-1",
            "what": {"type": "change_review", "case_id": case.case_id, "question": "Use the updated report?"},
        },
        now=now,
        issuer_runtime="rt_lead",
        issuer_agent="lead-1",
        cert_roles=("lead_host",),
        session=SimpleNamespace(role="lead", agent_type="TeamLead"),
        authority=_make_agent_authority(root_task_id="root-1", person_ref="pref_alice"),
    )
    await env["access_requests"].handle_access_request(open_delivery)
    env["js"].published.clear()

    # 1. Administrator (NOT case.person_id!) tries to decide -> refused with not_the_decider
    admin_delivery = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_decide_1", "decision_id": "dec_admin_1", "choice": "use_change"},
        now=now + timedelta(seconds=20),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_decide_1", person_ref="pref_admin"),
    )
    await env["access_decisions"].handle_access_resolved(admin_delivery)
    admin_frames = env["js"].decoded_frames()
    assert len(admin_frames) == 1
    assert admin_frames[0]["kind"] == "access.review"
    assert admin_frames[0]["body"]["state"]["type"] == "refused"
    assert admin_frames[0]["body"]["state"]["code"] == "not_the_decider"
    assert env["case_store"].get_case(TEAM, case.case_id).state is CaseState.ASKED

    # 2. Alice sends an access choice ('approve') -> refused with choice_not_offered
    env["js"].published.clear()
    bad_choice_delivery = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_decide_1", "decision_id": "dec_bad_1", "choice": "approve"},
        now=now + timedelta(seconds=25),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_decide_1", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(bad_choice_delivery)
    bad_frames = env["js"].decoded_frames()
    assert len(bad_frames) == 1
    assert bad_frames[0]["body"]["state"]["type"] == "refused"
    assert bad_frames[0]["body"]["state"]["code"] == "choice_not_offered"
    assert env["case_store"].get_case(TEAM, case.case_id).state is CaseState.ASKED

    # 3. Alice chooses use_change with note -> transitions to USED, emits seen_version + note + review(decided)
    env["js"].published.clear()
    use_delivery = _make_delivery(
        kind="access.resolved",
        body={
            "request_id": "cr_decide_1",
            "decision_id": "dec_alice_1",
            "choice": "use_change",
            "note": "Keep the new Q4 total",
        },
        now=now + timedelta(seconds=30),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_decide_1", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(use_delivery)
    decided_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert set(decided_frames) == {"access.decision", "access.review"}
    assert case.version_shown
    assert decided_frames["access.decision"]["body"]["status"] == {
        "state": "change_decided",
        "choice": "use_change",
        "seen_version": case.version_shown,
        "note": "Keep the new Q4 total",
    }
    assert decided_frames["access.review"]["body"] == {
        "request_id": "cr_decide_1",
        "state": {"type": "decided", "choice": "use_change"},
    }
    used_case = env["case_store"].get_case(TEAM, case.case_id)
    assert used_case is not None and used_case.state is CaseState.USED and used_case.decided_by == "user-alice"

    # 4. Single-winner: second decision gets request_closed
    env["js"].published.clear()
    late_delivery = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_decide_1", "decision_id": "dec_alice_2", "choice": "keep_current"},
        now=now + timedelta(seconds=35),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_decide_1", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(late_delivery)
    late_frames = env["js"].decoded_frames()
    assert len(late_frames) == 1
    assert late_frames[0]["body"]["state"]["type"] == "refused"
    assert late_frames[0]["body"]["state"]["code"] == "request_closed"


@pytest.mark.asyncio
async def test_r2_team_services_keep_current_stop_request_and_withdrawn_by_message(tmp_path: Path) -> None:
    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    lead_session = SimpleNamespace(role="lead", agent_type="TeamLead")
    lead_auth = _make_agent_authority(root_task_id="root-1", person_ref="pref_alice")

    async def _open_case(req_id: str, key: str) -> ChangeCaseRecord:
        c = _seed_conflict_case(
            env["storage"],
            request_id="work-req-1",
            root_task_id="root-1",
            person_id="user-alice",
            record_key=key,
            record_label=key.rsplit("/", 1)[-1],
            now=now,
        )
        d = _make_delivery(
            kind="access.request",
            body={
                "request_id": req_id,
                "task_id": "root-1",
                "what": {"type": "change_review", "case_id": c.case_id, "question": f"Handle {key}?"},
            },
            now=now,
            issuer_runtime="rt_lead",
            issuer_agent="lead-1",
            cert_roles=("lead_host",),
            session=lead_session,
            authority=lead_auth,
        )
        await env["access_requests"].handle_access_request(d)
        env["js"].published.clear()
        return c

    # 1. keep_current
    c_keep = await _open_case("cr_keep", "users/alice/a.md")
    await env["access_decisions"].handle_access_resolved(
        _make_delivery(
            kind="access.resolved",
            body={"request_id": "cr_keep", "decision_id": "dec_keep", "choice": "keep_current"},
            now=now + timedelta(seconds=40),
            issuer_runtime="edge_main",
            cert_roles=("gateway",),
            authority=_make_gateway_authority(request_id="cr_keep", person_ref="pref_alice"),
        )
    )
    keep_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert keep_frames["access.decision"]["body"]["status"] == {"state": "change_decided", "choice": "keep_current"}
    assert "seen_version" not in keep_frames["access.decision"]["body"]["status"]
    assert env["case_store"].get_case(TEAM, c_keep.case_id).state is CaseState.KEPT

    # 2. withdrawn_by_message
    c_msg = await _open_case("cr_msg", "users/alice/b.md")
    await env["access_decisions"].handle_access_resolved(
        _make_delivery(
            kind="access.resolved",
            body={"request_id": "cr_msg", "decision_id": "dec_msg", "choice": "withdrawn_by_message"},
            now=now + timedelta(seconds=45),
            issuer_runtime="edge_main",
            cert_roles=("gateway",),
            authority=_make_gateway_authority(request_id="cr_msg", person_ref="pref_alice"),
        )
    )
    msg_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert msg_frames["access.decision"]["body"]["status"] == {"state": "withdrawn", "by": "person_message"}
    assert msg_frames["access.review"]["body"] == {
        "request_id": "cr_msg",
        "state": {"type": "closed", "reason": "withdrawn"},
    }
    stored_msg = env["case_store"].get_case(TEAM, c_msg.case_id)
    assert stored_msg.state is CaseState.WITHDRAWN and stored_msg.decided_by == "person_message"

    # 3. stop_request -> triggers TeamTaskStopper.stop_root_tree!
    c_stop = await _open_case("cr_stop", "users/alice/c.md")
    await env["access_decisions"].handle_access_resolved(
        _make_delivery(
            kind="access.resolved",
            body={
                "request_id": "cr_stop",
                "decision_id": "dec_stop",
                "choice": "stop_request",
                "note": "Abort this run",
            },
            now=now + timedelta(seconds=50),
            issuer_runtime="edge_main",
            cert_roles=("gateway",),
            authority=_make_gateway_authority(request_id="cr_stop", person_ref="pref_alice"),
        )
    )
    stop_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert stop_frames["access.decision"]["body"]["status"] == {
        "state": "change_decided",
        "choice": "stop_request",
        "note": "Abort this run",
    }
    assert stop_frames["access.review"]["body"] == {
        "request_id": "cr_stop",
        "state": {"type": "decided", "choice": "stop_request"},
    }
    assert env["case_store"].get_case(TEAM, c_stop.case_id).state is CaseState.STOPPED
    assert len(env["stopper"].calls) == 1
    assert env["stopper"].calls[0]["root_task_id"] == "root-1"
    assert env["stopper"].calls[0]["canonical_user_id"] == "user-alice"


@pytest.mark.asyncio
async def test_r2_c24_withdraw_expiry_and_terminal_task_sweeps(tmp_path: Path) -> None:
    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    lead_session = SimpleNamespace(role="lead", agent_type="TeamLead")
    lead_auth = _make_agent_authority(root_task_id="root-1", person_ref="pref_alice")

    async def _open_case(req_id: str, key: str) -> ChangeCaseRecord:
        c = _seed_conflict_case(
            env["storage"],
            request_id="work-req-1",
            root_task_id="root-1",
            person_id="user-alice",
            record_key=key,
            record_label=key.rsplit("/", 1)[-1],
            now=now,
        )
        await env["access_requests"].handle_access_request(
            _make_delivery(
                kind="access.request",
                body={
                    "request_id": req_id,
                    "task_id": "root-1",
                    "what": {"type": "change_review", "case_id": c.case_id, "question": f"Handle {key}?"},
                },
                now=now,
                issuer_runtime="rt_lead",
                issuer_agent="lead-1",
                cert_roles=("lead_host",),
                session=lead_session,
                authority=lead_auth,
            )
        )
        env["js"].published.clear()
        return c

    # 1. C24 access.withdraw: foreign lead refused, own lead succeeds + emits closed & decision(withdrawn)
    c_w = await _open_case("cr_withdraw_1", "users/alice/w.md")
    foreign_reply = await env["change_reviews"].handle_change_review_withdraw(
        review_request_id="cr_withdraw_1", token_root_id="root-other", by="lead"
    )
    assert foreign_reply["outcome"] == "not_own_request"
    assert env["case_store"].get_case(TEAM, c_w.case_id).state is CaseState.ASKED

    own_reply = await env["change_reviews"].handle_change_review_withdraw(
        review_request_id="cr_withdraw_1", token_root_id="root-1", by="lead"
    )
    assert own_reply == {"outcome": "ok", "state": "withdrawn"}
    w_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert w_frames["access.review"]["body"] == {
        "request_id": "cr_withdraw_1",
        "state": {"type": "closed", "reason": "withdrawn"},
    }
    assert w_frames["access.decision"]["body"]["status"] == {"state": "withdrawn", "by": "lead"}

    # 2. Expiry sweep: advance clock past 2 days -> change_not_decided + access.review(closed, expired)
    c_exp = await _open_case("cr_expire_1", "users/alice/exp.md")
    env["clock_box"][0] = now + timedelta(days=2, minutes=1)
    expired_count = await env["change_reviews"].sweep_expired_reviews()
    assert expired_count == 1
    exp_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert exp_frames["access.decision"]["body"]["status"] == {"state": "change_not_decided"}
    assert exp_frames["access.review"]["body"] == {
        "request_id": "cr_expire_1",
        "state": {"type": "closed", "reason": "expired"},
    }
    assert env["case_store"].get_case(TEAM, c_exp.case_id).state is CaseState.EXPIRED

    # 3. Terminal task sweep: end root-1 in custody -> access.review(closed, task_ended)
    env["clock_box"][0] = now
    c_end = await _open_case("cr_ended_1", "users/alice/end.md")
    env["custody_repo"].record_task_result_copy(
        team_id=TEAM,
        task_id="root-1",
        sender_agent_id="lead-1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=1,
        now=now + timedelta(minutes=5),
    )
    ended_count = await env["change_reviews"].sweep_terminal_task_reviews()
    assert ended_count == 1
    end_frames = env["js"].decoded_frames()
    assert len(end_frames) == 1
    assert end_frames[0]["kind"] == "access.review"
    assert end_frames[0]["body"] == {
        "request_id": "cr_ended_1",
        "state": {"type": "closed", "reason": "task_ended"},
    }
    ended_case = env["case_store"].get_case(TEAM, c_end.case_id)
    assert ended_case.state is CaseState.WITHDRAWN and ended_case.decided_by == "task_ended"


# -- Gateway Inbox, Web Chat, Telegram/Discord Buttons, Dedup & Thread Guidance ---


class _StubIdentity:
    roles = {"user-alice": "member", "user-admin": "owner", "user-bob": "member"}

    def get_gateway_user(self, person_id: str) -> Any:
        return SimpleNamespace(status="active", display_name=person_id) if person_id in self.roles else None

    def list_team_memberships(self, person_id: str, status: str = "active") -> list[Any]:
        role = self.roles.get(person_id)
        return [SimpleNamespace(team_id=TEAM, role=role)] if role else []


class _StubLinkedAccounts:
    mapping = {
        ("telegram", "111"): ("user-alice", "Alice"),
        ("telegram", "999"): ("user-admin", "Admin"),
        ("discord", "222"): ("user-alice", "Alice"),
    }

    def resolve_canonical_user(self, *, channel_name: str, external_user_id: str, **_kwargs: Any) -> Any:
        hit = self.mapping.get((channel_name, external_user_id))
        if hit is None:
            return None
        pid, name = hit
        return SimpleNamespace(user=SimpleNamespace(canonical_user_id=pid, display_name=name))


@dataclass
class _StubProtocol1Work:
    dispatches: list[GatewayAccessResolvedDispatch] = field(default_factory=list)
    events_log: list[str] = field(default_factory=list)
    publish_ok: bool = True

    async def send_access_resolved(self, dispatch: GatewayAccessResolvedDispatch) -> Any:
        self.dispatches.append(dispatch)
        self.events_log.append(f"access.resolved:{dispatch.choice}:{dispatch.request_id}")
        return SimpleNamespace(published=self.publish_ok, status="published" if self.publish_ok else "queued")


@pytest.mark.asyncio
async def test_r2_gateway_inbox_strict_visibility_buttons_and_c08_dedup_with_auth_off(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "gw.db")}})
    AccessRepository(storage)  # ensure access tables exist for notice_page
    case = _seed_conflict_case(
        storage, request_id="work-req-gw", root_task_id="root-gw", person_id="user-alice", now=now
    )
    case_store = ChangeCaseStore(storage)
    opened, ok = case_store.open_review(
        team_id=TEAM,
        case_id=case.case_id,
        review_request_id="cr_gw_1",
        question="report.md changed outside this request. How should we proceed?",
        expires_at=now + timedelta(days=2),
        task_id="root-gw",
        requester_agent_id="lead-1",
        requester_agent_type="TeamLead",
        schedule_id="",
        conversation_id="conv-alice-gw",
        delivery_ref=DELIVERY_REF,
        now=now,
    )
    assert ok and opened is not None

    alice_session = SimpleNamespace(
        session_key="web:alice:1",
        channel_name="web",
        user_id="alice-web",
        chat_id="chat-alice",
        thread_id=None,
        conversation_id="conv-alice-gw",
        owner_canonical_user_id="user-alice",
        status="active",
    )
    sessions = SimpleNamespace(
        get_session_by_conversation_id=lambda cid: alice_session if cid == "conv-alice-gw" else None
    )
    emitted: list[GatewayDeliveryEvent] = []

    async def _emit(ev: GatewayDeliveryEvent) -> None:
        emitted.append(ev)

    p1_work = _StubProtocol1Work()
    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="inst-r2",
            lead_agent_type="TeamLead",
            inbox_url="http://localhost:8080/webchat",
            instance_root=tmp_path,
            storage_settings=storage,
            cedar_binary=None,
            authorization_enabled=False,
        ),
        memberships=MembershipRoles(_StubIdentity()),
        session_repository=sessions,
        proactive_session=lambda: None,
        emit_delivery_event=_emit,
        protocol1_work=p1_work,  # type: ignore[arg-type]
        person_ref_resolver=lambda pid: f"pref_{pid}",
    )

    # 1. Strict person-only visibility: Alice sees it; admin/owner & Bob see NOTHING!
    alice_inbox = await inbox.inbox("user-alice")
    assert len(alice_inbox["reviews"]) == 1
    assert alice_inbox["reviews"][0]["kind"] == "change_review"
    assert alice_inbox["reviews"][0]["can_decide"] is True
    assert [c["choice"] for c in alice_inbox["reviews"][0]["choices"]] == list(CHANGE_REVIEW_CHOICES)
    assert (await inbox.counts("user-alice"))["decidable_requests"] == 1
    assert (await inbox.review("user-alice", "cr_gw_1")) is not None

    assert (await inbox.inbox("user-admin"))["reviews"] == []
    assert (await inbox.counts("user-admin"))["decidable_requests"] == 0
    assert (await inbox.review("user-admin", "cr_gw_1")) is None
    assert (await inbox.inbox("user-bob"))["reviews"] == []

    # 2. C08 atomic announcement dedup: wire access.review(open) + run_once() -> EXACTLY ONE delivery event
    wire_open = {
        "request_id": "cr_gw_1",
        "state": {
            "type": "open",
            "what": {"type": "change_review", "case_id": case.case_id, "question": "Q?"},
        },
    }
    assert await inbox.handle_wire_access_review(wire_open) is True
    assert await inbox.handle_wire_access_review(wire_open) is False
    await inbox.run_once()
    assert len(emitted) == 1
    assert emitted[0].message_type == ACCESS_REVIEW_MESSAGE_TYPE
    assert emitted[0].access_request_id == "cr_gw_1"
    assert emitted[0].review_choices == CHANGE_REVIEW_CHOICES

    # 3. Chat control token round-trip for k/u/s
    for choice, code in (("keep_current", "k"), ("use_change", "u"), ("stop_request", "s")):
        token = encode_review_control("cr_gw_1", choice)
        assert token == f"uaar:{code}:cr_gw_1"
        assert decode_review_control(token) == ("cr_gw_1", choice)

    # 4. Telegram/Discord button press via GatewayAccessReviewControls
    req_ctx = GatewayRequestContextService(
        settings=GatewayRequestContextSettings(
            instance_name="inst-r2",
            team_id=TEAM,
            default_canonical_user_id="user-admin",
            default_display_name="Admin",
            default_timezone="UTC",
            heartbeat_source_id=None,
            users_enabled=True,
        ),
        identity=_StubLinkedAccounts(),  # type: ignore[arg-type]
    )
    controls = GatewayAccessReviewControls(request_context=req_ctx, decider=inbox)

    # Admin presses button -> REFUSED, zero wire messages
    admin_press = await controls.decide(
        AccessReviewDecisionRequestV1(
            channel_name="telegram",
            user_id="999",
            chat_id="chat-1",
            request_id="cr_gw_1",
            choice="use_change",
        )
    )
    assert admin_press.outcome is AccessReviewOutcome.REFUSED
    assert p1_work.dispatches == []

    # Alice presses use_change on Discord -> DECIDED, ONE wire dispatch with NO access-only fields
    alice_press = await controls.decide(
        AccessReviewDecisionRequestV1(
            channel_name="discord",
            user_id="222",
            chat_id="chat-2",
            request_id="cr_gw_1",
            choice="use_change",
        )
    )
    assert alice_press.outcome is AccessReviewOutcome.DECIDED
    assert "Alice" in alice_press.text
    assert len(p1_work.dispatches) == 1
    d = p1_work.dispatches[0]
    assert d.request_id == "cr_gw_1"
    assert d.choice == "use_change"
    assert d.keep is None and d.kept_item_ids == () and d.keep_hours is None and d.hand_on is None

    # Second press while claim is active -> CLOSED, zero duplicate wire sends
    second_press = await controls.decide(
        AccessReviewDecisionRequestV1(
            channel_name="telegram",
            user_id="111",
            chat_id="chat-1",
            request_id="cr_gw_1",
            choice="keep_current",
        )
    )
    assert second_press.outcome is AccessReviewOutcome.CLOSED
    assert len(p1_work.dispatches) == 1

    # Wire access.review(refused) clears claim so person can retry
    await inbox.handle_wire_access_review(
        {"request_id": "cr_gw_1", "state": {"type": "refused", "code": "request_closed", "message": "retry"}}
    )
    retry_view = await inbox.decide("user-alice", "cr_gw_1", "keep_current", "Actually keep old")
    assert retry_view["status"] == "kept"
    assert len(p1_work.dispatches) == 2
    assert p1_work.dispatches[1].choice == "keep_current"
    assert p1_work.dispatches[1].note == "Actually keep old"


@pytest.mark.asyncio
async def test_r2_gateway_thread_guidance_withdraw_before_steer_and_race_guard(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "steer.db")}})
    AccessRepository(storage)
    case_store = ChangeCaseStore(storage)

    def _open_for_conv(req_id: str, conv_id: str, key: str) -> ChangeCaseRecord:
        c = _seed_conflict_case(
            storage,
            request_id=f"work-{req_id}",
            root_task_id=f"root-{req_id}",
            person_id="user-alice",
            record_key=key,
            now=now,
        )
        opened, ok = case_store.open_review(
            team_id=TEAM,
            case_id=c.case_id,
            review_request_id=req_id,
            question="Changed!",
            expires_at=now + timedelta(days=2),
            task_id=f"root-{req_id}",
            requester_agent_id="lead-1",
            requester_agent_type="TeamLead",
            schedule_id="",
            conversation_id=conv_id,
            delivery_ref=DELIVERY_REF,
            now=now,
        )
        assert ok and opened is not None
        return opened

    _open_for_conv("cr_steer_1", "conv-1", "users/alice/s1.md")
    _open_for_conv("cr_steer_2", "conv-2", "users/alice/s2.md")

    p1_work = _StubProtocol1Work()
    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="inst-r2",
            lead_agent_type="TeamLead",
            inbox_url="http://localhost:8080/webchat",
            instance_root=tmp_path,
            storage_settings=storage,
            cedar_binary=None,
            authorization_enabled=False,
        ),
        memberships=MembershipRoles(_StubIdentity()),
        session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _c: None),
        proactive_session=lambda: None,
        emit_delivery_event=AsyncMock(),
        protocol1_work=p1_work,  # type: ignore[arg-type]
        person_ref_resolver=lambda pid: f"pref_{pid}",
    )

    async def _fake_resolve_person_ref(person_id: str, **_kwargs: Any) -> str:
        return f"pref_{person_id}"

    async def _fake_team_request(
        operation: str,
        body: dict[str, Any],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        p1_work.events_log.append(f"team_command:{operation}:{body.get('task_id')}")
        return {"outcome": "accepted", "guidance_id": "g-1"}

    def _make_held(conv_id: str, task_id: str) -> SimpleNamespace:
        steering = TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=task_id,
            conversation_id=conv_id,
            guidance_text="Actually, please use the Q4 revision.",
        )
        return SimpleNamespace(
            correlation_id=f"corr-{conv_id}",
            target_correlation_id=f"req-{conv_id}",
            conversation_id=conv_id,
            session_key=f"sess-{conv_id}",
            steering_json=steering.model_dump_json(),
        )

    targets_by_req = {
        "req-conv-1": SimpleNamespace(
            correlation_id="req-conv-1",
            active_task_id="root-cr_steer_1",
            run_state=RUN_STATE_RUNNING,
        ),
        "req-conv-2": SimpleNamespace(
            correlation_id="req-conv-2",
            active_task_id="root-cr_steer_2",
            run_state=RUN_STATE_RUNNING,
        ),
    }

    guidance = GatewayThreadGuidance(
        settings=GatewayThreadGuidanceSettings(),
        requests=SimpleNamespace(
            get=lambda cid: targets_by_req.get(cid),
            held_guidance=lambda: [],
        ),  # type: ignore[arg-type]
        sessions=SimpleNamespace(
            get_session=lambda key: SimpleNamespace(
                session_key=key,
                channel_name="web",
                user_id="u1",
                chat_id="c1",
                thread_id=None,
                conversation_id=key.replace("sess-", ""),
                owner_canonical_user_id="user-alice",
            )
        ),  # type: ignore[arg-type]
        manager=SimpleNamespace(),  # type: ignore[arg-type]
        request_context=SimpleNamespace(),  # type: ignore[arg-type]
        local_responses=SimpleNamespace(),  # type: ignore[arg-type]
        event_output=SimpleNamespace(emit=AsyncMock()),  # type: ignore[arg-type]
        clock=SimpleNamespace(utc_now=lambda: now),  # type: ignore[arg-type]
        team_commands=SimpleNamespace(
            resolve_person_ref=_fake_resolve_person_ref,
            request=_fake_team_request,
        ),  # type: ignore[arg-type]
        protocol1_work=p1_work,  # type: ignore[arg-type]
        before_send_steer=lambda conv_id, person_id: inbox.withdraw_open_change_reviews_for_conversation(
            conv_id, person_id=person_id
        ),
    )

    # 1. Message in conv-1 -> access.resolved(withdrawn_by_message) fires STRICTLY BEFORE tasks.steer!
    held_1 = _make_held("conv-1", "root-cr_steer_1")
    await guidance._send_attempt(held_1)
    assert p1_work.events_log == [
        "access.resolved:withdrawn_by_message:cr_steer_1",
        "team_command:tasks.steer:root-cr_steer_1",
    ]
    # Subsequent button press on cr_steer_1 is refused (single-resolution guard)
    with pytest.raises(HandDownRefused):
        await inbox.decide("user-alice", "cr_steer_1", "keep_current")

    # 2. Person clicks button FIRST on conv-2 -> subsequent thread message does NOT send withdrawn_by_message!
    p1_work.events_log.clear()
    await inbox.decide("user-alice", "cr_steer_2", "keep_current")
    held_2 = _make_held("conv-2", "root-cr_steer_2")
    await guidance._send_attempt(held_2)
    assert p1_work.events_log == [
        "access.resolved:keep_current:cr_steer_2",
        "team_command:tasks.steer:root-cr_steer_2",
    ]
