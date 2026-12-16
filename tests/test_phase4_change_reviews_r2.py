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
from ua_kernel.gateway_domain.message_types import ACCESS_REVIEW_MESSAGE_TYPE
from ua_kernel.gateway_domain.protocol1_ports import GatewayAccessResolvedDispatch
from ua_kernel.gateway_domain.request_state import RUN_STATE_RUNNING
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import ChangeRecordKind, TaskSteeringType
from custom_messages.wire.encoding import format_timestamp
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from protocol1_durable.durable_receiver import DurableDelivery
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
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.change_ledger_schema import ensure_ledger_tables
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
    from tests.team_services_support import make_test_verified_frame

    verified = make_test_verified_frame(
        kind,
        body,
        frame=frame,
        raw={"body": body, "kind": kind, "message_id": msg_id},
        certificate=SimpleNamespace(installation=INSTALLATION, runtime=issuer_runtime, roles=cert_roles),
        session=session,
        authority=authority,
        strict=False,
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


@pytest.mark.asyncio
async def test_c25_crash_between_record_decision_and_outbox_commit_redelivers_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C25: Redelivering the same access.resolved after a crash commits notifications + stop_root_tree once."""

    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now
    )
    await env["access_requests"].handle_access_request(
        _make_delivery(
            kind="access.request",
            body={
                "request_id": "cr_c25_crash",
                "task_id": "root-1",
                "what": {"type": "change_review", "case_id": case.case_id, "question": "Stop or continue?"},
            },
            now=now,
            issuer_runtime="rt_lead",
            issuer_agent="lead-1",
            cert_roles=("lead_host",),
            session=SimpleNamespace(role="lead", agent_type="TeamLead"),
            authority=_make_agent_authority(root_task_id="root-1", person_ref="pref_alice"),
        )
    )
    env["js"].published.clear()

    delivery = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_c25_crash", "decision_id": "dec_stop_c25", "choice": "stop_request"},
        now=now + timedelta(seconds=40),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_c25_crash", person_ref="pref_alice"),
    )
    svc = env["change_reviews"]
    orig_commit = svc._commit_decision
    calls = {"n": 0}

    async def _fail_once(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash before outbox commit")
        return await orig_commit(*args, **kwargs)

    monkeypatch.setattr(svc, "_commit_decision", _fail_once)
    with pytest.raises(RuntimeError, match="simulated crash"):
        await env["access_decisions"].handle_access_resolved(delivery)

    stored_after_crash = env["case_store"].get_case(TEAM, case.case_id)
    assert stored_after_crash is not None
    assert stored_after_crash.state is CaseState.STOPPED
    assert stored_after_crash.decision_id == "dec_stop_c25"
    assert stored_after_crash.notified_at_utc == ""
    assert env["stopper"].calls == []

    # JetStream redelivers the SAME access.resolved frame -> idempotently commits decision + review + stops root tree!
    await env["access_decisions"].handle_access_resolved(delivery)
    frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert set(frames) == {"access.decision", "access.review"}
    assert frames["access.decision"]["body"]["status"] == {"state": "change_decided", "choice": "stop_request"}
    assert frames["access.review"]["body"] == {
        "request_id": "cr_c25_crash",
        "state": {"type": "decided", "choice": "stop_request"},
    }
    assert len(env["stopper"].calls) == 1
    assert env["stopper"].calls[0]["root_task_id"] == "root-1"
    stored_after_retry = env["case_store"].get_case(TEAM, case.case_id)
    assert stored_after_retry is not None and stored_after_retry.notified_at_utc != ""

    # A DIFFERENT second decision_id still gets refused as request_closed!
    env["js"].published.clear()
    other_delivery = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_c25_crash", "decision_id": "dec_other_c25", "choice": "keep_current"},
        now=now + timedelta(seconds=45),
        issuer_runtime="edge_main",
        cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_c25_crash", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(other_delivery)
    other_frames = env["js"].decoded_frames()
    assert len(other_frames) == 1
    assert other_frames[0]["body"]["state"]["type"] == "refused"
    assert other_frames[0]["body"]["state"]["code"] == "request_closed"


@pytest.mark.asyncio
async def test_c25_expiry_outbox_unavailable_and_agent_side_withdrawal_notified_by_upkeep(tmp_path: Path) -> None:
    """C25: Sweeps skip closing when outbox is unavailable, and upkeep notifies any unnotified closed review."""

    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    lead_session = SimpleNamespace(role="lead", agent_type="TeamLead")
    lead_auth = _make_agent_authority(root_task_id="root-1", person_ref="pref_alice")

    # 1. Expiry while outbox is unavailable: case stays ASKED until outbox is ready, then closes and notifies!
    c_exp = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice",
        record_key="users/alice/exp_c25.md", record_label="exp_c25.md", now=now,
    )
    await env["access_requests"].handle_access_request(
        _make_delivery(
            kind="access.request",
            body={
                "request_id": "cr_c25_exp",
                "task_id": "root-1",
                "what": {"type": "change_review", "case_id": c_exp.case_id, "question": "Q?"},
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
    svc = env["change_reviews"]
    real_outbox_fn = svc._outbox_fn
    svc._outbox_fn = lambda: None
    env["clock_box"][0] = now + timedelta(days=3)
    assert await svc.sweep_expired_reviews() == 0
    assert env["case_store"].get_case(TEAM, c_exp.case_id).state is CaseState.ASKED

    svc._outbox_fn = real_outbox_fn
    assert await svc.sweep_expired_reviews() == 1
    exp_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert exp_frames["access.decision"]["body"]["status"] == {"state": "change_not_decided"}
    assert exp_frames["access.review"]["body"] == {
        "request_id": "cr_c25_exp",
        "state": {"type": "closed", "reason": "expired"},
    }
    assert env["case_store"].get_case(TEAM, c_exp.case_id).notified_at_utc != ""

    # 2. Agent-side direct withdrawal (empty notified_at_utc) is detected & reported by _maintain()!
    env["clock_box"][0] = now
    c_agent_w = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice",
        record_key="users/alice/agent_w.md", record_label="agent_w.md", now=now,
    )
    await env["access_requests"].handle_access_request(
        _make_delivery(
            kind="access.request",
            body={
                "request_id": "cr_c25_agent_w",
                "task_id": "root-1",
                "what": {"type": "change_review", "case_id": c_agent_w.case_id, "question": "Q2?"},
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
    withdrawn = env["case_store"].withdraw_reviews_for_task(TEAM, "root-1", now=now + timedelta(minutes=2), by="task_ended")
    assert len(withdrawn) == 1
    assert env["case_store"].get_case(TEAM, c_agent_w.case_id).notified_at_utc == ""

    await svc._maintain()
    w_frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert w_frames["access.review"]["body"] == {
        "request_id": "cr_c25_agent_w",
        "state": {"type": "closed", "reason": "task_ended"},
    }
    assert env["case_store"].get_case(TEAM, c_agent_w.case_id).notified_at_utc != ""

    # Second _maintain() is a no-op (no duplicate frames)
    env["js"].published.clear()
    await svc._maintain()
    assert env["js"].published == []


@pytest.mark.asyncio
async def test_c26_team_services_tasks_steer_withdraws_open_change_reviews_on_root_tree(tmp_path: Path) -> None:
    """C26/C06: When gateway withdrawal did not run, team_services tasks.steer withdraws open cases before steering."""

    from team_services.tasks import TaskOperations

    env = _build_team_services_stack(tmp_path, authorization_enabled=False)
    now = env["clock_box"][0]
    # Add a delegated subtask under root-1 holding an open change review!
    env["custody_repo"].record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id="sub-c26",
            root_task_id="root-1",
            parent_task_id="root-1",
            request_id="work-req-1",
            task_number=2,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="agent",
            target_id="worker-1",
            dispatch_message_id=_uuid7_like(),
            authority_token=None,
            person_ref="pref_alice",
            schedule_id=None,
            objective_id=None,
            delivery_ref=DELIVERY_REF,
            conversation_id="conv-alice-1",
            copy_expires_at=now + timedelta(days=7),
            now=now,
        )
    )
    env["custody_repo"].process_claim(
        team_id=TEAM,
        task_id="sub-c26",
        claimant_agent_id="worker-1",
        claimant_runtime_id="rt_worker",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id="sess_worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now
    )
    await env["access_requests"].handle_access_request(
        _make_delivery(
            kind="access.request",
            body={
                "request_id": "cr_c26_sub",
                "task_id": "sub-c26",
                "what": {"type": "change_review", "case_id": case.case_id, "question": "Subtask conflict?"},
            },
            now=now,
            issuer_runtime="rt_worker",
            issuer_agent="worker-1",
            cert_roles=("worker_host",),
            session=SimpleNamespace(role="worker", agent_type="Researcher"),
            authority=_make_agent_authority(root_task_id="root-1", person_ref="pref_alice"),
        )
    )
    env["js"].published.clear()

    order_log: list[str] = []
    orig_withdraw = env["change_reviews"].withdraw_open_reviews_for_root_tree

    async def _tracked_withdraw(**kwargs: Any) -> int:
        res = await orig_withdraw(**kwargs)
        order_log.append(f"withdraw:{res}")
        return res

    env["change_reviews"].withdraw_open_reviews_for_root_tree = _tracked_withdraw  # type: ignore[method-assign]

    class _StubSteering:
        def accept_guidance(self, **_kwargs: Any) -> tuple[dict[str, Any], list[Any], str]:
            order_log.append("accept_guidance")
            return ({"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False}, ["entry"], "work-req-1")

        async def publish_all(self, _entries: list[Any]) -> None:
            order_log.append("publish_steer")

        def signal_scanner_wakeup(self) -> None:
            pass

    ops = TaskOperations(
        team_id=TEAM,
        lead_agent_type="TeamLead",
        custody_repository=env["custody_repo"],
        custody_service=SimpleNamespace(),  # type: ignore[arg-type]
        stopper=env["stopper"],
        people=SimpleNamespace(
            team_id=TEAM,
            person_by_ref=lambda ref: (
                SimpleNamespace(person_id="user-alice", team_id=TEAM, roles=("member",), active=True)
                if ref == "pref_alice"
                else None
            ),
        ),  # type: ignore[arg-type]
        schedule_store=SimpleNamespace(),  # type: ignore[arg-type]
        plan_repository=SimpleNamespace(),  # type: ignore[arg-type]
        activity=SimpleNamespace(read_root=lambda _tree: SimpleNamespace(waits_on_requester=False)),  # type: ignore[arg-type]
        steering=_StubSteering(),  # type: ignore[arg-type]
        change_reviews=env["change_reviews"],
        clock=lambda: now + timedelta(seconds=30),
    )

    from tests.team_services_support import make_test_verified_frame

    steer_idem = f"tasks.steer:{_uuid7_like()}"
    steer_body = {"steer_id": "steer-r2-1", "task_id": "root-1", "text": "Use the revised Q4 numbers instead."}
    steer_frame = make_test_verified_frame(
        "tasks.steer",
        steer_body,
        frame=SimpleNamespace(
            message_id=_uuid7_like(),
            kind="tasks.steer",
            idempotency_key=steer_idem,
            body_digest="0" * 64,
            issuer=SimpleNamespace(installation=INSTALLATION, team=TEAM, runtime="edge_main"),
        ),
        raw={
            "idempotency_key": steer_idem,
            "body_digest": "0" * 64,
            "body": steer_body,
        },
        certificate=SimpleNamespace(installation=INSTALLATION, runtime="edge_main", roles=("gateway",)),
        authority=SimpleNamespace(
            certificate=SimpleNamespace(installation=INSTALLATION, runtime="edge_main", roles=("gateway",)),
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type="command", id="cmd-steer-1"),
                person="pref_alice",
            ),
        ),
    )
    reply = await ops._handle_steer(steer_frame)  # type: ignore[arg-type]
    assert reply["outcome"] == "ok"
    assert order_log == ["withdraw:1", "accept_guidance", "publish_steer"]
    frames = {f["kind"]: f for f in env["js"].decoded_frames()}
    assert frames["access.decision"]["body"]["status"] == {"state": "withdrawn", "by": "person_message"}
    assert frames["access.review"]["body"] == {
        "request_id": "cr_c26_sub",
        "state": {"type": "closed", "reason": "withdrawn"},
    }
    closed_case = env["case_store"].get_case(TEAM, case.case_id)
    assert closed_case is not None and closed_case.state is CaseState.WITHDRAWN and closed_case.decided_by == "person_message"


@pytest.mark.asyncio
async def test_c27_gateway_queued_outbox_entry_keeps_claim_and_returns_sending(tmp_path: Path) -> None:
    """C27: When publish_or_enqueue_idempotent queues (published=False, entry present), claim stays and UI sees sending."""

    now = datetime(2026, 10, 22, 13, 0, tzinfo=timezone.utc)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c27.db")}})
    AccessRepository(storage)
    case = _seed_conflict_case(
        storage, request_id="work-c27", root_task_id="root-c27", person_id="user-alice", now=now
    )
    ChangeCaseStore(storage).open_review(
        team_id=TEAM,
        case_id=case.case_id,
        review_request_id="cr_c27_1",
        question="Changed while offline?",
        expires_at=now + timedelta(days=2),
        task_id="root-c27",
        requester_agent_id="lead-1",
        requester_agent_type="TeamLead",
        schedule_id="",
        conversation_id="conv-c27",
        delivery_ref=DELIVERY_REF,
        now=now,
    )

    class _QueuedProtocol1Work:
        def __init__(self) -> None:
            self.dispatches: list[GatewayAccessResolvedDispatch] = []

        async def send_access_resolved(self, dispatch: GatewayAccessResolvedDispatch) -> Any:
            self.dispatches.append(dispatch)
            return SimpleNamespace(
                entry=SimpleNamespace(message_id="msg-queued-1"),
                status="pending",
                published=False,
                expired=False,
                reason="disconnected_deferred",
            )

    p1 = _QueuedProtocol1Work()
    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="inst-c27",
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
        protocol1_work=p1,  # type: ignore[arg-type]
        person_ref_resolver=lambda pid: f"pref_{pid}",
    )

    # First decision queues cleanly -> returns status="sending", can_decide=False, NO exception!
    view = await inbox.decide("user-alice", "cr_c27_1", "use_change", "Queue while offline")
    assert view["status"] == "sending"
    assert view["can_decide"] is False
    assert len(p1.dispatches) == 1
    assert await inbox.request_status("cr_c27_1") == "sending"

    # Second choice MUST be refused (claim held!), zero duplicate outbox entries!
    with pytest.raises(HandDownRefused, match="already been sent"):
        await inbox.decide("user-alice", "cr_c27_1", "keep_current")
    assert len(p1.dispatches) == 1

    # Chat button press while queued returns CLOSED with the queued message!
    req_ctx = GatewayRequestContextService(
        settings=GatewayRequestContextSettings(
            instance_name="inst-c27",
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
    press = await controls.decide(
        AccessReviewDecisionRequestV1(
            channel_name="telegram",
            user_id="111",
            chat_id="chat-1",
            request_id="cr_c27_1",
            choice="keep_current",
        )
    )
    assert press.outcome is AccessReviewOutcome.CLOSED
    assert "queued" in press.text.lower()
    assert len(p1.dispatches) == 1


@pytest.mark.asyncio
async def test_f4_change_review_view_renders_real_code_written_brief_fields(tmp_path: Path) -> None:
    """F4: GatewayAccessInbox.change_review_view renders real change_ledger._brief changes, now, and you_planned."""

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
        work_writer,
    )
    from storage.change_ledger_schema import ensure_ledger_tables
    from storage.sql_dialect import SQLITE
    from storage.sqlite_connection import connect_sqlite

    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "f4_brief.db")}})
    cases = ChangeCaseStore(storage)
    ref = RecordRef(kind=ChangeRecordKind.FILE, key="users/alice/report.md")
    with connect_sqlite(str(storage.sqlite_path)) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id="req_f4_1", person_id="user-alice", now=now)
        record_change(
            conn, SQLITE, team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id="user-alice"),
            change=PlannedChange(
                record=ref, change_type=ChangeType.CHANGE, label="report.md",
                fields=frozenset({"content"}), current={"content": "v1"}, planned={"content": "alice-edit"},
                current_version="v1",
            ),
            version="v2", now=now + timedelta(seconds=1),
        )
        with pytest.raises(ChangeRefused) as conflict:
            check_change(
                conn, SQLITE, team_id=TEAM,
                writer=work_writer(person_id="user-alice", request_id="req_f4_1", checked=True),
                change=PlannedChange(
                    record=ref, change_type=ChangeType.CHANGE, label="report.md",
                    fields=frozenset({"content"}), current={"content": "alice-edit"}, planned={"content": "agent-edit"},
                    current_version="v2",
                ),
                now=now + timedelta(seconds=2),
            )
        assert conflict.value.review is not None
        save_review(conn, SQLITE, conflict.value.review)
        conn.commit()
    opened, _ = cases.open_review(
        team_id=TEAM, case_id=conflict.value.review.case_id, review_request_id="cr_f4_1",
        question="Which edit should I use?", expires_at=now + timedelta(days=2),
        task_id="task_f4", requester_agent_id="lead", requester_agent_type="TeamLead", now=now + timedelta(seconds=3),
    )
    assert opened is not None
    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM, instance_name="inst-f4", lead_agent_type="TeamLead",
            inbox_url="http://localhost:8080/webchat", instance_root=tmp_path,
            storage_settings=storage, cedar_binary=None, authorization_enabled=False,
        ),
        memberships=MembershipRoles(_StubIdentity()),
        session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _c: None),
        proactive_session=lambda: None,
        emit_delivery_event=AsyncMock(),
        protocol1_work=None,
        person_ref_resolver=lambda pid: f"pref_{pid}",
    )
    view = inbox.change_review_view(opened, viewer_id="user-alice")
    effects_joined = "\n".join(view["effect"])
    assert "What changed:" in effects_joined
    assert "you (in the app)" in effects_joined
    assert "content" in effects_joined
    assert "Current values:" in effects_joined and "alice-edit" in effects_joined
    assert "Planned change:" in effects_joined and "agent-edit" in effects_joined


@pytest.mark.asyncio
async def test_f5_c34_same_task_supersedes_and_resumes_remote_while_sibling_task_is_refused(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """F5 + C34: Same-task retry supersedes cr_1 -> cr_2 (closing cr_1 card in gateway, resuming remote task with no local case store), while a sibling task is refused not_allowed."""

    import asyncio

    from assistant_gateway.access_inbox import GatewayAccessInbox
    from custom_agents import change_review_runtime
    from custom_agents.change_review_runtime import (
        handle_change_review_decision,
        resume_decided_change_reviews,
    )
    from custom_agents.task_human_interaction_blockers import (
        get_human_interaction_blocker,
        record_human_interaction_blocker,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import (
        CHANGE_REVIEW_CASE_ID_KEY,
        CHANGE_REVIEW_INTERRUPT_KIND,
        CHANGE_REVIEW_REQUEST_ID_KEY,
        Task,
    )
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from custom_agents.protocol1_control_work import DecodedAccessDecision
    from storage.team_custody_repository import NewTaskCustodyRequest

    env = _build_team_services_stack(tmp_path)
    now = env["clock_box"][0]
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now,
    )
    # Also seed a sibling delegated task under the same root request.
    custody = env["change_reviews"]._custody_repository
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM, task_id="sibling-1", root_task_id="root-1", parent_task_id="root-1",
            request_id="work-req-1", task_number=2, origin="delegation", requester_id="lead-1",
            requester_target="agent", target_kind="agent", target_id="worker-1",
            dispatch_message_id="msg-sib-1", authority_token=None, person_ref="pref_alice",
            schedule_id=None, objective_id=None, copy_expires_at=None, now=now,
        )
    )
    custody.process_claim(
        team_id=TEAM, task_id="sibling-1", claimant_agent_id="worker-1",
        claimant_runtime_id="rt_worker", claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}), claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker", custody_window={"renewed_by": "host_record", "seconds": 300}, now=now,
    )
    lead_session = SimpleNamespace(role="lead", agent_type="TeamLead")
    lead_auth = _make_agent_authority(root_task_id="root-1", person_ref="pref_alice")

    # Gateway Inbox reads the shared change_cases store and handles wire access.review events.
    gw_inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM, instance_name="inst-c34", lead_agent_type="TeamLead",
            inbox_url="http://localhost:8080/webchat", instance_root=tmp_path,
            storage_settings=env["storage"], cedar_binary=None, authorization_enabled=False,
        ),
        memberships=MembershipRoles(_StubIdentity()),
        session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _c: None),
        proactive_session=lambda: None,
        emit_delivery_event=AsyncMock(),
        protocol1_work=None,
        person_ref_resolver=lambda pid: f"pref_{pid}",
    )

    # 1. First ask opens cr_f5_first -> waiting + gateway card open.
    d1 = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_f5_first",
            "task_id": "root-1",
            "what": {"type": "change_review", "case_id": case.case_id, "question": "First ask?"},
        },
        now=now, issuer_runtime="rt_lead", issuer_agent="lead-1", cert_roles=("lead_host",),
        session=lead_session, authority=lead_auth,
    )
    await env["access_requests"].handle_access_request(d1)
    idx = len(env["js"].published)
    for _, raw in env["js"].published:
        msg = json.loads(raw.decode("utf-8"))
        if msg["kind"] == "access.review":
            await gw_inbox.handle_wire_access_review(msg["body"])
    assert any(r["request_id"] == "cr_f5_first" for r in (await gw_inbox.inbox("user-alice"))["reviews"])

    # 2. Same task asks again with NEW request_id cr_f5_second (simulating send timeout / crash before wait staged):
    #    MUST supersede cr_f5_first -> enqueue access.review(closed, withdrawn) for cr_f5_first,
    #    access.review(open) for cr_f5_second, and access.decision(waiting) for cr_f5_second!
    d2 = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_f5_second",
            "task_id": "root-1",
            "what": {"type": "change_review", "case_id": case.case_id, "question": "Retried ask?"},
        },
        now=now + timedelta(seconds=1), issuer_runtime="rt_lead", issuer_agent="lead-1", cert_roles=("lead_host",),
        session=lead_session, authority=lead_auth,
    )
    await env["access_requests"].handle_access_request(d2)
    published_2 = [json.loads(p.decode("utf-8")) for _, p in env["js"].published[idx:]]
    idx = len(env["js"].published)
    for msg in published_2:
        if msg["kind"] == "access.review":
            await gw_inbox.handle_wire_access_review(msg["body"])
    assert any(
        m["kind"] == "access.review"
        and m["body"]["request_id"] == "cr_f5_first"
        and m["body"]["state"] == {"type": "closed", "reason": "withdrawn"}
        for m in published_2
    )
    assert any(
        m["kind"] == "access.review"
        and m["body"]["request_id"] == "cr_f5_second"
        and m["body"]["state"]["type"] == "open"
        for m in published_2
    )
    dup_dec = next(
        m["body"] for m in published_2
        if m["kind"] == "access.decision" and m["body"]["request_id"] == "cr_f5_second"
    )
    assert dup_dec["status"]["state"] == "waiting"
    # Gateway Inbox shows ONLY cr_f5_second open (cr_f5_first is closed)!
    open_ids = [r["request_id"] for r in (await gw_inbox.inbox("user-alice"))["reviews"] if r["can_decide"]]
    assert open_ids == ["cr_f5_second"]

    # 3. Sibling task in the same request asking cr_f5_sibling -> MUST still be refused not_allowed!
    d_sib = _make_delivery(
        kind="access.request",
        body={
            "request_id": "cr_f5_sibling",
            "task_id": "sibling-1",
            "what": {"type": "change_review", "case_id": case.case_id, "question": "Sibling ask?"},
        },
        now=now + timedelta(seconds=2), issuer_runtime="rt_worker", issuer_agent="worker-1",
        cert_roles=("worker_host",), session=SimpleNamespace(role="worker", agent_type="Researcher"),
        authority=lead_auth,
    )
    await env["access_requests"].handle_access_request(d_sib)
    published_sib = [json.loads(p.decode("utf-8")) for _, p in env["js"].published[idx:]]
    idx = len(env["js"].published)
    sib_dec = next(
        m["body"] for m in published_sib
        if m["kind"] == "access.decision" and m["body"]["request_id"] == "cr_f5_sibling"
    )
    assert sib_dec["status"]["state"] == "refused"
    assert sib_dec["status"]["code"] == "not_allowed"
    assert "cr_f5_second" in sib_dec["status"]["message"]

    # 4. Person decides cr_f5_second -> remote agent with NO local ChangeCaseStore resumes cleanly!
    res_del = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_f5_second", "decision_id": "dec_c34_2", "choice": "use_change", "note": "Proceed"},
        now=now + timedelta(seconds=5), issuer_runtime="edge_main", issuer_agent=None, cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_f5_second", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(res_del)
    published_res = [json.loads(p.decode("utf-8")) for _, p in env["js"].published[idx:]]
    dec_body = next(
        m["body"] for m in published_res
        if m["kind"] == "access.decision" and m["body"]["request_id"] == "cr_f5_second"
    )
    assert dec_body["status"]["state"] == "change_decided"
    assert dec_body["status"]["choice"] == "use_change"

    remote_tm = TaskManager(db_path=str(tmp_path / "remote_worker_only.db"))
    remote_tm.set_owner_identity("lead-1", "TeamLead", TEAM, "TeamLead")
    remote_tm.add_task(
        Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Remote C34"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id="conv-alice-1", requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="user-alice"),
        ),
        owner_person_id="user-alice",
    )
    remote_tm.update_main_task_state("root-1", ProgressState.WAITING, now.isoformat())
    record_human_interaction_blocker(
        remote_tm, "root-1",
        {
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: "cr_f5_second",
            CHANGE_REVIEW_CASE_ID_KEY: case.case_id,
            "summary": "Waiting on cr_f5_second",
        },
    )
    remote_agent = SimpleNamespace(
        id="lead-1", team_id=TEAM, named_agent_type="TeamLead", storage_settings=None,
        task_manager=remote_tm, _interrupted_turn_sessions={}, _has_pending_work=False,
        paused=True, _should_exit=asyncio.Event(),
    )
    monkeypatch.setattr(change_review_runtime, "change_case_store_for_agent", lambda _a: None)
    await handle_change_review_decision(
        remote_agent,
        decision=DecodedAccessDecision(
            request_id="cr_f5_second",
            task_id="root-1",
            state="change_decided",
            level=None,
            lifetime=None,
            expires_at=None,
            note="Proceed",
            withdrawn_by=None,
            refused_code=None,
            refused_message=None,
            decider=None,
            sender_agent_id=None,
            sender_runtime="team_services",
            sender_is_team_services=True,
            expires_at_frame=now + timedelta(minutes=5),
            choice="use_change",
        ),
    )
    assert get_human_interaction_blocker(remote_tm, "root-1") is None
    assert remote_tm.get_task_info("root-1").state == ProgressState.ACCEPTED

    # 5. Also verify single-machine case_id fallback resumes a stale blocker keyed on an old id!
    monkeypatch.undo()
    tm = TaskManager(db_path=str(env["storage"].sqlite_path))
    tm.set_owner_identity("lead-1", "TeamLead", TEAM, "TeamLead")
    tm.add_task(
        Task(task_id="root-1", task_type=MessageMetaType.REQUEST, problem_statement="Recover F5"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id="conv-alice-1", requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="user-alice"),
        ),
        owner_person_id="user-alice",
    )
    tm.update_main_task_state("root-1", ProgressState.WAITING, now.isoformat())
    record_human_interaction_blocker(
        tm, "root-1",
        {
            "kind": CHANGE_REVIEW_INTERRUPT_KIND,
            CHANGE_REVIEW_REQUEST_ID_KEY: "cr_f5_stale_id",
            CHANGE_REVIEW_CASE_ID_KEY: case.case_id,
            "summary": "Waiting on stale id",
        },
    )
    agent = SimpleNamespace(
        id="lead-1", team_id=TEAM, named_agent_type="TeamLead", storage_settings=env["storage"],
        task_manager=tm, _interrupted_turn_sessions={}, _has_pending_work=False,
        paused=True, _should_exit=asyncio.Event(),
    )
    assert await resume_decided_change_reviews(agent, now=100.0) == 1
    assert get_human_interaction_blocker(tm, "root-1") is None
    assert tm.get_task_info("root-1").state == ProgressState.ACCEPTED


@pytest.mark.asyncio
async def test_f11_c37_stop_request_spaced_retry_and_bounded_give_up_notice(
    tmp_path: Path, caplog: Any
) -> None:
    """F11 + C37: Transient stopper failure spaces retries and succeeds after interval; persistent failure gives up after N attempts, marks notified, logs event=team_change_review_stop_gave_up, and enqueues work_stuck person.notify."""

    import logging

    env = _build_team_services_stack(tmp_path)
    now = env["clock_box"][0]
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now,
    )
    env["case_store"].open_review(
        team_id=TEAM, case_id=case.case_id, review_request_id="cr_f11_1", question="Stop?",
        expires_at=now + timedelta(days=2), task_id="root-1",
        requester_agent_id="lead-1", requester_agent_type="TeamLead",
        delivery_ref="dr_alice_chat_0000000001", now=now,
    )

    attempts = [0]

    async def _flaky_stop(**kwargs: Any) -> None:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("transient NATS outage")

    env["change_reviews"]._stopper = SimpleNamespace(stop_root_tree=_flaky_stop)

    res_del = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_f11_1", "decision_id": "dec_f11_1", "choice": "stop_request", "note": "Abort"},
        now=now + timedelta(seconds=1), issuer_runtime="edge_main", issuer_agent=None, cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_f11_1", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(res_del)
    assert attempts[0] == 1
    after_fail = env["case_store"].get_case(TEAM, case.case_id)
    assert after_fail is not None and after_fail.state is CaseState.STOPPED
    assert after_fail.notified_at_utc == ""

    # Immediate upkeep pass BEFORE retry interval is spaced (does NOT call stopper again)!
    assert await env["change_reviews"].retry_unnotified_closed_reviews() == 0
    assert attempts[0] == 1

    # Advancing clock past retry interval retries stop_root_tree -> succeeds -> marks notified_at_utc!
    env["clock_box"][0] = now + timedelta(seconds=35)
    assert await env["change_reviews"].retry_unnotified_closed_reviews() == 1
    assert attempts[0] == 2
    after_retry = env["case_store"].get_case(TEAM, case.case_id)
    assert after_retry is not None and after_retry.notified_at_utc != ""
    assert await env["change_reviews"].retry_unnotified_closed_reviews() == 0

    # C37: Persistent stopper failure gives up after max_stop_retry_attempts, marks notified,
    # logs event=team_change_review_stop_gave_up, and enqueues person.notify(code="work_stuck")!
    from storage.team_custody_repository import NewTaskCustodyRequest

    t2 = env["clock_box"][0]
    custody = env["change_reviews"]._custody_repository
    custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM, task_id="root-2", root_task_id="root-2", parent_task_id=None,
            request_id="work-req-2", task_number=1, origin="person_request", requester_id="edge_main",
            requester_target="edge", target_kind="agent", target_id="lead-1",
            dispatch_message_id="msg-root-2", authority_token=None, person_ref="pref_alice",
            schedule_id=None, objective_id=None, copy_expires_at=None, now=t2,
        )
    )
    custody.process_claim(
        team_id=TEAM, task_id="root-2", claimant_agent_id="lead-1",
        claimant_runtime_id="rt_lead", claimant_agent_type="TeamLead",
        claimant_roles=frozenset({"lead_host"}), claimant_agent_types=frozenset({"TeamLead"}),
        claimant_session_role="lead", custody_window={"renewed_by": "host_record", "seconds": 300}, now=t2,
    )
    case2 = _seed_conflict_case(
        env["storage"], request_id="work-req-2", root_task_id="root-2", person_id="user-alice", now=t2,
    )
    env["case_store"].open_review(
        team_id=TEAM, case_id=case2.case_id, review_request_id="cr_c37_perm", question="Stop perm?",
        expires_at=env["clock_box"][0] + timedelta(days=2), task_id="root-2",
        requester_agent_id="lead-1", requester_agent_type="TeamLead",
        delivery_ref="dr_alice_chat_0000000001", now=env["clock_box"][0],
    )
    perm_attempts = [0]

    async def _always_fail_stop(**kwargs: Any) -> None:
        perm_attempts[0] += 1
        raise RuntimeError("permanent custody mismatch")

    env["change_reviews"]._stopper = SimpleNamespace(stop_root_tree=_always_fail_stop)
    env["change_reviews"]._max_stop_retry_attempts = 3
    res_del_2 = _make_delivery(
        kind="access.resolved",
        body={"request_id": "cr_c37_perm", "decision_id": "dec_c37_1", "choice": "stop_request", "note": "Abort"},
        now=env["clock_box"][0], issuer_runtime="edge_main", issuer_agent=None, cert_roles=("gateway",),
        authority=_make_gateway_authority(request_id="cr_c37_perm", person_ref="pref_alice"),
    )
    await env["access_decisions"].handle_access_resolved(res_del_2)
    assert perm_attempts[0] == 1

    # Attempt 2 (after 35s): still unnotified.
    env["clock_box"][0] += timedelta(seconds=35)
    assert await env["change_reviews"].retry_unnotified_closed_reviews() == 0
    assert perm_attempts[0] == 2
    assert env["case_store"].get_case(TEAM, case2.case_id).notified_at_utc == ""  # type: ignore[union-attr]

    # Attempt 3 (after another 35s): reaches limit -> logs give-up, marks notified, sends work_stuck notice!
    before_pub = len(env["js"].published)
    env["clock_box"][0] += timedelta(seconds=35)
    with caplog.at_level(logging.ERROR):
        assert await env["change_reviews"].retry_unnotified_closed_reviews() == 0
    assert perm_attempts[0] == 3
    assert "event=team_change_review_stop_gave_up" in caplog.text
    after_give_up = env["case_store"].get_case(TEAM, case2.case_id)
    assert after_give_up is not None and after_give_up.notified_at_utc != ""
    new_msgs = [json.loads(p.decode("utf-8")) for _, p in env["js"].published[before_pub:]]
    assert any(
        m["kind"] == "person.notify"
        and m["body"]["reason"] == {"source": "code", "code": "work_stuck"}
        and m["body"]["urgency"] == "urgent"
        for m in new_msgs
    )
    # Subsequent upkeep pass does NOT retry anymore!
    env["clock_box"][0] += timedelta(seconds=35)
    assert await env["change_reviews"].retry_unnotified_closed_reviews() == 0
    assert perm_attempts[0] == 3


@pytest.mark.asyncio
async def test_f14_withdraw_lost_race_reports_actual_terminal_state(tmp_path: Path, monkeypatch: Any) -> None:
    """F14: When handle_change_review_withdraw loses a concurrent decision race, it reports actual decided_state."""

    env = _build_team_services_stack(tmp_path)
    now = env["clock_box"][0]
    case = _seed_conflict_case(
        env["storage"], request_id="work-req-1", root_task_id="root-1", person_id="user-alice", now=now,
    )
    env["case_store"].open_review(
        team_id=TEAM, case_id=case.case_id, review_request_id="cr_f14_1", question="Q?",
        expires_at=now + timedelta(days=2), task_id="root-1",
        requester_agent_id="lead-1", requester_agent_type="TeamLead", now=now,
    )
    orig_record = env["case_store"].record_decision

    def _race_record(**kwargs: Any) -> Any:
        # Simulate the person deciding keep_current just before withdraw's UPDATE executes.
        orig_record(
            team_id=TEAM, review_request_id="cr_f14_1", choice="keep_current",
            decided_by="user-alice", note="", now=now + timedelta(seconds=1),
        )
        return orig_record(**kwargs)

    monkeypatch.setattr(env["case_store"], "record_decision", _race_record)
    res = await env["change_reviews"].handle_change_review_withdraw(
        review_request_id="cr_f14_1", token_root_id="root-1",
    )
    assert res == {"outcome": "ok", "state": "already_decided", "decided_state": "decided"}
