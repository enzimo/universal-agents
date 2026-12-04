"""Tests for team_services.access_decisions (Step 9 A2: access.resolved -> access.decision).

Parametrized across real SQLite and PostgreSQL storage (``LIVE_TEST_POSTGRES_DSN``),
exercising real Ed25519 signing/verification through ``TeamWorkInbox.build_receiver``:

- GRANTED (``until`` expiry, ``approve_read``, ``approve_task`` / ``keep=False``,
  worker-kept-on-lead lasting grant selection, ``keep_hours`` fallback on CHANGE requests,
  and C05 ``GrantKind.ACCESS`` filtering ignoring ``GrantKind.BLOCK`` on approved proposals).
- DENIED (with and without note), REFUSED (refused-when-applied text with ``invalid_target``),
  and WITHDRAWN (``withdrawn_by_message`` vs ``task_ended``).
- Post-departure retry when the recorded decider is DISABLED or REMOVED in ``team_people``.
- Holder resolution: custody-reassigned ``STATE_CLAIMED`` holder overrides
  ``request.requester_agent_id``; absent/queued custody falls back to ``requester_agent_id``;
  terminal custody or person-asked requests record replay without enqueuing ``access.decision``.
- C03 security refusals: non-gateway / agent-session sender (``FrameRefused("wrong_sender")``),
  scheduler-signed token, ``schedule_id`` token, cross-host gateway token, unknown ``person_ref``,
  and decider mismatch (``FrameRefused("bad_authority")``) set aside in ``UA1_DLQ_<team>``
  without emitting self-addressed ``delivery.refused``.
- Semantic refusals: missing, wrong-team, and still-WAITING requests emit
  ``DeliveryRefused("task_unknown")`` (omitting invalid ``task_id``).
- Transient outbox/installation unavailability raises ``DeferDelivery`` (NAK without replay).
- Atomic replay + outbox commit across SQLite and PostgreSQL, idempotent duplicate replay,
  and conflicting-digest set-aside.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from nats.errors import TimeoutError as NatsTimeoutError

from access_control.people import PERSON_ROLE_MEMBER, PERSON_ROLE_OWNER
from access_control.people_directory import PeopleDirectory
from assistant_gateway.domain.protocol1_ports import deterministic_access_decision_id
from assistant_gateway.protocol1_work import build_access_resolved_body
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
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
)
from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.frame import (
    HEADER_KIND,
    Receiver,
    VerifiedFrame,
    sign_authority_token,
    sign_frame,
    verify_frame,
)
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.authority_tokens import access_request_token
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from custom_transport.protocol1.host_keys import HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_decisions import (
    ACCESS_DECISION_KIND,
    TeamAccessDecisionService,
    build_access_decision_body,
    resolve_granted_decision_terms,
)
from team_services.work_inbox import TeamWorkInbox
from tests import message_contract_support as fixtures
from tests.test_message_contract import body_schema_file, validator
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeDlqNatsConnection,
    _FakeJetStreamMsg,
)
from tests.test_protocol1_trust_kernel import example_identity

OWNER_ID = "usr_owner"
OWNER_REF = "p-Owner00000000000000001"
MEMBER_ID = "usr_member"
MEMBER_REF = "p-Member0000000000000001"
DEPARTED_ID = "usr_departed"
DEPARTED_REF = "p-Departed00000000000001"
UNKNOWN_REF = "p-Unknown000000000000001"

DECISION_VALIDATOR = validator(body_schema_file("access.decision"))


@dataclass
class AccessDecisionEnv:
    clock: _FakeClock
    trust: Any
    gw_id: HostIdentity
    gw2_id: HostIdentity
    scheduler_id: HostIdentity
    lead_id: HostIdentity
    ts_id: HostIdentity
    ts_live: LiveHost
    ts_nc: _FakeDlqNatsConnection
    ts_js: _BindOnlyFakeJetStream
    storage: StorageSettings
    access_repo: AccessRepository
    people: PeopleDirectory
    custody_repo: TeamCustodyRepository
    outbox_repo: Protocol1DurableOutboxRepository
    replay_ledger: Protocol1ReplayLedger
    outbox: Protocol1DurableOutbox
    service: TeamAccessDecisionService
    work_inbox: TeamWorkInbox
    receiver: Any

    def deliver(
        self,
        *,
        subject: str,
        frame_bytes: bytes,
        headers: Mapping[str, str],
        seq: int = 1,
    ) -> _FakeJetStreamMsg:
        msg = _FakeJetStreamMsg(
            subject=subject,
            data=frame_bytes,
            headers=dict(headers),
            stream=self.receiver.spec.stream,
            seq=seq,
            timestamp=self.clock.now,
        )
        asyncio.run(self.receiver._handle_message(msg))  # noqa: SLF001
        return msg

    def sign_resolved(
        self,
        *,
        request_id: str,
        choice: str = "approve",
        person_ref: str = OWNER_REF,
        decided_by_id: str = OWNER_ID,
        decided_at: Optional[datetime] = None,
        note: Optional[str] = None,
        keep_hours: Optional[int] = None,
        keep: Optional[bool] = None,
        hand_on: Optional[bool] = None,
        sender_identity: Optional[HostIdentity] = None,
        authority: Optional[Mapping[str, Any]] = None,
        decision_id: Optional[str] = None,
    ) -> Any:
        sender = sender_identity or self.gw_id
        when = decided_at or self.clock.now
        dec_id = decision_id or deterministic_access_decision_id(
            request_id, decided_at_utc=when, choice=choice, decided_by_id=decided_by_id
        )
        body = build_access_resolved_body(
            request_id=request_id,
            decision_id=dec_id,
            choice=choice,
            note=note,
            keep_hours=keep_hours,
            keep=keep,
            hand_on=hand_on,
        )
        token = (
            dict(authority)
            if authority is not None
            else access_request_token(
                sender,
                team=TEAM,
                person_ref=person_ref,
                request_id=request_id,
                issued=self.clock.now,
            )
        )
        return sign_durable_frame(
            identity=sender,
            kind="access.resolved",
            team=TEAM,
            body=body,
            audience={
                "installation": INSTALLATION,
                "team": TEAM,
                "target": "team_services",
                "id": TEAM,
            },
            authority=token,
            issued_at=self.clock.now,
        )

    def verify_last_decision(self, *, expected_holder: str) -> tuple[VerifiedFrame, dict[str, Any]]:
        assert self.ts_js.published, "expected access.decision to be published"
        subject, raw_bytes, headers = self.ts_js.published[-1]
        assert headers[HEADER_KIND] == ACCESS_DECISION_KIND
        assert subject.endswith(f".work.control.{expected_holder}")
        verified = verify_frame(
            raw_bytes,
            arrived_on=subject,
            trust=self.trust,
            receiver=Receiver(INSTALLATION, TEAM, "agent", expected_holder, "worker-host-1", agent_role="worker"),
            replay=lambda _key: None,
            now=self.clock.now,
            stored_at=self.clock.now,
            headers=headers,
        )
        body = dict(verified.raw["body"])
        DECISION_VALIDATOR.validate(body)
        return verified, body


def _make_second_gateway(trust: Any, clock: _FakeClock) -> HostIdentity:
    """Issue a second valid gateway host certificate (``gateway-2``) under the example authority."""

    gw2_priv = Ed25519PrivateKey.generate()
    gw2_pub = b64url(gw2_priv.public_key().public_bytes_raw())
    nats_pub = "U" + "G" * 55
    doc = {
        "record": "certificate",
        "protocol": "1.0-pre",
        "key": f"host.{INSTALLATION}.gateway-2.1",
        "writer": {
            "type": "authority",
            "installation": INSTALLATION,
            "key_id": "test-authority-key-1",
        },
        "sequence": 1,
        "issued_at": format_timestamp(clock.now - timedelta(hours=1)),
        "expires_at": format_timestamp(clock.now + timedelta(days=20)),
        "body": {
            "certificate_id": "cert_gateway_2",
            "installation": INSTALLATION,
            "runtime": "gateway-2",
            "teams": [TEAM],
            "roles": ["gateway"],
            "membership_epoch": 1,
            "revocation_epoch": 1,
            "application_key": {"key_id": "test-gateway-key-2", "public_key": gw2_pub},
            "nats_public_key": nats_pub,
            "agent_types": [],
            "session_limit": 0,
            "connection_class": "connected",
            "protocol": "1.0-pre",
            "deployment": "local",
            "profile_sha256": "CgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo",
            "software": {"name": "universal-agents", "version": "0.10.0"},
            "issued_at": format_timestamp(clock.now - timedelta(hours=1)),
            "expires_at": format_timestamp(clock.now + timedelta(days=20)),
        },
        "algorithm": "ed25519",
    }
    signed = sign_state(doc, fixtures.private_key("test-authority-key-1"))
    raw = json.dumps(signed).encode("utf-8")
    assert trust.add(raw, now=clock.now) is True
    cert = trust.host_certificate(INSTALLATION, "gateway-2", 1)
    assert cert is not None
    return HostIdentity(
        HostKeys(
            runtime="gateway-2",
            key_id="test-gateway-key-2",
            application_key=gw2_priv,
            nats_seed=bytes(32),
        ),
        cert,
        {},
    )


def _make_request(
    *,
    request_id: str,
    team_id: str = TEAM,
    status: AccessRequestStatus = AccessRequestStatus.GRANTED,
    kind: AccessRequestKind = AccessRequestKind.ACCESS,
    change: Optional[ChangeProposalV1] = None,
    requester_agent_id: Optional[str] = "worker_1",
    requester_agent_type: Optional[str] = "Researcher",
    requested_by_person_id: Optional[str] = None,
    person_id: Optional[str] = OWNER_ID,
    level: AccessLevel = AccessLevel.WRITE,
    lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
    expires_at_utc: Optional[datetime] = None,
    task_id: Optional[str] = "task_access_1",
    work_id: Optional[str] = "work_1",
    grant_ids: tuple[str, ...] = (),
    decided_by: Optional[SubjectRefV1] = SubjectRefV1(kind=SubjectKind.USER, id=OWNER_ID),
    decision: Optional[AccessReviewChoice] = AccessReviewChoice.APPROVE,
    decision_note: str = "",
    apply_error: str = "",
    keep_hours: Optional[int] = None,
    created_at_utc: datetime = fixtures.NOW - timedelta(minutes=5),
    decided_at_utc: Optional[datetime] = fixtures.NOW,
) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=team_id,
        kind=kind,
        change=change,
        requester_agent_id=requester_agent_id,
        requester_agent_type=requester_agent_type,
        requested_by_person_id=requested_by_person_id,
        person_id=person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team_id}/{requester_agent_type or 'TeamLead'}"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=level,
        lifetime=lifetime,
        expires_at_utc=expires_at_utc,
        reason="Need tool access for the task",
        task_id=task_id,
        work_id=work_id,
        status=status,
        grant_ids=grant_ids,
        decided_by=decided_by,
        decision=decision,
        decision_note=decision_note,
        apply_error=apply_error,
        keep_hours=keep_hours,
        created_at_utc=created_at_utc,
        decided_at_utc=decided_at_utc,
    )


def _make_grant(
    *,
    grant_id: str,
    kind: GrantKind = GrantKind.ACCESS,
    subject: SubjectRefV1 = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Researcher"),
    level: AccessLevel = AccessLevel.WRITE,
    lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
    expires_at_utc: Optional[datetime] = None,
    task_id: Optional[str] = None,
    uses_remaining: Optional[int] = None,
    created_at_utc: datetime = fixtures.NOW,
) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        kind=kind,
        subject=subject,
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=level,
        lifetime=lifetime,
        expires_at_utc=expires_at_utc,
        task_id=task_id,
        uses_remaining=uses_remaining,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER_ID),
        status=GrantStatus.ACTIVE,
        created_at_utc=created_at_utc,
        for_person_id=OWNER_ID if subject.kind is not SubjectKind.USER and kind is GrantKind.ACCESS else None,
    )


def _record_claimed_custody(
    env: AccessDecisionEnv,
    *,
    task_id: str,
    holder_agent_id: str,
    terminal_outcome: Optional[str] = None,
) -> None:
    req = NewTaskCustodyRequest(
        team_id=TEAM,
        task_id=task_id,
        root_task_id=task_id,
        parent_task_id=None,
        request_id="req_custody_1",
        task_number=1,
        origin="gateway_chat",
        requester_id="web",
        requester_target="edge",
        target_kind="agent",
        target_id=holder_agent_id,
        dispatch_message_id=str(uuid4()),
        authority_token=None,
        person_ref=OWNER_REF,
        schedule_id=None,
        objective_id=None,
        copy_expires_at=env.clock.now + timedelta(days=7),
        now=env.clock.now,
    )
    env.custody_repo.record_task_request_copy(req)
    claim = env.custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id="worker-host-1",
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=env.clock.now,
        claimant_session_id="sess-worker-1",
    )
    assert claim.decision == "confirmed"
    if terminal_outcome is not None:
        assert claim.record is not None
        res = env.custody_repo.record_task_result_copy(
            team_id=TEAM,
            task_id=task_id,
            sender_agent_id=holder_agent_id,
            sender_is_team_services=False,
            outcome_state=terminal_outcome,
            outcome_custody_token=claim.record.custody_token,
            now=env.clock.now,
        )
        assert res.applied is True


@pytest.fixture(params=BACKENDS)
def env(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[AccessDecisionEnv]:
    """Real SQLite and PostgreSQL ``TeamWorkInbox`` + ``TeamAccessDecisionService`` fixture."""

    with backend_storage(request.param, tmp_path) as storage:
        clock = _FakeClock()
        trust = fixtures.trust_store(partition_count=8)
        gw_id = example_identity("gateway-1", "test-gateway-key-1", 1)
        gw2_id = _make_second_gateway(trust, clock)
        scheduler_id = example_identity("scheduler-1", "test-scheduler-key-1", 1)
        lead_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})
        ts_id = example_identity("team-services-1", "test-services-key-1", 2)

        ts_nc = _FakeDlqNatsConnection()
        ts_js = _BindOnlyFakeJetStream()
        ts_live = LiveHost(
            ts_nc,
            ts_id,
            PersistentTrustStore(trust, tmp_path / "ts-trust.json"),
            clock=clock,
        )

        access_repo = AccessRepository(storage)
        people = PeopleDirectory(access_repo, TEAM)
        for person_id, ref, roles, standing in (
            (OWNER_ID, OWNER_REF, (PERSON_ROLE_OWNER,), PersonStanding.ACTIVE),
            (MEMBER_ID, MEMBER_REF, (PERSON_ROLE_MEMBER,), PersonStanding.ACTIVE),
            (DEPARTED_ID, DEPARTED_REF, (), PersonStanding.REMOVED),
        ):
            access_repo.record_person(
                TeamPersonV1(
                    team_id=TEAM,
                    person_id=person_id,
                    person_ref=ref,
                    display_name=person_id,
                    standing=standing,
                    roles=roles,
                    changed_at_utc=clock.now,
                )
            )

        custody_repo = TeamCustodyRepository(storage)
        outbox_repo = Protocol1DurableOutboxRepository(storage)
        replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{TEAM}")
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            ts_js,
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: ts_id,
            clock=clock,
            partitions=8,
        )
        service = TeamAccessDecisionService(
            team_id=TEAM,
            access_repository=access_repo,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: outbox,
            installation_fn=lambda: ts_live.identity.installation,
            replay_ledger=replay_ledger,
            clock=clock,
            logger=logging.getLogger("test.team.access_decisions"),
        )
        work_inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            conversations=None,  # type: ignore[arg-type]
            outbox_repository=outbox_repo,
            replay_ledger=replay_ledger,
            access_decisions=service,
            outbox=outbox,
            clock=clock,
        )
        receiver = work_inbox.build_receiver(live=ts_live, js=ts_js, outbox=outbox)
        yield AccessDecisionEnv(
            clock=clock,
            trust=trust,
            gw_id=gw_id,
            gw2_id=gw2_id,
            scheduler_id=scheduler_id,
            lead_id=lead_id,
            ts_id=ts_id,
            ts_live=ts_live,
            ts_nc=ts_nc,
            ts_js=ts_js,
            storage=storage,
            access_repo=access_repo,
            people=people,
            custody_repo=custody_repo,
            outbox_repo=outbox_repo,
            replay_ledger=replay_ledger,
            outbox=outbox,
            service=service,
            work_inbox=work_inbox,
            receiver=receiver,
        )


def test_granted_until_expiry_and_approve_read_and_approve_task(env: AccessDecisionEnv) -> None:
    """A2: GRANTED decisions map until expiry, approve_read level, and approve_task cleanly."""

    expiry = env.clock.now + timedelta(hours=12)
    g_until = _make_grant(
        grant_id="g_until",
        lifetime=GrantLifetime.UNTIL,
        expires_at_utc=expiry,
        created_at_utc=env.clock.now,
    )
    env.access_repo.create(g_until)
    req_until = _make_request(
        request_id="access_req_until",
        requester_agent_id="worker_1",
        task_id="task_until",
        grant_ids=("g_until",),
        keep_hours=12,
    )
    env.access_repo.create_request(req_until)

    signed_until = env.sign_resolved(
        request_id="access_req_until", choice="approve", keep=True, keep_hours=12
    )
    msg_until = env.deliver(
        subject=signed_until.subject,
        frame_bytes=signed_until.frame_bytes,
        headers=signed_until.headers,
        seq=1,
    )
    assert msg_until.is_acked
    _, body_until = env.verify_last_decision(expected_holder="worker_1")
    assert body_until == {
        "request_id": "access_req_until",
        "task_id": "task_until",
        "status": {
            "state": "granted",
            "level": "write",
            "lifetime": "until",
            "expires_at": format_timestamp(expiry),
        },
    }

    # approve_read lowers level to "read" even when request asked for WRITE.
    g_read = _make_grant(
        grant_id="g_read",
        level=AccessLevel.READ,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        created_at_utc=env.clock.now,
    )
    env.access_repo.create(g_read)
    req_read = _make_request(
        request_id="access_req_read",
        requester_agent_id="worker_1",
        task_id="task_read",
        level=AccessLevel.WRITE,
        decision=AccessReviewChoice.APPROVE_READ,
        grant_ids=("g_read",),
    )
    env.access_repo.create_request(req_read)
    signed_read = env.sign_resolved(request_id="access_req_read", choice="approve_read")
    assert env.deliver(
        subject=signed_read.subject,
        frame_bytes=signed_read.frame_bytes,
        headers=signed_read.headers,
        seq=2,
    ).is_acked
    _, body_read = env.verify_last_decision(expected_holder="worker_1")
    assert body_read["status"] == {"state": "granted", "level": "read", "lifetime": "until_revoked"}

    # approve_task maps strictly to lifetime="task" without expires_at.
    g_task = _make_grant(
        grant_id="g_task",
        lifetime=GrantLifetime.TASK,
        task_id="work_task_only",
        created_at_utc=env.clock.now,
    )
    env.access_repo.create(g_task)
    req_task = _make_request(
        request_id="access_req_task",
        requester_agent_id="worker_1",
        task_id="task_only",
        work_id="work_task_only",
        decision=AccessReviewChoice.APPROVE_TASK,
        grant_ids=("g_task",),
    )
    env.access_repo.create_request(req_task)
    signed_task = env.sign_resolved(request_id="access_req_task", choice="approve_task", keep=False)
    assert env.deliver(
        subject=signed_task.subject,
        frame_bytes=signed_task.frame_bytes,
        headers=signed_task.headers,
        seq=3,
    ).is_acked
    _, body_task = env.verify_last_decision(expected_holder="worker_1")
    assert body_task["status"] == {"state": "granted", "level": "write", "lifetime": "task"}


def test_c05_resolve_granted_terms_filters_blocks_and_prefers_lasting_agent_grant(
    env: AccessDecisionEnv,
) -> None:
    """C05: GrantKind.BLOCK never masks access lifetime; worker-kept-on-lead picks lasting lead grant; CHANGE fallback uses keep_hours."""

    # 1. Worker kept-on-lead: lead has UNTIL_REVOKED, worker has TASK, person has USER UNTIL -> picks lead's UNTIL_REVOKED.
    g_lead = _make_grant(
        grant_id="g_lead_keep",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamLead"),
        lifetime=GrantLifetime.UNTIL_REVOKED,
        created_at_utc=env.clock.now,
    )
    g_worker = _make_grant(
        grant_id="g_worker_task",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Researcher"),
        lifetime=GrantLifetime.TASK,
        task_id="work_keep",
        created_at_utc=env.clock.now,
    )
    g_user = _make_grant(
        grant_id="g_user_until",
        subject=SubjectRefV1(kind=SubjectKind.USER, id=OWNER_ID),
        lifetime=GrantLifetime.UNTIL,
        expires_at_utc=env.clock.now + timedelta(hours=2),
        created_at_utc=env.clock.now,
    )
    for g in (g_lead, g_worker, g_user):
        env.access_repo.create(g)
    req_keep = _make_request(
        request_id="access_req_worker_keep",
        work_id="work_keep",
        grant_ids=("g_worker_task", "g_user_until", "g_lead_keep"),
    )
    assert resolve_granted_decision_terms(req_keep, env.access_repo, resolved_body={}) == ("until_revoked", None)

    # 2. C05: Approved proposal with BOTH a BLOCK (UNTIL_REVOKED) and an ACCESS grant (UNTIL 8h) -> ignores BLOCK.
    proposal = ChangeProposalV1(
        kind="access_proposal",
        change_id="prop_1",
        plan_digest="a" * 64,
        title="Proposal with block",
        summary="Grants tool access for 8h and adds one block",
        effect=("Grants tool access for 8 hours and adds one block.",),
    )
    until_8h = env.clock.now + timedelta(hours=8)
    g_block = _make_grant(
        grant_id="g_prop_block",
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM),
        lifetime=GrantLifetime.UNTIL_REVOKED,
        created_at_utc=env.clock.now,
    )
    g_access = _make_grant(
        grant_id="g_prop_access",
        kind=GrantKind.ACCESS,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamLead"),
        lifetime=GrantLifetime.UNTIL,
        expires_at_utc=until_8h,
        created_at_utc=env.clock.now,
    )
    env.access_repo.create(g_block)
    env.access_repo.create(g_access)
    req_prop_mixed = _make_request(
        request_id="access_req_prop_mixed",
        kind=AccessRequestKind.CHANGE,
        change=proposal,
        grant_ids=("g_prop_block", "g_prop_access"),
        keep_hours=8,
    )
    assert resolve_granted_decision_terms(req_prop_mixed, env.access_repo, resolved_body={}) == (
        "until",
        format_timestamp(until_8h),
    )

    # 3. C05: Approved proposal with ONLY a BLOCK grant falls back to _chosen_lifetime (request.keep_hours).
    decided_at = env.clock.now
    req_prop_block_only = _make_request(
        request_id="access_req_prop_block_only",
        kind=AccessRequestKind.CHANGE,
        change=proposal,
        grant_ids=("g_prop_block",),
        keep_hours=6,
        decided_at_utc=decided_at,
    )
    body_block_only = build_access_decision_body(
        req_prop_block_only,
        task_id="task_prop_1",
        access_repository=env.access_repo,
        resolved_body={"choice": "approve_all"},
    )
    DECISION_VALIDATOR.validate(body_block_only)
    assert body_block_only["status"] == {
        "state": "granted",
        "level": "write",
        "lifetime": "until",
        "expires_at": format_timestamp(decided_at + timedelta(hours=6)),
    }


def test_denied_refused_withdrawn_and_departed_decider(env: AccessDecisionEnv) -> None:
    """A2: DENIED (with/without note), REFUSED (apply_error), WITHDRAWN, and departed decider retries."""

    # 1. DENIED with note.
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_denied_note",
            status=AccessRequestStatus.DENIED,
            decision=AccessReviewChoice.DENY,
            decision_note="  Too broad for now  ",
            task_id="task_denied_1",
        )
    )
    signed_denied = env.sign_resolved(
        request_id="access_req_denied_note", choice="deny", note="Too broad for now"
    )
    assert env.deliver(
        subject=signed_denied.subject,
        frame_bytes=signed_denied.frame_bytes,
        headers=signed_denied.headers,
        seq=1,
    ).is_acked
    _, body_denied = env.verify_last_decision(expected_holder="worker_1")
    assert body_denied["status"] == {"state": "denied", "note": "Too broad for now"}

    # 2. DENIED without note (note key omitted).
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_denied_blank",
            status=AccessRequestStatus.DENIED,
            decision=AccessReviewChoice.DENY,
            decision_note="   ",
            task_id="task_denied_2",
        )
    )
    signed_blank = env.sign_resolved(request_id="access_req_denied_blank", choice="deny")
    assert env.deliver(
        subject=signed_blank.subject,
        frame_bytes=signed_blank.frame_bytes,
        headers=signed_blank.headers,
        seq=2,
    ).is_acked
    _, body_blank = env.verify_last_decision(expected_holder="worker_1")
    assert body_blank["status"] == {"state": "denied"}

    # 3. REFUSED when applied -> code=invalid_target + refused_when_applied_text.
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_refused",
            status=AccessRequestStatus.REFUSED,
            decision=AccessReviewChoice.APPROVE,
            apply_error="Folder grants only open folders: 'data/reports/q1.csv' is a file.",
            task_id="task_refused_1",
        )
    )
    signed_refused = env.sign_resolved(request_id="access_req_refused", choice="approve")
    assert env.deliver(
        subject=signed_refused.subject,
        frame_bytes=signed_refused.frame_bytes,
        headers=signed_refused.headers,
        seq=3,
    ).is_acked
    _, body_refused = env.verify_last_decision(expected_holder="worker_1")
    assert body_refused["status"] == {
        "state": "refused",
        "code": "invalid_target",
        "message": "Approved, but refused when applied: Folder grants only open folders: 'data/reports/q1.csv' is a file.",
    }

    # 4. WITHDRAWN (withdrawn_by_message vs task_ended).
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_withdrawn_msg",
            status=AccessRequestStatus.WITHDRAWN,
            decided_by=None,
            decision=None,
            person_id=OWNER_ID,
            task_id="task_withdrawn_1",
        )
    )
    signed_w_msg = env.sign_resolved(
        request_id="access_req_withdrawn_msg", choice="withdrawn_by_message"
    )
    assert env.deliver(
        subject=signed_w_msg.subject,
        frame_bytes=signed_w_msg.frame_bytes,
        headers=signed_w_msg.headers,
        seq=4,
    ).is_acked
    _, body_w_msg = env.verify_last_decision(expected_holder="worker_1")
    assert body_w_msg["status"] == {"state": "withdrawn", "by": "person_message"}

    env.access_repo.create_request(
        _make_request(
            request_id="access_req_withdrawn_end",
            status=AccessRequestStatus.WITHDRAWN,
            decided_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER_ID),
            decision=None,
            task_id="task_withdrawn_2",
        )
    )
    signed_w_end = env.sign_resolved(request_id="access_req_withdrawn_end", choice="stop_request")
    assert env.deliver(
        subject=signed_w_end.subject,
        frame_bytes=signed_w_end.frame_bytes,
        headers=signed_w_end.headers,
        seq=5,
    ).is_acked
    _, body_w_end = env.verify_last_decision(expected_holder="worker_1")
    assert body_w_end["status"] == {"state": "withdrawn", "by": "task_ended"}

    # 5. Retry after decider departed (REMOVED in team_people) still succeeds!
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_departed",
            status=AccessRequestStatus.GRANTED,
            decided_by=SubjectRefV1(kind=SubjectKind.USER, id=DEPARTED_ID),
            decision=AccessReviewChoice.APPROVE,
            task_id="task_departed_1",
        )
    )
    signed_departed = env.sign_resolved(
        request_id="access_req_departed",
        choice="approve",
        person_ref=DEPARTED_REF,
        decided_by_id=DEPARTED_ID,
    )
    assert env.deliver(
        subject=signed_departed.subject,
        frame_bytes=signed_departed.frame_bytes,
        headers=signed_departed.headers,
        seq=6,
    ).is_acked
    _, body_departed = env.verify_last_decision(expected_holder="worker_1")
    assert body_departed["status"]["state"] == "granted"


def test_holder_resolution_custody_reassigned_fallback_terminal_and_person_asked(
    env: AccessDecisionEnv,
) -> None:
    """A2: custody-reassigned holder overrides requester_agent_id; terminal/person-asked emit no decision."""

    # 1. Custody-reassigned holder: request says worker_old, custody says worker_new (STATE_CLAIMED).
    _record_claimed_custody(env, task_id="task_reassigned", holder_agent_id="worker_new")
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_reassigned",
            requester_agent_id="worker_old",
            task_id="task_reassigned",
        )
    )
    signed_reassigned = env.sign_resolved(request_id="access_req_reassigned")
    assert env.deliver(
        subject=signed_reassigned.subject,
        frame_bytes=signed_reassigned.frame_bytes,
        headers=signed_reassigned.headers,
        seq=1,
    ).is_acked
    _, body_reassigned = env.verify_last_decision(expected_holder="worker_new")
    assert body_reassigned["request_id"] == "access_req_reassigned"
    assert len(env.ts_js.published) == 1

    # 2. Terminal custody row: records replay cleanly and publishes NO access.decision.
    _record_claimed_custody(
        env,
        task_id="task_terminal",
        holder_agent_id="worker_done",
        terminal_outcome="completed",
    )
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_terminal",
            requester_agent_id="worker_done",
            task_id="task_terminal",
        )
    )
    signed_term = env.sign_resolved(request_id="access_req_terminal")
    assert env.deliver(
        subject=signed_term.subject,
        frame_bytes=signed_term.frame_bytes,
        headers=signed_term.headers,
        seq=2,
    ).is_acked
    assert len(env.ts_js.published) == 1, "terminal task must not enqueue access.decision"

    # 3. Person-asked request (requester_agent_id=None): records replay and publishes NO access.decision.
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_person_asked",
            requester_agent_id=None,
            requester_agent_type=None,
            requested_by_person_id=OWNER_ID,
            task_id=None,
        )
    )
    signed_person = env.sign_resolved(request_id="access_req_person_asked")
    assert env.deliver(
        subject=signed_person.subject,
        frame_bytes=signed_person.frame_bytes,
        headers=signed_person.headers,
        seq=3,
    ).is_acked
    assert len(env.ts_js.published) == 1, "person-asked request must not enqueue access.decision"


def test_c03_security_refusals_set_aside_in_dlq_without_self_delivery_refused(
    env: AccessDecisionEnv,
) -> None:
    """C03: wrong_sender and bad_authority (scheduler, schedule_id, cross-host, unknown person, mismatched decider) go to DLQ."""

    env.access_repo.create_request(
        _make_request(
            request_id="access_req_sec",
            decided_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER_ID),
            task_id="task_sec",
        )
    )

    def _assert_dlq_reason(signed_frame: Any, expected_reason: str, seq: int) -> None:
        dlq_before = len(env.ts_nc.dlq_publishes)
        pub_before = len(env.ts_js.published)
        msg = env.deliver(
            subject=signed_frame.subject,
            frame_bytes=signed_frame.frame_bytes,
            headers=signed_frame.headers,
            seq=seq,
        )
        assert msg.is_acked
        assert len(env.ts_js.published) == pub_before, "bad_authority/wrong_sender must not emit delivery.refused or access.decision"
        assert len(env.ts_nc.dlq_publishes) > dlq_before
        notice_payloads = [
            json.loads(payload.decode("utf-8"))
            for subj, payload, _hdrs in env.ts_nc.dlq_publishes[dlq_before:]
            if ".dlq.notice" in subj
        ]
        assert len(notice_payloads) == 1
        assert notice_payloads[0]["body"]["reason"] == expected_reason

    # 1. Scheduler-signed access_request token (passes verify_frame because scheduler is in AUTHORITY_ISSUER_ROLES,
    #    refused by TeamAccessDecisionService with FrameRefused('bad_authority')).
    sched_token = sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7213-8000-000000000901",
            "issuer": {
                "installation": INSTALLATION,
                "runtime": env.scheduler_id.runtime,
                "membership_epoch": env.scheduler_id.certificate.membership_epoch,
                "key_id": env.scheduler_id.keys.key_id,
            },
            "audience": {"installation": INSTALLATION, "team": TEAM},
            "person": OWNER_REF,
            "bound_to": {"type": "access_request", "id": "access_req_sec"},
            "issued_at": format_timestamp(env.clock.now),
            "expires_at": format_timestamp(env.clock.now + timedelta(hours=1)),
        },
        env.scheduler_id.keys.application_key,
    )
    _assert_dlq_reason(
        env.sign_resolved(request_id="access_req_sec", authority=sched_token, decision_id="dec:sched1"),
        "bad_authority",
        seq=1,
    )

    # 2. Token carrying schedule_id (signed by scheduler -> passes verify_frame, refused with bad_authority).
    sched_id_token = sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7213-8000-000000000902",
            "issuer": {
                "installation": INSTALLATION,
                "runtime": env.scheduler_id.runtime,
                "membership_epoch": env.scheduler_id.certificate.membership_epoch,
                "key_id": env.scheduler_id.keys.key_id,
            },
            "audience": {"installation": INSTALLATION, "team": TEAM},
            "person": OWNER_REF,
            "schedule_id": "sched_daily_1",
            "bound_to": {"type": "access_request", "id": "access_req_sec"},
            "issued_at": format_timestamp(env.clock.now),
            "expires_at": format_timestamp(env.clock.now + timedelta(hours=1)),
        },
        env.scheduler_id.keys.application_key,
    )
    _assert_dlq_reason(
        env.sign_resolved(request_id="access_req_sec", authority=sched_id_token, decision_id="dec:sched2"),
        "bad_authority",
        seq=2,
    )

    # 3. Cross-host gateway token: signed by gateway-2, presented on frame sent by gateway-1.
    cross_host_token = access_request_token(
        env.gw2_id,
        team=TEAM,
        person_ref=OWNER_REF,
        request_id="access_req_sec",
        issued=env.clock.now,
    )
    _assert_dlq_reason(
        env.sign_resolved(
            request_id="access_req_sec",
            sender_identity=env.gw_id,
            authority=cross_host_token,
            decision_id="dec:crosshost",
        ),
        "bad_authority",
        seq=3,
    )

    # 4. Unknown person_ref -> bad_authority.
    _assert_dlq_reason(
        env.sign_resolved(
            request_id="access_req_sec",
            person_ref=UNKNOWN_REF,
            decision_id="dec:unknownperson",
        ),
        "bad_authority",
        seq=4,
    )

    # 5. Mismatched decider (MEMBER_REF != OWNER_ID) -> bad_authority (NOT delivery.refused).
    _assert_dlq_reason(
        env.sign_resolved(
            request_id="access_req_sec",
            person_ref=MEMBER_REF,
            decision_id="dec:mismatch",
        ),
        "bad_authority",
        seq=5,
    )

    # 6. Non-gateway sender (lead host) -> wrong_sender.
    signed_from_lead = sign_durable_frame(
        identity=env.lead_id,
        kind="access.resolved",
        team=TEAM,
        body=build_access_resolved_body(
            request_id="access_req_sec", decision_id="dec:wrongsender", choice="approve"
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        agent="lead",
        authority=access_request_token(
            env.gw_id, team=TEAM, person_ref=OWNER_REF, request_id="access_req_sec", issued=env.clock.now
        ),
        issued_at=env.clock.now,
    )
    _assert_dlq_reason(signed_from_lead, "wrong_sender", seq=6)

    # 7. Direct handler defense-in-depth check: even if verify_frame were bypassed, a non-gateway
    #    certificate raises FrameRefused("wrong_sender") and a gateway token with schedule_id raises
    #    FrameRefused("bad_authority").
    valid_signed = env.sign_resolved(request_id="access_req_sec", decision_id="dec:directcheck")
    valid_verified = verify_frame(
        valid_signed.frame_bytes,
        arrived_on=valid_signed.subject,
        trust=env.trust,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, env.ts_id.runtime),
        replay=lambda _k: None,
        now=env.clock.now,
        stored_at=env.clock.now,
        headers=valid_signed.headers,
    )
    admission = ReplayAdmission.from_verified(
        env.replay_ledger.receiver_scope,
        valid_verified,
        now=env.clock.now,
    )
    fake_msg = _FakeJetStreamMsg(
        subject=valid_signed.subject,
        data=valid_signed.frame_bytes,
        headers=valid_signed.headers,
        stream=env.receiver.spec.stream,
        seq=7,
        timestamp=env.clock.now,
    )
    non_gw_verified = VerifiedFrame(
        frame=valid_verified.frame,
        body=valid_verified.body,
        certificate=env.lead_id.certificate,
        session=None,
        authority=valid_verified.authority,
        replay_key=valid_verified.replay_key,
        frame_digest=valid_verified.frame_digest,
        raw=valid_verified.raw,
    )
    with pytest.raises(FrameRefused) as wrong_sender_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                DurableDelivery(
                    verified=non_gw_verified,
                    admission=admission,
                    message=fake_msg,
                    stored_at=env.clock.now,
                    arrived_on=valid_signed.subject,
                )
            )
        )
    assert wrong_sender_exc.value.code == "wrong_sender"

    # Also test schedule_id present even on a gateway-signed authority token (defense-in-depth C03).
    assert valid_verified.authority is not None
    gw_token_with_sched = valid_verified.authority.token.model_copy(update={"schedule_id": "sched_forged"})
    sched_authority = type(valid_verified.authority)(
        token=gw_token_with_sched,
        certificate=valid_verified.authority.certificate,
    )
    sched_verified = VerifiedFrame(
        frame=valid_verified.frame,
        body=valid_verified.body,
        certificate=valid_verified.certificate,
        session=None,
        authority=sched_authority,
        replay_key=valid_verified.replay_key,
        frame_digest=valid_verified.frame_digest,
        raw=valid_verified.raw,
    )
    with pytest.raises(FrameRefused) as sched_id_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                DurableDelivery(
                    verified=sched_verified,
                    admission=admission,
                    message=fake_msg,
                    stored_at=env.clock.now,
                    arrived_on=valid_signed.subject,
                )
            )
        )
    assert sched_id_exc.value.code == "bad_authority"
    assert "schedule_id" in str(sched_id_exc.value)


def test_missing_wrong_team_and_waiting_requests_refuse_with_task_unknown_and_defer_without_outbox(
    env: AccessDecisionEnv,
) -> None:
    """C03/A2: missing, wrong-team, and still-WAITING requests raise DeliveryRefused('task_unknown'); unavailable outbox defers."""

    def _make_delivery(signed: Any) -> DurableDelivery:
        verified = verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            trust=env.trust,
            receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, env.ts_id.runtime),
            replay=lambda _k: None,
            now=env.clock.now,
            stored_at=env.clock.now,
            headers=signed.headers,
        )
        return DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(
                env.replay_ledger.receiver_scope,
                verified,
                now=env.clock.now,
            ),
            message=_FakeJetStreamMsg(
                subject=signed.subject,
                data=signed.frame_bytes,
                headers=signed.headers,
                stream=env.receiver.spec.stream,
                seq=1,
                timestamp=env.clock.now,
            ),
            stored_at=env.clock.now,
            arrived_on=signed.subject,
        )

    # 1. Missing request -> DeliveryRefused("task_unknown", task_id=None).
    with pytest.raises(DeliveryRefused) as missing_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                _make_delivery(env.sign_resolved(request_id="access_req_missing"))
            )
        )
    assert missing_exc.value.reason == "task_unknown"
    assert missing_exc.value.task_id is None

    # 2. Wrong-team request -> DeliveryRefused("task_unknown", task_id=None).
    env.access_repo.create_request(
        _make_request(request_id="access_req_other_team", team_id="other_team", task_id="task_other")
    )
    with pytest.raises(DeliveryRefused) as wrong_team_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                _make_delivery(env.sign_resolved(request_id="access_req_other_team"))
            )
        )
    assert wrong_team_exc.value.reason == "task_unknown"
    assert wrong_team_exc.value.task_id is None

    # 3. Still-WAITING request with valid task_id -> DeliveryRefused("task_unknown", task_id=...).
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_waiting",
            status=AccessRequestStatus.WAITING,
            decided_by=None,
            decision=None,
            task_id="task_wait_1",
        )
    )
    with pytest.raises(DeliveryRefused) as waiting_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                _make_delivery(env.sign_resolved(request_id="access_req_waiting"))
            )
        )
    assert waiting_exc.value.reason == "task_unknown"
    assert waiting_exc.value.task_id == "task_wait_1"

    # 4. Still-WAITING request with non-record_id task_id omits task_id (C03).
    env.access_repo.create_request(
        _make_request(
            request_id="access_req_waiting_bad_tid",
            status=AccessRequestStatus.WAITING,
            decided_by=None,
            decision=None,
            task_id="bad task id with spaces!",
        )
    )
    with pytest.raises(DeliveryRefused) as bad_tid_exc:
        asyncio.run(
            env.service.handle_access_resolved(
                _make_delivery(env.sign_resolved(request_id="access_req_waiting_bad_tid"))
            )
        )
    assert bad_tid_exc.value.reason == "task_unknown"
    assert bad_tid_exc.value.task_id is None

    # 5. Unavailable outbox -> raises DeferDelivery without recording replay.
    env.access_repo.create_request(
        _make_request(request_id="access_req_defer", task_id="task_defer_1")
    )
    deferred_service = TeamAccessDecisionService(
        team_id=TEAM,
        access_repository=env.access_repo,
        people=env.people,
        custody_repository=env.custody_repo,
        outbox_fn=lambda: None,
        installation_fn=lambda: env.ts_live.identity.installation,
        replay_ledger=env.replay_ledger,
        clock=env.clock,
    )
    signed_defer = env.sign_resolved(request_id="access_req_defer")
    delivery_defer = _make_delivery(signed_defer)
    with pytest.raises(DeferDelivery):
        asyncio.run(deferred_service.handle_access_resolved(delivery_defer))
    assert env.replay_ledger.lookup(delivery_defer.admission.replay_key) is None


def test_atomic_replay_and_outbox_commit_and_idempotent_redelivery(
    env: AccessDecisionEnv,
) -> None:
    """A2: replay + outbox commit atomically in SQLite/PostgreSQL; duplicate redelivery enqueues nothing; conflict goes to DLQ."""

    env.access_repo.create_request(
        _make_request(request_id="access_req_atomic", task_id="task_atomic_1")
    )
    signed = env.sign_resolved(request_id="access_req_atomic", decision_id="dec:atomic01")

    # 1. Simulate JetStream outage during initial publish: replay + outbox STILL commit atomically
    #    in one DB transaction, so the message ACKs and the outbox drainer can deliver later.
    orig_publish = env.ts_js.publish
    fail_publish = True

    async def _flaky_publish(subject: str, payload: bytes, **kwargs: Any) -> Any:
        if fail_publish:
            raise NatsTimeoutError("jetstream down")
        return await orig_publish(subject, payload, **kwargs)

    env.ts_js.publish = _flaky_publish  # type: ignore[method-assign]

    msg1 = env.deliver(
        subject=signed.subject,
        frame_bytes=signed.frame_bytes,
        headers=signed.headers,
        seq=1,
    )
    assert msg1.is_acked
    assert env.outbox_repo.count_pending(env.outbox.owner_scope) == 1
    assert len(env.ts_js.published) == 0

    # 2. Exact duplicate redelivery hits replay ledger and creates ZERO additional outbox entries.
    fail_publish = False
    msg2 = env.deliver(
        subject=signed.subject,
        frame_bytes=signed.frame_bytes,
        headers=signed.headers,
        seq=1,
    )
    assert msg2.is_acked
    assert env.outbox_repo.count_pending(env.outbox.owner_scope) == 1
    assert len(env.ts_js.published) == 0

    # 3. Outbox drainer recovers the single atomically-persisted entry once JetStream is back.
    env.clock.advance(2.0)
    drained = asyncio.run(env.outbox.drain_once())
    assert drained == 1
    assert env.outbox_repo.count_pending(env.outbox.owner_scope) == 0
    _, body = env.verify_last_decision(expected_holder="worker_1")
    assert body["request_id"] == "access_req_atomic"
    assert body["task_id"] == "task_atomic_1"

    # 4. Conflicting digest with the same message_id (different body signed under the same
    #    message_id) sets aside in UA1_DLQ_<team> with reason="replayed" and creates zero new outbox entries.
    tampered_doc = json.loads(signed.frame_bytes.decode("utf-8"))
    tampered_doc["body"] = build_access_resolved_body(
        request_id="access_req_atomic",
        decision_id="dec:atomic01",
        choice="approve",
        note="Tampered different note",
    )
    tampered_doc.pop("signature", None)
    tampered_doc.pop("body_digest", None)
    conflict_bytes = json.dumps(
        sign_frame(tampered_doc, env.gw_id.keys.application_key),
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    dlq_before = len(env.ts_nc.dlq_publishes)
    pub_before = len(env.ts_js.published)
    msg_conflict = env.deliver(
        subject=signed.subject,
        frame_bytes=conflict_bytes,
        headers=signed.headers,
        seq=2,
    )
    assert msg_conflict.is_acked
    assert len(env.ts_js.published) == pub_before
    notice_payloads = [
        json.loads(payload.decode("utf-8"))
        for subj, payload, _hdrs in env.ts_nc.dlq_publishes[dlq_before:]
        if ".dlq.notice" in subj
    ]
    assert len(notice_payloads) == 1
    assert notice_payloads[0]["body"]["reason"] == "replayed"
    assert env.outbox_repo.count_pending(env.outbox.owner_scope) == 0
