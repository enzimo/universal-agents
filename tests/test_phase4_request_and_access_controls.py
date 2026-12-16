"""Deterministic tests for Phase 4 Step 3 (A4):
- ``requests.pause``, ``requests.resume``, and ``access.withdraw`` on ``svc.team`` in
  ``team_services/tasks.py``;
- Strict ``lead_host`` + lead session + ``root_task`` authority binding, own-request
  enforcement (``not_own_request`` / ``not_found`` / ``request_closed``), and idempotent
  replies by ``request_id`` via ``CommandOnce``;
- ``UA1_TEAM_VIEW_<team>`` ``request.state`` transition between ``open`` and ``paused``
  (C03: explicit ``request_paused`` precedence);
- ``access.withdraw`` reusing ``TeamAccessDecisionService`` holder delivery and atomic
  ``access.decision(withdrawn, by='lead')`` + ``ledger.fact(access_decided, withdrawn)``
  outbox commit (C06, C07);
- Lead-side callers in ``custom_agents/lead_request_controls.py`` (C04).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
import uuid

import pytest

from custom_agents.lead_request_controls import (
    pause_own_request,
    resume_own_request,
    withdraw_request_access,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.work_ledger import WorkLedger
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    GrantLifetime,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.wire.frame import FrameRefused, body_model
from custom_messages.wire.kinds import KINDS
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from storage.team_custody_repository import (
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from team_services.access_decisions import TeamAccessDecisionService
from team_services.ledger_facts import LEDGER_FACT_KIND
from team_services.tasks import TASK_KINDS, TaskOperations
from team_services.team_view import _derive_request_state
from tests.test_protocol1_trust_kernel import example_identity

INSTALL_EX = "install_example"
TEAM_EX = "team_example"


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))


def _validate_reply(kind: str, payload: Any) -> None:
    adapter = KINDS[kind].reply_model
    assert adapter is not None
    adapter.validate_python(payload)


def _uuid7_like() -> str:
    raw = uuid.uuid4().hex
    return f"{raw[0:8]}-{raw[8:12]}-7{raw[13:16]}-a{raw[17:20]}-{raw[20:32]}"


def _lead_verified_frame(
    *,
    kind: str,
    body: dict[str, Any],
    token_root_task_id: str | None = "root-1",
    person_ref: str = "pref-a",
    roles: tuple[str, ...] = ("lead_host",),
    issuer_agent: str | None = "lead-1",
    session_role: str | None = "lead",
    include_authority: bool = True,
) -> Any:
    body_json = json.dumps(body, sort_keys=True, separators=(",", ":"))
    body_digest = "sha256:" + hashlib.sha256(body_json.encode("utf-8")).hexdigest()
    authority = (
        SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type="root_task", id=token_root_task_id),
                person=person_ref,
                schedule_id=None,
            ),
            certificate=SimpleNamespace(
                roles=("gateway",),
                installation=INSTALL_EX,
                runtime="rt-gw",
            ),
        )
        if include_authority and token_root_task_id is not None
        else None
    )
    from tests.team_services_support import make_test_verified_frame

    session = SimpleNamespace(agent_role=session_role, agent_type="TeamArchitect") if session_role else None
    return make_test_verified_frame(
        kind,
        body,
        raw={
            "body": body,
            "idempotency_key": body["request_id"],
            "body_digest": body_digest,
        },
        frame=SimpleNamespace(
            kind=kind,
            message_id=_uuid7_like(),
            idempotency_key=body["request_id"],
            issued_at=datetime.now(timezone.utc),
            issuer=SimpleNamespace(
                installation=INSTALL_EX,
                team=TEAM_EX,
                runtime="lead-host-1",
                agent=issuer_agent,
                session="sess-lead-1" if session_role else None,
            ),
            audience=SimpleNamespace(
                installation=INSTALL_EX,
                team=TEAM_EX,
                target="team_services",
                id=TEAM_EX,
            ),
        ),
        certificate=SimpleNamespace(
            roles=roles,
            installation=INSTALL_EX,
            runtime="lead-host-1",
            agent_types=("TeamArchitect",),
            connection_class="connected",
        ),
        session=session,
        authority=authority,
    )


def _seed_open_root_and_child(
    repo: TeamCustodyRepository,
    *,
    root_task_id: str,
    child_task_id: str | None = None,
    custody_request_id: str = "cust-req-1",
    person_ref: str = "pref-a",
    now: datetime,
) -> None:
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id=root_task_id,
            root_task_id=root_task_id,
            parent_task_id=None,
            request_id=custody_request_id,
            task_number=1,
            origin="person",
            requester_target="edge",
            requester_id="edge-1",
            target_kind="agent",
            target_id="lead-1",
            dispatch_message_id=_uuid7_like(),
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            delivery_ref="chat:1",
            conversation_id="conv-1",
            copy_expires_at=now + timedelta(hours=1),
            authority_token=None,
            now=now,
        )
    )
    repo.process_claim(
        team_id=TEAM_EX,
        task_id=root_task_id,
        claimant_agent_id="lead-1",
        claimant_runtime_id="lead-host-1",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    if child_task_id:
        repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM_EX,
                task_id=child_task_id,
                root_task_id=root_task_id,
                parent_task_id=root_task_id,
                request_id=custody_request_id,
                task_number=2,
                origin="agent",
                requester_target="agent",
                requester_id="lead-1",
                target_kind="pool",
                target_id="ResearchAgent",
                dispatch_message_id=_uuid7_like(),
                person_ref=person_ref,
                schedule_id=None,
                objective_id=None,
                delivery_ref=None,
                conversation_id="conv-1",
                copy_expires_at=now + timedelta(hours=1),
                authority_token=None,
                now=now,
            )
        )
        repo.process_claim(
            team_id=TEAM_EX,
            task_id=child_task_id,
            claimant_agent_id="worker-1",
            claimant_runtime_id="worker-host-1",
            claimant_agent_type="ResearchAgent",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"ResearchAgent"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now,
        )


@pytest.mark.asyncio
async def test_requests_pause_and_resume_update_team_view_state_enforce_ownership_and_are_idempotent(
    tmp_path: Path,
) -> None:
    assert {"requests.pause", "requests.resume", "access.withdraw"} <= set(TASK_KINDS)

    settings = _sqlite_settings(tmp_path, "pause_resume.db")
    custody_repo = TeamCustodyRepository(settings)
    now = datetime.now(timezone.utc)
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-1",
        child_task_id="child-1",
        custody_request_id="cust-req-1",
        now=now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-closed",
        custody_request_id="cust-req-closed",
        now=now,
    )
    custody_repo.record_task_result_copy(
        team_id=TEAM_EX,
        task_id="root-closed",
        sender_agent_id="lead-1",
        sender_is_team_services=False,
        outcome_state="completed",
        outcome_custody_token=1,
        now=now,
    )

    synced_states: list[tuple[str, str]] = []

    class _RecordingTeamView:
        async def sync_request(self, request_id: str, *, now: Any = None, force: bool = False) -> bool:
            assert force is True
            rows = custody_repo.list_open_for_request(TEAM_EX, request_id)
            synced_states.append((request_id, _derive_request_state(rows)))
            return True

    ops = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        team_view=_RecordingTeamView(),
        clock=lambda: now,
    )

    # Initial UA1_TEAM_VIEW request state is 'open'
    assert _derive_request_state(custody_repo.list_open_for_request(TEAM_EX, "cust-req-1")) == "open"

    # 1. Pause root-1 with matching root_task authority -> ok/paused, held=2, team_view='paused' (C03!)
    pause_body = {"request_id": "cmd-pause-1", "root_task_id": "root-1", "reason": "Waiting on budget review"}
    KINDS["requests.pause"].body_model.validate_python(pause_body)
    pause_reply = await ops.handle(
        _lead_verified_frame(kind="requests.pause", body=pause_body, token_root_task_id="root-1")
    )
    _validate_reply("requests.pause", pause_reply)
    assert pause_reply == {"outcome": "ok", "state": "paused", "held": 2}
    assert synced_states[-1] == ("cust-req-1", "paused")
    root_row = custody_repo.get(TEAM_EX, "root-1")
    assert root_row is not None and root_row.request_paused is True

    # 2. Idempotent retry with SAME request_id -> returns exact stored 'paused' (NOT 'already_paused')!
    pause_retry = await ops.handle(
        _lead_verified_frame(kind="requests.pause", body=pause_body, token_root_task_id="root-1")
    )
    assert pause_retry == {"outcome": "ok", "state": "paused", "held": 2}

    # 3. Second pause with NEW request_id -> 'already_paused'
    pause_again = await ops.handle(
        _lead_verified_frame(
            kind="requests.pause",
            body={"request_id": "cmd-pause-2", "root_task_id": "root-1"},
            token_root_task_id="root-1",
        )
    )
    _validate_reply("requests.pause", pause_again)
    assert pause_again == {"outcome": "ok", "state": "already_paused", "held": 2}

    # 4. Resume root-1 -> ok/resumed, team_view back to 'open'
    resume_body = {"request_id": "cmd-resume-1", "root_task_id": "root-1", "reason": "Budget approved"}
    KINDS["requests.resume"].body_model.validate_python(resume_body)
    resume_reply = await ops.handle(
        _lead_verified_frame(kind="requests.resume", body=resume_body, token_root_task_id="root-1")
    )
    _validate_reply("requests.resume", resume_reply)
    assert resume_reply == {"outcome": "ok", "state": "resumed"}
    assert synced_states[-1] == ("cust-req-1", "open")

    # 5. Idempotent retry of resume with SAME request_id -> 'resumed'; new request_id -> 'not_paused'
    assert (
        await ops.handle(
            _lead_verified_frame(kind="requests.resume", body=resume_body, token_root_task_id="root-1")
        )
        == {"outcome": "ok", "state": "resumed"}
    )
    resume_again = await ops.handle(
        _lead_verified_frame(
            kind="requests.resume",
            body={"request_id": "cmd-resume-2", "root_task_id": "root-1"},
            token_root_task_id="root-1",
        )
    )
    _validate_reply("requests.resume", resume_again)
    assert resume_again == {"outcome": "ok", "state": "not_paused"}

    # 6. Own-request refusal: token for root-2 trying to pause/resume root-1 -> not_own_request!
    not_own_pause = await ops.handle(
        _lead_verified_frame(
            kind="requests.pause",
            body={"request_id": "cmd-other-1", "root_task_id": "root-1"},
            token_root_task_id="root-2",
        )
    )
    _validate_reply("requests.pause", not_own_pause)
    assert not_own_pause["outcome"] == "not_own_request"

    not_own_resume = await ops.handle(
        _lead_verified_frame(
            kind="requests.resume",
            body={"request_id": "cmd-other-2", "root_task_id": "root-1"},
            token_root_task_id="root-2",
        )
    )
    _validate_reply("requests.resume", not_own_resume)
    assert not_own_resume["outcome"] == "not_own_request"

    # 7. Closed request -> request_closed; unknown request -> not_found
    closed_reply = await ops.handle(
        _lead_verified_frame(
            kind="requests.pause",
            body={"request_id": "cmd-closed-1", "root_task_id": "root-closed"},
            token_root_task_id="root-closed",
        )
    )
    assert closed_reply["outcome"] == "request_closed"

    missing_reply = await ops.handle(
        _lead_verified_frame(
            kind="requests.pause",
            body={"request_id": "cmd-missing-1", "root_task_id": "root-missing"},
            token_root_task_id="root-missing",
        )
    )
    assert missing_reply["outcome"] == "not_found"

    # 8. Security: worker_host sender refused; missing root_task authority refused
    with pytest.raises(FrameRefused) as worker_exc:
        await ops.handle(
            _lead_verified_frame(
                kind="requests.pause",
                body={"request_id": "cmd-worker-1", "root_task_id": "root-1"},
                roles=("worker_host",),
                issuer_agent="worker-1",
                session_role="worker",
            )
        )
    assert worker_exc.value.code == "wrong_sender"

    with pytest.raises(FrameRefused) as no_auth_exc:
        await ops.handle(
            _lead_verified_frame(
                kind="requests.pause",
                body={"request_id": "cmd-noauth-1", "root_task_id": "root-1"},
                include_authority=False,
            )
        )
    assert no_auth_exc.value.code == "bad_authority"


@pytest.mark.asyncio
async def test_access_withdraw_enforces_root_ownership_idempotency_and_emits_decision_and_ledger_fact(
    tmp_path: Path,
) -> None:
    settings = _sqlite_settings(tmp_path, "access_withdraw.db")
    custody_repo = TeamCustodyRepository(settings)
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"team_services:{TEAM_EX}")
    access_repo = AccessRepository(settings)
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )
    now = datetime.now(timezone.utc)
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-1",
        child_task_id="child-1",
        custody_request_id="cust-req-1",
        now=now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-2",
        child_task_id="child-2",
        custody_request_id="cust-req-2",
        now=now,
    )

    def _create_waiting_req(req_id: str, task_id: str, work_id: str) -> None:
        access_repo.create_request(
            AccessRequestV1(
                request_id=req_id,
                team_id=TEAM_EX,
                subject=SubjectRefV1(kind=SubjectKind.AGENT, id="worker-1"),
                requester_agent_id="worker-1",
                requester_agent_type="ResearchAgent",
                task_id=task_id,
                work_id=work_id,
                person_id="person-a",
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                reason="Need web search",
                status=AccessRequestStatus.WAITING,
                created_at_utc=now,
            )
        )

    _create_waiting_req("areq-1", "child-1", "root-1")
    _create_waiting_req("areq-2", "child-2", "root-2")

    access_decisions = TeamAccessDecisionService(
        team_id=TEAM_EX,
        access_repository=access_repo,
        people=None,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        replay_ledger=replay_ledger,
    )
    ops = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        access_repository=access_repo,
        access_decisions=access_decisions,
        clock=lambda: now,
    )

    # 1. Cross-request withdrawal refused with not_own_request; areq-2 stays WAITING!
    not_own = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-not-own", "access_request_id": "areq-2", "reason": "Wrong root"},
            token_root_task_id="root-1",
        )
    )
    _validate_reply("access.withdraw", not_own)
    assert not_own["outcome"] == "not_own_request"
    req2 = access_repo.get_request("areq-2")
    assert req2 is not None and req2.status is AccessRequestStatus.WAITING

    # 2. Unknown access_request_id -> not_found
    missing = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-missing", "access_request_id": "areq-missing"},
            token_root_task_id="root-1",
        )
    )
    _validate_reply("access.withdraw", missing)
    assert missing["outcome"] == "not_found"

    # 3. Valid withdrawal by owning root-1 -> ok/withdrawn + atomic access.decision & ledger.fact!
    w_body = {"request_id": "w-ok-1", "access_request_id": "areq-1", "reason": "Subtask cancelled"}
    KINDS["access.withdraw"].body_model.validate_python(w_body)
    w_reply = await ops.handle(
        _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
    )
    _validate_reply("access.withdraw", w_reply)
    assert w_reply == {"outcome": "ok", "state": "withdrawn"}

    req1_after = access_repo.get_request("areq-1")
    assert req1_after is not None and req1_after.status is AccessRequestStatus.WITHDRAWN

    pending = outbox_repo.list_due(
        owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5)
    )
    by_kind = {e.kind: e for e in pending}
    assert "access.decision" in by_kind
    assert "access.review" in by_kind
    assert LEDGER_FACT_KIND in by_kind
    review_frame = json.loads(by_kind["access.review"].primary_frame_text)
    assert review_frame["body"]["state"] == {"type": "closed", "reason": "withdrawn"}
    body_model("access.review")[0].validate_python(review_frame["body"])
    dec_frame = json.loads(by_kind["access.decision"].primary_frame_text)
    assert dec_frame["audience"]["id"] == "worker-1"
    assert dec_frame["body"] == {
        "request_id": "areq-1",
        "task_id": "child-1",
        "status": {"state": "withdrawn", "by": "lead"},
    }
    body_model("access.decision")[0].validate_python(dec_frame["body"])

    fact_frame = json.loads(by_kind[LEDGER_FACT_KIND].primary_frame_text)
    assert fact_frame["audience"]["id"] == "lead-1"
    assert fact_frame["body"]["fact"] == {
        "type": "access_decided",
        "request_id": "areq-1",
        "status": "withdrawn",
    }
    body_model(LEDGER_FACT_KIND)[0].validate_python(fact_frame["body"])

    # 4. Idempotent retry with SAME request_id -> cached ok/withdrawn, NO extra outbox entries!
    w_retry = await ops.handle(
        _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
    )
    assert w_retry == {"outcome": "ok", "state": "withdrawn"}
    assert len(outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5))) == 3

    # 5. Second withdraw with NEW request_id -> ok/already_decided (decided_state='withdrawn')
    w_again = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-ok-2", "access_request_id": "areq-1"},
            token_root_task_id="root-1",
        )
    )
    _validate_reply("access.withdraw", w_again)
    assert w_again == {"outcome": "ok", "state": "already_decided", "decided_state": "withdrawn"}


@pytest.mark.asyncio
async def test_lead_request_control_callers_resolve_short_labels_attach_authority_and_refuse_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RuntimeStateStore(db_path=str(tmp_path / "lead_callers.db"))
    ledger = WorkLedger(repository=store, team_id=TEAM_EX, owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")

    token_dict = {"bound_to": {"type": "root_task", "id": "root-1"}, "person": "pref-a"}
    fake_tm = SimpleNamespace(runtime_state_store=store, get_task_info=lambda tid: SimpleNamespace(
            meta=SimpleNamespace(gateway_context=SimpleNamespace(task_context=token_dict))
        )
        if tid == "root-1"
        else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid))
    lead_agent = SimpleNamespace(
        id="lead-1",
        team_id=TEAM_EX,
        is_team_lead=True,
        task_manager=fake_tm,
        _logger=logging.getLogger("test.lead_callers"),
    )
    worker_agent = SimpleNamespace(
        id="worker-1",
        team_id=TEAM_EX,
        is_team_lead=False,
        task_manager=fake_tm,
        _logger=logging.getLogger("test.worker_caller"),
    )

    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")

    sent_calls: list[tuple[str, dict[str, Any], Any]] = []

    async def _fake_ask_team(_agent: Any, kind: str, body: dict[str, Any], *, authority: Any = None, timeout: Any = None) -> dict[str, Any]:
        sent_calls.append((kind, dict(body), authority))
        KINDS[kind].body_model.validate_python(body)
        return {"outcome": "ok", "state": "paused", "held": 1} if kind == "requests.pause" else {"outcome": "ok", "state": "resumed"}

    monkeypatch.setattr("custom_agents.lead_request_controls.ask_team", _fake_ask_team)

    from custom_tools.runtime_context import set_agent_ref, task_work

    set_agent_ref(cast(Any, lead_agent))
    try:
        with task_work("root-1"):
            await pause_own_request(lead_agent, root_task_id="T1", reason="Hold for user")
            await resume_own_request(lead_agent, root_task_id="T1", reason="Continue")
            await withdraw_request_access(lead_agent, access_request_id="areq-1", root_task_id="T1", reason="No longer needed")
    finally:
        set_agent_ref(None)

    assert [c[0] for c in sent_calls] == ["requests.pause", "requests.resume", "access.withdraw"]
    assert sent_calls[0][1]["root_task_id"] == "root-1"
    assert sent_calls[1][1]["root_task_id"] == "root-1"
    assert sent_calls[2][1]["access_request_id"] == "areq-1"
    assert all(c[2] == token_dict for c in sent_calls)

    # Non-lead agent is refused locally before reaching svc.team
    with pytest.raises(PermissionError, match="team lead"):
        await pause_own_request(worker_agent, root_task_id="root-1")
    with pytest.raises(PermissionError, match="team lead"):
        await resume_own_request(worker_agent, root_task_id="root-1")
    with pytest.raises(PermissionError, match="team lead"):
        await withdraw_request_access(worker_agent, access_request_id="areq-1", root_task_id="root-1")


@pytest.mark.asyncio
async def test_c34_access_withdraw_retry_before_once_final_and_deferred_handback_claim_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C34:
    1) If outbox delivery fails after withdraw_request commits, ops.handle raises BEFORE
       recording once.final; retrying with the same request_id finishes delivery of BOTH
       access.decision(withdrawn, by='lead') and ledger.fact(access_decided) with zero duplicates.
    2) If the target subtask is HANDED_BACK (no live holder), access.withdraw commits ledger.fact
       immediately and persists a pending withdrawal row; when a new worker claims the task via
       TeamCustodyService.handle_task_claimed, access.decision(withdrawn, by='lead') is committed
       atomically in the same claim transaction and the pending row is cleared.
    """

    from protocol1_durable.durable_receiver import DurableDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission
    from storage.team_custody_repository import STATE_HANDED_BACK
    from team_services.custody import TeamCustodyService

    now = datetime.now(timezone.utc)
    settings = _sqlite_settings(tmp_path, "c34.db")
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"team_services:{TEAM_EX}")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    custody_repo = TeamCustodyRepository(settings)
    access_repo = AccessRepository(_sqlite_settings(tmp_path, "c34_access.db"))
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )

    # Seed root-1 + child-1 (HELD by worker-1) and root-2 + child-2 (HANDED_BACK, no holder)
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-1",
        child_task_id="child-1",
        custody_request_id="cust-c34-1",
        now=now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-2",
        child_task_id="child-2",
        custody_request_id="cust-c34-2",
        now=now,
    )
    with custody_repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            """
            UPDATE team_services_task_custody
            SET state = ?,
                holder_agent_id = NULL,
                holder_runtime_id = NULL,
                holder_agent_type = NULL,
                holder_session_id = NULL
            WHERE team_id = ? AND task_id = ?
            """,
            (STATE_HANDED_BACK, TEAM_EX, "child-2"),
        )
        conn.commit()

    def _create_req(req_id: str, task_id: str, work_id: str) -> None:
        access_repo.create_request(
            AccessRequestV1(
                request_id=req_id,
                team_id=TEAM_EX,
                subject=SubjectRefV1(kind=SubjectKind.AGENT, id="worker-1"),
                requester_agent_id="worker-1",
                requester_agent_type="ResearchAgent",
                task_id=task_id,
                work_id=work_id,
                person_id="person-a",
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                reason="Need web search",
                status=AccessRequestStatus.WAITING,
                created_at_utc=now,
            )
        )

    _create_req("areq-retry", "child-1", "root-1")
    _create_req("areq-handed-back", "child-2", "root-2")

    access_decisions = TeamAccessDecisionService(
        team_id=TEAM_EX,
        access_repository=access_repo,
        people=None,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        replay_ledger=replay_ledger,
    )
    ops = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        access_repository=access_repo,
        access_decisions=access_decisions,
        clock=lambda: now,
    )

    # Scenario 1: Fail outbox enqueue_many ONCE during access.withdraw -> raises before once.final!
    orig_enqueue_many = outbox_repo.enqueue_many
    fail_once = {"failed": False}

    def _flaky_enqueue_many(*args: Any, **kwargs: Any) -> Any:
        if not fail_once["failed"]:
            fail_once["failed"] = True
            raise RuntimeError("transient_outbox_io_error")
        return orig_enqueue_many(*args, **kwargs)

    monkeypatch.setattr(outbox_repo, "enqueue_many", _flaky_enqueue_many)
    w_body = {"request_id": "w-c34-retry", "access_request_id": "areq-retry", "reason": "Stop"}
    with pytest.raises(RuntimeError, match="transient_outbox_io_error"):
        await ops.handle(
            _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
        )
    # Access store was withdrawn, but NO outbox rows yet and once.final was NOT recorded!
    req_mid = access_repo.get_request("areq-retry")
    assert req_mid is not None and req_mid.status is AccessRequestStatus.WITHDRAWN
    assert outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5)) == []

    # Retrying with the SAME request_id recovers delivery of BOTH frames and commits once.final!
    reply_retry = await ops.handle(
        _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
    )
    assert reply_retry == {"outcome": "ok", "state": "withdrawn"}
    entries_s1 = outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5))
    kinds_s1 = sorted(e.kind for e in entries_s1)
    assert kinds_s1 == ["access.decision", "access.review", LEDGER_FACT_KIND]

    # Third call with same request_id hits once.final -> zero duplicate entries!
    reply_cached = await ops.handle(
        _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
    )
    assert reply_cached == {"outcome": "ok", "state": "withdrawn"}
    assert len(outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5))) == 3

    # Scenario 2: Target task child-2 is HANDED_BACK -> ledger.fact commits now, access.decision
    # is persisted in team_services_pending_access_withdrawals and delivered on claim!
    w2_reply = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-c34-hb", "access_request_id": "areq-handed-back", "reason": "No longer needed"},
            token_root_task_id="root-2",
        )
    )
    assert w2_reply == {"outcome": "ok", "state": "withdrawn"}
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-2") == ["areq-handed-back"]
    entries_before_claim = outbox_repo.list_due(
        owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5)
    )
    # 3 from Scenario 1 + 1 ledger.fact + 1 access.review(closed) for areq-handed-back (no access.decision yet because unclaimed)
    assert len(entries_before_claim) == 5
    hb_facts = [
        json.loads(e.primary_frame_text)
        for e in entries_before_claim
        if e.kind == LEDGER_FACT_KIND and json.loads(e.primary_frame_text)["body"]["fact"]["request_id"] == "areq-handed-back"
    ]
    assert len(hb_facts) == 1

    # Now worker-2 claims child-2 through TeamCustodyService.handle_task_claimed!
    custody_svc = TeamCustodyService(
        team_id=TEAM_EX,
        repository=custody_repo,
        team_view=None,  # type: ignore[arg-type]
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        clock=lambda: now,
    )
    from tests.team_services_support import make_test_verified_frame

    claim_verified = make_test_verified_frame(
        "task.claimed",
        {"task_id": "child-2", "claim_id": "claim-c34-1", "recovered": False},
        frame=SimpleNamespace(
            id="claim-c34-1",
            kind="task.claimed",
            team=TEAM_EX,
            issuer=SimpleNamespace(
                installation=INSTALL_EX,
                runtime="rt-worker-2",
                agent="worker-2",
                session="sess-w2",
            ),
            authority=None,
        ),
        raw={
            "id": "claim-c34-1",
            "kind": "task.claimed",
            "body": {"task_id": "child-2", "claim_id": "claim-c34-1", "recovered": False},
        },
        certificate=SimpleNamespace(
            installation=INSTALL_EX,
            runtime="rt-worker-2",
            public_key="pk-w2",
            roles=("worker_host",),
            agent_types=("ResearchAgent",),
            teams=(TEAM_EX,),
            connection_class="connected",
            issued_at=now - timedelta(hours=1),
            expires_at=now + timedelta(hours=1),
        ),
        session=SimpleNamespace(
            session="sess-w2",
            runtime="rt-worker-2",
            agent="worker-2",
            agent_role="worker",
            agent_type="ResearchAgent",
            teams=(TEAM_EX,),
            issued_at=now - timedelta(minutes=5),
            expires_at=now + timedelta(hours=1),
        ),
        authority=None,
    )
    admission = ReplayAdmission(
        receiver_scope=f"team_services:{TEAM_EX}",
        installation=INSTALL_EX,
        runtime="rt-worker-2",
        membership_epoch=1,
        message_id="claim-c34-1",
        kind="task.claimed",
        frame_digest="sha256:" + hashlib.sha256(b'{"task_id":"child-2"}').hexdigest(),
        idempotency_key="claim-c34-1",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(hours=1),
    )
    delivery = DurableDelivery(
        verified=claim_verified,  # type: ignore[arg-type]
        admission=admission,
        message=None,
        stored_at=now,
        arrived_on="work.team",
    )
    await custody_svc.handle_task_claimed(delivery)

    # Pending withdrawal row was consumed atomically in the claim transaction!
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-2") == []
    entries_after_claim = outbox_repo.list_due(
        owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5)
    )
    delivered_decisions = [
        json.loads(e.primary_frame_text)
        for e in entries_after_claim
        if e.kind == "access.decision" and json.loads(e.primary_frame_text)["body"]["request_id"] == "areq-handed-back"
    ]
    assert len(delivered_decisions) == 1
    assert delivered_decisions[0]["audience"]["id"] == "worker-2"
    assert delivered_decisions[0]["body"] == {
        "request_id": "areq-handed-back",
        "task_id": "child-2",
        "status": {"state": "withdrawn", "by": "lead"},
    }


@pytest.mark.asyncio
async def test_c35_control_task_queue_surfaces_team_services_refusal_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C35: When team_services returns a non-ok outcome on pause/resume mirror, control_task_queue
    logs event=task_queue_team_services_sync_refused and returns team_view_note in the JSON result."""

    from custom_tools.providers.task_queue import control_task_queue
    from custom_tools.runtime_context import set_agent_ref, task_work
    from custom_messages.enums import ProgressState

    store = RuntimeStateStore(db_path=str(tmp_path / "c35_tq.db"))
    ledger = WorkLedger(repository=store, team_id=TEAM_EX, owner_agent_id="lead-1")
    ledger.register_task(task_id="root-c35", root_task_id="root-c35", person_ref="person-a")

    class _SyncOps:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs)

    fake_agent = SimpleNamespace(
        id="lead-1",
        team_id=TEAM_EX,
        is_team_lead=True,
        task_manager=SimpleNamespace(runtime_state_store=store, operations_runtime=_SyncOps(), runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid)),
        _logger=logging.getLogger("test.c35"),
    )
    monkeypatch.setattr("custom_tools.providers.task_queue._private_user_scope", lambda _a, **_k: ("person-a", None))
    monkeypatch.setattr("custom_tools.providers.task_queue.verified_context_id", lambda _a: "root-c35")
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")
    monkeypatch.setattr(
        "custom_tools.providers.task_queue._prepare_control",
        lambda _a, _tid, _owner, _req, _act, _reason: SimpleNamespace(state=ProgressState.PAUSED),
    )
    monkeypatch.setattr("custom_agents.agent_requests.process_host", lambda: object())

    async def _refused_pause(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"outcome": "not_own_request", "message": "Root authority mismatch"}

    monkeypatch.setattr("custom_agents.lead_request_controls.pause_own_request", _refused_pause)

    set_agent_ref(cast(Any, fake_agent))
    try:
        with task_work("root-c35"), caplog.at_level(logging.WARNING):
            raw = await control_task_queue("T1", "pause", "Need confirmation")
    finally:
        set_agent_ref(None)

    result = json.loads(raw)
    assert result["task_id"] == "root-c35"
    assert result["state"] == ProgressState.PAUSED.value
    assert result["team_view_note"] == "team record not updated: not_own_request"
    assert "task_queue_team_services_sync_refused" in caplog.text


@pytest.mark.asyncio
async def test_c38_access_withdraw_raced_claim_between_lookup_and_pending_insert_delivers_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C38: If a worker claims a HANDED_BACK task in the window between _resolve_waiting_holder
    and record_pending_access_withdrawal, record_pending_access_withdrawal re-checks custody
    under begin_write(), inserts no pending row, and returns the new holder so deliver_lead_withdrawal
    immediately enqueues access.decision(withdrawn, by='lead') alongside ledger.fact."""

    from storage.team_custody_repository import STATE_HANDED_BACK

    now = datetime.now(timezone.utc)
    settings = _sqlite_settings(tmp_path, "c38.db")
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"team_services:{TEAM_EX}")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    custody_repo = TeamCustodyRepository(settings)
    access_repo = AccessRepository(_sqlite_settings(tmp_path, "c38_access.db"))
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-c38",
        child_task_id="child-c38",
        custody_request_id="cust-c38",
        now=now,
    )
    with custody_repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            """
            UPDATE team_services_task_custody
            SET state = ?,
                holder_agent_id = NULL,
                holder_runtime_id = NULL,
                holder_agent_type = NULL,
                holder_session_id = NULL
            WHERE team_id = ? AND task_id = ?
            """,
            (STATE_HANDED_BACK, TEAM_EX, "child-c38"),
        )
        conn.commit()

    access_repo.create_request(
        AccessRequestV1(
            request_id="areq-c38",
            team_id=TEAM_EX,
            subject=SubjectRefV1(kind=SubjectKind.AGENT, id="worker-1"),
            requester_agent_id="worker-1",
            requester_agent_type="ResearchAgent",
            task_id="child-c38",
            work_id="root-c38",
            person_id="person-a",
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            reason="Need web search",
            status=AccessRequestStatus.WAITING,
            created_at_utc=now,
        )
    )

    access_decisions = TeamAccessDecisionService(
        team_id=TEAM_EX,
        access_repository=access_repo,
        people=None,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        replay_ledger=replay_ledger,
    )
    ops = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        access_repository=access_repo,
        access_decisions=access_decisions,
        clock=lambda: now,
    )

    # Inject a racing claim right between DeferDelivery (_resolve_waiting_holder)
    # and record_pending_access_withdrawal!
    orig_record_pending = custody_repo.record_pending_access_withdrawal
    race_injected = {"done": False}

    def _raced_record_pending(**kwargs: Any) -> Any:
        if not race_injected["done"]:
            race_injected["done"] = True
            custody_repo.process_claim(
                team_id=TEAM_EX,
                task_id="child-c38",
                claimant_agent_id="worker-raced",
                claimant_runtime_id="rt-worker-raced",
                claimant_agent_type="ResearchAgent",
                claimant_roles=frozenset({"worker_host"}),
                claimant_agent_types=frozenset({"ResearchAgent"}),
                claimant_session_role="worker",
                custody_window={"renewed_by": "host_record", "seconds": 300},
                now=now,
            )
        return orig_record_pending(**kwargs)

    monkeypatch.setattr(custody_repo, "record_pending_access_withdrawal", _raced_record_pending)

    reply = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-c38", "access_request_id": "areq-c38", "reason": "Stop"},
            token_root_task_id="root-c38",
        )
    )
    assert reply == {"outcome": "ok", "state": "withdrawn"}
    assert race_injected["done"] is True
    # No orphaned pending row was inserted!
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c38") == []
    # access.decision (addressed to worker-raced!), access.review(closed), and ledger.fact were committed immediately!
    entries = outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5))
    by_kind = {e.kind: json.loads(e.primary_frame_text) for e in entries}
    assert set(by_kind.keys()) == {"access.decision", "access.review", LEDGER_FACT_KIND}
    assert by_kind["access.review"]["body"]["state"] == {"type": "closed", "reason": "withdrawn"}
    assert by_kind["access.decision"]["audience"]["id"] == "worker-raced"
    assert by_kind["access.decision"]["body"] == {
        "request_id": "areq-c38",
        "task_id": "child-c38",
        "status": {"state": "withdrawn", "by": "lead"},
    }
    assert by_kind[LEDGER_FACT_KIND]["body"]["fact"] == {
        "type": "access_decided",
        "request_id": "areq-c38",
        "status": "withdrawn",
    }


@pytest.mark.asyncio
async def test_c39_pending_access_withdrawals_deleted_on_terminal_transition_and_pruned_in_maintain(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C39: Pending withdrawal rows are deleted when an unclaimed task terminates (stop/expire/result),
    orphaned rows are pruned and logged during TeamCustodyService.maintain(), and inserts against
    an already-terminal task are dropped and logged."""

    from storage.team_custody_repository import STATE_CANCELLED, STATE_HANDED_BACK
    from team_services.custody import TeamCustodyService

    now = datetime.now(timezone.utc)
    settings = _sqlite_settings(tmp_path, "c39.db")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    custody_repo = TeamCustodyRepository(settings)
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )

    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-c39-a",
        child_task_id="child-c39-stop",
        custody_request_id="cust-c39-a",
        now=now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-c39-b",
        child_task_id="child-c39-sweep",
        custody_request_id="cust-c39-b",
        now=now,
    )
    with custody_repo._connect() as conn:
        conn.begin_write()
        for tid in ("child-c39-stop", "child-c39-sweep"):
            conn.execute(
                """
                UPDATE team_services_task_custody
                SET state = ?,
                    holder_agent_id = NULL,
                    holder_runtime_id = NULL,
                    holder_agent_type = NULL,
                    holder_session_id = NULL
                WHERE team_id = ? AND task_id = ?
                """,
                (STATE_HANDED_BACK, TEAM_EX, tid),
            )
        conn.commit()

    # Record pending rows while both tasks are HANDED_BACK
    assert (
        custody_repo.record_pending_access_withdrawal(
            team_id=TEAM_EX,
            access_request_id="areq-stop-1",
            task_id="child-c39-stop",
            lead_agent_id="lead-1",
            now=now,
        )
        is None
    )
    assert (
        custody_repo.record_pending_access_withdrawal(
            team_id=TEAM_EX,
            access_request_id="areq-sweep-1",
            task_id="child-c39-sweep",
            lead_agent_id="lead-1",
            now=now,
        )
        is None
    )
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c39-stop") == ["areq-stop-1"]
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c39-sweep") == ["areq-sweep-1"]

    # 1. Stopping an unclaimed HANDED_BACK task deletes its pending withdrawal row atomically!
    stop_res = custody_repo.record_service_task_stop(
        team_id=TEAM_EX,
        task_id="child-c39-stop",
        stop_id="stop_child_c39",
        now=now,
    )
    assert stop_res.record is not None and stop_res.record.is_terminal
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c39-stop") == []

    # 2. Attempting to record a pending withdrawal on an already-terminal task drops it and logs!
    with caplog.at_level(logging.INFO):
        raced_term = custody_repo.record_pending_access_withdrawal(
            team_id=TEAM_EX,
            access_request_id="areq-late-term",
            task_id="child-c39-stop",
            lead_agent_id="lead-1",
            now=now,
        )
    assert raced_term is None
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c39-stop") == []
    assert "team_pending_access_withdrawal_dropped_terminal" in caplog.text

    # 3. Orphaned pending row on a terminal task is pruned and logged by TeamCustodyService.maintain()!
    with custody_repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            "UPDATE team_services_task_custody SET state = ? WHERE team_id = ? AND task_id = ?",
            (STATE_CANCELLED, TEAM_EX, "child-c39-sweep"),
        )
        conn.commit()
    custody_svc = TeamCustodyService(
        team_id=TEAM_EX,
        repository=custody_repo,
        team_view=None,  # type: ignore[arg-type]
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        clock=lambda: now,
    )
    with caplog.at_level(logging.INFO):
        pruned = await custody_svc.prune_terminal_pending_access_withdrawals(now=now)
    assert pruned == 1
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c39-sweep") == []
    assert "team_pending_access_withdrawals_pruned" in caplog.text

    # 4. C40: Lazy copy_expired branch inside process_claim deletes pending withdrawal atomically!
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM_EX,
            task_id="child-c40-exp",
            root_task_id="root-c39-a",
            parent_task_id="root-c39-a",
            request_id="cust-c39-a",
            task_number=3,
            origin="agent",
            requester_target="agent",
            requester_id="lead-1",
            target_kind="pool",
            target_id="ResearchAgent",
            dispatch_message_id=_uuid7_like(),
            person_ref="pref-a",
            schedule_id=None,
            objective_id=None,
            delivery_ref=None,
            conversation_id="conv-1",
            copy_expires_at=now - timedelta(minutes=5),
            authority_token=None,
            now=now - timedelta(minutes=10),
        )
    )
    assert (
        custody_repo.record_pending_access_withdrawal(
            team_id=TEAM_EX,
            access_request_id="areq-c40-exp",
            task_id="child-c40-exp",
            lead_agent_id="lead-1",
            now=now,
        )
        is None
    )
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c40-exp") == ["areq-c40-exp"]
    exp_outcome = custody_repo.process_claim(
        team_id=TEAM_EX,
        task_id="child-c40-exp",
        claimant_agent_id="worker-late",
        claimant_runtime_id="rt-worker-late",
        claimant_agent_type="ResearchAgent",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"ResearchAgent"}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    assert exp_outcome.decision == "withdrawn"
    assert exp_outcome.reason == "copy_expired_unsent"
    assert custody_repo.list_pending_access_withdrawals(TEAM_EX, "child-c40-exp") == []


@pytest.mark.asyncio
async def test_f2_lead_request_controls_refuse_cross_request_raw_ids_and_never_harvest_other_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: During an active turn bound to root-1, passing raw 'root-2' to pause/resume/withdraw
    is refused even when task_manager holds a valid signed root_task token for root-2, and
    _resolve_root_task_authority never harvests tokens from arbitrary task_manager rows."""

    from custom_agents.label_intent import LabelIntentError
    from custom_tools.runtime_context import set_agent_ref, task_work

    store = RuntimeStateStore(db_path=str(tmp_path / "f2.db"))
    ledger = WorkLedger(repository=store, team_id=TEAM_EX, owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")
    ledger.register_task(task_id="root-2", root_task_id="root-2", person_ref="person-a")

    tok_1 = {"bound_to": {"type": "root_task", "id": "root-1"}, "person": "pref-a"}
    tok_2 = {"bound_to": {"type": "root_task", "id": "root-2"}, "person": "pref-a"}
    tokens = {"root-1": tok_1, "root-2": tok_2}
    fake_tm = SimpleNamespace(runtime_state_store=store, get_task_info=lambda tid: SimpleNamespace(
            meta=SimpleNamespace(gateway_context=SimpleNamespace(task_context=tokens[tid]))
        )
        if tid in tokens
        else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid))
    lead_agent = SimpleNamespace(
        id="lead-1",
        team_id=TEAM_EX,
        is_team_lead=True,
        task_manager=fake_tm,
        _logger=logging.getLogger("test.f2"),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "person-a")
    ask_calls: list[Any] = []

    async def _fail_ask_team(*args: Any, **kwargs: Any) -> dict[str, Any]:
        ask_calls.append((args, kwargs))
        return {"outcome": "ok"}

    monkeypatch.setattr("custom_agents.lead_request_controls.ask_team", _fail_ask_team)

    set_agent_ref(cast(Any, lead_agent))
    try:
        # 1. Bound to root-1: raw 'root-2' MUST be refused on all three controls!
        with task_work("root-1"):
            with pytest.raises((PermissionError, LabelIntentError)):
                await pause_own_request(lead_agent, root_task_id="root-2", reason="Cross-request")
            with pytest.raises((PermissionError, LabelIntentError)):
                await resume_own_request(lead_agent, root_task_id="root-2", reason="Cross-request")
            with pytest.raises((PermissionError, LabelIntentError)):
                await withdraw_request_access(
                    lead_agent, access_request_id="areq-2", root_task_id="root-2", reason="Cross-request"
                )
        # 2. Even with no bound_task_id(), never harvest root-2's token from task_manager!
        with pytest.raises(PermissionError, match="active turn"):
            await pause_own_request(lead_agent, root_task_id="root-2", reason="No active turn")
    finally:
        set_agent_ref(None)
    assert ask_calls == []


@pytest.mark.asyncio
async def test_f7_deliver_lead_withdrawal_raises_without_outbox_and_uses_store_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7: deliver_lead_withdrawal raises RuntimeError when outbox/installation is unavailable
    (preventing command outcome caching), and _handle_access_withdraw uses once.store_applied so
    an outcome-store failure after successful withdrawal+delivery still returns ok/withdrawn."""

    now = datetime.now(timezone.utc)
    settings = _sqlite_settings(tmp_path, "f7.db")
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"team_services:{TEAM_EX}")
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    custody_repo = TeamCustodyRepository(settings)
    access_repo = AccessRepository(_sqlite_settings(tmp_path, "f7_access.db"))
    ts_identity = example_identity("team-services-1", "test-services-key-1", 2)
    cert_now = ts_identity.certificate.issued_at + timedelta(hours=1)
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
        clock=lambda: cert_now,
    )
    _seed_open_root_and_child(
        custody_repo,
        root_task_id="root-f7",
        child_task_id="child-f7",
        custody_request_id="cust-f7",
        now=now,
    )

    def _seed_req(req_id: str) -> None:
        access_repo.create_request(
            AccessRequestV1(
                request_id=req_id,
                team_id=TEAM_EX,
                subject=SubjectRefV1(kind=SubjectKind.AGENT, id="worker-1"),
                requester_agent_id="worker-1",
                requester_agent_type="ResearchAgent",
                task_id="child-f7",
                work_id="root-f7",
                person_id="person-a",
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                reason="Need web search",
                status=AccessRequestStatus.WAITING,
                created_at_utc=now,
            )
        )

    _seed_req("areq-f7-no-outbox")
    _seed_req("areq-f7-store-applied")

    # 1. Missing outbox raises RuntimeError instead of silently returning 0!
    no_outbox_decisions = TeamAccessDecisionService(
        team_id=TEAM_EX,
        access_repository=access_repo,
        people=None,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALL_EX,
        replay_ledger=replay_ledger,
    )
    ops_no_outbox = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        access_repository=access_repo,
        access_decisions=no_outbox_decisions,
        clock=lambda: now,
    )
    with pytest.raises(RuntimeError, match="outbox or installation is unavailable"):
        await ops_no_outbox.handle(
            _lead_verified_frame(
                kind="access.withdraw",
                body={"request_id": "w-f7-no-outbox", "access_request_id": "areq-f7-no-outbox"},
                token_root_task_id="root-f7",
            )
        )

    # 2. Outcome-store failure after successful withdrawal+delivery still returns ok/withdrawn via store_applied!
    ok_decisions = TeamAccessDecisionService(
        team_id=TEAM_EX,
        access_repository=access_repo,
        people=None,  # type: ignore[arg-type]
        custody_repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALL_EX,
        replay_ledger=replay_ledger,
    )
    ops_ok = TaskOperations(
        team_id=TEAM_EX,
        custody_repository=custody_repo,
        custody_service=None,  # type: ignore[arg-type]
        stopper=None,  # type: ignore[arg-type]
        people=None,  # type: ignore[arg-type]
        access_repository=access_repo,
        access_decisions=ok_decisions,
        clock=lambda: now,
    )
    monkeypatch.setattr(
        custody_repo,
        "save_command_outcome",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("outcome_table_busy")),
    )
    reply_applied = await ops_ok.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-f7-applied", "access_request_id": "areq-f7-store-applied"},
            token_root_task_id="root-f7",
        )
    )
    assert reply_applied == {"outcome": "ok", "state": "withdrawn"}
