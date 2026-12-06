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
from typing import Any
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
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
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
    session = SimpleNamespace(agent_role=session_role, agent_type="TeamArchitect") if session_role else None
    return SimpleNamespace(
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
    KINDS["requests.pause"].reply_model.validate_python(pause_reply)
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
    KINDS["requests.pause"].reply_model.validate_python(pause_again)
    assert pause_again == {"outcome": "ok", "state": "already_paused", "held": 2}

    # 4. Resume root-1 -> ok/resumed, team_view back to 'open'
    resume_body = {"request_id": "cmd-resume-1", "root_task_id": "root-1", "reason": "Budget approved"}
    KINDS["requests.resume"].body_model.validate_python(resume_body)
    resume_reply = await ops.handle(
        _lead_verified_frame(kind="requests.resume", body=resume_body, token_root_task_id="root-1")
    )
    KINDS["requests.resume"].reply_model.validate_python(resume_reply)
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
    KINDS["requests.resume"].reply_model.validate_python(resume_again)
    assert resume_again == {"outcome": "ok", "state": "not_paused"}

    # 6. Own-request refusal: token for root-2 trying to pause/resume root-1 -> not_own_request!
    not_own_pause = await ops.handle(
        _lead_verified_frame(
            kind="requests.pause",
            body={"request_id": "cmd-other-1", "root_task_id": "root-1"},
            token_root_task_id="root-2",
        )
    )
    KINDS["requests.pause"].reply_model.validate_python(not_own_pause)
    assert not_own_pause["outcome"] == "not_own_request"

    not_own_resume = await ops.handle(
        _lead_verified_frame(
            kind="requests.resume",
            body={"request_id": "cmd-other-2", "root_task_id": "root-1"},
            token_root_task_id="root-2",
        )
    )
    KINDS["requests.resume"].reply_model.validate_python(not_own_resume)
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
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js=None,
        owner_scope=f"team_services:{TEAM_EX}",
        identity_provider=lambda: ts_identity,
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
    KINDS["access.withdraw"].reply_model.validate_python(not_own)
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
    KINDS["access.withdraw"].reply_model.validate_python(missing)
    assert missing["outcome"] == "not_found"

    # 3. Valid withdrawal by owning root-1 -> ok/withdrawn + atomic access.decision & ledger.fact!
    w_body = {"request_id": "w-ok-1", "access_request_id": "areq-1", "reason": "Subtask cancelled"}
    KINDS["access.withdraw"].body_model.validate_python(w_body)
    w_reply = await ops.handle(
        _lead_verified_frame(kind="access.withdraw", body=w_body, token_root_task_id="root-1")
    )
    KINDS["access.withdraw"].reply_model.validate_python(w_reply)
    assert w_reply == {"outcome": "ok", "state": "withdrawn"}

    req1_after = access_repo.get_request("areq-1")
    assert req1_after is not None and req1_after.status is AccessRequestStatus.WITHDRAWN

    pending = outbox_repo.list_due(
        owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5)
    )
    by_kind = {e.kind: e for e in pending}
    assert "access.decision" in by_kind
    assert LEDGER_FACT_KIND in by_kind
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
    assert len(outbox_repo.list_due(owner_scope=f"team_services:{TEAM_EX}", now_utc=now + timedelta(minutes=5))) == 2

    # 5. Second withdraw with NEW request_id -> ok/already_decided (decided_state='withdrawn')
    w_again = await ops.handle(
        _lead_verified_frame(
            kind="access.withdraw",
            body={"request_id": "w-ok-2", "access_request_id": "areq-1"},
            token_root_task_id="root-1",
        )
    )
    KINDS["access.withdraw"].reply_model.validate_python(w_again)
    assert w_again == {"outcome": "ok", "state": "already_decided", "decided_state": "withdrawn"}


@pytest.mark.asyncio
async def test_lead_request_control_callers_resolve_short_labels_attach_authority_and_refuse_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RuntimeStateStore(db_path=str(tmp_path / "lead_callers.db"))
    ledger = WorkLedger(repository=store, team_id=TEAM_EX, owner_agent_id="lead-1")
    ledger.register_task(task_id="root-1", root_task_id="root-1", person_ref="person-a")

    token_dict = {"bound_to": {"type": "root_task", "id": "root-1"}, "person": "pref-a"}
    fake_tm = SimpleNamespace(
        runtime_state_store=store,
        resolve_root_task_id=lambda tid: tid,
        get_task_info=lambda tid: SimpleNamespace(
            meta=SimpleNamespace(gateway_context=SimpleNamespace(task_context=token_dict))
        )
        if tid == "root-1"
        else None,
    )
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

    set_agent_ref(lead_agent)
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
