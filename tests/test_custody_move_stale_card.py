"""Reproduction and regression tests for custody-move request handling and race guards.

Covers:
- Driving ``custody.moved`` through ``Protocol1CustodyCoordinator`` for ``reassigned``,
  ``withdrawn``, ``cancelled``, and ``adopted_elsewhere`` (C01, C04).
- ``AccessRepository.rebind_requests`` only moving ``WAITING`` rows while keeping
  ``tool_use_key`` updated.
- ``AccessRequests.withdraw`` / ``AccessRepository.finish_request`` rejecting a late
  withdrawal when ``expected_requester_agent_id`` no longer matches.
- ``_clean_up_released_task`` skipping rebound requests and logging
  ``event=access_request_withdraw_skipped``.
- ``holds_task_custody`` against a real ``RuntimeStateStore`` + ``team_services_task_custody``
  (claimed by self, claimed by another agent, no row, handed_back, stop_requested,
  awaiting_custody, missing task, and fail-closed on store errors; C05).
- ``access_request_runtime.resume_decided_access_waits`` and
  ``tool_setup_run_runtime.resume_ended_setup_runs`` skipping recovery when custody
  is not held.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER, AgentPrincipal, PersonPrincipal
from access_control.requests import AccessRequests
from custom_agents import access_request_runtime, access_runtime, tool_setup_run_runtime
from custom_agents.protocol1_custody_runtime import (
    CUSTODY_MOVED_ADOPTED_ELSEWHERE,
    CUSTODY_MOVED_CANCELLED,
    CUSTODY_MOVED_REASSIGNED,
    CUSTODY_MOVED_WITHDRAWN,
    Protocol1CustodyCoordinator,
)
from custom_agents.protocol1_delegation import DecodedCustodyMoved
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    SETUP_RUN_BLOCKER,
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.tool_setup_runs import (
    PIECE_ACCESS,
    RUN_STOPPED,
    FAILED,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    GrantLifetime,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.access_repository import AccessRepository, AccessStoreConflict
from storage.config import resolve_storage_settings
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from storage.tool_setup_run_repository import ToolSetupRunRepository
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-custody-move"
PERSON = PersonPrincipal(person_id="usr_alice", team_id=TEAM, roles=("admin",))
NOW = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
TARGET = TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing")

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class _NullInbox:
    def open_review(self, request: Any) -> None:
        pass

    def send_notice(self, notice: Any) -> None:
        pass

    def request_finished(self, request: Any) -> None:
        pass


@pytest.fixture(autouse=True)
def _trust_store():
    use_broker_authority_verifier()
    try:
        yield
    finally:
        forget_task_context_keys()


def _make_agent(
    db_path: Path,
    *,
    agent_id: str,
    agent_type: str = "WebResearchAgent",
    lead: bool = False,
    task_id: str | None = None,
    awaiting_custody: bool = False,
) -> tuple[Any, TaskManager, Any]:
    tm = TaskManager(db_path=str(db_path))
    tm.set_owner_identity(agent_id, agent_type, TEAM, agent_type)
    token = signed_task_token(PERSON.person_id, team_id=TEAM, roles=("admin",), root_task_id=task_id or "task-default")
    if task_id is not None:
        tm.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="test"),
            MessageHeader(from_agent_id="lead-1", to_routing_path=agent_id, agent_signature=""),
            MessageMeta(
                from_agent_name="lead-1",
                to_named_agent_type=agent_type,
                gateway_context=GatewayContext(
                    task_context=token,
                    delivery_ref="dr_" + "A" * 43,
                    canonical_user_id=PERSON.person_id,
                ),
            ),
            owner_person_id=PERSON.person_id,
            protocol1_custody=True,
            protocol1_root_task_id=task_id,
            protocol1_origin="delegation",
            awaiting_custody=awaiting_custody,
            custody_token=1,
            custody_sequence=1,
        )
    agent = SimpleNamespace(
        id=agent_id,
        name=agent_type,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=lead,
        access_role=AGENT_ROLE_TEAM_LEAD if lead else AGENT_ROLE_WORKER,
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=tm,
        instance_root=None,
        _interrupted_turn_sessions={},
        _logger=logging.getLogger("test.custody_move"),
        paused=True,
        _should_exit=SimpleNamespace(is_set=lambda: False),
    )
    access_runtime.register_task_access_cleanup(agent)
    return agent, tm, token


def _seed_claimed_custody(
    custody_repo: TeamCustodyRepository,
    *,
    task_id: str,
    holder_agent_id: str,
    agent_type: str = "WebResearchAgent",
) -> None:
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="delegation",
            requester_id="lead-1",
            requester_target="agent",
            target_kind="pool",
            target_id=agent_type,
            dispatch_message_id=str(uuid4()),
            authority_token=None,
            person_ref=PERSON.person_id,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=NOW + timedelta(days=7),
            now=NOW,
        )
    )
    claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id="worker-host-1",
        claimant_agent_type=agent_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({agent_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=NOW,
        claimant_session_id="s-worker-1",
    )
    assert claim.decision == "confirmed"


def _make_requests(db_path: Path) -> tuple[AccessRepository, AccessRequests, CedarAccessClient]:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = AccessRepository(storage)
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW)
    return repo, AccessRequests(service, inbox=_NullInbox(), lead_agent_type="TeamArchitect"), cedar


@pytest.mark.asyncio
async def test_custody_moved_reasons_through_protocol1_custody_runtime(tmp_path: Path) -> None:
    """Only custody.moved 'reassigned' records a task-moved withdrawal; 'withdrawn' and 'cancelled' stay task-ended."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal

    db_path = tmp_path / "custody_reasons.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        stored_by_reason: dict[str, AccessRequestV1] = {}
        for reason in (
            CUSTODY_MOVED_REASSIGNED,
            CUSTODY_MOVED_WITHDRAWN,
            CUSTODY_MOVED_CANCELLED,
            CUSTODY_MOVED_ADOPTED_ELSEWHERE,
        ):
            task_id = f"task-{reason}"
            agent, tm, token = _make_agent(db_path, agent_id=f"worker-{reason}", task_id=task_id)
            outcome = requests.submit(
                requester=AgentPrincipal(
                    agent_id=agent.id,
                    agent_type="WebResearchAgent",
                    role=AGENT_ROLE_WORKER,
                    team_id=TEAM,
                    work_id=token.bound_to.id,
                ),
                person=PERSON,
                target=TARGET,
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.TASK,
                reason=f"need publish for {reason}",
                task_id=task_id,
            )
            assert outcome.request is not None

            async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
                return True

            coord = Protocol1CustodyCoordinator(
                agent_id=agent.id,
                task_manager=tm,
                on_timeout_handback=_noop_handback,
                clock=lambda: NOW,
            )
            dropped = await coord.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_id, custody_token=1, sequence=5, reason=reason)
            )
            assert dropped == "dropped"
            stored = repo.get_request(outcome.request.request_id)
            assert stored is not None
            stored_by_reason[reason] = stored

        # reassigned -> withdrawn with CUSTODY_MOVE_WITHDRAWAL_REASON
        reassigned = stored_by_reason[CUSTODY_MOVED_REASSIGNED]
        assert reassigned.status is AccessRequestStatus.WITHDRAWN
        assert reassigned.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert is_custody_move_withdrawal(reassigned) is True

        # withdrawn / cancelled -> task-stopped withdrawals, NOT custody-move withdrawals
        for stop_reason in (CUSTODY_MOVED_WITHDRAWN, CUSTODY_MOVED_CANCELLED):
            stopped = stored_by_reason[stop_reason]
            assert stopped.status is AccessRequestStatus.WITHDRAWN
            assert stopped.decision_note == f"The task ended ({stop_reason}) first."
            assert is_custody_move_withdrawal(stopped) is False

        # adopted_elsewhere -> replacement keeps the waiting request untouched
        adopted = stored_by_reason[CUSTODY_MOVED_ADOPTED_ELSEWHERE]
        assert adopted.status is AccessRequestStatus.WAITING
        assert is_custody_move_withdrawal(adopted) is False

        # is_custody_move_withdrawal also matches CHANGE requests withdrawn with the move reason
        change_req = reassigned.model_copy(update={"kind": AccessRequestKind.CHANGE})
        assert is_custody_move_withdrawal(change_req) is True
        other_note = reassigned.model_copy(update={"decision_note": "The task ended (cancelled) first."})
        assert is_custody_move_withdrawal(other_note) is False
    finally:
        cedar.close()


def test_rebind_requests_skips_non_waiting_and_updates_waiting_tool_use_key(tmp_path: Path) -> None:
    """rebind_requests only updates WAITING rows and keeps tool_use_key aligned with the new holder."""
    db_path = tmp_path / "rebind_guard.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        principal = AgentPrincipal(
            agent_id="worker-old",
            agent_type="WebResearchAgent",
            role=AGENT_ROLE_WORKER,
            team_id=TEAM,
            work_id="ctx-1",
        )
        r_wait = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="wait",
            task_id="task-wait",
            tool_use_id="tu-wait-1",
        ).request
        r_withdrawn = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="withdraw",
            task_id="task-withdrawn",
            tool_use_id="tu-withdrawn-1",
        ).request
        r_granted = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="grant",
            task_id="task-granted",
            tool_use_id="tu-granted-1",
        ).request
        assert r_wait and r_withdrawn and r_granted
        requests.withdraw(r_withdrawn.request_id, why="The task ended (cancelled) first.")
        requests.decide(r_granted.request_id, PERSON, AccessReviewChoice.APPROVE)

        moved = repo.rebind_requests(
            TEAM,
            [r_wait.request_id, r_withdrawn.request_id, r_granted.request_id],
            agent_type="WebResearchAgent",
            to_agent_id="worker-new",
        )
        assert moved == [r_wait.request_id]

        reloaded_wait = repo.get_request(r_wait.request_id)
        reloaded_withdrawn = repo.get_request(r_withdrawn.request_id)
        reloaded_granted = repo.get_request(r_granted.request_id)
        assert reloaded_wait is not None and reloaded_wait.requester_agent_id == "worker-new"
        assert reloaded_withdrawn is not None and reloaded_withdrawn.requester_agent_id == "worker-old"
        assert reloaded_granted is not None and reloaded_granted.requester_agent_id == "worker-old"

        # tool_use_key moved to worker-new for the waiting request
        found = repo.request_for_tool_use(
            team_id=TEAM, agent_id="worker-new", task_id="task-wait", tool_use_id="tu-wait-1"
        )
        assert found is not None and found.request_id == r_wait.request_id
        assert (
            repo.request_for_tool_use(
                team_id=TEAM, agent_id="worker-old", task_id="task-wait", tool_use_id="tu-wait-1"
            )
            is None
        )
    finally:
        cedar.close()


def test_withdraw_expected_requester_agent_id_rejects_rebound_request(tmp_path: Path) -> None:
    """Late withdraw from a former holder is refused once the request was rebound to the new holder."""
    db_path = tmp_path / "withdraw_guard.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-old",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id="ctx-guard",
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="guard check",
            task_id="task-guard",
        ).request
        assert req is not None
        assert (
            repo.rebind_requests(TEAM, [req.request_id], agent_type="WebResearchAgent", to_agent_id="worker-new")
            == [req.request_id]
        )

        # Store-level expected_requester_agent_id guard
        withdrawn_copy = req.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": "stale", "decided_at_utc": NOW}
        )
        with pytest.raises(AccessStoreConflict, match="another agent"):
            repo.finish_request(withdrawn_copy, expected_requester_agent_id="worker-old")

        # Service-level expected_requester_agent_id guard
        with pytest.raises(HandDownRefused, match="another agent"):
            requests.withdraw(req.request_id, why="stale", expected_requester_agent_id="worker-old")

        still_waiting = repo.get_request(req.request_id)
        assert still_waiting is not None
        assert still_waiting.status is AccessRequestStatus.WAITING
        assert still_waiting.requester_agent_id == "worker-new"

        # Matching requester succeeds
        finished = requests.withdraw(req.request_id, why="new holder done", expected_requester_agent_id="worker-new")
        assert finished.status is AccessRequestStatus.WITHDRAWN
    finally:
        cedar.close()


def test_released_task_cleanup_skips_rebound_request_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """If a request is rebound between lookup and withdraw, _clean_up_released_task skips it and logs."""
    db_path = tmp_path / "cleanup_skip.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        agent, _tm, token = _make_agent(db_path, agent_id="worker-old", task_id="task-race")
        req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-old",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="race",
            task_id="task-race",
        ).request
        assert req is not None

        real_waiting_for_task = repo.waiting_for_task

        def _racing_waiting_for_task(team_id: str, agent_id: str, task_id: str) -> list[AccessRequestV1]:
            found = real_waiting_for_task(team_id, agent_id, task_id)
            # Simulate concurrent replacement rebind before withdraw runs.
            repo.rebind_requests(team_id, [req.request_id], agent_type="WebResearchAgent", to_agent_id="worker-new")
            return found

        monkeypatch.setattr(repo, "waiting_for_task", _racing_waiting_for_task)
        monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)

        with caplog.at_level(logging.INFO):
            access_runtime._clean_up_released_task(agent, "task-race", CUSTODY_MOVED_REASSIGNED)

        reloaded = repo.get_request(req.request_id)
        assert reloaded is not None
        assert reloaded.status is AccessRequestStatus.WAITING
        assert reloaded.requester_agent_id == "worker-new"
        assert any("event=access_request_withdraw_skipped" in rec.getMessage() for rec in caplog.records)
    finally:
        cedar.close()


def test_holds_task_custody_against_real_runtime_state_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """holds_task_custody checks real team_services_task_custody rows and fails closed on store errors (C05)."""
    from custom_agents.task_custody import holds_task_custody

    db_path = tmp_path / "holds_custody.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)

    # 1. Claimed by this agent -> True
    agent_self, _tm_self, _ = _make_agent(db_path, agent_id="worker-self", task_id="task-self")
    _seed_claimed_custody(custody_repo, task_id="task-self", holder_agent_id="worker-self")
    assert holds_task_custody(agent_self, "task-self") is True

    # 2. Claimed by another agent -> False
    agent_other, _tm_other, _ = _make_agent(db_path, agent_id="worker-old", task_id="task-other")
    _seed_claimed_custody(custody_repo, task_id="task-other", holder_agent_id="worker-new")
    assert holds_task_custody(agent_other, "task-other") is False

    # 3. No custody row (local task held locally) -> True
    agent_local, _tm_local, _ = _make_agent(db_path, agent_id="worker-local", task_id="task-local")
    assert holds_task_custody(agent_local, "task-local") is True

    # 4. handed_back -> False
    agent_hb, _tm_hb, _ = _make_agent(db_path, agent_id="worker-hb", task_id="task-hb")
    _seed_claimed_custody(custody_repo, task_id="task-hb", holder_agent_id="worker-hb")
    hb_res = custody_repo.record_task_handback_copy(
        team_id=TEAM,
        task_id="task-hb",
        sender_agent_id="worker-hb",
        disposition="requeue",
        handback_custody_token=1,
        now=NOW + timedelta(seconds=1),
        reason="draining",
    )
    assert hb_res.applied is True
    assert holds_task_custody(agent_hb, "task-hb") is False

    # 5. stop_requested while still claimed -> False
    agent_stop, _tm_stop, _ = _make_agent(db_path, agent_id="worker-stop", task_id="task-stop")
    _seed_claimed_custody(custody_repo, task_id="task-stop", holder_agent_id="worker-stop")
    custody_repo.record_service_task_stop(team_id=TEAM, task_id="task-stop", now=NOW + timedelta(seconds=2))
    assert holds_task_custody(agent_stop, "task-stop") is False

    # 6. Local task still awaiting_custody -> False; absent task -> False
    agent_unconfirmed, _tm_u, _ = _make_agent(
        db_path, agent_id="worker-u", task_id="task-unconfirmed", awaiting_custody=True
    )
    assert holds_task_custody(agent_unconfirmed, "task-unconfirmed") is False
    assert holds_task_custody(agent_self, "task-nonexistent") is False

    # 7. Store error -> fails closed (False) and logs warning with task_id and agent_id
    def _boom(_team_id: str, _task_ids: Any) -> Any:
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(agent_self.task_manager.runtime_state_store, "get_team_custody_states", _boom)
    with caplog.at_level(logging.WARNING):
        assert holds_task_custody(agent_self, "task-self") is False
    assert any(
        "task_id=task-self" in rec.getMessage() and "agent_id=worker-self" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_access_request_recovery_skips_when_custody_not_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Periodic access-wait recovery skips rebind and resume when another agent holds task custody."""
    db_path = tmp_path / "access_recovery_guard.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    repo, requests, cedar = _make_requests(db_path)
    try:
        task_id = "task-rec-access"
        old_agent, old_tm, token = _make_agent(db_path, agent_id="worker-old", task_id=task_id)
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-new")
        req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-new",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="owned by new worker",
            task_id=task_id,
        ).request
        assert req is not None
        record_human_interaction_blocker(
            old_tm,
            task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": req.request_id,
                "access_request_ids": [req.request_id],
            },
        )
        resumed = await access_request_runtime.resume_decided_access_waits(old_agent, now=100.0)
        assert resumed == 0
        after = repo.get_request(req.request_id)
        assert after is not None and after.requester_agent_id == "worker-new"

        # Store read error also fails closed without rebinding
        _seed_claimed_custody(custody_repo, task_id="task-rec-err", holder_agent_id="worker-err")
        err_agent, err_tm, err_token = _make_agent(db_path, agent_id="worker-err", task_id="task-rec-err")
        req2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-prior",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=err_token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="err check",
            task_id="task-rec-err",
        ).request
        assert req2 is not None
        record_human_interaction_blocker(
            err_tm,
            "task-rec-err",
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": req2.request_id,
                "access_request_ids": [req2.request_id],
            },
        )

        def _boom(_team_id: str, _task_ids: Any) -> Any:
            raise RuntimeError("transient custody read error")

        monkeypatch.setattr(err_tm.runtime_state_store, "get_team_custody_states", _boom)
        assert await access_request_runtime.resume_decided_access_waits(err_agent, now=200.0) == 0
        after2 = repo.get_request(req2.request_id)
        assert after2 is not None and after2.requester_agent_id == "worker-prior"
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_tool_setup_run_recovery_skips_when_custody_not_held(tmp_path: Path) -> None:
    """Periodic setup-run recovery skips a task whose custody moved to another agent."""
    db_path = tmp_path / "setup_recovery_guard.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    run_repo = ToolSetupRunRepository(storage)

    task_id = "task-rec-setup"
    lead_agent, lead_tm, token = _make_agent(
        db_path, agent_id="lead-old", agent_type="TeamArchitect", lead=True, task_id=task_id
    )
    _seed_claimed_custody(
        custody_repo, task_id=task_id, holder_agent_id="lead-new", agent_type="TeamArchitect"
    )
    run = ToolSetupRunV1(
        run_id="setup_run_guard_1",
        team_id=TEAM,
        task_id=task_id,
        person_id=PERSON.person_id,
        agent_id="lead-old",
        agent_type="TeamArchitect",
        tool_ids=("fn:publishing",),
        status=RUN_STOPPED,
        pieces=(
            RunPieceV1(
                piece_id="p1",
                tool_id="fn:publishing",
                kind=PIECE_ACCESS,
                owner="person",
                status=FAILED,
                request_id="req_old",
            ),
        ),
        created_at_utc=NOW - timedelta(minutes=5),
        updated_at_utc=NOW - timedelta(minutes=5),
    )
    run_repo.create(run)
    record_human_interaction_blocker(
        lead_tm,
        task_id,
        {"kind": SETUP_RUN_BLOCKER, "run_id": run.run_id},
    )

    resumed = await tool_setup_run_runtime.resume_ended_setup_runs(lead_agent, now=100.0)
    assert resumed == 0
    blocker = get_human_interaction_blocker(lead_tm, task_id)
    assert blocker is not None and blocker.get("run_id") == run.run_id

    # When custody IS held by this agent, recovery resumes normally
    own_task = "task-rec-setup-own"
    own_agent, own_tm, _ = _make_agent(
        db_path, agent_id="lead-own", agent_type="TeamArchitect", lead=True, task_id=own_task
    )
    _seed_claimed_custody(
        custody_repo, task_id=own_task, holder_agent_id="lead-own", agent_type="TeamArchitect"
    )
    own_run = run.model_copy(update={"run_id": "setup_run_guard_own", "task_id": own_task, "agent_id": "lead-own"})
    run_repo.create(own_run)
    record_human_interaction_blocker(
        own_tm,
        own_task,
        {"kind": SETUP_RUN_BLOCKER, "run_id": own_run.run_id},
    )
    assert await tool_setup_run_runtime.resume_ended_setup_runs(own_agent, now=200.0) == 1
    assert get_human_interaction_blocker(own_tm, own_task) is None
