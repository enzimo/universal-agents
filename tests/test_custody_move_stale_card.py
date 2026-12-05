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
from custom_agents.access_workflows import (
    OUTCOME_TASK_MOVED,
    AccessWorkflowService,
    WorkflowRequester,
    WorkflowRequestWatcher,
    review_label,
    workflow_service_for,
)
from custom_agents.protocol1_custody_runtime import (
    CUSTODY_MOVED_ADOPTED_ELSEWHERE,
    CUSTODY_MOVED_CANCELLED,
    CUSTODY_MOVED_REASSIGNED,
    CUSTODY_MOVED_WITHDRAWN,
    Protocol1CustodyCoordinator,
)
from custom_agents.protocol1_delegation import DecodedCustodyConfirmed, DecodedCustodyMoved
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
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.access_workflow_v2 import (
    WorkflowPhase,
    WorkflowProgressV2,
    WorkflowProposalV2,
    WorkflowStepProposalV2,
    WorkflowStepState,
    WorkflowToolAccessV2,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.access_repository import AccessRepository, AccessStoreConflict
from storage.access_workflow_repository import AccessWorkflowRepository, WorkflowConflict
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


@pytest.mark.asyncio
async def test_adopted_task_confirmed_then_reassigned_withdraws_predecessor_request_before_periodic_pass(
    tmp_path: Path,
) -> None:
    """C06: adopting from A, confirming custody, then receiving custody.moved 'reassigned' withdraws A's R1."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal

    db_path = tmp_path / "c06_adopted_reassign.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    repo, requests, cedar = _make_requests(db_path)
    try:
        task_id = "task-adopted-reassign"
        # Agent A waits on R1, then dies; agent B (same type) adopts the task while awaiting_custody=True.
        agent_b, tm_b, token = _make_agent(
            db_path,
            agent_id="worker-b",
            agent_type="WebResearchAgent",
            task_id=task_id,
            awaiting_custody=True,
        )
        info_b = tm_b.get_task_info(task_id)
        assert info_b is not None
        info_b.takeover_from_agent_id = "worker-a"

        r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-a",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="predecessor request",
            task_id=task_id,
        ).request
        assert r1 is not None
        # Real runtime snapshot adoption carries the predecessor's ACCESS_REQUEST_BLOCKER.
        record_human_interaction_blocker(
            tm_b,
            task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": r1.request_id,
                "access_request_ids": [r1.request_id],
            },
        )

        # Authoritative custody is now confirmed to worker-b.
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-b")

        async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
            return True

        coord_b = Protocol1CustodyCoordinator(
            agent_id=agent_b.id,
            task_manager=tm_b,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        confirmed = await coord_b.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id=task_id,
                custody_token=2,
                sequence=2,
                reason="takeover",
                custody_window={"renewed_by": "host_record", "seconds": 300},
                authority_token=None,
                authority_token_record=None,
                authority_person_ref=None,
                authority_root_task_id=None,
                access_list=None,
            ),
            SimpleNamespace(authority=None),
            host_connection_class="connected",
        )
        assert confirmed == "confirmed"

        # Immediately rebound to worker-b on confirmation, before any 60s periodic pass.
        after_confirm = repo.get_request(r1.request_id)
        assert after_confirm is not None
        assert after_confirm.status is AccessRequestStatus.WAITING
        assert after_confirm.requester_agent_id == "worker-b"

        # Now team_services reassigns the task to another target C before any periodic pass.
        dropped = await coord_b.handle_custody_moved(
            DecodedCustodyMoved(
                task_id=task_id,
                custody_token=2,
                sequence=3,
                reason=CUSTODY_MOVED_REASSIGNED,
            )
        )
        assert dropped == "dropped"

        after_move = repo.get_request(r1.request_id)
        assert after_move is not None
        assert after_move.status is AccessRequestStatus.WITHDRAWN
        assert after_move.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert is_custody_move_withdrawal(after_move) is True
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_fast_confirm_and_reassign_race_withdraws_predecessor_and_protects_new_holder(
    tmp_path: Path,
) -> None:
    """C06 defense-in-depth: even if custody moves to C before B processes confirm, A's R1 is withdrawn and C's stays live."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal

    db_path = tmp_path / "c06_fast_race.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    repo, requests, cedar = _make_requests(db_path)
    try:
        # Case 1: Reassigned to a different type C before B processes custody.confirmed.
        task_id = "task-fast-race-diff-type"
        agent_b, tm_b, token = _make_agent(
            db_path,
            agent_id="worker-b",
            agent_type="WebResearchAgent",
            task_id=task_id,
            awaiting_custody=True,
        )
        r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-a",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="predecessor request",
            task_id=task_id,
        ).request
        assert r1 is not None
        # Real runtime snapshot adoption carries the predecessor's ACCESS_REQUEST_BLOCKER.
        record_human_interaction_blocker(
            tm_b,
            task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": r1.request_id,
                "access_request_ids": [r1.request_id],
            },
        )

        # Custody already belongs to coder-c (different type), which already submitted R2.
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="coder-c", agent_type="CoderAgent")
        r2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="coder-c",
                agent_type="CoderAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="new holder request",
            task_id=task_id,
        ).request
        assert r2 is not None

        async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
            return True

        coord_b = Protocol1CustodyCoordinator(
            agent_id=agent_b.id,
            task_manager=tm_b,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        # B sees confirm (holds_task_custody is False, so it must NOT steal R1), then moved 'reassigned'.
        assert (
            await coord_b.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_id,
                    custody_token=2,
                    sequence=2,
                    reason="takeover",
                    custody_window={"renewed_by": "host_record", "seconds": 300},
                    authority_token=None,
                    authority_token_record=None,
                    authority_person_ref=None,
                    authority_root_task_id=None,
                    access_list=None,
                ),
                SimpleNamespace(authority=None),
                host_connection_class="connected",
            )
            == "confirmed"
        )
        mid = repo.get_request(r1.request_id)
        assert mid is not None and mid.requester_agent_id == "worker-a"

        assert (
            await coord_b.handle_custody_moved(
                DecodedCustodyMoved(
                    task_id=task_id,
                    custody_token=2,
                    sequence=3,
                    reason=CUSTODY_MOVED_REASSIGNED,
                )
            )
            == "dropped"
        )
        r1_after = repo.get_request(r1.request_id)
        r2_after = repo.get_request(r2.request_id)
        assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
        assert r1_after.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert is_custody_move_withdrawal(r1_after) is True
        assert r2_after is not None and r2_after.status is AccessRequestStatus.WAITING

        # Case 2: Same-type new holder worker-c already holds custody and owns R3 -> B must NOT withdraw R3.
        task_same = "task-fast-race-same-type"
        agent_b2, tm_b2, token2 = _make_agent(
            db_path, agent_id="worker-b2", agent_type="WebResearchAgent", task_id=task_same
        )
        _seed_claimed_custody(custody_repo, task_id=task_same, holder_agent_id="worker-c")
        r3 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-c",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token2.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="same-type new holder request",
            task_id=task_same,
        ).request
        assert r3 is not None
        coord_b2 = Protocol1CustodyCoordinator(
            agent_id=agent_b2.id,
            task_manager=tm_b2,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        assert (
            await coord_b2.handle_custody_moved(
                DecodedCustodyMoved(
                    task_id=task_same,
                    custody_token=1,
                    sequence=3,
                    reason=CUSTODY_MOVED_REASSIGNED,
                )
            )
            == "dropped"
        )
        r3_after = repo.get_request(r3.request_id)
        assert r3_after is not None and r3_after.status is AccessRequestStatus.WAITING
        assert r3_after.requester_agent_id == "worker-c"
    finally:
        cedar.close()


def test_released_task_without_reason_logs_warning_and_blocks_as_task_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C07: an unspecified release reason warns and withdraws as task-ended, never as task-moved."""
    from access_control.requests import is_custody_move_withdrawal

    db_path = tmp_path / "c07_missing_reason.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        agent, _tm, token = _make_agent(db_path, agent_id="worker-missing-reason", task_id="task-missing-reason")
        req = requests.submit(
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
            reason="missing reason test",
            task_id="task-missing-reason",
        ).request
        assert req is not None
        monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)

        with caplog.at_level(logging.WARNING):
            access_runtime._clean_up_released_task(agent, "task-missing-reason", None)

        stored = repo.get_request(req.request_id)
        assert stored is not None
        assert stored.status is AccessRequestStatus.WITHDRAWN
        assert stored.decision_note == "The task ended first."
        assert is_custody_move_withdrawal(stored) is False
        assert any(
            "event=task_release_missing_reason" in rec.getMessage()
            and "task_id=task-missing-reason" in rec.getMessage()
            for rec in caplog.records
        )
    finally:
        cedar.close()


def _publish_tool_workflow(
    wf_service: AccessWorkflowService,
    *,
    task_id: str,
    context_id: str,
    idempotency_key: str,
) -> Any:
    proposal = WorkflowProposalV2(
        title="Publish post",
        goal="Publish post after approval",
        target_agent_type="WebResearchAgent",
        steps=(
            WorkflowStepProposalV2(
                step_id="publish",
                title="Publish post",
                reason="Needs fn:publishing write",
                kind="work",
                success_criterion="Post published",
                tool_access=(WorkflowToolAccessV2(tool_id="fn:publishing", level=AccessLevel.WRITE),),
            ),
        ),
    )
    record = wf_service.submit(
        proposal,
        requester=WorkflowRequester(
            agent_id="lead-1",
            agent_type="TeamArchitect",
            team_id=TEAM,
            person_id=PERSON.person_id,
            context_id=context_id,
        ),
        task_id=task_id,
        idempotency_key=idempotency_key,
        catalog=load_catalog(None),
    )
    return wf_service.progress(
        record,
        WorkflowProgressV2(step_id="publish", state=WorkflowStepState.RUNNING, summary="Starting"),
    )


@pytest.mark.asyncio
async def test_workflow_step_custody_move_access_approve_and_deny(tmp_path: Path) -> None:
    """A1: after custody.moved 'reassigned', R2 is the only live request; approving completes and denying closes."""
    db_path = tmp_path / "wf_access_move.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    access_service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW)

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    try:
        for branch in ("approve", "deny"):
            lead_task = f"task-lead-{branch}"
            worker_task = f"task-worker-{branch}"
            worker_old, tm_old, token = _make_agent(db_path, agent_id=f"worker-old-{branch}", task_id=worker_task)
            ctx_id = token.bound_to.id
            watcher = WorkflowRequestWatcher(lambda: wf_service, lambda _ctx=ctx_id: _ctx)
            requests = AccessRequests(
                access_service, inbox=_NullInbox(), lead_agent_type="TeamArchitect", watcher=watcher
            )
            record = _publish_tool_workflow(
                wf_service, task_id=lead_task, context_id=ctx_id, idempotency_key=f"wf-{branch}"
            )

            # Old holder asks for R1 -> linked to step.
            r1 = requests.submit(
                requester=AgentPrincipal(
                    agent_id=worker_old.id,
                    agent_type="WebResearchAgent",
                    role=AGENT_ROLE_WORKER,
                    team_id=TEAM,
                    work_id=ctx_id,
                ),
                person=PERSON,
                target=TARGET,
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.TASK,
                reason="first holder asks",
                task_id=worker_task,
            ).request
            assert r1 is not None

            # Real custody.moved 'reassigned' withdraws R1.
            coord = Protocol1CustodyCoordinator(
                agent_id=worker_old.id,
                task_manager=tm_old,
                on_timeout_handback=_noop_handback,
                clock=lambda: NOW,
            )
            assert (
                await coord.handle_custody_moved(
                    DecodedCustodyMoved(
                        task_id=worker_task, custody_token=1, sequence=5, reason=CUSTODY_MOVED_REASSIGNED
                    )
                )
                == "dropped"
            )

            # New holder asks again (R2).
            r2 = requests.submit(
                requester=AgentPrincipal(
                    agent_id=f"worker-new-{branch}",
                    agent_type="WebResearchAgent",
                    role=AGENT_ROLE_WORKER,
                    team_id=TEAM,
                    work_id=ctx_id,
                ),
                person=PERSON,
                target=TARGET,
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.TASK,
                reason="new holder asks",
                task_id=worker_task,
            ).request
            assert r2 is not None

            latest = wf_service.repository.get(record.workflow_id)
            assert latest is not None
            [ev] = wf_service.evidence(latest)
            assert ev["pending_request_ids"] == [r2.request_id]
            assert ev["unsuccessful_request_ids"] == []
            assert {item["request_id"]: item["outcome"] for item in ev["requests"]} == {
                r1.request_id: OUTCOME_TASK_MOVED,
                r2.request_id: "pending",
            }
            assert ev["reason_code"] == "waiting_for_person"
            assert review_label(ev) == "Waiting for 1 decision(s); 0 of 1 approved"

            if branch == "approve":
                requests.decide(r2.request_id, PERSON, AccessReviewChoice.APPROVE)
                latest = wf_service.repository.get(record.workflow_id)
                assert latest is not None
                completed = wf_service.progress(
                    latest,
                    WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Done"),
                )
                assert completed.phase is WorkflowPhase.COMPLETE
                [done_ev] = wf_service.evidence(completed)
                assert done_ev["reason_code"] == "step_closed"
            else:
                requests.decide(r2.request_id, PERSON, AccessReviewChoice.DENY)
                latest = wf_service.repository.get(record.workflow_id)
                assert latest is not None
                with pytest.raises(WorkflowConflict, match="denied"):
                    wf_service.progress(
                        latest,
                        WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Should fail"),
                    )
                closed = wf_service.repository.get(record.workflow_id)
                assert closed is not None
                [closed_ev] = wf_service.evidence(closed)
                assert closed_ev["blocked_by_person"] is True
                assert closed_ev["state"] == WorkflowStepState.FAILED.value
                assert closed_ev["reason_code"] == "blocked_by_person"
                assert review_label(closed_ev) == "The person denied a request for this step"

                # A third request for the denied step is refused.
                with pytest.raises(HandDownRefused, match="denied"):
                    requests.submit(
                        requester=AgentPrincipal(
                            agent_id="worker-third",
                            agent_type="WebResearchAgent",
                            role=AGENT_ROLE_WORKER,
                            team_id=TEAM,
                            work_id=ctx_id,
                        ),
                        person=PERSON,
                        target=TARGET,
                        level=AccessLevel.WRITE,
                        lifetime=GrantLifetime.TASK,
                        reason="should be refused",
                        task_id=worker_task,
                    )
    finally:
        cedar.close()


def test_workflow_step_custody_move_batch_approvals_approve_and_deny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1: request_access_workflow_approvals step survives custody move, completes on approve+apply, closes on deny."""
    from strands.interrupt import InterruptException

    from custom_tools.providers import access_workflows as wf_tools
    from custom_tools.providers.changes import apply_change
    from tests.access_workflow_support import (
        OWNER,
        StagedChanges,
        ToolCall,
        make_agent,
        run_tool,
        use_signed_contexts,
        use_staged_changes,
    )

    use_signed_contexts(monkeypatch)
    specialists = StagedChanges("agent_definition", "specialist_move_")
    use_staged_changes(monkeypatch, specialists)
    access_runtime._runtime_access.cache_clear()
    try:
        for branch in ("approve", "deny"):
            sub_dir = tmp_path / branch
            sub_dir.mkdir()
            lead_old = make_agent(sub_dir, task_id=f"task-batch-{branch}")
            lead_old.id = f"lead-old-{branch}"
            access_runtime.register_task_access_cleanup(lead_old)

            proposal = {
                "title": "Add specialist",
                "goal": "Stage and approve a specialist",
                "target_agent_type": "TeamArchitect",
                "steps": [
                    {
                        "step_id": "specialist",
                        "title": "Add crawler specialist",
                        "reason": "Need specialist definition",
                        "kind": "capability",
                        "success_criterion": "Specialist saved",
                        "change_kinds": ["agent_definition"],
                    }
                ],
            }
            flow = run_tool(lead_old, wf_tools.submit_access_workflow, proposal, f"batch-{branch}")
            workflow_id = flow["workflow_id"]
            run_tool(
                lead_old,
                wf_tools.update_access_workflow,
                workflow_id,
                {"step_id": "specialist", "state": "running", "summary": "Staging"},
            )
            change_id = specialists.stage(f"crawler_{branch}")
            call_old = ToolCall(tool_use_id=f"tu-old-{branch}")
            with pytest.raises(InterruptException):
                run_tool(
                    lead_old,
                    wf_tools.request_access_workflow_approvals,
                    workflow_id,
                    [change_id],
                    "Create specialist",
                    call_old,
                )
            [r1_id] = call_old.reasons[0]["access_request_ids"]

            # Task moves to another lead holder: old holder withdraws R1 with custody-move reason.
            access_runtime._clean_up_released_task(lead_old, f"task-batch-{branch}", CUSTODY_MOVED_REASSIGNED)

            # New holder runs the same task and calls request_access_workflow_approvals again.
            signed = lead_old.task_manager.get_task_info(f"task-batch-{branch}").meta.gateway_context.task_context
            lead_new = make_agent(sub_dir, task_id=f"task-batch-{branch}", signed=signed)
            lead_new.id = f"lead-new-{branch}"
            call_new = ToolCall(tool_use_id=f"tu-new-{branch}")
            with pytest.raises(InterruptException):
                run_tool(
                    lead_new,
                    wf_tools.request_access_workflow_approvals,
                    workflow_id,
                    [change_id],
                    "Create specialist",
                    call_new,
                )
            [r2_id] = call_new.reasons[0]["access_request_ids"]
            assert r2_id != r1_id

            wf_svc = workflow_service_for(lead_new)
            record = wf_svc.repository.get(workflow_id)
            assert record is not None
            [ev] = wf_svc.evidence(record)
            assert ev["pending_request_ids"] == [r2_id]
            assert ev["unsuccessful_request_ids"] == []
            assert {item["request_id"]: item["outcome"] for item in ev["requests"]} == {
                r1_id: OUTCOME_TASK_MOVED,
                r2_id: "pending",
            }
            assert review_label(ev) == "Waiting for 1 decision(s); 0 of 1 approved"

            people_requests = access_runtime.runtime_requests(lead_new)
            if branch == "approve":
                people_requests.decide(r2_id, OWNER, AccessReviewChoice.APPROVE)
                # Approved change still cannot complete before apply_change runs.
                not_applied = run_tool(
                    lead_new,
                    wf_tools.update_access_workflow,
                    workflow_id,
                    {"step_id": "specialist", "state": "complete", "summary": "Too early"},
                )
                assert not_applied["status"] == "refused"
                assert "not applied yet" in not_applied["reason"]

                applied = run_tool(
                    lead_new,
                    apply_change,
                    change_id,
                    "Apply approved specialist",
                    ToolCall(f"tu-apply-{branch}", "apply_change"),
                )
                assert applied["status"] == "applied"

                done = run_tool(
                    lead_new,
                    wf_tools.update_access_workflow,
                    workflow_id,
                    {"step_id": "specialist", "state": "complete", "summary": "Applied"},
                )
                assert done["phase"] == "complete"
            else:
                people_requests.decide(r2_id, OWNER, AccessReviewChoice.DENY)
                call_new.response = {"status": "decided"}
                resumed = run_tool(
                    lead_new,
                    wf_tools.request_access_workflow_approvals,
                    workflow_id,
                    [change_id],
                    "Create specialist",
                    call_new,
                )
                assert resumed["results"][0]["status"] == "denied"
                closed = wf_svc.repository.get(workflow_id)
                assert closed is not None
                [closed_ev] = wf_svc.evidence(closed)
                assert closed_ev["blocked_by_person"] is True
                assert closed_ev["reason_code"] == "blocked_by_person"
    finally:
        access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
async def test_workflow_step_unreplaced_task_moved_unrelated_withdrawals_and_guards(tmp_path: Path) -> None:
    """A2: unreplaced move shows reason; unrelated withdrawals still block; cross-owner and refused guards hold."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON

    db_path = tmp_path / "wf_a2_cases.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    access_service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW)

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    try:
        # 1. Unreplaced task-moved withdrawal shows task_moved_to_another_agent, and completes if already held.
        worker1, tm1, tok1 = _make_agent(db_path, agent_id="worker-unreplaced", task_id="task-unreplaced")
        watcher1 = WorkflowRequestWatcher(lambda: wf_service, lambda: tok1.bound_to.id)
        reqs1 = AccessRequests(access_service, inbox=_NullInbox(), lead_agent_type="TeamArchitect", watcher=watcher1)
        rec1 = _publish_tool_workflow(
            wf_service, task_id="lead-unreplaced", context_id=tok1.bound_to.id, idempotency_key="unreplaced"
        )
        r1 = reqs1.submit(
            requester=AgentPrincipal(
                agent_id=worker1.id,
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok1.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="ask once",
            task_id="task-unreplaced",
        ).request
        assert r1 is not None
        coord1 = Protocol1CustodyCoordinator(
            agent_id=worker1.id, task_manager=tm1, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord1.handle_custody_moved(
                DecodedCustodyMoved(
                    task_id="task-unreplaced", custody_token=1, sequence=5, reason=CUSTODY_MOVED_REASSIGNED
                )
            )
            == "dropped"
        )
        latest1 = wf_service.repository.get(rec1.workflow_id)
        assert latest1 is not None
        [ev1] = wf_service.evidence(latest1)
        assert ev1["reason_code"] == "task_moved_to_another_agent"
        assert "moved to another agent" in ev1["explanation"]
        assert ev1["pending_request_ids"] == []
        assert ev1["unsuccessful_request_ids"] == []
        assert review_label(ev1) == "The task moved to another agent; waiting to see if the new agent asks again"

        # If the new holder already holds access and completes the step without asking again, it succeeds cleanly.
        done1 = wf_service.progress(
            latest1,
            WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Already held"),
        )
        [done_ev1] = wf_service.evidence(done1)
        assert done_ev1["reason_code"] == "step_closed"
        assert review_label(done_ev1) is None

        # 2. Unrelated withdrawals (cancelled, withdrawn, person-withdrawn) keep blocking even if R2 is approved.
        for kind, withdraw_action in (
            ("cancelled", CUSTODY_MOVED_CANCELLED),
            ("withdrawn", CUSTODY_MOVED_WITHDRAWN),
            ("person", None),
        ):
            tid = f"task-unrel-{kind}"
            w_agent, w_tm, w_tok = _make_agent(db_path, agent_id=f"worker-unrel-{kind}", task_id=tid)
            w_watcher = WorkflowRequestWatcher(lambda: wf_service, lambda _c=w_tok.bound_to.id: _c)
            w_reqs = AccessRequests(
                access_service, inbox=_NullInbox(), lead_agent_type="TeamArchitect", watcher=w_watcher
            )
            w_rec = _publish_tool_workflow(
                wf_service, task_id=f"lead-unrel-{kind}", context_id=w_tok.bound_to.id, idempotency_key=f"unrel-{kind}"
            )
            req_first = w_reqs.submit(
                requester=AgentPrincipal(
                    agent_id=w_agent.id,
                    agent_type="WebResearchAgent",
                    role=AGENT_ROLE_WORKER,
                    team_id=TEAM,
                    work_id=w_tok.bound_to.id,
                ),
                person=PERSON,
                target=TARGET,
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.TASK,
                reason=f"unrelated {kind}",
                task_id=tid,
            ).request
            assert req_first is not None
            if withdraw_action is not None:
                c = Protocol1CustodyCoordinator(
                    agent_id=w_agent.id, task_manager=w_tm, on_timeout_handback=_noop_handback, clock=lambda: NOW
                )
                assert (
                    await c.handle_custody_moved(
                        DecodedCustodyMoved(task_id=tid, custody_token=1, sequence=5, reason=withdraw_action)
                    )
                    == "dropped"
                )
            else:
                w_reqs.withdraw(req_first.request_id, why="Withdrawn by the person.")

            w_latest = wf_service.repository.get(w_rec.workflow_id)
            assert w_latest is not None
            [w_ev] = wf_service.evidence(w_latest)
            assert w_ev["requests"][0]["outcome"] == "withdrawn"
            assert w_ev["unsuccessful_request_ids"] == [req_first.request_id]
            assert w_ev["reason_code"] == "request_not_approved"
            assert review_label(w_ev) == "A request needs attention; check each request's outcome"
            with pytest.raises(WorkflowConflict, match="withdrawn"):
                wf_service.progress(
                    w_latest,
                    WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Blocked"),
                )

        # 3. Cross-owner custody-move withdrawal is treated as unavailable (still blocks).
        other_person = PersonPrincipal(person_id="usr_bob", team_id=TEAM, roles=("admin",))
        other_req = reqs1.submit(
            requester=AgentPrincipal(
                agent_id="worker-bob",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id="ctx-bob",
            ),
            person=other_person,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="bob request",
            task_id="task-bob",
        ).request
        assert other_req is not None
        reqs1.withdraw(other_req.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)
        tampered = done1.model_copy(
            update={
                "steps": (
                    done1.steps[0].model_copy(
                        update={"state": WorkflowStepState.WAITING, "request_ids": (other_req.request_id,)}
                    ),
                ),
                "phase": WorkflowPhase.WAITING,
            }
        )
        [tampered_ev] = wf_service.evidence(tampered)
        assert tampered_ev["requests"][0]["outcome"] == "unavailable"
        assert tampered_ev["unsuccessful_request_ids"] == [other_req.request_id]
        with pytest.raises(WorkflowConflict, match="unavailable"):
            wf_service.progress(
                tampered,
                WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Cross-owner blocked"),
            )

        # 4. A task_moved withdrawal after a REFUSED request does NOT replace the refusal.
        refused_req = reqs1.submit(
            requester=AgentPrincipal(
                agent_id="worker-ref",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id="ctx-ref",
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="refused request",
            task_id="task-ref",
        ).request
        assert refused_req is not None
        repo.finish_request(
            refused_req.model_copy(
                update={
                    "status": AccessRequestStatus.REFUSED,
                    "decision_note": "Target no longer exists",
                    "decided_at_utc": NOW,
                }
            )
        )
        ref_record = done1.model_copy(
            update={
                "steps": (
                    done1.steps[0].model_copy(
                        update={
                            "state": WorkflowStepState.WAITING,
                            "request_ids": (refused_req.request_id, r1.request_id),
                        }
                    ),
                ),
                "phase": WorkflowPhase.WAITING,
            }
        )
        [ref_ev] = wf_service.evidence(ref_record)
        assert ref_ev["unsuccessful_request_ids"] == [refused_req.request_id]
        assert ref_ev["reason_code"] == "request_not_approved"
        with pytest.raises(WorkflowConflict, match="apply_failed"):
            wf_service.progress(
                ref_record,
                WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Still refused"),
            )
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_same_type_fresh_delivery_confirm_does_not_steal_old_holders_request(tmp_path: Path) -> None:
    """C08: when same-type D confirms a fresh delivery before B releases, B's R1 stays owned by B and is withdrawn."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal

    db_path = tmp_path / "c08_fresh_delivery_no_steal.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    access_service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW)

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    try:
        task_id = "task-c08-same-type"
        worker_b, tm_b, token = _make_agent(
            db_path, agent_id="worker-b", agent_type="WebResearchAgent", task_id=task_id
        )
        ctx_id = token.bound_to.id
        watcher = WorkflowRequestWatcher(lambda: wf_service, lambda: ctx_id)
        requests = AccessRequests(
            access_service, inbox=_NullInbox(), lead_agent_type="TeamArchitect", watcher=watcher
        )
        record = _publish_tool_workflow(
            wf_service, task_id="task-lead-c08", context_id=ctx_id, idempotency_key="wf-c08"
        )

        # B holds the task and waits on R1 (linked to workflow step).
        r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-b",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=ctx_id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="B asks for publish",
            task_id=task_id,
        ).request
        assert r1 is not None

        # team_services reassigns the task to the WebResearchAgent pool. Same-type worker-d claims a
        # fresh delivery (awaiting_custody=True, no takeover, no ACCESS_REQUEST_BLOCKER) and receives
        # custody.confirmed BEFORE worker-b has processed its custody.moved 'reassigned'.
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-d")
        worker_d, tm_d, _ = _make_agent(
            db_path,
            agent_id="worker-d",
            agent_type="WebResearchAgent",
            task_id=task_id,
            awaiting_custody=True,
        )
        coord_d = Protocol1CustodyCoordinator(
            agent_id=worker_d.id,
            task_manager=tm_d,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        confirmed = await coord_d.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id=task_id,
                custody_token=2,
                sequence=2,
                reason="claimed",
                custody_window={"renewed_by": "host_record", "seconds": 300},
                authority_token=None,
                authority_token_record=None,
                authority_person_ref=None,
                authority_root_task_id=None,
                access_list=None,
            ),
            SimpleNamespace(authority=None),
            host_connection_class="connected",
        )
        assert confirmed == "confirmed"

        # D's fresh delivery must NOT steal R1 from B.
        after_confirm = repo.get_request(r1.request_id)
        assert after_confirm is not None
        assert after_confirm.status is AccessRequestStatus.WAITING
        assert after_confirm.requester_agent_id == "worker-b"

        # Now B processes custody.moved 'reassigned': R1 ends WITHDRAWN with CUSTODY_MOVE_WITHDRAWAL_REASON.
        coord_b = Protocol1CustodyCoordinator(
            agent_id=worker_b.id,
            task_manager=tm_b,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        dropped = await coord_b.handle_custody_moved(
            DecodedCustodyMoved(
                task_id=task_id,
                custody_token=1,
                sequence=3,
                reason=CUSTODY_MOVED_REASSIGNED,
            )
        )
        assert dropped == "dropped"

        after_release = repo.get_request(r1.request_id)
        assert after_release is not None
        assert after_release.status is AccessRequestStatus.WITHDRAWN
        assert after_release.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert after_release.requester_agent_id == "worker-b"
        assert is_custody_move_withdrawal(after_release) is True

        # D asks again (R2): step lists R2 only as live and completes once R2 is approved.
        r2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-d",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=ctx_id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="D asks for publish",
            task_id=task_id,
        ).request
        assert r2 is not None
        reloaded = wf_service.repository.get(record.workflow_id)
        assert reloaded is not None
        [ev] = wf_service.evidence(reloaded)
        assert [r["request_id"] for r in ev["requests"] if r["outcome"] == "pending"] == [r2.request_id]
        assert review_label(ev) == "Waiting for 1 decision(s); 0 of 1 approved"

        requests.decide(r2.request_id, PERSON, AccessReviewChoice.APPROVE)
        done = wf_service.progress(
            wf_service.repository.get(record.workflow_id) or reloaded,
            WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Published by D"),
        )
        assert done.step("publish").state is WorkflowStepState.COMPLETE
    finally:
        cedar.close()


def test_set_up_tools_custody_move_through_custody_operations_and_reattach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C03 & A1: gateway custody.decide on a TeamLead task emits custody.moved 'reassigned'; new lead's set_up_tools re-attaches."""
    import asyncio
    import json

    from strands.interrupt import InterruptException

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_tools.providers.tool_setup import set_up_tools
    from tests.access_workflow_support import TEAM as WF_TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.test_step7b_team_services_withdrawal_and_custody_decide import (
        TEAM as P1_TEAM,
        _FakeClock,
        _make_full_trust_env,
        command_token,
        root_task_token,
    )
    from tests.tool_setup_run_support import OWNER, broker_states, decide, lead_agent, pause_turn, the_run

    # Part 1 (C03 proof): real CustodyOperations.handle emits custody.moved 'reassigned' (notify_released=True)
    # when the gateway reassigns a TeamArchitect task to the TeamArchitect pool.
    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "p1_custody_ops", clock)

    async def _run_all() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )
        auth = root_task_token(
            env["ts_id"],
            team=P1_TEAM,
            root_task_id="task_setup_move",
            request_id="req_setup_move",
            person_ref=env["alice_ref"],
            issued=clock.now,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["gw_id"],
                kind="task.request",
                body={
                    "task_id": "task_setup_move",
                    "target": {"kind": "pool", "id": "TeamArchitect"},
                    "work": {
                        "origin": "person_request",
                        "root_task_id": "task_setup_move",
                        "reply_to": {"target": "edge", "id": "gateway-1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Set up GitHub and list repos",
                },
                authority=auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.claimed",
                body={"claim_id": "clm_lead_1", "task_id": "task_setup_move", "recovered": False},
                agent="lead_1",
                session="s-lead-1",
            )
        )
        env["js"].published.clear()
        cmd_tok = command_token(
            env["gw_id"], team=P1_TEAM, person_ref=env["alice_ref"], command_id="dec_move_lead", issued=clock.now
        )
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["gw_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_move_lead",
                    "task_id": "task_setup_move",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "pool", "pool": "TeamArchitect"}},
                    "override": {"warning_shown": "both_holders_may_act"},
                },
                authority=cmd_tok,
            )
        )
        assert reply["outcome"] == "ok"
        moved_frames = [
            json.loads(data.decode("utf-8"))
            for _, data, _ in env["js"].published
            if json.loads(data.decode("utf-8"))["kind"] == "custody.moved"
        ]
        assert len(moved_frames) == 1
        assert moved_frames[0]["audience"]["id"] == "lead_1"
        assert moved_frames[0]["body"]["reason"] == CUSTODY_MOVED_REASSIGNED

        # Part 2 (A1 set_up_tools approve, deny, and single-remaining-piece re-attachment):
        use_signed_contexts(monkeypatch)
        access_runtime._runtime_access.cache_clear()
        github = "cli:github"
        signed_out = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
        signed_in = {"sign_in": {"state": "ready", "account": "alice"}, "team_sign_in_app": "not_needed"}

        async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
            return True

        def _make_lead(root_dir: Path, *, agent_id: str, task_id: str) -> Any:
            lead = lead_agent(root_dir, task_id=task_id)
            old_info = lead.task_manager.get_task_info(task_id)
            assert old_info is not None
            tm = TaskManager(db_path=str(root_dir / "manager.db"))
            tm.set_owner_identity(agent_id, "TeamArchitect", WF_TEAM, "TeamArchitect")
            tm.add_task(
                old_info.task,
                old_info.header,
                old_info.meta,
                owner_person_id=OWNER.person_id,
                protocol1_custody=True,
                protocol1_root_task_id=task_id,
                protocol1_origin="person_request",
                awaiting_custody=False,
                custody_token=1,
                custody_sequence=1,
            )
            lead.id = agent_id
            lead.task_manager = tm
            access_runtime.register_task_access_cleanup(lead)
            return lead

        try:
            for branch in ("approve", "deny", "single_piece"):
                case_dir = tmp_path / f"setup_{branch}"
                case_dir.mkdir()
                task_id = f"task-setup-{branch}"
                lead1 = _make_lead(case_dir, agent_id=f"lead-1-{branch}", task_id=task_id)

                broker_states(monkeypatch, {github: signed_out})
                tc1 = ToolCall(f"tu-lead1-{branch}", "set_up_tools")
                with pytest.raises(InterruptException) as raised1:
                    run_tool(lead1, set_up_tools, [github], tc1, purpose="list repos")
                await pause_turn(lead1, raised1.value.interrupt, task_id=task_id)

                run1 = the_run(lead1, task_id=task_id)
                assert run1.workflow_id is not None
                wf_id = run1.workflow_id
                wf_svc = workflow_service_for(lead1)
                r1_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
                assert r1_id is not None

                # Real Protocol1CustodyCoordinator receives custody.moved 'reassigned' -> withdraws R1.
                coord1 = Protocol1CustodyCoordinator(
                    agent_id=lead1.id,
                    task_manager=lead1.task_manager,
                    on_timeout_handback=_noop_handback,
                    clock=lambda: NOW,
                )
                assert (
                    await coord1.handle_custody_moved(
                        DecodedCustodyMoved(
                            task_id=task_id, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED
                        )
                    )
                    == "dropped"
                )
                r1_stored = access_runtime.runtime_access(lead1).service.store.get_request(r1_id)
                assert r1_stored is not None
                assert r1_stored.status is AccessRequestStatus.WITHDRAWN
                assert r1_stored.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON

                # New lead receives fresh delivery and calls set_up_tools with a NEW toolUseId.
                if branch == "single_piece":
                    # Sign-in finished before the move -> only 1 access piece remains (needs_workflow=False).
                    broker_states(monkeypatch, {github: signed_in})
                lead2 = _make_lead(case_dir, agent_id=f"lead-2-{branch}", task_id=task_id)
                tc2 = ToolCall(f"tu-lead2-{branch}", "set_up_tools")
                with pytest.raises(InterruptException) as raised2:
                    run_tool(lead2, set_up_tools, [github], tc2, purpose="list repos")
                await pause_turn(lead2, raised2.value.interrupt, task_id=task_id)

                runs = [
                    r
                    for r in tool_setup_run_runtime.run_repository(lead2).for_task(team_id=WF_TEAM, task_id=task_id)
                    if r.run_id != run1.run_id
                ]
                assert len(runs) == 1
                run2 = runs[0]
                assert run2.workflow_id == wf_id
                access_piece2 = next(p for p in run2.pieces if p.kind == PIECE_ACCESS)
                assert access_piece2.workflow_step_id == "access_github"
                r2_id = access_piece2.request_id
                assert r2_id is not None and r2_id != r1_id

                # Step lists R2 only as live; R1 is non-live task_moved.
                wf_before = wf_svc.repository.get(wf_id)
                assert wf_before is not None
                ev_before = next(s for s in wf_svc.evidence(wf_before) if s["step_id"] == "access_github")
                assert [r["request_id"] for r in ev_before["requests"] if r["outcome"] == "pending"] == [r2_id]
                assert [r["request_id"] for r in ev_before["requests"] if r["outcome"] == OUTCOME_TASK_MOVED] == [r1_id]
                assert review_label(ev_before) == "Waiting for 1 decision(s); 0 of 1 approved"

                if branch in ("approve", "single_piece"):
                    await decide(lead2, r2_id, AccessReviewChoice.APPROVE, person=OWNER)
                    wf_after = wf_svc.repository.get(wf_id)
                    assert wf_after is not None
                    assert wf_after.step("access_github").state is WorkflowStepState.COMPLETE
                    assert wf_after.step("access_github").blocked_by_person is False
                else:
                    await decide(lead2, r2_id, AccessReviewChoice.DENY, person=OWNER)
                    wf_after = wf_svc.repository.get(wf_id)
                    assert wf_after is not None
                    assert wf_after.step("access_github").blocked_by_person is True

            # Guard: a manual kind="work" workflow step named access_github is never auto-attached/completed.
            manual_dir = tmp_path / "setup_manual_work"
            manual_dir.mkdir()
            manual_lead = lead_agent(manual_dir, task_id="task-manual-work")
            manual_wf_svc = workflow_service_for(manual_lead)
            manual_record = manual_wf_svc.submit(
                WorkflowProposalV2(
                    title="Manual work workflow",
                    goal="Do manual work",
                    target_agent_type="TeamArchitect",
                    steps=(
                        WorkflowStepProposalV2(
                            step_id="access_github",
                            title="Do GitHub work",
                            reason="Needs github",
                            kind="work",
                            success_criterion="Work done",
                            tool_access=(WorkflowToolAccessV2(tool_id=github, level=AccessLevel.READ),),
                        ),
                    ),
                ),
                requester=WorkflowRequester(
                    agent_id=manual_lead.id,
                    agent_type="TeamArchitect",
                    team_id=WF_TEAM,
                    person_id=OWNER.person_id,
                    context_id=access_runtime.verified_context_id(manual_lead),
                ),
                task_id="task-manual-work",
                idempotency_key="wf-manual-work",
                catalog=load_catalog(None),
            )
            broker_states(monkeypatch, {github: signed_in})
            tc_manual = ToolCall("tu-manual-work", "set_up_tools")
            with pytest.raises(InterruptException):
                run_tool(manual_lead, set_up_tools, [github], tc_manual, purpose="list repos")
            manual_run = the_run(manual_lead, task_id="task-manual-work")
            assert manual_run.workflow_id == manual_record.workflow_id
            assert next(p for p in manual_run.pieces if p.kind == PIECE_ACCESS).workflow_step_id is None
        finally:
            access_runtime._runtime_access.cache_clear()

    asyncio.run(_run_all())
