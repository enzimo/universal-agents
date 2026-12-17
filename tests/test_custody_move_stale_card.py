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

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import AGENT_ROLE_WORKER, AgentPrincipal, PersonPrincipal
from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, AccessRequests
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
from custom_messages.records.tool_setup_runs import (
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
from storage.access_repository import AccessRepository, AccessStoreConflict
from storage.access_workflow_repository import AccessWorkflowRepository, WorkflowConflict
from storage.config import resolve_storage_settings
from storage.team_custody_repository import TeamCustodyRepository
from tests.custody_access_support import make_custody_agent, seed_custody_row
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
    return make_custody_agent(
        db_path,
        agent_id=agent_id,
        team_id=TEAM,
        person_id=PERSON.person_id,
        roles=("admin",),
        cedar_binary=BINARY,
        agent_type=agent_type,
        lead=lead,
        task_id=task_id,
        awaiting_custody=awaiting_custody,
        problem_statement="test",
        logger_name="test.custody_move",
    )


def _seed_claimed_custody(
    custody_repo: TeamCustodyRepository,
    *,
    task_id: str,
    holder_agent_id: str,
    agent_type: str = "WebResearchAgent",
) -> None:
    seed_custody_row(
        custody_repo,
        team_id=TEAM,
        person_id=PERSON.person_id,
        now=NOW,
        task_id=task_id,
        holder_agent_id=holder_agent_id,
        agent_type=agent_type,
    )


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


def test_rebind_requests_moves_unapplied_skips_withdrawn_applied_and_wrong_task(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1 & F13: rebind_requests moves unapplied non-WITHDRAWN rows for task_id, skips WITHDRAWN, applied, and other tasks."""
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
        r_withdrawn = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="withdraw",
            task_id="task-same",
            tool_use_id="tu-withdrawn-1",
        ).request
        assert r_withdrawn is not None
        requests.withdraw(r_withdrawn.request_id, why="The task ended (cancelled) first.")
        r_denied = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="deny",
            task_id="task-same",
            tool_use_id="tu-denied-1",
        ).request
        assert r_denied is not None
        requests.decide(r_denied.request_id, PERSON, AccessReviewChoice.DENY)
        r_wait = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="wait",
            task_id="task-same",
            tool_use_id="tu-wait-1",
        ).request
        r_granted = requests.submit(
            requester=principal,
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="grant",
            task_id="task-same",
            tool_use_id="tu-granted-1",
        ).request
        r_applied = requests.submit(
            requester=principal,
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="applied",
            task_id="task-same",
            tool_use_id="tu-applied-1",
        ).request
        r_other_task = requests.submit(
            requester=principal,
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="other task",
            task_id="task-other",
            tool_use_id="tu-other-1",
        ).request
        assert r_wait and r_granted and r_applied and r_denied and r_withdrawn and r_other_task
        requests.decide(r_granted.request_id, PERSON, AccessReviewChoice.APPROVE)
        requests.decide(r_applied.request_id, PERSON, AccessReviewChoice.APPROVE)
        repo.claim_change(r_applied.request_id, at=NOW)

        with caplog.at_level(logging.WARNING):
            moved = repo.rebind_requests(
                TEAM,
                [
                    r_wait.request_id,
                    r_granted.request_id,
                    r_applied.request_id,
                    r_denied.request_id,
                    r_withdrawn.request_id,
                    r_other_task.request_id,
                ],
                agent_type="WebResearchAgent",
                to_agent_id="worker-new",
                task_id="task-same",
            )
        assert moved == [r_wait.request_id, r_granted.request_id, r_denied.request_id]
        assert any(
            "event=access_request_rebind_task_mismatch" in rec.getMessage() and r_other_task.request_id in rec.getMessage()
            for rec in caplog.records
        )

        for moved_id in (r_wait.request_id, r_granted.request_id, r_denied.request_id):
            reloaded = repo.get_request(moved_id)
            assert reloaded is not None and reloaded.requester_agent_id == "worker-new"
        for kept_id in (r_applied.request_id, r_withdrawn.request_id, r_other_task.request_id):
            reloaded = repo.get_request(kept_id)
            assert reloaded is not None and reloaded.requester_agent_id == "worker-old"

        # tool_use_key moved to worker-new for rebound requests
        found = repo.request_for_tool_use(
            team_id=TEAM, agent_id="worker-new", task_id="task-same", tool_use_id="tu-wait-1"
        )
        assert found is not None and found.request_id == r_wait.request_id
        assert (
            repo.request_for_tool_use(
                team_id=TEAM, agent_id="worker-old", task_id="task-same", tool_use_id="tu-wait-1"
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
            repo.rebind_requests(
                TEAM,
                [req.request_id],
                agent_type="WebResearchAgent",
                to_agent_id="worker-new",
                task_id="task-guard",
            )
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
            repo.rebind_requests(
                team_id,
                [req.request_id],
                agent_type="WebResearchAgent",
                to_agent_id="worker-new",
                task_id=task_id,
            )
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
    custody_repo.record_service_task_stop(team_id=TEAM, task_id="task-stop", stop_id="stop_task_stop", now=NOW + timedelta(seconds=2))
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
        assert after is not None
        assert after.status is AccessRequestStatus.WAITING
        assert after.requester_agent_id == "worker-new"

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
        assert after2 is not None
        assert after2.status is AccessRequestStatus.WAITING
        assert after2.requester_agent_id == "worker-prior"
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
    """F2 & F3: departing holder B never withdraws another holder's requests; verified current holder C withdraws stale predecessor R1 on confirm."""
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
        agent_c, tm_c, _ = _make_agent(
            db_path,
            agent_id="coder-c",
            agent_type="CoderAgent",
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

        # Custody already belongs to coder-c (different type).
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="coder-c", agent_type="CoderAgent")

        async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
            return True

        coord_b = Protocol1CustodyCoordinator(
            agent_id=agent_b.id,
            task_manager=tm_b,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        # B sees confirm (not holder -> does not steal R1), then moved 'reassigned' (does not withdraw A's R1).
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
        # Verified current holder coder-c confirms custody -> withdraws predecessor A's R1 as task_moved.
        coord_c = Protocol1CustodyCoordinator(
            agent_id=agent_c.id,
            task_manager=tm_c,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        assert (
            await coord_c.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_id,
                    custody_token=3,
                    sequence=4,
                    reason="reassigned",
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


@pytest.mark.asyncio
async def test_workflow_step_custody_move_batch_approvals_approve_and_deny(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 & F14: request_access_workflow_approvals step survives custody.moved through Protocol1CustodyCoordinator, completes on approve+apply, closes on deny."""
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

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    use_signed_contexts(monkeypatch)
    specialists = StagedChanges("agent_definition", "specialist_move_")
    use_staged_changes(monkeypatch, specialists)
    access_runtime._runtime_access.cache_clear()
    try:
        for branch in ("approve", "deny"):
            sub_dir = tmp_path / branch
            sub_dir.mkdir()
            task_id = f"task-batch-{branch}"
            lead_old = make_agent(sub_dir, task_id=task_id)
            lead_old.id = f"lead-old-{branch}"
            info_old = lead_old.task_manager.get_task_info(task_id)
            assert info_old is not None
            info_old.protocol1_custody = True
            info_old.awaiting_custody = False
            info_old.custody_token = 1
            info_old.custody_sequence = 1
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
            signed = info_old.meta.gateway_context.task_context

            # F14: Drive the custody move through real Protocol1CustodyCoordinator.handle_custody_moved.
            coord_old = Protocol1CustodyCoordinator(
                agent_id=lead_old.id,
                task_manager=lead_old.task_manager,
                on_timeout_handback=_noop_handback,
                clock=lambda: NOW,
            )
            assert (
                await coord_old.handle_custody_moved(
                    DecodedCustodyMoved(
                        task_id=task_id, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED
                    )
                )
                == "dropped"
            )

            # New holder runs the same task and calls request_access_workflow_approvals again.
            lead_new = make_agent(sub_dir, task_id=task_id, signed=signed)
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
                assert "applied" in not_applied["reason"]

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

        # F8: Completing a step whose only request is task_moved (no approval) is refused.
        with pytest.raises(WorkflowConflict, match="no approved replacement"):
            wf_service.progress(
                latest1,
                WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="Unapproved"),
            )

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
        tampered = latest1.model_copy(
            update={
                "steps": (
                    latest1.steps[0].model_copy(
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
        ref_record = latest1.model_copy(
            update={
                "steps": (
                    latest1.steps[0].model_copy(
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

        # C08 & F3: D's fresh delivery must NOT steal/rebind R1 to D; because team_services_task_custody
        # authoritatively names D as holder and D has no adopted blocker for R1, D withdraws stale R1 as task_moved.
        after_confirm = repo.get_request(r1.request_id)
        assert after_confirm is not None
        assert after_confirm.requester_agent_id == "worker-b"
        assert after_confirm.status is AccessRequestStatus.WITHDRAWN
        assert after_confirm.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert is_custody_move_withdrawal(after_confirm) is True

        # Now B processes custody.moved 'reassigned': cleanly drops the task without touching anything else.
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
    """C03, A1, F11, F14: real CustodyOperations custody.moved wire frame decoded and delivered to coordinator; set_up_tools re-attaches without duplicate announcement."""
    import asyncio
    import json

    from strands.interrupt import InterruptException

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.protocol1_delegation import decode_custody_moved
    from custom_tools.providers.tool_setup import set_up_tools
    from custom_messages.wire.frame import Receiver, verify_frame
    from tests.access_workflow_support import TEAM as WF_TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.test_step7b_team_services_withdrawal_and_custody_decide import (
        INSTALLATION as P1_INSTALLATION,
        TEAM as P1_TEAM,
        _FakeClock,
        _make_full_trust_env,
        command_token,
        root_task_token,
    )
    from tests.tool_setup_run_support import OWNER, broker_states, decide, lead_agent, pause_turn, the_run

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "p1_custody_ops", clock)

    async def _run_all() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )

        use_signed_contexts(monkeypatch)
        access_runtime._runtime_access.cache_clear()
        github = "cli:github"
        signed_out = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
        signed_in = {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}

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
            for idx, branch in enumerate(("approve", "deny", "single_piece"), start=1):
                case_dir = tmp_path / f"setup_{branch}"
                case_dir.mkdir()
                task_id = f"task_setup_{branch}"
                lead1 = _make_lead(case_dir, agent_id="lead_1", task_id=task_id)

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

                # F14: Real CustodyOperations.handle emits a signed custody.moved 'reassigned' wire frame
                # for this exact task_id and lead_1; verify, decode via decode_custody_moved, and deliver it.
                auth = root_task_token(
                    env["ts_id"],
                    team=P1_TEAM,
                    root_task_id=task_id,
                    request_id=f"req_setup_{branch}",
                    person_ref=env["alice_ref"],
                    issued=clock.now,
                )
                await env["work_inbox"].handle_delivery(
                    env["verify_to_team_work"](
                        env["gw_id"],
                        kind="task.request",
                        body={
                            "task_id": task_id,
                            "target": {"kind": "pool", "id": "TeamArchitect"},
                            "work": {
                                "origin": "person_request",
                                "root_task_id": task_id,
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
                        body={"claim_id": f"clm_lead_{idx}", "task_id": task_id, "recovered": False},
                        agent="lead_1",
                        session="s-lead-1",
                    )
                )
                env["js"].published.clear()
                cmd_tok = command_token(
                    env["gw_id"],
                    team=P1_TEAM,
                    person_ref=env["alice_ref"],
                    command_id=f"dec_move_lead_{idx}",
                    issued=clock.now,
                )
                reply = await env["custody_ops"].handle(
                    env["verify_svc_team_frame"](
                        env["gw_id"],
                        kind="custody.decide",
                        body={
                            "request_id": f"dec_move_lead_{idx}",
                            "task_id": task_id,
                            "seen_custody_token": 1,
                            "decision": {"type": "reassign", "to": {"target": "pool", "pool": "TeamArchitect"}},
                            "override": {"warning_shown": "both_holders_may_act"},
                        },
                        authority=cmd_tok,
                    )
                )
                assert reply["outcome"] == "ok"
                published_moved = [
                    (subj, raw)
                    for subj, raw, _ in env["js"].published
                    if json.loads(raw.decode("utf-8"))["kind"] == "custody.moved"
                ]
                assert len(published_moved) == 1
                moved_subject, moved_raw = published_moved[0]
                verified_moved = verify_frame(
                    moved_raw,
                    arrived_on=moved_subject,
                    receiver=Receiver(P1_INSTALLATION, P1_TEAM, "agent", "lead_1", env["lead_id"].runtime),
                    trust=env["store"],
                    now=clock.now,
                    replay=lambda _k: None,
                    stored_at=clock.now,
                )
                decoded_moved = decode_custody_moved(verified_moved)
                assert decoded_moved.task_id == task_id
                assert decoded_moved.reason == CUSTODY_MOVED_REASSIGNED

                coord1 = Protocol1CustodyCoordinator(
                    agent_id=lead1.id,
                    task_manager=lead1.task_manager,
                    on_timeout_handback=_noop_handback,
                    clock=lambda: NOW,
                )
                assert await coord1.handle_custody_moved(decoded_moved) == "dropped"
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
                # F11: single-piece re-attached run has 1 piece and marks workflow_announced=True
                # so chat does not repeat the workflow notice.
                if branch == "single_piece":
                    assert len(run2.pieces) == 1
                    assert run2.workflow_announced is True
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

            # Guard (F11): a single-piece run whose piece matches no capability step (manual kind="work" step)
            # stays unattached (workflow_id is None) and never auto-completes the manual step or sends a workflow notice.
            manual_dir = tmp_path / "setup_manual_work"
            manual_dir.mkdir()
            manual_lead = lead_agent(manual_dir, task_id="task-manual-work")
            manual_wf_svc = workflow_service_for(manual_lead)
            manual_wf_svc.submit(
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
            assert len(manual_run.pieces) == 1
            assert manual_run.workflow_id is None
            assert next(p for p in manual_run.pieces if p.kind == PIECE_ACCESS).workflow_step_id is None
        finally:
            access_runtime._runtime_access.cache_clear()

    asyncio.run(_run_all())


# ---------------------------------------------------------------------------
# Project-review fix-round regression tests (F1-F14)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f1_change_approved_or_denied_during_restart_rebinds_and_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: a change approved (or denied) while TeamLead restarted rebinds on confirm so apply_change finds it."""
    from unittest.mock import AsyncMock

    from strands.interrupt import InterruptException

    from access_control.inbox import StoredAccessInbox
    from custom_agents import access_request_runtime, task_steering_runtime
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_tools.providers import access_workflows as wf_tools
    from custom_tools.providers.changes import apply_change
    from tests.access_workflow_support import (
        OWNER,
        TEAM as WF_TEAM,
        StagedChanges,
        ToolCall,
        make_agent,
        proposal,
        run_tool,
        use_signed_contexts,
        use_staged_changes,
    )
    from tests.task_work_support import bind_turn

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    use_signed_contexts(monkeypatch)
    specialists = StagedChanges("agent_definition", "specialist_f1_")
    restarts = StagedChanges("runtime_restart", "runtime_restart_f1_")
    use_staged_changes(monkeypatch, specialists, restarts)
    access_runtime._runtime_access.cache_clear()
    try:
        for branch in ("approve", "deny"):
            sub_dir = tmp_path / branch
            sub_dir.mkdir()
            lead1 = make_agent(sub_dir)
            lead1.id = f"teamlead-1-{branch}"
            lead1.mid_turn_steering = {}
            lead1._agent_id_by_name = {}
            lead1.named_agent_type_queue_map = {}
            lead1._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
            lead1.team_comms = SimpleNamespace(send_message=AsyncMock())

            flow = run_tool(lead1, wf_tools.submit_access_workflow, proposal(), f"f1-{branch}")
            wf_id = flow["workflow_id"]
            run_tool(
                lead1,
                wf_tools.update_access_workflow,
                wf_id,
                {"step_id": "account", "state": "complete", "summary": "ok"},
            )
            run_tool(
                lead1,
                wf_tools.update_access_workflow,
                wf_id,
                {"step_id": "specialist", "state": "running", "summary": "ok"},
            )

            change_id = specialists.stage(f"crawler_{branch}")
            call1 = ToolCall(f"tu-batch-{branch}", "request_access_workflow_approvals")
            with pytest.raises(InterruptException) as raised:
                run_tool(
                    lead1,
                    wf_tools.request_access_workflow_approvals,
                    wf_id,
                    [change_id],
                    "Create crawler",
                    call1,
                )
            interrupt1 = raised.value.interrupt
            info1 = lead1.task_manager.get_task_info("task-lead")
            assert info1 is not None
            bind_turn("task-lead")
            await task_steering_runtime.send_interrupt_request_for_result(
                lead1,
                result=SimpleNamespace(interrupts=[interrupt1]),
                task=info1.task,
                msg_header=info1.header,
                msg_meta=info1.meta,
                invoke_kwargs={},
                callback_handler=lambda **_: None,
                full_prompt="",
            )
            [r1_id] = call1.reasons[0]["access_request_ids"]

            # Person decides R1 while TeamLead-1 is down (before TeamLead-2 confirms/rebinds).
            service = access_runtime.runtime_access(lead1).service
            people = AccessRequests(
                service=service, inbox=StoredAccessInbox(service.store), lead_agent_type="TeamArchitect"
            )
            choice = AccessReviewChoice.APPROVE if branch == "approve" else AccessReviewChoice.DENY
            people.decide(r1_id, OWNER, choice)

            # TeamLead-2 adopts task-lead with ACCESS_REQUEST_BLOCKER([r1_id]) and confirms custody.
            lead2 = make_agent(sub_dir)
            lead2.id = f"teamlead-2-{branch}"
            lead2.mid_turn_steering = {}
            lead2._agent_id_by_name = {}
            lead2.named_agent_type_queue_map = {}
            lead2._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
            lead2.team_comms = SimpleNamespace(send_message=AsyncMock())
            access_runtime.register_task_access_cleanup(lead2)

            info2 = lead2.task_manager.get_task_info("task-lead")
            assert info2 is not None
            info2.protocol1_custody = True
            info2.awaiting_custody = True
            info2.custody_sequence = 1
            info2.meta.gateway_context = GatewayContext(
                task_context=info2.meta.gateway_context.task_context,
                session_key="s-owner",
            )
            record_human_interaction_blocker(
                lead2.task_manager,
                "task-lead",
                {
                    "kind": ACCESS_REQUEST_BLOCKER,
                    "interrupt_id": interrupt1.id,
                    "access_request_id": r1_id,
                    "access_request_ids": [r1_id],
                },
            )
            custody_repo = TeamCustodyRepository(lead2.task_manager.storage_settings)
            _seed_claimed_custody(
                custody_repo,
                task_id="task-lead",
                holder_agent_id=lead2.id,
                agent_type="TeamArchitect",
            )
            with custody_repo._connect() as conn:
                conn.begin_write()
                conn.execute(
                    "UPDATE team_services_task_custody SET team_id=? WHERE team_id=? AND task_id=?",
                    (WF_TEAM, TEAM, "task-lead"),
                )
                conn.commit()

            coord2 = Protocol1CustodyCoordinator(
                agent_id=lead2.id,
                task_manager=lead2.task_manager,
                on_timeout_handback=_noop_handback,
                clock=lambda: NOW,
            )
            assert (
                await coord2.handle_custody_confirmed(
                    DecodedCustodyConfirmed(
                        task_id="task-lead",
                        custody_token=2,
                        sequence=2,
                        reason="reassigned",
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
            r1_after_confirm = service.store.get_request(r1_id)
            assert r1_after_confirm is not None
            assert r1_after_confirm.requester_agent_id == lead2.id

            await access_request_runtime.resume_decided_access_waits(lead2, now=999.0)

            apply_res = run_tool(
                lead2,
                apply_change,
                change_id,
                "Apply crawler",
                ToolCall(f"tu-apply-{branch}", "apply_change"),
            )
            wf_svc = workflow_service_for(lead2)
            wf_now = wf_svc.repository.get(wf_id)
            assert wf_now is not None
            assert list(wf_now.step("specialist").request_ids) == [r1_id]
            if branch == "approve":
                assert apply_res["status"] == "applied"
                done = wf_svc.progress(
                    wf_now,
                    WorkflowProgressV2(step_id="specialist", state=WorkflowStepState.COMPLETE, summary="Applied"),
                )
                assert done.step("specialist").state is WorkflowStepState.COMPLETE
            else:
                assert apply_res["status"] == "denied"
    finally:
        access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
async def test_f2_delayed_reassigned_from_former_holder_never_touches_successors_requests(
    tmp_path: Path,
) -> None:
    """F2: delayed custody.moved(reassigned) at former holder A never withdraws B's request on cancel or takeover."""
    from access_control.requests import is_custody_move_withdrawal
    from storage.team_custody_repository import STATE_CANCELLED

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    db_path = tmp_path / "f2_delayed.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    repo, requests, cedar = _make_requests(db_path)
    try:
        # Case A (FA-2a): A -> B, B submits R2, task cancelled; delayed custody.moved(reassigned) hits A before B's cancelled.
        task_a = "task-f2a"
        agent_a, tm_a, token_a = _make_agent(db_path, agent_id="worker-a", task_id=task_a)
        agent_b, tm_b, _ = _make_agent(db_path, agent_id="worker-b", task_id=task_a)
        r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-a",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_a.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="A asks",
            task_id=task_a,
        ).request
        r2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-b",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_a.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="B asks",
            task_id=task_a,
        ).request
        assert r1 is not None and r2 is not None
        _seed_claimed_custody(custody_repo, task_id=task_a, holder_agent_id="worker-b")
        with custody_repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                "UPDATE team_services_task_custody SET state=?, holder_agent_id=NULL, prior_holder_agent_id=?, "
                "stop_requested_at=? WHERE team_id=? AND task_id=?",
                (STATE_CANCELLED, "worker-b", NOW.isoformat(), TEAM, task_a),
            )
            conn.commit()

        coord_a = Protocol1CustodyCoordinator(
            agent_id=agent_a.id, task_manager=tm_a, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord_a.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_a, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED)
            )
            == "dropped"
        )
        # B's R2 must STILL be WAITING after A's delayed release!
        r2_mid = repo.get_request(r2.request_id)
        assert r2_mid is not None and r2_mid.status is AccessRequestStatus.WAITING

        # Then B processes custody.moved(cancelled) -> withdraws R2 as blocking task-ended (NOT task_moved).
        coord_b = Protocol1CustodyCoordinator(
            agent_id=agent_b.id, task_manager=tm_b, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord_b.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_a, custody_token=2, sequence=3, reason=CUSTODY_MOVED_CANCELLED)
            )
            == "dropped"
        )
        r2_after = repo.get_request(r2.request_id)
        assert r2_after is not None and r2_after.status is AccessRequestStatus.WITHDRAWN
        assert is_custody_move_withdrawal(r2_after) is False
        assert "cancelled" in (r2_after.decision_note or "")

        # Case B (FA-2b): A -> B -> C adopting B's R2; delayed custody.moved(reassigned) on A arrives before C confirms.
        task_b = "task-f2b"
        agent_a2, tm_a2, token_b = _make_agent(db_path, agent_id="worker-a2", task_id=task_b)
        agent_c2, tm_c2, _ = _make_agent(
            db_path, agent_id="worker-c2", task_id=task_b, awaiting_custody=True
        )
        r_a2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-a2",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_b.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="A2 asks",
            task_id=task_b,
        ).request
        r_b2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-b2",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_b.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="B2 asks",
            task_id=task_b,
        ).request
        assert r_a2 is not None and r_b2 is not None
        record_human_interaction_blocker(
            tm_c2,
            task_b,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": r_b2.request_id,
                "access_request_ids": [r_b2.request_id],
            },
        )
        _seed_claimed_custody(custody_repo, task_id=task_b, holder_agent_id="worker-c2")

        coord_a2 = Protocol1CustodyCoordinator(
            agent_id=agent_a2.id, task_manager=tm_a2, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord_a2.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_b, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED)
            )
            == "dropped"
        )
        # B2's adopted request R_b2 must stay WAITING for C2 to confirm and rebind.
        rb2_mid = repo.get_request(r_b2.request_id)
        assert rb2_mid is not None and rb2_mid.status is AccessRequestStatus.WAITING

        coord_c2 = Protocol1CustodyCoordinator(
            agent_id=agent_c2.id, task_manager=tm_c2, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord_c2.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_b,
                    custody_token=3,
                    sequence=3,
                    reason="reassigned",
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
        rb2_after = repo.get_request(r_b2.request_id)
        assert rb2_after is not None
        assert rb2_after.status is AccessRequestStatus.WAITING
        assert rb2_after.requester_agent_id == "worker-c2"
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_f3_dead_old_holder_predecessor_request_withdrawn_on_new_holder_confirm(
    tmp_path: Path,
) -> None:
    """F3: when dead old holder A never processes custody.moved, verified new holder B withdraws A's R1 on confirm."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    db_path = tmp_path / "f3_dead_holder.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    access_service = AccessService(
        store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW
    )
    try:
        task_id = "task-f3-dead"
        _worker_a, _tm_a, token = _make_agent(db_path, agent_id="worker-a", task_id=task_id)
        ctx = token.bound_to.id
        reqs = AccessRequests(
            access_service,
            inbox=_NullInbox(),
            lead_agent_type="TeamArchitect",
            watcher=WorkflowRequestWatcher(lambda: wf_service, lambda: ctx),
        )
        record = _publish_tool_workflow(wf_service, task_id="lead-f3", context_id=ctx, idempotency_key="wf-f3")
        r1 = reqs.submit(
            requester=AgentPrincipal(
                agent_id="worker-a",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=ctx,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="dead old holder asks",
            task_id=task_id,
        ).request
        assert r1 is not None

        # worker-a dies and NEVER processes custody.moved. worker-b claims fresh delivery (no blocker) and confirms.
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-b")
        worker_b, tm_b, _ = _make_agent(db_path, agent_id="worker-b", task_id=task_id, awaiting_custody=True)
        coord_b = Protocol1CustodyCoordinator(
            agent_id=worker_b.id, task_manager=tm_b, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord_b.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_id,
                    custody_token=2,
                    sequence=2,
                    reason="reassigned",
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
        r1_after = repo.get_request(r1.request_id)
        assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
        assert r1_after.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert is_custody_move_withdrawal(r1_after) is True

        # worker-b asks R2, person approves -> step completes cleanly (and stale R1 can no longer be denied).
        r2 = reqs.submit(
            requester=AgentPrincipal(
                agent_id="worker-b",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=ctx,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="new holder asks",
            task_id=task_id,
        ).request
        assert r2 is not None
        reqs.decide(r2.request_id, PERSON, AccessReviewChoice.APPROVE)
        done = wf_service.progress(
            wf_service.repository.get(record.workflow_id) or record,
            WorkflowProgressV2(step_id="publish", state=WorkflowStepState.COMPLETE, summary="done"),
        )
        assert done.step("publish").state is WorkflowStepState.COMPLETE

        # Guard: without an authoritative custody row naming this agent, confirm must NOT withdraw another agent's request.
        task_no_row = "task-f3-norow"
        _a3, _tm_a3, tok3 = _make_agent(db_path, agent_id="worker-a3", task_id=task_no_row)
        r3 = reqs.submit(
            requester=AgentPrincipal(
                agent_id="worker-a3",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok3.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="no custody row",
            task_id=task_no_row,
        ).request
        assert r3 is not None
        worker_b3, tm_b3, _ = _make_agent(
            db_path, agent_id="worker-b3", task_id=task_no_row, awaiting_custody=True
        )
        coord_b3 = Protocol1CustodyCoordinator(
            agent_id=worker_b3.id, task_manager=tm_b3, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        await coord_b3.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id=task_no_row,
                custody_token=2,
                sequence=2,
                reason="reassigned",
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
        r3_after = repo.get_request(r3.request_id)
        assert r3_after is not None and r3_after.status is AccessRequestStatus.WAITING
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_f4_set_up_tools_replacement_approved_before_late_withdrawal_completes_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: when replacement R2 is approved before old holder withdraws R1, late task_moved withdrawal retries and completes the step."""
    from strands.interrupt import InterruptException

    from custom_tools.providers.tool_setup import set_up_tools
    from tests.access_workflow_support import TEAM as WF_TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, decide, lead_agent, pause_turn, the_run

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    use_signed_contexts(monkeypatch)
    access_runtime._runtime_access.cache_clear()
    github = "cli:github"
    signed_out = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
    signed_in = {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}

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
        task_id = "task-f4-order"
        lead1 = _make_lead(tmp_path, agent_id="lead-1-f4", task_id=task_id)
        broker_states(monkeypatch, {github: signed_out})
        with pytest.raises(InterruptException) as raised1:
            run_tool(
                lead1,
                set_up_tools,
                [github],
                ToolCall("tu-f4-1", "set_up_tools"),
                level="write",
                purpose="list repos",
            )
        await pause_turn(lead1, raised1.value.interrupt, task_id=task_id)
        run1 = the_run(lead1, task_id=task_id)
        wf_id = run1.workflow_id
        assert wf_id is not None
        r1_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
        assert r1_id is not None

        # Before lead-1 processes custody.moved, lead-2 runs set_up_tools with worker="WebResearchAgent"
        # (same target & write level so access_github covers it, distinct hand_on=True so R2 != R1 without raw SQL)
        # and person approves R2 first, exercising F4's late task_moved withdrawal retry.
        broker_states(monkeypatch, {github: signed_in})
        lead2 = _make_lead(tmp_path, agent_id="lead-2-f4", task_id=task_id)
        with pytest.raises(InterruptException) as raised2:
            run_tool(
                lead2,
                set_up_tools,
                [github],
                ToolCall("tu-f4-2", "set_up_tools"),
                level="write",
                agent_type="WebResearchAgent",
                purpose="list repos",
            )
        await pause_turn(lead2, raised2.value.interrupt, task_id=task_id)
        run2 = next(
            r
            for r in tool_setup_run_runtime.run_repository(lead2).for_task(team_id=WF_TEAM, task_id=task_id)
            if r.run_id != run1.run_id
        )
        r2_id = next(p.request_id for p in run2.pieces if p.kind == PIECE_ACCESS)
        assert r2_id is not None and r2_id != r1_id

        await decide(lead2, r2_id, AccessReviewChoice.APPROVE, person=OWNER)
        wf_svc = workflow_service_for(lead2)
        wf_mid = wf_svc.repository.get(wf_id)
        assert wf_mid is not None
        # While R1 is still pending, access_github could not complete yet.
        assert wf_mid.step("access_github").state is not WorkflowStepState.COMPLETE

        # Now lead-1 finally processes late custody.moved(reassigned) -> withdraws R1 as task_moved and retries completion!
        coord1 = Protocol1CustodyCoordinator(
            agent_id=lead1.id, task_manager=lead1.task_manager, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord1.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_id, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED)
            )
            == "dropped"
        )
        wf_after = wf_svc.repository.get(wf_id)
        assert wf_after is not None
        assert wf_after.step("access_github").state is WorkflowStepState.COMPLETE
    finally:
        access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
async def test_f4_set_up_tools_reuse_rebinds_r1_and_late_release_does_not_withdraw_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: in the F4 shape with identical set_up_tools, lead-2 reuses/rebinds R1 and lead-1's late release leaves R1 WAITING."""

    from strands.interrupt import InterruptException

    from custom_tools.providers.tool_setup import set_up_tools
    from tests.access_workflow_support import TEAM as WF_TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, decide, lead_agent, pause_turn, the_run

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    use_signed_contexts(monkeypatch)
    access_runtime._runtime_access.cache_clear()
    github = "cli:github"
    signed_out = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
    signed_in = {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}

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
        task_id = "task-f4-reuse"
        lead1 = _make_lead(tmp_path, agent_id="lead-1-f4-reuse", task_id=task_id)
        broker_states(monkeypatch, {github: signed_out})
        with pytest.raises(InterruptException) as raised1:
            run_tool(lead1, set_up_tools, [github], ToolCall("tu-f4-r1", "set_up_tools"), purpose="list repos")
        await pause_turn(lead1, raised1.value.interrupt, task_id=task_id)
        run1 = the_run(lead1, task_id=task_id)
        wf_id = run1.workflow_id
        assert wf_id is not None
        r1_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
        assert r1_id is not None

        # Lead-2 runs identical set_up_tools -> reuses and rebinds R1 onto lead-2!
        broker_states(monkeypatch, {github: signed_in})
        lead2 = _make_lead(tmp_path, agent_id="lead-2-f4-reuse", task_id=task_id)
        with pytest.raises(InterruptException) as raised2:
            run_tool(lead2, set_up_tools, [github], ToolCall("tu-f4-r2", "set_up_tools"), purpose="list repos")
        await pause_turn(lead2, raised2.value.interrupt, task_id=task_id)
        run2 = next(
            r
            for r in tool_setup_run_runtime.run_repository(lead2).for_task(team_id=WF_TEAM, task_id=task_id)
            if r.run_id != run1.run_id
        )
        r2_id = next(p.request_id for p in run2.pieces if p.kind == PIECE_ACCESS)
        assert r2_id == r1_id
        rebound = access_runtime.runtime_access(lead2).service.store.get_request(r1_id)
        assert rebound is not None and rebound.requester_agent_id == lead2.id

        # Lead-1's late custody.moved(reassigned) must NOT withdraw R1 (now owned by lead-2).
        coord1 = Protocol1CustodyCoordinator(
            agent_id=lead1.id, task_manager=lead1.task_manager, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord1.handle_custody_moved(
                DecodedCustodyMoved(task_id=task_id, custody_token=1, sequence=2, reason=CUSTODY_MOVED_REASSIGNED)
            )
            == "dropped"
        )
        after_release = access_runtime.runtime_access(lead2).service.store.get_request(r1_id)
        assert after_release is not None and after_release.status is AccessRequestStatus.WAITING

        # Approving R1 completes the access_github workflow step cleanly.
        await decide(lead2, r1_id, AccessReviewChoice.APPROVE, person=OWNER)
        wf_after = workflow_service_for(lead2).repository.get(wf_id)
        assert wf_after is not None and wf_after.step("access_github").state is WorkflowStepState.COMPLETE
    finally:
        access_runtime._runtime_access.cache_clear()


def test_set_up_tools_failure_does_not_withdraw_reused_waiting_card_owned_by_another_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: when set_up_tools reuses another call's WAITING card and then fails, rollback leaves the reused card WAITING."""

    from custom_tools.providers.tool_setup import set_up_tools
    from custom_tools.runtime_context import task_work
    from tests.access_workflow_support import ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, lead_agent

    use_signed_contexts(monkeypatch)
    access_runtime._runtime_access.cache_clear()
    github = "cli:github"
    signed_in = {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}
    broker_states(monkeypatch, {github: signed_in})
    try:
        task_id = "task-c17-rollback"
        lead = lead_agent(tmp_path, task_id=task_id)
        requests = access_runtime.runtime_requests(lead)
        with task_work(task_id):
            principal, _person, _tid = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
        # Another waiting call (e.g., request_access on the same task) already opened a WAITING card for cli:github.
        existing = requests.submit(
            requester=principal,
            person=OWNER,
            target=TargetRefV1(kind=TargetKind.TOOL, id=github),
            level=AccessLevel.WRITE,
            reason="earlier request_access call",
            lifetime=GrantLifetime.UNTIL_REVOKED,
            task_id=task_id,
            tool_use_id="tu-earlier-request-access",
        )
        assert existing.waiting and existing.request is not None
        card_id = existing.request.request_id

        # Simulate repository.create failing after _ask_for_access reuses card_id.
        repo = tool_setup_run_runtime.run_repository(lead)

        def _boom(_run: Any) -> Any:
            raise RuntimeError("simulated setup run persistence failure")

        monkeypatch.setattr(repo, "create", _boom)
        parsed_out = run_tool(lead, set_up_tools, [github], ToolCall("tu-c17-setup", "set_up_tools"), purpose="list repos")
        assert parsed_out["status"] == "refused"
        assert "simulated setup run persistence failure" in parsed_out["reason"]

        # The reused card owned by the earlier call MUST remain WAITING (never withdrawn by rollback).
        after = requests.service.store.get_request(card_id)
        assert after is not None and after.status is AccessRequestStatus.WAITING
    finally:
        access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
async def test_f5_adopted_setup_run_blocker_rebinds_waiting_access_requests_on_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: an adopted set_up_tools task (SETUP_RUN_BLOCKER) rebinds its waiting PIECE_ACCESS request on confirm so task end withdraws it."""
    from strands.interrupt import InterruptException

    from custom_agents.task_human_interaction_blockers import SETUP_RUN_BLOCKER
    from custom_messages.enums import ProgressState
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_tools.providers.tool_setup import set_up_tools
    from tests.access_workflow_support import TEAM as WF_TEAM, ToolCall, run_tool, use_signed_contexts
    from tests.tool_setup_run_support import OWNER, broker_states, lead_agent, pause_turn, the_run

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    use_signed_contexts(monkeypatch)
    access_runtime._runtime_access.cache_clear()
    github = "cli:github"
    signed_out = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
    broker_states(monkeypatch, {github: signed_out})
    try:
        task_id = "task-f5-setup-takeover"
        lead1 = lead_agent(tmp_path, task_id=task_id)
        lead1.id = "lead-1-f5"
        old_info = lead1.task_manager.get_task_info(task_id)
        assert old_info is not None
        tm1 = TaskManager(db_path=str(tmp_path / "manager.db"))
        tm1.set_owner_identity(lead1.id, "TeamArchitect", WF_TEAM, "TeamArchitect")
        tm1.add_task(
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
        lead1.task_manager = tm1
        access_runtime.register_task_access_cleanup(lead1)

        with pytest.raises(InterruptException) as raised1:
            run_tool(lead1, set_up_tools, [github], ToolCall("tu-f5-1", "set_up_tools"), purpose="list repos")
        await pause_turn(lead1, raised1.value.interrupt, task_id=task_id)
        run1 = the_run(lead1, task_id=task_id)
        r1_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
        assert r1_id is not None

        # lead-1 crashes; lead-2 adopts the task carrying SETUP_RUN_BLOCKER and confirms custody.
        lead2 = lead_agent(tmp_path, task_id=task_id)
        lead2.id = "lead-2-f5"
        tm2 = TaskManager(db_path=str(tmp_path / "manager.db"))
        tm2.set_owner_identity(lead2.id, "TeamArchitect", WF_TEAM, "TeamArchitect")
        meta2 = old_info.meta.model_copy(
            update={
                "gateway_context": GatewayContext(
                    task_context=old_info.meta.gateway_context.task_context,
                    session_key="s-owner",
                )
            }
        )
        tm2.add_task(
            old_info.task,
            old_info.header,
            meta2,
            owner_person_id=OWNER.person_id,
            protocol1_custody=True,
            protocol1_root_task_id=task_id,
            protocol1_origin="person_request",
            awaiting_custody=True,
            custody_token=1,
            custody_sequence=1,
        )
        record_human_interaction_blocker(
            tm2,
            task_id,
            {"kind": SETUP_RUN_BLOCKER, "run_id": run1.run_id, "interrupt_id": raised1.value.interrupt.id},
        )
        lead2.task_manager = tm2
        access_runtime.register_task_access_cleanup(lead2)

        custody_repo = TeamCustodyRepository(tm2.storage_settings)
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id=lead2.id, agent_type="TeamArchitect")
        with custody_repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                "UPDATE team_services_task_custody SET team_id=? WHERE team_id=? AND task_id=?",
                (WF_TEAM, TEAM, task_id),
            )
            conn.commit()

        coord2 = Protocol1CustodyCoordinator(
            agent_id=lead2.id, task_manager=tm2, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )
        assert (
            await coord2.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_id,
                    custody_token=2,
                    sequence=2,
                    reason="reassigned",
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
        store = access_runtime.runtime_access(lead2).service.store
        r1_after_confirm = store.get_request(r1_id)
        assert r1_after_confirm is not None
        assert r1_after_confirm.status is AccessRequestStatus.WAITING
        assert r1_after_confirm.requester_agent_id == lead2.id

        # When lead-2 ends the task locally, R1 is withdrawn (not leaked WAITING in Inbox).
        assert tm2.update_main_task_state(task_id, ProgressState.FAILED, NOW.isoformat()) is True
        r1_after_end = store.get_request(r1_id)
        assert r1_after_end is not None and r1_after_end.status is AccessRequestStatus.WITHDRAWN
    finally:
        access_runtime._runtime_access.cache_clear()


def test_f6_ended_task_cleanup_guards_requester_against_rebind_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F6: _clean_up_ended_task passes expected_requester_agent_id=agent.id so a racing rebind is never withdrawn."""
    from custom_messages.enums import ProgressState
    db_path = tmp_path / "f6_ended_race.db"
    repo, requests, cedar = _make_requests(db_path)
    try:
        task_id = "task-f6-race"
        agent_old, _tm_old, token = _make_agent(db_path, agent_id="worker-old", task_id=task_id)
        r1 = requests.submit(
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
            reason="old asks",
            task_id=task_id,
        ).request
        assert r1 is not None

        real_waiting = repo.waiting_for_task

        def _racing_waiting(team_id: str, agent_id: str, tid: str) -> list[AccessRequestV1]:
            found = real_waiting(team_id, agent_id, tid)
            repo.rebind_requests(
                team_id,
                [r1.request_id],
                agent_type="WebResearchAgent",
                to_agent_id="worker-new",
                task_id=tid,
            )
            return found

        monkeypatch.setattr(repo, "waiting_for_task", _racing_waiting)
        monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)

        with caplog.at_level(logging.INFO):
            access_runtime._clean_up_ended_task(agent_old, task_id, ProgressState.CANCELLED)

        after = repo.get_request(r1.request_id)
        assert after is not None
        assert after.status is AccessRequestStatus.WAITING
        assert after.requester_agent_id == "worker-new"
        assert any("event=access_request_withdraw_skipped" in rec.getMessage() for rec in caplog.records)
    finally:
        cedar.close()


def test_f8_workflow_step_refuses_complete_without_approved_or_applied_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8: moved ACCESS needs approved replacement and moved CHANGE needs 1-for-1 applied replacement before COMPLETE."""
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
    specialists = StagedChanges("agent_definition", "specialist_f8_")
    use_staged_changes(monkeypatch, specialists)
    access_runtime._runtime_access.cache_clear()
    try:
        lead = make_agent(tmp_path, task_id="task-f8")
        lead.id = "lead-f8-old"
        access_runtime.register_task_access_cleanup(lead)

        proposal = {
            "title": "Add two specialists",
            "goal": "Stage and apply two specialists",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "specialist",
                    "title": "Add specialists",
                    "reason": "Need specialist definitions",
                    "kind": "capability",
                    "success_criterion": "Specialists saved",
                    "change_kinds": ["agent_definition"],
                }
            ],
        }
        flow = run_tool(lead, wf_tools.submit_access_workflow, proposal, "f8-wf")
        wf_id = flow["workflow_id"]
        run_tool(
            lead,
            wf_tools.update_access_workflow,
            wf_id,
            {"step_id": "specialist", "state": "running", "summary": "Staging"},
        )
        c1 = specialists.stage("crawler_1")
        c2 = specialists.stage("crawler_2")
        call_old = ToolCall(tool_use_id="tu-f8-old")
        with pytest.raises(InterruptException):
            run_tool(lead, wf_tools.request_access_workflow_approvals, wf_id, [c1, c2], "Two changes", call_old)

        # Withdraw both change requests as task_moved.
        access_runtime._clean_up_released_task(lead, "task-f8", CUSTODY_MOVED_REASSIGNED)

        # 1. With no replacement at all, reporting the change step COMPLETE is refused.
        refused_none = run_tool(
            lead,
            wf_tools.update_access_workflow,
            wf_id,
            {"step_id": "specialist", "state": "complete", "summary": "Nothing applied"},
        )
        assert refused_none["status"] == "refused"
        assert "no applied replacement" in refused_none["reason"]

        # 2. Replacing and applying only ONE of the two moved changes still refuses COMPLETE (1-for-1).
        signed = lead.task_manager.get_task_info("task-f8").meta.gateway_context.task_context
        lead_new = make_agent(tmp_path, task_id="task-f8", signed=signed)
        lead_new.id = "lead-f8-new"
        call_one = ToolCall(tool_use_id="tu-f8-one")
        with pytest.raises(InterruptException):
            run_tool(lead_new, wf_tools.request_access_workflow_approvals, wf_id, [c1], "Only c1", call_one)
        [r_c1] = call_one.reasons[0]["access_request_ids"]
        people = access_runtime.runtime_requests(lead_new)
        people.decide(r_c1, OWNER, AccessReviewChoice.APPROVE)
        applied_c1 = run_tool(
            lead_new, apply_change, c1, "Apply c1", ToolCall("tu-apply-c1", "apply_change")
        )
        assert applied_c1["status"] == "applied"
        refused_partial = run_tool(
            lead_new,
            wf_tools.update_access_workflow,
            wf_id,
            {"step_id": "specialist", "state": "complete", "summary": "Only c1 applied"},
        )
        assert refused_partial["status"] == "refused"
        assert "no applied replacement" in refused_partial["reason"]

        # 3. Replacing and applying the second moved change lets the step complete.
        call_two = ToolCall(tool_use_id="tu-f8-two")
        with pytest.raises(InterruptException):
            run_tool(lead_new, wf_tools.request_access_workflow_approvals, wf_id, [c2], "Now c2", call_two)
        [r_c2] = call_two.reasons[0]["access_request_ids"]
        people.decide(r_c2, OWNER, AccessReviewChoice.APPROVE)
        applied_c2 = run_tool(
            lead_new, apply_change, c2, "Apply c2", ToolCall("tu-apply-c2", "apply_change")
        )
        assert applied_c2["status"] == "applied"
        done = run_tool(
            lead_new,
            wf_tools.update_access_workflow,
            wf_id,
            {"step_id": "specialist", "state": "complete", "summary": "Both applied"},
        )
        assert done["phase"] == "complete"
    finally:
        access_runtime._runtime_access.cache_clear()


def test_f9_pre_upgrade_base_stop_note_stays_blocking_withdrawn() -> None:
    """F9: legacy base release note stored for stopped tasks does NOT classify as non-blocking task_moved."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, is_custody_move_withdrawal
    from custom_agents.access_workflows import OUTCOME_WITHDRAWN, _outcome
    from custom_messages.contracts.access_v2 import SubjectKind, SubjectRefV1

    legacy_base_note = "The task moved to another agent, which asks again if it needs to."
    assert CUSTODY_MOVE_WITHDRAWAL_REASON != legacy_base_note

    req = AccessRequestV1(
        request_id="req_legacy_stop",
        team_id=TEAM,
        requester_agent_id="worker-old",
        requester_agent_type="WebResearchAgent",
        person_id=PERSON.person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TARGET,
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        reason="legacy stop",
        task_id="task-legacy",
        work_id="task-legacy",
        tool_use_id="tu-legacy",
        created_at_utc=NOW,
        status=AccessRequestStatus.WITHDRAWN,
        decision_note=legacy_base_note,
        decided_at_utc=NOW,
    )
    assert is_custody_move_withdrawal(req) is False
    assert _outcome(req) == OUTCOME_WITHDRAWN

    moved_req = req.model_copy(update={"decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON})
    assert is_custody_move_withdrawal(moved_req) is True
    assert _outcome(moved_req) == OUTCOME_TASK_MOVED


def test_f10_multi_request_step_reports_task_moved_until_each_target_replaced(tmp_path: Path) -> None:
    """F10: a multi-tool step keeps task_moved_to_another_agent until every moved target/level has a replacement."""
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON

    db_path = tmp_path / "f10_multi_tool.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW)
    try:
        token = signed_task_token(PERSON.person_id, team_id=TEAM, roles=("admin",), root_task_id="task-f10")
        ctx = token.bound_to.id
        reqs = AccessRequests(
            service,
            inbox=_NullInbox(),
            lead_agent_type="TeamArchitect",
            watcher=WorkflowRequestWatcher(lambda: wf_service, lambda: ctx),
        )
        record = wf_service.submit(
            WorkflowProposalV2(
                title="Two tools",
                goal="Use two tools",
                target_agent_type="WebResearchAgent",
                steps=(
                    WorkflowStepProposalV2(
                        step_id="both",
                        title="Use both",
                        reason="two tools",
                        kind="work",
                        success_criterion="done",
                        tool_access=(
                            WorkflowToolAccessV2(tool_id="fn:publishing", level=AccessLevel.WRITE),
                            WorkflowToolAccessV2(tool_id="fn:schedules", level=AccessLevel.READ),
                        ),
                    ),
                ),
            ),
            requester=WorkflowRequester(
                agent_id="lead-1",
                agent_type="TeamArchitect",
                team_id=TEAM,
                person_id=PERSON.person_id,
                context_id=ctx,
            ),
            task_id="task-lead-f10",
            idempotency_key="wf-f10",
            catalog=load_catalog(None),
        )
        record = wf_service.progress(
            record, WorkflowProgressV2(step_id="both", state=WorkflowStepState.RUNNING, summary="go")
        )
        who_old = AgentPrincipal(
            agent_id="worker-old",
            agent_type="WebResearchAgent",
            role=AGENT_ROLE_WORKER,
            team_id=TEAM,
            work_id=ctx,
        )
        ra = reqs.submit(
            requester=who_old,
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            reason="a",
            task_id="task-f10",
        ).request
        rb = reqs.submit(
            requester=who_old,
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="b",
            task_id="task-f10",
        ).request
        assert ra is not None and rb is not None
        reqs.decide(ra.request_id, PERSON, AccessReviewChoice.APPROVE)
        reqs.withdraw(rb.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON, expected_requester_agent_id="worker-old")

        mid = wf_service.repository.get(record.workflow_id)
        assert mid is not None
        [ev_mid] = wf_service.evidence(mid)
        assert ev_mid["reason_code"] == "task_moved_to_another_agent"
        label_mid = review_label(ev_mid)
        assert label_mid is not None and "All requests approved" not in label_mid
        assert "task moved" in label_mid
        with pytest.raises(WorkflowConflict, match="no approved replacement"):
            wf_service.progress(
                mid, WorkflowProgressV2(step_id="both", state=WorkflowStepState.COMPLETE, summary="missing b")
            )

        # New holder asks for fn:publishing WRITE and person approves -> now all targets are covered.
        who_new = AgentPrincipal(
            agent_id="worker-new",
            agent_type="WebResearchAgent",
            role=AGENT_ROLE_WORKER,
            team_id=TEAM,
            work_id=ctx,
        )
        rb2 = reqs.submit(
            requester=who_new,
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="b replacement",
            task_id="task-f10",
        ).request
        assert rb2 is not None
        reqs.decide(rb2.request_id, PERSON, AccessReviewChoice.APPROVE)

        ready = wf_service.repository.get(record.workflow_id)
        assert ready is not None
        [ev_ready] = wf_service.evidence(ready)
        assert ev_ready["reason_code"] == "agent_work_remaining"
        assert review_label(ev_ready) == "All requests approved; the agent still has to finish and check the work"
        done = wf_service.progress(
            ready, WorkflowProgressV2(step_id="both", state=WorkflowStepState.COMPLETE, summary="done both")
        )
        assert done.step("both").state is WorkflowStepState.COMPLETE
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_f12_custody_confirmed_callback_declared_on_task_manager_and_runs_only_once(
    tmp_path: Path,
) -> None:
    """F12: _task_custody_confirmed_callbacks is declared on TaskManager and fires only when awaiting_custody first clears."""
    from custom_agents.task_manager_ports import add_task_custody_confirmed_callback

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    db_path = tmp_path / "f12_confirm_once.db"
    agent, tm, _tok = _make_agent(db_path, agent_id="worker-f12", task_id="task-f12", awaiting_custody=True)
    # Declared directly in TaskManager.__init__ (present before any registration).
    fresh_tm = TaskManager(db_path=str(tmp_path / "fresh.db"))
    assert hasattr(fresh_tm, "_task_custody_confirmed_callbacks")
    assert fresh_tm._task_custody_confirmed_callbacks == []

    calls: list[str] = []
    add_task_custody_confirmed_callback(tm, calls.append)
    coord = Protocol1CustodyCoordinator(
        agent_id=agent.id, task_manager=tm, on_timeout_handback=_noop_handback, clock=lambda: NOW
    )
    # First custody.confirmed clears awaiting_custody -> callback fires once.
    assert (
        await coord.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id="task-f12",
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
        == "confirmed"
    )
    assert calls == ["task-f12"]

    # Window renewal custody.confirmed (awaiting_custody already False) -> callback must NOT fire again.
    assert (
        await coord.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id="task-f12",
                custody_token=2,
                sequence=3,
                reason="renewed",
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
    assert calls == ["task-f12"]


@pytest.mark.asyncio
async def test_c11_periodic_recovery_withdraws_late_stale_holder_request_and_spares_adopted(
    tmp_path: Path,
) -> None:
    """C11: A request a stale holder submits after the new holder's one-time confirmation is withdrawn on periodic recovery."""

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    db_path = tmp_path / "c11_periodic_predecessor_cleanup.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo, requests, cedar = _make_requests(db_path)
    custody_repo = TeamCustodyRepository(storage)
    try:
        task_id = "task-c11-late"
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-d")
        agent_d, tm_d, tok_d = _make_agent(
            db_path, agent_id="worker-d", task_id=task_id, awaiting_custody=True
        )
        coord_d = Protocol1CustodyCoordinator(
            agent_id=agent_d.id, task_manager=tm_d, on_timeout_handback=_noop_handback, clock=lambda: NOW
        )

        # 1. New holder D confirms custody while old holder B has not submitted any request yet.
        assert (
            await coord_d.handle_custody_confirmed(
                DecodedCustodyConfirmed(
                    task_id=task_id,
                    custody_token=2,
                    sequence=2,
                    reason="reassigned",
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

        # 2. Stale holder B finishes its mid-turn request_access AFTER D's confirmation, then dies
        # without processing custody.moved.
        late_r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-b",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok_d.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="late stale-holder request",
            task_id=task_id,
        ).request
        assert late_r1 is not None and late_r1.status is AccessRequestStatus.WAITING

        # Also create an active request owned by D itself to verify D's own request is spared.
        own_r2 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-d",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok_d.bound_to.id,
            ),
            person=PERSON,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="current holder request",
            task_id=task_id,
        ).request
        assert own_r2 is not None and own_r2.status is AccessRequestStatus.WAITING

        # 3. Periodic recovery on D (even with no ACCESS_REQUEST_BLOCKER on D) withdraws B's late R1
        # as CUSTODY_MOVE_WITHDRAWAL_REASON and spares D's own R2.
        resumed = await access_request_runtime.resume_decided_access_waits(agent_d, now=100.0)
        assert resumed == 0
        late_after = repo.get_request(late_r1.request_id)
        own_after = repo.get_request(own_r2.request_id)
        assert late_after is not None
        assert late_after.status is AccessRequestStatus.WITHDRAWN
        assert late_after.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
        assert own_after is not None and own_after.status is AccessRequestStatus.WAITING

        # 4. Verify an adopted request named by D's blocker is also spared during periodic cleanup.
        adopted_req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-prior",
                agent_type="PersonalAdminAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok_d.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="adopted blocker wait",
            task_id=task_id,
        ).request
        assert adopted_req is not None
        record_human_interaction_blocker(
            tm_d,
            task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "access_request_id": adopted_req.request_id,
                "access_request_ids": [adopted_req.request_id],
            },
        )
        assert await access_request_runtime.resume_decided_access_waits(agent_d, now=200.0) == 0
        adopted_after = repo.get_request(adopted_req.request_id)
        assert adopted_after is not None and adopted_after.status is AccessRequestStatus.WAITING
    finally:
        cedar.close()


def test_c12_missing_callback_and_predecessor_lookup_guards_log_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C12: Missing _task_custody_confirmed_callbacks or store.waiting_for_task_id logs a warning instead of skipping silently."""
    from custom_agents.task_manager_ports import add_task_custody_confirmed_callback

    with caplog.at_level(logging.WARNING):
        add_task_custody_confirmed_callback(SimpleNamespace(agent_id="agent-stub"), lambda _tid: None)
    assert any("event=task_custody_confirmed_callback_unsupported" in rec.getMessage() for rec in caplog.records)

    db_path = tmp_path / "c12_missing_lookup.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    task_id = "task-c12-store"
    _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-c12")
    agent, _tm, _tok = _make_agent(db_path, agent_id="worker-c12", task_id=task_id, awaiting_custody=False)
    monkeypatch.setattr(
        access_runtime,
        "runtime_requests",
        lambda _agent: SimpleNamespace(service=SimpleNamespace(store=SimpleNamespace())),
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        withdrawn = access_runtime.withdraw_predecessor_waiting_requests_for_task(agent, task_id, trigger="recovery")
    assert withdrawn == 0
    assert any(
        "event=access_request_predecessor_lookup_unsupported" in rec.getMessage()
        and f"task_id={task_id}" in rec.getMessage()
        and "agent_id=worker-c12" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_c14_stale_holder_periodic_pass_leaves_successor_request_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C14: A stale holder's periodic recovery pass with no blocker leaves the successor's WAITING request untouched."""
    db_path = tmp_path / "c14_stale_holder_periodic.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    repo, requests, cedar = _make_requests(db_path)
    try:
        task_id = "task-c14-stale-periodic"
        # Stale holder B never processed custody.moved: unfinished task, awaiting_custody=False, no blocker.
        stale_b, tm_b, tok_b = _make_agent(
            db_path, agent_id="worker-b", task_id=task_id, awaiting_custody=False
        )
        # Authoritative custody already belongs to successor D.
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-d")
        succ_req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-d",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=tok_b.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="successor live request outside B blocker",
            task_id=task_id,
        ).request
        assert succ_req is not None and succ_req.status is AccessRequestStatus.WAITING

        resumed = await access_request_runtime.resume_decided_access_waits(stale_b, now=100.0)
        assert resumed == 0
        after = repo.get_request(succ_req.request_id)
        assert after is not None
        assert after.status is AccessRequestStatus.WAITING
        assert after.requester_agent_id == "worker-d"
        assert after.decision_note == ""

        # Custody store read failure also fails closed on periodic predecessor cleanup with no blocker.
        def _boom(_team_id: str, _task_ids: Any) -> Any:
            raise RuntimeError("transient custody read error")

        monkeypatch.setattr(tm_b.runtime_state_store, "get_team_custody_states", _boom)
        assert await access_request_runtime.resume_decided_access_waits(stale_b, now=200.0) == 0
        after_err = repo.get_request(succ_req.request_id)
        assert after_err is not None
        assert after_err.status is AccessRequestStatus.WAITING
        assert after_err.requester_agent_id == "worker-d"
        assert after_err.decision_note == ""
    finally:
        cedar.close()


@pytest.mark.asyncio
async def test_c21_custody_confirm_on_unarchived_terminal_task_withdraws_as_task_ended_without_rebind(
    tmp_path: Path,
) -> None:
    """C21: Confirming custody on an unarchived terminal task skips rebind and withdraws as task-ended."""
    from access_control.requests import is_custody_move_withdrawal
    from custom_agents.access_workflows import OUTCOME_WITHDRAWN
    from custom_agents.task_manager import confirm_protocol1_custody_from_row

    db_path = tmp_path / "c21_terminal_confirm.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    custody_repo = TeamCustodyRepository(storage)
    wf_service = AccessWorkflowService(AccessWorkflowRepository(storage))
    repo = wf_service.access_store()
    cedar = CedarAccessClient(binary=str(BINARY))
    access_service = AccessService(
        store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM, clock=lambda: NOW
    )

    async def _noop_handback(*_args: Any, **_kwargs: Any) -> bool:
        return True

    try:
        # Scenario 1: Adopted awaiting_custody task with predecessor ACCESS_REQUEST_BLOCKER
        # becomes FAILED locally before custody.confirmed arrives from team_services.
        task_id = "task-c21-terminal-confirm"
        worker_b, tm_b, token_b = _make_agent(
            db_path,
            agent_id="worker-b",
            agent_type="WebResearchAgent",
            task_id=task_id,
            awaiting_custody=True,
        )
        ctx_id = token_b.bound_to.id
        watcher = WorkflowRequestWatcher(lambda: wf_service, lambda: ctx_id)
        requests = AccessRequests(
            access_service, inbox=_NullInbox(), lead_agent_type="TeamArchitect", watcher=watcher
        )
        wf_record = _publish_tool_workflow(
            wf_service, task_id="task-lead-c21", context_id=ctx_id, idempotency_key="wf-c21"
        )

        # Predecessor worker-a created waiting request r1 (linked to workflow step).
        r1 = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-a",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=ctx_id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="A asks for publish before crash",
            task_id=task_id,
        ).request
        assert r1 is not None and r1.status is AccessRequestStatus.WAITING

        # Adopted snapshot kept ACCESS_REQUEST_BLOCKER pointing at predecessor's r1.
        record_human_interaction_blocker(
            tm_b,
            task_id,
            {"kind": ACCESS_REQUEST_BLOCKER, "request_ids": [r1.request_id]},
        )

        # Task fails on worker-b while still awaiting_custody (remains unarchived pending notify).
        # worker-b's terminal callback withdraws only worker-b's own requests, so r1 survives
        # and ACCESS_REQUEST_BLOCKER stays on the unarchived terminal task.
        assert (
            tm_b.fail_task(
                task_id,
                "failed before custody confirmed",
                NOW.isoformat(),
                defer_archive_until_notified=True,
            )
            is True
        )
        assert tm_b.get_task_info(task_id) is not None
        assert get_human_interaction_blocker(tm_b, task_id) is not None
        mid_r1 = repo.get_request(r1.request_id)
        assert mid_r1 is not None
        assert mid_r1.status is AccessRequestStatus.WAITING
        assert mid_r1.requester_agent_id == "worker-a"

        # team_services confirms custody to worker-b (STATE_CLAIMED, stop_requested=False).
        _seed_claimed_custody(custody_repo, task_id=task_id, holder_agent_id="worker-b")
        coord_b = Protocol1CustodyCoordinator(
            agent_id=worker_b.id,
            task_manager=tm_b,
            on_timeout_handback=_noop_handback,
            clock=lambda: NOW,
        )
        confirmed = await coord_b.handle_custody_confirmed(
            DecodedCustodyConfirmed(
                task_id=task_id,
                custody_token=2,
                sequence=2,
                reason="takeover_confirmed",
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

        # C21: r1 must NOT be rebound to worker-b; it is withdrawn with task-ended wording
        # so the workflow step keeps blocking as withdrawn (not OUTCOME_TASK_MOVED).
        after_r1 = repo.get_request(r1.request_id)
        assert after_r1 is not None
        assert after_r1.requester_agent_id == "worker-a"
        assert after_r1.status is AccessRequestStatus.WITHDRAWN
        assert after_r1.decision_note == "The task ended (failed) first."
        assert is_custody_move_withdrawal(after_r1) is False

        reloaded_wf = wf_service.repository.get(wf_record.workflow_id)
        assert reloaded_wf is not None
        [ev] = wf_service.evidence(reloaded_wf)
        assert [r["outcome"] for r in ev["requests"] if r["request_id"] == r1.request_id] == [
            OUTCOME_WITHDRAWN
        ]
        assert OUTCOME_TASK_MOVED not in [r["outcome"] for r in ev["requests"]]

        # Archiving the terminal task leaves no waiting Inbox requests for task_id.
        tm_b.mark_terminal_requester_notified(task_id)
        res = tm_b.finish_task_terminalization(
            task_id,
            timestamp=(NOW + timedelta(seconds=1)).isoformat(),
            spaced_pass=False,
            defer_archive_until_notified=False,
        )
        assert res is not None and res.archived is True
        assert tm_b.get_task_info(task_id) is None
        assert repo.waiting_for_task_id(TEAM, task_id) == []

        # Scenario 2: confirm_protocol1_custody_from_row (held_by_self + stop_requested=True)
        # on an unarchived FAILED task with an ACCESS_REQUEST_BLOCKER skips rebind, withdraws
        # own waiting requests with task-ended wording, and leaves foreign requests untouched
        # because stop_requested=True fails authoritatively_holds_custody.
        task_id_2 = "task-c21-held-stop-requested"
        worker_c, tm_c, token_c = _make_agent(
            db_path,
            agent_id="worker-c",
            agent_type="WebResearchAgent",
            task_id=task_id_2,
            awaiting_custody=True,
        )
        _seed_claimed_custody(custody_repo, task_id=task_id_2, holder_agent_id="worker-c")
        custody_repo.record_service_task_stop(team_id=TEAM, task_id=task_id_2, stop_id=f"stop_{task_id_2}", now=NOW)
        stop_row = custody_repo.get(TEAM, task_id_2)
        assert stop_row is not None and stop_row.stop_requested is True

        own_req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-c",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_c.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="C own request before stop_requested confirm",
            task_id=task_id_2,
        ).request
        foreign_req = requests.submit(
            requester=AgentPrincipal(
                agent_id="worker-prev",
                agent_type="WebResearchAgent",
                role=AGENT_ROLE_WORKER,
                team_id=TEAM,
                work_id=token_c.bound_to.id,
            ),
            person=PERSON,
            target=TARGET,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            reason="prev foreign request",
            task_id=task_id_2,
        ).request
        assert own_req is not None and foreign_req is not None
        record_human_interaction_blocker(
            tm_c,
            task_id_2,
            {"kind": ACCESS_REQUEST_BLOCKER, "request_ids": [own_req.request_id, foreign_req.request_id]},
        )
        # Simulate adopted already-FAILED task whose own request survived a crash before terminal callback.
        from custom_messages.enums import ProgressState

        info_c = tm_c.get_task_info(task_id_2)
        assert info_c is not None
        info_c.task.task_state.append((ProgressState.FAILED, NOW.isoformat()))
        info_c.state = ProgressState.FAILED
        tm_c.runtime_snapshot_coordinator._persist_runtime_state()

        applied_token = confirm_protocol1_custody_from_row(tm_c, task_id_2, stop_row)
        assert applied_token is not None

        own_after = repo.get_request(own_req.request_id)
        foreign_after = repo.get_request(foreign_req.request_id)
        assert own_after is not None
        assert own_after.status is AccessRequestStatus.WITHDRAWN
        assert own_after.decision_note == "The task ended (failed) first."
        assert foreign_after is not None
        assert foreign_after.requester_agent_id == "worker-prev"
        assert foreign_after.status is AccessRequestStatus.WAITING
    finally:
        cedar.close()
