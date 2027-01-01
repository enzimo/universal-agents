"""Regression tests for release/0.10 access leftovers (Gap 1 & Gap 2).

Gap 1: a multi-step ``set_up_tools`` call in a task whose earlier access
workflow completed publishes a fresh workflow instead of being refused and
leaving a waiting setup run behind; refusals leave no waiting setup run,
no waiting access request, and no new open workflow; crash replays preserve
every piece's workflow link; and ``AccessWorkflowRepository`` upgrades the
legacy ``UNIQUE(team_id, owner_id, source_task_id)`` constraint in place to
a partial unique index on open workflows.

Gap 2: archiving a ``stop_requested`` task withdraws every request still
waiting on it, including another agent's, with task-ended wording guarded by
``expected_requester_agent_id``; fail-closed custody branches preserve live
requests; finished-task recovery catches missed archive callbacks; and archives
without foreign waiting requests skip the custody lookup.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from uuid import uuid4

import pytest
from strands.interrupt import InterruptException

from access_control.entities import AgentPrincipal
from ua_kernel.agent_constants import AGENT_ROLE_WORKER
from access_control.requests import (
    CUSTODY_MOVE_WITHDRAWAL_REASON,
    SETUP_ABORTED_WITHDRAWAL_REASON,
    AccessRequests,
    HandDownRefused,
    is_custody_move_withdrawal,
    is_setup_aborted_withdrawal,
)
from custom_agents import access_request_runtime, access_runtime, tool_setup_run_runtime
from custom_agents.access_workflows import (
    OUTCOME_TASK_MOVED,
    OUTCOME_WITHDRAWN,
    WorkflowRequester,
    workflow_service_for,
)
from custom_agents.task_custody import load_archived_task_custody_row
from storage.team_custody_rules import ARCHIVE_CLEANUP_NONE, archived_task_request_cleanup_mode
from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER
from custom_agents.task_manager import TaskManager, confirm_protocol1_custody_from_row
from custom_agents.task_terminalization_runtime import finish_terminal_task_without_reply
from custom_agents.tool_setup_run_runtime import run_repository
from custom_messages.records.tool_setup_runs import (
    PIECE_ACCESS,
    RUN_STOPPED,
    RUN_WAITING,
    TASK_ENDED_STOP_REASON,
    TOOL_SETUP_RUN_KIND,
    ToolSetupRunV1,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessReviewChoice,
    GrantLifetime,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.access_workflow_v2 import (
    WorkflowPhase,
    WorkflowProgressV2,
    WorkflowProposalV2,
    WorkflowStepState,
)
from custom_messages.contracts.credentials_v1 import TOOL_SETUP_SIGN_IN, ToolSetupResultV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers.tool_setup import set_up_tools
from storage.access_workflow_repository import (
    WORKFLOW_TABLE,
    AccessWorkflowRepository,
    WorkflowConflict,
)
from storage.config import resolve_storage_settings
from storage.team_custody_fsm import STATE_CANCELLED, STATE_HANDED_BACK, STATE_QUEUED
from storage.team_custody_repository import TeamCustodyRepository
from storage.tool_setup_run_repository import ToolSetupRunRepository, run_repository_for_agent
from tests.access_workflow_support import BINARY, TEAM, ToolCall, needs_cedar, run_tool, use_signed_contexts
from tests.custody_access_support import make_custody_agent, seed_custody_row
from tests.task_work_support import bind_task
from tests.tool_setup_run_support import (
    GATEWAY_ROUTE,
    OWNER,
    broker_states,
    decide,
    gateway_result,
    lead_agent,
    pause_turn,
    people_side,
    sent_pages,
    the_run,
)
from tests.upgrade_schemas import is_vector_table, read_schema_statements

pytestmark = needs_cedar

GITHUB = "cli:github"
GOOGLE = "cli:google"
SIGNED_OUT = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}
SIGNED_IN = {"sign_in": {"state": "ready"}, "team_sign_in_app": "not_needed"}
SQLITE_010_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "upgrade" / "0.10-sqlite.sql"


@pytest.fixture(autouse=True)
def _signed(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


def _call_set_up_tools(agent: Any, tool_ids: list[str], tool_call: ToolCall, **kwargs: Any) -> dict[str, Any]:
    return run_tool(agent, set_up_tools, tool_ids, tool_call, **kwargs)


def _store(agent: Any) -> Any:
    return access_runtime.runtime_access(agent).service.store


def _add_sibling_task(lead: Any, *, task_id: str = "task-sibling", correlation_id: str = "corr-2") -> str:
    bind_task("task-lead")
    shared_ctx = lead.task_manager.get_task_info("task-lead").meta.gateway_context.task_context
    shared_context_id = access_runtime.verified_context_id(lead)
    assert shared_context_id
    sibling_meta = MessageMeta(conversation_id="conv-1", msg_correlation_id=correlation_id)
    sibling_meta.gateway_context = GatewayContext(
        task_context=shared_ctx, delivery_ref="dr_" + "B" * 43, canonical_user_id=OWNER.person_id
    )
    lead.task_manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id=GATEWAY_ROUTE),
        sibling_meta,
        owner_person_id=None,
    )
    return shared_context_id


def _install_crash_on_second_submit(lead: Any, monkeypatch: pytest.MonkeyPatch, msg: str = "SIGKILL before piece 2") -> tuple[Any, Any]:
    reqs = access_runtime.runtime_requests(lead)
    orig_submit = reqs.submit
    calls = 0

    def _crash(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise _SimulatedProcessCrash(msg)
        return orig_submit(*args, **kwargs)

    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _a: reqs)
    monkeypatch.setattr(reqs, "submit", _crash)
    return reqs, orig_submit


def _capability_step(tool_id: str, *, step_id: str | None = None, label: str | None = None) -> dict[str, Any]:
    name = label or ("GitHub" if tool_id == GITHUB else "Google" if tool_id == GOOGLE else tool_id)
    return {
        "step_id": step_id or f"access_{name.lower()}",
        "title": f"Access to {name}",
        "reason": f"Need read access to {name}.",
        "kind": "capability",
        "tool_access": [{"tool_id": tool_id, "level": "read"}],
        "success_criterion": f"{name} approved.",
    }


def _submit_capability_workflow(
    agent: Any,
    tools: list[str],
    *,
    task_id: str = "task-lead",
    key: str,
    context_id: str | None = None,
    requester_agent_id: str | None = None,
    target_agent_type: str = "TeamArchitect",
    title: str = "Capability workflow",
    include_work_step: bool = False,
    start_steps: list[str] | None = None,
) -> Any:
    steps = [_capability_step(tool) for tool in tools]
    if include_work_step:
        steps.append(
            {
                "step_id": "do_the_work",
                "title": "Do the work",
                "reason": "Finish the request.",
                "kind": "work",
                "depends_on": [step["step_id"] for step in steps],
                "success_criterion": "Done.",
            }
        )
    service = workflow_service_for(agent)
    record = service.submit(
        WorkflowProposalV2.model_validate(
            {
                "title": title,
                "goal": f"Set up {', '.join(tools)}.",
                "target_agent_type": target_agent_type,
                "steps": steps,
            }
        ),
        requester=WorkflowRequester(
            agent_id=requester_agent_id or agent.id,
            agent_type=target_agent_type,
            team_id=TEAM,
            person_id=OWNER.person_id,
            context_id=context_id if context_id is not None else access_runtime.verified_context_id(agent),
        ),
        task_id=task_id,
        idempotency_key=key,
        catalog=access_runtime.runtime_access(agent).catalog,
    )
    for step_id in start_steps or ():
        record = service.progress(record, WorkflowProgressV2(step_id=step_id, state="running", summary="Asking."))
    return record


def _insert_workflow_row(
    conn: Any,
    *,
    workflow_id: str,
    idempotency_key: str,
    source_task_id: str,
    phase: WorkflowPhase,
    source_context_id: str = "ctx-1",
    version: int = 1,
    event_sequence: int = 1,
    updated_at: str = "2026-01-01T00:00:00+00:00",
    param: str = "?",
) -> None:
    placeholders = ", ".join([param] * 13)
    conn.execute(
        f"INSERT INTO {WORKFLOW_TABLE} ("
        "workflow_id, owner_id, team_id, idempotency_key, proposal_digest, "
        "source_task_id, source_context_id, version, record_digest, phase, "
        "updated_at, payload_json, event_sequence"
        f") VALUES ({placeholders})",
        (
            workflow_id,
            OWNER.person_id,
            TEAM,
            idempotency_key,
            f"digest-{workflow_id}",
            source_task_id,
            source_context_id,
            version,
            f"rec-digest-{workflow_id}",
            phase.value,
            updated_at,
            "{}",
            event_sequence,
        ),
    )


def _publish_completed_workflow(
    agent: Any, *, task_id: str = "task-lead", key: str = "earlier-1", cancel: bool = False
) -> Any:
    """Publish a single-step workflow for ``task_id`` and close it (complete or cancelled)."""

    service = workflow_service_for(agent)
    catalog = access_runtime.runtime_access(agent).catalog
    proposal = WorkflowProposalV2.model_validate(
        {
            "title": "Earlier setup",
            "goal": "Finish an earlier step in this task.",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "done_step",
                    "title": "Earlier work",
                    "reason": "Closed before the later set_up_tools call.",
                    "kind": "work",
                    "optional": cancel,
                    "success_criterion": "Done.",
                }
            ],
        }
    )
    record = service.submit(
        proposal,
        requester=WorkflowRequester(
            agent_id=agent.id,
            agent_type=agent.named_agent_type,
            team_id=TEAM,
            person_id=OWNER.person_id,
            context_id=access_runtime.verified_context_id(agent),
        ),
        task_id=task_id,
        idempotency_key=key,
        catalog=catalog,
    )
    if cancel:
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="omitted", summary="Skipped."))
        assert record.phase is WorkflowPhase.CANCELLED
    else:
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="running", summary="Working."))
        record = service.progress(record, WorkflowProgressV2(step_id="done_step", state="complete", summary="Done."))
        assert record.phase is WorkflowPhase.COMPLETE
    return record


def _publish_workflow_with_denied_google_step(agent: Any, *, task_id: str, context_id: str | None) -> Any:
    """Create an open workflow whose capability step for ``cli:google`` has a denied request."""

    service = workflow_service_for(agent)
    record = _submit_capability_workflow(
        agent,
        [GITHUB, GOOGLE],
        task_id=task_id,
        key=f"denied-plan:{task_id}",
        context_id=context_id,
        title="Earlier two-tool plan",
        include_work_step=True,
        start_steps=["access_google"],
    )

    # Submit and deny a real Google access request linked to that step.
    bind_task(task_id)
    requests = access_runtime.runtime_requests(agent)
    principal, person, _active_task_id = access_runtime.task_access(agent, access_runtime.runtime_access(agent))
    outcome = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=GOOGLE),
        level=AccessLevel.READ,
        reason="Need Google read access.",
        task_id=task_id,
        tool_use_id=f"denied-google:{task_id}",
    )
    assert outcome.request is not None
    people_side(agent).decide(outcome.request.request_id, OWNER, AccessReviewChoice.DENY)
    service.record_denial(record.workflow_id, outcome.request.request_id)
    updated = service.repository.get(record.workflow_id)
    assert updated is not None and updated.phase is WorkflowPhase.FAILED
    assert updated.step("access_google").blocked_by_person is True
    return updated


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["completed_earlier", "cancelled_earlier"])
async def test_gap1_multi_step_set_up_tools_after_closed_workflow_publishes_fresh_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """Gap 1 reproduction: after an earlier workflow closes, multi-step set_up_tools publishes a fresh one."""

    lead = lead_agent(tmp_path)
    earlier = _publish_completed_workflow(lead, cancel=cancel)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    tool_call = ToolCall("tooluse-second-setup", "set_up_tools")
    with pytest.raises(InterruptException) as raised:
        _call_set_up_tools(lead, [GITHUB], tool_call, purpose="list your GitHub repositories")

    assert tool_call.reasons and tool_call.reasons[0]["kind"] == TOOL_SETUP_RUN_KIND
    run = the_run(lead)
    assert run.status == RUN_WAITING
    assert run.workflow_id and run.workflow_id != earlier.workflow_id

    service = workflow_service_for(lead)
    open_workflows = service.repository.for_task(task_id="task-lead", team_id=TEAM)
    assert [wf.workflow_id for wf in open_workflows] == [run.workflow_id]
    assert [step.step_id for step in open_workflows[0].steps] == ["access_github", "sign_in_github", "do_the_work"]

    await pause_turn(lead, raised.value.interrupt)
    [request] = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    [page] = sent_pages(lead)
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    await gateway_result(lead, page, "completed", account_label="octocat")
    steering = lead.turn_execution.pending_interrupt_responses["task-lead"]
    tool_call.response = steering.interrupt_responses[0]["response"]
    result = _call_set_up_tools(lead, [GITHUB], tool_call, purpose="list your GitHub repositories")
    assert result["status"] == "ready"
    assert result["workflow"]["workflow_id"] == run.workflow_id


def test_gap1_second_open_or_failed_workflow_still_conflicts(tmp_path: Path) -> None:
    """Only complete/cancelled workflows free the per-task slot; running and failed workflows still block."""

    lead = lead_agent(tmp_path)
    bind_task("task-lead")
    service = workflow_service_for(lead)
    catalog = access_runtime.runtime_access(lead).catalog
    context_id = access_runtime.verified_context_id(lead)
    failed = _publish_workflow_with_denied_google_step(lead, task_id="task-lead", context_id=context_id)
    assert failed.phase is WorkflowPhase.FAILED

    second = WorkflowProposalV2.model_validate(
        {
            "title": "Second open workflow",
            "goal": "Try to bypass the failed workflow.",
            "target_agent_type": "TeamArchitect",
            "steps": [
                {
                    "step_id": "work",
                    "title": "Work",
                    "reason": "Should conflict.",
                    "kind": "work",
                    "success_criterion": "Done.",
                }
            ],
        }
    )
    with pytest.raises(WorkflowConflict):
        service.submit(
            second,
            requester=WorkflowRequester(
                agent_id=lead.id,
                agent_type=lead.named_agent_type,
                team_id=TEAM,
                person_id=OWNER.person_id,
                context_id=context_id,
            ),
            task_id="task-lead",
            idempotency_key="second-open",
            catalog=catalog,
        )


def test_gap1_c01_attach_path_denied_second_piece_leaves_no_run_or_waiting_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01 (attach path): piece 2's step is denied on the task's workflow -> no setup run and no WAITING request."""

    lead = lead_agent(tmp_path)
    bind_task("task-lead")
    context_id = access_runtime.verified_context_id(lead)
    _publish_workflow_with_denied_google_step(lead, task_id="task-lead", context_id=context_id)
    before_request_ids = {r.request_id for r in _store(lead).list_requests(TEAM)}
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})

    result = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-c01-attach", "set_up_tools"),
        purpose="check GitHub and Google",
    )

    assert result["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    assert {r.request_id for r in _store(lead).list_requests(TEAM)} == before_request_ids


def test_gap1_c01_publish_path_sibling_denied_second_piece_leaves_no_run_request_or_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01 (publish path): sibling task in same signed context has denied step 2 -> no run, request, or new workflow."""

    lead = lead_agent(tmp_path)
    shared_context_id = _add_sibling_task(lead)
    sibling_wf = _publish_workflow_with_denied_google_step(
        lead, task_id="task-sibling", context_id=shared_context_id
    )
    before_request_ids = {r.request_id for r in _store(lead).list_requests(TEAM)}
    bind_task("task-lead")
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})

    result = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-c01-publish", "set_up_tools"),
        purpose="check GitHub and Google",
    )

    assert result["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    assert {r.request_id for r in _store(lead).list_requests(TEAM)} == before_request_ids
    assert workflow_service_for(lead).repository.for_task(task_id="task-lead", team_id=TEAM) == []
    assert [
        wf.workflow_id
        for wf in workflow_service_for(lead).repository.for_context(context_id=shared_context_id, team_id=TEAM)
    ] == [sibling_wf.workflow_id]


def test_gap1_c01_invalid_extra_steps_and_mid_submit_refusal_leave_no_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid extra_steps or an unexpected refusal on piece 2 leaves no waiting run or waiting request."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, GOOGLE: SIGNED_IN})

    # Invalid extra_steps refuses before persisting a setup run.
    bad = _call_set_up_tools(
        lead,
        [GITHUB],
        ToolCall("tooluse-bad-extra", "set_up_tools"),
        purpose="check GitHub",
        extra_steps=[{"step_id": "incomplete-step"}],
    )
    assert bad["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []

    # Simulate a concurrent denial racing between pre-check and piece 2's submit.
    original_submit = AccessRequests.submit
    calls = 0

    def _fail_second_submit(self: AccessRequests, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise HandDownRefused("Denied concurrently during setup.")
        return original_submit(self, *args, **kwargs)

    monkeypatch.setattr(AccessRequests, "submit", _fail_second_submit)
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
    raced = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-race-second", "set_up_tools"),
        purpose="check GitHub and Google",
    )
    assert raced["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    all_requests = _store(lead).list_requests(TEAM)
    assert len(all_requests) == 1
    assert all_requests[0].status is AccessRequestStatus.WITHDRAWN
    wf_repo = workflow_service_for(lead).repository
    assert wf_repo.for_task(task_id="task-lead", team_id=TEAM) == []
    stored_wfs = wf_repo.list_owned(owner_id=OWNER.person_id, team_id=TEAM, include_terminal=True)
    assert len(stored_wfs) == 1
    assert stored_wfs[0].phase is WorkflowPhase.CANCELLED
    assert all(step.state is WorkflowStepState.OMITTED for step in stored_wfs[0].steps)

    # A failure in ToolSetupRunRepository.create after publish and submit also leaves no leftovers.
    orig_create = ToolSetupRunRepository.create
    monkeypatch.setattr(AccessRequests, "submit", original_submit)
    monkeypatch.setattr(
        ToolSetupRunRepository,
        "create",
        lambda self, run: (_ for _ in ()).throw(RuntimeError("store write failed")),
    )
    create_failed = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-create-fail", "set_up_tools"),
        purpose="check GitHub and Google again",
    )
    assert create_failed["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    assert wf_repo.for_task(task_id="task-lead", team_id=TEAM) == []
    stored_after_create_fail = wf_repo.list_owned(owner_id=OWNER.person_id, team_id=TEAM, include_terminal=True)
    assert len(stored_after_create_fail) == 2
    assert all(wf.phase is WorkflowPhase.CANCELLED for wf in stored_after_create_fail)

    # On the attach path (an existing open workflow from before this call), a mid-submit refusal
    # withdraws this call's requests without cancelling the existing workflow.
    existing_wf = _submit_capability_workflow(
        lead,
        [GITHUB, GOOGLE],
        task_id="task-lead",
        key="existing-open-attach",
        title="Existing open workflow",
    )
    calls = 0
    monkeypatch.setattr(AccessRequests, "submit", _fail_second_submit)
    monkeypatch.setattr(ToolSetupRunRepository, "create", orig_create)
    attach_raced = _call_set_up_tools(
        lead,
        [GITHUB, GOOGLE],
        ToolCall("tooluse-attach-race", "set_up_tools"),
        purpose="attach to existing open workflow",
    )
    assert attach_raced["status"] == "refused"
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    refreshed_existing = wf_repo.get(existing_wf.workflow_id)
    assert refreshed_existing is not None and not refreshed_existing.terminal


class _SimulatedProcessCrash(BaseException):
    """Simulates an ungraceful process death (no ``except Exception`` rollback runs)."""


@pytest.mark.parametrize("fail_at", ["after_submit", "at_run_create"])
def test_gap1_c02_replay_after_crash_between_publish_and_create_matches_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    """C02: replaying the same tool call after a crash keeps workflow_step_id on all pieces (access + sign-in)."""

    # Baseline: uninterrupted run for comparison.
    clean_lead = lead_agent(tmp_path / "clean")
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    with pytest.raises(InterruptException):
        _call_set_up_tools(
            clean_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )
    clean_run = the_run(clean_lead)
    clean_wf = workflow_service_for(clean_lead).repository.get(clean_run.workflow_id)
    assert clean_wf is not None

    # Crashed run: simulate a crash after service.submit or during repository.create.
    crash_lead = lead_agent(tmp_path / "crash")
    service = workflow_service_for(crash_lead)
    orig_submit = service.submit_with_status
    orig_create = ToolSetupRunRepository.create
    failed_once = False

    if fail_at == "after_submit":
        def _crash_after_submit(*args: Any, **kwargs: Any) -> Any:
            nonlocal failed_once
            record = orig_submit(*args, **kwargs)
            if not failed_once:
                failed_once = True
                raise _SimulatedProcessCrash("simulated crash after workflow submit")
            return record

        monkeypatch.setattr(service, "submit_with_status", _crash_after_submit)
    else:
        def _crash_at_create(self: ToolSetupRunRepository, run: Any) -> Any:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise _SimulatedProcessCrash("simulated crash before run create")
            return orig_create(self, run)

        monkeypatch.setattr(ToolSetupRunRepository, "create", _crash_at_create)

    with pytest.raises(_SimulatedProcessCrash, match="simulated crash"):
        _call_set_up_tools(
            crash_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )
    assert run_repository(crash_lead).for_task(team_id=TEAM, task_id="task-lead") == []

    # Replay the exact same tool call (same tool_use_id).
    with pytest.raises(InterruptException):
        _call_set_up_tools(
            crash_lead,
            [GITHUB],
            ToolCall("tooluse-c02", "set_up_tools"),
            purpose="list your GitHub repositories",
        )

    replayed_run = the_run(crash_lead)
    replayed_wf = workflow_service_for(crash_lead).repository.get(replayed_run.workflow_id)
    assert replayed_wf is not None
    assert replayed_run.workflow_announced == clean_run.workflow_announced
    assert replayed_run.notes == clean_run.notes

    def _piece_shape(run: Any) -> list[tuple[str, str, str | None, str]]:
        return [(p.piece_id, p.kind, p.workflow_step_id, p.status) for p in run.pieces]

    assert _piece_shape(replayed_run) == _piece_shape(clean_run)
    sign_in_piece = next(p for p in replayed_run.pieces if p.kind == TOOL_SETUP_SIGN_IN)
    access_piece = next(p for p in replayed_run.pieces if p.kind == PIECE_ACCESS)
    assert sign_in_piece.workflow_step_id == "sign_in_github"
    assert access_piece.workflow_step_id == "access_github"
    assert [s.state for s in replayed_wf.steps] == [s.state for s in clean_wf.steps]
    assert replayed_wf.step("access_github").state is WorkflowStepState.WAITING


@pytest.mark.asyncio
async def test_f1_rollback_on_existing_or_sibling_running_step_allows_retry_and_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: a set_up_tools rollback withdraws with setup_aborted outcome so an existing or sibling step can still complete."""

    # Case 1: attach path with existing workflow steps already RUNNING.
    lead = lead_agent(tmp_path / "attach")
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
    service = workflow_service_for(lead)
    wf = _submit_capability_workflow(
        lead,
        [GITHUB, GOOGLE],
        task_id="task-lead",
        key="f1-attach-running",
        title="Existing running workflow",
        start_steps=["access_github", "access_google"],
    )

    orig_submit = AccessRequests.submit
    calls = 0

    def _fail_second(self: AccessRequests, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise HandDownRefused("Concurrent refusal on piece 2.")
        return orig_submit(self, *args, **kwargs)

    monkeypatch.setattr(AccessRequests, "submit", _fail_second)
    first = _call_set_up_tools(lead, [GITHUB, GOOGLE], ToolCall("tu-f1-1", "set_up_tools"), purpose="check both")
    assert first["status"] == "refused"
    # A second rollback on the same running step also stays replaceable by a single later approval.
    calls = 0
    second = _call_set_up_tools(lead, [GITHUB, GOOGLE], ToolCall("tu-f1-1b", "set_up_tools"), purpose="check both")
    assert second["status"] == "refused"
    monkeypatch.setattr(AccessRequests, "submit", orig_submit)

    after_rollback = service.repository.get(wf.workflow_id)
    assert after_rollback is not None
    gh_ev = next(s for s in service.evidence(after_rollback) if s["step_id"] == "access_github")
    assert gh_ev["unsuccessful_request_ids"] == []
    assert gh_ev["reason_code"] == "setup_call_aborted"
    assert gh_ev["requests"][0]["outcome"] == "setup_aborted"
    rolled_back_req = _store(lead).get_request(gh_ev["request_ids"][0])
    assert rolled_back_req is not None and is_setup_aborted_withdrawal(rolled_back_req)
    # Completing before any approved replacement is still refused.
    with pytest.raises(WorkflowConflict, match="could not start"):
        service.trusted_progress(
            after_rollback,
            WorkflowProgressV2(step_id="access_github", state="complete", summary="Premature."),
            code="access_approved",
        )

    # Retry, approve both requests, and verify both steps complete cleanly.
    with pytest.raises(InterruptException) as raised:
        _call_set_up_tools(lead, [GITHUB, GOOGLE], ToolCall("tu-f1-2", "set_up_tools"), purpose="check both")
    await pause_turn(lead, raised.value.interrupt)
    for req in _store(lead).waiting_for_task_id(TEAM, "task-lead"):
        await decide(lead, req.request_id, AccessReviewChoice.APPROVE_TASK)
    final_wf = service.repository.get(wf.workflow_id)
    assert final_wf is not None
    assert final_wf.phase is WorkflowPhase.COMPLETE
    assert all(step.state is WorkflowStepState.COMPLETE for step in final_wf.steps)

    # Case 2: publish path with a sibling workflow sharing the same signed context.
    lead2 = lead_agent(tmp_path / "sibling")
    shared_context_id = _add_sibling_task(lead2, correlation_id="corr-f1-sib")
    svc2 = workflow_service_for(lead2)
    sib_wf = _submit_capability_workflow(
        lead2,
        [GITHUB],
        task_id="task-sibling",
        key="f1-sibling-running",
        context_id=shared_context_id,
        title="Sibling running workflow",
        start_steps=["access_github"],
    )
    bind_task("task-lead")
    calls = 0
    monkeypatch.setattr(AccessRequests, "submit", _fail_second)
    raced_sib = _call_set_up_tools(lead2, [GITHUB, GOOGLE], ToolCall("tu-f1-sib-1", "set_up_tools"), purpose="both")
    assert raced_sib["status"] == "refused"
    monkeypatch.setattr(AccessRequests, "submit", orig_submit)

    with pytest.raises(InterruptException):
        _call_set_up_tools(lead2, [GITHUB], ToolCall("tu-f1-sib-2", "set_up_tools"), purpose="github")
    [waiting_req] = _store(lead2).waiting_for_task_id(TEAM, "task-lead")
    people_side(lead2).decide(waiting_req.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)
    sib_refreshed = svc2.repository.get(sib_wf.workflow_id)
    assert sib_refreshed is not None
    sib_done = svc2.trusted_progress(
        sib_refreshed,
        WorkflowProgressV2(step_id="access_github", state="complete", summary="Approved."),
        code="access_approved",
    )
    assert sib_done.phase is WorkflowPhase.COMPLETE


@pytest.mark.parametrize("mode", ["after_trusted_progress_cancel", "after_run_create_rollback"])
def test_f5_replay_after_rollback_starts_fresh_without_cancelled_workflow_or_false_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """F5 (FAN-7, FAO-2): replaying the same tool_use_id after rollback creates a fresh open workflow and request."""

    lead = lead_agent(tmp_path)
    wf_service = workflow_service_for(lead)
    failed_once = False
    if mode == "after_trusted_progress_cancel":
        broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
        tools = [GITHUB, GOOGLE]
        orig_tp = wf_service.trusted_progress

        def _fail_tp(*args: Any, **kwargs: Any) -> Any:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise RuntimeError("transient trusted_progress error")
            return orig_tp(*args, **kwargs)

        monkeypatch.setattr(wf_service, "trusted_progress", _fail_tp)
    else:
        broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
        tools = [GITHUB]
        orig_create = ToolSetupRunRepository.create

        def _fail_create(self: ToolSetupRunRepository, run: Any) -> Any:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                raise RuntimeError("transient store write error")
            return orig_create(self, run)

        monkeypatch.setattr(ToolSetupRunRepository, "create", _fail_create)

    call = ToolCall(f"tu-f5-{mode}", "set_up_tools")
    first = _call_set_up_tools(lead, tools, call, purpose="check tools")
    assert first["status"] == "refused"
    [cancelled_wf] = wf_service.repository.list_owned(
        owner_id=OWNER.person_id, team_id=TEAM, include_terminal=True
    )
    assert cancelled_wf.phase is WorkflowPhase.CANCELLED

    with pytest.raises(InterruptException):
        _call_set_up_tools(lead, tools, call, purpose="check tools")

    replayed = the_run(lead)
    assert replayed.status == RUN_WAITING
    assert replayed.workflow_id is not None and replayed.workflow_id != cancelled_wf.workflow_id
    fresh_wf = wf_service.repository.get(replayed.workflow_id)
    assert fresh_wf is not None and fresh_wf.phase is WorkflowPhase.WAITING
    waiting_reqs = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    assert len(waiting_reqs) == len(tools)
    assert set(fresh_wf.linked_request_ids()) == {req.request_id for req in waiting_reqs}


@pytest.mark.parametrize("crash_point", ["before_piece2_submit", "before_run_create"])
def test_f5_crash_replay_piece1_denied_leaves_no_orphan_and_preserves_denial_on_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    crash_point: str,
) -> None:
    """F5 (FAN-3, SEC-1, C13, C14): crash replay after piece 1 denied withdraws waiting siblings, logs denial-record errors, and preserves denial on rollback."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
    call = ToolCall(f"tu-f5-denied-{crash_point}", "set_up_tools")
    orig_create = ToolSetupRunRepository.create

    if crash_point == "before_piece2_submit":
        reqs, orig_submit = _install_crash_on_second_submit(lead, monkeypatch)
    else:
        reqs = access_runtime.runtime_requests(lead)
        orig_submit = reqs.submit
        monkeypatch.setattr(
            ToolSetupRunRepository,
            "create",
            lambda self, run: (_ for _ in ()).throw(_SimulatedProcessCrash("SIGKILL before run create")),
        )

    with pytest.raises(_SimulatedProcessCrash):
        _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")

    monkeypatch.setattr(reqs, "submit", orig_submit)
    monkeypatch.setattr(ToolSetupRunRepository, "create", orig_create)
    service = workflow_service_for(lead)
    [wf] = service.repository.for_task(task_id="task-lead", team_id=TEAM)
    waiting_before = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    req_gh = next(r for r in waiting_before if r.target.id == GITHUB)

    if crash_point == "before_run_create":
        # C13: both requests were already WAITING before the crash; deny piece 1 and replay directly.
        req_google = next(r for r in waiting_before if r.target.id == GOOGLE)
        assert len(waiting_before) == 2
        people_side(lead).decide(req_gh.request_id, OWNER, AccessReviewChoice.DENY)

        replayed = _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")
        assert replayed["status"] == "not_ready"
        [stored_run] = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
        assert stored_run.status == RUN_STOPPED
        assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []

        google_after = _store(lead).get_request(req_google.request_id)
        assert google_after is not None
        assert google_after.status is AccessRequestStatus.WITHDRAWN
        assert google_after.decision_note == SETUP_ABORTED_WITHDRAWAL_REASON
        assert is_setup_aborted_withdrawal(google_after) is True

        wf_after = service.repository.get(wf.workflow_id)
        assert wf_after is not None and wf_after.phase is WorkflowPhase.FAILED
        assert wf_after.step("access_github").state is WorkflowStepState.FAILED
        assert wf_after.step("access_github").blocked_by_person is True
        assert wf_after.step("access_google").blocked_by_person is False
        google_ev = next(s for s in service.evidence(wf_after) if s["step_id"] == "access_google")
        assert google_ev["unsuccessful_request_ids"] == []
        return

    assert len(waiting_before) == 1
    people_side(lead).decide(req_gh.request_id, OWNER, AccessReviewChoice.DENY)
    service.record_denial(wf.workflow_id, req_gh.request_id)

    # SEC-1 + C14: replay hits a transient error at repository.create (and record_denial fails once) ->
    # denial-record failure is logged, and rollback must NOT erase the denial.
    orig_record_denial = service.record_denial
    monkeypatch.setattr(
        service,
        "record_denial",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("denial write glitch")),
    )
    monkeypatch.setattr(
        ToolSetupRunRepository,
        "create",
        lambda self, run: (_ for _ in ()).throw(RuntimeError("transient store error")),
    )
    with caplog.at_level(logging.WARNING, logger="custom_tools.providers.tool_setup"):
        errored = _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")
    assert errored["status"] == "refused"
    assert any(
        "event=tool_setup_replay_denial_record_failed" in rec.getMessage()
        and wf.workflow_id in rec.getMessage()
        and req_gh.request_id in rec.getMessage()
        for rec in caplog.records
    )
    monkeypatch.setattr(service, "record_denial", orig_record_denial)

    wf_after = service.repository.get(wf.workflow_id)
    assert wf_after is not None and wf_after.phase is WorkflowPhase.FAILED
    assert wf_after.step("access_github").state is WorkflowStepState.FAILED
    assert wf_after.step("access_github").blocked_by_person is True
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []

    # Direct cancel_aborted also leaves denied steps intact so the workflow stays FAILED.
    after_cancel_aborted = service.cancel_aborted(wf.workflow_id, summary="aborted", code="setup_aborted")
    assert after_cancel_aborted is not None and after_cancel_aborted.phase is WorkflowPhase.FAILED
    assert after_cancel_aborted.step("access_github").blocked_by_person is True

    # Fresh request for GITHUB in the same task is still refused.
    bind_task("task-lead")
    principal, person, _ = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
    with pytest.raises(HandDownRefused, match="denied"):
        reqs.submit(
            requester=principal,
            person=person,
            target=TargetRefV1(kind=TargetKind.TOOL, id=GITHUB),
            level=AccessLevel.READ,
            reason="ask again",
            task_id="task-lead",
            tool_use_id="tu-reask-gh",
        )

    # FAN-3: replay succeeds at repository.create -> RUN_STOPPED, not_ready, ZERO orphan waiting requests for GOOGLE.
    monkeypatch.setattr(ToolSetupRunRepository, "create", orig_create)
    replayed = _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")
    assert replayed["status"] == "not_ready"
    [stored_run] = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert stored_run.status == RUN_STOPPED
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []


def test_c12_crash_replay_rollback_clears_prior_waiting_and_cancels_own_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C12: a replayed set_up_tools call that rolls back withdraws earlier waiting requests, cancels its own workflow, and recovers on next replay."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_IN, GOOGLE: SIGNED_IN})
    call = ToolCall("tu-c12-replay-rollback", "set_up_tools")
    orig_create = ToolSetupRunRepository.create
    reqs, orig_submit = _install_crash_on_second_submit(lead, monkeypatch, "SIGKILL after piece 1")
    with pytest.raises(_SimulatedProcessCrash):
        _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")

    service = workflow_service_for(lead)
    [wf_first] = service.repository.for_task(task_id="task-lead", team_id=TEAM)
    [prior_req] = _store(lead).waiting_for_task_id(TEAM, "task-lead")

    # Replay hits a transient error at repository.create -> both reused and new requests are withdrawn
    # with setup_aborted, the call's own unstarted workflow is cancelled, and no setup run exists.
    monkeypatch.setattr(reqs, "submit", orig_submit)
    monkeypatch.setattr(
        ToolSetupRunRepository,
        "create",
        lambda self, run: (_ for _ in ()).throw(RuntimeError("transient store error")),
    )
    refused = _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")
    assert refused["status"] == "refused"
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    prior_after = _store(lead).get_request(prior_req.request_id)
    assert prior_after is not None
    assert prior_after.status is AccessRequestStatus.WITHDRAWN
    assert is_setup_aborted_withdrawal(prior_after) is True
    assert service.repository.for_task(task_id="task-lead", team_id=TEAM) == []
    wf_first_after = service.repository.get(wf_first.workflow_id)
    assert wf_first_after is not None and wf_first_after.phase is WorkflowPhase.CANCELLED
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []

    # A subsequent replay advances to :retry1 and opens a fresh workflow and requests cleanly.
    monkeypatch.setattr(ToolSetupRunRepository, "create", orig_create)
    with pytest.raises(InterruptException):
        _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check both")
    replayed_run = the_run(lead)
    assert replayed_run.status == RUN_WAITING
    assert replayed_run.workflow_id is not None and replayed_run.workflow_id != wf_first.workflow_id
    fresh_wf = service.repository.get(replayed_run.workflow_id)
    assert fresh_wf is not None and fresh_wf.phase is WorkflowPhase.WAITING
    waiting_reqs = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    assert len(waiting_reqs) == 2
    assert set(fresh_wf.linked_request_ids()) == {r.request_id for r in waiting_reqs}

    # Defense in depth: cancel_aborted leaves a workflow with an already-COMPLETE step open
    # rather than omitting its remaining steps into WorkflowPhase.COMPLETE, and logs a warning (C15).
    gh_req = next(r for r in waiting_reqs if r.target.id == GITHUB)
    people_side(lead).decide(gh_req.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)
    fresh_wf = service.trusted_progress(
        service.repository.get(fresh_wf.workflow_id),
        WorkflowProgressV2(step_id="access_github", state="complete", summary="Approved."),
        code="access_approved",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_workflows"):
        untouched = service.cancel_aborted(fresh_wf.workflow_id, summary="aborted", code="setup_aborted")
    assert untouched is not None
    assert untouched.phase is not WorkflowPhase.COMPLETE
    assert untouched.phase is WorkflowPhase.WAITING
    assert untouched.step("access_github").state is WorkflowStepState.COMPLETE
    assert untouched.step("access_google").state is WorkflowStepState.WAITING
    assert any(
        "event=workflow_cancel_aborted_kept_open" in rec.getMessage()
        and fresh_wf.workflow_id in rec.getMessage()
        and "complete_step_ids=access_github" in rec.getMessage()
        for rec in caplog.records
    )


def test_f5_crash_replay_piece1_approved_resumes_own_workflow_without_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5 (FAN-4): crash replay after piece 1 approved resumes W1, completes step 1, and waits for remaining pieces."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, GOOGLE: SIGNED_IN})
    call = ToolCall("tu-f5-approved", "set_up_tools")

    reqs, orig_submit = _install_crash_on_second_submit(lead, monkeypatch)
    with pytest.raises(_SimulatedProcessCrash):
        _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check GitHub and Google")

    service = workflow_service_for(lead)
    [wf] = service.repository.for_task(task_id="task-lead", team_id=TEAM)
    [req_gh] = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    people_side(lead).decide(req_gh.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)

    monkeypatch.setattr(reqs, "submit", orig_submit)
    with pytest.raises(InterruptException):
        _call_set_up_tools(lead, [GITHUB, GOOGLE], call, purpose="check GitHub and Google")

    stored_run = the_run(lead)
    assert stored_run.status == RUN_WAITING
    assert stored_run.workflow_id == wf.workflow_id
    step_links = {(p.tool_id, p.kind): p.workflow_step_id for p in stored_run.pieces}
    assert step_links[(GITHUB, TOOL_SETUP_SIGN_IN)] == "sign_in_github"
    assert step_links[(GOOGLE, PIECE_ACCESS)] == "access_google"
    refreshed = service.repository.get(wf.workflow_id)
    assert refreshed is not None
    assert refreshed.step("access_github").state is WorkflowStepState.COMPLETE
    assert refreshed.step("access_google").state is WorkflowStepState.WAITING
    [waiting_google] = _store(lead).waiting_for_task_id(TEAM, "task-lead")
    assert waiting_google.target.id == GOOGLE
    assert waiting_google.request_id in refreshed.step("access_google").request_ids


@pytest.mark.own_database
def test_gap1_c05_sqlite_upgrade_matches_fresh_schema_preserves_rows_and_skips_second_rebuild(
    tmp_path: Path,
) -> None:
    """C05: upgraded 0.10 SQLite schema matches fresh, keeps rows + event_sequence, and does no second rebuild."""

    fresh_db = tmp_path / "fresh.db"
    fresh_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(fresh_db)}})
    AccessWorkflowRepository(fresh_settings)

    upgraded_db = tmp_path / "upgraded.db"
    with sqlite3.connect(upgraded_db) as conn:
        for stmt in read_schema_statements(SQLITE_010_FIXTURE):
            if not is_vector_table(stmt):
                conn.execute(stmt)
        # Seed a completed workflow with non-zero event_sequence before upgrade.
        _insert_workflow_row(
            conn,
            workflow_id="wf-old-complete",
            idempotency_key="task-1:old-key",
            source_task_id="task-1",
            phase=WorkflowPhase.COMPLETE,
            version=3,
            event_sequence=7,
        )
        conn.commit()

    upgraded_settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(upgraded_db)}})
    AccessWorkflowRepository(upgraded_settings)

    def _schema_signature(db_path: Path) -> list[tuple[str, str, str]]:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE tbl_name = ? AND sql IS NOT NULL ORDER BY type, name",
                (WORKFLOW_TABLE,),
            ).fetchall()
        return [(str(t), str(n), " ".join(str(s).split())) for t, n, s in rows]

    assert _schema_signature(upgraded_db) == _schema_signature(fresh_db)

    # Existing row including event_sequence survived, and a new open workflow for the same task is allowed.
    with sqlite3.connect(upgraded_db) as conn:
        row = conn.execute(
            f"SELECT workflow_id, phase, event_sequence FROM {WORKFLOW_TABLE} WHERE workflow_id = ?",
            ("wf-old-complete",),
        ).fetchone()
        assert row == ("wf-old-complete", WorkflowPhase.COMPLETE.value, 7)
        _insert_workflow_row(
            conn,
            workflow_id="wf-new-open",
            idempotency_key="task-1:new-key",
            source_task_id="task-1",
            phase=WorkflowPhase.RUNNING,
            updated_at="2026-01-02T00:00:00+00:00",
        )
        with pytest.raises(sqlite3.IntegrityError):
            _insert_workflow_row(
                conn,
                workflow_id="wf-second-open",
                idempotency_key="task-1:second-open",
                source_task_id="task-1",
                phase=WorkflowPhase.RUNNING,
                updated_at="2026-01-03T00:00:00+00:00",
            )
        conn.commit()

    # Second open must not issue any rebuild DDL.
    traced: list[str] = []
    orig_connect = AccessWorkflowRepository._connect

    def _traced_connect(self: AccessWorkflowRepository) -> Any:
        conn = orig_connect(self)
        conn._raw.set_trace_callback(traced.append)
        return conn

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AccessWorkflowRepository, "_connect", _traced_connect)
        AccessWorkflowRepository(upgraded_settings)

    assert traced, "the second open must be recorded for this check to mean anything"
    assert not any("ALTER TABLE" in stmt or "DROP TABLE" in stmt or "_legacy" in stmt for stmt in traced)


# -- Gap 2: archiving a stop_requested task withdraws another agent's waiting requests --------

GAP2_NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
GAP2_TARGET = TargetRefV1(kind=TargetKind.TOOL, id="cli:github")


def _make_custody_agent(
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
        person_id=OWNER.person_id,
        roles=OWNER.roles,
        cedar_binary=BINARY,
        agent_type=agent_type,
        lead=lead,
        task_id=task_id,
        awaiting_custody=awaiting_custody,
        problem_statement="gap2",
        logger_name="test.access_leftovers",
    )


def _seed_custody_row(
    db_path: Path,
    *,
    task_id: str,
    holder_agent_id: str | None = None,
    agent_type: str = "WebResearchAgent",
    stop_requested: bool = False,
    state: str | None = None,
) -> TeamCustodyRepository:
    return seed_custody_row(
        db_path,
        team_id=TEAM,
        person_id=OWNER.person_id,
        now=GAP2_NOW,
        task_id=task_id,
        holder_agent_id=holder_agent_id,
        agent_type=agent_type,
        stop_requested=stop_requested,
        state=state,
    )


def _submit_waiting_request(
    agent: Any,
    *,
    requester_agent_id: str,
    task_id: str,
    work_id: str,
    level: AccessLevel = AccessLevel.READ,
    reason: str = "need GitHub access",
) -> Any:
    requests = access_runtime.runtime_requests(agent)
    outcome = requests.submit(
        requester=AgentPrincipal(
            agent_id=requester_agent_id,
            agent_type="WebResearchAgent",
            role=AGENT_ROLE_WORKER,
            team_id=TEAM,
            work_id=work_id,
        ),
        person=OWNER,
        target=GAP2_TARGET,
        level=level,
        lifetime=GrantLifetime.TASK,
        reason=reason,
        task_id=task_id,
    )
    assert outcome.request is not None
    assert outcome.request.status is AccessRequestStatus.WAITING
    return outcome.request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "archive_path",
    ["confirm_then_finish_terminalization", "finish_without_reply", "direct_cancel"],
)
async def test_gap2_archiving_stop_requested_task_withdraws_foreign_waiting_request(
    tmp_path: Path, archive_path: str
) -> None:
    """Gap 2 reproduction: archiving a stop_requested task withdraws another agent's waiting request with task-ended wording."""

    db_path = tmp_path / f"gap2_{archive_path}.db"
    task_id = f"task-gap2-{archive_path}"
    worker, tm, token = _make_custody_agent(
        db_path,
        agent_id="worker-cur",
        task_id=task_id,
        awaiting_custody=(archive_path != "direct_cancel"),
    )
    custody_repo = _seed_custody_row(
        db_path,
        task_id=task_id,
        holder_agent_id="worker-cur",
        stop_requested=True,
    )
    stop_row = custody_repo.get(TEAM, task_id)
    assert stop_row is not None and stop_row.stop_requested is True

    # Link a real workflow step so we also verify the withdrawal keeps blocking as OUTCOME_WITHDRAWN.
    wf_service = workflow_service_for(worker)
    wf = _submit_capability_workflow(
        worker,
        [GITHUB],
        task_id=task_id,
        key=f"gap2-wf:{task_id}",
        context_id=token.bound_to.id,
        requester_agent_id="worker-prev",
        target_agent_type="WebResearchAgent",
        title="Stopped task workflow",
        start_steps=["access_github"],
    )

    bind_task(task_id)
    foreign_req = _submit_waiting_request(
        worker,
        requester_agent_id="worker-prev",
        task_id=task_id,
        work_id=token.bound_to.id,
        reason="predecessor request left waiting",
    )
    record_human_interaction_blocker(
        tm,
        task_id,
        {"kind": ACCESS_REQUEST_BLOCKER, "access_request_ids": [foreign_req.request_id]},
    )

    if archive_path == "confirm_then_finish_terminalization":
        info = tm.get_task_info(task_id)
        assert info is not None
        info.task.task_state.append((ProgressState.FAILED, GAP2_NOW.isoformat()))
        info.state = ProgressState.FAILED
        tm.runtime_snapshot_coordinator._persist_runtime_state()

        assert confirm_protocol1_custody_from_row(tm, task_id, stop_row) is not None
        # Before archive, confirm-time cleanup still leaves foreign request waiting (PR #280 test_c21).
        before_archive = _store(worker).get_request(foreign_req.request_id)
        assert before_archive is not None and before_archive.status is AccessRequestStatus.WAITING

        res = tm.finish_task_terminalization(
            task_id,
            reason="stop_requested_archive",
            timestamp=GAP2_NOW.isoformat(),
            review_objective=False,
            spaced_pass=False,
            defer_archive_until_notified=False,
        )
        assert res is not None and res.archived is True
        expected_note = "The task ended (failed) first."
    elif archive_path == "finish_without_reply":
        tm.fail_task(
            task_id,
            "Stopped by person.",
            GAP2_NOW.isoformat(),
            defer_archive_until_notified=True,
        )
        assert await finish_terminal_task_without_reply(worker, task_id, outcome="custody_stop_requested") is True
        expected_note = "The task ended (failed) first."
    else:
        assert tm.cancel_task(task_id, "stop_requested_cancel", GAP2_NOW.isoformat()) is True
        expected_note = "The task ended (cancelled) first."

    assert tm.get_task_info(task_id) is None
    assert _store(worker).waiting_for_task_id(TEAM, task_id) == []
    after = _store(worker).get_request(foreign_req.request_id)
    assert after is not None
    assert after.status is AccessRequestStatus.WITHDRAWN
    assert after.decision_note == expected_note
    assert is_custody_move_withdrawal(after) is False
    assert after.requester_agent_id == "worker-prev"
    refreshed_wf = wf_service.repository.get(wf.workflow_id)
    assert refreshed_wf is not None
    step_evidence = wf_service.evidence(refreshed_wf)[0]
    assert step_evidence["requests"][0]["outcome"] == OUTCOME_WITHDRAWN
    assert step_evidence["unsuccessful_request_ids"] == [foreign_req.request_id]


@pytest.mark.parametrize(
    "case",
    [
        "claimed_by_other_live_agent",
        "queued_without_stop",
        "handed_back_without_stop",
        "no_custody_row",
        "custody_store_error",
    ],
)
def test_gap2_c04_archive_cleanup_fail_closed_negative_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """C04 + C10 + F9(EA-3): fail-closed custody branches leave another agent's waiting request untouched on archive AND recovery."""

    db_path = tmp_path / f"gap2_neg_{case}.db"
    task_id = f"task-neg-{case}"
    worker, tm, token = _make_custody_agent(
        db_path,
        agent_id="worker-stale",
        task_id=task_id,
        awaiting_custody=False,
    )
    if case == "claimed_by_other_live_agent":
        _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-live", stop_requested=False)
    elif case == "queued_without_stop":
        _seed_custody_row(db_path, task_id=task_id, holder_agent_id=None, stop_requested=False, state=STATE_QUEUED)
    elif case == "handed_back_without_stop":
        _seed_custody_row(
            db_path, task_id=task_id, holder_agent_id="worker-live", stop_requested=False, state=STATE_HANDED_BACK
        )
    elif case == "custody_store_error":
        _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-stale", stop_requested=True)
        monkeypatch.setattr(
            tm.runtime_state_store,
            "get_team_custody_states",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("custody store offline")),
        )

    foreign_req = _submit_waiting_request(
        worker,
        requester_agent_id="worker-live",
        task_id=task_id,
        work_id=token.bound_to.id,
        reason="live holder request must survive stale archive",
    )

    assert tm.cancel_task(task_id, "stale_archive", GAP2_NOW.isoformat()) is True
    assert tm.get_task_info(task_id) is None

    after = _store(worker).get_request(foreign_req.request_id)
    assert after is not None
    assert after.status is AccessRequestStatus.WAITING
    assert after.requester_agent_id == "worker-live"

    # C10: finished-task recovery uses the exact same fail-closed custody rule as archive cleanup.
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        withdrawn = access_runtime.withdraw_requests_of_finished_tasks(
            access_runtime.runtime_requests(worker),
            tm.task_archive_repository,
            runtime_state_store=tm.runtime_state_store,
        )
    assert withdrawn == []
    after_recovery = _store(worker).get_request(foreign_req.request_id)
    assert after_recovery is not None
    assert after_recovery.status is AccessRequestStatus.WAITING
    assert after_recovery.requester_agent_id == "worker-live"
    if case == "no_custody_row":
        assert any(
            "event=finished_task_request_no_custody_row" in rec.getMessage()
            and foreign_req.request_id in rec.getMessage()
            and task_id in rec.getMessage()
            for rec in caplog.records
        )
        # EA-3: pin the empty-team fail-closed guard directly on load_archived_task_custody_row.
        _seed_custody_row(db_path, task_id="task-empty-team", holder_agent_id="worker-stale", stop_requested=True)
        empty_team_agent = SimpleNamespace(id="worker-stale", team_id="", task_manager=tm)
        row_empty, failed_empty = load_archived_task_custody_row(empty_team_agent, "task-empty-team")
        assert row_empty is None and failed_empty is True
        assert (
            archived_task_request_cleanup_mode(
                row_empty,
                archiving_agent_id="worker-stale",
                requester_agent_id="worker-stale",
                custody_lookup_failed=failed_empty,
            )
            == ARCHIVE_CLEANUP_NONE
        )
        # C06: archiving a task with nothing waiting skips team_services_task_custody altogether.
        clean_worker, clean_tm, _ = _make_custody_agent(
            tmp_path / "gap2_c06_clean.db", agent_id="worker-clean", task_id="task-c06-clean"
        )
        custody_calls: list[str] = []
        monkeypatch.setattr(
            clean_tm.runtime_state_store,
            "get_team_custody_states",
            lambda team_id, task_ids: custody_calls.extend(task_ids) or {},
        )
        assert clean_tm.cancel_task("task-c06-clean", "clean_archive", GAP2_NOW.isoformat()) is True
        assert custody_calls == []


def test_gap2_c04_archive_cleanup_cas_race_rebound_request_stays_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C04 CAS guard: a foreign request rebound to a third agent before withdrawal stays WAITING."""

    db_path = tmp_path / "gap2_cas_race.db"
    task_id = "task-gap2-cas"
    worker, tm, token = _make_custody_agent(
        db_path,
        agent_id="worker-cur",
        task_id=task_id,
        awaiting_custody=False,
    )
    _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-cur", stop_requested=True)
    foreign_req = _submit_waiting_request(
        worker,
        requester_agent_id="worker-prev",
        task_id=task_id,
        work_id=token.bound_to.id,
        reason="rebound mid-cleanup",
    )
    store = _store(worker)
    orig_waiting = store.waiting_for_task_id
    rebound_once = False

    def _rebind_after_read(team_id: str, tid: str) -> list[Any]:
        nonlocal rebound_once
        rows = orig_waiting(team_id, tid)
        if not rebound_once and tid == task_id:
            rebound_once = True
            moved = store.rebind_requests(
                TEAM,
                [foreign_req.request_id],
                agent_type="WebResearchAgent",
                to_agent_id="worker-third",
                task_id=task_id,
            )
            assert moved == [foreign_req.request_id]
        return rows

    monkeypatch.setattr(store, "waiting_for_task_id", _rebind_after_read)
    assert tm.cancel_task(task_id, "stop_requested_cas", GAP2_NOW.isoformat()) is True

    after = store.get_request(foreign_req.request_id)
    assert after is not None
    assert after.status is AccessRequestStatus.WAITING
    assert after.requester_agent_id == "worker-third"


@pytest.mark.asyncio
async def test_gap2_c03_recovery_withdraws_finished_task_requests_when_archive_callback_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C03: if the archive callback fails, startup and periodic finished-task recovery withdraw missed leftovers."""

    db_path = tmp_path / "gap2_c03_recovery.db"
    task_id = "task-gap2-c03"
    worker, tm, token = _make_custody_agent(db_path, agent_id="worker-cur", task_id=task_id)
    _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-cur", stop_requested=True)
    foreign_req = _submit_waiting_request(
        worker, requester_agent_id="worker-prev", task_id=task_id, work_id=token.bound_to.id
    )
    tm.lifecycle_callbacks.clear_archive_callbacks()
    tm.lifecycle_callbacks.add_archive_callback(
        lambda *_args: (_ for _ in ()).throw(RuntimeError("transient store error"))
    )
    assert tm.fail_task(task_id, "Stopped by person.", GAP2_NOW.isoformat()) is True
    assert _store(worker).get_request(foreign_req.request_id).status is AccessRequestStatus.WAITING

    # Local task with no custody row: archiving agent's own missed request recovers cleanly.
    own_task = "task-gap2-c03-local-own"
    own_worker, own_tm, own_tok = _make_custody_agent(db_path, agent_id="worker-local-own", task_id=own_task)
    own_req = _submit_waiting_request(
        own_worker, requester_agent_id="worker-local-own", task_id=own_task, work_id=own_tok.bound_to.id
    )
    own_tm.lifecycle_callbacks.clear_terminal_callbacks()
    own_tm.lifecycle_callbacks.clear_archive_callbacks()
    assert own_tm.cancel_task(own_task, "local_cancel", GAP2_NOW.isoformat()) is True
    assert _store(own_worker).get_request(own_req.request_id).status is AccessRequestStatus.WAITING

    # Team lead startup recovery withdraws both missed requests.
    lead, _lead_tm, _ = _make_custody_agent(
        db_path, agent_id="lead-recovery", agent_type="TeamArchitect", lead=True, task_id=None
    )
    after_foreign = _store(worker).get_request(foreign_req.request_id)
    assert after_foreign is not None and after_foreign.status is AccessRequestStatus.WITHDRAWN
    assert after_foreign.decision_note == "The task ended (failed) first."
    assert is_custody_move_withdrawal(after_foreign) is False
    after_own = _store(worker).get_request(own_req.request_id)
    assert after_own is not None and after_own.status is AccessRequestStatus.WITHDRAWN
    assert after_own.decision_note == "The task ended (cancelled) first."

    # Periodic scheduler pass (resume_decided_access_waits) also recovers a newly missed archive.
    task_id_2 = "task-gap2-c03-periodic"
    worker2, tm2, token2 = _make_custody_agent(db_path, agent_id="worker-cur-2", task_id=task_id_2)
    _seed_custody_row(db_path, task_id=task_id_2, holder_agent_id="worker-cur-2", stop_requested=True)
    periodic_req = _submit_waiting_request(
        worker2, requester_agent_id="worker-prev-2", task_id=task_id_2, work_id=token2.bound_to.id
    )
    tm2.lifecycle_callbacks.clear_archive_callbacks()
    assert tm2.cancel_task(task_id_2, "Stopped.", GAP2_NOW.isoformat()) is True
    assert _store(worker2).get_request(periodic_req.request_id).status is AccessRequestStatus.WAITING

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        await access_request_runtime.resume_decided_access_waits(lead, now=1_000.0)
    after_periodic = _store(worker2).get_request(periodic_req.request_id)
    assert after_periodic is not None and after_periodic.status is AccessRequestStatus.WITHDRAWN
    assert after_periodic.decision_note == "The task ended (cancelled) first."
    assert any(
        "event=task_request_outlived_task" in rec.getMessage() and periodic_req.request_id in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.parametrize(
    "case",
    [
        "stop_requested_other_holder",
        "stop_requested_queued_no_holder",
        "terminal_custody_other_holder",
        "claimed_by_archiver_without_stop",
    ],
)
def test_f4_custody_cleanup_clauses_pinned_independently(tmp_path: Path, case: str) -> None:
    """F4 (EA-1) + F3 (GEN-3): each custody clause is pinned on both archive and recovery, with task-moved wording when unstopped."""

    for trigger in ("archive", "recovery"):
        db_path = tmp_path / f"f4_{case}_{trigger}.db"
        task_id = f"task-f4-{case}-{trigger}"
        worker, tm, token = _make_custody_agent(db_path, agent_id="worker-archiver", task_id=task_id)
        if case == "stop_requested_other_holder":
            _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-other", stop_requested=True)
        elif case == "stop_requested_queued_no_holder":
            _seed_custody_row(db_path, task_id=task_id, holder_agent_id=None, state=STATE_QUEUED, stop_requested=True)
        elif case == "terminal_custody_other_holder":
            _seed_custody_row(
                db_path, task_id=task_id, holder_agent_id="worker-other", state=STATE_CANCELLED, stop_requested=False
            )
        else:
            _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-archiver", stop_requested=False)

        wf_service = workflow_service_for(worker)
        wf = _submit_capability_workflow(
            worker,
            [GITHUB],
            task_id=task_id,
            key=f"wf-{task_id}",
            context_id=token.bound_to.id,
            requester_agent_id="worker-other",
            target_agent_type="WebResearchAgent",
            start_steps=["access_github"],
        )
        bind_task(task_id)
        foreign_req = _submit_waiting_request(
            worker, requester_agent_id="worker-other", task_id=task_id, work_id=token.bound_to.id
        )
        own_req = (
            _submit_waiting_request(
                worker,
                requester_agent_id="worker-archiver",
                task_id=task_id,
                work_id=token.bound_to.id,
                level=AccessLevel.WRITE,
            )
            if case == "claimed_by_archiver_without_stop"
            else None
        )
        if trigger == "recovery":
            tm.lifecycle_callbacks.clear_terminal_callbacks()
            tm.lifecycle_callbacks.clear_archive_callbacks()
        assert tm.cancel_task(task_id, "ended", GAP2_NOW.isoformat()) is True
        if trigger == "recovery":
            withdrawn = access_runtime.withdraw_requests_of_finished_tasks(
                access_runtime.runtime_requests(worker),
                tm.task_archive_repository,
                runtime_state_store=tm.runtime_state_store,
            )
            assert foreign_req.request_id in withdrawn

        after = _store(worker).get_request(foreign_req.request_id)
        assert after is not None and after.status is AccessRequestStatus.WITHDRAWN
        ev = wf_service.evidence(wf_service.repository.get(wf.workflow_id))[0]
        if case == "claimed_by_archiver_without_stop":
            assert after.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
            assert is_custody_move_withdrawal(after) is True
            assert ev["requests"][0]["outcome"] == OUTCOME_TASK_MOVED
            assert ev["unsuccessful_request_ids"] == []
            assert own_req is not None
            own_after = _store(worker).get_request(own_req.request_id)
            assert own_after is not None and own_after.status is AccessRequestStatus.WITHDRAWN
            assert own_after.decision_note == "The task ended (cancelled) first."
        else:
            assert after.decision_note == "The task ended (cancelled) first."
            assert is_custody_move_withdrawal(after) is False
            assert ev["requests"][0]["outcome"] == OUTCOME_WITHDRAWN


def test_f3_live_foreign_holder_protects_stale_predecessor_own_request_and_run(tmp_path: Path) -> None:
    """F3 (FAN-1): archiving a stale predecessor copy while another live agent holds custody leaves its own wait and setup run untouched."""

    db_path = tmp_path / "f3_fan1.db"
    task_id = "task-f3-fan1"
    stale_worker, stale_tm, token = _make_custody_agent(db_path, agent_id="worker-prev", task_id=task_id)
    _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-live", stop_requested=False)

    wf_service = workflow_service_for(stale_worker)
    wf = _submit_capability_workflow(
        stale_worker,
        [GITHUB],
        task_id=task_id,
        key="f3-wf",
        context_id=token.bound_to.id,
        requester_agent_id="worker-prev",
        target_agent_type="WebResearchAgent",
        start_steps=["access_github"],
    )
    bind_task(task_id)
    live_req = _submit_waiting_request(
        stale_worker, requester_agent_id="worker-prev", task_id=task_id, work_id=token.bound_to.id
    )
    setup_repo = run_repository(stale_worker)
    live_run = setup_repo.create(
        ToolSetupRunV1(
            run_id="run-f3-live",
            team_id=TEAM,
            person_id=OWNER.person_id,
            task_id=task_id,
            agent_id="worker-prev",
            agent_type="WebResearchAgent",
            tool_ids=(GITHUB,),
        )
    )

    # Archive callback on stale predecessor must NOT withdraw live_req or stop live_run.
    access_runtime._clean_up_archived_task(stale_worker, task_id, "failed")
    assert _store(stale_worker).get_request(live_req.request_id).status is AccessRequestStatus.WAITING
    assert setup_repo.get(live_run.run_id).status == RUN_WAITING

    # Finished-task recovery sweep seeing worker-prev's archive row must ALSO leave both untouched.
    stale_tm.task_archive_repository.save_completed_task(
        archive_id="arch-stale-prev",
        task_id=task_id,
        owner_agent_id="worker-prev",
        owner_agent_name="WebResearchAgent",
        team_id=TEAM,
        owner_canonical_user_id=OWNER.person_id,
        task_json="{}",
        status="failed",
    )
    withdrawn = access_runtime.withdraw_requests_of_finished_tasks(
        access_runtime.runtime_requests(stale_worker),
        stale_tm.task_archive_repository,
        runtime_state_store=stale_tm.runtime_state_store,
        setup_run_repository=setup_repo,
    )
    assert withdrawn == []
    assert _store(stale_worker).get_request(live_req.request_id).status is AccessRequestStatus.WAITING
    assert setup_repo.get(live_run.run_id).status == RUN_WAITING
    assert wf_service.evidence(wf_service.repository.get(wf.workflow_id))[0]["unsuccessful_request_ids"] == []


@pytest.mark.asyncio
async def test_f6_ending_task_stops_waiting_tool_setup_runs_on_archive_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6 (FAN-6): archiving a task stops its waiting ToolSetupRunV1, and recovery catches a missed archive callback."""

    lead = lead_agent(tmp_path / "archive")
    access_runtime.register_task_access_cleanup(lead)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    with pytest.raises(InterruptException) as raised:
        _call_set_up_tools(lead, [GITHUB], ToolCall("tu-f6-archive", "set_up_tools"), purpose="check GitHub")
    await pause_turn(lead, raised.value.interrupt)
    run_before = the_run(lead)
    assert run_before.status == RUN_WAITING

    assert lead.task_manager.cancel_task("task-lead", "Stopped by person.", GAP2_NOW.isoformat()) is True
    assert _store(lead).waiting_for_task_id(TEAM, "task-lead") == []
    run_after = run_repository(lead).get(run_before.run_id)
    assert run_after is not None
    assert run_after.status == RUN_STOPPED
    assert run_after.stop_reason == TASK_ENDED_STOP_REASON

    # Recovery path: when the archive callback fails, withdraw_requests_of_finished_tasks stops the leftover run.
    lead2 = lead_agent(tmp_path / "recovery")
    access_runtime.register_task_access_cleanup(lead2)
    with pytest.raises(InterruptException) as raised2:
        _call_set_up_tools(lead2, [GITHUB], ToolCall("tu-f6-recovery", "set_up_tools"), purpose="check GitHub")
    await pause_turn(lead2, raised2.value.interrupt)
    run2 = the_run(lead2)
    lead2.task_manager.lifecycle_callbacks.clear_archive_callbacks()
    lead2.task_manager.lifecycle_callbacks.add_archive_callback(
        lambda *_a: (_ for _ in ()).throw(RuntimeError("store glitch"))
    )
    assert lead2.task_manager.cancel_task("task-lead", "Stopped.", GAP2_NOW.isoformat()) is True
    assert run_repository(lead2).get(run2.run_id).status == RUN_WAITING

    await access_request_runtime.resume_decided_access_waits(lead2, now=2_000.0)
    run2_after = run_repository(lead2).get(run2.run_id)
    assert run2_after is not None
    assert run2_after.status == RUN_STOPPED
    assert run2_after.stop_reason == TASK_ENDED_STOP_REASON


def test_f7_dead_holder_closed_in_custody_without_archive_withdraws_request_and_stops_run(tmp_path: Path) -> None:
    """F7 (FAN-2): close_dead_holder_stop_requested without a completed_tasks row still cleans up requests and setup runs on sweep."""

    db_path = tmp_path / "f7_dead_holder.db"
    task_id = "task-f7-dead"
    dead_worker, tm, token = _make_custody_agent(db_path, agent_id="worker-dead", task_id=task_id)
    custody_repo = _seed_custody_row(db_path, task_id=task_id, holder_agent_id="worker-dead", stop_requested=True)
    bind_task(task_id)
    req = _submit_waiting_request(
        dead_worker, requester_agent_id="worker-dead", task_id=task_id, work_id=token.bound_to.id
    )
    setup_repo = run_repository(dead_worker)
    waiting_run = setup_repo.create(
        ToolSetupRunV1(
            run_id="run-f7-dead",
            team_id=TEAM,
            person_id=OWNER.person_id,
            task_id=task_id,
            agent_id="worker-dead",
            agent_type="WebResearchAgent",
            tool_ids=(GITHUB,),
        )
    )
    row = custody_repo.get(TEAM, task_id)
    assert row is not None
    closed_row, _outbox = custody_repo.close_dead_holder_stop_requested(
        team_id=TEAM,
        task_id=task_id,
        expected_custody_token=int(row.custody_token),
        expected_custody_sequence=int(row.custody_sequence),
        now=GAP2_NOW + timedelta(minutes=1),
    )
    assert closed_row is not None and closed_row.state == STATE_CANCELLED
    assert tm.task_archive_repository.get_archived_task(task_id, owner_agent_id=None, include_all_agents=True) is None

    withdrawn = access_runtime.withdraw_requests_of_finished_tasks(
        access_runtime.runtime_requests(dead_worker),
        tm.task_archive_repository,
        runtime_state_store=tm.runtime_state_store,
        setup_run_repository=setup_repo,
    )
    assert withdrawn == [req.request_id]
    after_req = _store(dead_worker).get_request(req.request_id)
    assert after_req is not None and after_req.status is AccessRequestStatus.WITHDRAWN
    assert after_req.decision_note == "The task ended (cancelled) first."
    after_run = setup_repo.get(waiting_run.run_id)
    assert after_run is not None and after_run.status == RUN_STOPPED
    assert after_run.stop_reason == TASK_ENDED_STOP_REASON


@pytest.mark.asyncio
async def test_f8_periodic_sweep_isolates_earlier_errors_and_deduplicates_no_custody_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F8: earlier task errors in resume_decided_access_waits cannot skip the sweep, and no_custody_row logs once."""

    db_path = tmp_path / "f8_sweep.db"
    # Task 1: archived stop_requested task whose callback failed (should be swept despite earlier errors).
    t_sweep = "task-f8-sweep"
    worker1, tm1, tok1 = _make_custody_agent(db_path, agent_id="worker-f8-1", task_id=t_sweep)
    _seed_custody_row(db_path, task_id=t_sweep, holder_agent_id="worker-f8-1", stop_requested=True)
    req_sweep = _submit_waiting_request(worker1, requester_agent_id="worker-prev", task_id=t_sweep, work_id=tok1.bound_to.id)
    tm1.lifecycle_callbacks.clear_archive_callbacks()
    assert tm1.cancel_task(t_sweep, "stopped", GAP2_NOW.isoformat()) is True

    # Task 2: archived without custody row with foreign request (should warn only once across passes).
    t_norow = "task-f8-norow"
    worker2, tm2, tok2 = _make_custody_agent(db_path, agent_id="worker-f8-2", task_id=t_norow)
    req_norow = _submit_waiting_request(worker2, requester_agent_id="worker-other", task_id=t_norow, work_id=tok2.bound_to.id)
    assert tm2.cancel_task(t_norow, "archived", GAP2_NOW.isoformat()) is True

    # Lead has a waiting task whose _resume_if_decided fails and a confirmed task whose predecessor cleanup fails.
    lead, lead_tm, _ = _make_custody_agent(
        db_path, agent_id="lead-f8", agent_type="TeamArchitect", lead=True, task_id="task-lead-broken"
    )
    record_human_interaction_blocker(
        lead_tm, "task-lead-broken", {"kind": ACCESS_REQUEST_BLOCKER, "access_request_ids": ["req-bad"]}
    )
    # Reset startup recovery so the periodic pass sees both tasks fresh.
    req_sweep_2 = _submit_waiting_request(
        worker1, requester_agent_id="worker-prev", task_id=t_sweep, work_id=tok1.bound_to.id, level=AccessLevel.WRITE
    )

    async def _boom_resume(*_a: Any, **_kw: Any) -> int:
        raise RuntimeError("boom in resume")

    monkeypatch.setattr(access_request_runtime, "_resume_if_decided", _boom_resume)
    monkeypatch.setattr(
        access_runtime,
        "withdraw_predecessor_waiting_requests_for_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom in predecessor cleanup")),
    )
    lead._warned_no_custody_request_ids.clear()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await access_request_runtime.resume_decided_access_waits(lead, now=1_000.0)

    # Sweep still ran and withdrew req_sweep_2 despite both earlier exceptions!
    assert _store(worker1).get_request(req_sweep.request_id).status is AccessRequestStatus.WITHDRAWN
    assert _store(worker1).get_request(req_sweep_2.request_id).status is AccessRequestStatus.WITHDRAWN
    assert any("event=access_wait_resume_check_failed" in r.getMessage() for r in caplog.records)
    assert any("event=predecessor_request_cleanup_failed" in r.getMessage() for r in caplog.records)
    warn_count_pass1 = sum(
        1
        for r in caplog.records
        if "event=finished_task_request_no_custody_row" in r.getMessage() and req_norow.request_id in r.getMessage()
    )
    assert warn_count_pass1 == 1

    # Second pass must NOT repeat the no_custody_row warning for the same still-waiting request.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await access_request_runtime.resume_decided_access_waits(lead, now=2_000.0)
    warn_count_pass2 = sum(
        1
        for r in caplog.records
        if "event=finished_task_request_no_custody_row" in r.getMessage() and req_norow.request_id in r.getMessage()
    )
    assert warn_count_pass2 == 0
    assert _store(worker2).get_request(req_norow.request_id).status is AccessRequestStatus.WAITING


@pytest.mark.asyncio
async def test_c16_auth_off_recovery_stops_waiting_setup_runs_on_startup_and_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: with authorization off, both periodic sweep and startup recovery stop missed waiting setup runs."""

    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    # 1. Periodic sweep with authorization off (including when a stale access-wait blocker raises AuthorizationOff).
    lead = lead_agent(tmp_path / "c16_sweep")
    lead.authorization_config = {"enabled": False}
    assert access_runtime.runtime_access(lead).service is None
    with pytest.raises(InterruptException) as raised:
        _call_set_up_tools(lead, [GITHUB], ToolCall("tu-c16-sweep", "set_up_tools"), purpose="check GitHub")
    await pause_turn(lead, raised.value.interrupt)
    run_sweep = the_run(lead)
    assert run_sweep.status == RUN_WAITING

    # Add an unfinished task with an access-request blocker so resume_decided_access_waits hits AuthorizationOff first.
    _add_sibling_task(lead, task_id="task-stale-access-wait")
    record_human_interaction_blocker(
        lead.task_manager,
        "task-stale-access-wait",
        {"kind": ACCESS_REQUEST_BLOCKER, "access_request_ids": ["req-auth-off"]},
    )

    # Drop archive callbacks so cancel leaves the setup run waiting.
    lead.task_manager.lifecycle_callbacks.clear_archive_callbacks()
    assert lead.task_manager.cancel_task("task-lead", "Stopped by person.", GAP2_NOW.isoformat()) is True
    assert run_repository(lead).get(run_sweep.run_id).status == RUN_WAITING
    await access_request_runtime.resume_decided_access_waits(lead, now=3_000.0)
    after_sweep = run_repository(lead).get(run_sweep.run_id)
    assert after_sweep is not None
    assert after_sweep.status == RUN_STOPPED
    assert after_sweep.stop_reason == TASK_ENDED_STOP_REASON

    # 2. Startup recovery (register_task_access_cleanup) with authorization off also stops missed waiting setup runs.
    lead2 = lead_agent(tmp_path / "c16_startup")
    lead2.authorization_config = {"enabled": False}
    assert access_runtime.runtime_access(lead2).service is None
    with pytest.raises(InterruptException) as raised2:
        _call_set_up_tools(lead2, [GITHUB], ToolCall("tu-c16-startup", "set_up_tools"), purpose="check GitHub")
    await pause_turn(lead2, raised2.value.interrupt)
    run_startup = the_run(lead2)
    lead2.task_manager.lifecycle_callbacks.clear_archive_callbacks()
    assert lead2.task_manager.cancel_task("task-lead", "Stopped by person.", GAP2_NOW.isoformat()) is True
    assert run_repository(lead2).get(run_startup.run_id).status == RUN_WAITING

    lead2._finished_task_grants_checked = False
    access_runtime.register_task_access_cleanup(lead2)
    after_startup = run_repository(lead2).get(run_startup.run_id)
    assert after_startup is not None
    assert after_startup.status == RUN_STOPPED
    assert after_startup.stop_reason == TASK_ENDED_STOP_REASON


@pytest.mark.asyncio
async def test_c17_concurrent_archive_stop_during_advance_handles_conflict_and_shares_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C17: archive stop_waiting racing with in-flight advance() or page-result saves handles ToolSetupRunConflict cleanly."""

    lead = lead_agent(tmp_path / "c17_race")
    access_runtime.register_task_access_cleanup(lead)
    # Single shared repository getter caches one instance on the agent.
    repo = run_repository(lead)
    assert run_repository_for_agent(lead, optional=True) is repo

    lead.authorization_config = {"enabled": False}
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    with pytest.raises(InterruptException):
        _call_set_up_tools(lead, [GITHUB], ToolCall("tu-c17-race", "set_up_tools"), purpose="check GitHub")
    run_before = the_run(lead)
    assert run_before.status == RUN_WAITING

    # While advance() awaits send_setup_request under _lock, archive cancels the task and stops the run
    # (bumping version outside _lock), then send_setup_request fails so _open_page's _save hits ToolSetupRunConflict.
    async def _archive_mid_send(*_args: Any, **_kwargs: Any) -> None:
        assert lead.task_manager.cancel_task("task-lead", "Stopped mid-send.", GAP2_NOW.isoformat()) is True
        raise RuntimeError("chat route closed after cancel")

    monkeypatch.setattr(tool_setup_run_runtime, "send_setup_request", _archive_mid_send)
    with caplog.at_level(logging.INFO, logger="custom_agents.tool_setup_run_runtime"):
        resumed = await tool_setup_run_runtime.advance(lead, run_before.run_id)
    assert resumed is False
    assert any("event=tool_setup_run_advance_superseded" in rec.getMessage() for rec in caplog.records)
    after_advance = repo.get(run_before.run_id)
    assert after_advance is not None
    assert after_advance.status == RUN_STOPPED
    assert after_advance.stop_reason == TASK_ENDED_STOP_REASON
    page_req_id = after_advance.pieces[0].setup_request_id
    assert page_req_id is not None

    # A concurrent version bump during apply_page_result / mark_page_result_handled retries cleanly and keeps RUN_STOPPED.
    orig_save = repo.save
    conflict_injected = {"apply": False, "handled": False}

    def _bump_once_on_save(run_arg: ToolSetupRunV1) -> ToolSetupRunV1:
        if not conflict_injected["apply"] and page_req_id in run_arg.results_applied and page_req_id not in run_arg.results_handled:
            conflict_injected["apply"] = True
            current = repo.get(run_arg.run_id)
            assert current is not None
            orig_save(current)
        elif not conflict_injected["handled"] and page_req_id in run_arg.results_handled:
            conflict_injected["handled"] = True
            current = repo.get(run_arg.run_id)
            assert current is not None
            orig_save(current)
        return orig_save(run_arg)

    monkeypatch.setattr(repo, "save", _bump_once_on_save)
    applied = await tool_setup_run_runtime.apply_page_result(
        lead,
        ToolSetupResultV1(
            setup_request_id=page_req_id,
            status="completed",
            parent_task_id="task-lead",
            tool_id=GITHUB,
            kind=TOOL_SETUP_SIGN_IN,
            owner="person",
        ),
    )
    assert applied.outcome is tool_setup_run_runtime.PageResultOutcome.APPLIED
    assert applied.run is not None
    assert applied.run.status == RUN_STOPPED
    assert applied.run.stop_reason == TASK_ENDED_STOP_REASON
    await tool_setup_run_runtime.mark_page_result_handled(lead, run_before.run_id, page_req_id)
    assert conflict_injected == {"apply": True, "handled": True}
    final_run = repo.get(run_before.run_id)
    assert final_run is not None
    assert final_run.status == RUN_STOPPED
    assert final_run.stop_reason == TASK_ENDED_STOP_REASON
    assert page_req_id in final_run.results_handled


# -- PostgreSQL store & upgrade tests (Gap 1 partial unique index) -------------------------


@contextmanager
def _postgres_schema_settings(prefix: str) -> Iterator[tuple[Any, str]]:
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for PostgreSQL workflow upgrade tests")
    schema = f"{prefix}_{uuid4().hex}"
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    try:
        yield (
            resolve_storage_settings(
                {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
            ),
            schema,
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute("SET lock_timeout = '5s'")
            conn.execute("SET statement_timeout = '10s'")
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            conn.commit()


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_gap1_postgres_upgrade_concurrent_matches_fresh_and_enforces_one_open_per_task(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C05 on PostgreSQL: concurrent upgrade drops legacy per-task UNIQUE, matches fresh schema, preserves rows, and no-ops on reopen."""

    from access_catalog.catalog import load_catalog
    from custom_agents.access_workflows import AccessWorkflowService
    from storage.access_workflow_repository import OPEN_PER_TASK_INDEX
    from storage.postgres_connection import connect_postgres

    with _postgres_schema_settings("wf_fresh") as (fresh_settings, fresh_schema):
        with _postgres_schema_settings("wf_upg") as (upgraded_settings, upgraded_schema):
            AccessWorkflowRepository(fresh_settings)

            # Seed legacy access_workflows_v2 with a custom-named unconditional UNIQUE(team_id, owner_id, source_task_id)
            # and an existing completed workflow with non-zero event_sequence.
            with connect_postgres(upgraded_settings.postgres_dsn or "") as conn:
                conn.execute(
                    f"""CREATE TABLE {WORKFLOW_TABLE} (
                        workflow_id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        team_id TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL,
                        proposal_digest TEXT NOT NULL,
                        source_task_id TEXT NOT NULL,
                        source_context_id TEXT,
                        version INTEGER NOT NULL,
                        record_digest TEXT NOT NULL,
                        phase TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        event_sequence INTEGER NOT NULL DEFAULT 0,
                        UNIQUE(team_id, owner_id, idempotency_key),
                        CONSTRAINT custom_legacy_per_task_uniq UNIQUE(team_id, owner_id, source_task_id)
                    )"""
                )
                _insert_workflow_row(
                    conn,
                    workflow_id="wf-pg-old-complete",
                    idempotency_key="task-pg-1:old-key",
                    source_task_id="task-pg-1",
                    source_context_id="ctx-pg-1",
                    phase=WorkflowPhase.COMPLETE,
                    version=3,
                    event_sequence=7,
                    param="%s",
                )
                conn.commit()

            # Concurrent openers take turns under begin_schema_setup; upgrade runs cleanly and logs once.
            openers = 4
            barrier = threading.Barrier(openers)
            errors: list[str] = []

            def _open_once() -> None:
                try:
                    barrier.wait(timeout=30)
                    AccessWorkflowRepository(upgraded_settings)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{type(exc).__name__}: {exc}")

            with caplog.at_level(logging.INFO, logger="storage.access_workflow_repository"):
                threads = [threading.Thread(target=_open_once, daemon=True) for _ in range(openers)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=60)
            assert not any(t.is_alive() for t in threads)
            assert errors == []
            upgrade_logs = [
                rec.getMessage()
                for rec in caplog.records
                if "event=access_workflow_v2_partial_unique_upgraded" in rec.getMessage()
            ]
            assert len(upgrade_logs) == 1

            def _pg_schema_signature(dsn: str, schema: str) -> tuple[list[tuple[str, tuple[str, ...]]], list[tuple[str, str]]]:
                with connect_postgres(dsn) as conn:
                    constraints = conn.execute(
                        """
                        SELECT c.contype::text,
                               (
                                   SELECT array_agg(a.attname::text ORDER BY a.attname)
                                   FROM unnest(c.conkey) AS u(attnum)
                                   JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = u.attnum
                               )
                        FROM pg_constraint c
                        WHERE c.conrelid = to_regclass(%s)
                          AND c.contype IN ('p', 'u')
                        ORDER BY 1, 2
                        """,
                        (WORKFLOW_TABLE,),
                    ).fetchall()
                    indexes = conn.execute(
                        """
                        SELECT indexname, replace(indexdef, %s || '.', '')
                        FROM pg_indexes
                        WHERE schemaname = %s AND tablename = %s
                        ORDER BY indexname
                        """,
                        (schema, schema, WORKFLOW_TABLE),
                    ).fetchall()
                return (
                    [(str(row[0]), tuple(row[1])) for row in constraints],
                    [(str(row[0]), " ".join(str(row[1]).split())) for row in indexes],
                )

            upgraded_sig = _pg_schema_signature(upgraded_settings.postgres_dsn or "", upgraded_schema)
            fresh_sig = _pg_schema_signature(fresh_settings.postgres_dsn or "", fresh_schema)
            assert upgraded_sig == fresh_sig
            assert any(name == OPEN_PER_TASK_INDEX for name, _ in upgraded_sig[1])

            # Pre-upgrade row + event_sequence survived.
            with connect_postgres(upgraded_settings.postgres_dsn or "") as conn:
                survived = conn.execute(
                    f"SELECT workflow_id, phase, event_sequence FROM {WORKFLOW_TABLE} WHERE workflow_id = %s",
                    ("wf-pg-old-complete",),
                ).fetchone()
                assert survived is not None
                assert (survived[0], survived[1], survived[2]) == (
                    "wf-pg-old-complete",
                    WorkflowPhase.COMPLETE.value,
                    7,
                )

            # A new open workflow for the same completed task succeeds, and a second open workflow fails with WorkflowConflict.
            repo = AccessWorkflowRepository(upgraded_settings)
            service = AccessWorkflowService(repo)
            catalog = load_catalog(instance_root=None)
            requester = WorkflowRequester(
                agent_id="lead-pg",
                agent_type="TeamArchitect",
                team_id=TEAM,
                person_id=OWNER.person_id,
                context_id="ctx-pg-1",
            )
            proposal = WorkflowProposalV2.model_validate(
                {
                    "title": "PG fresh workflow",
                    "goal": "Set up GitHub after earlier workflow completed.",
                    "target_agent_type": "TeamArchitect",
                    "steps": [_capability_step(GITHUB)],
                }
            )
            new_wf = service.submit(
                proposal,
                requester=requester,
                task_id="task-pg-1",
                idempotency_key="task-pg-1:new-open",
                catalog=catalog,
            )
            assert new_wf.phase is WorkflowPhase.READY

            with pytest.raises(WorkflowConflict):
                service.submit(
                    proposal,
                    requester=requester,
                    task_id="task-pg-1",
                    idempotency_key="task-pg-1:second-open",
                    catalog=catalog,
                )

            # Direct repository.create also trips the partial unique index and raises WorkflowConflict.
            second_open_record = new_wf.model_copy(
                update={
                    "workflow_id": "wf-pg-direct-conflict",
                    "idempotency_key": "task-pg-1:direct-conflict",
                }
            )
            dummy_event = repo.events(new_wf.workflow_id)[0].model_copy(
                update={"workflow_id": second_open_record.workflow_id, "event_id": str(uuid4())}
            )
            with pytest.raises(WorkflowConflict):
                repo.create(second_open_record, dummy_event)

            # Re-opening issues no DROP CONSTRAINT / ALTER TABLE and logs no upgrade.
            caplog.clear()
            executed_sql: list[str] = []
            orig_connect = AccessWorkflowRepository._connect

            class _TracingConn:
                def __init__(self, inner: Any) -> None:
                    self._inner = inner
                    self.dialect = inner.dialect

                def __enter__(self) -> "_TracingConn":
                    self._inner.__enter__()
                    return self

                def __exit__(self, *args: Any) -> Any:
                    return self._inner.__exit__(*args)

                def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                    executed_sql.append(sql)
                    return self._inner.execute(sql, *args, **kwargs)

                def commit(self) -> None:
                    self._inner.commit()

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(AccessWorkflowRepository, "_connect", lambda self: _TracingConn(orig_connect(self)))
                with caplog.at_level(logging.INFO, logger="storage.access_workflow_repository"):
                    AccessWorkflowRepository(upgraded_settings)
            assert not any("DROP CONSTRAINT" in sql or "ALTER TABLE" in sql for sql in executed_sql)
            assert not any(
                "event=access_workflow_v2_partial_unique_upgraded" in rec.getMessage()
                for rec in caplog.records
            )
