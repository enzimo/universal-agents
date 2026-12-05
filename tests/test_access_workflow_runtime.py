"""A workflow's batch of approvals, the pause around it, and the completion guard.

Real Cedar, SQLite and TaskManager. Covers: the batch tool submits one change
request per staged change (each linked to its step) and pauses once, listing
every request; the task resumes only after the last of them is decided, from
a live turn or after a restart; ``apply_change`` applies each approved change
found by its change id, once; a denied change is reported, closes its step and
is never asked for again; the batch is refused before anything is asked when
a change has no running step; and a task cannot finish while its workflow
has unfinished steps.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from access_control.inbox import StoredAccessInbox
from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, AccessRequests
from custom_agents import access_request_runtime, access_runtime, durable_wait_runtime
from custom_agents.access_workflow_runtime import WorkflowCompletionRefused, defer_workflow_completion
from custom_agents.access_workflows import workflow_service_for
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
)
from custom_messages.contracts.access_v2 import (
    AccessRequestResolvedV1,
    AccessRequestStatus,
    AccessReviewChoice,
    ChangeApprovalMode,
)
from custom_messages.enums import ProgressState
from custom_tools.providers import access_workflows as tools
from custom_tools.providers.changes import apply_change
from tests.access_workflow_support import (
    OWNER,
    TEAM,
    StagedChanges,
    ToolCall,
    make_agent,
    needs_cedar,
    proposal,
    run_tool,
    use_signed_contexts,
    use_staged_changes,
)

pytestmark = needs_cedar


@pytest.fixture
def changes(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    specialists = StagedChanges("agent_definition", "specialist_test_")
    restarts = StagedChanges("runtime_restart", "runtime_restart_test_")
    use_staged_changes(monkeypatch, specialists, restarts)
    yield specialists, restarts
    access_runtime._runtime_access.cache_clear()


@pytest.fixture
def lead(tmp_path: Path):
    agent = make_agent(tmp_path)
    # What the steering runtime needs to record an interrupt.
    agent.mid_turn_steering = {}
    agent._agent_id_by_name = {}
    agent.named_agent_type_queue_map = {}
    agent._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    agent.team_comms = SimpleNamespace(send_message=AsyncMock())
    return agent


def running_workflow(agent) -> str:
    """A published plan with the specialist and restart steps running."""

    flow = run_tool(agent, tools.submit_access_workflow, proposal(), "weekly-report")
    for step, state in (("account", "complete"), ("specialist", "running"), ("restart", "running")):
        run_tool(agent, tools.update_access_workflow, flow["workflow_id"], {"step_id": step, "state": state, "summary": "ok"})
    return flow["workflow_id"]


def people_side(agent) -> AccessRequests:
    service = access_runtime.runtime_access(agent).service
    return AccessRequests(service=service, inbox=StoredAccessInbox(service.store), lead_agent_type="TeamArchitect")


def store(agent):
    return access_runtime.runtime_access(agent).service.store


def batch(agent, workflow_id: str, change_ids: list[str], call: ToolCall) -> dict:
    return run_tool(agent, tools.request_access_workflow_approvals, workflow_id, change_ids, "Set up the crawler", call)


def apply(agent, change_id: str, tool_use_id: str) -> dict:
    return run_tool(agent, apply_change, change_id, "Apply the approved change", ToolCall(tool_use_id, "apply_change"))


def start_batch(agent, changes):
    specialists, restarts = changes
    workflow_id = running_workflow(agent)
    ids = [specialists.stage("crawler"), restarts.stage("team")]
    call = ToolCall()
    waiting = batch(agent, workflow_id, ids, call)
    assert waiting["status"] == "waiting", waiting
    assert len(call.waits) == 1
    return workflow_id, ids, call, call.waits[0]


def test_a_batch_asks_once_per_change_links_each_to_its_step_and_pauses_once(lead, changes) -> None:
    workflow_id, ids, call, _wait = start_batch(lead, changes)

    [reason] = call.reasons  # one pause
    requests = store(lead).list_requests(TEAM)
    assert len(requests) == 2 and all(item.status is AccessRequestStatus.WAITING for item in requests)
    assert sorted(reason["access_request_ids"]) == sorted(item.request_id for item in requests)
    by_change = {item.change.change_id: item for item in requests}
    assert {item.change.plan_digest for item in requests} == {
        changes[0].describe(lead, ids[0]).plan_digest, changes[1].describe(lead, ids[1]).plan_digest,
    }
    record = workflow_service_for(lead).repository.get(workflow_id)
    assert record.step("specialist").request_ids == (by_change[ids[0]].request_id,)
    assert record.step("restart").request_ids == (by_change[ids[1]].request_id,)

    # On a fresh turn, calling the batch tool again finds its own requests instead of asking again.
    for item in requests:
        people_side(lead).decide(item.request_id, OWNER, AccessReviewChoice.APPROVE)
    result = batch(lead, workflow_id, ids, ToolCall("tooluse-batch-resumed"))
    assert [entry["status"] for entry in result["results"]] == ["granted", "granted"]
    assert len(store(lead).list_requests(TEAM)) == 2


def test_apply_change_applies_each_approved_change_found_by_its_change_id_once(lead, changes) -> None:
    specialists, restarts = changes
    workflow_id, ids, call, _wait = start_batch(lead, changes)
    by_change = {item.change.change_id: item for item in store(lead).list_requests(TEAM)}
    for item in by_change.values():
        people_side(lead).decide(item.request_id, OWNER, AccessReviewChoice.APPROVE)

    applied = apply(lead, ids[0], "tooluse-apply-1")

    assert applied["status"] == "applied"
    approval = specialists.applied[ids[0]]
    assert approval.mode is ChangeApprovalMode.PERSON_APPROVAL
    assert approval.request_id == by_change[ids[0]].request_id and approval.approved_by == OWNER.person_id
    assert store(lead).get_request(by_change[ids[0]].request_id).applied_at_utc is not None
    again = apply(lead, ids[0], "tooluse-apply-2")
    assert again["status"] == "refused" and "already applied" in again["reason"]
    assert apply(lead, ids[1], "tooluse-apply-3")["status"] == "applied"
    assert len(store(lead).list_requests(TEAM)) == 2, "no change was asked for again"
    # With every request approved and applied the steps can be finished.
    for step in ("specialist", "restart"):
        done = run_tool(lead, tools.update_access_workflow, workflow_id, {"step_id": step, "state": "complete", "summary": "Applied"})
        assert "phase" in done, done


def test_a_denied_change_is_reported_closes_its_step_and_is_not_asked_for_again(lead, changes) -> None:
    specialists, _restarts = changes
    workflow_id, ids, call, _wait = start_batch(lead, changes)
    by_change = {item.change.change_id: item for item in store(lead).list_requests(TEAM)}
    people_side(lead).decide(by_change[ids[0]].request_id, OWNER, AccessReviewChoice.DENY)
    people_side(lead).decide(by_change[ids[1]].request_id, OWNER, AccessReviewChoice.APPROVE)

    result = batch(lead, workflow_id, ids, ToolCall("tooluse-batch-resumed"))

    statuses = {entry["change_id"]: entry["status"] for entry in result["results"]}
    assert statuses == {ids[0]: "denied", ids[1]: "granted"}
    record = workflow_service_for(lead).repository.get(workflow_id)
    assert record.step("specialist").blocked_by_person and record.step("specialist").state.value == "failed"
    denied = apply(lead, ids[0], "tooluse-apply-denied")
    assert denied["status"] == "denied" and "Do not apply it" in denied["message"]
    assert ids[0] not in specialists.applied
    retry = batch(lead, workflow_id, [specialists.stage("again")], ToolCall("tooluse-batch-2"))
    assert retry["status"] == "refused" and "denied" in retry["reason"]
    assert len(store(lead).list_requests(TEAM)) == 2


def test_a_batch_is_refused_before_asking_when_a_change_has_no_running_step(lead, changes) -> None:
    specialists, restarts = changes
    flow = run_tool(lead, tools.submit_access_workflow, proposal(), "weekly-report")
    run_tool(lead, tools.update_access_workflow, flow["workflow_id"], {"step_id": "account", "state": "complete", "summary": "ok"})
    run_tool(lead, tools.update_access_workflow, flow["workflow_id"], {"step_id": "specialist", "state": "running", "summary": "ok"})

    refused = batch(lead, flow["workflow_id"], [specialists.stage("crawler"), restarts.stage("team")], ToolCall())

    assert refused["status"] == "refused" and "No running step of this workflow expects runtime_restart" in refused["reason"]
    assert store(lead).list_requests(TEAM) == [], "nothing was asked"


@pytest.mark.asyncio
async def test_the_task_resumes_only_after_every_request_of_the_batch_is_decided(lead, changes) -> None:
    _workflow_id, _ids, call, wait_req = start_batch(lead, changes)
    manager = lead.task_manager
    info = manager.get_task_info("task-lead")
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    blocker = get_human_interaction_blocker(manager, "task-lead")
    first, second = call.reasons[0]["access_request_ids"]
    assert blocker["kind"] == ACCESS_REQUEST_BLOCKER and blocker["access_request_ids"] == [first, second]
    assert manager.get_task_info("task-lead").state == ProgressState.WAITING

    people_side(lead).decide(first, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        lead,
        message=AccessRequestResolvedV1(message_id=f"m-{first}", team_id=TEAM, request_id=first),
    )
    assert get_human_interaction_blocker(manager, "task-lead") is not None
    assert manager.get_task_info("task-lead").state == ProgressState.WAITING

    people_side(lead).decide(second, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        lead,
        message=AccessRequestResolvedV1(message_id=f"m-{second}", team_id=TEAM, request_id=second),
    )
    assert get_human_interaction_blocker(manager, "task-lead") is None
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive("task-lead")
    assert directive is not None and "apply_change" in directive and first in directive and second in directive
    await asyncio.wait_for(lead._pending_work_task, 2)
    lead._continue_pending_work.assert_awaited()


@pytest.mark.asyncio
async def test_after_a_restart_the_task_resumes_from_a_directive_once_the_batch_is_decided(lead, changes) -> None:
    _workflow_id, _ids, call, wait_req = start_batch(lead, changes)
    manager = lead.task_manager
    info = manager.get_task_info("task-lead")
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    restarted = SimpleNamespace(**vars(lead))
    restarted.id = "agent-TeamArchitect-after-restart"
    restarted._pending_work_task = None
    restarted._continue_pending_work = AsyncMock()
    first, second = call.reasons[0]["access_request_ids"]

    people_side(restarted).decide(first, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        restarted,
        message=AccessRequestResolvedV1(message_id="m1", team_id=TEAM, request_id=first),
    )
    assert get_human_interaction_blocker(manager, "task-lead") is not None
    assert manager.get_task_info("task-lead").state == ProgressState.WAITING

    people_side(restarted).decide(second, OWNER, AccessReviewChoice.DENY)
    await access_request_runtime.handle_access_request_resolved(
        restarted,
        message=AccessRequestResolvedV1(message_id="m2", team_id=TEAM, request_id=second),
    )
    assert get_human_interaction_blocker(manager, "task-lead") is None
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    directive = manager.task_state.runtime_resume_directives["task-lead"]
    assert "apply_change" in json.dumps(directive) and first in json.dumps(directive)
    await asyncio.wait_for(restarted._pending_work_task, 2)  # the retained drain runs the task
    restarted._continue_pending_work.assert_awaited()


def test_a_task_cannot_finish_while_its_workflow_has_unfinished_steps(lead, changes) -> None:
    workflow_id = running_workflow(lead)
    manager = lead.task_manager

    assert defer_workflow_completion(manager, task_id="task-lead", team_id=TEAM) is True

    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert "get_access_workflow" in json.dumps(manager.task_state.runtime_resume_directives["task-lead"])
    with pytest.raises(WorkflowCompletionRefused, match="still has unfinished steps"):
        defer_workflow_completion(manager, task_id="task-lead", team_id=TEAM)
    codes = [event.code for event in workflow_service_for(lead).repository.events(workflow_id, limit=50)]
    assert "source_task_reconciliation_requested" in codes and "source_task_completion_rejected" in codes
    assert defer_workflow_completion(manager, task_id="task-other", team_id=TEAM) is False


def test_holding_a_task_for_its_workflow_keeps_the_restart_note_it_has_not_read(lead, changes) -> None:
    """A final answer processed after a restart must not erase what recovery told the task.

    Startup recovery records the restart the task asked for before the
    scheduler drains final answers saved before the restart; holding that
    answer back for the workflow adds its own note instead of replacing it.
    """

    running_workflow(lead)
    manager = lead.task_manager
    restart_note = "The manager restarted for the restart this task asked for (change_restart_1). It is done."
    manager.append_runtime_resume_directive("task-lead", restart_note)

    assert defer_workflow_completion(manager, task_id="task-lead", team_id=TEAM) is True

    directive = manager.read_runtime_resume_directive("task-lead")
    assert restart_note in directive
    assert "get_access_workflow" in directive


@pytest.mark.asyncio
async def test_c16_deferred_workflow_completion_while_holding_batch_blocker_resumes_when_decided(
    lead, changes
) -> None:
    """C16: workflow batch pause -> wake-up turn held back by defer_workflow_completion (state ACCEPTED,
    blocker kept, queue empty) -> approve both requests -> notices resume the task once with both decisions."""

    _workflow_id, _ids, call, wait_req = start_batch(lead, changes)
    manager = lead.task_manager
    info = manager.get_task_info("task-lead")
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    first, second = call.reasons[0]["access_request_ids"]
    assert manager.get_task_info("task-lead").state == ProgressState.WAITING
    assert get_human_interaction_blocker(manager, "task-lead") is not None

    # Simulate wake-up turn holding the workflow batch blocker whose answer is deferred by defer_workflow_completion:
    # state moves to ACCEPTED, blocker stays intact, queue is empty (task not yet enqueued).
    assert defer_workflow_completion(manager, task_id="task-lead", team_id=TEAM) is True
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(manager, "task-lead") is not None
    assert list(manager.task_state.task_queue) == []

    # Approve both requests and deliver the resolution notices.
    people_side(lead).decide(first, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        lead,
        message=AccessRequestResolvedV1(message_id=f"m-c16-{first}", team_id=TEAM, request_id=first),
    )
    assert get_human_interaction_blocker(manager, "task-lead") is not None
    assert list(manager.task_state.task_queue) == []

    people_side(lead).decide(second, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        lead,
        message=AccessRequestResolvedV1(message_id=f"m-c16-{second}", team_id=TEAM, request_id=second),
    )

    assert get_human_interaction_blocker(manager, "task-lead") is None
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == ["task-lead"]
    directive = manager.read_runtime_resume_directive("task-lead") or ""
    assert first in directive and second in directive and "apply_change" in directive
    await asyncio.wait_for(lead._pending_work_task, 2)
    lead._continue_pending_work.assert_awaited()


@pytest.mark.asyncio
async def test_custody_move_request_access_workflow_approvals_swaps_completes_and_closes_on_deny(
    lead, changes
) -> None:
    """A1 (request_access_workflow_approvals): custody move withdraws R1a/R1b; new holder re-calls the batch tool,
    R2a/R2b replace R1a/R1b on their steps (Inbox shows only R2a/R2b), step 1 completes after R2a approve+apply,
    and step 2 closes after R2b deny."""

    workflow_id, ids, call1, wait1 = start_batch(lead, changes)
    manager = lead.task_manager
    info = manager.get_task_info("task-lead")
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait1, task=info.task, msg_meta=info.meta
    )
    r1_by_change = {item.change.change_id: item.request_id for item in store(lead).list_requests(TEAM)}
    assert set(r1_by_change) == set(ids)

    # Custody moves to a new TeamLead instance: old holder withdraws waiting batch requests.
    old_id = lead.id
    access_runtime.withdraw_waiting_requests(
        lead, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert all(
        store(lead).get_request(req_id).status is AccessRequestStatus.WITHDRAWN
        for req_id in r1_by_change.values()
    )
    clear_human_interaction_blocker(manager, "task-lead")
    manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, "2026-12-05T00:00:00Z")

    # New holder calls request_access_workflow_approvals again.
    lead.id = f"{old_id}-new-holder"
    call2 = ToolCall("tooluse-batch-new-holder")
    waiting2 = batch(lead, workflow_id, ids, call2)
    assert waiting2["status"] == "waiting", waiting2
    assert len(call2.waits) == 1

    # Inbox shows only R2a and R2b as waiting; workflow steps list only R2a and R2b (R1a/R1b swapped out).
    waiting_reqs = store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert len(waiting_reqs) == 2
    r2_by_change = {item.change.change_id: item.request_id for item in waiting_reqs}
    assert r2_by_change[ids[0]] != r1_by_change[ids[0]]
    assert r2_by_change[ids[1]] != r1_by_change[ids[1]]

    wf_svc = workflow_service_for(lead)
    rec_mid = wf_svc.repository.get(workflow_id)
    assert rec_mid is not None
    assert rec_mid.step("specialist").request_ids == (r2_by_change[ids[0]],)
    assert rec_mid.step("restart").request_ids == (r2_by_change[ids[1]],)

    # Approve R2a and deny R2b.
    people_side(lead).decide(r2_by_change[ids[0]], OWNER, AccessReviewChoice.APPROVE)
    people_side(lead).decide(r2_by_change[ids[1]], OWNER, AccessReviewChoice.DENY)

    resumed = batch(lead, workflow_id, ids, ToolCall("tooluse-batch-resumed-new"))
    statuses = {entry["change_id"]: entry["status"] for entry in resumed["results"]}
    assert statuses == {ids[0]: "granted", ids[1]: "denied"}

    # Step 2 (restart) is closed as blocked_by_person / failed after R2b denial.
    rec_after_deny = wf_svc.repository.get(workflow_id)
    assert rec_after_deny is not None
    assert rec_after_deny.step("restart").blocked_by_person is True
    assert rec_after_deny.step("restart").state.value == "failed"

    # Step 1 (specialist) applies R2a and completes cleanly without being blocked by withdrawn R1a.
    applied = apply(lead, ids[0], "tooluse-apply-new-holder")
    assert applied["status"] == "applied"
    completed = run_tool(
        lead,
        tools.update_access_workflow,
        workflow_id,
        {"step_id": "specialist", "state": "complete", "summary": "Applied after custody move"},
    )
    assert "phase" in completed, completed
    rec_done = wf_svc.repository.get(workflow_id)
    assert rec_done is not None
    assert rec_done.step("specialist").state.value == "complete"
    assert rec_done.step("specialist").request_ids == (r2_by_change[ids[0]],)


def test_custody_move_request_access_workflow_approvals_reverse_race_rebinds_and_skips_late_withdraw(
    lead, changes
) -> None:
    """Reverse race on request_access_workflow_approvals: new holder calls the batch tool before the old holder's
    release cleanup runs -> R1a/R1b rebind to the new holder and the old holder's late withdrawal skips them."""

    workflow_id, ids, _call1, _wait1 = start_batch(lead, changes)
    r1_ids = {item.request_id for item in store(lead).list_requests(TEAM)}
    assert len(r1_ids) == 2

    old_agent = SimpleNamespace(**vars(lead))
    lead.id = f"{lead.id}-new-holder"

    # New holder calls batch tool BEFORE old holder withdraws -> rebinds existing WAITING change requests.
    call2 = ToolCall("tooluse-batch-rebind")
    waiting2 = batch(lead, workflow_id, ids, call2)
    assert waiting2["status"] == "waiting"
    rebound = store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert {item.request_id for item in rebound} == r1_ids
    assert all(item.requester_agent_id == lead.id for item in rebound)

    # Old holder's late custody-release cleanup skips both rebound requests.
    access_runtime.withdraw_waiting_requests(
        old_agent, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    still_waiting = store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert {item.request_id for item in still_waiting} == r1_ids


@pytest.mark.parametrize("via", ["batch", "apply_change"])
def test_f5_change_reuse_after_transient_link_failure_relinks_and_blocks_on_deny(
    lead, changes, monkeypatch: pytest.MonkeyPatch, via: str
) -> None:
    """F5: reusing an existing CHANGE request in request_access_workflow_approvals or apply_change calls
    notify_stored, self-healing a transient link failure so a later denial closes the step and blocks completion."""

    from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2, WorkflowStepState
    from storage.access_workflow_repository import WorkflowConflict

    workflow_id, ids, _call1, _wait1 = start_batch(lead, changes)
    wf_svc = workflow_service_for(lead)
    r1_by_change = {item.change.change_id: item.request_id for item in store(lead).list_requests(TEAM)}
    r1_id = r1_by_change[ids[0]]
    assert wf_svc.repository.get(workflow_id).step("specialist").request_ids == (r1_id,)

    # Custody move withdraws R1a/R1b.
    old_id = lead.id
    access_runtime.withdraw_waiting_requests(lead, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    lead.id = f"{old_id}-new-holder"

    # First submission of the replacement hits a transient link_request error (swallowed by AccessRequests._stored).
    orig_link = wf_svc.link_request
    fail_once = {"done": False}

    def _flaky_link(req, *, context_id):
        if req.change is not None and req.change.change_id == ids[0] and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("transient workflow store error")
        return orig_link(req, context_id=context_id)

    monkeypatch.setattr(wf_svc, "link_request", _flaky_link)
    if via == "batch":
        first_try = batch(lead, workflow_id, [ids[0]], ToolCall("tooluse-f5-first"))
        assert first_try["status"] == "waiting"
    else:
        first_try = apply(lead, ids[0], "tooluse-f5-first")
        assert first_try["status"] == "waiting"

    [r2] = store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert r2.request_id != r1_id
    # Transient error left R1 on the step and R2 unlinked.
    assert wf_svc.repository.get(workflow_id).step("specialist").request_ids == (r1_id,)

    # Retry reuses R2 and calls notify_stored -> R2 swaps R1 out of the step.
    if via == "batch":
        retry = batch(lead, workflow_id, [ids[0]], ToolCall("tooluse-f5-retry"))
        assert retry["status"] == "waiting"
    else:
        retry = apply(lead, ids[0], "tooluse-f5-retry")
        assert retry["status"] == "waiting"
    assert wf_svc.repository.get(workflow_id).step("specialist").request_ids == (r2.request_id,)

    # Denying R2 now blocks the step and refuses completion.
    people_side(lead).decide(r2.request_id, OWNER, AccessReviewChoice.DENY)
    wf_now = wf_svc.repository.get(workflow_id)
    assert wf_now is not None
    with pytest.raises(WorkflowConflict):
        wf_svc.progress(wf_now, WorkflowProgressV2(step_id="specialist", state="complete", summary="Done"))
    wf_blocked = wf_svc.repository.get(workflow_id)
    assert wf_blocked is not None
    assert wf_blocked.step("specialist").blocked_by_person is True
    assert wf_blocked.step("specialist").state is WorkflowStepState.FAILED


def test_c17_held_restaged_change_batch_then_apply_clears_only_one_withdrawn_change(
    lead, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: calling request_access_workflow_approvals then apply_change on one held re-staged plan
    with two withdrawn changes on the step clears only the oldest withdrawn change; the second stays task_moved."""

    from datetime import datetime, timezone

    from custom_agents.access_workflows import OUTCOME_TASK_MOVED
    from custom_messages.contracts.access_v2 import GrantV1, SubjectKind, SubjectRefV1, TargetKind, TargetRefV1

    use_signed_contexts(monkeypatch)
    model_choices = StagedChanges("model_choice", "mc_test_")
    use_staged_changes(monkeypatch, model_choices)

    try:
        ticks = iter(datetime(2026, 12, 5, 0, 0, sec, tzinfo=timezone.utc) for sec in range(1, 30))
        access_runtime.runtime_access(lead).service.clock = lambda: next(ticks)

        mc_proposal = {
            "title": "Switch specialist models",
            "goal": "Update two specialist models",
            "target_agent_type": "WebResearchAgent",
            "steps": [
                {
                    "step_id": "models",
                    "title": "Switch models",
                    "kind": "setup",
                    "reason": "Use the requested models",
                    "success_criterion": "Model changes applied",
                    "change_kinds": ["model_choice"],
                }
            ],
        }
        flow = run_tool(lead, tools.submit_access_workflow, mc_proposal, "mc-custody-c17")
        workflow_id = flow["workflow_id"]
        run_tool(
            lead,
            tools.update_access_workflow,
            workflow_id,
            {"step_id": "models", "state": "running", "summary": "Staging model changes"},
        )

        # Old holder stages TWO model_choice plans before TeamArchitect holds fn:model_choice -> both wait on the step.
        id_a = model_choices.stage("a", content="model-a-v1")
        id_b = model_choices.stage("b", content="model-b-v1")
        call_old = ToolCall("tooluse-c17-old")
        waiting = batch(lead, workflow_id, [id_a, id_b], call_old)
        assert waiting["status"] == "waiting", waiting

        wf_svc = workflow_service_for(lead)
        rec_before = wf_svc.repository.get(workflow_id)
        assert rec_before is not None
        w_a, w_b = rec_before.step("models").request_ids

        # Custody moves to a new holder -> both W_A and W_B are withdrawn as task_moved.
        access_runtime.withdraw_waiting_requests(lead, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
        lead.id = f"{lead.id}-new-holder"

        # Owner grants fn:model_choice to TeamArchitect so a re-staged model_choice plan is already_held.
        service = access_runtime.runtime_access(lead).service
        _target, level = people_side(lead).change_target("model_choice")
        service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=access_runtime.agent_principal(lead).type_subject(),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:model_choice"),
                level=level,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=service.clock(),
            ),
        )

        # New holder re-stages ONE plan A' and runs the normal workflow flow: batch tool, then apply_change.
        id_a2 = model_choices.stage("a-restaged", content="model-a-v2")
        call_batch = ToolCall("tooluse-c17-batch")
        batch_res = batch(lead, workflow_id, [id_a2], call_batch)
        assert "status" not in batch_res or batch_res["status"] != "waiting", batch_res
        assert call_batch.waits == []
        # Non-applying batch check leaves both withdrawn changes intact until A' is actually applied.
        rec_after_batch = wf_svc.repository.get(workflow_id)
        assert rec_after_batch is not None
        assert rec_after_batch.step("models").request_ids == (w_a, w_b)

        # apply_change applies A' via held_access and clears ONLY the oldest withdrawn change (W_A).
        applied = apply(lead, id_a2, "tooluse-c17-apply")
        assert applied["status"] == "applied", applied
        assert model_choices.applied[id_a2].mode is ChangeApprovalMode.HELD_ACCESS

        rec_after_apply = wf_svc.repository.get(workflow_id)
        assert rec_after_apply is not None
        assert rec_after_apply.step("models").request_ids == (w_b,)
        ev = next(item for item in wf_svc.evidence(rec_after_apply) if item["step_id"] == "models")
        assert [(r["request_id"], r["outcome"]) for r in ev["requests"]] == [(w_b, OUTCOME_TASK_MOVED)]

        # Retrying apply_change on the already-applied A' is refused and never removes W_B.
        retry = apply(lead, id_a2, "tooluse-c17-apply-again")
        assert retry["status"] == "refused" and "already applied" in retry["reason"]
        rec_after_retry = wf_svc.repository.get(workflow_id)
        assert rec_after_retry is not None
        assert rec_after_retry.step("models").request_ids == (w_b,)

        # Step still completes cleanly and strips the remaining unreplaced task_moved row.
        done = run_tool(
            lead,
            tools.update_access_workflow,
            workflow_id,
            {"step_id": "models", "state": "complete", "summary": "Applied the one needed model switch"},
        )
        assert "phase" in done, done
        rec_done = wf_svc.repository.get(workflow_id)
        assert rec_done is not None
        assert rec_done.step("models").request_ids == ()
    finally:
        access_runtime._runtime_access.cache_clear()
