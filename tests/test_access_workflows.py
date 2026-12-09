"""Access workflows as a view over access requests (real Cedar, SQLite and TaskManager).

Covers: publishing checks each step's change kinds and tools against the
catalog; a request is linked to the one running step that expects it, by
change kind or by tool and level; a delegated worker's request is shown on
its parent's step only through the shared signed task context; a request no
single step expects is kept as "not on a step"; a denied request closes its
step and a new request for it is refused; progress rules; persistence
(idempotency, versions, owner isolation); the configuration move; and which
tools the team lead holds and sees.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from access_control.decisions import HandDownRefused
from access_control.inbox import StoredAccessInbox
from access_control.requests import AccessRequests
from custom_agents import access_runtime
from custom_agents.access_workflows import (
    AccessWorkflowService,
    WorkflowRequester,
    workflow_service_for,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessReviewChoice,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2, WorkflowProposalV2
from custom_tools.providers import access_workflows as tools
from storage.access_workflow_repository import AccessWorkflowRepository, WorkflowConflict
from tests.broker_access_support import signed_scheduler_token
from tests.access_workflow_support import (
    OWNER,
    TEAM,
    WORKER_TYPE,
    StagedChanges,
    make_agent,
    needs_cedar,
    proposal,
    run_tool,
    signed_context,
    storage_settings,
    use_signed_contexts,
)

pytestmark = needs_cedar
SCHEDULES = "fn:schedules"


@pytest.fixture(autouse=True)
def _signed(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


@pytest.fixture
def lead(tmp_path: Path):
    return make_agent(tmp_path)


def publish(agent, plan=None, key="weekly-report") -> dict:
    result = run_tool(agent, tools.submit_access_workflow, plan or proposal(), key)
    assert "workflow_id" in result, result
    return result


def progress(agent, workflow_id: str, step_id: str, state: str, summary: str = "Working on it", **extra) -> dict:
    return run_tool(
        agent, tools.update_access_workflow, workflow_id, {"step_id": step_id, "state": state, "summary": summary, **extra}
    )


def workflow(agent, workflow_id: str):
    return workflow_service_for(agent).repository.get(workflow_id)


def ask_change(agent, changes: StagedChanges, name: str):
    """The agent asks to apply one staged change, as apply_change does (watched)."""

    requests = access_runtime.runtime_requests(agent)
    person, task_id = access_runtime.task_person(agent, access_runtime.runtime_access(agent))
    return requests.submit_change(
        requester=access_runtime.agent_principal(agent),
        person=person,
        proposal=changes.describe(agent, changes.stage(name)),
        reason="Needed for the plan",
        task_id=task_id,
    ).request


def ask_tool(agent, tool_id: str, level: AccessLevel):
    requests = access_runtime.runtime_requests(agent)
    person, task_id = access_runtime.task_person(agent, access_runtime.runtime_access(agent))
    return requests.submit(
        requester=access_runtime.agent_principal(agent),
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=level,
        reason="The weekly report runs on a schedule",
        task_id=task_id,
    ).request


def people_side(agent) -> AccessRequests:
    """Where people decide (the gateway): the same store, no workflow watcher."""

    service = access_runtime.runtime_access(agent).service
    return AccessRequests(service=service, inbox=StoredAccessInbox(service.store), lead_agent_type="TeamArchitect")


SPECIALISTS = StagedChanges("agent_definition", "specialist_test_")
RESTARTS = StagedChanges("runtime_restart", "runtime_restart_test_")


# -- publishing ------------------------------------------------------------------


def test_publishing_checks_change_kinds_and_tools_against_the_catalog(lead) -> None:
    unknown_kind = proposal()
    unknown_kind["steps"][1]["change_kinds"] = ["tool.attach"]
    refused = run_tool(lead, tools.submit_access_workflow, unknown_kind, "k1")
    assert refused["status"] == "refused" and "not a kind of change in the tool catalog" in refused["reason"]

    unknown_tool = proposal()
    unknown_tool["steps"][3]["tool_access"] = [{"tool_id": "mcp:crawl4ai", "level": "write"}]
    refused = run_tool(lead, tools.submit_access_workflow, unknown_tool, "k2")
    assert "mcp:crawl4ai is not in the tool catalog" in refused["reason"]

    # A plan that installs an MCP server (an access proposal) may name its tool before it exists.
    installs = proposal()
    installs["steps"][1]["change_kinds"] = ["access_proposal"]
    installs["steps"][3]["tool_access"] = [{"tool_id": "mcp:crawl4ai", "level": "write"}]
    assert "workflow_id" in run_tool(lead, tools.submit_access_workflow, installs, "k3")


EXAMPLES = json.loads((Path(__file__).resolve().parents[1] / "data/examples/access_workflows.json").read_text())


def test_account_steps_need_no_approval_and_graphs_must_be_valid() -> None:
    plan = proposal()
    plan["steps"][0]["tool_access"] = [{"tool_id": SCHEDULES, "level": "read"}]
    with pytest.raises(ValueError, match="needs no approval"):
        WorkflowProposalV2.model_validate(plan)
    cycle = proposal()
    cycle["steps"][0]["depends_on"] = ["verify"]
    with pytest.raises(ValueError, match="cycle"):
        WorkflowProposalV2.model_validate(cycle)
    missing = proposal()
    missing["steps"][1]["depends_on"] = ["nowhere"]
    with pytest.raises(ValueError, match="Unknown workflow prerequisite"):
        WorkflowProposalV2.model_validate(missing)


def test_a_workflow_needs_a_person_and_is_published_once_per_task(lead, tmp_path) -> None:
    first = publish(lead)
    again = publish(lead)
    assert again["workflow_id"] == first["workflow_id"], "the same key returns the same plan"
    other = run_tool(lead, tools.submit_access_workflow, proposal(title="Another plan"), "other-key")
    assert other["status"] == "refused" and "existing workflow" in other["reason"]

    system = make_agent(
        tmp_path,
        task_id="task-system",
        signed=signed_scheduler_token(None, team_id=TEAM, schedule_id="sched-system"),
    )
    refused = run_tool(system, tools.submit_access_workflow, proposal(), "k")
    assert refused["status"] == "refused" and "works for nobody" in refused["reason"]


# -- linking requests to steps ---------------------------------------------------


def test_a_change_request_is_linked_to_the_running_step_expecting_its_kind(lead) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "The owner linked the account")
    progress(lead, flow["workflow_id"], "specialist", "running")

    request = ask_change(lead, SPECIALISTS, "crawler")

    record = workflow(lead, flow["workflow_id"])
    assert record.step("specialist").request_ids == (request.request_id,)
    assert record.step("specialist").state.value == "waiting" and record.phase.value == "waiting"
    assert record.step("restart").request_ids == ()
    view = run_tool(lead, tools.get_access_workflow, flow["workflow_id"])
    [attach] = [step for step in view["steps_now"] if step["step_id"] == "specialist"]
    assert attach["requests"][0]["outcome"] == "pending" and attach["requests"][0]["kind"] == "change"
    assert attach["status"] == "Waiting for 1 decision(s); 0 of 1 approved"


def test_a_workers_request_is_linked_to_its_parents_step_by_tool_and_level(lead, tmp_path) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    # The delegated task carries the lead task's signed context unchanged.
    worker_task = lead.task_manager.get_task_info("task-lead").meta.gateway_context.task_context
    worker = make_agent(tmp_path, agent_type=WORKER_TYPE, lead=False, task_id="task-worker", signed=worker_task)

    covered = ask_tool(worker, SCHEDULES, AccessLevel.READ)  # write expected; read is covered
    too_much = ask_tool(worker, SCHEDULES, AccessLevel.FULL)

    record = workflow(lead, flow["workflow_id"])
    assert record.step("research").request_ids == (covered.request_id,)
    assert record.unassigned_request_ids == (too_much.request_id,), "full is more than the step expects"
    view = run_tool(lead, tools.get_access_workflow, flow["workflow_id"])
    [research] = [step for step in view["steps_now"] if step["step_id"] == "research"]
    assert research["requests"][0]["from_worker"] is True
    assert research["requests"][0]["agent_type"] == WORKER_TYPE
    assert view["requests_not_on_a_step"][0]["request_id"] == too_much.request_id


def test_a_request_from_another_signed_context_is_never_shown_on_the_plan(lead, tmp_path) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    # Same person, same worker type, but another request of theirs (another context).
    stranger = make_agent(tmp_path, agent_type=WORKER_TYPE, lead=False, task_id="task-other", signed=signed_context())

    request = ask_tool(stranger, SCHEDULES, AccessLevel.READ)

    record = workflow(lead, flow["workflow_id"])
    assert request.request_id not in record.linked_request_ids()
    assert request.request_id not in record.unassigned_request_ids


def test_a_denied_request_closes_its_step_and_a_new_request_for_it_is_refused(lead) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    request = ask_change(lead, SPECIALISTS, "first")
    # The person denies it in the Inbox; the workflow learns it from the access store.
    people_side(lead).decide(request.request_id, OWNER, AccessReviewChoice.DENY)

    with pytest.raises(HandDownRefused, match="denied a request for the step"):
        ask_change(lead, SPECIALISTS, "second")

    record = workflow(lead, flow["workflow_id"])
    attach = record.step("specialist")
    assert attach.blocked_by_person and attach.state.value == "failed"
    assert record.phase.value == "failed"
    refused = progress(lead, flow["workflow_id"], "specialist", "running")
    assert refused["status"] == "refused" and "denied" in refused["reason"]
    stored = access_runtime.runtime_requests(lead).service.store.list_requests(TEAM)
    assert [item.status for item in stored] == [AccessRequestStatus.DENIED], "the second request was never stored"


def test_a_step_is_complete_only_after_its_requests_are_approved_and_changes_applied(lead) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    request = ask_change(lead, SPECIALISTS, "crawler")

    waiting = progress(lead, flow["workflow_id"], "specialist", "complete", "Done")
    assert "is pending" in waiting["reason"]
    people_side(lead).decide(request.request_id, OWNER, AccessReviewChoice.APPROVE)
    not_applied = progress(lead, flow["workflow_id"], "specialist", "complete", "Done")
    assert "not applied yet" in not_applied["reason"]
    store = access_runtime.runtime_requests(lead).service.store
    store.claim_change(request.request_id, at=request.created_at_utc)
    done = progress(lead, flow["workflow_id"], "specialist", "complete", "Created and checked")
    assert [step["state"] for step in done["steps"] if step["step_id"] == "specialist"] == ["complete"]


# -- persistence and ownership -----------------------------------------------------


def test_versions_fence_concurrent_updates_and_the_definition_is_immutable(lead, tmp_path) -> None:
    flow = publish(lead)
    service = AccessWorkflowService(AccessWorkflowRepository(storage_settings(tmp_path)))
    record = service.repository.get(flow["workflow_id"])
    service.progress(record, WorkflowProgressV2(step_id="account", state="running", summary="Starting"))
    with pytest.raises(WorkflowConflict):
        service.progress(record, WorkflowProgressV2(step_id="account", state="running", summary="Stale copy"))
    current = service.repository.get(flow["workflow_id"])
    tampered = current.model_copy(update={"title": "Something else", "version": current.version + 1})
    with pytest.raises(WorkflowConflict, match="immutable"):
        service.repository.save(tampered, expected_version=current.version)


def test_only_the_owner_reads_and_only_the_publishing_task_updates(lead, tmp_path) -> None:
    flow = publish(lead)
    service = workflow_service_for(lead)
    with pytest.raises(PermissionError, match="not found"):
        service.require_owner(flow["workflow_id"], owner_id="someone-else", team_id=TEAM)
    with pytest.raises(PermissionError):
        service.require_owner(flow["workflow_id"], owner_id=OWNER.person_id, team_id="team-2")
    later = make_agent(tmp_path, task_id="task-later")
    refused = progress(later, flow["workflow_id"], "account", "running")
    assert "Only the task that published" in refused["reason"]
    readable = run_tool(later, tools.get_access_workflow, flow["workflow_id"])
    assert readable["can_update_from_current_task"] is False
    restarted = WorkflowRequester("agent-new-process", "TeamArchitect", TEAM, OWNER.person_id)
    assert service.require_agent(flow["workflow_id"], requester=restarted, task_id="task-lead").workflow_id == flow["workflow_id"]


# -- tools and access --------------------------------------------------------------


def test_the_team_lead_holds_the_workflow_tools_and_a_worker_does_not(lead, tmp_path) -> None:
    assert access_runtime.decide_call(lead, "submit_access_workflow", {}).allowed
    assert access_runtime.decide_call(lead, "request_access_workflow_approvals", {}).allowed
    worker = make_agent(tmp_path, agent_type=WORKER_TYPE, lead=False, task_id="task-worker")
    assert not access_runtime.decide_call(worker, "submit_access_workflow", {}).allowed


def _refuse_when_applied(agent, request_id: str, reason: str):
    """Close a waiting request as an apply-time refusal does (``AccessRequests._close_refused``)."""

    from access_control.requests import Decided

    people = people_side(agent)
    decided = Decided(reviewer=OWNER, choice=AccessReviewChoice.APPROVE, note="", at=people.service.clock())
    return people._close_refused(request_id, decided, reason)


def test_a_request_refused_when_applied_leaves_its_step_open_for_a_corrected_request(lead) -> None:
    """F9 / C07: approved then refused when applied is not a denial; the agent may ask again."""

    from access_control.requests import REFUSED_WHEN_APPLIED

    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    first = ask_change(lead, SPECIALISTS, "first")
    reason = "Folder grants only open folders: 'data/reports/q1.csv' is a file."
    refused = _refuse_when_applied(lead, first.request_id, reason)
    assert refused.status is AccessRequestStatus.REFUSED

    view = run_tool(lead, tools.get_access_workflow, flow["workflow_id"])
    [step] = [item for item in view["steps_now"] if item["step_id"] == "specialist"]
    assert step["requests"][0]["outcome"] == "apply_failed"
    assert step["requests"][0]["status"] == "refused" and step["requests"][0]["apply_error"] == reason
    assert step["status"] == "A request needs attention; check each request's outcome"

    # Not a denial: the step stays open, and a corrected request is accepted and linked.
    second = ask_change(lead, SPECIALISTS, "second")
    record = workflow(lead, flow["workflow_id"])
    assert not record.step("specialist").blocked_by_person
    assert record.step("specialist").request_ids == (first.request_id, second.request_id)

    # The batch tool's answer for the refused request says why, without failing.
    store = access_runtime.runtime_requests(lead).service.store
    entry = tools._batch_result(workflow_service_for(lead), record, store, {"request_id": first.request_id})
    assert entry["status"] == "refused" and entry["message"].startswith(f"{REFUSED_WHEN_APPLIED}: {reason}")
    assert not workflow(lead, flow["workflow_id"]).step("specialist").blocked_by_person

    # While the corrected request waits, the refused one still holds the step open.
    held = progress(lead, flow["workflow_id"], "specialist", "complete", "Created and checked")
    assert f"Request {first.request_id} is apply_failed" in held["reason"]

    # F3: once the corrected request is approved and applied, the refused one (which granted
    # nothing) no longer holds the step open, and the page says so while still listing it.
    people_side(lead).decide(second.request_id, OWNER, AccessReviewChoice.APPROVE)
    store.claim_change(second.request_id, at=second.created_at_utc)
    done = progress(lead, flow["workflow_id"], "specialist", "complete", "Created and checked")
    assert [step["state"] for step in done["steps"] if step["step_id"] == "specialist"] == ["complete"]
    view = run_tool(lead, tools.get_access_workflow, flow["workflow_id"])
    [step] = [item for item in view["steps_now"] if item["step_id"] == "specialist"]
    assert [item["outcome"] for item in step["requests"]] == ["apply_failed", "applied"]
    assert step["requests"][0]["apply_error"] == reason
    assert step["status"] != "A request needs attention; check each request's outcome"


def test_a_refused_request_still_holds_its_step_open_when_an_earlier_request_succeeded(lead) -> None:
    """F3: only a request made after the refused one replaces it."""

    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    first = ask_change(lead, SPECIALISTS, "first")
    people_side(lead).decide(first.request_id, OWNER, AccessReviewChoice.APPROVE)
    store = access_runtime.runtime_requests(lead).service.store
    store.claim_change(first.request_id, at=first.created_at_utc)
    second = ask_change(lead, SPECIALISTS, "second")
    _refuse_when_applied(lead, second.request_id, "Folder grants only open folders: 'x' is a file.")

    held = progress(lead, flow["workflow_id"], "specialist", "complete", "Created and checked")
    assert f"Request {second.request_id} is apply_failed" in held["reason"]


def test_a_folder_request_refused_when_applied_shows_its_reason_off_the_steps(lead) -> None:
    flow = publish(lead)
    requests = access_runtime.runtime_requests(lead)
    person, task_id = access_runtime.task_person(lead, access_runtime.runtime_access(lead))
    request = requests.submit(
        requester=access_runtime.agent_principal(lead),
        person=person,
        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv"),
        level=AccessLevel.READ,
        reason="The report data",
        task_id=task_id,
    ).request
    reason = "Folder grants only open folders: 'data/reports/q1.csv' is a file."
    _refuse_when_applied(lead, request.request_id, reason)

    view = run_tool(lead, tools.get_access_workflow, flow["workflow_id"])
    [item] = [entry for entry in view["requests_not_on_a_step"] if entry["request_id"] == request.request_id]
    assert item["outcome"] == "apply_failed" and item["apply_error"] == reason


def test_superseded_step_unblocks_dependencies_while_omitted_optional_still_blocks_and_complete_refuses_supersede(
    lead,
) -> None:
    """PR #258 CP3b: only superseded omitted steps unblock downstream prerequisites; supersede_step refuses completed/omitted/denied steps."""

    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    svc = workflow_service_for(lead)
    person, task_id = access_runtime.task_person(lead, access_runtime.runtime_access(lead))
    requester = WorkflowRequester(
        agent_id=lead.id,
        agent_type=lead.named_agent_type,
        team_id=TEAM,
        person_id=person.person_id,
        context_id=access_runtime.verified_context_id(lead),
    )
    prop = WorkflowProposalV2.model_validate(
        {
            "title": "Optional and superseded prerequisites",
            "goal": "Check prerequisite rules.",
            "target_agent_type": lead.named_agent_type,
            "steps": [
                {
                    "step_id": "opt_step",
                    "title": "Optional prep",
                    "reason": "Optional prerequisite",
                    "kind": "capability",
                    "success_criterion": "Optional prep done.",
                    "optional": True,
                    "tool_access": [{"tool_id": SCHEDULES, "level": "read"}],
                },
                {
                    "step_id": "sup_step",
                    "title": "Superseded setup",
                    "reason": "Replaced setup prerequisite",
                    "kind": "capability",
                    "success_criterion": "Superseded setup done.",
                    "tool_access": [{"tool_id": SCHEDULES, "level": "write"}],
                },
                {
                    "step_id": "done_step",
                    "title": "Completed step",
                    "reason": "Already done",
                    "kind": "work",
                    "success_criterion": "Work finished.",
                },
                {
                    "step_id": "after_opt",
                    "title": "Needs optional",
                    "reason": "Depends on opt_step",
                    "kind": "work",
                    "success_criterion": "After optional finished.",
                    "depends_on": ["opt_step"],
                },
                {
                    "step_id": "after_sup",
                    "title": "Needs superseded",
                    "reason": "Depends on sup_step",
                    "kind": "work",
                    "success_criterion": "After superseded finished.",
                    "depends_on": ["sup_step"],
                },
            ],
        }
    )
    record = svc.submit(
        prop,
        requester=requester,
        task_id=task_id,
        idempotency_key="wf-cp3b-deps",
        catalog=access_runtime.runtime_access(lead).catalog,
    )

    # 1. Leaving an optional prerequisite omitted (not superseded) still blocks after_opt.
    record = svc.progress(record, WorkflowProgressV2(step_id="opt_step", state="omitted", summary="Skipped optional"))
    assert record.incomplete_dependencies(record.step("after_opt")) == ["opt_step"]
    with pytest.raises(WorkflowConflict, match="prerequisites"):
        svc.progress(record, WorkflowProgressV2(step_id="after_opt", state="running", summary="Try starting"))
    with pytest.raises(WorkflowConflict, match="left out"):
        svc.supersede_step(record, "opt_step", summary="Cannot supersede omitted", code="setup_superseded")

    # 2. Superseding sup_step marks omitted + superseded=True and unblocks after_sup.
    record = svc.supersede_step(record, "sup_step", summary="Replaced by newer setup run.", code="setup_superseded")
    sup = record.step("sup_step")
    assert sup is not None and sup.state is WorkflowStepState.OMITTED and sup.superseded is True
    assert record.incomplete_dependencies(record.step("after_sup")) == []
    record = svc.progress(record, WorkflowProgressV2(step_id="after_sup", state="running", summary="Now unblocked"))
    assert record.step("after_sup").state is WorkflowStepState.RUNNING
    events = svc.repository.events(record.workflow_id)
    assert any(ev.code == "setup_superseded" and ev.step_id == "sup_step" for ev in events)

    # 3. Completed step cannot be superseded.
    record = svc.progress(record, WorkflowProgressV2(step_id="done_step", state="complete", summary="Finished"))
    with pytest.raises(WorkflowConflict, match="completed"):
        svc.supersede_step(record, "done_step", summary="Cannot supersede completed", code="setup_superseded")


def test_link_request_handles_denied_user_granted_withdrawn_and_already_recorded_denial(lead) -> None:
    """PR #258 CP3b: link_request ignores WITHDRAWN, closes steps on newly/already-linked DENIED, and records decision_recorded for USER grants."""

    from custom_messages.contracts.access_v2 import AccessRequestV1, GrantLifetime, SubjectKind, SubjectRefV1
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    svc = workflow_service_for(lead)
    requests = access_runtime.runtime_requests(lead)
    principal, person, task_id = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
    context_id = access_runtime.verified_context_id(lead)

    prop = WorkflowProposalV2.model_validate(
        {
            "title": "Link request states",
            "goal": "Test linking decided and withdrawn requests.",
            "target_agent_type": lead.named_agent_type,
            "steps": [
                {
                    "step_id": "step_sched",
                    "title": "Schedules access",
                    "reason": "Need schedules",
                    "kind": "capability",
                    "success_criterion": "Schedules granted.",
                    "tool_access": [{"tool_id": SCHEDULES, "level": "write"}],
                },
                {
                    "step_id": "step_pub",
                    "title": "Publishing access",
                    "reason": "Need publishing",
                    "kind": "capability",
                    "success_criterion": "Publishing granted.",
                    "tool_access": [{"tool_id": "fn:publishing", "level": "write"}],
                },
            ],
        }
    )
    record = svc.submit(
        prop,
        requester=WorkflowRequester(
            agent_id=lead.id,
            agent_type=lead.named_agent_type,
            team_id=TEAM,
            person_id=person.person_id,
            context_id=context_id,
        ),
        task_id=task_id,
        idempotency_key="wf-cp3b-link-states",
        catalog=access_runtime.runtime_access(lead).catalog,
    )
    record = svc.progress(record, WorkflowProgressV2(step_id="step_sched", state="running", summary="Working"))
    record = svc.progress(record, WorkflowProgressV2(step_id="step_pub", state="running", summary="Working"))

    now = requests.service.clock()
    # 1. WITHDRAWN request is never linked.
    req_withdrawn = AccessRequestV1(
        request_id="req_cp3b_withdrawn",
        team_id=TEAM,
        requester_agent_id=principal.agent_id,
        requester_agent_type=principal.agent_type,
        person_id=person.person_id,
        subject=principal.type_subject(),
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        reason="withdrawn",
        task_id=task_id,
        work_id=principal.work_id,
        status=AccessRequestStatus.WITHDRAWN,
        created_at_utc=now,
    )
    requests.service.store.create_request(req_withdrawn)
    svc.link_request(req_withdrawn, context_id=context_id)
    after_w = svc.repository.get(record.workflow_id)
    assert after_w is not None and after_w.step("step_sched").request_ids == ()

    # 2. User-GRANTED request links with code='decision_recorded'.
    req_user_granted = AccessRequestV1(
        request_id="req_cp3b_user_granted",
        team_id=TEAM,
        requester_agent_id=principal.agent_id,
        requester_agent_type=principal.agent_type,
        person_id=person.person_id,
        subject=principal.type_subject(),
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        reason="approved by person",
        task_id=task_id,
        work_id=principal.work_id,
        status=AccessRequestStatus.GRANTED,
        decided_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
        decided_at_utc=now,
        created_at_utc=now,
    )
    requests.service.store.create_request(req_user_granted)
    svc.link_request(req_user_granted, context_id=context_id)
    events = svc.repository.events(record.workflow_id)
    assert any(ev.code == "decision_recorded" and ev.step_id == "step_sched" for ev in events)

    # 3. Newly-linked DENIED request closes step_pub immediately (blocked_by_person=True, FAILED, step_denied event).
    req_denied = AccessRequestV1(
        request_id="req_cp3b_denied",
        team_id=TEAM,
        requester_agent_id=principal.agent_id,
        requester_agent_type=principal.agent_type,
        person_id=person.person_id,
        subject=principal.type_subject(),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        reason="denied by person",
        task_id=task_id,
        work_id=principal.work_id,
        status=AccessRequestStatus.DENIED,
        decided_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
        decided_at_utc=now,
        created_at_utc=now,
    )
    requests.service.store.create_request(req_denied)
    svc.link_request(req_denied, context_id=context_id)
    after_d = svc.repository.get(record.workflow_id)
    assert after_d is not None
    step_pub = after_d.step("step_pub")
    assert step_pub is not None and step_pub.blocked_by_person is True and step_pub.state is WorkflowStepState.FAILED
    assert "req_cp3b_denied" in step_pub.request_ids

    # 4. Already-recorded WAITING request that becomes DENIED closes step_sched when link_request sees it again.
    req_wait_then_deny = AccessRequestV1(
        request_id="req_cp3b_wait_deny",
        team_id=TEAM,
        requester_agent_id=principal.agent_id,
        requester_agent_type=principal.agent_type,
        person_id=person.person_id,
        subject=principal.type_subject(),
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        reason="waiting then denied",
        task_id=task_id,
        work_id=principal.work_id,
        status=AccessRequestStatus.WAITING,
        created_at_utc=now,
    )
    requests.service.store.create_request(req_wait_then_deny)
    svc.link_request(req_wait_then_deny, context_id=context_id)
    decided_deny = requests.decide(req_wait_then_deny.request_id, person, AccessReviewChoice.DENY)
    svc.link_request(decided_deny, context_id=context_id)
    after_d2 = svc.repository.get(record.workflow_id)
    assert after_d2 is not None and after_d2.step("step_sched").blocked_by_person is True


def test_link_request_replaces_superseded_in_place_disambiguates_two_steps_and_preserves_custody_move(lead) -> None:
    """PR #258 CP3b: link_request swaps superseded withdrawals in place (even across 2 open covering steps) without touching custody-move withdrawals."""

    from access_control.requests import (
        CUSTODY_MOVE_WITHDRAWAL_REASON,
        SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
    )
    from custom_messages.contracts.access_v2 import AccessRequestV1, GrantLifetime

    svc = workflow_service_for(lead)
    requests = access_runtime.runtime_requests(lead)
    principal, person, task_id = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
    context_id = access_runtime.verified_context_id(lead)

    prop = WorkflowProposalV2.model_validate(
        {
            "title": "Two covering steps disambiguation",
            "goal": "Swap superseded request into the step holding it.",
            "target_agent_type": lead.named_agent_type,
            "steps": [
                {
                    "step_id": "step_a",
                    "title": "First schedules step",
                    "reason": "Schedules A",
                    "kind": "capability",
                    "success_criterion": "Schedules A granted.",
                    "tool_access": [{"tool_id": SCHEDULES, "level": "write"}],
                },
                {
                    "step_id": "step_b",
                    "title": "Second schedules step",
                    "reason": "Schedules B",
                    "kind": "capability",
                    "success_criterion": "Schedules B granted.",
                    "tool_access": [{"tool_id": SCHEDULES, "level": "write"}],
                },
                {
                    "step_id": "step_moved",
                    "title": "Custody moved step",
                    "reason": "Publishing",
                    "kind": "capability",
                    "success_criterion": "Publishing granted.",
                    "tool_access": [{"tool_id": "fn:publishing", "level": "write"}],
                },
            ],
        }
    )
    record = svc.submit(
        prop,
        requester=WorkflowRequester(
            agent_id=lead.id,
            agent_type=lead.named_agent_type,
            team_id=TEAM,
            person_id=person.person_id,
            context_id=context_id,
        ),
        task_id=task_id,
        idempotency_key="wf-cp3b-disambig",
        catalog=access_runtime.runtime_access(lead).catalog,
    )
    # Start only step_a first so r_old links onto step_a; then start step_b too (two open covering steps!).
    record = svc.progress(record, WorkflowProgressV2(step_id="step_a", state="running", summary="Start A"))
    record = svc.progress(record, WorkflowProgressV2(step_id="step_moved", state="running", summary="Start moved"))
    now = requests.service.clock()

    r_old = requests.service.store.create_request(
        AccessRequestV1(
            request_id="req_cp3b_old",
            team_id=TEAM,
            requester_agent_id=principal.agent_id,
            requester_agent_type=principal.agent_type,
            person_id=person.person_id,
            subject=principal.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="initial ask",
            task_id=task_id,
            work_id=principal.work_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=now,
        )
    )
    svc.link_request(r_old, context_id=context_id)
    record = svc.repository.get(record.workflow_id)
    assert record is not None and record.step("step_a").request_ids == ("req_cp3b_old",)

    # Now open step_b as well (so both step_a and step_b cover fn:schedules@write).
    record = svc.progress(record, WorkflowProgressV2(step_id="step_b", state="running", summary="Start B"))
    requests.withdraw("req_cp3b_old", why=SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON)

    r_new = requests.service.store.create_request(
        AccessRequestV1(
            request_id="req_cp3b_new",
            team_id=TEAM,
            requester_agent_id=principal.agent_id,
            requester_agent_type=principal.agent_type,
            person_id=person.person_id,
            subject=principal.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="replacement ask",
            task_id=task_id,
            work_id=principal.work_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=now,
        )
    )
    svc.link_request(r_new, context_id=context_id)
    after = svc.repository.get(record.workflow_id)
    assert after is not None
    assert after.step("step_a").request_ids == ("req_cp3b_new",)
    assert after.step("step_b").request_ids == ()
    assert after.unassigned_request_ids == ()
    assert any(ev.code == "request_superseded" and ev.step_id == "step_a" for ev in svc.repository.events(after.workflow_id))

    # Contrast: a custody-move withdrawal on step_moved is NOT stripped when a replacement links.
    r_moved = requests.service.store.create_request(
        AccessRequestV1(
            request_id="req_cp3b_moved",
            team_id=TEAM,
            requester_agent_id=principal.agent_id,
            requester_agent_type=principal.agent_type,
            person_id=person.person_id,
            subject=principal.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="before move",
            task_id=task_id,
            work_id=principal.work_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=now,
        )
    )
    svc.link_request(r_moved, context_id=context_id)
    requests.withdraw("req_cp3b_moved", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    r_moved_rep = requests.service.store.create_request(
        AccessRequestV1(
            request_id="req_cp3b_moved_rep",
            team_id=TEAM,
            requester_agent_id=principal.agent_id,
            requester_agent_type=principal.agent_type,
            person_id=person.person_id,
            subject=principal.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="after move",
            task_id=task_id,
            work_id=principal.work_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=now,
        )
    )
    svc.link_request(r_moved_rep, context_id=context_id)
    after_moved = svc.repository.get(record.workflow_id)
    assert after_moved is not None
    assert after_moved.step("step_moved").request_ids == ("req_cp3b_moved", "req_cp3b_moved_rep")


def test_clear_superseded_access_and_completion_self_heal_while_unrelated_withdrawals_still_block(
    lead, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #258 CP3b: clear_superseded_access removes superseded ids (retrying conflict), completion/evidence self-heal if watcher missed, while unrelated/custody-move withdrawals still block."""

    from access_control.requests import (
        CUSTODY_MOVE_WITHDRAWAL_REASON,
        SUPERSEDED_ALREADY_HELD_REASON,
        SupersededAccessKey,
    )
    from custom_messages.contracts.access_v2 import GrantLifetime, GrantV1, SubjectKind, SubjectRefV1
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    svc = workflow_service_for(lead)
    requests = access_runtime.runtime_requests(lead)
    principal, person, task_id = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
    context_id = access_runtime.verified_context_id(lead)

    prop = WorkflowProposalV2.model_validate(
        {
            "title": "Clear superseded and self-heal",
            "goal": "Verify clear_superseded_access and completion self-heal.",
            "target_agent_type": lead.named_agent_type,
            "steps": [
                {
                    "step_id": "step_clear",
                    "title": "Cleared via watcher",
                    "reason": "Schedules",
                    "kind": "capability",
                    "success_criterion": "Schedules granted.",
                    "tool_access": [{"tool_id": SCHEDULES, "level": "write"}],
                },
                {
                    "step_id": "step_heal",
                    "title": "Healed at completion",
                    "reason": "Publishing",
                    "kind": "capability",
                    "success_criterion": "Publishing granted.",
                    "tool_access": [{"tool_id": "fn:publishing", "level": "write"}],
                },
                {
                    "step_id": "step_block",
                    "title": "Blocked by custody move",
                    "reason": "GitHub",
                    "kind": "capability",
                    "success_criterion": "GitHub granted.",
                    "tool_access": [{"tool_id": "cli:github", "level": "read"}],
                },
            ],
        }
    )
    record = svc.submit(
        prop,
        requester=WorkflowRequester(
            agent_id=lead.id,
            agent_type=lead.named_agent_type,
            team_id=TEAM,
            person_id=person.person_id,
            context_id=context_id,
        ),
        task_id=task_id,
        idempotency_key="wf-cp3b-clear-heal",
        catalog=access_runtime.runtime_access(lead).catalog,
    )
    for sid in ("step_clear", "step_heal", "step_block"):
        record = svc.progress(record, WorkflowProgressV2(step_id=sid, state="running", summary="Start"))

    # 1. End-to-end already_held retry withdraws r1 and triggers WorkflowRequestWatcher.clear_superseded (with one WorkflowConflict retry!).
    r1 = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.WRITE,
        reason="need schedules",
        lifetime=GrantLifetime.TASK,
        task_id=task_id,
    ).request
    assert r1 is not None
    assert svc.repository.get(record.workflow_id).step("step_clear").request_ids == (r1.request_id,)

    requests.service.grant_by_person(
        person,
        GrantV1(
            grant_id="g_cp3b_sched_oob",
            team_id=TEAM,
            subject=principal.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=principal.work_id,
            for_person_id=person.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
            reason="out of band",
            created_at_utc=requests.service.clock(),
        ),
    )

    real_save = svc.repository.save
    attempts = [0]

    def _conflict_once(*args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise WorkflowConflict("simulated concurrent workflow update")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(svc.repository, "save", _conflict_once)
    outcome = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.WRITE,
        reason="retry when already held",
        lifetime=GrantLifetime.TASK,
        task_id=task_id,
    )
    monkeypatch.setattr(svc.repository, "save", real_save)
    assert outcome.already_held and attempts[0] == 2
    after_clear = svc.repository.get(record.workflow_id)
    assert after_clear is not None and after_clear.step("step_clear").request_ids == ()
    after_clear = svc.progress(
        after_clear, WorkflowProgressV2(step_id="step_clear", state="complete", summary="Cleared and done")
    )
    assert after_clear.step("step_clear").state is WorkflowStepState.COMPLETE

    # 2. If clear_superseded was skipped/failed, _step_evidence hides the superseded withdrawal AND completion strips it.
    r2 = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
        level=AccessLevel.WRITE,
        reason="need publishing",
        lifetime=GrantLifetime.TASK,
        task_id=task_id,
    ).request
    assert r2 is not None
    requests.withdraw(r2.request_id, why=SUPERSEDED_ALREADY_HELD_REASON)
    rec_before_heal = svc.repository.get(record.workflow_id)
    assert rec_before_heal is not None and rec_before_heal.step("step_heal").request_ids == (r2.request_id,)
    ev_step = next(item for item in svc.evidence(rec_before_heal) if item["step_id"] == "step_heal")
    assert ev_step["request_ids"] == [] and ev_step["requests"] == []
    healed = svc.progress(
        rec_before_heal, WorkflowProgressV2(step_id="step_heal", state="complete", summary="Self-healed")
    )
    assert healed.step("step_heal").state is WorkflowStepState.COMPLETE
    assert healed.step("step_heal").request_ids == ()

    # 3. Unreplaced custody-move withdrawal is NOT stripped by evidence or completion and still blocks.
    r3 = requests.submit(
        requester=principal,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.READ,
        reason="need github",
        lifetime=GrantLifetime.TASK,
        task_id=task_id,
    ).request
    assert r3 is not None
    requests.withdraw(r3.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    rec_block = svc.repository.get(record.workflow_id)
    assert rec_block is not None
    with pytest.raises(WorkflowConflict, match="moved to another agent"):
        svc.progress(rec_block, WorkflowProgressV2(step_id="step_block", state="complete", summary="Try completing"))
    # Even calling clear_superseded_access explicitly does NOT remove the custody-move withdrawal.
    svc.clear_superseded_access(
        SupersededAccessKey(
            team_id=TEAM,
            task_id=task_id,
            person_id=person.person_id,
            requester_agent_type=principal.agent_type,
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
            level=AccessLevel.READ,
            hand_on=False,
        ),
        context_id=context_id,
    )
    assert svc.repository.get(record.workflow_id).step("step_block").request_ids == (r3.request_id,)


def test_end_to_end_person_lacks_flip_swaps_workflow_step_and_completes(tmp_path: Path) -> None:
    """PR #258 CP3b: end-to-end person_lacks_access flip (True->False) withdraws old card, swaps replacement into step in-place, and completes cleanly."""

    from access_control.entities import PersonPrincipal
    from custom_messages.contracts.access_v2 import GrantLifetime, GrantV1, SubjectKind, SubjectRefV1
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    member = PersonPrincipal("member-cp3b", TEAM, ("member",))
    lead = make_agent(
        tmp_path,
        task_id="task-cp3b-member",
        signed=signed_context(member),
    )
    svc = workflow_service_for(lead)
    requests = access_runtime.runtime_requests(lead)
    principal, _person, _tid = access_runtime.task_access(lead, access_runtime.runtime_access(lead))
    context_id = access_runtime.verified_context_id(lead)

    prop = WorkflowProposalV2.model_validate(
        {
            "title": "Member publishing workflow",
            "goal": "Flip person_lacks_access and swap card in place.",
            "target_agent_type": lead.named_agent_type,
            "steps": [
                {
                    "step_id": "step_x",
                    "title": "X posts access",
                    "reason": "Post update",
                    "kind": "capability",
                    "success_criterion": "X posts access granted.",
                    "tool_access": [{"tool_id": "cli:x", "level": "write"}],
                },
            ],
        }
    )
    record = svc.submit(
        prop,
        requester=WorkflowRequester(
            agent_id=lead.id,
            agent_type=lead.named_agent_type,
            team_id=TEAM,
            person_id=member.person_id,
            context_id=context_id,
        ),
        task_id="task-cp3b-member",
        idempotency_key="wf-cp3b-flip",
        catalog=access_runtime.runtime_access(lead).catalog,
    )
    record = svc.progress(record, WorkflowProgressV2(step_id="step_x", state="running", summary="Start"))

    # 1. Member lacks cli:x write -> first ask links r1 (person_lacks_access=True).
    r1 = requests.submit(
        requester=principal,
        person=member,
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:x"),
        level=AccessLevel.WRITE,
        reason="need x posts",
        lifetime=GrantLifetime.TASK,
        task_id="task-cp3b-member",
    ).request
    assert r1 is not None and r1.person_lacks_access is True
    assert svc.repository.get(record.workflow_id).step("step_x").request_ids == (r1.request_id,)

    # 2. Owner grants member cli:x write -> retry flips person_lacks_access to False, withdraws r1 as superseded,
    # creates r2, and swaps r1 -> r2 in place on step_x!
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="g_cp3b_member_x",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:x"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            reason="member can now use x",
            created_at_utc=requests.service.clock(),
        ),
    )
    r2_outcome = requests.submit(
        requester=principal,
        person=member,
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:x"),
        level=AccessLevel.WRITE,
        reason="retry after member got access",
        lifetime=GrantLifetime.TASK,
        task_id="task-cp3b-member",
    )
    assert r2_outcome.request is not None and not r2_outcome.reused
    assert r2_outcome.request.request_id != r1.request_id and r2_outcome.request.person_lacks_access is False
    mid = svc.repository.get(record.workflow_id)
    assert mid is not None and mid.step("step_x").request_ids == (r2_outcome.request.request_id,)
    assert any(ev.code == "request_superseded" and ev.step_id == "step_x" for ev in svc.repository.events(mid.workflow_id))

    # 3. Member approves r2 -> step_x completes cleanly with zero stale withdrawn links blocking it!
    requests.decide(r2_outcome.request.request_id, member, AccessReviewChoice.APPROVE)
    done = svc.progress(mid, WorkflowProgressV2(step_id="step_x", state="complete", summary="Approved and done"))
    assert done.step("step_x").state is WorkflowStepState.COMPLETE


