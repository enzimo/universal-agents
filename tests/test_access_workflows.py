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
from tests.broker_access_support import context_signer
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

    system = make_agent(tmp_path, task_id="task-system", signed=context_signer().issue(team_id=TEAM, person_id=None))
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


def _ctx_id(agent, task_id: str) -> str:
    return agent.task_manager.get_task_info(task_id).meta.gateway_context.task_context.context.context_id


def _make_access_req(
    *,
    request_id: str,
    task_id: str = "task-worker",
    person_id: str = OWNER.person_id,
    agent_type: str = WORKER_TYPE,
    target: TargetRefV1 | None = None,
    level: AccessLevel = AccessLevel.READ,
    hand_on: bool = False,
    status: AccessRequestStatus = AccessRequestStatus.WAITING,
    decision_note: str = "",
):
    from datetime import datetime, timezone

    from custom_messages.contracts.access_v2 import AccessRequestV1, SubjectKind, SubjectRefV1

    return AccessRequestV1(
        request_id=request_id,
        team_id=TEAM,
        requester_agent_id=f"agent-{agent_type}",
        requester_agent_type=agent_type,
        person_id=person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type),
        target=target or TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=level,
        reason="Need access",
        task_id=task_id,
        work_id="ctx-work",
        hand_on=hand_on,
        status=status,
        decision_note=decision_note,
        created_at_utc=datetime(2026, 12, 4, tzinfo=timezone.utc),
    )


def test_link_request_replaces_superseded_withdrawn_in_place_for_waiting_granted_and_denied(
    tmp_path: Path,
) -> None:
    """Durable swap in _link_once handles WAITING, GRANTED (state preserved), and DENIED replacements."""

    from access_control.requests import (
        SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
        SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    for case, reason, repl_status, expected_state, expected_code in (
        (
            "waiting",
            SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            AccessRequestStatus.WAITING,
            WorkflowStepState.WAITING,
            "request_superseded",
        ),
        (
            "granted",
            SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON,
            AccessRequestStatus.GRANTED,
            WorkflowStepState.WAITING,
            "request_superseded",
        ),
        (
            "denied",
            SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            AccessRequestStatus.DENIED,
            WorkflowStepState.FAILED,
            "step_denied",
        ),
    ):
        lead = make_agent(tmp_path / case, task_id=f"task-lead-{case}")
        flow = publish(lead, key=f"swap-{case}")
        progress(lead, flow["workflow_id"], "account", "complete", "Linked")
        progress(lead, flow["workflow_id"], "research", "running")
        ctx_id = _ctx_id(lead, f"task-lead-{case}")
        service = workflow_service_for(lead)
        store = service.access_store()

        old_req = _make_access_req(request_id=f"req-old-{case}", status=AccessRequestStatus.WAITING)
        store.create_request(old_req)
        service.link_request(old_req, context_id=ctx_id)
        assert workflow(lead, flow["workflow_id"]).step("research").state is WorkflowStepState.WAITING

        withdrawn = old_req.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": reason}
        )
        store.finish_request(withdrawn)

        repl = _make_access_req(request_id=f"req-new-{case}", status=repl_status)
        store.create_request(repl)
        service.link_request(repl, context_id=ctx_id)

        rec = workflow(lead, flow["workflow_id"])
        step = rec.step("research")
        assert step.request_ids == (repl.request_id,)
        assert step.state is expected_state
        assert step.blocked_by_person is (repl_status is AccessRequestStatus.DENIED)

        diag = service.diagnostics(rec)
        codes = [ev["code"] for ev in diag["events"] if ev["step_id"] == "research"]
        assert expected_code in codes
        if expected_code == "request_superseded":
            sup_ev = next(ev for ev in diag["events"] if ev["code"] == "request_superseded")
            assert "replaced or removed" in sup_ev["explanation"]

        if repl_status is AccessRequestStatus.GRANTED:
            done = progress(lead, flow["workflow_id"], "research", "complete", "Done")
            assert "workflow_id" in done, done
        elif repl_status is AccessRequestStatus.WAITING:
            store.finish_request(repl.model_copy(update={"status": AccessRequestStatus.GRANTED}))
            done = progress(lead, flow["workflow_id"], "research", "complete", "Done")
            assert "workflow_id" in done, done


def _setup_linked_workflow_env(tmp_path: Path, *, tool_id: str = "cli:x", level: str = "write", person=None):
    """Build a real AccessService + AccessRequests wired to an AccessWorkflowService for end-to-end tests."""

    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from access_control.entities import PersonPrincipal, agent_role_resolver
    from custom_agents.access_workflows import WorkflowRequestWatcher
    from storage.access_repository import AccessRepository
    from tests.access_workflow_support import BINARY

    member = person or PersonPrincipal("member-1", TEAM, ("member",))
    ctx_id = "ctx-e2e-supersede"
    storage = storage_settings(tmp_path)
    workflows = AccessWorkflowService(AccessWorkflowRepository(storage))
    plan = proposal()
    for item in plan["steps"]:
        if item["step_id"] == "research":
            item["tool_access"] = [{"tool_id": tool_id, "level": level}]
    record = workflows.submit(
        WorkflowProposalV2.model_validate(plan),
        requester=WorkflowRequester("agent-lead", "TeamArchitect", TEAM, member.person_id, context_id=ctx_id),
        task_id="task-lead",
        idempotency_key="e2e",
        catalog=load_catalog(None),
    )
    for step_id, state in (("account", "complete"), ("research", "running")):
        record = workflows.progress(record, WorkflowProgressV2(step_id=step_id, state=state, summary="ok"))
    service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver("TeamArchitect"),
    )
    requests = AccessRequests(
        service=service,
        inbox=StoredAccessInbox(service.store),
        lead_agent_type="TeamArchitect",
        watcher=WorkflowRequestWatcher(lambda: workflows, lambda: ctx_id),
    )
    return workflows, record.workflow_id, service, requests, member, ctx_id
