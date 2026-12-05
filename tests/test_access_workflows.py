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
from assistant_gateway.config import INSTANCE_CONFIG_SCHEMA_VERSION, GatewayInstanceConfig
from custom_agents import access_runtime
from custom_agents.access_workflows import (
    AccessWorkflowService,
    WorkflowRequester,
    workflow_service_for,
)
from custom_agents.team_config_helpers import filter_agent_tools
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
from custom_tools.provider_contract import tool_name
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


@pytest.mark.parametrize("example", EXAMPLES, ids=[item["title"] for item in EXAMPLES])
def test_the_documented_examples_are_valid_plans_that_end_with_a_check(example, tmp_path) -> None:
    agent = make_agent(tmp_path)
    flow = publish(agent, example, key=example["title"])
    record = workflow(agent, flow["workflow_id"])
    assert record.steps[-1].step_id == "verify", "setup alone does not finish a goal"
    early = progress(agent, flow["workflow_id"], "verify", "running")
    assert early["status"] == "refused"
    for step in record.steps:
        done = progress(agent, flow["workflow_id"], step.step_id, "complete", "Checked result for the example")
    assert done["phase"] == "complete"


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


def test_the_configured_step_limit_applies(tmp_path: Path) -> None:
    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        f"schema_version: {INSTANCE_CONFIG_SCHEMA_VERSION}\ninstance_name: test\ninstance_root: {tmp_path}\n"
        "access_workflows:\n  max_steps: 3\n", encoding="utf-8"
    )
    agent = make_agent(tmp_path)
    agent._access_workflow_limits_loaded = False
    agent.instance_config_path = str(config_path)
    refused = run_tool(agent, tools.submit_access_workflow, proposal(), "k")
    assert refused["reason"] == "A workflow may have at most 3 steps."


def test_the_old_human_interaction_keys_are_refused_with_their_new_names(tmp_path: Path) -> None:
    # The whole human_interactions block is refused (4d-6); the message still
    # names where the two workflow limits went.
    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        f"schema_version: {INSTANCE_CONFIG_SCHEMA_VERSION}\ninstance_name: test\ninstance_root: {tmp_path}\n"
        "human_interactions:\n  workflow_diagnostic_event_limit: 50\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="access_workflows.diagnostic_event_limit"):
        GatewayInstanceConfig.load(str(config_path))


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


def test_requests_no_single_open_step_expects_are_kept_as_not_on_a_step(lead) -> None:
    flow = publish(lead)
    # Nothing is running yet.
    early = ask_change(lead, RESTARTS, "early")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "restart", "running")
    on_step = ask_change(lead, RESTARTS, "later")

    record = workflow(lead, flow["workflow_id"])
    assert record.unassigned_request_ids == (early.request_id,)
    assert record.step("restart").request_ids == (on_step.request_id,)
    codes = [event.code for event in workflow_service_for(lead).repository.events(flow["workflow_id"], limit=50)]
    assert "request_not_on_step" in codes and "request_waiting" in codes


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


def test_progress_follows_dependencies_and_uncertain_results_are_checked_first(lead) -> None:
    flow = publish(lead)
    early = progress(lead, flow["workflow_id"], "verify", "running")
    assert "prerequisites first" in early["reason"]
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    missing_recovery = progress(lead, flow["workflow_id"], "research", "outcome_unknown", "The call timed out")
    assert missing_recovery["status"] == "refused"
    progress(lead, flow["workflow_id"], "research", "outcome_unknown", "The call timed out",
             recovery="Check whether the schedule exists")
    retry = progress(lead, flow["workflow_id"], "research", "running")
    assert "Check the previous result" in retry["reason"]
    required = progress(lead, flow["workflow_id"], "restart", "omitted", "Skip")
    assert "required step cannot be left out" in required["reason"]


def test_a_step_can_be_corrected_until_a_request_is_linked(lead) -> None:
    flow = publish(lead)
    corrected = run_tool(lead, tools.revise_access_workflow_step, flow["workflow_id"], "restart",
                         ["team_skill_install"], [], "The plan installs a skill instead of restarting")
    assert corrected["access_changed"] is False
    assert workflow(lead, flow["workflow_id"]).step("restart").change_kinds == ("team_skill_install",)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    ask_change(lead, SPECIALISTS, "crawler")
    refused = run_tool(lead, tools.revise_access_workflow_step, flow["workflow_id"], "specialist",
                       ["runtime_restart"], [], "Wrong kind")
    assert "without linked requests" in refused["reason"]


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


def test_diagnostics_list_structure_without_request_reasons_or_titles(lead) -> None:
    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "specialist", "running")
    ask_change(lead, SPECIALISTS, "crawler")
    service = workflow_service_for(lead)
    report = service.diagnostics(service.repository.get(flow["workflow_id"]))
    text = json.dumps(report)
    assert report["schema_version"] == 3
    assert "Needed for the plan" not in text and "Create the crawler specialist" not in text
    [attach] = [step for step in report["steps"] if step["step_id"] == "specialist"]
    assert attach["requests"][0]["outcome"] == "pending" and "title" not in attach["requests"][0]
    assert {event["code"] for event in report["events"]} >= {"plan_submitted", "request_waiting"}


# -- tools and access --------------------------------------------------------------


def test_the_team_lead_holds_the_workflow_tools_and_a_worker_does_not(lead, tmp_path) -> None:
    assert access_runtime.decide_call(lead, "submit_access_workflow", {}).allowed
    assert access_runtime.decide_call(lead, "request_access_workflow_approvals", {}).allowed
    worker = make_agent(tmp_path, agent_type=WORKER_TYPE, lead=False, task_id="task-worker")
    assert not access_runtime.decide_call(worker, "submit_access_workflow", {}).allowed


def test_with_authorization_off_only_the_batch_tool_is_hidden() -> None:
    names = [tool_name(tool) for tool in tools.PROVIDER.tools]
    assert "plan_routine_team_delegation" not in names
    visible = {tool_name(tool) for tool in filter_agent_tools(tools.PROVIDER.tools,
                                                              authorization_enabled=False)}
    assert visible == {"submit_access_workflow", "update_access_workflow", "revise_access_workflow_step",
                       "get_access_workflow"}
    assert len(filter_agent_tools(tools.PROVIDER.tools)) == 5


def test_with_authorization_off_a_plan_is_still_published_and_followed(tmp_path) -> None:
    agent = make_agent(tmp_path, enabled=False)
    flow = publish(agent)
    assert progress(agent, flow["workflow_id"], "account", "complete", "Linked")["phase"] == "running"
    batch = run_tool(agent, tools.get_access_workflow, flow["workflow_id"])
    assert batch["steps_now"][0]["state"] == "complete"


def test_a_folder_request_is_shown_off_the_steps_without_an_error(lead) -> None:
    """Steps name tools and changes, not folders, so a folder request is expected off the steps."""

    flow = publish(lead)
    requests = access_runtime.runtime_requests(lead)
    person, task_id = access_runtime.task_person(lead, access_runtime.runtime_access(lead))
    request = requests.submit(
        requester=access_runtime.agent_principal(lead),
        person=person,
        target=TargetRefV1(kind=TargetKind.FOLDER, id="data/reports"),
        level=AccessLevel.READ,
        reason="The report data",
        task_id=task_id,
    ).request

    record = workflow(lead, flow["workflow_id"])
    assert request.request_id in record.unassigned_request_ids
    events = workflow_service_for(lead).repository.events(flow["workflow_id"], limit=50)
    [event] = [event for event in events if event.code == "folder_request_not_on_step"]
    assert event.kind == "progress"
    assert not any(event.code == "request_not_on_step" for event in events)


def test_c07_omitted_optional_prerequisites_still_block_dependent_steps(tmp_path: Path) -> None:
    """C07: base dependency rule stays intact for all ordinary workflows (denied, closed setup, or agent-omitted)."""

    from custom_agents.access_workflow_setup_hooks import link_setup_request, record_setup_result
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_messages.contracts.credentials_v1 import ToolSetupRequestV1, ToolSetupResultV1

    def _plan_with_optional_prereq(*, with_setup: bool = False) -> dict:
        prereq: dict = {
            "step_id": "research",
            "title": "Optional prerequisite step",
            "reason": "Gather context first",
            "kind": "account" if with_setup else "work",
            "optional": True,
            "success_criterion": "Done",
        }
        if with_setup:
            prereq["tool_setup"] = [{"tool_id": "cli:github", "kind": "sign_in", "owner": "person"}]
        else:
            prereq["tool_access"] = [{"tool_id": SCHEDULES, "level": "read"}]
        return {
            "title": "Optional prereq workflow",
            "goal": "Verify dependent steps stay blocked when an optional prerequisite is omitted",
            "target_agent_type": "TeamArchitect",
            "steps": [
                prereq,
                {
                    "step_id": "verify",
                    "title": "Verify result",
                    "reason": "Depends on research",
                    "kind": "review",
                    "depends_on": ["research"],
                    "success_criterion": "Verified",
                },
            ],
        }

    # 1. Denied optional prerequisite (becomes OMITTED + blocked_by_person, superseded=False) blocks verify.
    lead_denied = make_agent(tmp_path / "denied", task_id="task-c07-denied")
    flow_denied = publish(lead_denied, _plan_with_optional_prereq(), key="c07-denied")
    assert "workflow_id" in progress(lead_denied, flow_denied["workflow_id"], "research", "running")
    req = ask_tool(lead_denied, SCHEDULES, AccessLevel.READ)
    people_side(lead_denied).decide(req.request_id, OWNER, AccessReviewChoice.DENY)
    workflow_service_for(lead_denied).record_denial(flow_denied["workflow_id"], req.request_id)
    rec_denied = workflow(lead_denied, flow_denied["workflow_id"])
    assert rec_denied.step("research").state is WorkflowStepState.OMITTED
    assert rec_denied.step("research").blocked_by_person is True
    assert rec_denied.step("research").superseded is False
    assert rec_denied.incomplete_dependencies(rec_denied.step("verify")) == ["research"]
    refused_denied = progress(lead_denied, flow_denied["workflow_id"], "verify", "running")
    assert "prerequisites" in refused_denied["reason"]

    # 2. Agent-omitted optional prerequisite (state=OMITTED, blocked_by_person=False, superseded=False) blocks verify.
    lead_omitted = make_agent(tmp_path / "omitted", task_id="task-c07-omitted")
    flow_omitted = publish(lead_omitted, _plan_with_optional_prereq(), key="c07-omitted")
    assert "workflow_id" in progress(lead_omitted, flow_omitted["workflow_id"], "research", "omitted", "Skipped by agent")
    rec_omitted = workflow(lead_omitted, flow_omitted["workflow_id"])
    assert rec_omitted.step("research").state is WorkflowStepState.OMITTED
    assert rec_omitted.step("research").blocked_by_person is False
    assert rec_omitted.step("research").superseded is False
    assert rec_omitted.incomplete_dependencies(rec_omitted.step("verify")) == ["research"]
    refused_omitted = progress(lead_omitted, flow_omitted["workflow_id"], "verify", "running")
    assert "prerequisites" in refused_omitted["reason"]

    # 3. Closed setup page on an optional prerequisite (OMITTED + blocked_by_person, superseded=False) blocks verify.
    lead_setup = make_agent(tmp_path / "setup", task_id="task-c07-setup")
    flow_setup = publish(lead_setup, _plan_with_optional_prereq(with_setup=True), key="c07-setup-declined")
    setup_req = ToolSetupRequestV1(
        setup_request_id="setup-c07-1",
        team_id=TEAM,
        person_id=OWNER.person_id,
        parent_task_id="task-c07-setup",
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        reason="Sign in to GitHub",
        requester_agent_id=lead_setup.id,
        requester_agent_type="TeamArchitect",
    )
    meta = lead_setup.task_manager.get_task_info("task-c07-setup").meta
    link_setup_request(lead_setup, setup_req, meta)
    setup_res = ToolSetupResultV1(
        setup_request_id="setup-c07-1",
        team_id=TEAM,
        person_id=OWNER.person_id,
        parent_task_id="task-c07-setup",
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        status="declined",
        source="task_request",
        message="Closed without signing in.",
    )
    record_setup_result(lead_setup, setup_res, meta)
    rec_setup = workflow(lead_setup, flow_setup["workflow_id"])
    assert rec_setup.step("research").state is WorkflowStepState.OMITTED
    assert rec_setup.step("research").blocked_by_person is True
    assert rec_setup.step("research").superseded is False
    assert rec_setup.incomplete_dependencies(rec_setup.step("verify")) == ["research"]
    refused_setup = progress(lead_setup, flow_setup["workflow_id"], "verify", "running")
    assert "prerequisites" in refused_setup["reason"]


def test_c12_supersede_step_refuses_completed_step(tmp_path: Path) -> None:
    """C12: supersede_step refuses a COMPLETE step instead of turning it into OMITTED."""

    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    lead = make_agent(tmp_path, task_id="task-c12-complete")
    flow = publish(lead, key="c12-complete")
    service = workflow_service_for(lead)
    initial = workflow(lead, flow["workflow_id"])
    step_id = initial.steps[0].step_id
    assert "workflow_id" in progress(lead, flow["workflow_id"], step_id, "complete", "Approved")
    rec = workflow(lead, flow["workflow_id"])
    assert rec.step(step_id).state is WorkflowStepState.COMPLETE

    with pytest.raises(WorkflowConflict, match="completed"):
        service.supersede_step(rec, step_id, summary="Superseded.", code="setup_superseded")

    after = workflow(lead, flow["workflow_id"])
    assert after.step(step_id).state is WorkflowStepState.COMPLETE
    assert after.step(step_id).superseded is False


def test_f3_reused_access_request_after_crash_before_link_links_and_denial_blocks_step(
    lead, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3: crash after create_request before _stored still links on reuse so denial blocks the step."""

    from access_control.decisions import HandDownRefused
    from access_control.requests import AccessRequests
    from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestStatus, AccessReviewChoice

    class _Crash(BaseException):
        pass

    flow = publish(lead)
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    worker_task = lead.task_manager.get_task_info("task-lead").meta.gateway_context.task_context
    worker = make_agent(tmp_path, agent_type=WORKER_TYPE, lead=False, task_id="task-worker", signed=worker_task)

    original = AccessRequests._stored

    def _crash(self, request):
        raise _Crash()

    monkeypatch.setattr(AccessRequests, "_stored", _crash)
    with pytest.raises(_Crash):
        ask_tool(worker, SCHEDULES, AccessLevel.READ)
    monkeypatch.setattr(AccessRequests, "_stored", original)
    [stored] = access_runtime.runtime_requests(worker).service.store.list_requests(TEAM)
    assert stored.status is AccessRequestStatus.WAITING
    assert workflow(lead, flow["workflow_id"]).step("research").request_ids == ()

    # Retry reuses the row and links it to the workflow step.
    retried = ask_tool(worker, SCHEDULES, AccessLevel.READ)
    assert retried.request_id == stored.request_id
    record = workflow(lead, flow["workflow_id"])
    assert record.step("research").request_ids == (stored.request_id,)
    assert record.unassigned_request_ids == ()

    # Denying the reused request closes the step and refuses a repeat ask.
    people_side(lead).decide(stored.request_id, OWNER, AccessReviewChoice.DENY)
    with pytest.raises(HandDownRefused):
        ask_tool(worker, SCHEDULES, AccessLevel.READ)
    after = workflow(lead, flow["workflow_id"])
    assert after.step("research").blocked_by_person is True


def test_c22_decision_during_retry_rebind_closes_denied_step_and_records_person_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C22: DENY during retry rebind after a pre-link crash closes the step with step_denied (never request_granted_at_once); APPROVE records decision_recorded."""

    from access_control.requests import AccessRequests
    from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestStatus, AccessReviewChoice
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from storage.access_repository import AccessRepository

    class _Crash(BaseException):
        pass

    # Part 1: crash before _stored, then DENY lands during rebind on retry.
    lead_deny = make_agent(tmp_path / "deny", task_id="task-lead-deny")
    flow_deny = publish(lead_deny, key="c22-deny")
    progress(lead_deny, flow_deny["workflow_id"], "account", "complete", "Linked")
    progress(lead_deny, flow_deny["workflow_id"], "research", "running")
    worker_ctx_deny = lead_deny.task_manager.get_task_info("task-lead-deny").meta.gateway_context.task_context
    worker_1 = make_agent(
        tmp_path / "deny",
        agent_type=WORKER_TYPE,
        lead=False,
        task_id="task-worker-deny",
        signed=worker_ctx_deny,
    )
    original_stored = AccessRequests._stored

    def _crash_link(self, request):
        raise _Crash()

    monkeypatch.setattr(AccessRequests, "_stored", _crash_link)
    with pytest.raises(_Crash):
        ask_tool(worker_1, SCHEDULES, AccessLevel.READ)
    monkeypatch.setattr(AccessRequests, "_stored", original_stored)

    [stored_deny] = access_runtime.runtime_requests(worker_1).service.store.list_requests(TEAM)
    assert stored_deny.status is AccessRequestStatus.WAITING
    assert workflow(lead_deny, flow_deny["workflow_id"]).step("research").request_ids == ()

    real_rebind = AccessRepository.rebind_requests

    def _deny_during_rebind(self, team_id, request_ids, **kw):
        people_side(lead_deny).decide(stored_deny.request_id, OWNER, AccessReviewChoice.DENY)
        return real_rebind(self, team_id, request_ids, **kw)

    monkeypatch.setattr(AccessRepository, "rebind_requests", _deny_during_rebind)
    worker_2 = make_agent(
        tmp_path / "deny",
        agent_type=WORKER_TYPE,
        lead=False,
        task_id="task-worker-deny",
        signed=worker_ctx_deny,
    )
    worker_2.id = f"{worker_1.id}-restarted"
    outcome_deny = access_runtime.runtime_requests(worker_2).submit(
        requester=access_runtime.agent_principal(worker_2),
        person=OWNER,
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.READ,
        reason="Need schedules",
        task_id="task-worker-deny",
    )
    monkeypatch.setattr(AccessRepository, "rebind_requests", real_rebind)

    assert outcome_deny.request is not None
    assert outcome_deny.request.request_id == stored_deny.request_id
    assert outcome_deny.request.status is AccessRequestStatus.DENIED
    rec_deny = workflow(lead_deny, flow_deny["workflow_id"])
    step_deny = rec_deny.step("research")
    assert step_deny.request_ids == (stored_deny.request_id,)
    assert step_deny.blocked_by_person is True
    assert step_deny.state is WorkflowStepState.FAILED
    events_deny = workflow_service_for(lead_deny).repository.events(flow_deny["workflow_id"])
    codes_deny = [ev.code for ev in events_deny if ev.step_id == "research"]
    assert "step_denied" in codes_deny
    assert "request_granted_at_once" not in codes_deny

    # Part 2: crash before _stored, then APPROVE lands during rebind on retry -> decision_recorded, not request_granted_at_once.
    lead_ok = make_agent(tmp_path / "approve", task_id="task-lead-ok")
    flow_ok = publish(lead_ok, key="c22-ok")
    progress(lead_ok, flow_ok["workflow_id"], "account", "complete", "Linked")
    progress(lead_ok, flow_ok["workflow_id"], "research", "running")
    worker_ctx_ok = lead_ok.task_manager.get_task_info("task-lead-ok").meta.gateway_context.task_context
    worker_ok_1 = make_agent(
        tmp_path / "approve",
        agent_type=WORKER_TYPE,
        lead=False,
        task_id="task-worker-ok",
        signed=worker_ctx_ok,
    )
    monkeypatch.setattr(AccessRequests, "_stored", _crash_link)
    with pytest.raises(_Crash):
        ask_tool(worker_ok_1, SCHEDULES, AccessLevel.READ)
    monkeypatch.setattr(AccessRequests, "_stored", original_stored)

    [stored_ok] = access_runtime.runtime_requests(worker_ok_1).service.store.list_requests(TEAM)

    def _approve_during_rebind(self, team_id, request_ids, **kw):
        people_side(lead_ok).decide(stored_ok.request_id, OWNER, AccessReviewChoice.APPROVE)
        return real_rebind(self, team_id, request_ids, **kw)

    monkeypatch.setattr(AccessRepository, "rebind_requests", _approve_during_rebind)
    worker_ok_2 = make_agent(
        tmp_path / "approve",
        agent_type=WORKER_TYPE,
        lead=False,
        task_id="task-worker-ok",
        signed=worker_ctx_ok,
    )
    worker_ok_2.id = f"{worker_ok_1.id}-restarted"
    outcome_ok = access_runtime.runtime_requests(worker_ok_2).submit(
        requester=access_runtime.agent_principal(worker_ok_2),
        person=OWNER,
        target=TargetRefV1(kind=TargetKind.TOOL, id=SCHEDULES),
        level=AccessLevel.READ,
        reason="Need schedules",
        task_id="task-worker-ok",
    )
    monkeypatch.setattr(AccessRepository, "rebind_requests", real_rebind)

    assert outcome_ok.request is not None
    assert outcome_ok.request.status is AccessRequestStatus.GRANTED
    rec_ok = workflow(lead_ok, flow_ok["workflow_id"])
    step_ok = rec_ok.step("research")
    assert step_ok.request_ids == (stored_ok.request_id,)
    assert step_ok.blocked_by_person is False
    assert step_ok.state is WorkflowStepState.RUNNING
    events_ok = workflow_service_for(lead_ok).repository.events(flow_ok["workflow_id"])
    codes_ok = [ev.code for ev in events_ok if ev.step_id == "research"]
    assert "decision_recorded" in codes_ok
    assert "request_granted_at_once" not in codes_ok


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


def test_link_request_does_not_replace_unrelated_or_mismatched_withdrawn_requests(tmp_path: Path) -> None:
    """Unrelated withdrawals (task ended, person withdrew), WAITING cards, and mismatched identities are never replaced."""

    from access_control.requests import SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON

    lead = make_agent(tmp_path, task_id="task-lead-guard")
    flow = publish(lead, key="guard")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    ctx_id = _ctx_id(lead, "task-lead-guard")
    service = workflow_service_for(lead)
    store = service.access_store()

    # 1. Ended-task withdrawal must stay untouched.
    ended = _make_access_req(request_id="req-ended", status=AccessRequestStatus.WAITING)
    # 2. Person-withdrawn request must stay untouched.
    person_withdrawn = _make_access_req(request_id="req-person-withdrawn", status=AccessRequestStatus.WAITING)
    # 3. Still-WAITING request must never be replaced.
    still_waiting = _make_access_req(request_id="req-waiting", status=AccessRequestStatus.WAITING)
    # 4. Superseded withdrawn request with a different hand_on flag must not be replaced (C04).
    diff_hand_on = _make_access_req(
        request_id="req-hand-on", status=AccessRequestStatus.WAITING, hand_on=True
    )
    # 5. Superseded withdrawn request with a different task_id must not be replaced (C04).
    diff_task = _make_access_req(
        request_id="req-other-task", task_id="task-worker-other", status=AccessRequestStatus.WAITING
    )
    for req in (ended, person_withdrawn, still_waiting, diff_hand_on, diff_task):
        store.create_request(req)
        service.link_request(req, context_id=ctx_id)

    store.finish_request(
        ended.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": "The task ended (failed) first.",
            }
        )
    )
    store.finish_request(
        person_withdrawn.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": "Withdrawn by the person.",
            }
        )
    )
    store.finish_request(
        diff_hand_on.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            }
        )
    )
    store.finish_request(
        diff_task.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            }
        )
    )

    repl = _make_access_req(request_id="req-repl", status=AccessRequestStatus.WAITING)
    store.create_request(repl)
    service.link_request(repl, context_id=ctx_id)

    step = workflow(lead, flow["workflow_id"]).step("research")
    assert step.request_ids == (
        ended.request_id,
        person_withdrawn.request_id,
        still_waiting.request_id,
        diff_hand_on.request_id,
        diff_task.request_id,
        repl.request_id,
    )


def test_link_request_replaces_superseded_at_max_step_requests_and_cleans_unassigned(tmp_path: Path) -> None:
    """Replacing a superseded id succeeds at MAX_STEP_REQUESTS and also cleans unassigned_request_ids."""

    from access_control.requests import SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON
    from custom_messages.contracts.access_workflow_v2 import MAX_STEP_REQUESTS

    lead = make_agent(tmp_path, task_id="task-lead-max")
    flow = publish(lead, key="max-cap")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    ctx_id = _ctx_id(lead, "task-lead-max")
    service = workflow_service_for(lead)
    store = service.access_store()

    # Fill the step to MAX_STEP_REQUESTS; mark the first one superseded.
    first = _make_access_req(request_id="req-cap-0", status=AccessRequestStatus.WAITING)
    store.create_request(first)
    service.link_request(first, context_id=ctx_id)
    for idx in range(1, MAX_STEP_REQUESTS):
        filler = _make_access_req(
            request_id=f"req-cap-{idx}", task_id=f"task-other-{idx}", status=AccessRequestStatus.WAITING
        )
        store.create_request(filler)
        service.link_request(filler, context_id=ctx_id)
    assert len(workflow(lead, flow["workflow_id"]).step("research").request_ids) == MAX_STEP_REQUESTS

    store.finish_request(
        first.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            }
        )
    )
    replacement = _make_access_req(request_id="req-cap-repl", status=AccessRequestStatus.WAITING)
    store.create_request(replacement)
    service.link_request(replacement, context_id=ctx_id)

    rec = workflow(lead, flow["workflow_id"])
    assert first.request_id not in rec.step("research").request_ids
    assert replacement.request_id in rec.step("research").request_ids
    assert len(rec.step("research").request_ids) == MAX_STEP_REQUESTS

    # Also test unassigned_request_ids (folder request never sits on a step).
    folder_target = TargetRefV1(kind=TargetKind.FOLDER, id="team/docs")
    old_folder = _make_access_req(request_id="req-folder-old", target=folder_target, status=AccessRequestStatus.WAITING)
    store.create_request(old_folder)
    service.link_request(old_folder, context_id=ctx_id)
    assert old_folder.request_id in workflow(lead, flow["workflow_id"]).unassigned_request_ids

    store.finish_request(
        old_folder.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
            }
        )
    )
    new_folder = _make_access_req(request_id="req-folder-new", target=folder_target, status=AccessRequestStatus.WAITING)
    store.create_request(new_folder)
    service.link_request(new_folder, context_id=ctx_id)

    rec_after = workflow(lead, flow["workflow_id"])
    assert old_folder.request_id not in rec_after.unassigned_request_ids
    assert new_folder.request_id in rec_after.unassigned_request_ids


def test_clear_superseded_access_removes_superseded_withdrawn_without_mutating_state_or_unrelated(
    tmp_path: Path,
) -> None:
    """clear_superseded removes matching superseded withdrawn ids on open steps, preserves state, and is idempotent."""

    from access_control.requests import SUPERSEDED_ALREADY_HELD_REASON, SupersededAccessKey
    from custom_agents.access_workflows import WorkflowRequestWatcher
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    lead = make_agent(tmp_path, task_id="task-lead-clear")
    flow = publish(lead, key="clear")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    ctx_id = _ctx_id(lead, "task-lead-clear")
    service = workflow_service_for(lead)
    watcher = WorkflowRequestWatcher(lambda: service, lambda: ctx_id)
    store = service.access_store()

    req = _make_access_req(request_id="req-held-1", status=AccessRequestStatus.WAITING)
    store.create_request(req)
    watcher.stored(req)
    key = SupersededAccessKey.from_request(req)
    assert key is not None

    # Calling clear_superseded while WAITING is a no-op (never unlinks a live request).
    watcher.clear_superseded(key)
    assert workflow(lead, flow["workflow_id"]).step("research").request_ids == (req.request_id,)

    # Unrelated ended-task withdrawal is untouched.
    ended = _make_access_req(request_id="req-ended-2", task_id="task-worker", status=AccessRequestStatus.WAITING)
    store.create_request(ended)
    watcher.stored(ended)
    store.finish_request(
        ended.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": "The task ended (cancelled) first.",
            }
        )
    )
    # Mark req as superseded on already_held.
    store.finish_request(
        req.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_ALREADY_HELD_REASON,
            }
        )
    )
    watcher.clear_superseded(key)

    rec = workflow(lead, flow["workflow_id"])
    step = rec.step("research")
    assert step.request_ids == (ended.request_id,)
    assert step.state is WorkflowStepState.WAITING
    version_after = rec.version

    # Idempotent repeat call makes no extra write.
    watcher.clear_superseded(key)
    assert workflow(lead, flow["workflow_id"]).version == version_after

    # Clean case with only the superseded request -> step can complete cleanly.
    lead_done = make_agent(tmp_path / "done", task_id="task-lead-done")
    flow_done = publish(lead_done, key="clear-done")
    progress(lead_done, flow_done["workflow_id"], "account", "complete", "Linked")
    progress(lead_done, flow_done["workflow_id"], "research", "running")
    ctx_done = _ctx_id(lead_done, "task-lead-done")
    svc_done = workflow_service_for(lead_done)
    watcher_done = WorkflowRequestWatcher(lambda: svc_done, lambda: ctx_done)
    req_done = _make_access_req(request_id="req-held-done", status=AccessRequestStatus.WAITING)
    svc_done.access_store().create_request(req_done)
    watcher_done.stored(req_done)
    svc_done.access_store().finish_request(
        req_done.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_ALREADY_HELD_REASON,
            }
        )
    )
    key_done = SupersededAccessKey.from_request(req_done)
    assert key_done is not None
    watcher_done.clear_superseded(key_done)
    step_done = workflow(lead_done, flow_done["workflow_id"]).step("research")
    assert step_done.request_ids == ()
    assert step_done.state is WorkflowStepState.WAITING
    assert "workflow_id" in progress(lead_done, flow_done["workflow_id"], "research", "complete", "Already held")

    # Unassigned superseded folder request is removed too; closed/terminal workflows are untouched.
    folder_target = TargetRefV1(kind=TargetKind.FOLDER, id="team/docs")
    unassigned_req = _make_access_req(
        request_id="req-held-folder", target=folder_target, status=AccessRequestStatus.WAITING
    )
    svc_done.access_store().create_request(unassigned_req)
    watcher_done.stored(unassigned_req)
    assert unassigned_req.request_id in workflow(lead_done, flow_done["workflow_id"]).unassigned_request_ids
    svc_done.access_store().finish_request(
        unassigned_req.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": SUPERSEDED_ALREADY_HELD_REASON,
            }
        )
    )
    folder_key = SupersededAccessKey.from_request(unassigned_req)
    assert folder_key is not None
    watcher_done.clear_superseded(folder_key)
    assert unassigned_req.request_id not in workflow(lead_done, flow_done["workflow_id"]).unassigned_request_ids


def test_superseded_withdrawal_skipped_when_watcher_link_fails_while_unrelated_withdrawal_still_blocks(
    tmp_path: Path,
) -> None:
    """C05: a superseded withdrawal never blocks completion or evidence if linking fails; ended-task still blocks."""

    from access_control.requests import SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON
    from custom_agents.access_workflows import review_label

    lead = make_agent(tmp_path / "sup", task_id="task-lead-c05")
    flow = publish(lead, key="c05-superseded")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    ctx_id = _ctx_id(lead, "task-lead-c05")
    service = workflow_service_for(lead)
    store = service.access_store()

    r1 = _make_access_req(request_id="req-c05-1", status=AccessRequestStatus.WAITING)
    store.create_request(r1)
    service.link_request(r1, context_id=ctx_id)
    # Withdraw R1 as superseded, store and grant R2 WITHOUT calling link_request(R2) (swallowed watcher failure).
    store.finish_request(
        r1.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON}
        )
    )
    r2 = _make_access_req(request_id="req-c05-2", status=AccessRequestStatus.GRANTED).model_copy(
        update={"person_lacks_access": True}
    )
    store.create_request(r2)

    rec = workflow(lead, flow["workflow_id"])
    assert rec.step("research").request_ids == (r1.request_id,)
    ev = next(s for s in service.evidence(rec) if s["step_id"] == "research")
    assert ev["reason_code"] != "request_not_approved"
    assert ev["unsuccessful_request_ids"] == []
    assert ev["requests"] == []
    assert review_label(ev) is None

    done = service.progress(rec, WorkflowProgressV2(step_id="research", state="complete", summary="Finished after R2"))
    assert done.step("research").state.value == "complete"
    assert done.step("research").request_ids == ()

    # Unrelated ended-task withdrawal still shows in evidence and blocks completion.
    lead_ended = make_agent(tmp_path / "ended", task_id="task-lead-c05-ended")
    flow_ended = publish(lead_ended, key="c05-ended")
    progress(lead_ended, flow_ended["workflow_id"], "account", "complete", "Linked")
    progress(lead_ended, flow_ended["workflow_id"], "research", "running")
    ctx_ended = _ctx_id(lead_ended, "task-lead-c05-ended")
    svc_ended = workflow_service_for(lead_ended)
    store_ended = svc_ended.access_store()

    r_ended = _make_access_req(request_id="req-c05-ended", status=AccessRequestStatus.WAITING)
    store_ended.create_request(r_ended)
    svc_ended.link_request(r_ended, context_id=ctx_ended)
    store_ended.finish_request(
        r_ended.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": "The task ended (failed) first.",
            }
        )
    )
    rec_ended = workflow(lead_ended, flow_ended["workflow_id"])
    ev_ended = next(s for s in svc_ended.evidence(rec_ended) if s["step_id"] == "research")
    assert ev_ended["reason_code"] == "request_not_approved"
    assert ev_ended["unsuccessful_request_ids"] == [r_ended.request_id]
    with pytest.raises(WorkflowConflict, match="withdrawn"):
        svc_ended.progress(rec_ended, WorkflowProgressV2(step_id="research", state="complete", summary="Try complete"))


def test_two_covering_open_steps_swaps_in_place_without_per_id_reads_and_clear_retries_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06 & C07: two covering open steps swap onto the step holding R1 using one task query; clear retries conflict."""

    from access_control.requests import (
        SUPERSEDED_ALREADY_HELD_REASON,
        SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
        SupersededAccessKey,
    )

    lead = make_agent(tmp_path, task_id="task-lead-two")
    two_step_plan = proposal(
        title="Two covering steps",
        goal="Both open steps cover fn:schedules read",
        steps=[
            {
                "step_id": "step_a",
                "title": "First schedule step",
                "kind": "work",
                "reason": "Read schedules A",
                "success_criterion": "Schedules A checked",
                "tool_access": [{"tool_id": SCHEDULES, "level": "read"}],
            },
            {
                "step_id": "step_b",
                "title": "Second schedule step",
                "kind": "work",
                "reason": "Read schedules B",
                "success_criterion": "Schedules B checked",
                "tool_access": [{"tool_id": SCHEDULES, "level": "read"}],
            },
        ],
    )
    flow = publish(lead, plan=two_step_plan, key="two-covering")
    progress(lead, flow["workflow_id"], "step_a", "running")
    ctx_id = _ctx_id(lead, "task-lead-two")
    service = workflow_service_for(lead)
    store = service.access_store()

    r1 = _make_access_req(request_id="req-two-1", status=AccessRequestStatus.WAITING)
    store.create_request(r1)
    service.link_request(r1, context_id=ctx_id)
    assert workflow(lead, flow["workflow_id"]).step("step_a").request_ids == (r1.request_id,)

    # Now open step_b as well so two open steps cover fn:schedules.
    progress(lead, flow["workflow_id"], "step_b", "running")
    store.finish_request(
        r1.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON}
        )
    )
    r2 = _make_access_req(request_id="req-two-2", status=AccessRequestStatus.WAITING).model_copy(
        update={"person_lacks_access": True}
    )
    store.create_request(r2)

    get_calls = 0
    orig_get = store.get_request

    def _counting_get(request_id: str):
        nonlocal get_calls
        get_calls += 1
        return orig_get(request_id)

    monkeypatch.setattr(store, "get_request", _counting_get)
    service.link_request(r2, context_id=ctx_id)
    assert get_calls == 0

    rec = workflow(lead, flow["workflow_id"])
    assert rec.step("step_a").request_ids == (r2.request_id,)
    assert rec.step("step_b").request_ids == ()
    assert rec.unassigned_request_ids == ()

    # Test WorkflowConflict retry in clear_superseded_access.
    store.finish_request(
        r2.model_copy(update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": SUPERSEDED_ALREADY_HELD_REASON})
    )
    key = SupersededAccessKey.from_request(r2)
    assert key is not None
    attempts = {"count": 0}
    orig_clear_once = service._clear_superseded_once

    def _flaky_clear_once(workflow_id: str, k: SupersededAccessKey, **kw) -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise WorkflowConflict("concurrent edit")
        orig_clear_once(workflow_id, k, **kw)

    monkeypatch.setattr(service, "_clear_superseded_once", _flaky_clear_once)
    service.clear_superseded_access(key, context_id=ctx_id)
    assert attempts["count"] == 2
    assert workflow(lead, flow["workflow_id"]).step("step_a").request_ids == ()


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


def test_linked_workflow_supersede_false_to_true_replaces_and_completes(tmp_path: Path) -> None:
    """A1: probe scenario (False->True after one-time grant spend) replaces R1 with R2 and step completes."""

    from access_control.entities import AgentPrincipal
    from custom_messages.contracts.access_v2 import (
        GrantLifetime,
        GrantV1,
        OperationResolutionV1,
        SubjectKind,
        SubjectRefV1,
    )

    workflows, wf_id, service, requests, member, ctx_id = _setup_linked_workflow_env(tmp_path)
    x_target = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")
    worker = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx_id)
    service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=worker.type_subject(),
            target=x_target,
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        ),
    )
    person_grant = service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=x_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=ctx_id,
            uses_remaining=1,
            for_agent_type=worker.agent_type,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        ),
    )
    first = requests.submit(
        requester=worker,
        person=member,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Post once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-worker",
    )
    assert first.waiting and first.request is not None and not first.request.person_lacks_access
    assert workflows.repository.get(wf_id).step("research").request_ids == (first.request.request_id,)

    # Spend the person's one-time grant so person_lacks_access flips False -> True on retry.
    level = service.catalog.tools["cli:x"].operation("auth.status").level
    res = OperationResolutionV1(tool_id="cli:x", operation="auth.status", level=level, source="trusted")
    assert service.decide(agent=worker, person=member, resolution=res, task_id=ctx_id).allowed
    assert service.store.get(person_grant.grant_id).uses_remaining == 0

    restarted = AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx_id)
    second = requests.submit(
        requester=restarted,
        person=member,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Post once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-worker",
    )
    assert second.waiting and second.request is not None and second.request.person_lacks_access and not second.reused
    assert service.store.get_request(first.request.request_id).status is AccessRequestStatus.WITHDRAWN

    linked = workflows.repository.get(wf_id)
    assert linked.step("research").request_ids == (second.request.request_id,)

    requests.decide(second.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    ev = next(s for s in workflows.evidence(linked) if s["step_id"] == "research")
    assert ev["unsuccessful_request_ids"] == []
    done = workflows.progress(linked, WorkflowProgressV2(step_id="research", state="complete", summary="Done"))
    assert done.step("research").state.value == "complete"


def test_linked_workflow_supersede_true_to_false_lead_hand_down_and_person_card_complete(tmp_path: Path) -> None:
    """A1 & A2: True->False supersedes admin card on step via lead hand-down or person card and step completes."""

    from access_control.entities import AgentPrincipal
    from custom_messages.contracts.access_v2 import DelegationMode, GrantV1, SubjectKind, SubjectRefV1

    x_target = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")

    # Case 1: True -> False with automatic lead hand-down.
    wf_hd, wf_hd_id, svc_hd, req_hd, member_hd, ctx_hd = _setup_linked_workflow_env(tmp_path / "handdown")
    worker_hd = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx_hd)
    first_hd = req_hd.submit(
        requester=worker_hd, person=member_hd, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-hd"
    )
    assert first_hd.waiting and first_hd.request is not None and first_hd.request.person_lacks_access is True
    assert wf_hd.repository.get(wf_hd_id).step("research").request_ids == (first_hd.request.request_id,)

    # Member gains access and gives TeamArchitect automatic delegable access for them.
    svc_hd.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member_hd.person_id),
            target=x_target,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=svc_hd.clock(),
        ),
    )
    svc_hd.grant_by_person(
        member_hd,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=x_target,
            level=AccessLevel.WRITE,
            for_person_id=member_hd.person_id,
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=member_hd.person_id),
            created_at_utc=svc_hd.clock(),
        ),
    )
    retried_hd = req_hd.submit(
        requester=AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx_hd),
        person=member_hd,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Need X",
        task_id="t-hd",
    )
    assert not retried_hd.waiting and retried_hd.request is not None
    assert retried_hd.request.status is AccessRequestStatus.GRANTED
    assert svc_hd.store.get_request(first_hd.request.request_id).status is AccessRequestStatus.WITHDRAWN
    linked_hd = wf_hd.repository.get(wf_hd_id)
    assert linked_hd.step("research").request_ids == (retried_hd.request.request_id,)
    done_hd = wf_hd.progress(linked_hd, WorkflowProgressV2(step_id="research", state="complete", summary="Handed down"))
    assert done_hd.step("research").state.value == "complete"

    # Case 2: True -> False with person's own card (member approves).
    wf_p, wf_p_id, svc_p, req_p, member_p, ctx_p = _setup_linked_workflow_env(tmp_path / "person")
    worker_p = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx_p)
    first_p = req_p.submit(
        requester=worker_p, person=member_p, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-p"
    )
    assert first_p.waiting and first_p.request is not None and first_p.request.person_lacks_access is True
    svc_p.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member_p.person_id),
            target=x_target,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=svc_p.clock(),
        ),
    )
    retried_p = req_p.submit(
        requester=AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx_p),
        person=member_p,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Need X",
        task_id="t-p",
    )
    assert retried_p.waiting and retried_p.request is not None and retried_p.request.person_lacks_access is False
    assert svc_p.store.get_request(first_p.request.request_id).status is AccessRequestStatus.WITHDRAWN
    linked_p = wf_p.repository.get(wf_p_id)
    assert linked_p.step("research").request_ids == (retried_p.request.request_id,)
    req_p.decide(retried_p.request.request_id, member_p, AccessReviewChoice.APPROVE)
    done_p = wf_p.progress(linked_p, WorkflowProgressV2(step_id="research", state="complete", summary="Member approved"))
    assert done_p.step("research").state.value == "complete"


def test_linked_workflow_already_held_retry_withdraws_unlinks_and_self_heals_after_skipped_clear(
    tmp_path: Path,
) -> None:
    """C02 & C08(a): already-held retry withdraws stale WAITING card, clears step, and self-heals skipped clear."""

    from access_control.entities import AgentPrincipal
    from access_control.requests import SUPERSEDED_ALREADY_HELD_REASON
    from custom_messages.contracts.access_v2 import GrantV1, SubjectKind, SubjectRefV1

    x_target = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")

    # (1) Stale WAITING admin card while both person and agent gain access -> retry withdraws, clears, completes.
    wf, wf_id, svc, reqs, member, ctx = _setup_linked_workflow_env(tmp_path / "held")
    worker = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx)
    first = reqs.submit(
        requester=worker, person=member, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-held"
    )
    assert first.waiting and first.request is not None
    assert wf.repository.get(wf_id).step("research").request_ids == (first.request.request_id,)

    for subject in (
        SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
        worker.type_subject(),
    ):
        svc.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=subject,
                target=x_target,
                level=AccessLevel.WRITE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=svc.clock(),
            ),
        )
    retried = reqs.submit(
        requester=AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx),
        person=member,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Need X",
        task_id="t-held",
    )
    assert retried.already_held is True and retried.request is None
    withdrawn = svc.store.get_request(first.request.request_id)
    assert withdrawn is not None and withdrawn.status is AccessRequestStatus.WITHDRAWN
    assert withdrawn.decision_note == SUPERSEDED_ALREADY_HELD_REASON
    linked = wf.repository.get(wf_id)
    assert linked.step("research").request_ids == ()
    done = wf.progress(linked, WorkflowProgressV2(step_id="research", state="complete", summary="Already held"))
    assert done.step("research").state.value == "complete"

    # (2) C08(a): withdraw with SUPERSEDED_ALREADY_HELD_REASON, skip clear (simulating crash), then retry submit.
    wf2, wf2_id, svc2, reqs2, member2, ctx2 = _setup_linked_workflow_env(tmp_path / "heal")
    worker2 = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx2)
    r1 = reqs2.submit(
        requester=worker2, person=member2, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-heal"
    )
    assert r1.waiting and r1.request is not None
    assert wf2.repository.get(wf2_id).step("research").request_ids == (r1.request.request_id,)
    reqs2.withdraw(r1.request.request_id, why=SUPERSEDED_ALREADY_HELD_REASON)
    # R1 is still on the step because clear_superseded was skipped.
    assert wf2.repository.get(wf2_id).step("research").request_ids == (r1.request.request_id,)
    for subject in (
        SubjectRefV1(kind=SubjectKind.USER, id=member2.person_id),
        worker2.type_subject(),
    ):
        svc2.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=subject,
                target=x_target,
                level=AccessLevel.WRITE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=svc2.clock(),
            ),
        )
    healed = reqs2.submit(
        requester=AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx2),
        person=member2,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Need X",
        task_id="t-heal",
    )
    assert healed.already_held is True
    linked2 = wf2.repository.get(wf2_id)
    assert linked2.step("research").request_ids == ()
    done2 = wf2.progress(linked2, WorkflowProgressV2(step_id="research", state="complete", summary="Healed"))
    assert done2.step("research").state.value == "complete"


def test_linked_workflow_create_request_failure_after_withdraw_self_heals_on_next_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: failure in create_request after withdrawal leaves R1 linked until the next retry swaps R2 in."""

    from access_control.entities import AgentPrincipal
    from custom_messages.contracts.access_v2 import GrantV1, SubjectKind, SubjectRefV1

    wf, wf_id, svc, reqs, member, ctx = _setup_linked_workflow_env(tmp_path)
    x_target = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")
    worker = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx)
    first = reqs.submit(
        requester=worker, person=member, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-fail"
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access is True
    svc.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=x_target,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=svc.clock(),
        ),
    )

    failed_once = {"done": False}
    orig_create = svc.store.create_request

    def _fail_first_create(req):
        if not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("transient store error")
        return orig_create(req)

    monkeypatch.setattr(svc.store, "create_request", _fail_first_create)
    with pytest.raises(RuntimeError, match="transient store error"):
        reqs.submit(
            requester=AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx),
            person=member,
            target=x_target,
            level=AccessLevel.WRITE,
            reason="Need X",
            task_id="t-fail",
        )
    # R1 was withdrawn, create_request failed, and R1 stays on the step (never emptied prematurely).
    assert svc.store.get_request(first.request.request_id).status is AccessRequestStatus.WITHDRAWN
    assert wf.repository.get(wf_id).step("research").request_ids == (first.request.request_id,)

    # Next retry creates R2, swaps R1 out for R2, and approval lets the step complete.
    retried = reqs.submit(
        requester=AgentPrincipal("agent-w3", WORKER_TYPE, "worker", TEAM, work_id=ctx),
        person=member,
        target=x_target,
        level=AccessLevel.WRITE,
        reason="Need X",
        task_id="t-fail",
    )
    assert retried.waiting and retried.request is not None and retried.request.person_lacks_access is False
    linked = wf.repository.get(wf_id)
    assert linked.step("research").request_ids == (retried.request.request_id,)
    reqs.decide(retried.request.request_id, member, AccessReviewChoice.APPROVE)
    done = wf.progress(linked, WorkflowProgressV2(step_id="research", state="complete", summary="Recovered"))
    assert done.step("research").state.value == "complete"


def test_custody_move_replaces_access_request_completes_on_approve_closes_on_deny_and_handles_hand_down_and_denied_r1(
    tmp_path: Path,
) -> None:
    """A1 & C05: custody-move swaps R1->R2 on step (approve completes, deny closes, hand-down swaps, denied R1 stays blocked)."""

    from access_control.decisions import HandDownRefused
    from access_control.entities import AgentPrincipal
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_messages.contracts.access_v2 import DelegationMode, GrantV1, SubjectKind, SubjectRefV1
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    x_target = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")

    # Case 1: custody move -> R2 approved -> step lists only R2 and completes.
    wf1, wf1_id, svc1, reqs1, member1, ctx1 = _setup_linked_workflow_env(tmp_path / "approve")
    w1_old = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx1)
    r1 = reqs1.submit(
        requester=w1_old, person=member1, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-1"
    )
    assert r1.waiting and r1.request is not None
    assert wf1.repository.get(wf1_id).step("research").request_ids == (r1.request.request_id,)

    reqs1.withdraw(
        r1.request.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON, expected_requester_agent_id=w1_old.agent_id
    )
    w1_new = AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx1)
    r2 = reqs1.submit(
        requester=w1_new, person=member1, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-1"
    )
    assert r2.waiting and r2.request is not None and r2.request.request_id != r1.request.request_id
    linked1 = wf1.repository.get(wf1_id)
    assert linked1.step("research").request_ids == (r2.request.request_id,)
    assert [req.request_id for req in svc1.store.list_requests(TEAM, status=AccessRequestStatus.WAITING)] == [
        r2.request.request_id
    ]
    diag1 = wf1.diagnostics(linked1)
    sup_ev = next(ev for ev in diag1["events"] if ev["code"] == "request_superseded")
    assert "custody move" in sup_ev["explanation"]

    reqs1.decide(r2.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    done1 = wf1.progress(linked1, WorkflowProgressV2(step_id="research", state="complete", summary="Approved R2"))
    assert done1.step("research").state is WorkflowStepState.COMPLETE

    # Case 2: custody move -> R2 denied -> step closes and refuses new requests.
    wf2, wf2_id, svc2, reqs2, member2, ctx2 = _setup_linked_workflow_env(tmp_path / "deny")
    w2_old = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx2)
    r1_d = reqs2.submit(
        requester=w2_old, person=member2, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-2"
    )
    assert r1_d.waiting and r1_d.request is not None
    reqs2.withdraw(
        r1_d.request.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON, expected_requester_agent_id=w2_old.agent_id
    )
    w2_new = AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx2)
    r2_d = reqs2.submit(
        requester=w2_new, person=member2, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-2"
    )
    assert r2_d.waiting and r2_d.request is not None
    assert wf2.repository.get(wf2_id).step("research").request_ids == (r2_d.request.request_id,)
    reqs2.decide(r2_d.request.request_id, OWNER, AccessReviewChoice.DENY)
    wf2.record_denial(wf2_id, r2_d.request.request_id)
    closed2 = wf2.repository.get(wf2_id)
    assert closed2.step("research").blocked_by_person is True
    assert closed2.step("research").state is WorkflowStepState.FAILED
    with pytest.raises(HandDownRefused, match="denied a request"):
        reqs2.submit(
            requester=w2_new,
            person=member2,
            target=x_target,
            level=AccessLevel.READ,
            reason="Retry after deny",
            task_id="t-move-2",
        )

    # Case 3 (C05): worker hand-down replacement grants R2 at once; step shows only R2 as approved and completes.
    wf3, wf3_id, svc3, reqs3, member3, ctx3 = _setup_linked_workflow_env(tmp_path / "handdown")
    w3_old = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx3)
    r1_hd = reqs3.submit(
        requester=w3_old, person=member3, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-3"
    )
    assert r1_hd.waiting and r1_hd.request is not None
    reqs3.withdraw(
        r1_hd.request.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON, expected_requester_agent_id=w3_old.agent_id
    )
    svc3.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member3.person_id),
            target=x_target,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=svc3.clock(),
        ),
    )
    svc3.grant_by_person(
        member3,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=x_target,
            level=AccessLevel.WRITE,
            for_person_id=member3.person_id,
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=member3.person_id),
            created_at_utc=svc3.clock(),
        ),
    )
    w3_new = AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx3)
    r2_hd = reqs3.submit(
        requester=w3_new, person=member3, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-3"
    )
    assert not r2_hd.waiting and r2_hd.request is not None and r2_hd.request.status is AccessRequestStatus.GRANTED
    linked3 = wf3.repository.get(wf3_id)
    assert linked3.step("research").request_ids == (r2_hd.request.request_id,)
    ev3 = next(s for s in wf3.evidence(linked3) if s["step_id"] == "research")
    assert [(r["request_id"], r["outcome"]) for r in ev3["requests"]] == [(r2_hd.request.request_id, "approved")]
    done3 = wf3.progress(linked3, WorkflowProgressV2(step_id="research", state="complete", summary="Handed down"))
    assert done3.step("research").state is WorkflowStepState.COMPLETE

    # Case 4 (C05): a DENIED R1 is never replaced by a matching R2 attempt and stays blocked_by_person.
    wf4, wf4_id, svc4, reqs4, member4, ctx4 = _setup_linked_workflow_env(tmp_path / "denied-r1")
    w4_old = AgentPrincipal("agent-w1", WORKER_TYPE, "worker", TEAM, work_id=ctx4)
    r1_den = reqs4.submit(
        requester=w4_old, person=member4, target=x_target, level=AccessLevel.WRITE, reason="Need X", task_id="t-move-4"
    )
    assert r1_den.waiting and r1_den.request is not None
    reqs4.decide(r1_den.request.request_id, OWNER, AccessReviewChoice.DENY)
    w4_new = AgentPrincipal("agent-w2", WORKER_TYPE, "worker", TEAM, work_id=ctx4)
    with pytest.raises(HandDownRefused, match="denied a request"):
        reqs4.submit(
            requester=w4_new,
            person=member4,
            target=x_target,
            level=AccessLevel.WRITE,
            reason="Ask after deny",
            task_id="t-move-4",
        )
    rec4 = wf4.repository.get(wf4_id)
    assert rec4.step("research").blocked_by_person is True
    assert rec4.step("research").request_ids == (r1_den.request.request_id,)


def test_custody_move_restaged_change_swaps_with_new_change_id_and_digest(tmp_path: Path) -> None:
    """C14 & A1: a new holder's real re-staged CHANGE (new change_id and plan_digest) replaces the withdrawn card."""

    from datetime import datetime, timezone

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.access_workflows import OUTCOME_PENDING

    def _move_to_new_holder(root: Path, old_agent, task_id: str, ctx):
        access_runtime.withdraw_waiting_requests(old_agent, task_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)
        old_agent.task_manager.runtime_state_store.clear_task_runtime(old_agent.id)
        return make_agent(root, agent_id=f"agent-{task_id}-new", task_id=task_id, signed=ctx)

    # Approve path: re-stage gets a new change_id and new plan_digest, swaps old card out, and completes on approve+apply.
    ctx_a = signed_context()
    root_a = tmp_path / "approve"
    lead_old = make_agent(root_a, agent_id="agent-task-lead-chg-approve-old", task_id="task-lead-chg-approve", signed=ctx_a)
    specialists = StagedChanges("agent_definition", "specialist_custody_")
    flow = publish(lead_old, key="custody-chg-approve")
    progress(lead_old, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead_old, flow["workflow_id"], "specialist", "running")
    r1 = ask_change(lead_old, specialists, "crawler-old")
    assert r1 is not None and r1.requester_agent_id == lead_old.id
    assert workflow(lead_old, flow["workflow_id"]).step("specialist").request_ids == (r1.request_id,)

    lead_new = _move_to_new_holder(root_a, lead_old, "task-lead-chg-approve", ctx_a)
    r2 = ask_change(lead_new, specialists, "crawler-restaged")
    assert r2 is not None and r2.requester_agent_id == lead_new.id
    assert r2.change is not None and r1.change is not None
    assert r2.change.change_id != r1.change.change_id
    assert r2.change.plan_digest != r1.change.plan_digest

    service = workflow_service_for(lead_new)
    rec = workflow(lead_new, flow["workflow_id"])
    assert rec.step("specialist").request_ids == (r2.request_id,)
    ev = next(item for item in service.evidence(rec) if item["step_id"] == "specialist")
    assert [(r["request_id"], r["outcome"]) for r in ev["requests"]] == [(r2.request_id, OUTCOME_PENDING)]
    waiting_inbox = service.access_store().list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert [r.request_id for r in waiting_inbox] == [r2.request_id]

    people_side(lead_new).decide(r2.request_id, OWNER, AccessReviewChoice.APPROVE)
    service.access_store().claim_change(r2.request_id, at=datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc))
    done = progress(lead_new, flow["workflow_id"], "specialist", "complete", "Specialist created")
    assert "workflow_id" in done, done
    assert workflow(lead_new, flow["workflow_id"]).step("specialist").request_ids == (r2.request_id,)

    # Deny path: denying the re-staged replacement closes the step.
    ctx_d = signed_context()
    root_d = tmp_path / "deny"
    lead_old_d = make_agent(root_d, agent_id="agent-task-lead-chg-deny-old", task_id="task-lead-chg-deny", signed=ctx_d)
    specialists_d = StagedChanges("agent_definition", "specialist_custody_deny_")
    flow_d = publish(lead_old_d, key="custody-chg-deny")
    progress(lead_old_d, flow_d["workflow_id"], "account", "complete", "Linked")
    progress(lead_old_d, flow_d["workflow_id"], "specialist", "running")
    r1_d = ask_change(lead_old_d, specialists_d, "crawler-old")
    assert r1_d is not None
    lead_new_d = _move_to_new_holder(root_d, lead_old_d, "task-lead-chg-deny", ctx_d)
    r2_d = ask_change(lead_new_d, specialists_d, "crawler-restaged")
    assert r2_d is not None and r2_d.change is not None and r1_d.change is not None
    assert r2_d.change.plan_digest != r1_d.change.plan_digest
    people_side(lead_new_d).decide(r2_d.request_id, OWNER, AccessReviewChoice.DENY)
    wf_d = workflow_service_for(lead_new_d)
    wf_d.record_denial(flow_d["workflow_id"], r2_d.request_id)
    rec_d = workflow(lead_new_d, flow_d["workflow_id"])
    assert rec_d.step("specialist").blocked_by_person is True
    assert rec_d.step("specialist").request_ids == (r2_d.request_id,)


def test_custody_move_replaces_change_requests_one_for_one_and_clears_one_when_already_held(tmp_path: Path) -> None:
    """C14 & F8: each re-staged CHANGE or already-held clear replaces only the oldest unreplaced withdrawn change."""

    from datetime import datetime, timezone

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON, SupersededAccessKey
    from custom_agents.access_workflows import OUTCOME_PENDING, OUTCOME_TASK_MOVED, review_label

    def _start_old_with_clock(root: Path, task_id: str):
        ctx = signed_context()
        old = make_agent(root, agent_id=f"agent-{task_id}-old", task_id=task_id, signed=ctx)
        ticks = iter(datetime(2026, 12, 4, 0, 0, sec, tzinfo=timezone.utc) for sec in range(1, 30))
        access_runtime.runtime_access(old).service.clock = lambda: next(ticks)
        return old, ctx

    def _move_to_new_holder(root: Path, old_agent, task_id: str, ctx):
        access_runtime.withdraw_waiting_requests(old_agent, task_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)
        old_agent.task_manager.runtime_state_store.clear_task_runtime(old_agent.id)
        return make_agent(root, agent_id=f"agent-{task_id}-new", task_id=task_id, signed=ctx)

    # Case 1: two withdrawn changes on one step; new holder re-stages ONE -> oldest replaced, second stays task_moved.
    root_1 = tmp_path / "one_of_two"
    lead_old, ctx_1 = _start_old_with_clock(root_1, "task-lead-chg-1of2")
    specialists = StagedChanges("agent_definition", "specialist_1of2_")
    flow = publish(lead_old, key="custody-chg-1of2")
    progress(lead_old, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead_old, flow["workflow_id"], "specialist", "running")
    old_a = ask_change(lead_old, specialists, "spec-a")
    old_b = ask_change(lead_old, specialists, "spec-b")
    assert old_a is not None and old_b is not None
    assert workflow(lead_old, flow["workflow_id"]).step("specialist").request_ids == (old_a.request_id, old_b.request_id)

    lead_new = _move_to_new_holder(root_1, lead_old, "task-lead-chg-1of2", ctx_1)
    new_a = ask_change(lead_new, specialists, "spec-a-restaged")
    assert new_a is not None and new_a.change is not None and old_a.change is not None
    assert new_a.change.change_id != old_a.change.change_id
    assert new_a.change.plan_digest != old_a.change.plan_digest

    service = workflow_service_for(lead_new)
    rec = workflow(lead_new, flow["workflow_id"])
    assert rec.step("specialist").request_ids == (old_b.request_id, new_a.request_id)
    ev = next(item for item in service.evidence(rec) if item["step_id"] == "specialist")
    assert [(r["request_id"], r["outcome"]) for r in ev["requests"]] == [
        (old_b.request_id, OUTCOME_TASK_MOVED),
        (new_a.request_id, OUTCOME_PENDING),
    ]
    assert review_label(ev) == "Waiting for 1 decision(s); 0 of 1 approved"

    # Approve and apply new_a -> step completes cleanly (stripping unreplaced task_moved old_b).
    people_side(lead_new).decide(new_a.request_id, OWNER, AccessReviewChoice.APPROVE)
    service.access_store().claim_change(new_a.request_id, at=datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc))
    done = progress(lead_new, flow["workflow_id"], "specialist", "complete", "Specialist created")
    assert "workflow_id" in done, done
    assert workflow(lead_new, flow["workflow_id"]).step("specialist").request_ids == (new_a.request_id,)

    # Case 2: re-staging a second change replaces the remaining withdrawn change (old_2) in order.
    root_2 = tmp_path / "two_of_two"
    lead_old2, ctx_2 = _start_old_with_clock(root_2, "task-lead-chg-2of2")
    specialists2 = StagedChanges("agent_definition", "specialist_2of2_")
    flow2 = publish(lead_old2, key="custody-chg-2of2")
    progress(lead_old2, flow2["workflow_id"], "account", "complete", "Linked")
    progress(lead_old2, flow2["workflow_id"], "specialist", "running")
    old_1 = ask_change(lead_old2, specialists2, "spec-1")
    old_2 = ask_change(lead_old2, specialists2, "spec-2")
    assert old_1 is not None and old_2 is not None
    lead_new2 = _move_to_new_holder(root_2, lead_old2, "task-lead-chg-2of2", ctx_2)
    new_1 = ask_change(lead_new2, specialists2, "spec-1-restaged")
    assert new_1 is not None
    assert workflow(lead_new2, flow2["workflow_id"]).step("specialist").request_ids == (old_2.request_id, new_1.request_id)
    new_2 = ask_change(lead_new2, specialists2, "spec-2-restaged")
    assert new_2 is not None
    assert workflow(lead_new2, flow2["workflow_id"]).step("specialist").request_ids == (new_1.request_id, new_2.request_id)

    # Case 3: already-held clear_superseded_access removes only ONE matching withdrawn change (oldest first).
    root_clr = tmp_path / "clr"
    lead_clr_old, ctx_clr_signed = _start_old_with_clock(root_clr, "task-lead-chg-clr")
    specialists_clr = StagedChanges("agent_definition", "specialist_clr_")
    flow_clr = publish(lead_clr_old, key="custody-chg-clr")
    progress(lead_clr_old, flow_clr["workflow_id"], "account", "complete", "Linked")
    progress(lead_clr_old, flow_clr["workflow_id"], "specialist", "running")
    stale_1 = ask_change(lead_clr_old, specialists_clr, "stale-1")
    stale_2 = ask_change(lead_clr_old, specialists_clr, "stale-2")
    assert stale_1 is not None and stale_2 is not None
    lead_clr_new = _move_to_new_holder(root_clr, lead_clr_old, "task-lead-chg-clr", ctx_clr_signed)

    ctx_clr = _ctx_id(lead_clr_new, "task-lead-chg-clr")
    svc_clr = workflow_service_for(lead_clr_new)
    key = SupersededAccessKey.from_request(stale_1)
    assert key is not None
    svc_clr.clear_superseded_access(key, context_id=ctx_clr)
    rec_after_first = workflow(lead_clr_new, flow_clr["workflow_id"])
    assert rec_after_first.step("specialist").request_ids == (stale_2.request_id,)
    ev_after_first = next(item for item in svc_clr.evidence(rec_after_first) if item["step_id"] == "specialist")
    assert [(r["request_id"], r["outcome"]) for r in ev_after_first["requests"]] == [
        (stale_2.request_id, OUTCOME_TASK_MOVED),
    ]
    events = svc_clr.repository.events(flow_clr["workflow_id"], newest_first=True)
    assert any(f"agent_definition change ({key.target.id})" in ev.message for ev in events)

    svc_clr.clear_superseded_access(key, context_id=ctx_clr)
    assert workflow(lead_clr_new, flow_clr["workflow_id"]).step("specialist").request_ids == ()


def test_unreplaced_custody_move_shows_task_moved_hides_beside_live_match_and_allows_completion(
    tmp_path: Path,
) -> None:
    """Feature 3 (LEAD option 1): unreplaced custody-move shows task_moved, never distorts live counts, and allows completion."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.access_workflows import OUTCOME_TASK_MOVED, review_label

    lead = make_agent(tmp_path, task_id="task-lead-unrep")
    flow = publish(lead, key="unreplaced")
    progress(lead, flow["workflow_id"], "account", "complete", "Linked")
    progress(lead, flow["workflow_id"], "research", "running")
    ctx_id = _ctx_id(lead, "task-lead-unrep")
    service = workflow_service_for(lead)
    store = service.access_store()

    r1 = _make_access_req(request_id="req-unrep-1", status=AccessRequestStatus.WAITING)
    store.create_request(r1)
    service.link_request(r1, context_id=ctx_id)
    store.finish_request(
        r1.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON}
        )
    )

    rec = workflow(lead, flow["workflow_id"])
    ev = next(s for s in service.evidence(rec) if s["step_id"] == "research")
    assert [(r["request_id"], r["outcome"]) for r in ev["requests"]] == [(r1.request_id, OUTCOME_TASK_MOVED)]
    assert ev["pending_request_ids"] == []
    assert ev["unsuccessful_request_ids"] == []
    assert ev["reason_code"] == "task_moved_to_another_agent"
    assert "moved to another agent" in ev["explanation"]
    assert review_label(ev) == "Task moved to another agent; the new agent will ask again if needed"

    # Companion pending request from another task sits beside R1 without distorting "0 of 1 approved".
    r_other = _make_access_req(
        request_id="req-other-live", task_id="task-worker-other", status=AccessRequestStatus.WAITING
    )
    store.create_request(r_other)
    service.link_request(r_other, context_id=ctx_id)
    rec_mixed = workflow(lead, flow["workflow_id"])
    ev_mixed = next(s for s in service.evidence(rec_mixed) if s["step_id"] == "research")
    assert len(ev_mixed["requests"]) == 2
    assert ev_mixed["reason_code"] == "waiting_for_person"
    assert review_label(ev_mixed) == "Waiting for 1 decision(s); 0 of 1 approved"

    # Reverse-order read: when a matching live R2 shares the same step alongside R1 (without link-time swap),
    # _active_request_views hides R1 on read so only live requests appear.
    r2_same = _make_access_req(request_id="req-unrep-2", status=AccessRequestStatus.WAITING)
    store.create_request(r2_same)
    step_with_both = rec.step("research").model_copy(update={"request_ids": (r1.request_id, r2_same.request_id)})
    rec_race = rec.model_copy(
        update={"steps": tuple(step_with_both if s.step_id == "research" else s for s in rec.steps)}
    )
    ev_race = next(s for s in service.evidence(rec_race) if s["step_id"] == "research")
    assert [(r["request_id"], r["outcome"]) for r in ev_race["requests"]] == [(r2_same.request_id, "pending")]

    # Mismatched hand_on custody-move is NOT swapped by link_request, stays task_moved, and does not block completion.
    lead_done = make_agent(tmp_path / "done", task_id="task-lead-unrep-done")
    flow_done = publish(lead_done, key="unrep-done")
    progress(lead_done, flow_done["workflow_id"], "account", "complete", "Linked")
    progress(lead_done, flow_done["workflow_id"], "research", "running")
    ctx_done = _ctx_id(lead_done, "task-lead-unrep-done")
    svc_done = workflow_service_for(lead_done)
    store_done = svc_done.access_store()
    r_ho = _make_access_req(request_id="req-ho-1", hand_on=True, status=AccessRequestStatus.WAITING)
    store_done.create_request(r_ho)
    svc_done.link_request(r_ho, context_id=ctx_done)
    store_done.finish_request(
        r_ho.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON}
        )
    )
    done = svc_done.progress(
        workflow(lead_done, flow_done["workflow_id"]),
        WorkflowProgressV2(step_id="research", state="complete", summary="Completed without needing access"),
    )
    assert done.step("research").state.value == "complete"
    assert done.step("research").request_ids == ()

    # Cross-owner custody-move withdrawal is NEVER skipped or stripped (stays unavailable and blocks completion).
    r_foreign = _make_access_req(
        request_id="req-foreign-custody", person_id="someone-else", status=AccessRequestStatus.WAITING
    )
    lead_for = make_agent(tmp_path / "foreign", task_id="task-lead-foreign")
    flow_for = publish(lead_for, key="foreign-custody")
    progress(lead_for, flow_for["workflow_id"], "account", "complete", "Linked")
    progress(lead_for, flow_for["workflow_id"], "research", "running")
    svc_for = workflow_service_for(lead_for)
    svc_for.access_store().create_request(r_foreign)
    svc_for.access_store().finish_request(
        r_foreign.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON}
        )
    )
    rec_for = workflow(lead_for, flow_for["workflow_id"])
    bad_step = rec_for.step("research").model_copy(update={"request_ids": (r_foreign.request_id,)})
    rec_for_linked = rec_for.model_copy(
        update={"steps": tuple(bad_step if s.step_id == "research" else s for s in rec_for.steps)}
    )
    with pytest.raises(WorkflowConflict):
        svc_for._require_requests_done(rec_for_linked, bad_step)


def test_c10_review_label_hides_task_moved_line_on_failed_unknown_and_omitted_steps() -> None:
    """C10: the 'new agent will ask again' review label appears only on open steps."""

    from custom_agents.access_workflows import OUTCOME_TASK_MOVED, review_label
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    task_moved_only = [{"request_id": "r1", "outcome": OUTCOME_TASK_MOVED}]
    task_moved_and_approved = [
        {"request_id": "r1", "outcome": OUTCOME_TASK_MOVED},
        {"request_id": "r2", "outcome": "approved"},
    ]

    for open_state in (WorkflowStepState.RUNNING.value, WorkflowStepState.WAITING.value):
        step = {
            "state": open_state,
            "blocked_by_person": False,
            "unsuccessful_request_ids": [],
            "pending_request_ids": [],
            "requests": task_moved_only,
        }
        assert review_label(step) == "Task moved to another agent; the new agent will ask again if needed"

    for closed_or_failed in (
        WorkflowStepState.FAILED.value,
        WorkflowStepState.OUTCOME_UNKNOWN.value,
        WorkflowStepState.OMITTED.value,
        WorkflowStepState.COMPLETE.value,
    ):
        only_moved = {
            "state": closed_or_failed,
            "blocked_by_person": False,
            "unsuccessful_request_ids": [],
            "pending_request_ids": [],
            "requests": task_moved_only,
        }
        assert review_label(only_moved) is None

        with_approved = {
            "state": closed_or_failed,
            "blocked_by_person": False,
            "unsuccessful_request_ids": [],
            "pending_request_ids": [],
            "requests": task_moved_and_approved,
        }
        assert review_label(with_approved) == "All requests approved; the agent still has to finish and check the work"


def test_f7_link_request_does_not_swap_withdrawn_card_for_different_tool_on_same_step(tmp_path: Path) -> None:
    """F7: on a step covering two tools, a new request for tool B never swaps out a custody-withdrawn card for tool A."""

    from datetime import datetime, timezone

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_messages.contracts.access_v2 import AccessRequestKind, AccessRequestV1, SubjectKind, SubjectRefV1

    lead = make_agent(tmp_path, task_id="task-lead-f7")
    two_tool_proposal = {
        "title": "Use GitHub and X",
        "goal": "Read from two tools in one step",
        "target_agent_type": "TeamArchitect",
        "steps": [
            {
                "step_id": "gather",
                "title": "Gather posts and issues",
                "reason": "Needs both tools",
                "kind": "work",
                "tool_access": [
                    {"tool_id": "cli:x", "level": "read"},
                    {"tool_id": "cli:github", "level": "read"},
                ],
                "success_criterion": "Both tools read.",
            },
            {
                "step_id": "report",
                "title": "Write the summary",
                "reason": "Deliver the findings",
                "kind": "work",
                "depends_on": ["gather"],
                "success_criterion": "Summary written.",
            },
        ],
    }
    flow = run_tool(lead, tools.submit_access_workflow, two_tool_proposal, "f7-two-tools")
    assert "workflow_id" in flow, flow
    progress(lead, flow["workflow_id"], "gather", "running")

    ctx_id = _ctx_id(lead, "task-lead-f7")
    service = workflow_service_for(lead)
    store = service.access_store()
    r1_x = AccessRequestV1(
        request_id="req-f7-x",
        team_id=TEAM,
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="lead-old",
        requester_agent_type="TeamArchitect",
        person_id=OWNER.person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:x"),
        level=AccessLevel.READ,
        reason="Read X",
        task_id="task-lead-f7",
        work_id="ctx-f7",
        status=AccessRequestStatus.WAITING,
        created_at_utc=datetime(2026, 12, 5, tzinfo=timezone.utc),
    )
    store.create_request(r1_x)
    service.link_request(r1_x, context_id=ctx_id)
    store.finish_request(
        r1_x.model_copy(
            update={"status": AccessRequestStatus.WITHDRAWN, "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON}
        )
    )

    r2_gh = r1_x.model_copy(
        update={
            "request_id": "req-f7-gh",
            "requester_agent_id": "lead-new",
            "target": TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
            "reason": "Read GitHub",
            "status": AccessRequestStatus.WAITING,
            "decision_note": "",
        }
    )
    store.create_request(r2_gh)
    service.link_request(r2_gh, context_id=ctx_id)

    rec = workflow(lead, flow["workflow_id"])
    assert rec.step("gather").request_ids == (r1_x.request_id, r2_gh.request_id)
