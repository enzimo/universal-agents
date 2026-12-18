"""``set_up_tools``: TeamLead sets up the tools a request needs in one call (owner's decision 2026-09-28).

Real Cedar, SQLite, TaskManager and access store; the broker's account check
and the gateway's pages are stood in for at their message boundaries
(``tests.tool_setup_run_support``). Covered:

- the GitHub example end to end with a scripted TeamLead model (a real
  Strands agent): one call, access asked for and the sign-in page opened at
  once, one workflow page, the pause, and the per-tool result after resume;
- one missing piece: no workflow, one page;
- an expired page is offered again automatically; the third expiry stops;
- a closed page stops the run and is not asked for again;
- an administrator's step for a member: explained, nothing asked or opened;
- a step done outside Universal Agents, marked done on the workflow page;
- prerequisite tools set up first, in order;
- a web API tool proposed with setup data works with no code change;
- an agent restart during the wait resumes the task from a directive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands.interrupt import InterruptException
from strands.models.model import Model as _StrandsModel

from access_catalog.catalog import CatalogSource
from access_catalog.instance_tools import write_instance_tool
from access_control.proposals import ProposalCompiler
from custom_agents import access_runtime, tool_setup_run_runtime
from custom_agents.access_workflows import workflow_service_for
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.runtime_recovery import recover_runtime_after_restart
from custom_agents.task_human_interaction_blockers import get_human_interaction_blocker
from runtime_settings.task_blocker_rules import answer_held
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import (
    AccessProposalV1,
    AccessRequestStatus,
    AccessReviewChoice,
    ProposedHttpToolV1,
)
from custom_messages.contracts.tool_setup_spec_v1 import (
    ExternalSetupStepV1,
    ToolSetupSpecV1,
)
from custom_messages.enums import ProgressState
from custom_messages.records.tool_setup_runs import (
    TOOL_SETUP_RUN_KIND,
    TOOL_SETUP_RUN_RESPONSE_KIND,
)
from custom_tools.providers import access_workflows as workflow_tools
from custom_tools.providers.tool_setup import set_up_tools
from tests.access_workflow_support import (
    TEAM,
    ToolCall,
    needs_cedar,
    run_tool,
    use_signed_contexts,
)
from tests.tool_setup_run_support import (
    MEMBER,
    broker_states,
    decide,
    gateway_result,
    lead_agent,
    pause_turn,
    sent_pages,
    the_run,
)

pytestmark = needs_cedar
GITHUB = "cli:github"
SIGNED_OUT = {"sign_in": {"state": "missing"}, "team_sign_in_app": "not_needed"}


@pytest.fixture(autouse=True)
def _signed(monkeypatch: pytest.MonkeyPatch):
    use_signed_contexts(monkeypatch)
    yield
    access_runtime._runtime_access.cache_clear()


def call(agent, tool_ids, tool_call: ToolCall, **kwargs) -> dict:
    return run_tool(agent, set_up_tools, tool_ids, tool_call, **kwargs)


def start(agent, tool_ids, **kwargs) -> tuple[ToolCall, InterruptException]:
    """The first call: it pauses the turn."""

    tool_call = ToolCall("tooluse-setup", "set_up_tools")
    with pytest.raises(InterruptException) as raised:
        call(agent, tool_ids, tool_call, **kwargs)
    return tool_call, raised.value


def store(agent):
    return access_runtime.runtime_access(agent).service.store


@pytest.mark.asyncio
async def test_repos_in_github_with_access_and_sign_in_missing(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    tool_call, raised = start(lead, [GITHUB], purpose="list the repos you can access in GitHub")

    [reason] = tool_call.reasons
    assert reason["kind"] == TOOL_SETUP_RUN_KIND
    [request] = store(lead).list_requests(TEAM)
    assert request.status is AccessRequestStatus.WAITING and request.target.id == GITHUB
    run = the_run(lead)
    assert run.workflow_id, "two pieces: one workflow page"
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert [step.step_id for step in record.steps] == ["access_github", "sign_in_github", "do_the_work"]
    assert record.step("access_github").request_ids == (request.request_id,)

    await pause_turn(lead, raised.interrupt)
    [page] = sent_pages(lead)
    assert (page.tool_id, page.kind) == (GITHUB, "sign_in")
    assert "list the repos you can access in GitHub" in page.reason
    assert get_human_interaction_blocker(lead.task_manager, "task-lead")["kind"] == TOOL_SETUP_RUN_KIND
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING

    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    assert not lead.turn_execution.pending_interrupt_responses, "the sign-in still waits"
    await gateway_result(lead, page, "completed", account_label="exampleuser")

    steering = lead.turn_execution.pending_interrupt_responses["task-lead"]
    [answer] = steering.interrupt_responses
    assert answer["response"]["kind"] == TOOL_SETUP_RUN_RESPONSE_KIND
    # The record stays, marked, until the paused turn really resumes: the
    # answer waits for the task's lane (test_setup_run_resume_wait).
    blocker = get_human_interaction_blocker(lead.task_manager, "task-lead")
    assert blocker["run_id"] == run.run_id and answer_held(blocker, lead.id)
    tool_call.response = answer["response"]
    result = call(lead, [GITHUB], tool_call, purpose="list the repos you can access in GitHub")
    assert result["status"] == "ready"
    [github] = result["tools"]
    assert github["ready"] is True
    assert github["what_happened"] == ["TeamLead may use GitHub.", "Signed in to GitHub as exampleuser."]
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert record.step("access_github").state.value == "complete"
    assert record.step("sign_in_github").state.value == "complete"
    # Only the work step is TeamLead's; finishing it completes the workflow.
    assert result["workflow"]["work_step_id"] == "do_the_work"
    for state in ("running", "complete"):
        progress = {"step_id": "do_the_work", "state": state, "summary": "Listed the repositories."}
        assert "phase" in run_tool(lead, workflow_tools.update_access_workflow, run.workflow_id, progress)
    assert workflow_service_for(lead).repository.get(run.workflow_id).phase.value == "complete"


class _ScriptedTeamLead(_StrandsModel):
    """TeamLead's model, scripted: it calls set_up_tools at once, then answers from its result."""

    def __init__(self) -> None:
        self.config: dict = {}
        self.tool_results: list[dict] = []

    def update_config(self, **model_config) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict:
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        results = [block["toolResult"] for message in messages for block in message.get("content", []) if "toolResult" in block]
        yield {"messageStart": {"role": "assistant"}}
        if not results:
            call = {"tool_ids": [GITHUB], "purpose": "see which repositories you can access in GitHub"}
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "set_up_tools", "toolUseId": "call-setup"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(call)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        outcome = json.loads(results[-1]["content"][0]["text"])
        self.tool_results.append(outcome)
        github = outcome["tools"][0]
        answer = f"{' '.join(github['what_happened'])} Checking your repositories now."
        yield {"contentBlockDelta": {"delta": {"text": answer}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.asyncio
async def test_work_a_worker_does_asks_once_for_access_the_team_lead_may_hand_on(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: {"sign_in": {"state": "signed_in", "account": "exampleuser"}}})

    tool_call, raised = start(lead, [GITHUB], agent_type="WebResearchAgent", purpose="triage the GitHub issues")

    # Workers keep no access: one request, for TeamLead, which it may hand on to the worker's tasks.
    run = the_run(lead)
    assert [piece.kind for piece in run.pieces] == ["access"] and run.workflow_id is None
    [request] = store(lead).list_requests(TEAM)
    assert request.subject.id == f"{TEAM}/TeamArchitect" and request.hand_on is True
    await pause_turn(lead, raised.interrupt)
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)

    [grant] = [store(lead).get(grant_id) for grant_id in store(lead).get_request(request.request_id).grant_ids]
    assert grant.delegation_depth == 1, "the card's hand-on box starts ticked"
    tool_call.response = lead.turn_execution.pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
    result = call(lead, [GITHUB], tool_call, agent_type="WebResearchAgent", purpose="triage the GitHub issues")
    [github] = result["tools"]
    assert github["what_happened"][0] == "TeamLead may use GitHub and hand it on to WebResearchAgent's tasks."


def test_one_missing_sign_in_needs_no_workflow(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    start(lead, [GITHUB], purpose="check your GitHub")

    run = the_run(lead)
    assert run.workflow_id is None
    assert [(piece.kind, piece.status) for piece in run.pieces] == [("sign_in", "pending")]
    assert all(piece.kind != "access" for piece in run.pieces), "authorization is off: nothing to ask for"


def test_a_ready_tool_is_used_at_once(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: {"sign_in": {"state": "signed_in", "account": "exampleuser"}}})

    result = call(lead, [GITHUB], ToolCall("tooluse-ready", "set_up_tools"))

    assert result["status"] == "ready" and result["tools"][0]["account"] == "exampleuser"
    assert "do the work now" in result["next_step"]


@pytest.mark.asyncio
async def test_expired_pages_are_offered_again_and_the_third_expiry_stops(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    tool_call, raised = start(lead, [GITHUB])
    await pause_turn(lead, raised.interrupt)

    for attempt in (1, 2, 3):
        pages = sent_pages(lead)
        assert len(pages) == attempt, "trusted code offers a fresh page by itself"
        await gateway_result(lead, pages[-1], "expired", attempt=attempt)

    assert len(sent_pages(lead)) == 3, "no fourth page"
    tool_call.response = lead.turn_execution.pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
    result = call(lead, [GITHUB], tool_call)
    assert result["status"] == "not_ready"
    [line] = result["tools"][0]["what_happened"]
    assert "/link cli:github" in line and "Tell the person plainly" in result["next_step"]


@pytest.mark.asyncio
async def test_a_closed_page_stops_the_setup_and_is_not_asked_again(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})
    tool_call, raised = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, raised.interrupt)
    github, google = sent_pages(lead)

    await gateway_result(lead, github, "declined")

    assert "task-lead" in lead.turn_execution.pending_interrupt_responses, "a closed page ends the wait at once"
    tool_call.response = {"kind": TOOL_SETUP_RUN_RESPONSE_KIND}
    result = call(lead, [GITHUB, "cli:google"], tool_call)
    lines = {tool["tool_id"]: tool["what_happened"] for tool in result["tools"]}
    assert "closed it without finishing; do not ask again" in lines[GITHUB][0]
    await gateway_result(lead, google, "completed", account_label="me@acme.example")
    assert len(sent_pages(lead)) == 2, "the stopped run opens nothing more"
    record = workflow_service_for(lead).repository.get(the_run(lead).workflow_id)
    assert record.step("sign_in_github").blocked_by_person


def test_an_administrators_step_is_explained_to_a_member_and_nothing_is_opened(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, person=MEMBER, enabled=False)
    broker_states(monkeypatch, {"cli:google": SIGNED_OUT | {"team_sign_in_app": "missing"}})

    result = call(lead, ["cli:google"], ToolCall("tooluse-member", "set_up_tools"))

    assert result["status"] == "needs_administrator"
    assert any("/auth google team_client" in line for line in result["say"])
    assert "end the task" in result["next_step"]
    assert lead.team_comms.send_message.await_count == 0


def _gitea(tool_id: str = "http:gitea", *, prerequisites: tuple[str, ...] = (), steps: bool = True) -> ProposedHttpToolV1:
    step = ExternalSetupStepV1(
        step_id="create_token",
        title="Create a Gitea token",
        instructions="In Gitea, open Settings, then Applications, and generate a token that can read repositories.",
        url="https://gitea.example.com/user/settings/applications",
        verify="Gitea shows the new token once; keep it for the next step.",
    )
    return ProposedHttpToolV1(
        tool_id=tool_id,
        display_name="Gitea" if tool_id == "http:gitea" else "Gitea CI",
        hosts=("gitea.example.com",) if tool_id == "http:gitea" else ("ci.example.com",),
        setup=ToolSetupSpecV1(external_steps=(step,) if steps else (), prerequisites=prerequisites),
    )


UNLINKED = {"link": {"own": False, "team": False}}


@pytest.mark.asyncio
async def test_a_proposed_web_tool_with_setup_data_works_with_no_code_change(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "instance"
    tool = _gitea()
    compiled = ProposalCompiler(catalog=CatalogSource(root).current(), team_id=TEAM, holds=lambda *_: True, account_sharing=_no_sharing_choices()).compile(
        AccessProposalV1(title="Add Gitea", reason="Read the team's Gitea repositories", tools=(tool,)),
        person=None,
        task_id=None,
    )
    step_row = next(row for row in compiled.rows if row.item_id == "tool-0-step-1")
    assert "setup_steps" in step_row.flags and "Create a Gitea token" in step_row.text
    assert "https://gitea.example.com/user/settings/applications" in step_row.text
    write_instance_tool(root, tool)  # what approving the proposal writes
    lead = lead_agent(tmp_path, enabled=False, instance_root=root)
    broker_states(monkeypatch, {"http:gitea": UNLINKED})
    tool_call, raised = start(lead, ["http:gitea"], purpose="list the Gitea repos")

    run = the_run(lead)
    assert [(piece.kind, piece.step_id) for piece in run.pieces] == [("external_step", "create_token"), ("account_link", None)]
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert [step.step_id for step in record.steps] == ["gitea_create_token", "account_link_gitea", "do_the_work"]
    assert record.step("account_link_gitea").depends_on == ("gitea_create_token",)
    await pause_turn(lead, raised.interrupt)
    [token_step] = sent_pages(lead)
    assert (token_step.kind, token_step.step_id) == ("external_step", "create_token"), "the link waits for the token"

    await gateway_result(lead, token_step, "completed", source="person_action")  # marked done on the workflow page
    events = workflow_service_for(lead).repository.events(run.workflow_id)
    [marked] = [event for event in events if event.code == "setup_completed" and event.step_id == "gitea_create_token"]
    assert marked.message == "A setup page ended: completed (the person marked it done)."
    token, link = sent_pages(lead)
    assert link.kind == "account_link"
    await gateway_result(lead, link, "completed")
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert record.step("gitea_create_token").setups[0].step_title == "Create a Gitea token"
    assert record.step("gitea_create_token").state.value == "complete"
    tool_call.response = {"kind": TOOL_SETUP_RUN_RESPONSE_KIND}
    result = call(lead, ["http:gitea"], tool_call)
    assert result["status"] == "ready"
    assert result["tools"][0]["what_happened"] == ["Gitea: Create a Gitea token: done.", "Link your account to Gitea: done."]


def _restarted(lead, tmp_path: Path) -> SimpleNamespace:
    """The same agent after a restart: its saved work in a new TaskManager, no paused turn or held answer."""

    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(lead.id, lead.name, TEAM, lead.named_agent_type)
    state = {key: value for key, value in vars(lead).items() if not key.startswith("_tool_setup_run")}
    return SimpleNamespace(
        **{
            **state,
            "task_manager": manager,
            "pending_work": AgentPendingWorkState(),
            "turn_execution": AgentTurnExecutionState(),
            "logger": logging.getLogger("test.set_up_tools.restart"),
            # What restart recovery reads (runtime_recovery.recover_runtime_after_restart).
            "deferred_inbox": SimpleNamespace(
                stored_team_id=AsyncMock(return_value=None),
                restore_role=AsyncMock(return_value=False),
                restore=AsyncMock(return_value=False),
            ),
            "same_role_runtime_takeover_enabled": False,
            "stores": AgentStoreRegistry(agent_state_store=None),
            "recovery_retry_deadline_seconds": lambda: 900.0,
        }
    )


@pytest.mark.asyncio
async def test_a_restart_while_the_answer_waits_for_its_lane_resumes_the_task_with_the_result(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The run ended with the paused turn live, the lane stayed busy, and the agent restarted.

    The answer lived only in memory. Restart recovery keeps the task waiting
    because of its record, then the setup-run recovery resumes it from a note
    with the run's result, once, without waking the drain before startup ends.
    """
    lead = lead_agent(tmp_path, enabled=False, instance_root=tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _call, raised = start(lead, [GITHUB])
    await pause_turn(lead, raised.interrupt)
    [page] = sent_pages(lead)
    await gateway_result(lead, page, "completed", account_label="exampleuser")
    assert answer_held(get_human_interaction_blocker(lead.task_manager, "task-lead"), lead.id)
    await asyncio.wait_for(lead.pending_work.task, 2)  # the busy lane never ran the answer

    agent = _restarted(lead, tmp_path)
    with caplog.at_level(logging.WARNING):
        await recover_runtime_after_restart(agent)
    # Review F7 (EVD-02): restart recovery itself ran without an error of its own.
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]

    manager = agent.task_manager
    assert get_human_interaction_blocker(manager, "task-lead") is None
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert list(manager.task_state.task_queue) == ["task-lead"]
    note = manager.read_runtime_resume_directive("task-lead")
    assert "Signed in to GitHub as exampleuser" in note and '"status": "ready"' in note
    assert agent.pending_work.task is None, "startup wakes the drain itself once it is ready"

    # Review C03: a second pass past the pacing window looks again and resumes nothing more.
    reads = []
    original = tool_setup_run_runtime._setup_run_waits
    monkeypatch.setattr(tool_setup_run_runtime, "_setup_run_waits", lambda item: reads.append(1) or original(item))
    assert await tool_setup_run_runtime.resume_ended_setup_runs(agent, now=time.monotonic() + 3600) == 0
    assert reads == [1]
    assert manager.read_runtime_resume_directive("task-lead").count(tool_setup_run_runtime.RUN_ENDED_NOTE) == 1
    resumes = [entry for entry in manager.get_task_history_entries("task-lead", limit=None)
               if entry.summary == "Tool setup ended; the task resumes."]
    assert len(resumes) == 1 and list(manager.task_state.task_queue) == ["task-lead"]


@pytest.mark.asyncio
async def test_a_denied_access_request_stops_the_setup(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    tool_call, raised = start(lead, [GITHUB])
    await pause_turn(lead, raised.interrupt)
    [request] = store(lead).list_requests(TEAM)

    await decide(lead, request.request_id, AccessReviewChoice.DENY)

    tool_call.response = lead.turn_execution.pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
    result = call(lead, [GITHUB], tool_call)
    assert result["status"] == "not_ready"
    assert "The person denied access to GitHub; do not ask again." in result["tools"][0]["what_happened"]
    record = workflow_service_for(lead).repository.get(the_run(lead).workflow_id)
    assert record.step("access_github").blocked_by_person


def _no_sharing_choices():
    """A team that has made no sharing choices: every service has its starting sharing."""

    from access_control.account_sharing import TeamAccountSharing

    class _NoChoices:
        def account_sharing(self, team_id, subject):
            return None

        def team_account_sharing(self, team_id):
            return []

        def set_account_sharing(self, record):
            raise AssertionError("compiling a proposal records no choice")

    return TeamAccountSharing(_NoChoices(), TEAM)


# A result whose first handling failed partway (finding F1) --------------------------------


def _github_history(lead) -> list[str]:
    entries = lead.task_manager.get_task_history_entries("task-lead", limit=None)
    return [entry.summary for entry in entries if entry.summary.startswith("Setup page (sign_in) for cli:github")]


def _page_on_its_step(lead, setup_request_id: str) -> tuple[str, str] | None:
    """The page's workflow step state and the page's own status on it."""

    record = workflow_service_for(lead).repository.get(the_run(lead).workflow_id)
    for step in record.steps:
        for link in step.setups:
            if link.setup_request_id == setup_request_id:
                return str(getattr(step.state, "value", step.state)), str(link.status)
    return None


async def _github_page_after_google(tmp_path: Path, monkeypatch):
    """Two tools, so a workflow tracks the pages; the Google page finished first."""

    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})
    _tool_call, raised = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, raised.interrupt)
    github, google = sent_pages(lead)
    await gateway_result(lead, google, "completed", account_label="me@acme.example")
    return lead, github


def _failing_once(real, error: Exception):
    calls = 0

    def call(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return real(*args, **kwargs)

    return call


def _async_failing_once(real, error: Exception):
    calls = 0

    async def call(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return await real(*args, **kwargs)

    return call


# -- CP4b: crash-window reuse, superseding, conflict retries, and unreadable historical rows --


def _start_call(agent, tool_ids, call_id: str, **kwargs) -> tuple[ToolCall, InterruptException]:
    tool_call = ToolCall(call_id, "set_up_tools")
    with pytest.raises(InterruptException) as raised:
        call(agent, tool_ids, tool_call, **kwargs)
    return tool_call, raised.value


def _resume_live_setup(agent, tool_ids, tool_call: ToolCall, task_id: str = "task-lead", **kwargs) -> dict:
    tool_call.response = agent.turn_execution.pending_interrupt_responses[task_id].interrupt_responses[0]["response"]
    return call(agent, tool_ids, tool_call, **kwargs)


@pytest.mark.asyncio
async def test_a1_set_up_tools_crash_window_reuses_matching_run_and_access_request(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """A1: crash after set_up_tools submits access request and before blocker save reuses the run and card."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.records.tool_setup_runs import PIECE_ACCESS, RUN_WAITING

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    # First call: creates run, workflow, and WAITING access request; simulates crash before pause_turn saves blocker.
    _tc1, _exc1 = _start_call(lead, [GITHUB], "tu-a1-1", purpose="list your GitHub repositories")
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None
    run1 = the_run(lead)
    [req1] = store(lead).list_requests(TEAM)
    assert req1.status is AccessRequestStatus.WAITING
    assert run1.workflow_id is not None

    # Simulate restart on a new lead agent_id and retry with a new tool_use_id and reworded purpose.
    lead.id = "agent-TeamArchitect-restarted"
    with caplog.at_level(logging.INFO, logger="custom_tools.providers.tool_setup"):
        _tc2, exc2 = _start_call(lead, [GITHUB], "tu-a1-2", purpose="check your GitHub repos after restart")

    assert "event=tool_setup_run_reused" in caplog.text
    runs = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert [r.run_id for r in runs] == [run1.run_id]
    assert runs[0].agent_id == "agent-TeamArchitect-restarted"
    assert runs[0].workflow_id == run1.workflow_id
    assert exc2.interrupt.reason["run_id"] == run1.run_id

    all_reqs = store(lead).list_requests(TEAM)
    assert [r.request_id for r in all_reqs] == [req1.request_id]
    assert all_reqs[0].requester_agent_id == "agent-TeamArchitect-restarted"

    # Also cover crash after AccessRequests.submit before repository.save attached request_id to the piece.
    detached_pieces = tuple(
        p.model_copy(update={"request_id": None, "status": "pending"}) if p.kind == PIECE_ACCESS else p
        for p in runs[0].pieces
    )
    run_repository(lead).save(runs[0].model_copy(update={"pieces": detached_pieces, "status": RUN_WAITING}))
    tc3, exc3 = _start_call(lead, [GITHUB], "tu-a1-3", purpose="retry when piece request_id was not saved yet")
    assert exc3.interrupt.reason["run_id"] == run1.run_id
    assert [r.request_id for r in store(lead).list_requests(TEAM)] == [req1.request_id]

    # Pause on the reused wait, approve the single card, and complete sign-in: task resumes cleanly.
    await pause_turn(lead, exc3.interrupt)
    await decide(lead, req1.request_id, AccessReviewChoice.APPROVE)
    [sign_in_page] = sent_pages(lead)
    await gateway_result(lead, sign_in_page, "completed", account_label="octocat")
    outcome = _resume_live_setup(lead, [GITHUB], tc3)
    assert outcome["status"] == "ready"
    assert outcome["tools"][0]["tool_id"] == GITHUB


@pytest.mark.asyncio
async def test_a1_c04_set_up_tools_mismatched_retry_supersedes_run_and_closes_workflow_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """A1 + C04: a mismatched retry after crash reuses shared cards, supersedes run A, and leaves no open access steps."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.contracts.access_workflow_v2 import (
        CLOSED_STEP_STATES,
        WorkflowStepState,
    )
    from custom_messages.records.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {
                "sign_in": {"state": "signed_in", "account": "me@example.test"},
                "team_sign_in_app": "configured",
            },
        },
    )

    _tc1, _exc1 = _start_call(lead, [GITHUB, "cli:google"], "tu-a1c04-1", purpose="check GitHub and Gmail")
    run_a = the_run(lead)
    assert run_a.workflow_id is not None
    reqs_a = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    assert set(reqs_a) == {GITHUB, "cli:google"}
    gh_req_id = reqs_a[GITHUB].request_id
    google_req_id = reqs_a["cli:google"].request_id

    # Mismatched retry asks ONLY for GitHub on a restarted agent_id.
    lead.id = "agent-TeamArchitect-restarted"
    tc2, exc_b = _start_call(lead, [GITHUB], "tu-a1c04-2", purpose="check GitHub only")
    runs = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs) == 2
    refreshed_a = next(r for r in runs if r.run_id == run_a.run_id)
    run_b = next(r for r in runs if r.run_id != run_a.run_id)
    assert refreshed_a.status == RUN_STOPPED and refreshed_a.stop_reason == STOP_REASON_SUPERSEDED
    assert run_b.status == RUN_WAITING and exc_b.interrupt.reason["run_id"] == run_b.run_id
    assert run_b.workflow_id == run_a.workflow_id

    all_reqs = store(lead).list_requests(TEAM)
    assert [r.request_id for r in all_reqs if r.target.id == GITHUB] == [gh_req_id]
    assert store(lead).get_request(gh_req_id).status is AccessRequestStatus.WAITING
    assert store(lead).get_request(google_req_id).status is AccessRequestStatus.WITHDRAWN

    wf_service = workflow_service_for(lead)
    wf_before = wf_service.repository.get(run_a.workflow_id)
    assert wf_before is not None
    assert wf_before.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_before.step("access_google").superseded is True
    gh_piece_b = next(p for p in run_b.pieces if p.kind == PIECE_ACCESS and p.tool_id == GITHUB)
    assert gh_piece_b.workflow_step_id == "access_github"

    # Pause on run_b and approve the single GitHub card: on_access_decided routes to run_b (not superseded run_a).
    await pause_turn(lead, exc_b.interrupt)
    await decide(lead, gh_req_id, AccessReviewChoice.APPROVE)
    outcome = _resume_live_setup(lead, [GITHUB], tc2)
    assert outcome["status"] == "ready"
    assert [t["tool_id"] for t in outcome["tools"]] == [GITHUB]

    wf_after = wf_service.repository.get(run_a.workflow_id)
    assert wf_after is not None
    assert wf_after.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_after.step("access_google").state is WorkflowStepState.OMITTED
    assert all(
        step.state in CLOSED_STEP_STATES
        for step in wf_after.steps
        if step.step_id != WORK_STEP_ID
    )
    assert wf_after.incomplete_dependencies(wf_after.step(WORK_STEP_ID)) == []


@pytest.mark.asyncio
async def test_c06_reused_setup_request_resumes_immediately_after_crash_when_waiting_via_request_access(
    tmp_path: Path, monkeypatch
) -> None:
    """C06(a): request_access reusing a WAITING request from a crashed set_up_tools run resumes immediately on notice."""

    from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER
    from custom_tools.providers.access import request_access

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )

    _tc1, _exc1 = _start_call(lead, [GITHUB], "tu-c06a-setup", purpose="list your GitHub repositories")
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None
    [req1] = store(lead).list_requests(TEAM)
    assert req1.status is AccessRequestStatus.WAITING

    # Retried turn calls request_access instead of set_up_tools, reuses R1, and pauses on ACCESS_REQUEST_BLOCKER.
    lead.id = "agent-TeamArchitect-restarted"
    tc_req = ToolCall("tu-c06-a", "request_access")
    with pytest.raises(InterruptException) as req_exc:
        run_tool(lead, request_access, "read", "Need GitHub read access", tc_req, tool_id=GITHUB)
    assert req_exc.value.interrupt.reason["access_request_id"] == req1.request_id
    assert len(store(lead).list_requests(TEAM)) == 1
    await pause_turn(lead, req_exc.value.interrupt)
    blocker = get_human_interaction_blocker(lead.task_manager, "task-lead")
    assert blocker is not None and blocker["kind"] == ACCESS_REQUEST_BLOCKER
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING

    # Approving R1 must resume the task IMMEDIATELY inside handle_access_decision (no recovery pass).
    await decide(lead, req1.request_id, AccessReviewChoice.APPROVE)
    assert "task-lead" in lead.turn_execution.pending_interrupt_responses


@pytest.mark.asyncio
async def test_c06_reused_request_from_stopped_setup_run_resumes_immediately_via_request_access(
    tmp_path: Path, monkeypatch
) -> None:
    """C06(b): request_access reusing a still-WAITING request from a stopped setup run resumes immediately on notice."""

    from custom_agents.task_human_interaction_blockers import clear_human_interaction_blocker
    from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER
    from custom_messages.records.tool_setup_runs import RUN_STOPPED
    from custom_tools.providers.access import request_access

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {
                "sign_in": {"state": "signed_in", "account": "me@example.test"},
                "team_sign_in_app": "configured",
            },
        },
    )

    _tc1, exc1 = _start_call(lead, [GITHUB, "cli:google"], "tu-c06b-setup", purpose="check GitHub and Google")
    reqs = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    await pause_turn(lead, exc1.interrupt)
    await decide(lead, reqs[GITHUB].request_id, AccessReviewChoice.DENY)
    assert the_run(lead).status == RUN_STOPPED
    assert store(lead).get_request(reqs["cli:google"].request_id).status is AccessRequestStatus.WAITING
    assert "task-lead" in lead.turn_execution.pending_interrupt_responses

    # Resumed turn clears the old blocker and calls request_access for Google, reusing its WAITING request R2.
    lead.turn_execution.pending_interrupt_responses.clear()
    lead.turn_execution.interrupted_turn_sessions.clear()
    clear_human_interaction_blocker(lead.task_manager, "task-lead")
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    tc_req = ToolCall("tu-c06-b", "request_access")
    with pytest.raises(InterruptException) as req_exc:
        run_tool(lead, request_access, "read", "Need Google read", tc_req, tool_id="cli:google")
    assert req_exc.value.interrupt.reason["access_request_id"] == reqs["cli:google"].request_id
    assert len(store(lead).list_requests(TEAM)) == 2
    await pause_turn(lead, req_exc.value.interrupt)
    blocker = get_human_interaction_blocker(lead.task_manager, "task-lead")
    assert blocker is not None and blocker["kind"] == ACCESS_REQUEST_BLOCKER

    # Approving R2 must resume the task IMMEDIATELY inside handle_access_decision (no recovery pass).
    await decide(lead, reqs["cli:google"].request_id, AccessReviewChoice.APPROVE)
    assert "task-lead" in lead.turn_execution.pending_interrupt_responses


@pytest.mark.asyncio
async def test_c10_crash_mid_supersede_is_idempotent_and_preserves_active_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """C10: a crash during _supersede_orphaned_runs leaves the orphan WAITING and a retry finishes cleanly."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_messages.records.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )
    from custom_tools.providers import tool_setup as tool_setup_mod

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {
                "sign_in": {"state": "signed_in", "account": "me@example.test"},
                "team_sign_in_app": "configured",
            },
        },
    )

    _tc1, _exc1 = _start_call(lead, [GITHUB, "cli:google"], "tu-c10-1", purpose="check GitHub and Google")
    run_a = the_run(lead)
    reqs_a = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    gh_req_id = reqs_a[GITHUB].request_id
    google_req_id = reqs_a["cli:google"].request_id

    # Second call crashes AFTER saving run B with moved step links, right when omitting run A's leftover workflow step.
    original_omit = tool_setup_mod._Start._omit_superseded_steps
    crashed_once = False

    def _crash_once(self, workflow_id, step_ids, *, run_id):
        nonlocal crashed_once
        if not crashed_once:
            crashed_once = True
            raise RuntimeError("simulated second crash mid-supersede")
        return original_omit(self, workflow_id, step_ids, run_id=run_id)

    monkeypatch.setattr(tool_setup_mod._Start, "_omit_superseded_steps", _crash_once)
    res_crash = call(lead, [GITHUB], ToolCall("tu-c10-crash", "set_up_tools"), purpose="check GitHub only")
    assert res_crash["status"] == "refused" and crashed_once

    runs_mid = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs_mid) == 2
    mid_a = next(r for r in runs_mid if r.run_id == run_a.run_id)
    mid_b = next(r for r in runs_mid if r.run_id != run_a.run_id)
    assert mid_a.status == RUN_WAITING
    assert mid_b.status == RUN_WAITING
    assert next(p for p in mid_b.pieces if p.kind == PIECE_ACCESS).workflow_step_id == "access_github"

    # Third call reuses run B, preserves access_github, omits access_google, withdraws Google's request, stops run A.
    tc3, exc_b = _start_call(lead, [GITHUB], "tu-c10-3", purpose="check GitHub only after second crash")
    assert exc_b.interrupt.reason["run_id"] == mid_b.run_id

    runs_after = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs_after) == 2
    final_a = next(r for r in runs_after if r.run_id == run_a.run_id)
    final_b = next(r for r in runs_after if r.run_id == mid_b.run_id)
    assert final_a.status == RUN_STOPPED and final_a.stop_reason == STOP_REASON_SUPERSEDED
    assert final_b.status == RUN_WAITING
    assert next(p for p in final_b.pieces if p.kind == PIECE_ACCESS).workflow_step_id == "access_github"

    wf_service = workflow_service_for(lead)
    wf = wf_service.repository.get(run_a.workflow_id)
    assert wf is not None
    assert wf.step("access_github").state is WorkflowStepState.WAITING
    assert wf.step("access_google").state is WorkflowStepState.OMITTED and wf.step("access_google").superseded is True
    assert store(lead).get_request(google_req_id).status is AccessRequestStatus.WITHDRAWN
    assert store(lead).get_request(gh_req_id).status is AccessRequestStatus.WAITING

    await pause_turn(lead, exc_b.interrupt)
    await decide(lead, gh_req_id, AccessReviewChoice.APPROVE)
    assert _resume_live_setup(lead, [GITHUB], tc3)["status"] == "ready"
    wf_done = wf_service.repository.get(run_a.workflow_id)
    assert wf_done is not None and wf_done.incomplete_dependencies(wf_done.step(WORK_STEP_ID)) == []


@pytest.mark.asyncio
async def test_c12_superseded_step_close_retries_conflict_and_defers_orphan_stop_on_persistent_error(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """C12: transient WorkflowConflict retries and closes leftover steps; persistent error leaves orphan WAITING."""

    from custom_agents.access_workflows import AccessWorkflowService
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_messages.records.tool_setup_runs import (
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )
    from storage.access_workflow_repository import WorkflowConflict

    # Part 1: transient WorkflowConflict on the first supersede_step attempt is retried and succeeds.
    lead_retry = lead_agent(tmp_path / "retry")
    lead_retry.task_manager.get_next_task_to_process()
    lead_retry.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {
                "sign_in": {"state": "signed_in", "account": "me@example.test"},
                "team_sign_in_app": "configured",
            },
        },
    )
    _tc1, _exc1 = _start_call(lead_retry, [GITHUB, "cli:google"], "tu-c12-1", purpose="check GitHub and Google")
    run_a = the_run(lead_retry)
    reqs_a = {r.target.id: r for r in store(lead_retry).list_requests(TEAM)}
    gh_req_id = reqs_a[GITHUB].request_id
    google_req_id = reqs_a["cli:google"].request_id

    orig_supersede = AccessWorkflowService.supersede_step
    conflicts_raised = 0

    def _conflict_once(self, record, step_id, *, summary, code):
        nonlocal conflicts_raised
        if conflicts_raised == 0:
            conflicts_raised += 1
            raise WorkflowConflict("concurrent workflow write")
        return orig_supersede(self, record, step_id, summary=summary, code=code)

    monkeypatch.setattr(AccessWorkflowService, "supersede_step", _conflict_once)
    tc2, exc_b = _start_call(lead_retry, [GITHUB], "tu-c12-2", purpose="check GitHub only")
    assert conflicts_raised == 1

    wf_retry = workflow_service_for(lead_retry).repository.get(run_a.workflow_id)
    assert wf_retry is not None
    assert wf_retry.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_retry.step("access_google").superseded is True
    assert store(lead_retry).get_request(google_req_id).status is AccessRequestStatus.WITHDRAWN
    runs_retry = run_repository(lead_retry).for_task(team_id=TEAM, task_id="task-lead")
    assert next(r for r in runs_retry if r.run_id == run_a.run_id).status == RUN_STOPPED

    await pause_turn(lead_retry, exc_b.interrupt)
    await decide(lead_retry, gh_req_id, AccessReviewChoice.APPROVE)
    assert _resume_live_setup(lead_retry, [GITHUB], tc2)["status"] == "ready"
    wf_retry_done = workflow_service_for(lead_retry).repository.get(run_a.workflow_id)
    assert wf_retry_done is not None and wf_retry_done.incomplete_dependencies(wf_retry_done.step(WORK_STEP_ID)) == []

    # Part 2: persistent failure while closing a leftover step leaves the orphan WAITING and keeps its request
    # un-withdrawn so a subsequent retry finishes cleanup cleanly.
    lead_defer = lead_agent(tmp_path / "defer")
    lead_defer.task_manager.get_next_task_to_process()
    lead_defer.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    _tc3, _exc3 = _start_call(lead_defer, [GITHUB, "cli:google"], "tu-c12-3", purpose="check GitHub and Google")
    run_c = the_run(lead_defer)
    reqs_c = {r.target.id: r for r in store(lead_defer).list_requests(TEAM)}
    google_req_c = reqs_c["cli:google"].request_id

    def _always_fail(self, record, step_id, *, summary, code):
        raise RuntimeError("transient workflow store outage")

    monkeypatch.setattr(AccessWorkflowService, "supersede_step", _always_fail)
    with caplog.at_level(logging.WARNING):
        _tc4, exc_d = _start_call(lead_defer, [GITHUB], "tu-c12-4", purpose="check GitHub only while store fails")
    assert "event=tool_setup_run_supersede_deferred" in caplog.text

    runs_deferred = run_repository(lead_defer).for_task(team_id=TEAM, task_id="task-lead")
    orphan_mid = next(r for r in runs_deferred if r.run_id == run_c.run_id)
    assert orphan_mid.status == RUN_WAITING
    assert store(lead_defer).get_request(google_req_c).status is AccessRequestStatus.WAITING
    wf_mid = workflow_service_for(lead_defer).repository.get(run_c.workflow_id)
    assert wf_mid is not None and wf_mid.step("access_google").state is WorkflowStepState.WAITING

    monkeypatch.setattr(AccessWorkflowService, "supersede_step", orig_supersede)
    _tc5, exc_d2 = _start_call(lead_defer, [GITHUB], "tu-c12-5", purpose="check GitHub only after store recovers")
    assert exc_d2.interrupt.reason["run_id"] == exc_d.interrupt.reason["run_id"]
    runs_final = run_repository(lead_defer).for_task(team_id=TEAM, task_id="task-lead")
    orphan_final = next(r for r in runs_final if r.run_id == run_c.run_id)
    assert orphan_final.status == RUN_STOPPED and orphan_final.stop_reason == STOP_REASON_SUPERSEDED
    assert store(lead_defer).get_request(google_req_c).status is AccessRequestStatus.WITHDRAWN
    wf_final = workflow_service_for(lead_defer).repository.get(run_c.workflow_id)
    assert wf_final is not None
    assert wf_final.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_final.step("access_google").superseded is True


@pytest.mark.asyncio
async def test_f1_crash_after_workflow_submit_before_save_relinks_and_completes_or_supersedes(
    tmp_path: Path, monkeypatch
) -> None:
    """F1: reconcile_own_workflow restores own workflow links (base and :retryN keys) for reuse and superseding."""

    from custom_agents.tool_setup_run_runtime import (
        reconcile_own_workflow,
        run_repository,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_messages.records.tool_setup_runs import PIECE_ACCESS, WORK_STEP_ID

    # Case 1a: run saved with workflow_id=None and piece.workflow_step_id=None while its workflow exists in DB.
    lead_a = lead_agent(tmp_path / "case1a")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc_a1, _exc_a1 = _start_call(lead_a, [GITHUB], "tu-f1a-1", purpose="check github")
    run_a_orig = the_run(lead_a)
    assert run_a_orig.workflow_id is not None
    # Simulate a run row persisted before workflow_id / workflow_step_id were saved.
    unlinked_a = run_a_orig.model_copy(
        update={
            "workflow_id": None,
            "pieces": tuple(p.model_copy(update={"workflow_step_id": None}) for p in run_a_orig.pieces),
        }
    )
    run_repository(lead_a).save(unlinked_a)

    lead_a.id = "agent-TeamArchitect-restarted-1a"
    _tc_a2, exc_a2 = _start_call(lead_a, [GITHUB], "tu-f1a-2", purpose="check github")
    run_a = the_run(lead_a)
    assert run_a.run_id == run_a_orig.run_id
    assert run_a.workflow_id == run_a_orig.workflow_id
    assert all(p.workflow_step_id is not None for p in run_a.pieces)
    await pause_turn(lead_a, exc_a2.interrupt)
    req_a = next(p.request_id for p in run_a.pieces if p.kind == PIECE_ACCESS)
    await decide(lead_a, req_a, AccessReviewChoice.APPROVE)
    for page in sent_pages(lead_a):
        await gateway_result(lead_a, page, "completed", account_label="octocat")
    wf_a_after = workflow_service_for(lead_a).repository.get(run_a.workflow_id)
    assert wf_a_after is not None
    assert wf_a_after.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_a_after.step("sign_in_github").state is WorkflowStepState.COMPLETE
    assert wf_a_after.incomplete_dependencies(wf_a_after.step(WORK_STEP_ID)) == []

    # Case 1b: reconcile_own_workflow also matches release/0.10 :retryN idempotency keys.
    lead_b = lead_agent(tmp_path / "case1b")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc_b0, _exc_b0 = _start_call(lead_b, [GITHUB], "tu-f1b-1", purpose="check github")
    run_b0 = the_run(lead_b)
    wf_service_b = workflow_service_for(lead_b)
    wf_service_b.cancel_aborted(run_b0.workflow_id, summary="aborted attempt 0", code="tool_setup_aborted")
    # Remove run_b0 so a retry with the same tool_use_id naturally publishes a :retry1 workflow.
    with run_repository(lead_b)._connect() as conn:
        conn.begin_write()
        conn.execute("DELETE FROM tool_setup_runs WHERE run_id = ?", (run_b0.run_id,))
        conn.commit()
    _tc_b1, _exc_b1 = _start_call(lead_b, [GITHUB], "tu-f1b-1", purpose="check github")
    run_b_orig = the_run(lead_b)
    wf_b = wf_service_b.repository.get(run_b_orig.workflow_id)
    assert wf_b is not None and wf_b.idempotency_key.endswith(":retry1")
    unlinked_b = run_b_orig.model_copy(
        update={
            "workflow_id": None,
            "pieces": tuple(p.model_copy(update={"workflow_step_id": None}) for p in run_b_orig.pieces),
        }
    )
    reconciled_b = reconcile_own_workflow(lead_b, unlinked_b, start_pending_access_steps=True)
    assert reconciled_b.workflow_id == wf_b.workflow_id
    assert all(p.workflow_step_id is not None for p in reconciled_b.pieces)

    # Case 1c: unlinked run row whose workflow exists in DB, followed by a DIFFERENT tool retry -> supersedes steps!
    lead_c = lead_agent(tmp_path / "case1c")
    lead_c.task_manager.get_next_task_to_process()
    lead_c.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: SIGNED_OUT,
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "not_needed"},
        },
    )
    _tc_c1, _exc_c1 = _start_call(lead_c, [GITHUB], "tu-f1c-1", purpose="check github")
    run_c_orig = the_run(lead_c)
    run_repository(lead_c).save(
        run_c_orig.model_copy(
            update={
                "workflow_id": None,
                "pieces": tuple(p.model_copy(update={"workflow_step_id": None}) for p in run_c_orig.pieces),
            }
        )
    )
    _tc_c2, exc_c2 = _start_call(lead_c, ["cli:google"], "tu-f1c-2", purpose="check google instead")
    assert exc_c2.interrupt.reason["run_id"] != run_c_orig.run_id
    [wf_c] = workflow_service_for(lead_c).repository.for_task(task_id="task-lead", team_id=TEAM)
    assert wf_c.step("access_github").state is WorkflowStepState.OMITTED
    assert wf_c.step("access_github").superseded is True
    assert wf_c.step("sign_in_github").state is WorkflowStepState.OMITTED
    assert wf_c.step("sign_in_github").superseded is True
    assert wf_c.incomplete_dependencies(wf_c.step(WORK_STEP_ID)) == []


@pytest.mark.asyncio
async def test_f4_concurrent_decisions_during_setup_reuse_and_supersede_never_refuse_or_duplicate(
    tmp_path: Path, monkeypatch
) -> None:
    """F4: concurrent access decisions during set_up_tools reuse/supersede retry conflicts and never open duplicate cards."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_messages.records.tool_setup_runs import (
        DONE,
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        record_access_decision,
    )
    from tests.tool_setup_run_support import OWNER

    # Case 3a: concurrent decision bumps run version during _reuse_run -> save_setup_run_with_retry merges cleanly.
    lead_a = lead_agent(tmp_path / "case3a")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc_a1, _exc_a1 = _start_call(lead_a, [GITHUB], "tu-f4a-1", purpose="check github")
    run_a1 = the_run(lead_a)
    req_a1 = next(p.request_id for p in run_a1.pieces if p.kind == PIECE_ACCESS)

    repo_a = run_repository(lead_a)
    orig_save_a = repo_a.save
    triggered_a = {"done": False}

    def _race_reuse_save(run_obj):
        if not triggered_a["done"] and run_obj.run_id == run_a1.run_id:
            triggered_a["done"] = True
            latest = repo_a.get(run_a1.run_id)
            orig_save_a(record_access_decision(latest, req_a1, "granted"))
        return orig_save_a(run_obj)

    monkeypatch.setattr(repo_a, "save", _race_reuse_save)
    _tc_a2, exc_a2 = _start_call(lead_a, [GITHUB], "tu-f4a-2", purpose="check github")
    assert exc_a2.interrupt.reason["run_id"] == run_a1.run_id
    assert triggered_a["done"] is True
    reloaded_a = repo_a.get(run_a1.run_id)
    assert reloaded_a is not None
    assert next(p for p in reloaded_a.pieces if p.kind == PIECE_ACCESS).status == DONE
    assert len(store(lead_a).list_requests(TEAM)) == 1

    # Case 3b: person DENIES req right between _find_reusable_run and reconciliation -> maps to not_ready, no 2nd card.
    lead_b = lead_agent(tmp_path / "case3b")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}},
    )
    _tc_b1, _exc_b1 = _start_call(lead_b, [GITHUB], "tu-f4b-1", purpose="check github")
    run_b1 = the_run(lead_b)
    req_b1 = next(p.request_id for p in run_b1.pieces if p.kind == PIECE_ACCESS)
    assert run_b1.workflow_id is None

    store_b = access_runtime.runtime_access(lead_b).service.store
    orig_get_b = store_b.get_request
    get_calls = {"n": 0}

    def _deny_after_candidate_check(rid):
        get_calls["n"] += 1
        if rid == req_b1 and get_calls["n"] == 2:
            access_runtime.runtime_requests(lead_b).decide(
                req_b1, reviewer=OWNER, choice=AccessReviewChoice.DENY, note="no"
            )
        return orig_get_b(rid)

    monkeypatch.setattr(store_b, "get_request", _deny_after_candidate_check)
    res_b2 = call(lead_b, [GITHUB], ToolCall("tu-f4b-2", "set_up_tools"), purpose="check github")
    assert res_b2["status"] == "not_ready"
    all_reqs_b = store_b.list_requests(TEAM)
    assert [(r.request_id, r.status) for r in all_reqs_b] == [(req_b1, AccessRequestStatus.DENIED)]
    assert run_repository(lead_b).get(run_b1.run_id).status == RUN_STOPPED

    # Case 3c: concurrent decision on orphan during _supersede_orphaned_runs -> orphan stopped cleanly, replacement waits.
    lead_c = lead_agent(tmp_path / "case3c")
    lead_c.task_manager.get_next_task_to_process()
    lead_c.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "alice@test"}, "team_sign_in_app": "not_needed"},
        },
    )
    _tc_c1, _exc_c1 = _start_call(lead_c, [GITHUB, "cli:google"], "tu-f4c-1", purpose="check both")
    run_c1 = the_run(lead_c)
    req_gh_c = next(p.request_id for p in run_c1.pieces if p.tool_id == GITHUB)
    req_goog_c = next(p.request_id for p in run_c1.pieces if p.tool_id == "cli:google")
    wf_id_c = run_c1.workflow_id

    repo_c = run_repository(lead_c)
    orig_save_c = repo_c.save
    raced_c = {"done": False}

    def _race_orphan_save(run_obj):
        if not raced_c["done"] and run_obj.run_id == run_c1.run_id and run_obj.status == RUN_STOPPED:
            raced_c["done"] = True
            latest = repo_c.get(run_c1.run_id)
            orig_save_c(record_access_decision(latest, req_gh_c, "granted"))
        return orig_save_c(run_obj)

    monkeypatch.setattr(repo_c, "save", _race_orphan_save)
    _tc_c2, exc_c2 = _start_call(lead_c, [GITHUB], "tu-f4c-2", purpose="check github only")
    assert exc_c2.interrupt.reason["run_id"] != run_c1.run_id
    assert raced_c["done"] is True
    runs_c = repo_c.for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs_c) == 2
    orphan_c = next(r for r in runs_c if r.run_id == run_c1.run_id)
    replacement_c = next(r for r in runs_c if r.run_id != run_c1.run_id)
    assert orphan_c.status == RUN_STOPPED and orphan_c.stop_reason == STOP_REASON_SUPERSEDED
    assert replacement_c.status == RUN_WAITING
    assert store(lead_c).get_request(req_goog_c).status is AccessRequestStatus.WITHDRAWN
    wf_c = workflow_service_for(lead_c).repository.get(wf_id_c)
    assert wf_c is not None and wf_c.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_c.step("access_google").superseded is True


@pytest.mark.asyncio
async def test_f3_set_up_tools_reuse_relinks_request_to_workflow_step_after_link_crash(
    tmp_path: Path, monkeypatch
) -> None:
    """F3: crash between create_request and _stored during set_up_tools still links the reused request to its step."""

    from access_control.requests import AccessRequests
    from custom_messages.records.tool_setup_runs import PIECE_ACCESS

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    # First call: request is created, workflow exists, but _stored crashes before linking request onto access_github.
    orig_stored = AccessRequests._stored

    def _fail_stored(self, request):
        raise RuntimeError("simulated link crash")

    monkeypatch.setattr(AccessRequests, "_stored", _fail_stored)
    crashed = call(lead, [GITHUB], ToolCall("tu-f3-s1", "set_up_tools"), purpose="check github")
    assert crashed["status"] == "refused"
    monkeypatch.setattr(AccessRequests, "_stored", orig_stored)

    [stored_req] = store(lead).list_requests(TEAM)
    assert stored_req.status is AccessRequestStatus.WAITING

    # Retry creates/reuses run with the existing WAITING request, and links the request onto access_github.
    _tc2, exc2 = _start_call(lead, [GITHUB], "tu-f3-s2", purpose="check github")
    run1 = the_run(lead)
    assert next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS) == stored_req.request_id
    wf1 = workflow_service_for(lead).repository.get(run1.workflow_id)
    assert wf1 is not None and wf1.step("access_github").request_ids == (stored_req.request_id,)

    # Denying the reused request closes the step as blocked_by_person.
    await pause_turn(lead, exc2.interrupt)
    await decide(lead, stored_req.request_id, AccessReviewChoice.DENY)
    wf2 = workflow_service_for(lead).repository.get(run1.workflow_id)
    assert wf2 is not None and wf2.step("access_github").blocked_by_person is True


def test_cp4b_unreadable_historical_run_is_ignored_when_starting_new_setup(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """An unreadable historical setup-run row for the task is logged and ignored when starting a fresh set_up_tools call."""

    from custom_messages.records.tool_setup_runs import (
        RUN_FINISHED,
        RunPieceV1,
        ToolSetupRunV1,
    )

    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    repo = tool_setup_run_runtime.run_repository(lead)
    bad_payload = ToolSetupRunV1(
        run_id="run-old-unreadable",
        team_id=TEAM,
        person_id="owner",
        task_id="task-lead",
        agent_id=lead.id,
        agent_type="TeamArchitect",
        tool_ids=(GITHUB,),
        status=RUN_FINISHED,
        pieces=(RunPieceV1(piece_id="sign_in", tool_id=GITHUB, kind="sign_in", status="done"),),
    ).model_dump(mode="json")
    bad_payload["unknown_legacy_key"] = "old"
    with repo._connect() as conn:
        conn.begin_write()
        conn.execute(
            "INSERT INTO tool_setup_runs (run_id, team_id, task_id, status, version, updated_at, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("run-old-unreadable", TEAM, "task-lead", "finished", 1, "2026-11-19T12:00:00+00:00", json.dumps(bad_payload)),
        )
        conn.commit()

    with caplog.at_level(logging.WARNING):
        _tool_call, raised = start(lead, [GITHUB], purpose="check GitHub")

    assert raised.interrupt.reason["run_id"] != "run-old-unreadable"
    assert "event=tool_setup_unreadable_historical_run_ignored" in caplog.text


def test_c25_interrupt_setup_run_id_uses_real_strands_tool_context(caplog) -> None:
    """C25: interrupt_setup_run_id reads real Strands ToolContext + _InterruptState and logs _interrupt_id failures."""

    from strands.interrupt import Interrupt, _InterruptState
    from strands.types.tools import ToolContext

    from custom_messages.records.tool_setup_runs import (
        TOOL_SETUP_RUN_KIND,
        TOOL_SETUP_RUN_RESPONSE_KIND,
    )
    from custom_tools.providers.tool_setup import interrupt_setup_run_id

    state = _InterruptState()
    fake_strands_agent = SimpleNamespace(_interrupt_state=state)
    ctx = ToolContext(
        tool_use={"toolUseId": "tu-Y", "name": "set_up_tools", "input": {}},
        agent=fake_strands_agent,
        invocation_state={},
    )

    # Before pause: no interrupt recorded yet.
    assert interrupt_setup_run_id(ctx) is None

    # While paused: interrupt carries the reused run_id in reason.
    iid = ctx._interrupt_id(TOOL_SETUP_RUN_KIND)
    state.interrupts[iid] = Interrupt(
        id=iid,
        name=TOOL_SETUP_RUN_KIND,
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-X"},
    )
    assert interrupt_setup_run_id(ctx) == "run-X"

    # After resume: response carries kind=TOOL_SETUP_RUN_RESPONSE_KIND and run_id (preferred over reason).
    state.interrupts[iid].response = {"kind": TOOL_SETUP_RUN_RESPONSE_KIND, "run_id": "run-X-resumed"}
    assert interrupt_setup_run_id(ctx) == "run-X-resumed"

    # Non-matching response kind falls back to reason's run_id.
    state.interrupts[iid].response = {"kind": "other_kind", "run_id": "run-wrong"}
    assert interrupt_setup_run_id(ctx) == "run-X"

    # A failing _interrupt_id logs a warning rather than silently returning None.
    class _BrokenContext:
        agent = fake_strands_agent

        def _interrupt_id(self, _name: str) -> str:
            raise RuntimeError("strands API changed")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert interrupt_setup_run_id(_BrokenContext()) is None
    assert "event=tool_setup_interrupt_id_failed" in caplog.text


@pytest.mark.asyncio
async def test_f1_same_agent_superseding_r2_not_equal_r1_on_shared_access_step_completes_workflow(
    tmp_path: Path, monkeypatch
) -> None:
    """F1: same-agent crash-retry superseding where R2 != R1 on a shared access_* step
    withdraws R1 with SETUP_SUPERSEDED_WITHDRAWAL_REASON (OUTCOME_SETUP_SUPERSEDED),
    blocks step completion until R2 is approved, and completes the step once R2 is approved."""

    from access_control.requests import (
        SETUP_SUPERSEDED_WITHDRAWAL_REASON,
        is_setup_superseded_withdrawal,
    )
    from custom_agents.access_workflows import (
        OUTCOME_SETUP_SUPERSEDED,
        workflow_service_for,
    )
    from custom_messages.contracts.access_workflow_v2 import (
        WorkflowProgressV2,
        WorkflowStepState,
    )
    from custom_messages.records.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_STOPPED,
        STOP_REASON_SUPERSEDED,
    )
    from storage.access_workflow_repository import WorkflowConflict
    from tests.tool_setup_run_support import OWNER

    signed_in = {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}
    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    # First call: creates run1 with R1 (hand_on=False) on workflow step access_github + sign_in_github.
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc1, _exc1 = _start_call(lead, [GITHUB], "tu-f1-same-1", level="write", purpose="list repos")
    run1 = the_run(lead)
    wf_id = run1.workflow_id
    assert wf_id is not None
    r1_id = next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS)
    assert r1_id is not None

    # Crash before blocker saved; same agent retries with worker="WebResearchAgent" (hand_on=True -> R2 != R1)
    # on the same shared access_github step while GitHub is now signed in.
    broker_states(monkeypatch, {GITHUB: signed_in})
    _tc2, exc2 = _start_call(
        lead,
        [GITHUB],
        "tu-f1-same-2",
        level="write",
        agent_type="WebResearchAgent",
        purpose="list repos",
    )
    await pause_turn(lead, exc2.interrupt)

    repo = tool_setup_run_runtime.run_repository(lead)
    run1_after = repo.get(run1.run_id)
    assert run1_after is not None
    assert run1_after.status == RUN_STOPPED and run1_after.stop_reason == STOP_REASON_SUPERSEDED

    run2 = next(r for r in repo.for_task(team_id=TEAM, task_id="task-lead") if r.run_id != run1.run_id)
    r2_id = next(p.request_id for p in run2.pieces if p.kind == PIECE_ACCESS)
    assert r2_id is not None and r2_id != r1_id

    # R1 was withdrawn by the same agent with the typed setup_superseded reason.
    store = access_runtime.runtime_access(lead).service.store
    r1_stored = store.get_request(r1_id)
    assert r1_stored is not None
    assert r1_stored.decision_note == SETUP_SUPERSEDED_WITHDRAWAL_REASON
    assert is_setup_superseded_withdrawal(r1_stored) is True

    # Step evidence classifies R1 as non-blocking setup_superseded and R2 as pending.
    wf_svc = workflow_service_for(lead)
    wf_mid = wf_svc.repository.get(wf_id)
    assert wf_mid is not None
    step_ev = next(item for item in wf_svc.evidence(wf_mid) if item["step_id"] == "access_github")
    by_id = {item["request_id"]: item for item in step_ev["requests"]}
    assert by_id[r1_id]["outcome"] == OUTCOME_SETUP_SUPERSEDED
    assert by_id[r2_id]["outcome"] == "pending"
    assert step_ev["unsuccessful_request_ids"] == []

    # Before R2 is approved, completing access_github is still refused.
    with pytest.raises(WorkflowConflict):
        wf_svc.progress(
            wf_mid,
            WorkflowProgressV2(step_id="access_github", state=WorkflowStepState.COMPLETE, summary="done"),
        )

    # An unreplaced setup_superseded request alone (no R2) reports setup_run_superseded and blocks completion.
    unreplaced_step = wf_mid.step("access_github").model_copy(update={"request_ids": (r1_id,)})
    wf_only_r1 = wf_mid.model_copy(
        update={"steps": tuple(unreplaced_step if s.step_id == "access_github" else s for s in wf_mid.steps)}
    )
    only_r1_ev = next(item for item in wf_svc.evidence(wf_only_r1) if item["step_id"] == "access_github")
    assert only_r1_ev["reason_code"] == "setup_run_superseded"
    with pytest.raises(WorkflowConflict, match="superseded"):
        wf_svc.progress(
            wf_only_r1,
            WorkflowProgressV2(step_id="access_github", state=WorkflowStepState.COMPLETE, summary="done"),
        )

    # Approving R2 satisfies the shared access_github step and completes it cleanly.
    await decide(lead, r2_id, AccessReviewChoice.APPROVE, person=OWNER)
    wf_done = wf_svc.repository.get(wf_id)
    assert wf_done is not None
    assert wf_done.step("access_github").state is WorkflowStepState.COMPLETE
