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

from custom_agents import access_runtime
from custom_agents.access_workflows import workflow_service_for
from custom_agents.task_human_interaction_blockers import get_human_interaction_blocker, answer_held
from custom_agents import tool_setup_run_runtime
from custom_agents.runtime_recovery import recover_runtime_after_restart
from custom_agents.task_manager import TaskManager
from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND, TOOL_SETUP_RUN_RESPONSE_KIND
from custom_messages.contracts.access_v2 import AccessRequestStatus, AccessReviewChoice
from custom_messages.enums import ProgressState
from access_catalog.catalog import CatalogSource
from access_catalog.instance_tools import write_instance_tool
from access_control.proposals import ProposalCompiler
from custom_messages.contracts.access_v2 import AccessProposalV1, ProposedHttpToolV1
from custom_messages.contracts.tool_setup_spec_v1 import ExternalSetupStepV1, ToolSetupSpecV1
from custom_tools.providers import access_workflows as workflow_tools
from custom_tools.providers.tool_setup import set_up_tools
from tests.access_workflow_support import TEAM, ToolCall, needs_cedar, run_tool, use_signed_contexts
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
    assert not lead._pending_interrupt_responses, "the sign-in still waits"
    await gateway_result(lead, page, "completed", account_label="exampleuser")

    steering = lead._pending_interrupt_responses["task-lead"]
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
    tool_call.response = lead._pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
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
    tool_call.response = lead._pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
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

    assert "task-lead" in lead._pending_interrupt_responses, "a closed page ends the wait at once"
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
            "_interrupted_turn_sessions": {},
            "_pending_interrupt_responses": {},
            "_pending_work_task": None,
            "_logger": logging.getLogger("test.set_up_tools.restart"),
            # What restart recovery reads (runtime_recovery.recover_runtime_after_restart).
            "deferred_inbox": SimpleNamespace(
                stored_team_id=AsyncMock(return_value=None),
                restore_role=AsyncMock(return_value=False),
                restore=AsyncMock(return_value=False),
            ),
            "same_role_runtime_takeover_enabled": False,
            "_agent_state_store": None,
            "_recovery_retry_deadline_seconds": lambda: 900.0,
            "_parse_iso_timestamp": lambda value: datetime.fromisoformat(value) if value else None,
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
    await asyncio.wait_for(lead._pending_work_task, 2)  # the busy lane never ran the answer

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
    assert agent._pending_work_task is None, "startup wakes the drain itself once it is ready"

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

    tool_call.response = lead._pending_interrupt_responses["task-lead"].interrupt_responses[0]["response"]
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


# -- CP4b: crash-window reuse, superseding, and unreadable historical rows ----------------


def test_cp4b_crash_window_retry_reuses_matching_waiting_run(tmp_path: Path, monkeypatch, caplog) -> None:
    """Crash before blocker save: a retried call with a new tool_use_id reuses the matching WAITING run and request."""

    lead = lead_agent(tmp_path, enabled=True)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    # First attempt creates the run, workflow, and WAITING access request, then simulates a crash before blocker save.
    first_call = ToolCall("tooluse-crash-1", "set_up_tools")
    with pytest.raises(InterruptException) as first_exc:
        call(lead, [GITHUB], first_call, purpose="check your GitHub repos")
    first_run_id = first_exc.value.interrupt.reason["run_id"]
    first_run = tool_setup_run_runtime.run_repository(lead).get(first_run_id)
    assert first_run is not None and first_run.workflow_id is not None
    assert len(store(lead).list_requests(TEAM)) == 1
    first_req_id = store(lead).list_requests(TEAM)[0].request_id

    # Restarted agent retries with a brand-new tool_use_id and identical tools/level: reuses run, workflow, and request.
    lead.id = "lead-restarted"
    second_call = ToolCall("tooluse-crash-2", "set_up_tools")
    with caplog.at_level(logging.INFO):
        with pytest.raises(InterruptException) as second_exc:
            call(lead, [GITHUB], second_call, purpose="check your GitHub repos")

    assert second_exc.value.interrupt.reason["run_id"] == first_run_id
    reused = tool_setup_run_runtime.run_repository(lead).get(first_run_id)
    assert reused is not None
    assert reused.agent_id == "lead-restarted"
    assert reused.workflow_id == first_run.workflow_id
    requests = store(lead).list_requests(TEAM)
    assert len(requests) == 1 and requests[0].request_id == first_req_id
    assert requests[0].requester_agent_id == "lead-restarted"
    assert "event=tool_setup_run_reused" in caplog.text


def test_cp4b_crash_window_retry_supersedes_mismatched_run_and_closes_workflow_steps(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Retry with a different tool set reuses shared WAITING request, closes leftover workflow steps, and supersedes orphan."""

    from custom_agents.tool_setup_runs import RUN_STOPPED, RUN_WAITING, STOP_REASON_SUPERSEDED
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    lead = lead_agent(tmp_path, enabled=True)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})

    # First attempt starts a 2-tool setup run (GitHub + Google) with a workflow, then crashes before blocker save.
    first_call = ToolCall("tooluse-multi-1", "set_up_tools")
    with pytest.raises(InterruptException) as first_exc:
        call(lead, [GITHUB, "cli:google"], first_call, purpose="check GitHub and Google")
    orphan_id = first_exc.value.interrupt.reason["run_id"]
    orphan = tool_setup_run_runtime.run_repository(lead).get(orphan_id)
    assert orphan is not None and orphan.workflow_id is not None
    initial_requests = {req.target.id: req for req in store(lead).list_requests(TEAM)}
    assert set(initial_requests) == {GITHUB, "cli:google"}

    # Retry asks for ONLY GitHub (different tool set): creates replacement run, reuses GitHub request,
    # transfers GitHub steps, supersedes Google workflow steps, withdraws Google request, and stops orphan.
    second_call = ToolCall("tooluse-single-2", "set_up_tools")
    with caplog.at_level(logging.INFO):
        with pytest.raises(InterruptException) as second_exc:
            call(lead, [GITHUB], second_call, purpose="check GitHub only")

    replacement_id = second_exc.value.interrupt.reason["run_id"]
    assert replacement_id != orphan_id
    repo = tool_setup_run_runtime.run_repository(lead)
    orphan_after = repo.get(orphan_id)
    replacement = repo.get(replacement_id)
    assert orphan_after is not None and orphan_after.status == RUN_STOPPED
    assert orphan_after.stop_reason == STOP_REASON_SUPERSEDED
    assert replacement is not None and replacement.status == RUN_WAITING
    assert replacement.workflow_id == orphan.workflow_id

    # Shared GitHub request stays WAITING and is referenced by replacement; Google request was withdrawn.
    gh_req = store(lead).get_request(initial_requests[GITHUB].request_id)
    google_req = store(lead).get_request(initial_requests["cli:google"].request_id)
    assert gh_req is not None and gh_req.status is AccessRequestStatus.WAITING
    assert google_req is not None and google_req.status is AccessRequestStatus.WITHDRAWN
    assert any(p.request_id == gh_req.request_id for p in replacement.pieces)

    # Leftover Google steps on the workflow were closed as superseded; GitHub steps remain open on replacement.
    wf = workflow_service_for(lead).repository.get(orphan.workflow_id)
    assert wf is not None
    assert wf.step("access_google").superseded is True
    assert wf.step("access_google").state is WorkflowStepState.OMITTED
    assert wf.step("sign_in_google").superseded is True
    assert wf.step("sign_in_google").state is WorkflowStepState.OMITTED
    assert wf.step("access_github").superseded is False
    assert wf.step("sign_in_github").superseded is False
    assert "event=tool_setup_run_superseded" in caplog.text


def test_cp4b_unreadable_historical_run_is_ignored_when_starting_new_setup(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """An unreadable historical setup-run row for the task is logged and ignored when starting a fresh set_up_tools call."""

    from custom_agents.tool_setup_runs import RUN_FINISHED, RunPieceV1, ToolSetupRunV1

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
